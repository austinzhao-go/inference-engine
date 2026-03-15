"""Model engine — loads a HuggingFace model and runs forward passes.

Wraps the model with a clean interface for the scheduler:
- Prefill: process the full prompt in one pass, populate KV cache
- Decode: generate one token per sequence using cached KV state

Uses GPT-2 by default (small enough to run on CPU for demonstration).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class GenerationOutput:
    """Result of a single decode step for one sequence."""

    request_id: str
    token_id: int
    token_text: str
    finished: bool  # True if EOS or max_tokens reached
    logprob: float = 0.0


class ModelEngine:
    """Manages model loading and forward passes.

    Args:
        model_name: HuggingFace model identifier.
        device: torch device string.
        max_model_len: Maximum sequence length the model supports.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "cpu",
        max_model_len: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_model_len = max_model_len
        self._model: Optional[AutoModelForCausalLM] = None
        self._tokenizer: Optional[AutoTokenizer] = None

    def load(self) -> None:
        """Load model and tokenizer from HuggingFace."""
        logger.info("Loading model %s on %s...", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, padding_side="left"
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32 if self.device == "cpu" else torch.float16,
        ).to(self.device)
        self._model.eval()
        logger.info("Model loaded: %s (%d parameters)",
                     self.model_name, sum(p.numel() for p in self._model.parameters()))

    @property
    def tokenizer(self) -> AutoTokenizer:
        assert self._tokenizer is not None, "Call load() first"
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return self._model.config.vocab_size if self._model else 50257

    @property
    def num_heads(self) -> int:
        return self._model.config.n_head if self._model else 12

    @property
    def head_dim(self) -> int:
        if self._model is None:
            return 64
        return self._model.config.n_embd // self._model.config.n_head

    def encode(self, text: str) -> list[int]:
        """Tokenize text into token IDs."""
        return self.tokenizer.encode(text)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token ID to text."""
        return self.tokenizer.decode([token_id])

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple]:
        """Run prefill (prompt processing) and return logits + past_key_values.

        Args:
            input_ids: [batch_size, seq_len] tensor of token IDs.
            attention_mask: Optional attention mask.

        Returns:
            logits: [batch_size, seq_len, vocab_size]
            past_key_values: KV cache state from the model.
        """
        assert self._model is not None, "Call load() first"
        outputs = self._model(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
            use_cache=True,
        )
        return outputs.logits, outputs.past_key_values

    @torch.no_grad()
    def decode_step(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple]:
        """Run a single decode step (one new token per sequence).

        Args:
            input_ids: [batch_size, 1] — the most recently generated token.
            past_key_values: KV cache from previous step.
            attention_mask: Full attention mask including new position.

        Returns:
            logits: [batch_size, 1, vocab_size]
            past_key_values: Updated KV cache.
        """
        assert self._model is not None, "Call load() first"
        outputs = self._model(
            input_ids=input_ids.to(self.device),
            past_key_values=past_key_values,
            attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
            use_cache=True,
        )
        return outputs.logits, outputs.past_key_values

    def sample_token(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> tuple[int, float]:
        """Sample a token from logits using temperature + nucleus (top-p) sampling.

        Returns:
            token_id: Sampled token ID.
            logprob: Log probability of the sampled token.
        """
        # Apply temperature
        if temperature > 0:
            logits = logits / temperature
        else:
            # Greedy
            token_id = logits.argmax(dim=-1).item()
            logprob = torch.log_softmax(logits, dim=-1)[token_id].item()
            return token_id, logprob

        # Top-p filtering
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative prob above threshold
        mask = cumulative_probs - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum()

        # Sample
        idx = torch.multinomial(sorted_probs, num_samples=1)
        token_id = sorted_indices[idx].item()
        logprob = torch.log(probs[token_id] + 1e-10).item()
        return token_id, logprob
