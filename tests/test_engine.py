"""Tests for model engine (uses GPT-2, requires ~500MB download on first run)."""

import pytest
import torch

from src.engine import ModelEngine


@pytest.fixture(scope="module")
def engine():
    """Load engine once for all tests in this module."""
    e = ModelEngine(model_name="gpt2", device="cpu")
    e.load()
    return e


def test_encode_decode(engine):
    text = "Hello, world!"
    token_ids = engine.encode(text)
    assert len(token_ids) > 0
    assert all(isinstance(t, int) for t in token_ids)

    decoded = engine.decode_token(token_ids[0])
    assert isinstance(decoded, str)


def test_prefill(engine):
    input_ids = torch.tensor([engine.encode("The quick brown fox")])
    logits, past_kv = engine.prefill(input_ids)
    assert logits.shape[0] == 1  # batch size
    assert logits.shape[2] == engine.vocab_size
    assert past_kv is not None


def test_decode_step(engine):
    input_ids = torch.tensor([engine.encode("Hello")])
    logits, past_kv = engine.prefill(input_ids)

    # Decode one step
    last_token = torch.tensor([[logits[0, -1].argmax().item()]])
    new_logits, new_kv = engine.decode_step(last_token, past_kv)
    assert new_logits.shape == (1, 1, engine.vocab_size)


def test_sample_greedy(engine):
    logits = torch.randn(100)
    token_id, logprob = engine.sample_token(logits, temperature=0.0)
    assert token_id == logits.argmax().item()


def test_sample_temperature(engine):
    logits = torch.zeros(100)
    logits[42] = 10.0  # make one token very likely
    token_id, _ = engine.sample_token(logits, temperature=0.01, top_p=1.0)
    assert token_id == 42  # should almost always pick the hot token
