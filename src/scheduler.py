"""Continuous batching scheduler.

The key insight: instead of waiting for an entire batch to finish before
starting new requests (static batching), we add new requests to the running
batch as soon as any sequence completes a generation. This dramatically
improves GPU utilization and throughput.

Scheduling loop:
1. Check for new requests in the waiting queue
2. Admit requests if KV cache has capacity (respecting priority order)
3. Run one decode step for all active sequences in a single batch
4. Yield tokens for sequences that produced output
5. Remove completed sequences, freeing their KV cache blocks
6. Repeat
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from .engine import ModelEngine
from .kv_cache import KVCachePool
from .metrics import metrics

logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass
class InferenceRequest:
    """A single generation request."""

    request_id: str
    prompt: str
    max_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 0.9
    priority: int = 0       # higher = served first
    timeout_s: float = 30.0

    # Internal state
    status: RequestStatus = RequestStatus.WAITING
    input_ids: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    token_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    created_at: float = field(default_factory=time.monotonic)
    first_token_at: Optional[float] = None
    past_key_values: Optional[tuple] = None

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def total_len(self) -> int:
        return len(self.input_ids) + len(self.generated_ids)


class ContinuousBatchScheduler:
    """Continuous batching scheduler for LLM inference.

    Args:
        engine: The model engine.
        kv_cache: KV cache pool.
        max_batch_size: Maximum number of sequences in a decode batch.
        poll_interval_s: How often the scheduler checks for new work.
    """

    def __init__(
        self,
        engine: ModelEngine,
        kv_cache: KVCachePool,
        max_batch_size: int = 8,
        poll_interval_s: float = 0.01,
    ) -> None:
        self.engine = engine
        self.kv_cache = kv_cache
        self.max_batch_size = max_batch_size
        self.poll_interval_s = poll_interval_s

        self._waiting: list[InferenceRequest] = []
        self._running: dict[str, InferenceRequest] = {}
        self._lock = asyncio.Lock()
        self._running_task: Optional[asyncio.Task] = None

    async def submit(self, request: InferenceRequest) -> None:
        """Add a request to the waiting queue."""
        request.input_ids = self.engine.encode(request.prompt)
        request.status = RequestStatus.WAITING
        async with self._lock:
            self._waiting.append(request)
            # Sort by priority (descending), then arrival time (ascending)
            self._waiting.sort(
                key=lambda r: (-r.priority, r.created_at)
            )
        metrics.record_request_start()
        metrics.set_queue_depth(len(self._waiting))

    async def cancel(self, request_id: str) -> bool:
        """Cancel a request. Returns True if found and cancelled."""
        async with self._lock:
            # Check waiting queue
            for i, req in enumerate(self._waiting):
                if req.request_id == request_id:
                    req.status = RequestStatus.CANCELLED
                    self._waiting.pop(i)
                    await req.token_queue.put(None)  # Signal completion
                    return True
            # Check running
            if request_id in self._running:
                self._running[request_id].status = RequestStatus.CANCELLED
                return True
        return False

    def start(self) -> None:
        """Start the scheduler loop as an async task."""
        self._running_task = asyncio.create_task(self._scheduler_loop())

    async def stop(self) -> None:
        """Stop the scheduler loop."""
        if self._running_task:
            self._running_task.cancel()
            try:
                await self._running_task
            except asyncio.CancelledError:
                pass

    async def _scheduler_loop(self) -> None:
        """Main scheduling loop — runs continuously."""
        logger.info("Scheduler started (max_batch_size=%d)", self.max_batch_size)
        while True:
            try:
                # 1. Admit new requests from waiting queue
                await self._admit_requests()

                # 2. Run one iteration if there are active sequences
                if self._running:
                    await self._step()
                else:
                    await asyncio.sleep(self.poll_interval_s)

            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Scheduler loop error")
                await asyncio.sleep(self.poll_interval_s)

    async def _admit_requests(self) -> None:
        """Move requests from waiting to running if capacity allows."""
        async with self._lock:
            while (
                self._waiting
                and len(self._running) < self.max_batch_size
                and self.kv_cache.num_free_blocks > 0
            ):
                request = self._waiting.pop(0)

                # Check timeout
                elapsed = time.monotonic() - request.created_at
                if elapsed > request.timeout_s:
                    request.status = RequestStatus.ERROR
                    await request.token_queue.put(None)
                    continue

                # Allocate KV cache
                cache = self.kv_cache.allocate(request.request_id, request.priority)
                if cache is None:
                    self._waiting.insert(0, request)
                    break

                request.status = RequestStatus.RUNNING
                self._running[request.request_id] = request
                logger.debug("Admitted request %s (queue=%d, running=%d)",
                            request.request_id, len(self._waiting), len(self._running))

            metrics.set_queue_depth(len(self._waiting))

    async def _step(self) -> None:
        """Run one decode iteration for all active sequences."""
        to_remove: list[str] = []

        # Separate prefill (new) vs decode (continuing) sequences
        prefill_reqs = [r for r in self._running.values() if r.past_key_values is None]
        decode_reqs = [r for r in self._running.values()
                       if r.past_key_values is not None and r.status == RequestStatus.RUNNING]

        # Process prefills one at a time (different sequence lengths)
        for req in prefill_reqs:
            if req.status == RequestStatus.CANCELLED:
                to_remove.append(req.request_id)
                continue
            try:
                await self._run_prefill(req)
            except Exception:
                logger.exception("Prefill failed for %s", req.request_id)
                req.status = RequestStatus.ERROR
                await req.token_queue.put(None)
                to_remove.append(req.request_id)

        # Batch decode for continuing sequences
        if decode_reqs:
            try:
                await self._run_batch_decode(decode_reqs, to_remove)
            except Exception:
                logger.exception("Batch decode failed")
                for req in decode_reqs:
                    req.status = RequestStatus.ERROR
                    await req.token_queue.put(None)
                    to_remove.append(req.request_id)

        # Clean up completed sequences
        for rid in to_remove:
            req = self._running.pop(rid, None)
            if req:
                self.kv_cache.release(rid)
                e2e = (time.monotonic() - req.created_at) * 1000
                metrics.record_request_end(e2e)

        # Update KV cache metrics
        metrics.set_kv_cache_usage(
            self.kv_cache.num_blocks,
            self.kv_cache.num_used_blocks,
        )

    async def _run_prefill(self, req: InferenceRequest) -> None:
        """Run prefill for a single request."""
        input_tensor = torch.tensor([req.input_ids], dtype=torch.long)

        # Run prefill in thread pool to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        logits, past_kv = await loop.run_in_executor(
            None, self.engine.prefill, input_tensor
        )

        req.past_key_values = past_kv

        # Sample first token
        last_logits = logits[0, -1, :]
        token_id, logprob = self.engine.sample_token(
            last_logits, req.temperature, req.top_p
        )
        req.generated_ids.append(token_id)
        req.first_token_at = time.monotonic()
        ttft = (req.first_token_at - req.created_at) * 1000
        metrics.ttft_tracker.record(ttft)

        token_text = self.engine.decode_token(token_id)
        await req.token_queue.put(token_text)
        metrics.record_tokens(1)

        # Check completion
        if self._is_finished(req, token_id):
            req.status = RequestStatus.COMPLETED
            await req.token_queue.put(None)

    async def _run_batch_decode(
        self,
        requests: list[InferenceRequest],
        to_remove: list[str],
    ) -> None:
        """Run batched decode for multiple sequences.

        For simplicity, we process each sequence individually but in rapid
        succession. A production system would pad and batch the forward pass.
        """
        batch_size = len(requests)
        metrics.record_batch(batch_size)
        step_start = time.monotonic()

        for req in requests:
            if req.status == RequestStatus.CANCELLED:
                to_remove.append(req.request_id)
                await req.token_queue.put(None)
                continue

            # Check timeout
            if time.monotonic() - req.created_at > req.timeout_s:
                req.status = RequestStatus.ERROR
                await req.token_queue.put(None)
                to_remove.append(req.request_id)
                continue

            last_token = torch.tensor([[req.generated_ids[-1]]], dtype=torch.long)

            loop = asyncio.get_event_loop()
            logits, past_kv = await loop.run_in_executor(
                None, self.engine.decode_step, last_token, req.past_key_values
            )
            req.past_key_values = past_kv

            token_id, logprob = self.engine.sample_token(
                logits[0, -1, :], req.temperature, req.top_p
            )
            req.generated_ids.append(token_id)

            token_text = self.engine.decode_token(token_id)
            await req.token_queue.put(token_text)
            metrics.record_tokens(1)

            # Track per-token latency
            step_elapsed = (time.monotonic() - step_start) * 1000
            metrics.tpot_tracker.record(step_elapsed / max(batch_size, 1))

            if self._is_finished(req, token_id):
                req.status = RequestStatus.COMPLETED
                await req.token_queue.put(None)
                to_remove.append(req.request_id)

    def _is_finished(self, req: InferenceRequest, token_id: int) -> bool:
        """Check if generation should stop."""
        if token_id == self.engine.tokenizer.eos_token_id:
            return True
        if req.num_generated >= req.max_tokens:
            return True
        if req.total_len >= self.engine.max_model_len:
            return True
        return False
