"""KV cache pool with block-level allocation and eviction.

Design:
- Pre-allocates a fixed pool of cache blocks at server startup
- Each block holds KV tensors for a fixed number of tokens (block_size)
- Requests acquire blocks as they generate tokens
- When the pool is full, the evictor frees blocks from the lowest-priority
  completed or preempted request (LRU among same-priority requests)

This mirrors the core idea from PagedAttention (vLLM): treat KV cache
as virtual memory pages to eliminate fragmentation and enable sharing.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class CacheBlock:
    """A single block of KV cache memory."""

    block_id: int
    key: torch.Tensor    # shape: [num_heads, block_size, head_dim]
    value: torch.Tensor  # shape: [num_heads, block_size, head_dim]
    ref_count: int = 0
    last_access: float = 0.0


@dataclass
class SequenceCache:
    """KV cache state for a single sequence (request)."""

    request_id: str
    blocks: list[CacheBlock] = field(default_factory=list)
    num_tokens_cached: int = 0
    priority: int = 0  # higher = more important
    created_at: float = field(default_factory=time.monotonic)


class KVCachePool:
    """Block-level KV cache manager with eviction.

    Args:
        num_blocks: Total number of cache blocks in the pool.
        block_size: Number of tokens per block.
        num_heads: Number of attention heads.
        head_dim: Dimension per attention head.
        device: torch device for tensors.
    """

    def __init__(
        self,
        num_blocks: int = 256,
        block_size: int = 16,
        num_heads: int = 12,
        head_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device

        self._lock = threading.Lock()
        self._free_blocks: list[CacheBlock] = []
        self._sequence_caches: dict[str, SequenceCache] = {}
        self._all_blocks: list[CacheBlock] = []

        # Pre-allocate all blocks
        for i in range(num_blocks):
            block = CacheBlock(
                block_id=i,
                key=torch.zeros(
                    num_heads, block_size, head_dim,
                    device=device, dtype=torch.float16,
                ),
                value=torch.zeros(
                    num_heads, block_size, head_dim,
                    device=device, dtype=torch.float16,
                ),
            )
            self._free_blocks.append(block)
            self._all_blocks.append(block)

    @property
    def num_free_blocks(self) -> int:
        with self._lock:
            return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        with self._lock:
            return self.num_blocks - len(self._free_blocks)

    def allocate(self, request_id: str, priority: int = 0) -> Optional[SequenceCache]:
        """Create a new sequence cache. Returns None if no blocks available."""
        with self._lock:
            if request_id in self._sequence_caches:
                return self._sequence_caches[request_id]
            cache = SequenceCache(request_id=request_id, priority=priority)
            self._sequence_caches[request_id] = cache
            return cache

    def acquire_block(self, request_id: str) -> Optional[CacheBlock]:
        """Get a free block for a sequence. Returns None if pool exhausted."""
        with self._lock:
            if request_id not in self._sequence_caches:
                return None

            if not self._free_blocks:
                # Try eviction
                evicted = self._evict_one_locked()
                if not evicted:
                    return None

            block = self._free_blocks.pop()
            block.ref_count = 1
            block.last_access = time.monotonic()
            # Zero out for safety
            block.key.zero_()
            block.value.zero_()
            self._sequence_caches[request_id].blocks.append(block)
            return block

    def release(self, request_id: str) -> int:
        """Free all blocks for a sequence. Returns number of blocks freed."""
        with self._lock:
            cache = self._sequence_caches.pop(request_id, None)
            if cache is None:
                return 0
            freed = len(cache.blocks)
            for block in cache.blocks:
                block.ref_count = 0
                self._free_blocks.append(block)
            cache.blocks.clear()
            return freed

    def get_cache(self, request_id: str) -> Optional[SequenceCache]:
        """Look up the cache for a request."""
        with self._lock:
            return self._sequence_caches.get(request_id)

    def _evict_one_locked(self) -> bool:
        """Evict the lowest-priority, oldest sequence. Caller holds _lock."""
        if not self._sequence_caches:
            return False

        # Find eviction victim: lowest priority, then oldest
        victim_id = min(
            self._sequence_caches,
            key=lambda rid: (
                self._sequence_caches[rid].priority,
                -self._sequence_caches[rid].created_at,  # older = evict first
            ),
        )
        victim = self._sequence_caches.pop(victim_id)
        for block in victim.blocks:
            block.ref_count = 0
            self._free_blocks.append(block)
        victim.blocks.clear()
        return True

    def utilization(self) -> float:
        """Return cache utilization as a ratio [0, 1]."""
        with self._lock:
            return (self.num_blocks - len(self._free_blocks)) / max(self.num_blocks, 1)

    def stats(self) -> dict:
        """Return cache pool statistics."""
        with self._lock:
            used = self.num_blocks - len(self._free_blocks)
            return {
                "total_blocks": self.num_blocks,
                "free_blocks": len(self._free_blocks),
                "used_blocks": used,
                "active_sequences": len(self._sequence_caches),
                "utilization": used / max(self.num_blocks, 1),
                "block_size_tokens": self.block_size,
                "memory_per_block_bytes": (
                    2 * self.num_heads * self.block_size * self.head_dim * 2  # 2 tensors * fp16
                ),
            }
