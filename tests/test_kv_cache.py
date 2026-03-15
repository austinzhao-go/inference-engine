"""Tests for KV cache pool."""

from src.kv_cache import KVCachePool


def test_allocate_and_release():
    pool = KVCachePool(num_blocks=4, block_size=4, num_heads=2, head_dim=8)
    assert pool.num_free_blocks == 4

    cache = pool.allocate("req-1")
    assert cache is not None
    assert cache.request_id == "req-1"

    block = pool.acquire_block("req-1")
    assert block is not None
    assert pool.num_free_blocks == 3

    freed = pool.release("req-1")
    assert freed == 1
    assert pool.num_free_blocks == 4


def test_pool_exhaustion_triggers_eviction():
    pool = KVCachePool(num_blocks=2, block_size=4, num_heads=2, head_dim=8)

    pool.allocate("req-low", priority=0)
    pool.acquire_block("req-low")
    pool.acquire_block("req-low")
    assert pool.num_free_blocks == 0

    # Allocating for a higher-priority request should evict req-low
    pool.allocate("req-high", priority=1)
    block = pool.acquire_block("req-high")
    assert block is not None  # eviction freed a block
    assert pool.get_cache("req-low") is None  # evicted


def test_release_nonexistent():
    pool = KVCachePool(num_blocks=2, block_size=4, num_heads=2, head_dim=8)
    freed = pool.release("nonexistent")
    assert freed == 0


def test_utilization():
    pool = KVCachePool(num_blocks=4, block_size=4, num_heads=2, head_dim=8)
    assert pool.utilization() == 0.0

    pool.allocate("req-1")
    pool.acquire_block("req-1")
    pool.acquire_block("req-1")
    assert pool.utilization() == 0.5


def test_stats():
    pool = KVCachePool(num_blocks=8, block_size=16, num_heads=4, head_dim=32)
    stats = pool.stats()
    assert stats["total_blocks"] == 8
    assert stats["free_blocks"] == 8
    assert stats["active_sequences"] == 0
    assert stats["block_size_tokens"] == 16
