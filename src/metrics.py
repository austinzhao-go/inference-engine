"""Inference server metrics collection.

Tracks throughput, latency, batch utilization, queue depth, and KV cache usage.
Exposes metrics in Prometheus text format via /metrics endpoint.
"""

from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class LatencyTracker:
    """Sliding-window latency tracker for percentile computation."""

    window_size: int = 1000
    _samples: deque[float] = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self._samples.append(latency_ms)
            if len(self._samples) > self.window_size:
                self._samples.popleft()

    def percentile(self, p: float) -> float:
        """Return the p-th percentile (0-100) of recorded latencies."""
        with self._lock:
            if not self._samples:
                return 0.0
            sorted_samples = sorted(self._samples)
            idx = int(len(sorted_samples) * p / 100)
            idx = min(idx, len(sorted_samples) - 1)
            return sorted_samples[idx]


class Metrics:
    """Server-wide metrics singleton."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total: int = 0
        self.requests_active: int = 0
        self.tokens_generated: int = 0
        self.batches_processed: int = 0
        self.batch_size_sum: int = 0  # for computing avg batch size
        self.queue_depth: int = 0
        self.kv_cache_blocks_total: int = 0
        self.kv_cache_blocks_used: int = 0
        self.ttft_tracker = LatencyTracker()  # time to first token
        self.tpot_tracker = LatencyTracker()  # time per output token
        self.e2e_tracker = LatencyTracker()   # end-to-end request latency
        self._start_time = time.monotonic()

    def record_request_start(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_active += 1

    def record_request_end(self, e2e_ms: float) -> None:
        with self._lock:
            self.requests_active -= 1
        self.e2e_tracker.record(e2e_ms)

    def record_tokens(self, count: int) -> None:
        with self._lock:
            self.tokens_generated += count

    def record_batch(self, batch_size: int) -> None:
        with self._lock:
            self.batches_processed += 1
            self.batch_size_sum += batch_size

    def set_queue_depth(self, depth: int) -> None:
        with self._lock:
            self.queue_depth = depth

    def set_kv_cache_usage(self, total: int, used: int) -> None:
        with self._lock:
            self.kv_cache_blocks_total = total
            self.kv_cache_blocks_used = used

    def to_prometheus(self) -> str:
        """Render metrics in Prometheus text exposition format."""
        with self._lock:
            uptime = time.monotonic() - self._start_time
            avg_batch = (
                self.batch_size_sum / self.batches_processed
                if self.batches_processed > 0
                else 0.0
            )
            tps = (
                self.tokens_generated / uptime if uptime > 0 else 0.0
            )

        lines = [
            "# HELP inference_requests_total Total requests received",
            "# TYPE inference_requests_total counter",
            f"inference_requests_total {self.requests_total}",
            "",
            "# HELP inference_requests_active Currently processing requests",
            "# TYPE inference_requests_active gauge",
            f"inference_requests_active {self.requests_active}",
            "",
            "# HELP inference_tokens_generated_total Total tokens generated",
            "# TYPE inference_tokens_generated_total counter",
            f"inference_tokens_generated_total {self.tokens_generated}",
            "",
            "# HELP inference_tokens_per_second Current throughput",
            "# TYPE inference_tokens_per_second gauge",
            f"inference_tokens_per_second {tps:.2f}",
            "",
            "# HELP inference_queue_depth Requests waiting in queue",
            "# TYPE inference_queue_depth gauge",
            f"inference_queue_depth {self.queue_depth}",
            "",
            "# HELP inference_batch_size_avg Average batch size",
            "# TYPE inference_batch_size_avg gauge",
            f"inference_batch_size_avg {avg_batch:.2f}",
            "",
            "# HELP inference_batches_processed_total Total batches run",
            "# TYPE inference_batches_processed_total counter",
            f"inference_batches_processed_total {self.batches_processed}",
            "",
            "# HELP inference_kv_cache_utilization KV cache block utilization ratio",
            "# TYPE inference_kv_cache_utilization gauge",
            f"inference_kv_cache_utilization {self.kv_cache_blocks_used / max(self.kv_cache_blocks_total, 1):.4f}",
            "",
            "# HELP inference_ttft_p50_ms Time to first token p50",
            "# TYPE inference_ttft_p50_ms gauge",
            f"inference_ttft_p50_ms {self.ttft_tracker.percentile(50):.2f}",
            "",
            "# HELP inference_ttft_p99_ms Time to first token p99",
            "# TYPE inference_ttft_p99_ms gauge",
            f"inference_ttft_p99_ms {self.ttft_tracker.percentile(99):.2f}",
            "",
            "# HELP inference_tpot_p50_ms Time per output token p50",
            "# TYPE inference_tpot_p50_ms gauge",
            f"inference_tpot_p50_ms {self.tpot_tracker.percentile(50):.2f}",
            "",
            "# HELP inference_tpot_p99_ms Time per output token p99",
            "# TYPE inference_tpot_p99_ms gauge",
            f"inference_tpot_p99_ms {self.tpot_tracker.percentile(99):.2f}",
            "",
            "# HELP inference_e2e_p50_ms End-to-end latency p50",
            "# TYPE inference_e2e_p50_ms gauge",
            f"inference_e2e_p50_ms {self.e2e_tracker.percentile(50):.2f}",
            "",
            "# HELP inference_e2e_p99_ms End-to-end latency p99",
            "# TYPE inference_e2e_p99_ms gauge",
            f"inference_e2e_p99_ms {self.e2e_tracker.percentile(99):.2f}",
            "",
            "# HELP inference_uptime_seconds Server uptime",
            "# TYPE inference_uptime_seconds gauge",
            f"inference_uptime_seconds {uptime:.2f}",
            "",
        ]
        return "\n".join(lines)


# Global instance
metrics = Metrics()
