"""Tests for metrics collection."""

from src.metrics import Metrics, LatencyTracker


def test_latency_tracker_percentiles():
    tracker = LatencyTracker()
    for i in range(100):
        tracker.record(float(i))

    p50 = tracker.percentile(50)
    assert 45 <= p50 <= 55

    p99 = tracker.percentile(99)
    assert p99 >= 95


def test_latency_tracker_empty():
    tracker = LatencyTracker()
    assert tracker.percentile(50) == 0.0


def test_metrics_request_lifecycle():
    m = Metrics()
    m.record_request_start()
    assert m.requests_total == 1
    assert m.requests_active == 1

    m.record_request_end(100.0)
    assert m.requests_active == 0


def test_metrics_prometheus_format():
    m = Metrics()
    m.record_request_start()
    m.record_tokens(10)
    m.record_batch(4)

    output = m.to_prometheus()
    assert "inference_requests_total 1" in output
    assert "inference_tokens_generated_total 10" in output
    assert "inference_batches_processed_total 1" in output
    assert "inference_batch_size_avg 4.00" in output
