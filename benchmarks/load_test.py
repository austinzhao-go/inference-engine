"""Load test for the inference server.

Sends concurrent requests and measures throughput, latency, and batch utilization.

Usage:
    # Start server first: python -m src
    python benchmarks/load_test.py --num-requests 20 --concurrency 4 --max-tokens 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx


async def send_request(
    client: httpx.AsyncClient,
    prompt: str,
    max_tokens: int,
    request_id: int,
) -> dict:
    """Send a single streaming completion request and measure latency."""
    start = time.monotonic()
    first_token_time = None
    tokens = []

    async with client.stream("POST", "/v1/completions", json={
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }, timeout=120.0) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
                text = data.get("choices", [{}])[0].get("text", "")
                if text and first_token_time is None:
                    first_token_time = time.monotonic()
                if text:
                    tokens.append(text)
            except json.JSONDecodeError:
                pass

    end = time.monotonic()
    ttft = (first_token_time - start) * 1000 if first_token_time else 0.0
    total = (end - start) * 1000
    tpot = (end - first_token_time) * 1000 / max(len(tokens) - 1, 1) if first_token_time and len(tokens) > 1 else 0.0

    return {
        "request_id": request_id,
        "tokens": len(tokens),
        "ttft_ms": ttft,
        "total_ms": total,
        "tpot_ms": tpot,
        "text": "".join(tokens)[:80],
    }


async def run_benchmark(
    base_url: str,
    num_requests: int,
    concurrency: int,
    max_tokens: int,
) -> None:
    """Run the load test."""
    prompts = [
        "Explain how a CPU cache works in simple terms.",
        "Write a short poem about parallel computing.",
        "What are the trade-offs between latency and throughput?",
        "Describe the concept of continuous batching in inference serving.",
        "How does virtual memory work?",
        "What is the difference between a process and a thread?",
        "Explain the CAP theorem for distributed systems.",
        "What are the benefits of using GPUs for machine learning?",
    ]

    semaphore = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def bounded_request(client: httpx.AsyncClient, idx: int) -> dict:
        async with semaphore:
            return await send_request(
                client, prompts[idx % len(prompts)], max_tokens, idx
            )

    print(f"\n{'='*60}")
    print(f"Load Test: {num_requests} requests, concurrency={concurrency}, max_tokens={max_tokens}")
    print(f"Target: {base_url}")
    print(f"{'='*60}\n")

    bench_start = time.monotonic()
    async with httpx.AsyncClient(base_url=base_url) as client:
        tasks = [bounded_request(client, i) for i in range(num_requests)]
        results = await asyncio.gather(*tasks)
    bench_end = time.monotonic()

    # Aggregate stats
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] > 0]
    totals = [r["total_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results if r["tpot_ms"] > 0]
    total_tokens = sum(r["tokens"] for r in results)
    wall_time = bench_end - bench_start

    print("Per-request results:")
    print(f"{'ID':>4} {'Tokens':>7} {'TTFT(ms)':>10} {'Total(ms)':>10} {'TPOT(ms)':>10}")
    print("-" * 50)
    for r in results:
        print(f"{r['request_id']:>4} {r['tokens']:>7} {r['ttft_ms']:>10.1f} {r['total_ms']:>10.1f} {r['tpot_ms']:>10.1f}")

    print(f"\n{'='*60}")
    print("Aggregate Statistics")
    print(f"{'='*60}")
    print(f"  Total requests:     {num_requests}")
    print(f"  Total tokens:       {total_tokens}")
    print(f"  Wall time:          {wall_time:.2f}s")
    print(f"  Throughput:         {total_tokens / wall_time:.1f} tokens/s")
    print(f"  Request rate:       {num_requests / wall_time:.1f} req/s")
    print()
    if ttfts:
        print(f"  TTFT  p50: {statistics.median(ttfts):>8.1f} ms")
        print(f"  TTFT  p99: {sorted(ttfts)[int(len(ttfts)*0.99)]:>8.1f} ms")
    if tpots:
        print(f"  TPOT  p50: {statistics.median(tpots):>8.1f} ms")
        print(f"  TPOT  p99: {sorted(tpots)[int(len(tpots)*0.99)]:>8.1f} ms")
    if totals:
        print(f"  E2E   p50: {statistics.median(totals):>8.1f} ms")
        print(f"  E2E   p99: {sorted(totals)[int(len(totals)*0.99)]:>8.1f} ms")

    # Fetch server metrics
    async with httpx.AsyncClient(base_url=base_url) as client:
        resp = await client.get("/metrics")
        print(f"\nServer Metrics (post-benchmark):")
        for line in resp.text.split("\n"):
            if line and not line.startswith("#"):
                print(f"  {line}")


def main():
    parser = argparse.ArgumentParser(description="Inference engine load test")
    parser.add_argument("--url", default="http://localhost:8000", help="Server URL")
    parser.add_argument("--num-requests", type=int, default=20, help="Total requests")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max tokens per request")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.url, args.num_requests, args.concurrency, args.max_tokens))


if __name__ == "__main__":
    main()
