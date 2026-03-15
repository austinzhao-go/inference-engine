# inference-engine

A mini LLM inference server built from scratch to demonstrate the core systems concepts behind production inference serving: **continuous batching**, **KV cache management**, and **token streaming**.

## Why This Exists

Production LLM serving (vLLM, TensorRT-LLM, Triton) solves hard systems problems: how to batch requests with different lengths, how to manage GPU memory for KV caches without fragmentation, and how to stream tokens with low latency. This project implements the core ideas in ~800 lines of Python to make them concrete and testable.

## Architecture

```
                    ┌──────────────────────────────────┐
                    │          FastAPI Server           │
                    │  POST /v1/completions (SSE)       │
                    │  GET  /metrics (Prometheus)       │
                    └──────────┬───────────────────────┘
                               │
                    ┌──────────▼───────────────────────┐
                    │   Continuous Batching Scheduler    │
                    │                                    │
                    │  ┌─────────┐    ┌──────────────┐  │
                    │  │ Waiting  │───▶│   Running     │  │
                    │  │ Queue    │    │   Batch       │  │
                    │  │(priority)│    │ (prefill +    │  │
                    │  └─────────┘    │  decode)      │  │
                    │                  └──────┬───────┘  │
                    └─────────────────────────┼─────────┘
                          ┌───────────────────┼──────────────┐
                          │                   │              │
               ┌──────────▼────┐   ┌─────────▼──────┐  ┌───▼──────┐
               │  Model Engine  │   │  KV Cache Pool  │  │ Metrics  │
               │  (HF model,    │   │  (block alloc,  │  │ (latency,│
               │   prefill,     │   │   eviction,     │  │  thruput,│
               │   decode,      │   │   per-sequence) │  │  cache)  │
               │   sampling)    │   │                  │  │          │
               └───────────────┘   └──────────────────┘  └──────────┘
```

### Key Design Decisions

**Continuous batching** — The scheduler doesn't wait for an entire batch to finish. As sequences complete, new requests are immediately admitted into the running batch. This keeps the GPU busy and reduces head-of-line blocking.

**Block-level KV cache** — Inspired by [PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM). KV cache memory is pre-allocated as fixed-size blocks and assigned to sequences on demand. When the pool is full, the evictor frees blocks from the lowest-priority sequence. This eliminates memory fragmentation.

**Priority scheduling** — Requests have priority levels (0-10). Higher-priority requests jump the queue and survive eviction longer. The scheduler sorts the waiting queue by `(priority DESC, arrival_time ASC)`.

**SSE streaming** — Tokens are streamed to clients as Server-Sent Events. Each token is a JSON event, matching the OpenAI API streaming format.

## Quick Start

```bash
# Clone and install
git clone https://github.com/austinzhao-go/inference-engine.git
cd inference-engine
pip install -e ".[dev]"

# Start the server (downloads GPT-2 on first run, ~500MB)
python -m src

# In another terminal — test a completion
curl -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The key insight behind continuous batching is", "max_tokens": 50, "stream": true}'

# Non-streaming
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello world", "max_tokens": 20, "stream": false}'
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/completions` | POST | Generate text (streaming SSE or batch) |
| `/v1/models` | GET | List available models |
| `/metrics` | GET | Prometheus-format metrics |
| `/health` | GET | Health check + KV cache stats |

### Request Body (`/v1/completions`)

```json
{
  "prompt": "string",
  "max_tokens": 128,
  "temperature": 1.0,
  "top_p": 0.9,
  "stream": true,
  "priority": 0
}
```

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `gpt2` | HuggingFace model to load |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `MAX_BATCH_SIZE` | `8` | Max concurrent sequences |
| `KV_CACHE_BLOCKS` | `256` | Number of KV cache blocks |
| `KV_BLOCK_SIZE` | `16` | Tokens per cache block |

## Benchmarks

```bash
# Run load test (server must be running)
python benchmarks/load_test.py --num-requests 20 --concurrency 4 --max-tokens 32
```

Sample output (GPT-2 on M1 CPU):

```
  Total requests:     20
  Total tokens:       640
  Wall time:          45.2s
  Throughput:         14.2 tokens/s
  TTFT  p50:        120.3 ms
  TPOT  p50:         65.8 ms
  E2E   p50:       2180.5 ms
```

## Tests

```bash
# Unit tests (fast, no model download)
pytest tests/test_kv_cache.py tests/test_metrics.py -v

# Full tests (downloads GPT-2)
pytest tests/ -v
```

## Project Structure

```
src/
├── server.py      # FastAPI app, SSE streaming, OpenAI-compatible API
├── scheduler.py   # Continuous batching scheduler (the core algorithm)
├── kv_cache.py    # Block-level KV cache pool with eviction
├── engine.py      # Model loading, prefill/decode, sampling
├── metrics.py     # Latency tracking, Prometheus exposition
└── __main__.py    # Entry point
```

## What This Demonstrates

- **Systems design**: Memory management (KV cache pool), scheduling (continuous batching), resource allocation (priority queues)
- **Concurrency**: Async event loop + thread pool executors for CPU-bound model forward passes
- **Observability**: Prometheus metrics, sliding-window percentile tracking
- **API design**: OpenAI-compatible streaming interface

## Limitations

This is a learning/portfolio project, not production software:
- Forward passes are sequential per-request (a real system batches the matrix multiply)
- KV cache is managed separately from the model's internal cache (PagedAttention modifies the attention kernel itself)
- No tensor parallelism, no speculative decoding, no prefix caching
- CPU inference is slow — the architecture shines on GPU with proper batched kernels

## References

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., 2023
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) — Yu et al., OSDI 2022
- [vLLM](https://github.com/vllm-project/vllm) — Production implementation of these ideas
