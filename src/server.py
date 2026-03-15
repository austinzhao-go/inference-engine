"""FastAPI server with SSE streaming and OpenAI-compatible API.

Endpoints:
- POST /v1/completions  — generate text with token streaming (SSE)
- GET  /v1/models       — list available models
- GET  /metrics          — Prometheus-format metrics
- GET  /health           — health check
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .engine import ModelEngine
from .kv_cache import KVCachePool
from .metrics import metrics
from .scheduler import ContinuousBatchScheduler, InferenceRequest

logger = logging.getLogger(__name__)

# --- Configuration ---

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt2")
DEVICE = os.environ.get("DEVICE", "cpu")
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "8"))
KV_CACHE_BLOCKS = int(os.environ.get("KV_CACHE_BLOCKS", "256"))
KV_BLOCK_SIZE = int(os.environ.get("KV_BLOCK_SIZE", "16"))

# --- Global state ---

engine: ModelEngine
scheduler: ContinuousBatchScheduler
kv_cache: KVCachePool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and start scheduler on startup."""
    global engine, scheduler, kv_cache

    engine = ModelEngine(model_name=MODEL_NAME, device=DEVICE)
    engine.load()

    kv_cache = KVCachePool(
        num_blocks=KV_CACHE_BLOCKS,
        block_size=KV_BLOCK_SIZE,
        num_heads=engine.num_heads,
        head_dim=engine.head_dim,
        device=DEVICE,
    )

    scheduler = ContinuousBatchScheduler(
        engine=engine,
        kv_cache=kv_cache,
        max_batch_size=MAX_BATCH_SIZE,
    )
    scheduler.start()
    logger.info("Server ready — model=%s, device=%s, max_batch=%d, kv_blocks=%d",
                MODEL_NAME, DEVICE, MAX_BATCH_SIZE, KV_CACHE_BLOCKS)
    yield
    await scheduler.stop()


app = FastAPI(
    title="inference-engine",
    description="Mini LLM inference server with continuous batching",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Request/Response schemas ---

class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = True
    priority: int = Field(default=0, ge=0, le=10)


class CompletionChoice(BaseModel):
    text: str
    finish_reason: str | None = None


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: dict | None = None


# --- Endpoints ---

@app.post("/v1/completions")
async def create_completion(req: CompletionRequest):
    """Generate a text completion. Supports SSE streaming."""
    request_id = f"cmpl-{uuid.uuid4().hex[:12]}"

    inference_req = InferenceRequest(
        request_id=request_id,
        prompt=req.prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        priority=req.priority,
    )
    await scheduler.submit(inference_req)

    if req.stream:
        return StreamingResponse(
            _stream_tokens(request_id, inference_req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": request_id,
            },
        )
    else:
        # Non-streaming: collect all tokens
        tokens: list[str] = []
        while True:
            token = await asyncio.wait_for(
                inference_req.token_queue.get(), timeout=inference_req.timeout_s
            )
            if token is None:
                break
            tokens.append(token)

        return CompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=MODEL_NAME,
            choices=[CompletionChoice(
                text="".join(tokens),
                finish_reason="stop" if inference_req.generated_ids and
                    inference_req.generated_ids[-1] == engine.tokenizer.eos_token_id
                    else "length",
            )],
            usage={
                "prompt_tokens": len(inference_req.input_ids),
                "completion_tokens": len(inference_req.generated_ids),
                "total_tokens": len(inference_req.input_ids) + len(inference_req.generated_ids),
            },
        )


async def _stream_tokens(request_id: str, req: InferenceRequest):
    """SSE generator — yields tokens as server-sent events."""
    try:
        while True:
            try:
                token = await asyncio.wait_for(req.token_queue.get(), timeout=req.timeout_s)
            except asyncio.TimeoutError:
                # Send error event
                data = json.dumps({"error": "timeout"})
                yield f"data: {data}\n\n"
                break

            if token is None:
                # Send final event with finish reason
                finish_reason = "stop" if (
                    req.generated_ids
                    and req.generated_ids[-1] == engine.tokenizer.eos_token_id
                ) else "length"
                data = json.dumps({
                    "id": request_id,
                    "object": "text_completion",
                    "choices": [{"text": "", "finish_reason": finish_reason}],
                })
                yield f"data: {data}\n\n"
                yield "data: [DONE]\n\n"
                break

            data = json.dumps({
                "id": request_id,
                "object": "text_completion",
                "choices": [{"text": token, "finish_reason": None}],
            })
            yield f"data: {data}\n\n"
    except asyncio.CancelledError:
        await scheduler.cancel(request_id)


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def get_metrics():
    """Prometheus-format metrics endpoint."""
    return metrics.to_prometheus()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "kv_cache": kv_cache.stats(),
    }
