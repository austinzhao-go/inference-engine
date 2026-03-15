"""Integration tests for the FastAPI server.

These tests start the full server (model + scheduler) and test the HTTP API.
The module-scoped lifespan fixture loads the model once for all tests.
"""

import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

from src.server import app


@pytest.fixture(scope="module", autouse=True)
async def _start_app():
    """Manually run the app lifespan so globals are initialized."""
    from src.server import lifespan
    async with lifespan(app):
        yield


@pytest.fixture(scope="module")
async def client():
    """Create a test client."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "kv_cache" in data


@pytest.mark.asyncio
async def test_models(client):
    resp = await client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1


@pytest.mark.asyncio
async def test_metrics(client):
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert "inference_requests_total" in resp.text


@pytest.mark.asyncio
async def test_completion_non_streaming(client):
    """Test non-streaming completion via direct scheduler interaction."""
    import src.server as srv
    from src.scheduler import InferenceRequest

    request_id = "test-non-stream"
    req = InferenceRequest(
        request_id=request_id,
        prompt="Hello",
        max_tokens=5,
        temperature=0.0,
    )
    await srv.scheduler.submit(req)

    # Manually drive the scheduler (background task may not interleave with ASGI)
    for _ in range(10):
        await srv.scheduler._admit_requests()
        if srv.scheduler._running:
            await srv.scheduler._step()
        await asyncio.sleep(0)

    # Collect tokens
    tokens = []
    while not req.token_queue.empty():
        t = req.token_queue.get_nowait()
        if t is None:
            break
        tokens.append(t)

    assert len(tokens) > 0, "Should have generated at least one token"
    assert req.num_generated > 0


@pytest.mark.asyncio
async def test_completion_streaming_via_api(client):
    """Test that the streaming endpoint returns valid SSE events."""
    # Use a very short generation to make the test fast
    async with client.stream("POST", "/v1/completions", json={
        "prompt": "Hi",
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": True,
    }, timeout=60.0) as resp:
        # The streaming response starts immediately (status 200)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
