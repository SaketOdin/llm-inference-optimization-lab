"""FastAPI mini-server serving the best CPU configuration, with Prometheus metrics.

One model, one lock: CPU generation is compute-bound, so requests are serialised rather than
oversubscribing cores (see the batching experiment for why naive concurrency does not help here).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from lio.config import Settings, get_settings
from lio.container import build_serving_engine
from lio.domain import ChatPrompt
from lio.observability import (
    CACHED_PREFIX_TOKENS,
    DECODE_TPS,
    IN_FLIGHT,
    LATENCY,
    PROMPT_TOKENS,
    REQUESTS,
    TOKENS,
    TTFT,
)
from lio.ports import InferenceEngine

log = structlog.get_logger()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    system: str | None = None  # None = the server's system prompt (prefix-cached)
    max_new_tokens: int = Field(default=64, ge=1, le=1024)


class GenerateResponse(BaseModel):
    text: str
    engine: str
    prompt_tokens: int
    new_tokens: int
    cached_prefix_tokens: int
    ttft_s: float
    latency_s: float
    decode_tps: float


def create_app(settings: Settings | None = None, engine: InferenceEngine | None = None) -> FastAPI:
    settings = settings or get_settings()
    state: dict[str, InferenceEngine] = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["engine"] = engine or await asyncio.to_thread(build_serving_engine, settings)
        log.info("engine.ready", engine=state["engine"].info.name)
        yield
        state["engine"].close()

    app = FastAPI(title="llm-inference-optimization-lab", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        if "engine" not in state:
            raise HTTPException(503, "engine loading")
        return {"status": "ready", "engine": state["engine"].info.name}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def _run(req: GenerateRequest) -> GenerateResponse:
        eng = state["engine"]
        system = settings.serve_system_prompt if req.system is None else req.system
        max_new = min(req.max_new_tokens, settings.serve_max_new_tokens)
        with lock:
            out = eng.generate(ChatPrompt(system=system, user=req.prompt), max_new)
        cached = int(out.extra.get("cached_prefix_tokens", 0))
        return GenerateResponse(
            text=out.text,
            engine=eng.info.name,
            prompt_tokens=out.prompt_tokens,
            new_tokens=out.new_tokens,
            cached_prefix_tokens=cached,
            ttft_s=out.ttft_s,
            latency_s=out.total_s,
            decode_tps=out.decode_tps,
        )

    @app.post("/v1/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest) -> GenerateResponse:
        if "engine" not in state:
            raise HTTPException(503, "engine loading")
        IN_FLIGHT.inc()
        try:
            res = await asyncio.to_thread(_run, req)
        except Exception as exc:
            REQUESTS.labels("error").inc()
            log.exception("generate.error")
            raise HTTPException(500, "generation failed") from exc
        finally:
            IN_FLIGHT.dec()
        REQUESTS.labels("ok").inc()
        TTFT.observe(res.ttft_s)
        LATENCY.observe(res.latency_s)
        TOKENS.inc(res.new_tokens)
        PROMPT_TOKENS.inc(res.prompt_tokens)
        CACHED_PREFIX_TOKENS.inc(res.cached_prefix_tokens)
        if res.decode_tps > 0:
            DECODE_TPS.observe(res.decode_tps)
        return res

    return app
