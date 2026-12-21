from __future__ import annotations

from fastapi.testclient import TestClient

from lio.api import create_app
from lio.config import Settings
from lio.engines.fake import FakeEngine


def _client() -> TestClient:
    engine = FakeEngine("serve-fake")
    settings = Settings(serve_engine="fake", serve_max_new_tokens=16)
    engine.warm_prefix(settings.serve_system_prompt)
    return TestClient(create_app(settings, engine=engine))


def test_health_ready_and_metrics() -> None:
    with _client() as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").json()["engine"] == "serve-fake"
        c.post("/v1/generate", json={"prompt": "hello", "max_new_tokens": 4})
        text = c.get("/metrics").text
        assert "lio_requests_total" in text and "lio_ttft_seconds" in text


def test_generate_uses_prefix_cache_and_caps_tokens() -> None:
    with _client() as c:
        r = c.post("/v1/generate", json={"prompt": "Can I return it?", "max_new_tokens": 500})
        assert r.status_code == 200
        body = r.json()
        assert body["new_tokens"] == 16  # capped by serve_max_new_tokens
        assert body["cached_prefix_tokens"] > 0
        assert body["ttft_s"] <= body["latency_s"]
        other = c.post("/v1/generate", json={"prompt": "x", "system": "different system"}).json()
        assert other["cached_prefix_tokens"] == 0


def test_validation() -> None:
    with _client() as c:
        assert c.post("/v1/generate", json={"prompt": ""}).status_code == 422
        assert c.post("/v1/generate", json={"prompt": "x", "max_new_tokens": 0}).status_code == 422
