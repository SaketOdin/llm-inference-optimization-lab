from __future__ import annotations

import pytest

from lio.container import resolve_path
from lio.domain import NotRunHere
from lio.engines.fake import FakeEngine
from lio.ports import InferenceEngine
from lio.suite import SuiteConfig, VariantSpec, load_suite


def fake_factory(spec: VariantSpec, suite: SuiteConfig) -> InferenceEngine:
    """Every CPU kind becomes a deterministic FakeEngine; GPU kinds behave as on a CPU-only box."""
    if spec.kind in ("bnb4", "gptq", "awq", "vllm"):
        raise NotRunHere("requires a CUDA GPU; none detected (CPU-only machine)")
    return FakeEngine(spec.name)


@pytest.fixture
def smoke_suite() -> SuiteConfig:
    return load_suite(resolve_path("configs/suites/smoke.yaml"))
