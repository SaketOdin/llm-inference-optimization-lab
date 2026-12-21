"""Composition root: the only place that knows which adapter implements which port."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from lio.config import Settings
from lio.domain import NotRunHere
from lio.engines.fake import FakeEngine
from lio.ports import InferenceEngine
from lio.suite import SuiteConfig, VariantSpec

ROOT = Path(__file__).resolve().parents[1]

EngineFactory = Callable[[VariantSpec, SuiteConfig], InferenceEngine]


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else ROOT / path


def build_engine(spec: VariantSpec, suite: SuiteConfig) -> InferenceEngine:
    """Build the adapter for one variant. Raises :class:`NotRunHere` when unavailable on this box."""
    model = spec.model or suite.base_model
    if spec.kind == "fake":
        return FakeEngine(spec.name)
    if spec.kind == "hf":
        from lio.engines.hf import HFEngine

        return HFEngine(model, name=spec.name, precision=spec.precision, threads=suite.threads)
    if spec.kind == "gguf":
        from lio.engines.llamacpp import LlamaCppEngine, resolve_gguf

        try:
            import llama_cpp  # noqa: F401
        except ImportError as exc:
            raise NotRunHere(f"llama-cpp-python not installed: {exc}") from exc
        if not spec.repo or not spec.file:
            raise ValueError(f"gguf variant {spec.name} needs repo and file")
        return LlamaCppEngine(
            resolve_gguf(spec.repo, spec.file),
            name=spec.name,
            model_id=f"{spec.repo}/{spec.file}",
            precision=spec.precision,
            threads=suite.threads,
        )
    if spec.kind == "bnb4":
        from lio.engines.gpu import bnb_4bit_engine

        return bnb_4bit_engine(model, name=spec.name)
    if spec.kind in ("gptq", "awq"):
        from lio.engines.gpu import prequantized_engine

        return prequantized_engine(model, name=spec.name, precision=spec.precision)
    if spec.kind == "vllm":
        from lio.engines.gpu import VLLMEngine

        return VLLMEngine(model, name=spec.name, engine_args=spec.engine_args)
    raise ValueError(f"unknown engine kind {spec.kind}")


@dataclass
class Container:
    settings: Settings
    engine_factory: EngineFactory = field(default=build_engine)


def build_container(settings: Settings, *, engine_factory: EngineFactory | None = None) -> Container:
    return Container(settings=settings, engine_factory=engine_factory or build_engine)


def build_serving_engine(settings: Settings) -> InferenceEngine:
    """Engine for the FastAPI server: the best CPU config from the benchmark, or the fake engine."""
    if settings.serve_engine == "fake":
        return FakeEngine("serve-fake")
    from lio.engines.hf import HFEngine

    engine = HFEngine(
        settings.serve_model,
        name=f"serve-hf-{settings.serve_precision}",
        precision=settings.serve_precision,
        threads=settings.torch_threads,
        measure_size=False,
    )
    if settings.serve_prefix_cache:
        engine.warm_prefix(settings.serve_system_prompt)
    return engine
