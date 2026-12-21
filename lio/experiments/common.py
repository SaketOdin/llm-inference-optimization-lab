"""Shared timing loop and context passed to every experiment."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import structlog

from lio.container import EngineFactory
from lio.domain import ChatPrompt, GenerationResult
from lio.metrics import summarize
from lio.ports import InferenceEngine
from lio.quality import QAItem
from lio.suite import SuiteConfig

log = structlog.get_logger()


@dataclass
class RunContext:
    suite: SuiteConfig
    factory: EngineFactory
    qa_items: list[QAItem]
    ppl_text: str
    notes: list[str] = field(default_factory=list)


def timed_runs(
    engine: InferenceEngine,
    prompt: ChatPrompt | str,
    max_new_tokens: int,
    *,
    warmup: int,
    repeats: int,
    fixed_length: bool = True,
) -> list[GenerationResult]:
    """``warmup`` discarded calls, then ``repeats`` measured calls."""
    for _ in range(warmup):
        engine.generate(prompt, max_new_tokens, fixed_length=fixed_length)
    return [engine.generate(prompt, max_new_tokens, fixed_length=fixed_length) for _ in range(repeats)]


def speed_metrics(results: list[GenerationResult]) -> dict[str, float | None]:
    m: dict[str, float | None] = {}
    m |= summarize([r.ttft_s for r in results], "ttft_s")
    m |= summarize([r.total_s for r in results], "latency_s")
    m |= summarize([r.decode_tps for r in results], "decode_tps")
    m |= summarize([r.e2e_tps for r in results], "e2e_tps")
    m["new_tokens_mean"] = sum(r.new_tokens for r in results) / len(results) if results else None
    m["prompt_tokens"] = float(results[0].prompt_tokens) if results else None
    return m


class Timer:
    def __enter__(self) -> Timer:
        self.t0 = time.perf_counter()
        self.s = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.s = time.perf_counter() - self.t0
