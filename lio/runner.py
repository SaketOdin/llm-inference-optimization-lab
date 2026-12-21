"""Benchmark orchestration: run the enabled experiments of a suite and assemble one report."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime

import structlog

from lio import hardware
from lio.container import EngineFactory, build_engine, resolve_path
from lio.domain import BenchmarkReport, NotRunHere, VariantResult
from lio.experiments import batching, context, kv_cache, quantization, speculative
from lio.experiments.common import RunContext
from lio.quality import load_qa
from lio.suite import SuiteConfig

log = structlog.get_logger()

Experiment = Callable[[RunContext], list[VariantResult]]
EXPERIMENTS: dict[str, Experiment] = {
    quantization.NAME: quantization.run,
    batching.NAME: batching.run,
    kv_cache.NAME: kv_cache.run,
    speculative.NAME: speculative.run,
    context.NAME: context.run,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def run_suite(
    suite: SuiteConfig,
    *,
    suite_path: str = "",
    factory: EngineFactory | None = None,
    only: list[str] | None = None,
) -> BenchmarkReport:
    seed_everything(suite.seed)
    if suite.threads > 0:
        try:
            import torch

            torch.set_num_threads(suite.threads)
        except ImportError:
            pass
    ctx = RunContext(
        suite=suite,
        factory=factory or build_engine,
        qa_items=load_qa(resolve_path(suite.quality.qa_path), suite.quality.qa_limit),
        ppl_text=resolve_path(suite.quality.ppl_path).read_text(encoding="utf-8"),
    )
    report = BenchmarkReport(
        run_id=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        suite=suite.name,
        seed=suite.seed,
        hardware=hardware.collect(),
        settings={
            "suite_path": suite_path,
            "warmup": suite.warmup,
            "repeats": suite.repeats,
            "max_new_tokens": suite.max_new_tokens,
            "base_model": suite.base_model,
            "threads": suite.threads,
        },
    )
    exps = suite.experiments
    enabled = {name: getattr(exps, name).enabled for name in EXPERIMENTS}
    for name, fn in EXPERIMENTS.items():
        if not enabled[name] or (only and name not in only):
            continue
        t0 = time.perf_counter()
        log.info("experiment.start", experiment=name)
        try:
            rows = fn(ctx)
        except NotRunHere as exc:
            rows = [VariantResult(experiment=name, variant="*", status="not_run", reason=str(exc))]
        except Exception as exc:  # noqa: BLE001 - keep the other experiments' results
            log.exception("experiment.error", experiment=name)
            rows = [VariantResult(experiment=name, variant="*", status="error", reason=repr(exc)[:500])]
        report.results.extend(rows)
        report.notes.append(f"{name}: {time.perf_counter() - t0:.1f}s wall")
        log.info("experiment.done", experiment=name, seconds=round(time.perf_counter() - t0, 1))
    report.notes.extend(ctx.notes)
    return report
