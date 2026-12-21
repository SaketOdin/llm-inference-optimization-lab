"""Quantization / precision: speed, memory and size vs quality, one row per variant.

The first variant that runs successfully is the quality baseline; every other row reports deltas
against it (perplexity %, QA accuracy points, answer agreement).
"""

from __future__ import annotations

import math

from lio.domain import ChatPrompt, NotRunHere, VariantResult
from lio.experiments.common import RunContext, Timer, log, speed_metrics, timed_runs
from lio.metrics import PeakRSS
from lio.quality import agreement, qa_accuracy

NAME = "quantization"


def run(ctx: RunContext) -> list[VariantResult]:
    cfg = ctx.suite.experiments.quantization
    s = ctx.suite
    prompt = ChatPrompt(system="You are a helpful assistant.", user=cfg.prompt)
    rows: list[VariantResult] = []
    base_preds: list[str] | None = None
    base_ppl: float | None = None
    base_acc: float | None = None
    for spec in cfg.variants:
        log.info("variant.start", experiment=NAME, variant=spec.name)
        params = spec.model_dump(exclude_defaults=True)
        try:
            with PeakRSS() as mem:
                with Timer() as load:
                    engine = ctx.factory(spec, s)
                try:
                    runs = timed_runs(engine, prompt, s.max_new_tokens, warmup=s.warmup, repeats=s.repeats)
                    ppl = engine.perplexity(ctx.ppl_text, s.quality.ppl_max_tokens)
                    acc, preds = qa_accuracy(engine, ctx.qa_items)
                finally:
                    info = engine.info
                    engine.close()
        except NotRunHere as exc:
            rows.append(
                VariantResult(
                    experiment=NAME, variant=spec.name, status="not_run", reason=str(exc), params=params
                )
            )
            continue
        except Exception as exc:  # noqa: BLE001 - one broken variant must not kill the suite
            log.warning("variant.error", variant=spec.name, error=repr(exc))
            rows.append(
                VariantResult(
                    experiment=NAME, variant=spec.name, status="error", reason=repr(exc)[:500], params=params
                )
            )
            continue
        metrics = speed_metrics(runs)
        metrics |= {
            "load_s": load.s,
            "peak_rss_mb": mem.peak_mb,
            "rss_delta_mb": mem.delta_mb,
            "size_mb": info.size_on_disk_bytes / 2**20 if info.size_on_disk_bytes else None,
        }
        quality: dict[str, float | None] = {"perplexity": ppl, "qa_accuracy": acc}
        if base_preds is None:
            base_preds, base_ppl, base_acc = preds, ppl, acc
        quality["qa_agreement_vs_baseline"] = agreement(preds, base_preds)
        quality["ppl_delta_pct"] = (
            100 * (ppl - base_ppl) / base_ppl if base_ppl and math.isfinite(ppl) else None
        )
        quality["qa_accuracy_delta"] = acc - base_acc if base_acc is not None else None
        rows.append(
            VariantResult(
                experiment=NAME,
                variant=spec.name,
                status="ok",
                engine=info,
                params=params,
                metrics=metrics,
                quality=quality,
            )
        )
    return rows
