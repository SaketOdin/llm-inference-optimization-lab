"""Context length: how prefill time (TTFT), decode speed and memory scale with prompt length."""

from __future__ import annotations

from typing import Any

from lio.domain import VariantResult
from lio.experiments.common import RunContext, log, speed_metrics, timed_runs
from lio.metrics import PeakRSS
from lio.suite import VariantSpec

NAME = "context"


def build_prompt(engine: Any, text: str, n_tokens: int) -> str:
    """A raw prompt of about ``n_tokens`` tokens made by repeating ``text``."""
    words = text.split()
    out: list[str] = []
    i = 0
    while True:
        out.append(words[i % len(words)])
        i += 1
        if i % 32 == 0 and engine.count_tokens(" ".join(out)) >= n_tokens:
            break
    # trim to the target length
    while len(out) > 1 and engine.count_tokens(" ".join(out)) > n_tokens:
        out = out[: -max(1, (engine.count_tokens(" ".join(out)) - n_tokens) // 2)]
    return " ".join(out)


def kv_cache_mb(engine: Any, n_tokens: int) -> float | None:
    """Theoretical KV-cache size: 2 (K,V) x layers x kv_heads x head_dim x tokens x bytes."""
    model = getattr(engine, "model", None)
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    try:
        layers = cfg.num_hidden_layers
        heads = cfg.num_attention_heads
        kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        bytes_per = 2 if getattr(engine, "precision", "fp32") == "bf16" else 4
        return float(2 * layers * kv_heads * head_dim * n_tokens * bytes_per / 2**20)
    except (AttributeError, TypeError):
        return None


def run(ctx: RunContext) -> list[VariantResult]:
    cfg = ctx.suite.experiments.context
    s = ctx.suite
    engine = ctx.factory(VariantSpec(name="hf-fp32", kind="hf"), s)
    rows: list[VariantResult] = []
    xs: list[float] = []
    ttft: list[float] = []
    mem: list[float] = []
    try:
        for n in cfg.lengths:
            prompt = build_prompt(engine, ctx.ppl_text, n)
            log.info("context.length", target=n)
            with PeakRSS() as rss:
                runs = timed_runs(engine, prompt, cfg.max_new_tokens, warmup=s.warmup, repeats=s.repeats)
            m = speed_metrics(runs)
            m |= {
                "peak_rss_mb": rss.peak_mb,
                "rss_delta_mb": rss.delta_mb,
                "kv_cache_mb_theoretical": kv_cache_mb(engine, int(m["prompt_tokens"] or n)),
            }
            xs.append(float(m["prompt_tokens"] or n))
            ttft.append(float(m["ttft_s_p50"] or 0.0))
            mem.append(rss.peak_mb)
            rows.append(
                VariantResult(
                    experiment=NAME,
                    variant=f"ctx-{n}",
                    status="ok",
                    engine=engine.info,
                    params={"target_tokens": n},
                    metrics=m,
                )
            )
    finally:
        engine.close()
    rows.append(
        VariantResult(
            experiment=NAME,
            variant="ctx-curve",
            status="ok",
            series={"prompt_tokens": xs, "ttft_s_p50": ttft, "peak_rss_mb": mem},
        )
    )
    return rows
