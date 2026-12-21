"""Prefix (KV) caching for a repeated system prompt: time-to-first-token with vs without reuse.

Both rows run the *same* prompts with greedy decoding; ``output_match_rate`` checks that reusing the
cache does not change the generated text.
"""

from __future__ import annotations

from lio.domain import ChatPrompt, VariantResult
from lio.experiments.common import RunContext, log, speed_metrics
from lio.ports import PrefixCachingEngine
from lio.suite import VariantSpec

NAME = "kv_cache"

POLICY = (
    "You are the support assistant for an online electronics shop. Follow the policy exactly. "
    "Returns are accepted within 30 days if the item is undamaged and includes all accessories. "
    "Opened software and gift cards cannot be returned. Refunds go to the original payment method "
    "within 5 to 7 business days after the warehouse inspects the item. International orders ship "
    "to 40 countries; customs fees are paid by the customer. Never promise delivery dates. "
)


def system_prompt(repeat: int) -> str:
    return " ".join(f"[Section {i + 1}] {POLICY}" for i in range(repeat))


def run(ctx: RunContext) -> list[VariantResult]:
    cfg = ctx.suite.experiments.kv_cache
    s = ctx.suite
    system = system_prompt(cfg.system_prompt_repeat)
    prompts = [ChatPrompt(system=system, user=q) for q in cfg.queries]
    engine = ctx.factory(VariantSpec(name="hf-fp32", kind="hf"), s)
    rows: list[VariantResult] = []
    try:
        if not isinstance(engine, PrefixCachingEngine):
            return [
                VariantResult(
                    experiment=NAME,
                    variant="prefix-cache",
                    status="not_run",
                    reason=f"{engine.info.backend} adapter has no prefix-cache support",
                )
            ]
        engine.clear_prefix_cache()
        for _ in range(s.warmup):
            engine.generate(prompts[0], cfg.max_new_tokens, fixed_length=True)
        cold = [
            engine.generate(p, cfg.max_new_tokens, fixed_length=True)
            for _ in range(s.repeats)
            for p in prompts
        ]
        log.info("kv.cold_done", n=len(cold))
        warm_s = engine.warm_prefix(system)
        for _ in range(s.warmup):
            engine.generate(prompts[0], cfg.max_new_tokens, fixed_length=True)
        warm = [
            engine.generate(p, cfg.max_new_tokens, fixed_length=True)
            for _ in range(s.repeats)
            for p in prompts
        ]
        info = engine.info
    finally:
        engine.close()
    cold_m, warm_m = speed_metrics(cold), speed_metrics(warm)
    match = sum(a.text == b.text for a, b in zip(cold, warm, strict=True)) / len(cold)
    cached = warm[0].extra.get("cached_prefix_tokens", 0)
    params = {
        "system_prompt_tokens_cached": cached,
        "queries": len(prompts),
        "max_new_tokens": cfg.max_new_tokens,
    }
    rows.append(
        VariantResult(
            experiment=NAME,
            variant="no-prefix-cache",
            status="ok",
            engine=info,
            params=params,
            metrics=cold_m,
        )
    )
    c50, w50 = cold_m["ttft_s_p50"], warm_m["ttft_s_p50"]
    warm_m["ttft_speedup_vs_cold"] = (c50 / w50) if c50 and w50 else None
    warm_m["prefix_build_s"] = warm_s
    rows.append(
        VariantResult(
            experiment=NAME,
            variant="prefix-cache",
            status="ok",
            engine=info,
            params=params,
            metrics=warm_m,
            quality={"output_match_rate": match},
        )
    )
    return rows
