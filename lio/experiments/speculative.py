"""Speculative decoding on CPU: draft-model assisted generation and prompt-lookup decoding.

Reports the honest outcome, including slowdowns: on CPU the target model's forward pass for k
draft tokens costs far more than one decode step (no idle compute to soak up the verification), so
speedups are typically small or negative (see docs/adr/0003-speculative-decoding-on-cpu.md).

Greedy speculative decoding should reproduce the baseline output; ``output_match_rate`` checks it.
"""

from __future__ import annotations

from typing import Any

from lio.domain import ChatPrompt, GenerationResult, VariantResult
from lio.experiments.common import RunContext, log, speed_metrics
from lio.suite import VariantSpec

NAME = "speculative"

GROUNDED_DOC = (
    "Order 4471 was placed on 3 March by Priya Nair. It contains a USB-C dock, two HDMI cables and "
    "a 27-inch monitor. The dock was delivered on 6 March; the monitor is back-ordered until 20 March. "
    "The customer asked for the cables to be shipped together with the monitor."
)

PROMPTS = {
    # open-ended: little overlap with the prompt, depends on the draft model's predictions
    "open": ChatPrompt(
        system="You are a helpful assistant.", user="Write a short paragraph explaining what a CPU cache is."
    ),
    # input-grounded: the answer copies spans from the prompt, which favours prompt-lookup drafts
    "grounded": ChatPrompt(
        system="You are a helpful assistant.",
        user=f"Rewrite this note as a bulleted list, keeping the wording:\n{GROUNDED_DOC}",
    ),
}


def _set(engine: Any, assistant: Any, lookup: int | None, num_assistant: int | None) -> None:
    engine.assistant = assistant
    engine.prompt_lookup_tokens = lookup
    engine.num_assistant_tokens = num_assistant


def run(ctx: RunContext) -> list[VariantResult]:
    cfg = ctx.suite.experiments.speculative
    s = ctx.suite
    target = cfg.target or s.base_model
    engine: Any = ctx.factory(VariantSpec(name="target", kind="hf", model=target), s)
    rows: list[VariantResult] = []
    try:
        if not hasattr(engine, "assistant"):
            return [
                VariantResult(
                    experiment=NAME,
                    variant="speculative",
                    status="not_run",
                    reason=f"{engine.info.backend} adapter does not expose assisted generation",
                )
            ]
        draft_model = None
        if cfg.draft:
            draft_model = ctx.factory(VariantSpec(name="draft", kind="hf", model=cfg.draft), s)
        variants: list[tuple[str, Any, int | None]] = [("baseline", None, None)]
        if draft_model is not None:
            variants.append((f"draft:{cfg.draft}", getattr(draft_model, "model", None), None))
        if cfg.prompt_lookup_tokens:
            variants.append((f"prompt-lookup:{cfg.prompt_lookup_tokens}", None, cfg.prompt_lookup_tokens))
        baseline: dict[str, list[GenerationResult]] = {}
        base_tps: dict[str, float] = {}
        for label, assistant, lookup in variants:
            _set(engine, assistant, lookup, cfg.num_assistant_tokens)
            for kind, prompt in PROMPTS.items():
                log.info("spec.variant", variant=label, prompt=kind)
                for _ in range(s.warmup):
                    engine.generate(prompt, cfg.max_new_tokens)
                runs = [engine.generate(prompt, cfg.max_new_tokens) for _ in range(s.repeats)]
                m = speed_metrics(runs)
                q: dict[str, float | None] = {}
                acc = [r.extra["acceptance_rate"] for r in runs if "acceptance_rate" in r.extra]
                if acc:
                    m["acceptance_rate"] = sum(acc) / len(acc)
                    m["accepted_per_verify_step"] = sum(r.extra["draft_accepted"] for r in runs) / max(
                        sum(r.extra["verify_steps"] for r in runs), 1
                    )
                if label == "baseline":
                    baseline[kind] = runs
                    base_tps[kind] = float(m["e2e_tps_mean"] or 0.0)
                else:
                    q["output_match_rate"] = sum(
                        a.text == b.text for a, b in zip(runs, baseline[kind], strict=True)
                    ) / len(runs)
                    m["speedup_vs_baseline"] = (
                        float(m["e2e_tps_mean"] or 0.0) / base_tps[kind] if base_tps.get(kind) else None
                    )
                rows.append(
                    VariantResult(
                        experiment=NAME,
                        variant=f"{label} [{kind}]",
                        status="ok",
                        engine=engine.info,
                        params={
                            "target": target,
                            "technique": label,
                            "prompt_kind": kind,
                            "max_new_tokens": cfg.max_new_tokens,
                        },
                        metrics=m,
                        quality=q,
                    )
                )
        if draft_model is not None:
            draft_model.close()
    finally:
        _set(engine, None, None, None)
        engine.close()
    return rows
