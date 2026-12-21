"""Batching: measured static batches on CPU, then a calibrated static-vs-continuous simulation.

1. **Measured** (``static-measured``): for each batch size b, time a 1-token run (≈ prefill) and an
   N-token run. Throughput = b*N / latency. Per-step decode cost = (t_N - t_1) / (N - 1).
2. **Simulated** (``sim-static`` / ``sim-continuous``): feed those measured costs into
   :mod:`lio.simulate` under Poisson load. Rows are flagged ``simulated=True``.
3. **vLLM** (``vllm``): GPU adapter, reported as ``not_run`` on CPU.
"""

from __future__ import annotations

from lio.domain import ChatPrompt, NotRunHere, VariantResult
from lio.experiments.common import RunContext, log
from lio.metrics import percentile, summarize
from lio.ports import InferenceEngine
from lio.simulate import CostCurve, make_requests, simulate_continuous, simulate_static
from lio.suite import VariantSpec

NAME = "batching"

_USERS = [
    "Summarise the benefits of unit tests.",
    "Give one tip for writing clear emails.",
    "What is a hash map used for?",
    "Name a good habit for code reviews.",
    "Why do databases use indexes?",
    "Explain latency in one sentence.",
    "What does a load balancer do?",
    "Describe caching to a beginner.",
]


def _prompts(b: int) -> list[ChatPrompt]:
    return [ChatPrompt(system="You are a helpful assistant.", user=_USERS[i % len(_USERS)]) for i in range(b)]


def _measure(
    engine: InferenceEngine, ctx: RunContext, label: str
) -> tuple[list[VariantResult], dict[int, float], dict[int, float]]:
    cfg = ctx.suite.experiments.batching
    s = ctx.suite
    n = s.max_new_tokens
    rows: list[VariantResult] = []
    step: dict[int, float] = {}
    prefill: dict[int, float] = {}
    tput: list[float] = []
    lat: list[float] = []
    for b in cfg.batch_sizes:
        log.info("batch.measure", engine=label, b=b)
        for _ in range(max(s.warmup, 1)):  # warm each shape: first calls at a new batch size are slow
            engine.generate_batch(_prompts(b), n)
        t1 = [engine.generate_batch(_prompts(b), 1).total_s for _ in range(s.repeats)]
        runs = [engine.generate_batch(_prompts(b), n) for _ in range(s.repeats)]
        m = summarize([r.total_s for r in runs], "latency_s") | summarize(
            [r.throughput_tps for r in runs], "throughput_tps"
        )
        p50_1 = percentile(t1, 50)
        p50_n = float(m["latency_s_p50"] or 0.0)
        step[b] = max((p50_n - p50_1) / max(n - 1, 1), 1e-6)
        prefill[b] = p50_1
        m |= {"prefill_s_p50": p50_1, "decode_step_s": step[b]}
        tput.append(float(m["throughput_tps_p50"] or 0.0))
        lat.append(p50_n)
        rows.append(
            VariantResult(
                experiment=NAME,
                variant=f"{label}-b{b}",
                status="ok",
                engine=engine.info,
                params={"batch_size": b, "new_tokens": n},
                metrics=m,
            )
        )
    rows.append(
        VariantResult(
            experiment=NAME,
            variant=f"{label}-curve",
            status="ok",
            engine=engine.info,
            params={"new_tokens": n},
            series={
                "batch_size": [float(b) for b in cfg.batch_sizes],
                "throughput_tps": tput,
                "latency_s": lat,
            },
        )
    )
    return rows, step, prefill


def run(ctx: RunContext) -> list[VariantResult]:
    cfg = ctx.suite.experiments.batching
    s = ctx.suite
    engine = ctx.factory(VariantSpec(name="hf-fp32", kind="hf"), s)
    try:
        rows, step, prefill = _measure(engine, ctx, "static-measured")
    finally:
        engine.close()

    sim = cfg.sim
    step_c, prefill_c = CostCurve(step), CostCurve(prefill)
    for policy in ("static", "continuous"):
        series: dict[str, list[float]] = {
            k: [] for k in ("rate", "throughput_tps", "latency_p50", "latency_p95", "ttft_p50", "ttft_p95")
        }
        for rate in sim.arrival_rates:
            reqs = make_requests(sim.n_requests, rate, sim.output_tokens_min, sim.output_tokens_max, s.seed)
            r = (
                simulate_static(reqs, step_c, prefill_c, sim.max_batch, sim.static_timeout_s, rate)
                if policy == "static"
                else simulate_continuous(reqs, step_c, prefill_c, sim.max_batch, rate)
            )
            series["rate"].append(rate)
            series["throughput_tps"].append(r.throughput_tps)
            series["latency_p50"].append(r.latency_p50)
            series["latency_p95"].append(r.latency_p95)
            series["ttft_p50"].append(r.ttft_p50)
            series["ttft_p95"].append(r.ttft_p95)
        rows.append(
            VariantResult(
                experiment=NAME,
                variant=f"sim-{policy}",
                status="ok",
                simulated=True,
                params=sim.model_dump() | {"calibration_step_s": step, "calibration_prefill_s": prefill},
                metrics={
                    "max_rate_throughput_tps": series["throughput_tps"][-1],
                    "max_rate_latency_p50": series["latency_p50"][-1],
                    "max_rate_latency_p95": series["latency_p95"][-1],
                },
                series=series,
            )
        )

    if cfg.vllm is not None:
        try:
            vllm = ctx.factory(cfg.vllm, s)
        except NotRunHere as exc:
            rows.append(
                VariantResult(
                    experiment=NAME,
                    variant=cfg.vllm.name,
                    status="not_run",
                    reason=str(exc),
                    params=cfg.vllm.model_dump(exclude_defaults=True),
                )
            )
        else:
            try:
                rows += _measure(vllm, ctx, cfg.vllm.name)[0]
            finally:
                vllm.close()
    return rows
