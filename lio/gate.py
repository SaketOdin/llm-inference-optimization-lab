"""Evaluation gate for CI: is the report well-formed and physically sane?

Deliberately NO performance thresholds: CI hardware varies run to run. The gate checks invariants
that hold on any machine (TTFT <= latency, p50 <= p95, positive throughput, finite perplexity,
accuracy in [0, 1], reasons for skipped rows, simulated rows flagged, and no GPU numbers on a
machine without a GPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from lio.domain import BenchmarkReport

EPS = 1e-6


@dataclass
class GateResult:
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def check_report(
    rep: BenchmarkReport,
    *,
    required: list[str] | None = None,
    out_dir: str | Path | None = None,
    require_charts: bool = False,
) -> GateResult:
    g = GateResult()
    hw = rep.hardware
    if not hw.cpu_model or hw.cpu_model == "unknown":
        g.warnings.append("hardware.cpu_model is unknown")
    if not hw.os or not hw.python:
        g.failures.append("hardware record is missing os/python")
    if not rep.results:
        g.failures.append("report has no results")

    for exp in required or []:
        rows = rep.by_experiment(exp)
        if not rows:
            g.failures.append(f"required experiment '{exp}' missing")
        elif not any(r.status == "ok" for r in rows):
            g.failures.append(f"required experiment '{exp}' has no successful rows")

    for r in rep.results:
        tag = f"{r.experiment}/{r.variant}"
        if r.status != "ok":
            if not r.reason:
                g.failures.append(f"{tag}: status {r.status} without a reason")
            if r.status == "error":
                g.warnings.append(f"{tag}: error: {r.reason[:120]}")
            continue
        if r.variant.startswith("sim-") and not r.simulated:
            g.failures.append(f"{tag}: simulation row not flagged simulated=True")
        if r.engine and r.engine.device != "cpu" and hw.gpu == "none":
            g.failures.append(f"{tag}: claims a {r.engine.device} measurement on a machine without a GPU")
        m = r.metrics
        for key, val in m.items():
            if val is not None and (math.isnan(val) or math.isinf(val)):
                g.failures.append(f"{tag}: metric {key} is not finite")
        for prefix in ("ttft_s", "latency_s", "decode_tps", "e2e_tps", "throughput_tps"):
            p50, p95 = m.get(f"{prefix}_p50"), m.get(f"{prefix}_p95")
            if p50 is not None and p95 is not None and p50 > p95 + EPS:
                g.failures.append(f"{tag}: {prefix} p50 {p50:.4f} > p95 {p95:.4f}")
            lo, hi = m.get(f"{prefix}_min"), m.get(f"{prefix}_max")
            if lo is not None and hi is not None and lo > hi + EPS:
                g.failures.append(f"{tag}: {prefix} min > max")
        ttft, lat = m.get("ttft_s_p50"), m.get("latency_s_p50")
        if ttft is not None and lat is not None and ttft > lat + EPS:
            g.failures.append(f"{tag}: TTFT p50 {ttft:.4f}s > latency p50 {lat:.4f}s")
        for key in ("e2e_tps_mean", "throughput_tps_p50"):
            v = m.get(key)
            if v is not None and v <= 0:
                g.failures.append(f"{tag}: {key} must be > 0 (got {v})")
        if (sz := m.get("size_mb")) is not None and sz <= 0:
            g.failures.append(f"{tag}: size_mb must be > 0")
        ppl = r.quality.get("perplexity")
        if ppl is not None and (not math.isfinite(ppl) or ppl < 1.0):
            g.failures.append(f"{tag}: perplexity {ppl} is not a finite value >= 1")
        acc = r.quality.get("qa_accuracy")
        if acc is not None and not 0.0 <= acc <= 1.0:
            g.failures.append(f"{tag}: qa_accuracy {acc} outside [0, 1]")
        match = r.quality.get("output_match_rate")
        if match is not None and match < 1.0:
            g.warnings.append(
                f"{tag}: greedy output differs from reference in {1 - match:.0%} of runs "
                "(numerics; see ADR 0003)"
            )
        for name, xs in r.series.items():
            if any(not math.isfinite(x) for x in xs):
                g.failures.append(f"{tag}: series {name} has non-finite values")

    if out_dir is not None:
        out = Path(out_dir)
        for name in ("report.json", "report.md"):
            if not (out / name).is_file() or (out / name).stat().st_size == 0:
                g.failures.append(f"missing or empty {out / name}")
        if require_charts and not list(out.glob("*.png")):
            g.failures.append(f"no PNG charts in {out}")
    return g
