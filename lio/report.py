"""Write a benchmark report as JSON (source of truth), Markdown (human summary) and PNG charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lio.cost import ApiPrice, HardwareProfile, cost_markdown, cost_rows
from lio.domain import BenchmarkReport, VariantResult
from lio.hardware import describe

# Default categorical slots, light mode, assigned in fixed order (never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _status_rows(rows: list[VariantResult]) -> list[str]:
    skipped = [r for r in rows if r.status != "ok"]
    if not skipped:
        return []
    return ["", "Not run / errors:", ""] + [f"- `{r.variant}` **{r.status}**: {r.reason}" for r in skipped]


def to_markdown(
    rep: BenchmarkReport,
    profiles: list[HardwareProfile] | None = None,
    apis: list[ApiPrice] | None = None,
    input_ratio: float = 3.0,
) -> str:
    hw = rep.hardware
    md: list[str] = [
        f"# Benchmark report - suite `{rep.suite}`",
        "",
        f"- run id: `{rep.run_id}` ({rep.created_at}), seed {rep.seed}",
        f"- warmup {rep.settings.get('warmup')}, repeats {rep.settings.get('repeats')}, "
        f"max_new_tokens {rep.settings.get('max_new_tokens')}, base model `{rep.settings.get('base_model')}`",
        f"- **hardware:** {describe(hw)}",
        f"- CPU threads used by torch: {hw.torch_threads}; Python build: {hw.python_build}",
        f"- libraries: {', '.join(f'{k} {v}' for k, v in sorted(hw.libraries.items()))}",
        "",
        "All numbers below were measured on the hardware above unless a row says **simulated**.",
    ]

    q = rep.by_experiment("quantization")
    if q:
        md += ["", "## Quantization / precision", ""]
        md += _table(
            [
                "variant",
                "backend",
                "size MB",
                "peak RSS MB",
                "TTFT p50 s",
                "latency p50 s",
                "latency p95 s",
                "decode tok/s p50",
                "perplexity",
                "QA acc",
                "agree vs base",
            ],
            [
                [
                    r.variant,
                    r.engine.backend if r.engine else "-",
                    _fmt(r.metrics.get("size_mb"), 0),
                    _fmt(r.metrics.get("peak_rss_mb"), 0),
                    _fmt(r.metrics.get("ttft_s_p50")),
                    _fmt(r.metrics.get("latency_s_p50")),
                    _fmt(r.metrics.get("latency_s_p95")),
                    _fmt(r.metrics.get("decode_tps_p50"), 1),
                    _fmt(r.quality.get("perplexity")),
                    _fmt(r.quality.get("qa_accuracy")),
                    _fmt(r.quality.get("qa_agreement_vs_baseline")),
                ]
                for r in q
                if r.status == "ok"
            ],
        )
        md += _status_rows(q)

    b = rep.by_experiment("batching")
    if b:
        md += ["", "## Batching", "", "Measured static batches (same prompt set, fixed output length):", ""]
        md += _table(
            ["variant", "batch", "latency p50 s", "throughput tok/s p50", "decode step s", "prefill s"],
            [
                [
                    r.variant,
                    _fmt(r.params.get("batch_size")),
                    _fmt(r.metrics.get("latency_s_p50")),
                    _fmt(r.metrics.get("throughput_tps_p50"), 1),
                    _fmt(r.metrics.get("decode_step_s"), 3),
                    _fmt(r.metrics.get("prefill_s_p50"), 3),
                ]
                for r in b
                if r.status == "ok" and "batch_size" in r.params
            ],
        )
        sims = [r for r in b if r.simulated]
        if sims:
            md += [
                "",
                "**Simulated** static vs continuous batching under Poisson load, calibrated from the "
                "measured step/prefill costs above (not direct measurements):",
                "",
            ]
            rows = []
            for r in sims:
                s = r.series
                for i, rate in enumerate(s.get("rate", [])):
                    rows.append(
                        [
                            r.variant,
                            _fmt(rate),
                            _fmt(s["throughput_tps"][i], 1),
                            _fmt(s["latency_p50"][i]),
                            _fmt(s["latency_p95"][i]),
                            _fmt(s["ttft_p50"][i]),
                            _fmt(s["ttft_p95"][i]),
                        ]
                    )
            md += _table(
                [
                    "policy",
                    "req/s",
                    "throughput tok/s",
                    "latency p50 s",
                    "latency p95 s",
                    "TTFT p50 s",
                    "TTFT p95 s",
                ],
                rows,
            )
        md += _status_rows(b)

    k = rep.by_experiment("kv_cache")
    if k:
        md += ["", "## KV / prefix cache (repeated system prompt)", ""]
        md += _table(
            ["variant", "cached prefix tokens", "TTFT p50 s", "TTFT p95 s", "speedup", "outputs identical"],
            [
                [
                    r.variant,
                    _fmt(r.params.get("system_prompt_tokens_cached")) if r.variant == "prefix-cache" else "0",
                    _fmt(r.metrics.get("ttft_s_p50"), 3),
                    _fmt(r.metrics.get("ttft_s_p95"), 3),
                    _fmt(r.metrics.get("ttft_speedup_vs_cold")),
                    _fmt(r.quality.get("output_match_rate")),
                ]
                for r in k
                if r.status == "ok"
            ],
        )
        md += _status_rows(k)

    sp = rep.by_experiment("speculative")
    if sp:
        md += ["", "## Speculative decoding", ""]
        md += _table(
            [
                "variant",
                "e2e tok/s mean",
                "latency p50 s",
                "acceptance",
                "accepted/step",
                "speedup",
                "output = baseline",
            ],
            [
                [
                    r.variant,
                    _fmt(r.metrics.get("e2e_tps_mean"), 1),
                    _fmt(r.metrics.get("latency_s_p50")),
                    _fmt(r.metrics.get("acceptance_rate")),
                    _fmt(r.metrics.get("accepted_per_verify_step")),
                    _fmt(r.metrics.get("speedup_vs_baseline")),
                    _fmt(r.quality.get("output_match_rate")),
                ]
                for r in sp
                if r.status == "ok"
            ],
        )
        md += _status_rows(sp)

    c = rep.by_experiment("context")
    if c:
        md += ["", "## Context length", ""]
        md += _table(
            [
                "variant",
                "prompt tokens",
                "TTFT p50 s",
                "decode tok/s p50",
                "peak RSS MB",
                "KV cache MB (theory)",
            ],
            [
                [
                    r.variant,
                    _fmt(r.metrics.get("prompt_tokens"), 0),
                    _fmt(r.metrics.get("ttft_s_p50"), 3),
                    _fmt(r.metrics.get("decode_tps_p50"), 1),
                    _fmt(r.metrics.get("peak_rss_mb"), 0),
                    _fmt(r.metrics.get("kv_cache_mb_theoretical"), 1),
                ]
                for r in c
                if r.status == "ok" and r.metrics
            ],
        )
        md += _status_rows(c)

    if profiles:
        md += [
            "",
            "## Cost model",
            "",
            "Measured rows use this run's throughput; `assumed` rows use the throughput typed into "
            "configs/hardware_profiles.yaml and are **not measurements**. All prices are placeholders.",
            "",
        ]
        md += [cost_markdown(cost_rows(rep, profiles), apis or [], input_ratio)]

    if rep.notes:
        md += ["", "## Notes", ""] + [f"- {n}" for n in rep.notes]
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------------------------------- charts
def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )
    return plt


def _finish(fig: Any, title: str, subtitle: str, path: Path) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.905, subtitle, ha="left", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=130)


def write_charts(rep: BenchmarkReport, out: Path) -> list[Path]:
    plt = _plt()
    hw = describe(rep.hardware)
    paths: list[Path] = []

    q = [r for r in rep.by_experiment("quantization") if r.status == "ok"]
    if q:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        names = [r.variant for r in q]
        panels = [
            ("decode tok/s (p50, higher is better)", [r.metrics.get("decode_tps_p50") or 0 for r in q]),
            ("size MB (lower is better)", [r.metrics.get("size_mb") or 0 for r in q]),
            ("perplexity (lower is better)", [r.quality.get("perplexity") or 0 for r in q]),
        ]
        for ax, (label, vals) in zip(axes, panels, strict=True):
            bars = ax.barh(names, vals, color=SERIES[0], height=0.6)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8, color=TEXT)
            ax.set_title(label, fontsize=9, color=TEXT, loc="left")
            ax.invert_yaxis()
            ax.margins(x=0.25)
        _finish(fig, "Quantization: speed, size and quality per variant", hw, out / "quantization.png")
        paths.append(out / "quantization.png")
        plt.close(fig)

    b = rep.by_experiment("batching")
    curve = next((r for r in b if r.variant.endswith("-curve") and r.series), None)
    if curve:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        xs = curve.series["batch_size"]
        axes[0].plot(xs, curve.series["throughput_tps"], marker="o", markersize=6, color=SERIES[0])
        axes[0].set_title("throughput tok/s vs batch size", fontsize=9, loc="left")
        axes[1].plot(xs, curve.series["latency_s"], marker="o", markersize=6, color=SERIES[0])
        axes[1].set_title("per-batch latency s vs batch size", fontsize=9, loc="left")
        for ax in axes:
            ax.set_xlabel("batch size")
            ax.set_xticks(xs)
        _finish(fig, "Static batching (measured)", hw, out / "batching_measured.png")
        paths.append(out / "batching_measured.png")
        plt.close(fig)
    sims = [r for r in b if r.simulated]
    if sims:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for i, r in enumerate(sims):
            s = r.series
            label = r.variant.replace("sim-", "")
            axes[0].plot(s["rate"], s["latency_p95"], marker="o", markersize=6, color=SERIES[i], label=label)
            axes[1].plot(
                s["rate"], s["throughput_tps"], marker="o", markersize=6, color=SERIES[i], label=label
            )
        axes[0].set_title("p95 request latency s", fontsize=9, loc="left")
        axes[1].set_title("throughput tok/s", fontsize=9, loc="left")
        for ax in axes:
            ax.set_xlabel("arrival rate (requests/s)")
        axes[0].legend(fontsize=8)
        _finish(
            fig,
            "SIMULATED: static vs continuous batching (calibrated from measured step costs)",
            hw,
            out / "batching_simulated.png",
        )
        paths.append(out / "batching_simulated.png")
        plt.close(fig)

    k = [r for r in rep.by_experiment("kv_cache") if r.status == "ok"]
    if k:
        fig, ax = plt.subplots(figsize=(5.5, 3))
        bars = ax.barh(
            [r.variant for r in k], [r.metrics.get("ttft_s_p50") or 0 for r in k], color=SERIES[0], height=0.5
        )
        ax.bar_label(bars, fmt="%.3f s", padding=3, fontsize=8)
        ax.invert_yaxis()
        ax.margins(x=0.3)
        ax.set_xlabel("time to first token, p50 (s)")
        _finish(fig, "Prefix (KV) cache: TTFT for a repeated system prompt", hw, out / "kv_cache.png")
        paths.append(out / "kv_cache.png")
        plt.close(fig)

    sp = [r for r in rep.by_experiment("speculative") if r.status == "ok"]
    if sp:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        bars = ax.barh(
            [r.variant for r in sp],
            [r.metrics.get("e2e_tps_mean") or 0 for r in sp],
            color=SERIES[0],
            height=0.6,
        )
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.invert_yaxis()
        ax.margins(x=0.25)
        ax.set_xlabel("end-to-end tok/s (mean)")
        _finish(fig, "Speculative decoding on CPU", hw, out / "speculative.png")
        paths.append(out / "speculative.png")
        plt.close(fig)

    cc = next((r for r in rep.by_experiment("context") if r.series), None)
    if cc:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        xs = cc.series["prompt_tokens"]
        axes[0].plot(xs, cc.series["ttft_s_p50"], marker="o", markersize=6, color=SERIES[0])
        axes[0].set_title("TTFT p50 s (prefill)", fontsize=9, loc="left")
        axes[1].plot(xs, cc.series["peak_rss_mb"], marker="o", markersize=6, color=SERIES[0])
        axes[1].set_title("peak process RSS MB", fontsize=9, loc="left")
        for ax in axes:
            ax.set_xlabel("prompt tokens")
        _finish(fig, "Context length scaling", hw, out / "context.png")
        paths.append(out / "context.png")
        plt.close(fig)
    return paths


def write_report(
    rep: BenchmarkReport,
    out_dir: str | Path,
    *,
    profiles: list[HardwareProfile] | None = None,
    apis: list[ApiPrice] | None = None,
    charts: bool = True,
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    json_path.write_text(json.dumps(rep.model_dump(mode="json"), indent=2), encoding="utf-8")
    md_path = out / "report.md"
    md_path.write_text(to_markdown(rep, profiles, apis), encoding="utf-8")
    paths = {"json": json_path, "markdown": md_path}
    if charts:
        for p in write_charts(rep, out):
            paths[p.stem] = p
    return paths


def load_report(path: str | Path) -> BenchmarkReport:
    return BenchmarkReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
