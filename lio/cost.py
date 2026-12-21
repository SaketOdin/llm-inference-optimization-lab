"""Cost model: $/1M tokens = hourly price / (tokens per second x 3600 x utilisation) x 1e6.

Two kinds of input, never mixed up in reports:
- **measured** throughput, taken from a benchmark report on the hardware it was measured on;
- **assumed** throughput, typed in by the user for hardware we did not run (GPUs). Rows computed
  from assumed numbers are labelled ``assumed`` - they are a calculator, not a measurement.

All prices in ``configs/*.yaml`` are illustrative placeholders: edit them to your current prices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from lio.domain import BenchmarkReport


class HardwareProfile(BaseModel):
    name: str
    hourly_usd: float = Field(gt=0)
    source: Literal["measured", "assumed"] = "assumed"
    assumed_tps: float | None = None  # only for "assumed" profiles
    utilization: float = Field(default=1.0, gt=0, le=1)
    notes: str = ""


class ApiPrice(BaseModel):
    name: str
    input_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)
    notes: str = ""


class CostRow(BaseModel):
    profile: str
    variant: str
    tps: float
    source: Literal["measured", "assumed"]
    hourly_usd: float
    utilization: float
    usd_per_mtok: float


def usd_per_mtok(hourly_usd: float, tps: float, utilization: float = 1.0) -> float:
    if tps <= 0:
        raise ValueError("tokens/sec must be positive")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    return hourly_usd / (tps * 3600 * utilization) * 1e6


def api_usd_per_mtok_output(price: ApiPrice, input_tokens_per_output_token: float) -> float:
    """Blended API cost per 1M *output* tokens, counting the input tokens each output token carries."""
    return price.output_usd_per_mtok + input_tokens_per_output_token * price.input_usd_per_mtok


def load_profiles(path: str | Path) -> list[HardwareProfile]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [HardwareProfile.model_validate(p) for p in data["profiles"]]


def load_api_prices(path: str | Path) -> list[ApiPrice]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [ApiPrice.model_validate(p) for p in data["apis"]]


def measured_throughputs(report: BenchmarkReport) -> dict[str, float]:
    """Best-case output tokens/sec per measured configuration in a report (never simulated rows)."""
    out: dict[str, float] = {}
    for r in report.results:
        if r.status != "ok" or r.simulated:
            continue
        if r.experiment == "quantization" and r.metrics.get("decode_tps_p50"):
            out[f"{r.variant} (batch 1)"] = float(r.metrics["decode_tps_p50"] or 0)
        if r.experiment == "batching" and r.metrics.get("throughput_tps_p50"):
            out[f"{r.engine.precision if r.engine else ''} {r.variant}".strip()] = float(
                r.metrics["throughput_tps_p50"] or 0
            )
    return out


def cost_rows(report: BenchmarkReport | None, profiles: list[HardwareProfile]) -> list[CostRow]:
    rows: list[CostRow] = []
    tps_by_variant = measured_throughputs(report) if report else {}
    for p in profiles:
        if p.source == "measured":
            for variant, tps in tps_by_variant.items():
                if tps > 0:
                    rows.append(
                        CostRow(
                            profile=p.name,
                            variant=variant,
                            tps=tps,
                            source="measured",
                            hourly_usd=p.hourly_usd,
                            utilization=p.utilization,
                            usd_per_mtok=usd_per_mtok(p.hourly_usd, tps, p.utilization),
                        )
                    )
        elif p.assumed_tps:
            rows.append(
                CostRow(
                    profile=p.name,
                    variant="(assumed throughput)",
                    tps=p.assumed_tps,
                    source="assumed",
                    hourly_usd=p.hourly_usd,
                    utilization=p.utilization,
                    usd_per_mtok=usd_per_mtok(p.hourly_usd, p.assumed_tps, p.utilization),
                )
            )
    return rows


def cost_markdown(rows: list[CostRow], apis: list[ApiPrice], input_ratio: float) -> str:
    lines = [
        "| profile | configuration | tok/s | source | $/hour | util. | $ / 1M output tokens |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.profile} | {r.variant} | {r.tps:.1f} | {r.source} | {r.hourly_usd:.2f} | "
            f"{r.utilization:.0%} | {r.usd_per_mtok:.2f} |"
        )
    if apis:
        lines += [
            "",
            f"API calculator (blended, {input_ratio:g} input tokens per output token; "
            "prices are placeholders from configs/api_pricing.yaml):",
            "",
            "| API tier | $/1M in | $/1M out | blended $ / 1M output tokens |",
            "|---|---:|---:|---:|",
        ]
        for a in apis:
            lines.append(
                f"| {a.name} | {a.input_usd_per_mtok:.2f} | {a.output_usd_per_mtok:.2f} | "
                f"{api_usd_per_mtok_output(a, input_ratio):.2f} |"
            )
    return "\n".join(lines)
