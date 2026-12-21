from __future__ import annotations

import pytest

from lio.container import resolve_path
from lio.cost import (
    ApiPrice,
    HardwareProfile,
    api_usd_per_mtok_output,
    cost_markdown,
    cost_rows,
    load_api_prices,
    load_profiles,
    measured_throughputs,
    usd_per_mtok,
)
from lio.domain import BenchmarkReport, HardwareInfo, VariantResult


def _report() -> BenchmarkReport:
    hw = HardwareInfo(
        cpu_model="x",
        physical_cores=4,
        logical_cores=8,
        ram_total_gb=16,
        os="Linux",
        python="3.12",
        machine="x86_64",
    )
    return BenchmarkReport(
        run_id="r",
        created_at="t",
        suite="s",
        seed=1,
        hardware=hw,
        results=[
            VariantResult(
                experiment="quantization", variant="hf-fp32", status="ok", metrics={"decode_tps_p50": 10.0}
            ),
            VariantResult(
                experiment="batching",
                variant="sim-continuous",
                status="ok",
                simulated=True,
                metrics={"throughput_tps_p50": 999.0},
            ),
            VariantResult(experiment="quantization", variant="gguf", status="not_run", reason="no backend"),
        ],
    )


def test_formula() -> None:
    # $3.60/h at 1000 tok/s = 3.6M tok/h -> $1 per 1M tokens
    assert usd_per_mtok(3.6, 1000) == pytest.approx(1.0)
    assert usd_per_mtok(3.6, 1000, utilization=0.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        usd_per_mtok(1.0, 0)
    with pytest.raises(ValueError):
        usd_per_mtok(1.0, 10, utilization=0)


def test_api_blended() -> None:
    a = ApiPrice(name="t", input_usd_per_mtok=1.0, output_usd_per_mtok=5.0)
    assert api_usd_per_mtok_output(a, 3.0) == 8.0


def test_measured_throughput_ignores_simulated_and_skipped_rows() -> None:
    assert measured_throughputs(_report()) == {"hf-fp32 (batch 1)": 10.0}


def test_rows_label_measured_vs_assumed() -> None:
    profiles = [
        HardwareProfile(name="me", hourly_usd=0.36, source="measured"),
        HardwareProfile(name="gpu", hourly_usd=1.0, assumed_tps=100),
    ]
    rows = cost_rows(_report(), profiles)
    assert [(r.profile, r.source) for r in rows] == [("me", "measured"), ("gpu", "assumed")]
    assert rows[0].usd_per_mtok == pytest.approx(10.0)
    md = cost_markdown(rows, [ApiPrice(name="api", input_usd_per_mtok=1, output_usd_per_mtok=2)], 3.0)
    assert "assumed" in md and "api" in md


def test_bundled_configs_load() -> None:
    profiles = load_profiles(resolve_path("configs/hardware_profiles.yaml"))
    assert any(p.source == "measured" for p in profiles)
    assert all(p.assumed_tps for p in profiles if p.source == "assumed")
    assert load_api_prices(resolve_path("configs/api_pricing.yaml"))
