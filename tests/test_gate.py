from __future__ import annotations

from lio.domain import BenchmarkReport, EngineInfo, HardwareInfo, VariantResult
from lio.gate import check_report


def _hw(gpu: str = "none") -> HardwareInfo:
    return HardwareInfo(
        cpu_model="cpu",
        physical_cores=4,
        logical_cores=8,
        ram_total_gb=16,
        os="Linux",
        python="3.12",
        machine="x86_64",
        gpu=gpu,
    )


def _row(**kw: object) -> VariantResult:
    base: dict[str, object] = {
        "experiment": "quantization",
        "variant": "hf-fp32",
        "status": "ok",
        "metrics": {
            "ttft_s_p50": 0.1,
            "ttft_s_p95": 0.2,
            "latency_s_p50": 1.0,
            "latency_s_p95": 1.2,
            "e2e_tps_mean": 10.0,
            "size_mb": 100.0,
        },
        "quality": {"perplexity": 12.0, "qa_accuracy": 0.5},
    }
    base.update(kw)
    return VariantResult.model_validate(base)


def _rep(*rows: VariantResult, gpu: str = "none") -> BenchmarkReport:
    return BenchmarkReport(
        run_id="r", created_at="t", suite="s", seed=1, hardware=_hw(gpu), results=list(rows)
    )


def test_good_report_passes() -> None:
    res = check_report(_rep(_row()), required=["quantization"])
    assert res.ok, res.failures


def test_missing_required_experiment_fails() -> None:
    assert not check_report(_rep(_row()), required=["kv_cache"]).ok


def test_ttft_above_latency_fails() -> None:
    bad = _row(metrics={"ttft_s_p50": 2.0, "latency_s_p50": 1.0})
    assert any("TTFT" in f for f in check_report(_rep(bad)).failures)


def test_p50_above_p95_fails() -> None:
    bad = _row(metrics={"latency_s_p50": 2.0, "latency_s_p95": 1.0})
    assert not check_report(_rep(bad)).ok


def test_bad_quality_values_fail() -> None:
    assert not check_report(_rep(_row(quality={"perplexity": 0.5}))).ok
    assert not check_report(_rep(_row(quality={"qa_accuracy": 1.5}))).ok
    assert not check_report(_rep(_row(metrics={"e2e_tps_mean": float("nan")}))).ok


def test_gpu_number_on_cpu_only_machine_fails() -> None:
    gpu_row = _row(
        engine=EngineInfo(name="bnb", backend="transformers", model_id="m", precision="nf4", device="cuda")
    )
    assert any("without a GPU" in f for f in check_report(_rep(gpu_row)).failures)
    assert check_report(_rep(gpu_row, gpu="NVIDIA L4")).ok


def test_unflagged_simulation_and_reasonless_skip_fail() -> None:
    assert not check_report(_rep(_row(variant="sim-static", experiment="batching"))).ok
    assert not check_report(_rep(_row(status="not_run", metrics={}, quality={}))).ok
    ok_skip = _row(status="not_run", reason="requires a CUDA GPU", metrics={}, quality={})
    assert check_report(_rep(_row(), ok_skip)).ok


def test_output_mismatch_is_a_warning_not_a_failure() -> None:
    res = check_report(_rep(_row(quality={"output_match_rate": 0.5})))
    assert res.ok and res.warnings
