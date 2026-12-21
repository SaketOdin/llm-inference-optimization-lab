"""End-to-end harness test with the fake engine: every experiment, report files, gate."""

from __future__ import annotations

import json
from pathlib import Path

from lio.container import resolve_path
from lio.cost import load_profiles
from lio.gate import check_report
from lio.report import load_report, write_report
from lio.runner import run_suite
from lio.suite import SuiteConfig
from tests.conftest import fake_factory


def test_full_suite_with_fake_engine(smoke_suite: SuiteConfig, tmp_path: Path) -> None:
    rep = run_suite(smoke_suite, factory=fake_factory)
    exps = {r.experiment for r in rep.results}
    assert exps == {"quantization", "batching", "kv_cache", "speculative", "context"}

    gpu = [r for r in rep.results if r.variant == "gpu-bnb-nf4"]
    assert gpu and gpu[0].status == "not_run" and "CUDA" in gpu[0].reason

    sims = [r for r in rep.results if r.variant.startswith("sim-")]
    assert len(sims) == 2 and all(r.simulated for r in sims)

    kv = {r.variant: r for r in rep.by_experiment("kv_cache")}
    assert kv["prefix-cache"].metrics["ttft_speedup_vs_cold"] > 1  # type: ignore[operator]

    # the fake engine has no assisted generation: recorded as not_run, not faked
    assert rep.by_experiment("speculative")[0].status == "not_run"

    profiles = load_profiles(resolve_path("configs/hardware_profiles.yaml"))
    paths = write_report(rep, tmp_path, profiles=profiles)
    assert {"json", "markdown", "quantization", "kv_cache", "batching_simulated"} <= set(paths)
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "hardware:" in md and "Simulated" in md and "not_run" in md
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["schema_version"] == "1.0"

    res = check_report(
        load_report(paths["json"]),
        required=["quantization", "batching", "kv_cache", "context"],
        out_dir=tmp_path,
        require_charts=True,
    )
    assert res.ok, res.failures


def test_only_filter_and_experiment_error_isolated(smoke_suite: SuiteConfig) -> None:
    def broken(spec, suite):
        raise RuntimeError("boom")

    rep = run_suite(smoke_suite, factory=broken, only=["context", "quantization"])
    assert {r.experiment for r in rep.results} == {"context", "quantization"}
    assert all(r.status == "error" and "boom" in r.reason for r in rep.results)
