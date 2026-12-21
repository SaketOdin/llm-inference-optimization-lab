from __future__ import annotations

import json
from pathlib import Path

import pytest

from lio import cli
from lio.report import write_report
from lio.runner import run_suite
from lio.suite import SuiteConfig
from tests.conftest import fake_factory


def test_cost_with_typed_throughput(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["cost", "--tps", "1000", "--hourly", "3.6"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out[: out.index("}") + 1])["usd_per_mtok"] == 1.0
    assert cli.main(["cost", "--tps", "10"]) == 2


def test_gate_and_cost_from_report(
    smoke_suite: SuiteConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_report(run_suite(smoke_suite, factory=fake_factory, only=["quantization"]), tmp_path, charts=False)
    assert cli.main(["gate", "--report-dir", str(tmp_path), "--require", "quantization"]) == 0
    assert cli.main(["gate", "--report-dir", str(tmp_path), "--require", "kv_cache"]) == 1
    assert cli.main(["cost", "--report", str(tmp_path / "report.json")]) == 0
    assert "measured" in capsys.readouterr().out
