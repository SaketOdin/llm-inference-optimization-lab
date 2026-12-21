from __future__ import annotations

import pytest

from lio.simulate import CostCurve, make_requests, simulate_continuous, simulate_static

STEP = CostCurve({1: 0.05, 2: 0.055, 4: 0.065, 8: 0.09})
PREFILL = CostCurve({1: 0.2, 2: 0.35, 4: 0.6, 8: 1.1})


def test_cost_curve_interpolates_and_extrapolates() -> None:
    assert STEP(1) == 0.05
    assert STEP(3) == pytest.approx(0.06)
    assert STEP(16) == pytest.approx(0.09 + (0.09 - 0.065) / 4 * 8)
    assert STEP(0) == 0.0
    with pytest.raises(ValueError):
        CostCurve({})


def test_requests_are_deterministic() -> None:
    assert make_requests(20, 1.0, 4, 8, seed=7) == make_requests(20, 1.0, 4, 8, seed=7)
    assert make_requests(20, 1.0, 4, 8, seed=7) != make_requests(20, 1.0, 4, 8, seed=8)


def test_every_request_finishes_and_metrics_are_sane() -> None:
    reqs = make_requests(60, 2.0, 8, 32, seed=1)
    for r in (
        simulate_static(reqs, STEP, PREFILL, 8, 0.5, 2.0),
        simulate_continuous(reqs, STEP, PREFILL, 8, 2.0),
    ):
        assert r.throughput_tps > 0
        assert r.ttft_p50 <= r.latency_p50 <= r.latency_p95
        assert r.makespan_s > 0


def test_continuous_batching_cuts_ttft_under_load() -> None:
    """The textbook result: iteration-level scheduling admits requests without waiting for a batch."""
    reqs = make_requests(150, 4.0, 16, 96, seed=3)
    static = simulate_static(reqs, STEP, PREFILL, 8, 0.5, 4.0)
    cont = simulate_continuous(reqs, STEP, PREFILL, 8, 4.0)
    assert cont.ttft_p50 < static.ttft_p50
    assert cont.latency_p50 < static.latency_p50
