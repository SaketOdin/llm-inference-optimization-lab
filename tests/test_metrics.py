from __future__ import annotations

import pytest

from lio.metrics import PeakRSS, coefficient_of_variation, percentile, summarize


def test_percentile_matches_numpy_linear_interpolation() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert percentile(xs, 50) == 3.0
    assert percentile(xs, 95) == pytest.approx(8.8)  # numpy.percentile(xs, 95)
    assert percentile(xs, 0) == 1.0 and percentile(xs, 100) == 10.0
    assert percentile([7.0], 95) == 7.0


def test_percentile_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summarize_keys_and_empty() -> None:
    s = summarize([1.0, 2.0, 3.0], "lat")
    assert s["lat_p50"] == 2.0 and s["lat_n"] == 3.0 and s["lat_min"] == 1.0
    assert s["lat_stdev"] == pytest.approx(1.0)
    empty = summarize([], "lat")
    assert empty["lat_p50"] is None and empty["lat_n"] == 0.0


def test_cv() -> None:
    assert coefficient_of_variation([2.0, 2.0]) == 0.0
    assert coefficient_of_variation([1.0]) == 0.0
    assert coefficient_of_variation([1.0, 3.0]) > 0


def test_peak_rss_sees_allocation() -> None:
    with PeakRSS(interval_s=0.001) as mem:
        blob = bytearray(64 * 2**20)
        blob[0] = 1
    assert mem.peak_mb >= mem.start_bytes / 2**20
    assert mem.delta_mb >= 0
