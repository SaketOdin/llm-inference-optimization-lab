"""Measurement primitives: percentiles/variance and a peak-RSS sampler.

Methodology (see docs/adr/0001-measurement-methodology.md):
- every timed call is preceded by ``warmup`` untimed calls;
- each measurement is repeated ``repeats`` times and summarised as mean/stdev/p50/p95/min/max;
- percentiles use linear interpolation (numpy's default) so small-n results are reproducible.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections.abc import Sequence
from types import TracebackType

import psutil


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]. Matches ``numpy.percentile`` default."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(xs[lo] + (xs[hi] - xs[lo]) * frac)


def summarize(values: Sequence[float], prefix: str) -> dict[str, float | None]:
    """Summary stats keyed ``{prefix}_mean`` etc. Empty input yields ``None`` values."""
    keys = ("mean", "stdev", "p50", "p95", "min", "max")
    if not values:
        return {f"{prefix}_{k}": None for k in keys} | {f"{prefix}_n": 0.0}
    return {
        f"{prefix}_mean": statistics.fmean(values),
        f"{prefix}_stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        f"{prefix}_p50": percentile(values, 50),
        f"{prefix}_p95": percentile(values, 95),
        f"{prefix}_min": float(min(values)),
        f"{prefix}_max": float(max(values)),
        f"{prefix}_n": float(len(values)),
    }


def coefficient_of_variation(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    return statistics.stdev(values) / mean if mean else 0.0


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


class PeakRSS:
    """Context manager sampling this process's RSS in a background thread.

    RSS is process-wide, so the peak includes everything already loaded (Python, torch, other
    models). Reports therefore show both ``peak_rss_mb`` and ``rss_delta_mb`` (peak minus the RSS
    at entry), which is closer to "what this step cost".
    """

    def __init__(self, interval_s: float = 0.01) -> None:
        self.interval_s = interval_s
        self.start_bytes = 0
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        proc = psutil.Process()
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, int(proc.memory_info().rss))
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakRSS:
        self.start_bytes = rss_bytes()
        self.peak_bytes = self.start_bytes
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak_bytes = max(self.peak_bytes, rss_bytes())

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / 2**20

    @property
    def delta_mb(self) -> float:
        return (self.peak_bytes - self.start_bytes) / 2**20


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0
