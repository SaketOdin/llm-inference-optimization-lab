"""Discrete-event simulation of static vs continuous (iteration-level) batching.

SIMULATED, but calibrated: the cost of a decode step and of a prefill at each batch size comes from
real measurements of the engine on this machine (see ``experiments.batching``). The simulator only
answers "given these measured step costs, how would the two schedulers behave under load?".

- **static**: wait until ``max_batch`` requests are queued (or the oldest has waited ``timeout``),
  run the whole batch to the longest output, return all results at the end (HF ``generate`` style).
- **continuous**: every decode iteration, admit waiting requests into free slots (paying their
  prefill) and retire finished ones immediately (vLLM / TGI style).
"""

from __future__ import annotations

import random
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass

from lio.metrics import percentile


class CostCurve:
    """Piecewise-linear cost (seconds) as a function of batch size, from measured points."""

    def __init__(self, points: Mapping[int, float]) -> None:
        if not points:
            raise ValueError("need at least one calibration point")
        self.xs = sorted(points)
        self.ys = [float(points[x]) for x in self.xs]

    def __call__(self, b: int) -> float:
        if b <= 0:
            return 0.0
        xs, ys = self.xs, self.ys
        if len(xs) == 1:
            return ys[0] * b / xs[0] if b > xs[0] else ys[0]
        i = bisect_left(xs, b)
        if i < len(xs) and xs[i] == b:
            return ys[i]
        if i == 0:
            lo, hi = 0, 1
        elif i == len(xs):
            lo, hi = len(xs) - 2, len(xs) - 1
        else:
            lo, hi = i - 1, i
        slope = (ys[hi] - ys[lo]) / (xs[hi] - xs[lo])
        return max(1e-9, ys[lo] + slope * (b - xs[lo]))


@dataclass(frozen=True)
class Request:
    rid: int
    arrival: float
    out_tokens: int


@dataclass
class SimResult:
    policy: str
    rate: float
    throughput_tps: float
    latency_p50: float
    latency_p95: float
    ttft_p50: float
    ttft_p95: float
    makespan_s: float


def make_requests(n: int, rate: float, tok_min: int, tok_max: int, seed: int) -> list[Request]:
    rng = random.Random(seed)
    t = 0.0
    out: list[Request] = []
    for i in range(n):
        t += rng.expovariate(rate)
        out.append(Request(i, t, rng.randint(tok_min, tok_max)))
    return out


def _summ(
    policy: str, rate: float, reqs: list[Request], finish: dict[int, float], first: dict[int, float]
) -> SimResult:
    lat = [finish[r.rid] - r.arrival for r in reqs]
    ttft = [first[r.rid] - r.arrival for r in reqs]
    makespan = max(finish.values()) - min(r.arrival for r in reqs)
    tokens = sum(r.out_tokens for r in reqs)
    return SimResult(
        policy,
        rate,
        tokens / makespan if makespan > 0 else 0.0,
        percentile(lat, 50),
        percentile(lat, 95),
        percentile(ttft, 50),
        percentile(ttft, 95),
        makespan,
    )


def simulate_static(
    reqs: list[Request],
    step: CostCurve,
    prefill: CostCurve,
    max_batch: int,
    timeout_s: float,
    rate: float = 0.0,
) -> SimResult:
    queue: list[Request] = []
    pending = list(reqs)
    finish: dict[int, float] = {}
    first: dict[int, float] = {}
    now = 0.0
    while pending or queue:
        while pending and pending[0].arrival <= now:
            queue.append(pending.pop(0))
        if not queue:
            now = pending[0].arrival
            continue
        oldest = queue[0].arrival
        if len(queue) < max_batch and now < oldest + timeout_s:
            nxt = pending[0].arrival if pending else float("inf")
            now = min(nxt, oldest + timeout_s)
            continue
        batch, queue = queue[:max_batch], queue[max_batch:]
        b = len(batch)
        pf = prefill(b)
        dur = pf + max(r.out_tokens for r in batch) * step(b)
        for r in batch:
            first[r.rid] = now + pf + step(b)
            finish[r.rid] = now + dur  # static batch returns when the longest sequence is done
        now += dur
    return _summ("static", rate, reqs, finish, first)


def simulate_continuous(
    reqs: list[Request], step: CostCurve, prefill: CostCurve, max_batch: int, rate: float = 0.0
) -> SimResult:
    pending = list(reqs)
    running: dict[int, int] = {}  # rid -> tokens remaining
    by_id = {r.rid: r for r in reqs}
    finish: dict[int, float] = {}
    first: dict[int, float] = {}
    now = 0.0
    while pending or running:
        admitted: list[Request] = []
        while pending and pending[0].arrival <= now and len(running) + len(admitted) < max_batch:
            admitted.append(pending.pop(0))
        if not running and not admitted:
            now = pending[0].arrival
            continue
        for r in admitted:
            running[r.rid] = by_id[r.rid].out_tokens
        now += prefill(len(admitted)) + step(len(running))
        for rid in list(running):
            first.setdefault(rid, now)
            running[rid] -= 1
            if running[rid] <= 0:
                finish[rid] = now
                del running[rid]
    return _summ("continuous", rate, reqs, finish, first)
