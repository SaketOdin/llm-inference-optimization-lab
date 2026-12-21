"""Closed-loop load test for the mini-server: N concurrent clients, M requests each.

    python scripts/loadtest.py --url http://localhost:8000 --concurrency 4 --requests 20

Reports client-side latency p50/p95, server-reported TTFT p50/p95 and aggregate tokens/sec. These are
measurements of whatever engine the server runs (``LIO_SERVE_ENGINE=fake`` returns modelled timings).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

from lio.metrics import percentile

PROMPTS = [
    "Can I return an opened item?",
    "How long does a refund take?",
    "Do you ship internationally?",
    "What is your warranty policy?",
]


async def _client(c: httpx.AsyncClient, url: str, n: int, max_new: int, out: list[dict[str, float]]) -> None:
    for i in range(n):
        t0 = time.perf_counter()
        r = await c.post(
            f"{url}/v1/generate", json={"prompt": PROMPTS[i % len(PROMPTS)], "max_new_tokens": max_new}
        )
        r.raise_for_status()
        body = r.json()
        out.append(
            {"latency": time.perf_counter() - t0, "ttft": body["ttft_s"], "tokens": body["new_tokens"]}
        )


async def run(url: str, concurrency: int, requests: int, max_new: int) -> dict[str, float]:
    results: list[dict[str, float]] = []
    async with httpx.AsyncClient(timeout=600) as c:
        t0 = time.perf_counter()
        await asyncio.gather(*(_client(c, url, requests, max_new, results) for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    lat = [r["latency"] for r in results]
    ttft = [r["ttft"] for r in results]
    return {
        "requests": float(len(results)),
        "concurrency": float(concurrency),
        "wall_s": wall,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "server_ttft_p50_s": percentile(ttft, 50),
        "server_ttft_p95_s": percentile(ttft, 95),
        "throughput_tps": sum(r["tokens"] for r in results) / wall,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--requests", type=int, default=5, help="requests per client")
    p.add_argument("--max-new-tokens", type=int, default=32)
    a = p.parse_args()
    print(json.dumps(asyncio.run(run(a.url, a.concurrency, a.requests, a.max_new_tokens)), indent=2))


if __name__ == "__main__":
    main()
