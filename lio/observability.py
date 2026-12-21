"""Structured logging and Prometheus metrics for the serving layer."""

from __future__ import annotations

import logging
import sys
from typing import Any, TextIO, cast

import structlog
from prometheus_client import Counter, Gauge, Histogram

_LAT = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)

REQUESTS = Counter("lio_requests_total", "Generation requests", ["status"])
TTFT = Histogram("lio_ttft_seconds", "Time to first token", buckets=_LAT)
LATENCY = Histogram("lio_request_seconds", "End-to-end generation latency", buckets=_LAT)
TOKENS = Counter("lio_generated_tokens_total", "Generated tokens")
PROMPT_TOKENS = Counter("lio_prompt_tokens_total", "Prompt tokens")
CACHED_PREFIX_TOKENS = Counter("lio_cached_prefix_tokens_total", "Prompt tokens served from the prefix cache")
DECODE_TPS = Histogram(
    "lio_decode_tokens_per_second",
    "Per-request decode throughput",
    buckets=(1, 2, 5, 10, 20, 40, 80, 160, 320),
)
IN_FLIGHT = Gauge("lio_in_flight_requests", "Requests currently being generated")


class _LazyStderr:
    """Resolve ``sys.stderr`` at write time (it may be swapped, e.g. by pytest capture)."""

    def write(self, s: str) -> int:
        return sys.stderr.write(s)

    def flush(self) -> None:
        sys.stderr.flush()


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    renderer: Any = (
        structlog.processors.JSONRenderer() if env == "prod" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(file=cast(TextIO, _LazyStderr())),
    )
