"""Deterministic fake engine: no model, no torch. Used by unit tests and the server's default mode.

Latency is *modelled*, not slept: ``time_fn`` is injectable so tests stay fast and exact. Results
from this engine are never written into README tables.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable

from lio.domain import BatchResult, ChatPrompt, EngineInfo, GenerationResult

_WORDS = ("the", "model", "token", "cache", "batch", "latency", "quality", "cost", "speed", "cpu")


class FakeEngine:
    def __init__(
        self,
        name: str = "fake",
        *,
        prefill_s_per_token: float = 0.0002,
        decode_s_per_token: float = 0.01,
        answer: str | None = None,
        sleep: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._info = EngineInfo(
            name=name,
            backend="fake",
            model_id="fake/deterministic",
            precision="n/a",
            size_on_disk_bytes=0,
            notes="synthetic: no model is loaded",
        )
        self.prefill_s_per_token = prefill_s_per_token
        self.decode_s_per_token = decode_s_per_token
        self.answer = answer
        self.sleep = sleep
        self.clock = clock
        self._prefix: str | None = None
        self.calls = 0

    @property
    def info(self) -> EngineInfo:
        return self._info

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def _render(self, prompt: ChatPrompt | str) -> tuple[str, int]:
        if isinstance(prompt, str):
            return prompt, 0
        cached = self.count_tokens(prompt.system) if self._prefix and self._prefix == prompt.system else 0
        return f"{prompt.system}\n{prompt.user}", cached

    def _text(self, seed_text: str, n: int) -> str:
        if self.answer is not None:
            return self.answer
        h = hashlib.sha256(seed_text.encode()).digest()
        return " ".join(_WORDS[h[i % len(h)] % len(_WORDS)] for i in range(n))

    def generate(
        self, prompt: ChatPrompt | str, max_new_tokens: int, *, fixed_length: bool = False
    ) -> GenerationResult:
        self.calls += 1
        text, cached = self._render(prompt)
        n_prompt = self.count_tokens(text)
        ttft = (n_prompt - cached) * self.prefill_s_per_token + self.decode_s_per_token
        total = ttft + (max_new_tokens - 1) * self.decode_s_per_token
        if self.sleep:
            time.sleep(total)
        out = self._text(text, max_new_tokens)
        return GenerationResult(
            text=out,
            prompt_tokens=n_prompt,
            new_tokens=max_new_tokens,
            ttft_s=ttft,
            total_s=total,
            extra={"cached_prefix_tokens": cached},
        )

    def generate_batch(self, prompts: list[ChatPrompt], max_new_tokens: int) -> BatchResult:
        # Modelled: one decode step costs a bit more with a larger batch (memory-bound on CPU).
        b = len(prompts)
        step = self.decode_s_per_token * (1 + 0.15 * (b - 1))
        prefill = sum(self.count_tokens(f"{p.system}\n{p.user}") for p in prompts) * self.prefill_s_per_token
        total = prefill + max_new_tokens * step
        return BatchResult(
            texts=[self._text(p.user, max_new_tokens) for p in prompts],
            new_tokens=[max_new_tokens] * b,
            total_s=total,
        )

    def perplexity(self, text: str, max_tokens: int) -> float:
        n = min(self.count_tokens(text), max_tokens)
        return float(math.exp(2.0 + 1.0 / max(n, 1)))

    def warm_prefix(self, system: str) -> float:
        self._prefix = system
        return self.count_tokens(system) * self.prefill_s_per_token

    def clear_prefix_cache(self) -> None:
        self._prefix = None

    def close(self) -> None:
        return None
