"""Ports: the interfaces experiments depend on. Adapters live in ``lio.engines``."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lio.domain import BatchResult, ChatPrompt, EngineInfo, GenerationResult


@runtime_checkable
class InferenceEngine(Protocol):
    """A loaded model that can generate text and score it.

    Every technique (precision, quantization backend, speculative decoding, prefix caching) is
    expressed as a different engine *configuration* behind this one port, so the experiment code
    and the metrics are identical across variants.
    """

    @property
    def info(self) -> EngineInfo: ...

    def generate(
        self, prompt: ChatPrompt | str, max_new_tokens: int, *, fixed_length: bool = False
    ) -> GenerationResult:
        """Greedy generation. ``str`` = raw completion, ``ChatPrompt`` = chat template applied.

        ``fixed_length=True`` suppresses EOS until ``max_new_tokens`` so throughput is comparable
        across variants; quality tasks use ``False``.
        """
        ...

    def generate_batch(self, prompts: list[ChatPrompt], max_new_tokens: int) -> BatchResult:
        """Static batch: all prompts padded together, run until the longest finishes."""
        ...

    def perplexity(self, text: str, max_tokens: int) -> float:
        """Token-level perplexity of ``text`` (truncated to ``max_tokens``)."""
        ...

    def count_tokens(self, text: str) -> int: ...

    def close(self) -> None: ...


@runtime_checkable
class PrefixCachingEngine(InferenceEngine, Protocol):
    """Engines that can precompute and reuse the KV cache for a shared system prompt."""

    def warm_prefix(self, system: str) -> float:
        """Precompute the KV cache for ``system``; returns the seconds it took."""
        ...

    def clear_prefix_cache(self) -> None: ...
