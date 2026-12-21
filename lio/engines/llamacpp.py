"""llama.cpp engine via ``llama-cpp-python`` (GGUF weights: F16 / Q8_0 / Q4_K_M ...).

Optional: needs the ``gguf`` extra. If the wheel is not installed the runner records the variant as
``not_run`` with the import error, instead of failing the whole benchmark.
"""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any

from lio.domain import BatchResult, ChatPrompt, EngineInfo, GenerationResult, NotRunHere


def resolve_gguf(repo_id: str, filename: str) -> Path:
    """Download (or reuse from the HF cache) a public GGUF file. No account needed."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - huggingface_hub ships with transformers
        raise NotRunHere(f"huggingface_hub not installed: {exc}") from exc
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


class LlamaCppEngine:
    def __init__(
        self,
        gguf_path: str | Path,
        *,
        name: str,
        model_id: str,
        precision: str,
        n_ctx: int = 4096,
        threads: int = 0,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise NotRunHere(f"llama-cpp-python not installed: {exc}") from exc
        self._Llama = Llama
        self.path = Path(gguf_path)
        self.n_threads = threads or None
        try:
            self.llm = Llama(
                model_path=str(self.path), n_ctx=n_ctx, n_threads=self.n_threads, verbose=False, seed=0
            )
        except OSError as exc:
            # e.g. WinError 0xc000001d (illegal instruction): an x64 wheel built for AVX2/AVX-512
            # running under x64 emulation on a Windows-on-ARM laptop. Not a harness bug: record it.
            raise NotRunHere(f"llama.cpp backend failed to initialise on this CPU: {exc}") from exc
        stop_ids = {self.llm.token_eos()}
        for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            toks = self.llm.tokenize(special.encode(), add_bos=False, special=True)
            if len(toks) == 1:
                stop_ids.add(toks[0])
        self._stop_ids = stop_ids
        self._info = EngineInfo(
            name=name,
            backend="llama.cpp",
            model_id=model_id,
            precision=precision,
            size_on_disk_bytes=self.path.stat().st_size,
            notes=self.path.name,
        )

    @property
    def info(self) -> EngineInfo:
        return self._info

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode(), add_bos=False, special=True))

    def generate(
        self, prompt: ChatPrompt | str, max_new_tokens: int, *, fixed_length: bool = False
    ) -> GenerationResult:
        bias = {t: -1e9 for t in self._stop_ids} if fixed_length else None
        self.llm.reset()  # no implicit prompt reuse between calls: every call is a cold prefill
        t0 = time.perf_counter()
        first: float | None = None
        last = 0.0
        pieces: list[str] = []
        n = 0
        if isinstance(prompt, ChatPrompt):
            messages = ([{"role": "system", "content": prompt.system}] if prompt.system else []) + [
                {"role": "user", "content": prompt.user}
            ]
            stream: Any = self.llm.create_chat_completion(
                messages=messages, max_tokens=max_new_tokens, temperature=0.0, stream=True, logit_bias=bias
            )
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                if "content" not in delta:
                    continue
                now = time.perf_counter() - t0
                first = now if first is None else first
                last = now
                pieces.append(delta["content"] or "")
                n += 1
            prompt_tokens = self.count_tokens(prompt.system + prompt.user)
        else:
            for chunk in self.llm.create_completion(
                prompt, max_tokens=max_new_tokens, temperature=0.0, stream=True, logit_bias=bias
            ):
                now = time.perf_counter() - t0
                first = now if first is None else first
                last = now
                pieces.append(chunk["choices"][0]["text"])
                n += 1
            prompt_tokens = self.count_tokens(prompt)
        total = time.perf_counter() - t0
        return GenerationResult(
            text="".join(pieces),
            prompt_tokens=prompt_tokens,
            new_tokens=n,
            ttft_s=first if first is not None else total,
            total_s=last or total,
            extra={"approx_token_count": "stream chunks"},
        )

    def generate_batch(self, prompts: list[ChatPrompt], max_new_tokens: int) -> BatchResult:
        raise NotRunHere("llama-cpp-python's high-level API has no batched generate; batching uses HF")

    def perplexity(self, text: str, max_tokens: int) -> float:
        """Perplexity from full logits, via a short-lived ``logits_all`` context (memory ~ n x vocab)."""
        import numpy as np

        toks = self.llm.tokenize(text.encode(), add_bos=False, special=False)[:max_tokens]
        scorer = self._Llama(
            model_path=str(self.path),
            n_ctx=max(len(toks) + 8, 64),
            n_threads=self.n_threads,
            logits_all=True,
            verbose=False,
        )
        try:
            scorer.eval(toks)
            logits = np.asarray(scorer.scores[: len(toks)], dtype=np.float64)
        finally:
            with contextlib.suppress(Exception):
                scorer.close()
        # logits[i] predicts toks[i + 1]
        lg = logits[:-1]
        lse = np.log(np.exp(lg - lg.max(axis=1, keepdims=True)).sum(axis=1)) + lg.max(axis=1)
        nll = lse - lg[np.arange(len(toks) - 1), toks[1:]]
        return float(math.exp(float(nll.mean())))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.llm.close()
