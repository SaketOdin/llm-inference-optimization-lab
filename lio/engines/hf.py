"""Hugging Face transformers engine (CPU by default).

One adapter covers several techniques, selected by configuration:
- precision: ``fp32`` | ``bf16`` | ``int8-dynamic`` (PyTorch dynamic int8 quantization of Linear layers)
- prefix (KV) caching: precompute ``past_key_values`` for a shared system prompt and reuse a copy
- speculative decoding: ``assistant_model_id`` (draft model) or ``prompt_lookup_tokens`` (n-gram drafts)

Timing uses a streamer that timestamps every token the model emits, so time-to-first-token is the
real wall-clock time to the first generated token, not an estimate.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from lio.domain import BatchResult, ChatPrompt, EngineInfo, GenerationResult

PRECISIONS = ("fp32", "bf16", "int8-dynamic", "int8-dynamic-body", "int8-weight-only")


class TimingStreamer:
    """``transformers`` streamer that records when each chunk of new tokens arrives.

    ``generate`` calls ``put`` once with the prompt ids, then once per step with the new token(s)
    (several at a time under speculative decoding).
    """

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self._seen_prompt = False
        self.first_token_s: float | None = None
        self.last_token_s: float | None = None
        self.chunks = 0

    def put(self, value: Any) -> None:
        now = time.perf_counter() - self.t0
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        self.chunks += 1
        if self.first_token_s is None:
            self.first_token_s = now
        self.last_token_s = now

    def end(self) -> None:
        return None


class _AcceptanceRecorder:
    """Counts proposed vs accepted draft tokens by wrapping transformers' candidate generators.

    transformers does not expose an acceptance rate, so we observe ``get_candidates`` (how many
    draft tokens were proposed) and ``update_candidate_strategy`` (``num_matches`` accepted).
    Best effort: if the internals change, stats are simply absent rather than wrong.
    """

    def __init__(self) -> None:
        self.proposed = 0
        self.accepted = 0
        self.steps = 0
        self._pending = 0

    @contextlib.contextmanager
    def patch(self) -> Iterator[None]:
        try:
            from transformers.generation import candidate_generator as cg
        except Exception:  # noqa: BLE001
            yield
            return
        classes = [
            c
            for c in (
                getattr(cg, "AssistedCandidateGenerator", None),
                getattr(cg, "PromptLookupCandidateGenerator", None),
            )
            if c is not None
        ]
        originals: list[tuple[type, str, Any]] = []  # (cls, name, own attr or None if inherited)
        recorder = self

        for cls in classes:
            orig_get = getattr(cls, "get_candidates", None)
            orig_upd = getattr(cls, "update_candidate_strategy", None)
            if orig_get is None or orig_upd is None:
                continue

            def get_candidates(self: Any, input_ids: Any, *a: Any, _o: Any = orig_get, **k: Any) -> Any:
                out = _o(self, input_ids, *a, **k)
                cand = out[0] if isinstance(out, tuple) else out
                recorder._pending = int(cand.shape[-1] - input_ids.shape[-1])
                return out

            def update(
                self: Any,
                input_ids: Any,
                scores: Any,
                num_matches: Any,
                *a: Any,
                _o: Any = orig_upd,
                **k: Any,
            ) -> Any:
                recorder.proposed += recorder._pending
                recorder.accepted += int(num_matches)
                recorder.steps += 1
                recorder._pending = 0
                return _o(self, input_ids, scores, num_matches, *a, **k)

            originals += [
                (cls, "get_candidates", cls.__dict__.get("get_candidates")),
                (cls, "update_candidate_strategy", cls.__dict__.get("update_candidate_strategy")),
            ]
            cls.get_candidates = get_candidates
            cls.update_candidate_strategy = update
        try:
            yield
        finally:
            for cls, name, fn in originals:
                if fn is None:
                    delattr(cls, name)
                else:
                    setattr(cls, name, fn)

    def stats(self) -> dict[str, float]:
        if self.steps == 0:
            return {}
        return {
            "draft_proposed": float(self.proposed),
            "draft_accepted": float(self.accepted),
            "verify_steps": float(self.steps),
            "acceptance_rate": self.accepted / self.proposed if self.proposed else 0.0,
        }


def _torch() -> Any:
    import torch

    return torch


def serialized_size_bytes(model: Any) -> int:
    """Size of ``torch.save(model.state_dict())`` - comparable across fp32/bf16/int8 variants."""
    torch = _torch()
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        torch.save(model.state_dict(), path)
        return Path(path).stat().st_size
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


class HFEngine:
    def __init__(
        self,
        model_id: str,
        *,
        name: str | None = None,
        precision: str = "fp32",
        assistant_model_id: str | None = None,
        prompt_lookup_tokens: int | None = None,
        num_assistant_tokens: int | None = None,
        threads: int = 0,
        measure_size: bool = True,
        device: str = "cpu",
        load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if precision not in PRECISIONS and not load_kwargs:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        torch = _torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads > 0:
            torch.set_num_threads(threads)
        self.device = device
        self.model_id = model_id
        self.precision = precision
        self.prompt_lookup_tokens = prompt_lookup_tokens
        self.num_assistant_tokens = num_assistant_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = self._load(AutoModelForCausalLM, model_id, precision, load_kwargs)
        self.assistant = (
            self._load(AutoModelForCausalLM, assistant_model_id, precision, None)
            if assistant_model_id
            else None
        )
        self._prefix_text: str | None = None
        self._prefix_ids: Any = None
        self._prefix_cache: Any = None
        size = serialized_size_bytes(self.model) if measure_size and device == "cpu" else None
        technique = (
            "speculative:" + assistant_model_id
            if assistant_model_id
            else f"prompt-lookup:{prompt_lookup_tokens}"
            if prompt_lookup_tokens
            else ""
        )
        self._info = EngineInfo(
            name=name or f"hf-{precision}",
            backend="transformers",
            model_id=model_id,
            precision=precision,
            device=device,
            size_on_disk_bytes=size,
            notes=technique,
        )

    def _load(self, auto: Any, model_id: str, precision: str, load_kwargs: dict[str, Any] | None) -> Any:
        torch = _torch()
        kwargs: dict[str, Any] = dict(load_kwargs or {})
        if not load_kwargs:
            kwargs["dtype"] = torch.bfloat16 if precision == "bf16" else torch.float32
        model = auto.from_pretrained(model_id, **kwargs)
        if not load_kwargs:
            model = model.to(self.device)
        model.eval()
        if precision in ("int8-dynamic", "int8-dynamic-body"):
            # "int8-dynamic": every nn.Linear, including the output projection (lm_head).
            # "int8-dynamic-body": decoder Linears only; lm_head stays fp32 (it maps to a 150k vocab
            # and per-tensor int8 there costs far more quality than it saves).
            linear = torch.nn.Linear
            spec: Any = {linear}
            if precision == "int8-dynamic-body":
                spec = {
                    n for n, m in model.named_modules() if isinstance(m, linear) and not n.endswith("lm_head")
                }
            model = torch.ao.quantization.quantize_dynamic(model, spec, dtype=torch.qint8)
        elif precision == "int8-weight-only":
            from lio.engines.woq import quantize_weight_only_int8

            model = quantize_weight_only_int8(model)
        return model

    # ------------------------------------------------------------------ port
    @property
    def info(self) -> EngineInfo:
        return self._info

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def render(self, prompt: ChatPrompt | str) -> str:
        if isinstance(prompt, str):
            return prompt
        messages = ([{"role": "system", "content": prompt.system}] if prompt.system else []) + [
            {"role": "user", "content": prompt.user}
        ]
        return str(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    def _gen_kwargs(self, max_new_tokens: int, fixed_length: bool) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "repetition_penalty": 1.0,  # pure greedy: model cards often ship a penalty in generation_config
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if fixed_length:
            kw["min_new_tokens"] = max_new_tokens
        if self.assistant is not None:
            kw["assistant_model"] = self.assistant
            if self.num_assistant_tokens:
                kw["num_assistant_tokens"] = self.num_assistant_tokens
        if self.prompt_lookup_tokens:
            kw["prompt_lookup_num_tokens"] = self.prompt_lookup_tokens
        return kw

    def generate(
        self, prompt: ChatPrompt | str, max_new_tokens: int, *, fixed_length: bool = False
    ) -> GenerationResult:
        torch = _torch()
        text = self.render(prompt)
        t0 = time.perf_counter()
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=isinstance(prompt, str))
        input_ids = enc.input_ids.to(self.device)
        kwargs = self._gen_kwargs(max_new_tokens, fixed_length)
        cached_tokens = 0
        if (
            self._prefix_cache is not None
            and isinstance(prompt, ChatPrompt)
            and prompt.system == self._prefix_text
        ):
            n = self._prefix_ids.shape[-1]
            if input_ids.shape[-1] > n and torch.equal(input_ids[0, :n], self._prefix_ids[0]):
                kwargs["past_key_values"] = copy.deepcopy(self._prefix_cache)
                cached_tokens = int(n)
        streamer = TimingStreamer(t0)
        recorder = _AcceptanceRecorder()
        with torch.inference_mode(), recorder.patch():
            out = self.model.generate(
                input_ids, attention_mask=torch.ones_like(input_ids), streamer=streamer, **kwargs
            )
        total = time.perf_counter() - t0
        new_ids = out[0, input_ids.shape[-1] :]
        extra: dict[str, Any] = {"cached_prefix_tokens": cached_tokens, "stream_chunks": streamer.chunks}
        extra.update(recorder.stats())
        return GenerationResult(
            text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
            prompt_tokens=int(input_ids.shape[-1]),
            new_tokens=int(new_ids.shape[-1]),
            ttft_s=streamer.first_token_s if streamer.first_token_s is not None else total,
            total_s=streamer.last_token_s if streamer.last_token_s is not None else total,
            extra=extra,
        )

    def generate_batch(self, prompts: list[ChatPrompt], max_new_tokens: int) -> BatchResult:
        torch = _torch()
        texts = [self.render(p) for p in prompts]
        self.tokenizer.padding_side = "left"
        t0 = time.perf_counter()
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.device
        )
        kwargs = self._gen_kwargs(max_new_tokens, fixed_length=True)
        kwargs.pop("assistant_model", None)  # assisted generation is batch-size-1 only in transformers
        kwargs.pop("prompt_lookup_num_tokens", None)
        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        total = time.perf_counter() - t0
        new = out[:, enc.input_ids.shape[-1] :]
        pad = self.tokenizer.pad_token_id
        counts = [int((row != pad).sum()) if pad is not None else int(row.shape[-1]) for row in new]
        return BatchResult(
            texts=self.tokenizer.batch_decode(new, skip_special_tokens=True),
            new_tokens=[max(c, 1) for c in counts],
            total_s=total,
        )

    def perplexity(self, text: str, max_tokens: int) -> float:
        torch = _torch()
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_tokens]
        ids = ids.to(self.device)
        with torch.inference_mode():
            out = self.model(ids, labels=ids)
        return float(math.exp(float(out.loss)))

    # -------------------------------------------------------- prefix caching
    def warm_prefix(self, system: str) -> float:
        """Run the shared system-prompt prefix once and keep its KV cache.

        The prefix is the chat-template rendering of a system-only conversation; ``generate`` only
        reuses it when the full prompt's token ids really start with these ids.
        """
        torch = _torch()
        from transformers import DynamicCache

        prefix_text = str(
            self.tokenizer.apply_chat_template([{"role": "system", "content": system}], tokenize=False)
        )
        t0 = time.perf_counter()
        ids = self.tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(
            self.device
        )
        cache = DynamicCache()
        with torch.inference_mode():
            self.model(ids, past_key_values=cache, use_cache=True)
        self._prefix_text, self._prefix_ids, self._prefix_cache = system, ids, cache
        return time.perf_counter() - t0

    def clear_prefix_cache(self) -> None:
        self._prefix_text = self._prefix_ids = self._prefix_cache = None

    def close(self) -> None:
        self.model = None
        self.assistant = None
        self.clear_prefix_cache()
        import gc

        gc.collect()
