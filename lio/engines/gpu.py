"""GPU-only adapters. IMPLEMENTED BUT NOT RUN in this repository.

The author's machine and GitHub CI are CPU-only, so every factory here first checks for CUDA and
raises :class:`NotRunHere` otherwise. The runner turns that into a ``not_run`` row in the report:
no GPU number is ever produced without a GPU. See README "GPU results: not run".

Run them on a GPU box with::

    pip install -e ".[ml,gpu,dev]"
    lio bench --suite configs/suites/gpu.yaml
"""

from __future__ import annotations

import time
from typing import Any

from lio.domain import BatchResult, ChatPrompt, EngineInfo, GenerationResult, NotRunHere
from lio.engines.hf import HFEngine


def require_cuda() -> None:
    try:
        import torch
    except ImportError as exc:
        raise NotRunHere("torch not installed") from exc
    if not torch.cuda.is_available():
        raise NotRunHere("requires a CUDA GPU; none detected (CPU-only machine)")


def bnb_4bit_engine(model_id: str, *, name: str = "hf-bnb-nf4") -> HFEngine:
    """bitsandbytes NF4 4-bit weights, fp16 compute."""
    require_cuda()
    import torch
    from transformers import BitsAndBytesConfig

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    return HFEngine(
        model_id,
        name=name,
        precision="nf4",
        device="cuda",
        measure_size=False,
        load_kwargs={"quantization_config": qcfg, "device_map": "cuda"},
    )


def prequantized_engine(model_id: str, *, name: str, precision: str) -> HFEngine:
    """Pre-quantized GPTQ / AWQ checkpoints (e.g. ``Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4``).

    transformers dispatches to the GPTQ/AWQ kernels from the checkpoint's ``quantization_config``.
    """
    require_cuda()
    import torch

    return HFEngine(
        model_id,
        name=name,
        precision=precision,
        device="cuda",
        measure_size=False,
        load_kwargs={"device_map": "cuda", "dtype": torch.float16},
    )


class VLLMEngine:
    """vLLM adapter: PagedAttention, continuous batching, automatic prefix caching, speculative decoding.

    ``engine_args`` is passed to ``vllm.LLM`` verbatim, e.g.::

        {"enable_prefix_caching": true, "max_num_seqs": 64, "gpu_memory_utilization": 0.85,
         "speculative_config": {"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}}
    """

    def __init__(
        self, model_id: str, *, name: str = "vllm", engine_args: dict[str, Any] | None = None
    ) -> None:
        require_cuda()
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise NotRunHere(f"vllm not installed: {exc}") from exc
        self._SamplingParams = SamplingParams
        self.llm = LLM(model=model_id, **(engine_args or {}))
        self.tokenizer = self.llm.get_tokenizer()
        self._info = EngineInfo(
            name=name,
            backend="vllm",
            model_id=model_id,
            precision="fp16/bf16",
            device="cuda",
            notes=str(engine_args or {}),
        )

    @property
    def info(self) -> EngineInfo:
        return self._info

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _render(self, p: ChatPrompt | str) -> str:
        if isinstance(p, str):
            return p
        msgs = ([{"role": "system", "content": p.system}] if p.system else []) + [
            {"role": "user", "content": p.user}
        ]
        return str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    def _params(self, max_new_tokens: int, fixed_length: bool) -> Any:
        return self._SamplingParams(
            temperature=0.0, max_tokens=max_new_tokens, min_tokens=max_new_tokens if fixed_length else 0
        )

    def generate(
        self, prompt: ChatPrompt | str, max_new_tokens: int, *, fixed_length: bool = False
    ) -> GenerationResult:
        t0 = time.perf_counter()
        out = self.llm.generate([self._render(prompt)], self._params(max_new_tokens, fixed_length))[0]
        total = time.perf_counter() - t0
        m = getattr(out, "metrics", None)
        ttft = (m.first_token_time - m.arrival_time) if m and getattr(m, "first_token_time", None) else total
        comp = out.outputs[0]
        return GenerationResult(
            text=comp.text,
            prompt_tokens=len(out.prompt_token_ids),
            new_tokens=len(comp.token_ids),
            ttft_s=ttft,
            total_s=total,
        )

    def generate_batch(self, prompts: list[ChatPrompt], max_new_tokens: int) -> BatchResult:
        t0 = time.perf_counter()
        outs = self.llm.generate([self._render(p) for p in prompts], self._params(max_new_tokens, True))
        return BatchResult(
            texts=[o.outputs[0].text for o in outs],
            new_tokens=[len(o.outputs[0].token_ids) for o in outs],
            total_s=time.perf_counter() - t0,
        )

    def perplexity(self, text: str, max_tokens: int) -> float:
        import math

        ids = self.tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        params = self._SamplingParams(max_tokens=1, prompt_logprobs=0)
        out = self.llm.generate([{"prompt_token_ids": ids}], params)[0]
        lps = [next(iter(d.values())).logprob for d in out.prompt_logprobs[1:] if d]
        return float(math.exp(-sum(lps) / max(len(lps), 1)))

    def close(self) -> None:
        del self.llm
