"""Benchmark suite configuration (YAML -> typed pydantic models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

EngineKind = Literal["hf", "gguf", "bnb4", "gptq", "awq", "vllm", "fake"]


class VariantSpec(BaseModel):
    name: str
    kind: EngineKind = "hf"
    model: str | None = None  # defaults to the suite's base model
    precision: str = "fp32"
    repo: str | None = None  # gguf: HF repo holding the .gguf file
    file: str | None = None  # gguf: filename in that repo
    engine_args: dict[str, Any] = Field(default_factory=dict)  # vllm


class QualityConfig(BaseModel):
    qa_path: str = "data/qa.jsonl"
    qa_limit: int | None = None
    ppl_path: str = "data/ppl_sample.txt"
    ppl_max_tokens: int = 256


class QuantizationConfig(BaseModel):
    enabled: bool = True
    prompt: str = "Explain in two sentences why caching makes repeated work faster."
    variants: list[VariantSpec] = Field(default_factory=lambda: [VariantSpec(name="hf-fp32")])


class SimConfig(BaseModel):
    n_requests: int = 200
    arrival_rates: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])  # requests / second
    max_batch: int = 8
    static_timeout_s: float = 0.5
    output_tokens_min: int = 16
    output_tokens_max: int = 128


class BatchingConfig(BaseModel):
    enabled: bool = True
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 2, 4, 8])
    sim: SimConfig = Field(default_factory=SimConfig)
    vllm: VariantSpec | None = None


class KVCacheConfig(BaseModel):
    enabled: bool = True
    system_prompt_repeat: int = 6  # how many times the policy paragraph is repeated (prefix length knob)
    queries: list[str] = Field(
        default_factory=lambda: [
            "Can I return an opened item?",
            "How long does a refund take?",
            "Do you ship internationally?",
        ]
    )
    max_new_tokens: int = 8


class SpeculativeConfig(BaseModel):
    enabled: bool = True
    target: str | None = None  # defaults to base model
    draft: str | None = None  # same tokenizer family as target; None = skip the draft-model variant
    prompt_lookup_tokens: int | None = 10
    num_assistant_tokens: int | None = None
    max_new_tokens: int = 48


class ContextConfig(BaseModel):
    enabled: bool = True
    lengths: list[int] = Field(default_factory=lambda: [128, 512, 1024, 2048])
    max_new_tokens: int = 8


class Experiments(BaseModel):
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    batching: BatchingConfig = Field(default_factory=BatchingConfig)
    kv_cache: KVCacheConfig = Field(default_factory=KVCacheConfig)
    speculative: SpeculativeConfig = Field(default_factory=SpeculativeConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)


class SuiteConfig(BaseModel):
    name: str
    description: str = ""
    seed: int = 1234
    warmup: int = 1
    repeats: int = 3
    max_new_tokens: int = 32
    threads: int = 0
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    quality: QualityConfig = Field(default_factory=QualityConfig)
    experiments: Experiments = Field(default_factory=Experiments)


def load_suite(path: str | Path) -> SuiteConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SuiteConfig.model_validate(data)
