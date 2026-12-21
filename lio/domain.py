"""Domain types shared by engines, experiments, reports and the server. No ML imports here."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"

Status = Literal["ok", "not_run", "error"]


class ChatPrompt(BaseModel):
    """A chat-style prompt. Engines render it with their own chat template."""

    system: str = ""
    user: str


class GenerationResult(BaseModel):
    text: str
    prompt_tokens: int
    new_tokens: int
    ttft_s: float  # wall time from call to first generated token
    total_s: float  # wall time from call to last generated token
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def decode_tps(self) -> float:
        """Decode throughput: tokens after the first, over the time after the first token."""
        if self.new_tokens <= 1 or self.total_s <= self.ttft_s:
            return 0.0
        return (self.new_tokens - 1) / (self.total_s - self.ttft_s)

    @property
    def e2e_tps(self) -> float:
        return self.new_tokens / self.total_s if self.total_s > 0 else 0.0


class BatchResult(BaseModel):
    texts: list[str]
    new_tokens: list[int]
    total_s: float

    @property
    def throughput_tps(self) -> float:
        return sum(self.new_tokens) / self.total_s if self.total_s > 0 else 0.0


class EngineInfo(BaseModel):
    name: str  # variant label, e.g. "hf-fp32"
    backend: str  # "transformers" | "llama.cpp" | "vllm" | "fake" ...
    model_id: str
    precision: str
    device: str = "cpu"
    size_on_disk_bytes: int | None = None
    notes: str = ""


class HardwareInfo(BaseModel):
    cpu_model: str
    physical_cores: int | None
    logical_cores: int | None
    ram_total_gb: float
    os: str
    python: str
    machine: str
    python_build: str = ""  # e.g. "AMD64 build on ARM64 host (emulated)"
    gpu: str = "none"
    torch_threads: int | None = None
    libraries: dict[str, str] = Field(default_factory=dict)


class VariantResult(BaseModel):
    """One row of a benchmark: an (experiment, variant) pair and what we measured."""

    experiment: str
    variant: str
    status: Status
    reason: str = ""
    engine: EngineInfo | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    quality: dict[str, float | None] = Field(default_factory=dict)
    series: dict[str, list[float]] = Field(default_factory=dict)  # for curves (x/y lists)
    simulated: bool = False  # True when numbers come from a calibrated simulation, not direct timing


class BenchmarkReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    created_at: str
    suite: str
    seed: int
    hardware: HardwareInfo
    settings: dict[str, Any] = Field(default_factory=dict)
    results: list[VariantResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def by_experiment(self, experiment: str) -> list[VariantResult]:
        return [r for r in self.results if r.experiment == experiment]


class NotRunHere(RuntimeError):  # noqa: N818 - reads better at call sites than NotRunHereError
    """Raised by adapters whose hardware/library is not available (e.g. GPU-only paths on CPU)."""
