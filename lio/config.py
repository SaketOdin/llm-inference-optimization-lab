"""Typed configuration loaded from ``LIO_``-prefixed environment variables (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LIO_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "llm-inference-lab"

    # --- Benchmark harness
    suite: str = "configs/suites/smoke.yaml"
    reports_dir: str = "reports"
    seed: int = 1234
    torch_threads: int = 0  # 0 = let torch decide (physical cores)
    hardware_profiles: str = "configs/hardware_profiles.yaml"
    api_pricing: str = "configs/api_pricing.yaml"

    # --- Serving (FastAPI mini-server). "fake" needs no model; "hf" loads a real model on CPU.
    serve_engine: Literal["fake", "hf"] = "fake"
    serve_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    serve_precision: Literal["fp32", "bf16", "int8-dynamic", "int8-weight-only"] = "bf16"
    serve_max_new_tokens: int = 128
    serve_prefix_cache: bool = True
    serve_system_prompt: str = "You are a concise, helpful assistant."


@lru_cache
def get_settings() -> Settings:
    return Settings()
