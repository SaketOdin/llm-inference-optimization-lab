"""Adapter contracts that hold on any machine (no model downloads)."""

from __future__ import annotations

import sys

import pytest

from lio import hardware
from lio.container import build_engine
from lio.domain import NotRunHere
from lio.engines.fake import FakeEngine
from lio.ports import InferenceEngine, PrefixCachingEngine
from lio.suite import SuiteConfig, VariantSpec


def test_fake_engine_satisfies_ports() -> None:
    e = FakeEngine()
    assert isinstance(e, InferenceEngine) and isinstance(e, PrefixCachingEngine)
    r = e.generate("one two three", 5, fixed_length=True)
    assert r.new_tokens == 5 and r.ttft_s <= r.total_s and r.decode_tps > 0


def test_gpu_adapters_report_not_run_without_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            pytest.skip("a GPU is present")
    except ImportError:
        pass
    suite = SuiteConfig(name="t")
    for kind in ("bnb4", "gptq", "awq", "vllm"):
        with pytest.raises(NotRunHere):
            build_engine(VariantSpec(name=kind, kind=kind), suite)


def test_gguf_without_llama_cpp_is_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    spec = VariantSpec(name="q4", kind="gguf", repo="r", file="f.gguf")
    with pytest.raises(NotRunHere):
        build_engine(spec, SuiteConfig(name="t"))


def test_python_build_labels_emulation() -> None:
    assert "emulation" in hardware.python_build("ARM64", "3.13 [MSC v.1944 64 bit (AMD64)]")
    assert hardware.python_build("AMD64", "3.12 [MSC v.1944 64 bit (AMD64)]") == "AMD64 (native)"
    hw = hardware.collect()
    assert hw.cpu_model and hw.ram_total_gb > 0 and "pydantic" in hw.libraries
    assert "GPU:" in hardware.describe(hw)
