"""Real transformers engine on a tiny random-weight model (a few MB). Marked ``ml``."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from lio.domain import ChatPrompt  # noqa: E402

pytestmark = pytest.mark.ml
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def engine():
    from lio.engines.hf import HFEngine

    e = HFEngine(TINY, measure_size=True)
    # the tiny test model has no chat template; give it a trivial one
    e.tokenizer.chat_template = (
        "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    yield e
    e.close()


def test_generate_fixed_length_and_timing(engine) -> None:  # type: ignore[no-untyped-def]
    r = engine.generate("hello world", 6, fixed_length=True)
    assert r.new_tokens == 6
    assert 0 < r.ttft_s <= r.total_s
    assert engine.info.size_on_disk_bytes and engine.info.size_on_disk_bytes > 0


def test_prefix_cache_reuses_kv_and_keeps_output(engine) -> None:  # type: ignore[no-untyped-def]
    p = ChatPrompt(system="policy text " * 20, user="question?")
    cold = engine.generate(p, 5, fixed_length=True)
    engine.warm_prefix(p.system)
    warm = engine.generate(p, 5, fixed_length=True)
    engine.clear_prefix_cache()
    assert warm.extra["cached_prefix_tokens"] > 0
    assert warm.text == cold.text


def test_batch_and_perplexity(engine) -> None:  # type: ignore[no-untyped-def]
    b = engine.generate_batch([ChatPrompt(user="a"), ChatPrompt(user="longer prompt here")], 4)
    assert len(b.texts) == 2 and b.total_s > 0
    ppl = engine.perplexity("the quick brown fox jumps over the lazy dog", 32)
    assert math.isfinite(ppl) and ppl > 1


def test_prompt_lookup_records_acceptance_and_restores_classes(engine) -> None:  # type: ignore[no-untyped-def]
    from transformers.generation import candidate_generator as cg

    engine.prompt_lookup_tokens = 4
    try:
        r = engine.generate("a b c d a b c d a b c d", 8)
    finally:
        engine.prompt_lookup_tokens = None
    assert "acceptance_rate" in r.extra and 0.0 <= r.extra["acceptance_rate"] <= 1.0
    assert "update_candidate_strategy" not in cg.PromptLookupCandidateGenerator.__dict__


def test_int8_dynamic_is_smaller() -> None:
    from lio.engines.hf import HFEngine

    fp32 = HFEngine(TINY)
    int8 = HFEngine(TINY, precision="int8-dynamic")
    assert int8.info.size_on_disk_bytes < fp32.info.size_on_disk_bytes  # type: ignore[operator]
    assert math.isfinite(int8.perplexity("one two three four five six", 16))


def test_weight_only_int8_is_close_to_fp32() -> None:
    import torch

    from lio.engines.woq import make_woq_linear

    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 32)
    q = make_woq_linear(lin)
    x = torch.randn(4, 64)
    assert q.qweight.dtype == torch.int8
    rel = (q(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.02  # per-channel int8 weights: well under 2% relative error


def test_weight_only_engine_keeps_lm_head_fp32() -> None:
    import torch

    from lio.engines.hf import HFEngine

    e = HFEngine(TINY, precision="int8-weight-only")
    assert isinstance(e.model.lm_head, torch.nn.Linear)
    assert any(type(m).__name__ == "WeightOnlyInt8Linear" for m in e.model.modules())
    assert math.isfinite(e.perplexity("one two three four five six", 16))
