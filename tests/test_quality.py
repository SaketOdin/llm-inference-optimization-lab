from __future__ import annotations

from lio.container import resolve_path
from lio.engines.fake import FakeEngine
from lio.quality import agreement, load_qa, parse_choice, qa_accuracy, qa_prompt


def test_bundled_qa_set_is_valid() -> None:
    items = load_qa(resolve_path("data/qa.jsonl"))
    assert len(items) == 24
    assert len({i.id for i in items}) == 24
    assert all(len(i.choices) == 4 and i.answer in "ABCD" for i in items)
    assert load_qa(resolve_path("data/qa.jsonl"), limit=5)[-1].id == "q05"


def test_parse_choice() -> None:
    assert parse_choice("B") == "B"
    assert parse_choice(" c. 366") == "C"
    assert parse_choice("The answer is D") == "D"
    assert parse_choice("Mars", ["Venus", "Mars"]) == "B"
    assert parse_choice("no idea") is None


def test_prompt_lists_choices() -> None:
    item = load_qa(resolve_path("data/qa.jsonl"))[0]
    p = qa_prompt(item)
    assert "A. Venus" in p.user and "letter" in p.system


def test_accuracy_and_agreement_with_fake_engine() -> None:
    items = load_qa(resolve_path("data/qa.jsonl"))
    acc, preds = qa_accuracy(FakeEngine(answer="B"), items)
    assert acc == sum(i.answer == "B" for i in items) / len(items)
    assert agreement(preds, preds) == 1.0
    assert agreement(preds, ["?"] * len(preds)) == 0.0
    assert agreement([], []) == 0.0
