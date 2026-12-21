"""Quality metrics: perplexity on a text sample and accuracy on a bundled multiple-choice set.

Both datasets in ``data/`` were written for this repository (MIT, like the code); see data/README.md.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from lio.domain import ChatPrompt
from lio.ports import InferenceEngine

LETTERS = "ABCD"
QA_SYSTEM = "You answer multiple-choice questions. Reply with only the letter of the correct choice."
_LETTER = re.compile(r"\b([ABCD])\b")


@dataclass(frozen=True)
class QAItem:
    id: str
    question: str
    choices: list[str]
    answer: str


def load_qa(path: str | Path, limit: int | None = None) -> list[QAItem]:
    items: list[QAItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        items.append(
            QAItem(id=d["id"], question=d["question"], choices=list(d["choices"]), answer=d["answer"])
        )
    return items[:limit] if limit else items


def qa_prompt(item: QAItem) -> ChatPrompt:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item.choices))
    return ChatPrompt(system=QA_SYSTEM, user=f"{item.question}\n{opts}\nAnswer:")


def parse_choice(text: str, choices: list[str] | None = None) -> str | None:
    """First standalone A-D letter; falls back to matching a choice's text."""
    m = _LETTER.search(text.strip().upper()[:40])
    if m:
        return m.group(1)
    if choices:
        low = text.lower()
        for i, c in enumerate(choices):
            if c.lower() in low:
                return LETTERS[i]
    return None


def qa_accuracy(
    engine: InferenceEngine, items: list[QAItem], max_new_tokens: int = 4
) -> tuple[float, list[str]]:
    """Greedy-decode each item; returns (accuracy, predicted letters or '?')."""
    preds: list[str] = []
    correct = 0
    for item in items:
        out = engine.generate(qa_prompt(item), max_new_tokens)
        pred = parse_choice(out.text, item.choices) or "?"
        preds.append(pred)
        correct += int(pred == item.answer)
    return (correct / len(items) if items else 0.0), preds


def agreement(a: list[str], b: list[str]) -> float:
    """Fraction of items where two variants give the same answer (stability vs baseline)."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
