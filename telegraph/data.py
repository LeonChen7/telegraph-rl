"""Passages and their questions.

SQuAD stores one *question* per row, repeating the paragraph. We need the
opposite shape -- one *passage* with all of its questions -- because the
reward averages over several questions about the same text.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .metrics import count_words
from .utils import REPO_ROOT, read_jsonl, write_jsonl

DEMO_PATH = REPO_ROOT / "data" / "demo" / "passages.jsonl"


@dataclass
class QA:
    question: str
    answers: list[str]


@dataclass
class Passage:
    id: str
    context: str
    qas: list[QA]
    title: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_words(self) -> int:
        return count_words(self.context)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Passage":
        return Passage(
            id=str(d["id"]),
            context=d["context"],
            qas=[QA(q["question"], list(q["answers"])) for q in d["qas"]],
            title=d.get("title", ""),
            meta=d.get("meta", {}),
        )


# region: group-by-context
def group_by_context(rows: Iterable[dict]) -> list[Passage]:
    """Rows of (context, question, answers) -> passages with all their questions.

    Dict insertion order keeps the output deterministic.
    """
    grouped: dict[str, list[QA]] = defaultdict(list)
    titles: dict[str, str] = {}
    for row in rows:
        ctx = row["context"]
        answers = row["answers"]["text"] if isinstance(row["answers"], dict) else row["answers"]
        # dedupe answers but keep order (dev set has 3 annotators)
        uniq = list(dict.fromkeys(a.strip() for a in answers if a.strip()))
        if uniq:
            grouped[ctx].append(QA(row["question"].strip(), uniq))
        titles.setdefault(ctx, row.get("title", ""))
    return [
        Passage(id=f"p{i:05d}", context=ctx, qas=qas, title=titles[ctx])
        for i, (ctx, qas) in enumerate(grouped.items())
    ]
# endregion


def filter_passages(passages: list[Passage], min_words: int = 60, max_words: int = 200,
                    min_qas: int = 3, max_qas: int = 6) -> list[Passage]:
    out = []
    for p in passages:
        if min_words <= p.n_words <= max_words and len(p.qas) >= min_qas:
            out.append(Passage(p.id, p.context, p.qas[:max_qas], p.title, p.meta))
    return out


def load_squad(split: str) -> list[Passage]:
    """Download SQuAD v1.1 from the HF hub and group it by passage."""
    from datasets import load_dataset  # heavy import, only when needed

    rows = load_dataset("rajpurkar/squad", split=split)
    return group_by_context(rows)


def load_passages(path: str | Path) -> list[Passage]:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    return [Passage.from_json(d) for d in read_jsonl(path)]


def save_passages(path: str | Path, passages: list[Passage]) -> None:
    write_jsonl(path, (p.to_json() for p in passages))


def load_demo() -> list[Passage]:
    return load_passages(DEMO_PATH)


def sample_tasks(passages: list[Passage], budgets: list[int], n: int,
                 rng: random.Random) -> list[tuple[Passage, int]]:
    """n (passage, budget) pairs. Each budget is drawn independently, so one
    model learns to obey *any* budget given in the prompt."""
    return [(rng.choice(passages), rng.choice(budgets)) for _ in range(n)]


def length_stats(passages: list[Passage]) -> dict:
    lengths = sorted(p.n_words for p in passages)
    nq = sorted(len(p.qas) for p in passages)
    if not lengths:
        return {"passages": 0}
    mid = len(lengths) // 2
    return {
        "passages": len(passages),
        "words_min": lengths[0], "words_median": lengths[mid], "words_max": lengths[-1],
        "qas_min": nq[0], "qas_median": nq[mid], "qas_max": nq[-1],
        "qas_total": sum(nq),
    }
