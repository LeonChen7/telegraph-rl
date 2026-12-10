"""Compressors (methods) and the evaluation loop.

A compressor maps (passage, budget) -> telegram. Baselines that need no
training are first-class citizens: if a prompt or best-of-N already solves
the task, RL has nothing to add -- that is exactly what step 0 checks.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from .data import Passage
from .generation import GenConfig, generate_text
from .metrics import count_words, telegram_stats, words
from .prompts import CLERK_SYSTEM, chat_prompt, clerk_user
from .reward import Score, TelegramScorer

Task = tuple[Passage, int]


class Compressor:
    name = "compressor"
    finished: list[bool] | None = None   # per telegram of the last compress(); None = all finished

    def compress(self, tasks: list[Task]) -> list[str]:  # pragma: no cover
        raise NotImplementedError


class FullText(Compressor):
    """Upper bound on fidelity; ignores the budget entirely."""
    name = "full-text"

    def compress(self, tasks):
        return [p.context for p, _ in tasks]


class Truncate(Compressor):
    """First `budget` words. The dumbest baseline that always obeys the budget."""
    name = "truncate"

    def compress(self, tasks):
        out = []
        for p, b in tasks:
            ws = words(p.context)
            out.append(" ".join(ws[:b]))
        return out


class FixedTelegrams(Compressor):
    """Telegrams written in advance (e.g. by hand), looked up by passage id."""

    def __init__(self, table: dict[tuple[str, int], str], name: str = "reference"):
        self.table, self.name = table, name

    def compress(self, tasks):
        return [self.table.get((p.id, b), "") for p, b in tasks]


class PolicyCompressor(Compressor):
    def __init__(self, model, tokenizer, style: str, variant: str = "clerk",
                 gen: GenConfig | None = None, name: str = "policy", batch_size: int = 64):
        self.model, self.tok, self.style, self.variant = model, tokenizer, style, variant
        self.gen = gen or GenConfig(max_new_tokens=96, temperature=0.0)
        self.name, self.batch_size = name, batch_size

    def prompts(self, tasks):
        return [chat_prompt(CLERK_SYSTEM, clerk_user(p.context, b, self.variant), self.style)
                for p, b in tasks]

    @torch.no_grad()
    def compress(self, tasks):
        self.model.eval()
        texts, self.finished = generate_text(self.model, self.tok, self.prompts(tasks), self.gen,
                                             batch_size=self.batch_size, return_finished=True)
        return texts


class BestOfN(Compressor):
    """Sample n telegrams, keep the one with the highest reward.

    The selection uses the gold answers, so this is an ORACLE: it shows what
    spending n x inference could buy. "RL with one sample matches best-of-n"
    is the headline we want to be able to claim (or refute).
    """

    def __init__(self, base: PolicyCompressor, scorer: TelegramScorer, n: int = 8,
                 temperature: float = 1.0):
        self.base, self.scorer, self.n = base, scorer, n
        self.gen = GenConfig(base.gen.max_new_tokens, temperature, 1.0)
        self.name = f"best-of-{n}"
        self.samples: list[dict] = []   # every candidate, for later analysis

    @torch.no_grad()
    def compress(self, tasks):
        rep = [t for t in tasks for _ in range(self.n)]
        texts, fin = generate_text(self.base.model, self.base.tok, self.base.prompts(rep), self.gen,
                                   batch_size=self.base.batch_size, return_finished=True)
        scores = self.scorer.score([(t, b, p) for t, (p, b) in zip(texts, rep)], fin)
        out, self.finished = [], []
        for i, (p, b) in enumerate(tasks):
            group = list(zip(texts[i * self.n:(i + 1) * self.n], scores[i * self.n:(i + 1) * self.n]))
            best = max(range(len(group)), key=lambda j: group[j][1].reward)
            out.append(group[best][0])
            self.finished.append(group[best][1].finished)
            for j, (t, s) in enumerate(group):
                self.samples.append({"passage_id": p.id, "budget": b, "sample": j, "chosen": j == best,
                                     "telegram": t, "words": s.words, "finished": s.finished,
                                     "reward": round(s.reward, 4), "f1": s.mean_f1, "answers": s.answers})
        return out


class LLMLingua2(Compressor):
    """Microsoft's extractive token classifier (optional: pip install llmlingua)."""
    name = "llmlingua-2"

    def __init__(self, device: str = "cpu"):
        from llmlingua import PromptCompressor

        self.pc = PromptCompressor(
            model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            use_llmlingua2=True, device_map=device)

    def compress(self, tasks):
        out = []
        for p, b in tasks:
            rate = min(1.0, b / max(1, count_words(p.context)))
            out.append(self.pc.compress_prompt(p.context, rate=rate)["compressed_prompt"])
        return out


# region: evaluate
def evaluate(compressor: Compressor, tasks: list[Task], scorer: TelegramScorer,
             keep_rows: bool = True, texts: list[str] | None = None,
             finished: list[bool] | None = None) -> dict:
    """Run a method on every (passage, budget) and summarise per budget.

    over_budget  : fraction of telegrams breaking the budget (lower is better)
    unfinished   : fraction cut off by the generation limit (score 0, like over budget)
    f1           : mean receiver F1, whether or not the budget was kept
    reward       : gated score -- the number we actually optimise
    ratio        : telegram words / passage words

    Pass ``texts`` (and their ``finished`` flags) to score telegrams written earlier
    (e.g. the same telegrams under another receiver) without generating them again.
    """
    calls0 = scorer.receiver.calls
    if texts is None:
        texts = compressor.compress(tasks)
        finished = compressor.finished
    scores: list[Score] = scorer.score([(t, b, p) for t, (p, b) in zip(texts, tasks)], finished)
    by_budget: dict[int, list] = defaultdict(list)
    rows = []
    for text, (p, b), s in zip(texts, tasks, scores):
        by_budget[b].append((p, s))
        if keep_rows:
            rows.append({"passage_id": p.id, "budget": b, "telegram": text, "words": s.words,
                         "over_budget": s.over_budget, "finished": s.finished,
                         "reward": round(s.reward, 4), "f1": s.mean_f1, "answers": s.answers,
                         "stats": telegram_stats(text)})

    def summarise(items):
        n = max(1, len(items))
        f1s = [s.mean_f1 for _, s in items if s.mean_f1 is not None]
        return {
            "n": len(items),
            "over_budget": sum(s.over_budget for _, s in items) / n,
            "unfinished": sum(not s.finished for _, s in items) / n,
            "reward": sum(s.reward for _, s in items) / n,
            "f1": sum(f1s) / len(f1s) if f1s else None,
            "words": sum(s.words for _, s in items) / n,
            "ratio": sum(s.words / max(1, p.n_words) for p, s in items) / n,
        }

    all_items = [x for v in by_budget.values() for x in v]
    return {
        "method": compressor.name,
        "receiver": scorer.receiver.name,
        "overall": summarise(all_items),
        "per_budget": {str(b): summarise(v) for b, v in sorted(by_budget.items())},
        "receiver_calls": scorer.receiver.calls - calls0,
        "rows": rows,
    }
# endregion


def markdown_table(results: list[dict]) -> str:
    lines = ["| method | receiver | budget | over-budget | unfinished | F1 | reward | words | ratio |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for b, s in r["per_budget"].items():
            f1 = "-" if s["f1"] is None else f"{s['f1']:.3f}"
            lines.append(f"| {r['method']} | {r['receiver']} | {b} | {s['over_budget']:.1%} | "
                         f"{s.get('unfinished', 0.0):.1%} | {f1} | {s['reward']:.3f} | {s['words']:.1f} | "
                         f"{s['ratio']:.2f} |")
    return "\n".join(lines)
