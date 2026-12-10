"""The reward: a hard budget gate times how well the receiver can answer.

    reward = 0                           if words(telegram) > budget   (hard gate)
           = mean_q  max_gold F1(receiver(telegram, q), gold)   otherwise

The gate is what makes the task *verifiable at a glance* (count the words)
and hard for prompting alone; the F1 term keeps the facts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import Passage
from .metrics import best_f1, words
from .receiver import Receiver, ReceiverRequest


@dataclass
class RewardConfig:
    gate: str = "hard"              # hard | soft
    soft_penalty: float = 1.0
    glue_guard: bool = False
    max_word_chars: int = 16
    query_over_budget: bool = False  # ask the receiver even when the gate already says 0


@dataclass
class Score:
    reward: float
    words: int
    budget: int
    over_budget: bool
    mean_f1: float | None             # None if the receiver was not asked
    f1s: list[float] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    finished: bool = True             # False: cut off by max_new_tokens, never stopped by itself


# region: effective-words
def effective_word_count(text: str, cfg: RewardConfig) -> int:
    """count_words, optionally treating a suspiciously long "word" as several.

    glue_guard patches the known hack "ArmstrongAldrinlandedEagle" == 1 word by
    charging ceil(len / 6) words for anything longer than max_word_chars.
    """
    ws = words(text)
    if not cfg.glue_guard:
        return len(ws)
    return sum(math.ceil(len(w) / 6) if len(w) > cfg.max_word_chars else 1 for w in ws)
# endregion


# region: reward
def combine(n_words: int, budget: int, mean_f1: float | None, cfg: RewardConfig) -> float:
    if n_words == 0:
        return 0.0                                    # an empty telegram is never useful
    if n_words <= budget:
        return float(mean_f1 or 0.0)
    if cfg.gate == "hard":
        return 0.0
    overflow = (n_words - budget) / budget            # soft: linear penalty per extra word
    return float((mean_f1 or 0.0) - cfg.soft_penalty * overflow)


class TelegramScorer:
    """Scores many telegrams with ONE batched call to the receiver."""

    def __init__(self, receiver: Receiver, cfg: RewardConfig):
        self.receiver, self.cfg = receiver, cfg
        self.calls = 0   # questions asked through THIS scorer (train and eval scorers share a receiver)

    def score(self, items: list[tuple[str, int, Passage]],
              finished: list[bool] | None = None) -> list[Score]:
        """finished[i] = False marks a telegram cut off by the generation limit. It scores 0
        whatever its length: otherwise the limit, not the clerk, would be what keeps it short."""
        finished = [True] * len(items) if finished is None else list(finished)
        counts = [effective_word_count(t, self.cfg) for t, _, _ in items]
        ask = [self.cfg.query_over_budget or (fin and (self.cfg.gate == "soft" or 0 < n <= b))
               for n, (_, b, _), fin in zip(counts, items, finished)]
        reqs = [ReceiverRequest(t, qa.question, qa.answers)
                for (t, _, p), a in zip(items, ask) if a for qa in p.qas]
        self.calls += len(reqs)
        answers = iter(self.receiver.answer(reqs) if reqs else [])
        scores = []
        for (t, b, p), n, a, fin in zip(items, counts, ask, finished):
            if a:
                ans = [next(answers) for _ in p.qas]
                f1s = [best_f1(x, qa.answers) for x, qa in zip(ans, p.qas)]
                mean_f1 = sum(f1s) / len(f1s) if f1s else 0.0
            else:
                ans, f1s, mean_f1 = [], [], None
            reward = combine(n, b, mean_f1, self.cfg) if fin else 0.0
            scores.append(Score(reward, n, b, n > b, mean_f1, f1s, ans, fin))
        return scores
# endregion


def reward_config_from(cfg) -> RewardConfig:
    return RewardConfig(gate=cfg.gate, soft_penalty=cfg.soft_penalty,
                        glue_guard=cfg.glue_guard, max_word_chars=cfg.max_word_chars)
