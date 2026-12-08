"""The rulers: how we count words and how we grade an answer.

Everything downstream (budget gate, reward, evaluation) depends on these few
functions, so they are kept tiny and fully deterministic.
"""

from __future__ import annotations

import re
import string
from collections import Counter

# region: count-words
# A "word" is a run of letters/digits. Digits may contain internal "." or ","
# (1,250.50 is one word). Punctuation and symbols are free, which is exactly
# what telegraphese wants: "Armstrong+Aldrin" costs 2 words, ":" costs 0.
#
# Known hole (left open on purpose): glued words such as "moonlanding" count
# as one word. RL may discover it -- a real reward-hacking case to study.
_WORD = re.compile(r"[^\W_]+(?:[.,]\d+)*")


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def count_words(text: str) -> int:
    return len(_WORD.findall(text))
# endregion


# region: token-f1
def normalize(s: str) -> str:
    """SQuAD-style normalisation: lowercase, drop punctuation and articles."""
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    """Token-level F1 between a predicted answer and one gold answer.

    Continuous (not 0/1) on purpose: GRPO learns from score *differences*
    inside a group, and a binary score often gives a whole group the same
    value, i.e. zero advantage and no learning signal.
    """
    pred_n = normalize(pred).split()
    gold_n = normalize(gold).split()
    if not pred_n or not gold_n:
        return float(pred_n == gold_n)
    # multiset intersection: repeating a correct word does not earn more
    overlap = sum((Counter(pred_n) & Counter(gold_n)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_n)
    recall = overlap / len(gold_n)
    # harmonic mean: dominated by the smaller of the two
    return 2 * precision * recall / (precision + recall)


def best_f1(pred: str, golds: list[str]) -> float:
    """SQuAD dev questions have several annotated answers; take the best."""
    if not golds:
        return 0.0
    return max(f1_score(pred, g) for g in golds)
# endregion


# --------------------------------------------------------------------------
# Telegraphese statistics, used to watch the language drift during RL.
# --------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "it", "that", "this", "with",
    "as", "by", "from", "which", "who", "has", "have", "had",
}


def telegram_stats(text: str, glue_len: int = 13) -> dict[str, float]:
    ws = words(text)
    n = len(ws)
    if n == 0:
        return {"words": 0, "avg_word_len": 0.0, "stopword_rate": 0.0,
                "glued_rate": 0.0, "digit_rate": 0.0, "symbols_per_word": 0.0}
    symbols = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return {
        "words": n,
        "avg_word_len": sum(len(w) for w in ws) / n,
        "stopword_rate": sum(w.lower() in STOPWORDS for w in ws) / n,
        "glued_rate": sum(len(w) >= glue_len for w in ws) / n,
        "digit_rate": sum(any(c.isdigit() for c in w) for w in ws) / n,
        "symbols_per_word": symbols / n,
    }
