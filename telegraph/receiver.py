"""Receivers read a telegram and answer questions about the original passage.

Three implementations share one interface:

* LexicalReceiver  - deterministic keyword-coverage proxy. Needs no model, so
                     tests, smoke runs and the web game work offline. It is
                     NOT a language model: it can "answer" only with gold words
                     that literally appear in the telegram.
* ModelReceiver    - a frozen local LLM (our own Qwen3 implementation).
* OpenAIReceiver   - any OpenAI-compatible endpoint (vLLM server, API model).
                     Used for the receiver-transfer experiment.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from .data import Passage
from .generation import GenConfig, generate_text
from .metrics import best_f1, normalize, words
from .prompts import (CLOSED_BOOK_SYSTEM, CLOSED_BOOK_USER, RECEIVER_SYSTEM, chat_prompt,
                      receiver_user)


@dataclass
class ReceiverRequest:
    telegram: str
    question: str
    golds: list[str]


class Receiver:
    name = "receiver"

    def __init__(self) -> None:
        self.calls = 0   # how many questions were asked: the "reward-query budget"
        self.closed_book = False   # True: ask from memory, no telegram (data cleaning only)

    def _messages(self, r: "ReceiverRequest") -> tuple[str, str]:
        if self.closed_book:
            return CLOSED_BOOK_SYSTEM, CLOSED_BOOK_USER.format(question=r.question)
        return RECEIVER_SYSTEM, receiver_user(r.telegram, r.question)

    def answer(self, reqs: list[ReceiverRequest]) -> list[str]:
        self.calls += len(reqs)
        return self._answer(reqs)

    def _answer(self, reqs: list[ReceiverRequest]) -> list[str]:  # pragma: no cover
        raise NotImplementedError


class LexicalReceiver(Receiver):
    name = "lexical"

    @staticmethod
    def _tokens(text: str) -> list[str]:
        # split exactly like count_words, then normalise each word
        return [t for t in (normalize(w) for w in words(text)) if t]

    def _answer(self, reqs):
        out = []
        for r in reqs:
            present = set(self._tokens(r.telegram))
            best, best_hits = "unknown", 0.0
            for gold in r.golds:
                toks = self._tokens(gold)
                if not toks:
                    continue
                hits = [t for t in toks if t in present]
                frac = len(hits) / len(toks)
                if frac > best_hits:
                    # every word present -> answer with the gold surface form
                    best = gold if frac == 1.0 else " ".join(hits)
                    best_hits = frac
            out.append(best)
        return out


class ModelReceiver(Receiver):
    def __init__(self, model, tokenizer, style: str, max_new_tokens: int = 16,
                 batch_size: int = 64, name: str = "local"):
        super().__init__()
        self.model, self.tok, self.style = model, tokenizer, style
        self.gen = GenConfig(max_new_tokens=max_new_tokens, temperature=0.0)
        self.batch_size = batch_size
        self.name = name

    def _answer(self, reqs):
        prompts = [chat_prompt(*self._messages(r), self.style) for r in reqs]
        texts = generate_text(self.model, self.tok, prompts, self.gen, batch_size=self.batch_size)
        return [t.splitlines()[0].strip() if t.strip() else "unknown" for t in texts]


class SelfReceiver(ModelReceiver):
    """The policy's own base weights with every adapter switched off.

    Costs zero extra memory (no second model), which is what makes training
    on a laptop possible. The story becomes: the model learns to write
    telegrams that its own untrained self can still decode.
    """

    def __init__(self, policy, tokenizer, style: str, max_new_tokens: int = 16,
                 batch_size: int = 64):
        super().__init__(policy, tokenizer, style, max_new_tokens, batch_size, name="self")

    def _answer(self, reqs):
        from .lora import base_only

        was_training = self.model.training
        self.model.eval()
        try:
            with base_only(self.model):
                return super()._answer(reqs)
        finally:
            self.model.train(was_training)


class OpenAIReceiver(Receiver):
    def __init__(self, model: str, base_url: str | None = None, max_tokens: int = 16,
                 workers: int = 16):
        super().__init__()
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.model, self.max_tokens, self.workers = model, max_tokens, workers
        self.name = f"openai:{model}"

    def _one(self, r: ReceiverRequest) -> str:
        system, user = self._messages(r)
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0.0, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        text = (resp.choices[0].message.content or "").strip()
        return text.splitlines()[0] if text else "unknown"

    def _answer(self, reqs):
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, reqs))


def build_receiver(spec: str, device: torch.device, dtype: torch.dtype, style: str = "qwen3",
                   max_new_tokens: int = 16, batch_size: int = 64,
                   policy=None, tokenizer=None) -> Receiver:
    """lexical | self | local:<repo-or-dir> | openai:<model>[@<base_url>]"""
    if spec == "lexical":
        return LexicalReceiver()
    if spec == "self":
        if policy is None:
            raise ValueError("receiver=self needs the policy model")
        return SelfReceiver(policy, tokenizer, style, max_new_tokens, batch_size)
    if spec.startswith("local:"):
        from .model import build_model

        model, tok = build_model(spec[len("local:"):], device, dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        return ModelReceiver(model, tok, style, max_new_tokens, batch_size, name=spec)
    if spec.startswith("openai:"):
        rest = spec[len("openai:"):]
        model, _, url = rest.partition("@")
        return OpenAIReceiver(model, url or None, max_new_tokens)
    raise ValueError(f"unknown receiver spec {spec!r}")


# region: closed-book
def closed_book_filter(passages: list[Passage], receiver: Receiver, threshold: float = 0.5,
                       min_qas: int = 2) -> tuple[list[Passage], dict]:
    """Drop questions the receiver answers WITHOUT any telegram.

    If the receiver already knows "who walked on the moon in 1969", that
    question rewards every telegram equally (even an empty one) and teaches
    nothing about compression. It only adds noise to the reward.

    The probe asks from memory (CLOSED_BOOK_SYSTEM). With the training prompt
    ("use ONLY the telegram") an obedient model would answer "unknown" and the
    filter would miss exactly the knowledge that can leak into the reward.
    """
    reqs = [ReceiverRequest("", qa.question, qa.answers) for p in passages for qa in p.qas]
    receiver.closed_book = True
    try:
        answers = iter(receiver.answer(reqs))
    finally:
        receiver.closed_book = False
    kept, dropped_q = [], 0
    for p in passages:
        qas = []
        for qa in p.qas:
            if best_f1(next(answers), qa.answers) >= threshold:
                dropped_q += 1
            else:
                qas.append(qa)
        if len(qas) >= min_qas:
            kept.append(Passage(p.id, p.context, qas, p.title, p.meta))
    stats = {"questions": len(reqs), "dropped_questions": dropped_q,
             "passages_in": len(passages), "passages_out": len(kept)}
    return kept, stats
# endregion
