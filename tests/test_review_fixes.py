"""Regression tests for issues found while reviewing the A100 run plan."""

import json

from telegraph.config import PPOConfig
from telegraph.data import load_demo
from telegraph.evaluate import Compressor, Truncate, evaluate
from telegraph.prompts import CLOSED_BOOK_SYSTEM, RECEIVER_SYSTEM
from telegraph.receiver import LexicalReceiver, Receiver, closed_book_filter
from telegraph.reward import RewardConfig, TelegramScorer

BASE = dict(model="tiny", chat_style="plain", device="cpu", dtype="float32", lora_r=4,
            lora_alpha=8, max_new_tokens=12, eval_every=2, eval_size=2, probe_size=1,
            batch_prompts=2, micro_batch=4, warmup_steps=1, save_every=1000)


class Recorder(Receiver):
    """Remembers which system prompt every request would have used."""

    def __init__(self):
        super().__init__()
        self.systems = []

    def _answer(self, reqs):
        self.systems += [self._messages(r)[0] for r in reqs]
        return ["unknown"] * len(reqs)


def test_closed_book_asks_from_memory_then_restores_prompt():
    passages = load_demo()[:2]
    rec = Recorder()
    closed_book_filter(passages, rec)
    assert rec.systems and set(rec.systems) == {CLOSED_BOOK_SYSTEM}
    assert rec.closed_book is False
    TelegramScorer(rec, RewardConfig()).score([("ARRIVING TUESDAY", 12, passages[0])])
    assert rec.systems[-1] == RECEIVER_SYSTEM


def test_scorer_counts_only_its_own_calls():
    p = load_demo()[0]
    rec = LexicalReceiver()
    train, ev = TelegramScorer(rec, RewardConfig()), TelegramScorer(rec, RewardConfig())
    train.score([("a b c", 12, p)])
    ev.score([("a b c", 12, p), ("d e f", 12, p)])
    assert train.calls == len(p.qas) and ev.calls == 2 * len(p.qas)
    assert rec.calls == train.calls + ev.calls


def test_evaluate_reuses_given_texts():
    tasks = [(p, 12) for p in load_demo()[:3]]
    scorer = TelegramScorer(LexicalReceiver(), RewardConfig(query_over_budget=True))
    texts = Truncate().compress(tasks)
    fresh = evaluate(Truncate(), tasks, scorer)
    stub = Compressor()
    stub.name = "truncate"
    reused = evaluate(stub, tasks, scorer, texts=texts)   # stub.compress would raise
    assert fresh["overall"] == reused["overall"]


def test_ppo_lr_schedule_spans_all_epochs(tmp_path):
    from telegraph.trainers.ppo import train_ppo

    out = tmp_path / "ppo"
    cfg = PPOConfig(**{**BASE, "eval_every": 100}, steps=4, ppo_epochs=2, samples_per_prompt=2,
                    lr=1e-3, out_dir=str(out))
    train_ppo(cfg)
    lrs = [json.loads(l)["lr"] for l in open(out / "metrics.jsonl") if '"lr"' in l]
    # cosine to 10% is reached only at the very end, not halfway through
    assert lrs[1] > 0.5 * cfg.lr
    assert abs(lrs[-1] - 0.1 * cfg.lr) < 0.05 * cfg.lr


def test_every_config_file_loads():
    """A typo in any tier's config would otherwise only show up on the GPU."""
    from pathlib import Path

    from telegraph.config import DPOConfig, GRPOConfig, SFTConfig
    from telegraph.utils import load_config

    classes = {"sft": SFTConfig, "grpo": GRPOConfig, "dpo": DPOConfig, "ppo": PPOConfig}
    files = sorted(Path("configs").glob("*/*.json"))
    assert {f.parent.name for f in files} >= {"smoke", "mac", "l4", "a100"}
    for f in files:
        cfg = load_config(classes[f.stem], str(f))
        if f.parent.name != "smoke":
            assert cfg.out_dir.startswith(f"runs/{f.parent.name}-"), f
