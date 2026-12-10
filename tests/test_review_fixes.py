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


def test_grpo_saves_every_rollout_and_probe_answers(tmp_path):
    import gzip

    from telegraph.config import GRPOConfig
    from telegraph.trainers.grpo import train_grpo

    out = tmp_path / "grpo"
    train_grpo(GRPOConfig(**BASE, steps=2, group_size=3, out_dir=str(out)))
    with gzip.open(out / "rollouts.jsonl.gz", "rt") as f:
        rows = [json.loads(l) for l in f]
    assert len(rows) == 2 * BASE["batch_prompts"] * 3
    assert {"step", "group", "telegram", "reward", "adv", "answers", "f1s"} <= set(rows[0])
    assert {r["step"] for r in rows} == {1, 2}
    probe = json.loads(open(out / "evolution.jsonl").readline())
    assert "answers" in probe and "f1s" in probe


def test_everything_behind_the_numbers_is_saved(tmp_path):
    """DPO pair samples, training-time eval telegrams and best-of-n candidates are all kept."""
    import gzip
    import subprocess
    import sys

    from telegraph.config import DPOConfig
    from telegraph.evaluate import BestOfN, PolicyCompressor
    from telegraph.generation import GenConfig
    from telegraph.model import build_model
    from telegraph.trainers.dpo import train_dpo

    out = tmp_path / "dpo"
    train_dpo(DPOConfig(**{**BASE, "eval_every": 1}, pair_prompts=4, samples_per_prompt=3,
                        min_margin=0.0, epochs=1, out_dir=str(out)))
    with gzip.open(out / "rollouts.jsonl.gz", "rt") as f:
        rows = [json.loads(l) for l in f]
    assert len(rows) == 4 * 3 and rows[0]["phase"] == "pairs"
    with gzip.open(out / "eval_rows.jsonl.gz", "rt") as f:
        ev = [json.loads(l) for l in f]
    assert ev and {"step", "telegram", "answers"} <= set(ev[0])

    model, tok = build_model("tiny", "cpu", torch_float32())
    base = PolicyCompressor(model, tok, "plain", gen=GenConfig(8, 0.0, 1.0))
    bon = BestOfN(base, TelegramScorer(LexicalReceiver(), RewardConfig()), n=3)
    bon.compress([(p, 12) for p in load_demo()[:2]])
    assert len(bon.samples) == 6 and sum(s["chosen"] for s in bon.samples) == 2

    sft = tmp_path / "sft.jsonl"
    subprocess.run([sys.executable, "scripts/make_sft_data.py", "--model", "tiny", "--chat-style", "plain",
                    "--limit", "2", "--k", "2", "--max-new-tokens", "8", "--out", str(sft)], check=True,
                   capture_output=True)
    with gzip.open(tmp_path / "sft.candidates.jsonl.gz", "rt") as f:
        cands = [json.loads(l) for l in f]
    assert len(cands) == 2 * 3 * 2 and sum(c["best"] for c in cands) == 2 * 3


def torch_float32():
    import torch

    return torch.float32


def test_cut_off_telegram_scores_zero_even_within_budget():
    """The generation limit must not be what keeps a telegram short."""
    p = load_demo()[0]
    rec = LexicalReceiver()
    scorer = TelegramScorer(rec, RewardConfig())
    gold = p.qas[0].answers[0]
    done, cut = scorer.score([(gold, 12, p), (gold, 12, p)], [True, False])
    assert done.reward > 0 and done.finished
    assert cut.reward == 0.0 and not cut.finished and cut.mean_f1 is None   # receiver not even asked
    ev = TelegramScorer(rec, RewardConfig(query_over_budget=True))
    cut = ev.score([(gold, 12, p)], [False])[0]
    assert cut.reward == 0.0 and cut.mean_f1 is not None                    # eval still records answers


def test_finished_flag_flows_from_generation_to_eval_rows():
    from telegraph.evaluate import PolicyCompressor
    from telegraph.generation import GenConfig, is_finished
    from telegraph.model import build_model

    model, tok = build_model("tiny", "cpu", torch_float32())
    assert is_finished([5, tok.eos_ids[0]], tok.eos_ids) and not is_finished([5, 6], tok.eos_ids)
    assert not is_finished([], tok.eos_ids)
    comp = PolicyCompressor(model, tok, "plain", gen=GenConfig(4, 0.0, 1.0))   # 4 tokens: always cut
    tasks = [(p, 30) for p in load_demo()[:2]]
    res = evaluate(comp, tasks, TelegramScorer(LexicalReceiver(), RewardConfig(query_over_budget=True)))
    assert comp.finished == [False, False]
    assert res["overall"]["unfinished"] == 1.0 and res["overall"]["reward"] == 0.0
    assert all(r["finished"] is False for r in res["rows"])
