"""A run killed mid-way and started again must end exactly where an uninterrupted run ends."""

import gzip
import json

import pytest
import torch

from telegraph.config import DPOConfig, GRPOConfig, PPOConfig

BASE = dict(model="tiny", chat_style="plain", device="cpu", dtype="float32", lora_r=4,
            lora_alpha=8, max_new_tokens=12, eval_every=2, eval_size=2, probe_size=1,
            batch_prompts=2, micro_batch=4, warmup_steps=1, save_every=1000, ckpt_every=2,
            temperature=20.0)   # the untrained tiny model is near-deterministic at T=1
NOISY = {"time", "sec", "t_gen", "t_score"}   # wall-clock fields


class Crash(Exception):
    pass


def crash_on_call(monkeypatch, module, name, n):
    """Make module.name raise on its n-th call, like a runtime that disappears."""
    real, count = getattr(module, name), [0]

    def wrapped(*a, **k):
        count[0] += 1
        if count[0] == n:
            raise Crash
        return real(*a, **k)

    monkeypatch.setattr(module, name, wrapped)


def snapshot(out):
    def rows(name):
        p = out / name
        if not p.exists():
            return []
        f = gzip.open(p, "rt") if name.endswith(".gz") else open(p)
        with f:
            return [{k: v for k, v in json.loads(l).items() if k not in NOISY} for l in f]

    logs = {n: rows(n) for n in ("metrics.jsonl", "eval.jsonl", "evolution.jsonl", "rollouts.jsonl.gz",
                                 "eval_rows.jsonl.gz", "pairs.jsonl")}
    adapter = torch.load(out / "final" / "adapter.pt")
    return logs, adapter


def assert_same(a, b):
    (logs_a, ad_a), (logs_b, ad_b) = a, b
    for name in logs_a:
        assert logs_a[name] == logs_b[name], name
    assert ad_a.keys() == ad_b.keys()
    for k in ad_a:
        assert torch.equal(ad_a[k], ad_b[k]), k


CASES = {
    # algo: (config, module, function to break, which call breaks)
    "grpo": (lambda out: GRPOConfig(**BASE, steps=5, group_size=3, out_dir=out),
             "telegraph.trainers.grpo", "collect_rollouts", 4),          # dies in step 4, ckpt at 2
    "ppo": (lambda out: PPOConfig(**BASE, steps=5, samples_per_prompt=2, out_dir=out),
            "telegraph.trainers.ppo", "collect_rollouts", 4),
    "dpo-pairs": (lambda out: DPOConfig(**{**BASE, "ckpt_every": 1, "batch_prompts": 4}, pair_prompts=48,
                                        samples_per_prompt=3, min_margin=0.0, out_dir=out),
                  "telegraph.trainers.dpo", "collect_rollouts", 3),       # dies building the pairs
    "dpo-train": (lambda out: DPOConfig(**{**BASE, "batch_prompts": 4, "lr": 1e-2}, epochs=2,
                                        pairs_path=synthetic_pairs(out), out_dir=out),
                  "telegraph.trainers.dpo", "dpo_loss", 9),               # dies in the second epoch
}


def synthetic_pairs(out: str) -> str:
    """The tiny model samples identical telegrams, so DPO would never move: use pairs that differ."""
    import random
    from pathlib import Path

    path = Path(out).parent / "pairs.jsonl"
    if not path.exists():
        rng = random.Random(0)
        toks = lambda n: [rng.randrange(200) for _ in range(n)]   # noqa: E731
        with open(path, "w") as f:
            for _ in range(32):
                f.write(json.dumps({"prompt_ids": toks(10), "chosen_ids": toks(6),
                                    "rejected_ids": toks(6)}) + "\n")
    return str(path)


@pytest.fixture
def varied_reward(monkeypatch):
    """The tiny model's telegrams all score 0 with the real receiver, so nothing would be learned.
    A reward that depends on the text gives non-zero advantages and real updates."""
    import dataclasses

    from telegraph.reward import TelegramScorer

    real = TelegramScorer.score

    def score(self, items, finished=None):
        return [dataclasses.replace(s, reward=len(set(t)) / 10)
                for s, (t, _, _) in zip(real(self, items, finished), items)]

    monkeypatch.setattr(TelegramScorer, "score", score)


@pytest.mark.parametrize("case", list(CASES))
def test_crash_and_resume_matches_uninterrupted(case, tmp_path, monkeypatch, varied_reward):
    import importlib

    make, modname, fn, n = CASES[case]
    module = importlib.import_module(modname)
    train = getattr(module, f"train_{case.split('-')[0]}")

    whole = tmp_path / "whole"
    train(make(str(whole)))

    broken = tmp_path / "broken"
    with monkeypatch.context() as m:
        crash_on_call(m, module, fn, n)
        with pytest.raises(Crash):
            train(make(str(broken)))
    assert (broken / "ckpt" / "state.pt").exists()
    train(make(str(broken)))                        # same command again

    a, b = snapshot(whole), snapshot(broken)
    assert_same(a, b)
    assert any(v.abs().max() > 0 for k, v in a[1].items() if "lora_B" in k)   # training really moved
    assert not (broken / "ckpt" / "state.pt").exists()      # removed once the final adapter is saved


def test_changed_config_refuses_to_resume(tmp_path, monkeypatch):
    import telegraph.trainers.grpo as grpo

    out = str(tmp_path / "run")
    with monkeypatch.context() as m:
        crash_on_call(m, grpo, "collect_rollouts", 4)
        with pytest.raises(Crash):
            grpo.train_grpo(GRPOConfig(**BASE, steps=5, group_size=3, out_dir=out))
    with pytest.raises(RuntimeError, match="lr"):
        grpo.train_grpo(GRPOConfig(**BASE, steps=5, group_size=3, lr=1e-3, out_dir=out))


def _sft_data(tmp_path, *extra):
    import subprocess
    import sys

    out = tmp_path / "sft.jsonl"
    r = subprocess.run([sys.executable, "scripts/make_sft_data.py", "--model", "tiny", "--chat-style", "plain",
                        "--limit", "4", "--k", "2", "--chunk", "2", "--max-new-tokens", "8",
                        "--min-f1", "0", "--out", str(out), *extra], capture_output=True, text=True)
    return r, out, tmp_path / "sft.candidates.jsonl.gz"


def _gz_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


@pytest.mark.parametrize("legacy", [False, True])
def test_sft_data_resumes_from_a_cut_candidates_file(tmp_path, legacy):
    """legacy: a file written as one gzip stream (the format of a run started before this change)."""
    r, out, cand = _sft_data(tmp_path)
    assert r.returncode == 0, r.stderr
    full = _gz_rows(cand)
    assert len(full) == 4 * 3 * 2
    if legacy:                                    # rewrite as a single stream
        with gzip.open(cand, "wt") as f:
            f.write("".join(json.dumps(c) + "\n" for c in full))
    raw = cand.read_bytes()
    cand.write_bytes(raw[: int(len(raw) * 0.6)])  # the runtime died mid-write
    out.unlink()

    r, out, cand = _sft_data(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "resuming after" in r.stdout
    again = _gz_rows(cand)
    assert [(c["passage_id"], c["budget"]) for c in again] == [(c["passage_id"], c["budget"]) for c in full]
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == sum(c["kept"] for c in again)


def test_sft_data_refuses_other_settings(tmp_path):
    r, _, cand = _sft_data(tmp_path)
    raw = cand.read_bytes()
    cand.write_bytes(raw[: len(raw) // 2])
    r, _, _ = _sft_data(tmp_path, "--temperature", "0.5")
    assert r.returncode != 0 and "--fresh" in r.stderr
    r, _, _ = _sft_data(tmp_path, "--temperature", "0.5", "--fresh")
    assert r.returncode == 0 and "resuming" not in r.stdout


def test_cut_single_stream_keeps_the_lines_before_the_cut(tmp_path):
    """The run already going on Colab writes one long gzip stream; a cut must not lose all of it."""
    import importlib.util
    import random

    spec = importlib.util.spec_from_file_location("sft_data", "scripts/make_sft_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = random.Random(0)
    rows = [{"i": i, "telegram": " ".join(rng.choice("ARRIVING STOP TUESDAY Paris 1867 treaty".split())
                                          for _ in range(25))} for i in range(6000)]
    path = tmp_path / "c.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    raw = path.read_bytes()
    path.write_bytes(raw[: int(len(raw) * 0.6)])
    got = mod.read_candidates(path)
    assert len(got) > 0.5 * len(rows) and got == rows[: len(got)]
