"""Every trainer runs end to end on the tiny model (CPU, a few seconds each)."""

import json

import pytest
import torch

from telegraph.config import DPOConfig, GRPOConfig, PPOConfig, SFTConfig
from telegraph.data import load_demo
from telegraph.evaluate import FullText, Truncate, evaluate
from telegraph.receiver import LexicalReceiver
from telegraph.reward import RewardConfig, TelegramScorer
from telegraph.rollout import collate, completion_logprobs
from telegraph.utils import load_config

BASE = dict(model="tiny", chat_style="plain", device="cpu", dtype="float32", lora_r=4,
            lora_alpha=8, max_new_tokens=12, eval_every=2, eval_size=2, probe_size=1,
            batch_prompts=2, micro_batch=4, warmup_steps=1, save_every=1000)


def test_collate_aligns_completions(tiny):
    model, tok = tiny
    p = [[1, 2, 3], [4, 5, 6, 7, 8]]
    c = [[9, 10], [11]]
    b = collate(p, c, tok.pad_id, "cpu")
    assert b.input_ids.shape == (2, 7) and b.prompt_len == 5
    assert b.mask.tolist() == [[1, 1], [1, 0]]
    logp = completion_logprobs(model, b)
    # same number from a plain forward on the unpadded sequence
    seq = torch.tensor([p[0] + c[0]])
    lp = torch.log_softmax(model(seq).logits[0], -1)
    assert torch.allclose(logp[0], torch.stack([lp[2, 9], lp[3, 10]]), atol=1e-5)


@pytest.fixture
def sft_adapter(tmp_path):
    from telegraph.trainers.sft import train_sft

    out = tmp_path / "sft"
    train_sft(SFTConfig(**BASE, sft_path="data/demo/sft.jsonl", epochs=1, steps=3, lr=1e-3,
                        out_dir=str(out)))
    assert (out / "final" / "adapter.pt").exists()
    return out / "final"


def test_sft_loss_goes_down(tmp_path):
    from telegraph.trainers.sft import train_sft

    out = tmp_path / "sft"
    train_sft(SFTConfig(**{**BASE, "eval_every": 100}, sft_path="data/demo/sft.jsonl",
                        epochs=8, steps=0, lr=3e-3, out_dir=str(out)))
    losses = [json.loads(l)["loss"] for l in open(out / "metrics.jsonl") if '"loss"' in l]
    assert losses[-1] < losses[0]


def test_grpo_runs(sft_adapter, tmp_path):
    from telegraph.trainers.grpo import train_grpo

    out = tmp_path / "grpo"
    train_grpo(GRPOConfig(**BASE, init_adapter=str(sft_adapter), steps=2, group_size=3,
                          out_dir=str(out)))
    rows = [json.loads(l) for l in open(out / "metrics.jsonl")]
    assert any("zero_std_groups" in r for r in rows)
    assert (out / "evolution.jsonl").read_text().strip()


def test_grpo_with_self_receiver(sft_adapter, tmp_path):
    from telegraph.trainers.grpo import train_grpo

    train_grpo(GRPOConfig(**{**BASE, "receiver": "self", "receiver_max_new_tokens": 4},
                          init_adapter=str(sft_adapter), steps=1, group_size=2,
                          out_dir=str(tmp_path / "g")))


def test_dpo_runs(sft_adapter, tmp_path):
    from telegraph.trainers.dpo import train_dpo

    train_dpo(DPOConfig(**{**BASE, "batch_prompts": 1}, init_adapter=str(sft_adapter),
                        pair_prompts=4, samples_per_prompt=3, min_margin=0.0,
                        out_dir=str(tmp_path / "dpo")))


def test_ppo_runs(sft_adapter, tmp_path):
    from telegraph.trainers.ppo import train_ppo

    out = tmp_path / "ppo"
    train_ppo(PPOConfig(**BASE, init_adapter=str(sft_adapter), steps=2, samples_per_prompt=2,
                        out_dir=str(out)))
    assert (out / "final" / "value_head.pt").exists()


def test_baseline_evaluation():
    scorer = TelegramScorer(LexicalReceiver(), RewardConfig(query_over_budget=True))
    tasks = [(p, b) for p in load_demo() for b in (12, 30)]
    full = evaluate(FullText(), tasks, scorer)
    trunc = evaluate(Truncate(), tasks, scorer)
    assert full["overall"]["f1"] == 1.0 and full["overall"]["over_budget"] == 1.0
    assert trunc["overall"]["over_budget"] == 0.0
    assert trunc["per_budget"]["30"]["f1"] >= trunc["per_budget"]["12"]["f1"]


def test_config_overrides(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"steps": 5}))
    cfg = load_config(GRPOConfig, str(p), ["budgets=10,20", "scale_rewards=false", "lr=3e-5"])
    assert cfg.steps == 5 and cfg.budgets == [10, 20] and cfg.scale_rewards is False
    with pytest.raises(KeyError):
        load_config(GRPOConfig, None, ["nope=1"])
