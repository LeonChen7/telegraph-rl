"""Shared setup for every trainer: model + LoRA, receiver, scorer, data,
optimiser, logging, periodic evaluation and the "telegram evolution" probes."""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import CommonConfig
from ..data import Passage, load_passages
from ..evaluate import PolicyCompressor, evaluate
from ..generation import GenConfig
from ..lora import (apply_lora, load_adapter, lora_parameters, lora_state_dict, merge_and_unload,
                    save_adapter, stack_new_adapter)
from ..metrics import telegram_stats
from ..model import build_model, count_parameters
from ..receiver import build_receiver
from ..reward import TelegramScorer, reward_config_from
from ..utils import JsonlLogger, resolve_device, resolve_dtype, save_config, seed_everything


@dataclass
class Env:
    cfg: CommonConfig
    policy: torch.nn.Module
    tokenizer: object
    device: torch.device
    dtype: torch.dtype
    scorer: TelegramScorer
    eval_scorer: TelegramScorer
    train: list[Passage]
    eval: list[Passage]
    probes: list[Passage]
    rng: random.Random
    generator: torch.Generator
    log: JsonlLogger
    evo: JsonlLogger
    out: Path
    resume: dict | None = None      # checkpoint to continue from, consumed by restore()

    def gen_config(self) -> GenConfig:
        return GenConfig(self.cfg.max_new_tokens, self.cfg.temperature, self.cfg.top_p)


# region: make-policy
def make_policy(cfg: CommonConfig, device, dtype):
    """base model -> (merge the SFT adapter, if any) -> fresh LoRA on top.

    After merging, the SFT model *is* the base, so disable_lora(policy) gives
    the SFT model as the reference for KL / DPO with zero extra memory.
    """
    model, tok = build_model(cfg.model, device, dtype, seed=cfg.seed)
    if cfg.init_adapter and cfg.receiver == "self":
        # keep the base weights pristine (they are the receiver): stack the SFT
        # adapter underneath, frozen, and train a fresh adapter on top of it
        load_adapter(model, cfg.init_adapter)
        stack_new_adapter(model, cfg.lora_r, cfg.lora_alpha)
        for p in model.parameters():
            p.requires_grad_(False)
        for p in lora_parameters(model):
            p.requires_grad_(True)
        return model, tok
    if cfg.init_adapter:
        load_adapter(model, cfg.init_adapter)
        merge_and_unload(model)
    apply_lora(model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_targets)
    return model, tok
# endregion


def setup(cfg: CommonConfig, echo: bool = True) -> Env:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = load_ckpt(cfg, out)
    if state is None:                 # fresh run: start every log from empty
        for name in LOGS:
            (out / name).unlink(missing_ok=True)
    save_config(cfg, out)

    policy, tok = make_policy(cfg, device, dtype)
    receiver = build_receiver(cfg.receiver, device, dtype, cfg.chat_style,
                              cfg.receiver_max_new_tokens, cfg.receiver_batch,
                              policy=policy, tokenizer=tok)
    rcfg = reward_config_from(cfg)
    scorer = TelegramScorer(receiver, rcfg)
    eval_scorer = TelegramScorer(receiver, dataclasses.replace(rcfg, query_over_budget=True))

    train = load_passages(cfg.train_path)
    ev = load_passages(cfg.eval_path)
    rng = random.Random(cfg.seed)
    eval_subset = ev[: cfg.eval_size]
    probes = ev[: cfg.probe_size]
    gen_device = torch.device("cuda", torch.cuda.current_device()) if device.type == "cuda" else "cpu"
    gen = torch.Generator(device=gen_device).manual_seed(cfg.seed)
    log = JsonlLogger(out / "metrics.jsonl", echo=echo)
    evo = JsonlLogger(out / "evolution.jsonl", echo=False)
    print(f"[setup] device={device} dtype={dtype} params={count_parameters(policy):,} "
          f"trainable={count_parameters(policy, True):,} train={len(train)} eval={len(eval_subset)} "
          f"receiver={receiver.name}", flush=True)
    return Env(cfg, policy, tok, device, dtype, scorer, eval_scorer, train, eval_subset, probes,
               rng, gen, log, evo, out, state)


# region: checkpoint
# Colab Pro has no background execution: a closed tab or a sleeping laptop kills the
# runtime. Every ckpt_every steps the whole training state goes to <out>/ckpt/state.pt;
# re-running the same command continues from there and ends with the same adapter
# as an uninterrupted run (tests/test_resume.py).
LOGS = ("metrics.jsonl", "evolution.jsonl", "eval.jsonl", "rollouts.jsonl.gz",
        "eval_rows.jsonl.gz", "pairs.partial.jsonl")


def ckpt_path(out: Path) -> Path:
    return out / "ckpt" / "state.pt"


def load_ckpt(cfg: CommonConfig, out: Path) -> dict | None:
    path = ckpt_path(out)
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != dataclasses.asdict(cfg):
        diff = sorted(k for k, v in dataclasses.asdict(cfg).items() if state["config"].get(k) != v)
        raise RuntimeError(f"{path} was saved with a different config ({', '.join(diff)}); "
                           f"use the same settings to continue, or move {path.parent} away to start over")
    # rows written after the checkpoint will be written again: cut them off.
    # Every append to a .gz file is its own gzip member, so a cut there is still a valid file.
    for name, size in state["log_sizes"].items():
        f = out / name
        have = f.stat().st_size if f.exists() else 0
        if have > size:
            os.truncate(f, size)
        elif have < size:
            print(f"[resume] warning: {name} is shorter than at the checkpoint "
                  f"({have} < {size} bytes); some log rows are missing", flush=True)
    print(f"[resume] {path}: continuing after step {state['step']}", flush=True)
    return state


def rng_state(env: Env) -> dict:
    s = {"env": env.rng.getstate(), "python": random.getstate(), "torch": torch.get_rng_state(),
         "generator": env.generator.get_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
        s["numpy"] = np.random.get_state()
    except ImportError:  # pragma: no cover
        pass
    return s


def set_rng_state(env: Env, s: dict) -> None:
    env.rng.setstate(s["env"])
    random.setstate(s["python"])
    torch.set_rng_state(s["torch"])
    env.generator.set_state(s["generator"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    if "numpy" in s:
        import numpy as np
        np.random.set_state(s["numpy"])


def save_ckpt(env: Env, step: int, opt=None, sched=None, scaler=None, modules: dict | None = None,
              extra: dict | None = None, force: bool = False) -> None:
    """Everything needed to continue as if nothing happened. Written atomically."""
    every = env.cfg.ckpt_every
    if not force and (not every or step % every):
        return
    out = ckpt_path(env.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {"step": step, "config": dataclasses.asdict(env.cfg),
             "lora": lora_state_dict(env.policy),
             "opt": opt.state_dict() if opt else None,
             "sched": sched.state_dict() if sched else None,
             "scaler": scaler.state_dict() if scaler else None,
             "modules": {k: m.state_dict() for k, m in (modules or {}).items()},
             "rng": rng_state(env), "calls": [env.scorer.calls, env.eval_scorer.calls],
             "log_sizes": {n: (env.out / n).stat().st_size if (env.out / n).exists() else 0
                           for n in LOGS},
             "extra": extra or {}}
    tmp = out.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, out)   # a crash mid-write leaves the previous checkpoint intact


def restore(env: Env, opt=None, sched=None, scaler=None,
            modules: dict | None = None) -> tuple[int, dict]:
    """Load the pending checkpoint, if any. Returns (last finished step, extra)."""
    st, env.resume = env.resume, None
    if st is None:
        return 0, {}
    _, unexpected = env.policy.load_state_dict(
        {k: v.to(env.device) for k, v in st["lora"].items()}, strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint does not match the model: {unexpected[:3]}")
    for obj, key in ((opt, "opt"), (sched, "sched"), (scaler, "scaler")):
        if obj is not None and st[key] is not None:
            obj.load_state_dict(st[key])
    for k, m in (modules or {}).items():
        m.load_state_dict(st["modules"][k])
    set_rng_state(env, st["rng"])
    env.scorer.calls, env.eval_scorer.calls = st["calls"]
    return st["step"], st["extra"]


def finish(env: Env) -> None:
    """The final adapter is saved, so the checkpoint is no longer needed."""
    ckpt_path(env.out).unlink(missing_ok=True)
# endregion


def make_optimizer(params, cfg: CommonConfig, total_steps: int, lr: float | None = None):
    opt = torch.optim.AdamW(params, lr=lr or cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.99))

    def schedule(step: int) -> float:   # linear warm-up, then cosine to 10%
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedule)


def make_scaler(env: Env):
    """fp16 (pre-Ampere GPUs) needs loss scaling; bf16 (A100) and fp32 do not, so the scaler is a no-op there."""
    enabled = env.dtype == torch.float16 and env.device.type == "cuda"
    return torch.amp.GradScaler("cuda", enabled=enabled)


def optimizer_step(env: Env, opt, sched, scaler, params) -> float:
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(params, env.cfg.max_grad_norm).item()
    scaler.step(opt)
    scaler.update()
    sched.step()
    opt.zero_grad(set_to_none=True)
    return norm


def tasks_for_eval(env: Env) -> list[tuple[Passage, int]]:
    return [(p, b) for p in env.eval for b in env.cfg.budgets]


@torch.no_grad()
def run_eval(env: Env, step: int) -> dict:
    """Greedy telegrams on the held-out set + probe telegrams for the web viewer."""
    comp = PolicyCompressor(env.policy, env.tokenizer, env.cfg.chat_style,
                            gen=GenConfig(env.cfg.max_new_tokens, 0.0, 1.0), name="policy")
    res = evaluate(comp, tasks_for_eval(env), env.eval_scorer, keep_rows=env.cfg.log_rollouts)
    row = {"step": step, **{f"eval/{k}": v for k, v in res["overall"].items() if v is not None}}
    for b, s in res["per_budget"].items():
        row[f"eval/over_budget@{b}"] = s["over_budget"]
        row[f"eval/unfinished@{b}"] = s["unfinished"]
        row[f"eval/reward@{b}"] = s["reward"]
    with open(env.out / "eval.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    if res["rows"]:   # every held-out telegram of this eval, with the receiver's answers
        with gzip.open(env.out / "eval_rows.jsonl.gz", "at", encoding="utf-8") as f:
            f.write("\n".join(json.dumps({"step": step, **r}, ensure_ascii=False) for r in res["rows"]) + "\n")
    probe_tasks = [(p, b) for p in env.probes for b in env.cfg.budgets]
    texts = comp.compress(probe_tasks)
    scores = env.eval_scorer.score([(t, b, p) for t, (p, b) in zip(texts, probe_tasks)], comp.finished)
    for t, (p, b), s in zip(texts, probe_tasks, scores):
        env.evo.log({"step": step, "passage_id": p.id, "budget": b, "telegram": t,
                     "words": s.words, "finished": s.finished, "reward": round(s.reward, 4), "f1": s.mean_f1,
                     "answers": s.answers, "f1s": [round(x, 4) for x in s.f1s],
                     "stats": telegram_stats(t)})
    env.policy.train()
    return row


def log_rollouts(env: Env, step: int, rollouts, advantages=None, group_size: int = 1,
                 extra: dict | None = None) -> None:
    """Every sampled telegram of this step, with its reward and the receiver's answers.

    Appended to rollouts.jsonl.gz (one gzip member per step; zcat / gzip.open read it
    as one file). This is the raw material for case studies and reward-hacking hunts.
    """
    if not env.cfg.log_rollouts:
        return
    rows = []
    for i, r in enumerate(rollouts):
        s = r.score
        row = {"step": step, **(extra or {}), "i": i, "group": i // group_size, "passage_id": r.passage.id,
               "budget": r.budget, "telegram": r.text, "tokens": len(r.completion_ids),
               "words": s.words if s else None, "over_budget": s.over_budget if s else None,
               "finished": s.finished if s else None,
               "reward": round(r.reward, 4), "f1": s.mean_f1 if s else None,
               "f1s": [round(x, 4) for x in s.f1s] if s else [], "answers": s.answers if s else []}
        if advantages is not None:
            row["adv"] = round(float(advantages[i]), 4)
        rows.append(json.dumps(row, ensure_ascii=False))
    with gzip.open(env.out / "rollouts.jsonl.gz", "at", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


def save(env: Env, tag: str, extra: dict | None = None) -> None:
    meta = {"r": env.cfg.lora_r, "alpha": env.cfg.lora_alpha, "targets": env.cfg.lora_targets,
            "base_model": env.cfg.model, "init_adapter": env.cfg.init_adapter, **(extra or {})}
    save_adapter(env.policy, env.out / tag, meta)


def trainable(env: Env):
    return lora_parameters(env.policy)


def micro_batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]
