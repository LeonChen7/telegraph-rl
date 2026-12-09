"""Supervised fine-tuning on (passage, budget) -> telegram examples.

The examples come from rejection-sampled distillation (scripts/make_sft_data.py):
a teacher writes many telegrams, only those that keep the budget AND let the
receiver answer well survive. SFT teaches the format and lands the policy in
the region where the hard-gated RL reward is non-zero most of the time.
"""

from __future__ import annotations

import time

from ..config import SFTConfig
from ..losses import sft_loss
from ..rollout import clerk_prompt_ids, collate, completion_logprobs
from ..utils import read_jsonl
from .common import (make_optimizer, make_scaler, micro_batches, optimizer_step, run_eval, save,
                     setup, trainable)


def build_examples(rows: list[dict], tok, style: str) -> list[tuple[list[int], list[int]]]:
    out = []
    for r in rows:
        prompt = clerk_prompt_ids(tok, r["context"], int(r["budget"]), style)
        target = tok.encode(r["telegram"].strip()) + [tok.end_of_turn]
        out.append((prompt, target))
    return out


def train_sft(cfg: SFTConfig) -> dict:
    env = setup(cfg)
    examples = build_examples(read_jsonl(cfg.sft_path), env.tokenizer, cfg.chat_style)
    steps_per_epoch = max(1, len(examples) // cfg.batch_prompts)
    total = steps_per_epoch * cfg.epochs if cfg.steps <= 0 else min(cfg.steps, steps_per_epoch * cfg.epochs)
    params = trainable(env)
    opt, sched = make_optimizer(params, cfg, total)
    scaler = make_scaler(env)
    print(f"[sft] {len(examples)} examples, {total} optimiser steps", flush=True)

    last = run_eval(env, 0)
    step = 0
    env.policy.train()
    while step < total:
        order = list(range(len(examples)))
        env.rng.shuffle(order)
        for i in range(0, len(order) - cfg.batch_prompts + 1, cfg.batch_prompts):
            batch = [examples[j] for j in order[i:i + cfg.batch_prompts]]
            n_micro = (len(batch) + cfg.micro_batch - 1) // cfg.micro_batch
            loss_sum = 0.0
            t0 = time.time()
            for mb in micro_batches(batch, cfg.micro_batch):
                b = collate([p for p, _ in mb], [c for _, c in mb], env.tokenizer.pad_id, env.device)
                # region: sft-step
                logp = completion_logprobs(env.policy, b)
                loss = sft_loss(logp, b.mask) / n_micro
                scaler.scale(loss).backward()
                # endregion
                loss_sum += loss.item()
            norm = optimizer_step(env, opt, sched, scaler, params)
            step += 1
            if step % cfg.log_every == 0:
                env.log.log({"step": step, "loss": loss_sum, "grad_norm": norm,
                             "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 2)})
            if step % cfg.eval_every == 0 or step == total:
                last = run_eval(env, step)
                env.log.log(last)
            if step % cfg.save_every == 0:
                save(env, f"step-{step}")
            if step >= total:
                break
    save(env, "final")
    return last
