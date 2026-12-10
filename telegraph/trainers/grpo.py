"""GRPO: sample a group of telegrams per prompt, use the group mean as the
baseline, push up the above-average ones with PPO's clipped objective."""

from __future__ import annotations

import time

import torch

from ..config import GRPOConfig
from ..data import sample_tasks
from ..lora import disable_lora
from ..losses import grpo_loss, group_advantages
from ..rollout import LAST_TIMES, collate, collect_rollouts, completion_logprobs, rollout_stats
from .common import (finish, log_rollouts, make_optimizer, make_scaler, micro_batches, optimizer_step,
                     restore, run_eval, save, save_ckpt, setup, trainable)


def train_grpo(cfg: GRPOConfig) -> dict:
    env = setup(cfg)
    params = trainable(env)
    # one optimiser step per inner epoch, so the schedule spans steps * inner_epochs
    opt, sched = make_optimizer(params, cfg, cfg.steps * cfg.inner_epochs)
    scaler = make_scaler(env)
    start, extra = restore(env, opt, sched, scaler)
    last = extra["last"] if start else run_eval(env, 0)

    for step in range(start + 1, cfg.steps + 1):
        t0 = time.time()
        # region: grpo-step
        # 1) rollouts: G telegrams for each of N (passage, budget) prompts
        tasks = sample_tasks(env.train, cfg.budgets, cfg.batch_prompts, env.rng)
        rollouts = collect_rollouts(env.policy, env.tokenizer, env.scorer, tasks, cfg.group_size,
                                    env.gen_config(), cfg.chat_style, env.generator,
                                    gen_batch=cfg.gen_batch)
        rewards = torch.tensor([r.reward for r in rollouts], dtype=torch.float32)
        # 2) advantages: compare each telegram with its own group only
        adv = group_advantages(rewards, cfg.group_size, cfg.scale_rewards)
        groups = rewards.view(-1, cfg.group_size)
        zero_std = (groups.std(dim=1, correction=0) < 1e-6).float().mean().item()
        log_rollouts(env, step, rollouts, adv.tolist(), cfg.group_size)

        # 3) old (behaviour) and reference log-probs, no gradient
        items = list(zip(rollouts, adv.tolist()))
        cached = []
        env.policy.eval()
        with torch.no_grad():
            for mb in micro_batches(items, cfg.micro_batch):
                b = collate([r.prompt_ids for r, _ in mb], [r.completion_ids for r, _ in mb],
                            env.tokenizer.pad_id, env.device)
                old = completion_logprobs(env.policy, b)
                ref = None
                if cfg.kl_coef > 0:
                    with disable_lora(env.policy):
                        ref = completion_logprobs(env.policy, b)
                a = torch.tensor([x for _, x in mb], device=env.device)
                cached.append((b, old, ref, a))

        # 4) policy update(s) with the clipped surrogate + KL
        env.policy.train()
        agg_stats: dict[str, float] = {}
        for _ in range(cfg.inner_epochs):
            for b, old, ref, a in cached:
                logp = completion_logprobs(env.policy, b)
                loss, st = grpo_loss(logp, old, ref, a, b.mask, cfg.clip_eps, cfg.kl_coef,
                                     cfg.loss_agg)
                scaler.scale(loss / len(cached)).backward()
                for k, v in st.items():
                    agg_stats[k] = agg_stats.get(k, 0.0) + v / (len(cached) * cfg.inner_epochs)
            norm = optimizer_step(env, opt, sched, scaler, params)
        # endregion

        if step % cfg.log_every == 0:
            env.log.log({"step": step, **rollout_stats(rollouts), **agg_stats,
                         "zero_std_groups": zero_std, "grad_norm": norm,
                         "lr": sched.get_last_lr()[0], "receiver_calls": env.scorer.calls,
                         "sec": round(time.time() - t0, 2), **LAST_TIMES})
        if step % cfg.eval_every == 0 or step == cfg.steps:
            last = run_eval(env, step)
            env.log.log(last)
        if step % cfg.save_every == 0:
            save(env, f"step-{step}")
        save_ckpt(env, step, opt, sched, scaler, extra={"last": last})
    save(env, "final")
    finish(env)
    return last
