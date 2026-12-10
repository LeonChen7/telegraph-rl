"""PPO with a learned critic (value head) and GAE.

Differences from GRPO, all in one place:
  * baseline  : a value head V(s_t) on the policy's hidden states, not a group mean
  * credit    : per-token advantages via GAE, not one advantage per sequence
  * KL        : folded into the per-token *reward* (r_t = -beta * KL_t), the
                classic RLHF recipe, instead of being added to the loss
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from ..config import PPOConfig
from ..data import sample_tasks
from ..lora import disable_lora
from ..losses import clipped_surrogate, gae, kl_estimate, masked_mean, masked_whiten, value_loss
from ..rollout import LAST_TIMES, collate, collect_rollouts, completion_logprobs, rollout_stats
from .common import (finish, log_rollouts, make_optimizer, make_scaler, micro_batches, optimizer_step,
                     restore, run_eval, save, save_ckpt, setup, trainable)


class ValueHead(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.v = nn.Linear(hidden, 1)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)

    def forward(self, h):
        return self.v(h.float())


# region: token-rewards
def token_rewards(final_reward: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                  mask: torch.Tensor, kl_coef: float) -> torch.Tensor:
    """r_t = -beta * (log pi_old - log ref)_t, plus the task reward on the last token."""
    r = -kl_coef * kl_estimate(logp_old, logp_ref, "k1") * mask
    last = (mask.sum(-1).long() - 1).clamp(min=0)
    r[torch.arange(r.shape[0]), last] += final_reward
    return r
# endregion


def train_ppo(cfg: PPOConfig) -> dict:
    env = setup(cfg)
    hidden = env.policy.config.hidden_size
    vhead = ValueHead(hidden).to(env.device)
    params = trainable(env)
    opt, sched = make_optimizer([{"params": params, "lr": cfg.lr},
                                 {"params": list(vhead.parameters()), "lr": cfg.value_lr}],
                                cfg, cfg.steps * cfg.ppo_epochs)   # one optimiser step per epoch
    scaler = make_scaler(env)
    all_params = params + list(vhead.parameters())
    start, extra = restore(env, opt, sched, scaler, {"vhead": vhead})
    last = extra["last"] if start else run_eval(env, 0)

    for step in range(start + 1, cfg.steps + 1):
        t0 = time.time()
        tasks = sample_tasks(env.train, cfg.budgets, cfg.batch_prompts, env.rng)
        rollouts = collect_rollouts(env.policy, env.tokenizer, env.scorer, tasks,
                                    cfg.samples_per_prompt, env.gen_config(), cfg.chat_style,
                                    env.generator, gen_batch=cfg.gen_batch)
        log_rollouts(env, step, rollouts, group_size=cfg.samples_per_prompt)
        # region: ppo-step
        cached = []
        env.policy.eval()
        with torch.no_grad():
            for mb in micro_batches(rollouts, cfg.micro_batch):
                b = collate([r.prompt_ids for r in mb], [r.completion_ids for r in mb],
                            env.tokenizer.pad_id, env.device)
                old, old_v = completion_logprobs(env.policy, b, vhead)
                with disable_lora(env.policy):
                    ref = completion_logprobs(env.policy, b)
                final = torch.tensor([r.reward for r in mb], device=env.device)
                rew = token_rewards(final, old, ref, b.mask, cfg.kl_coef)
                adv, ret = gae(rew, old_v * b.mask, b.mask, cfg.gamma, cfg.lam)
                cached.append([b, old, old_v, adv, ret, kl_estimate(old, ref, "k1")])
        # whiten advantages over the whole batch, not per micro-batch
        all_adv = torch.cat([c[3][c[0].mask.bool()] for c in cached])
        mu, sd = all_adv.mean(), all_adv.std().clamp_min(1e-6)
        for c in cached:
            c[3] = ((c[3] - mu) / sd) * c[0].mask

        env.policy.train()
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "clip_frac": 0.0}
        n = len(cached) * cfg.ppo_epochs
        for _ in range(cfg.ppo_epochs):
            for b, old, old_v, adv, ret, _ in cached:
                logp, v = completion_logprobs(env.policy, b, vhead)
                pg, is_clipped = clipped_surrogate(logp, old, adv, cfg.clip_eps)
                pg = masked_mean(pg, b.mask)
                vl = value_loss(v, old_v, ret, b.mask, cfg.value_clip)
                loss = pg + cfg.vf_coef * vl
                scaler.scale(loss / len(cached)).backward()
                stats["pg_loss"] += pg.item() / n
                stats["v_loss"] += vl.item() / n
                stats["clip_frac"] += masked_mean(is_clipped, b.mask).item() / n
            norm = optimizer_step(env, opt, sched, scaler, all_params)
        # endregion
        kl = torch.cat([c[5][c[0].mask.bool()] for c in cached]).mean().item()
        rets = torch.cat([c[4][c[0].mask.bool()] for c in cached])
        vals = torch.cat([c[2][c[0].mask.bool()] for c in cached])
        expl_var = 1 - torch.var(rets - vals) / torch.var(rets).clamp_min(1e-8)
        if step % cfg.log_every == 0:
            env.log.log({"step": step, **rollout_stats(rollouts), **stats, "kl": kl,
                         "explained_var": expl_var.item(), "grad_norm": norm,
                         "lr": sched.get_last_lr()[0],
                         "receiver_calls": env.scorer.calls, "sec": round(time.time() - t0, 2), **LAST_TIMES})
        if step % cfg.eval_every == 0 or step == cfg.steps:
            last = run_eval(env, step)
            env.log.log(last)
        if step % cfg.save_every == 0:
            save(env, f"step-{step}")
        save_ckpt(env, step, opt, sched, scaler, {"vhead": vhead}, extra={"last": last})
    save(env, "final")
    torch.save(vhead.state_dict(), env.out / "final" / "value_head.pt")
    finish(env)
    return last


__all__ = ["train_ppo", "token_rewards", "masked_whiten"]
