"""Every loss in the project as a pure function on tensors.

These are the classic MLE-interview whiteboard questions: each one is short
enough to write by hand, and tests/test_losses.py pins its behaviour.

Shapes: B = sequences, T = completion tokens. ``mask`` is 1 on real
completion tokens and 0 on padding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_sum(x: torch.Tensor, mask: torch.Tensor, dim=None) -> torch.Tensor:
    return (x * mask).sum() if dim is None else (x * mask).sum(dim)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None) -> torch.Tensor:
    return masked_sum(x, mask, dim) / (mask.sum() if dim is None else mask.sum(dim)).clamp_min(1e-8)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + eps)


# region: token-logprobs
def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(target) for every position: logit[target] - logsumexp(logits).

    Avoids materialising a second (B, T, V) log_softmax tensor.
    """
    logits = logits.float()
    picked = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)
# endregion


# region: sft-loss
def sft_loss(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the completion only: the prompt is given, not learned."""
    return -masked_mean(logp, mask)
# endregion


# region: grpo-advantages
def group_advantages(rewards: torch.Tensor, group_size: int, scale: bool = True,
                     eps: float = 1e-4) -> torch.Tensor:
    """GRPO's critic-free baseline: compare each sample with its siblings.

    rewards are laid out group by group: [g0s0, g0s1, ..., g1s0, ...].
    A_i = (r_i - mean(group)) / (std(group) + eps)

    A group where every sample got the same reward has A = 0: no signal.
    ``scale=False`` keeps raw differences (Dr. GRPO argues the std division
    over-weights groups that are almost all-correct or all-wrong).
    """
    r = rewards.view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale:
        adv = adv / (r.std(dim=1, keepdim=True, correction=0) + eps)
    return adv.reshape(-1)
# endregion


# region: kl
def kl_estimate(logp: torch.Tensor, ref_logp: torch.Tensor, kind: str = "k3") -> torch.Tensor:
    """Per-token estimators of KL(pi || ref) from samples of pi (Schulman, 2020).

    with log_ratio = log ref - log pi:
      k1 = -log_ratio                      unbiased, high variance, can be < 0
      k2 = log_ratio^2 / 2                 biased, low variance
      k3 = exp(log_ratio) - 1 - log_ratio  unbiased, low variance, always >= 0
    """
    lr = ref_logp - logp
    if kind == "k1":
        return -lr
    if kind == "k2":
        return 0.5 * lr ** 2
    return torch.exp(lr) - 1 - lr
# endregion


# region: clipped-surrogate
def clipped_surrogate(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor,
                      clip_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO's objective, as a per-token loss to MINIMISE.

    ratio = pi / pi_old. Take the pessimistic (min) of the raw and clipped
    objective, so the policy gains nothing by moving ratio outside
    [1 - eps, 1 + eps] in the direction the advantage favours.
    """
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
    loss = -torch.minimum(unclipped, clipped)
    is_clipped = (clipped < unclipped).float()   # where the clip was the active branch
    return loss, is_clipped
# endregion


# region: aggregate
def aggregate(per_token: torch.Tensor, mask: torch.Tensor, how: str = "token-mean") -> torch.Tensor:
    """How to average a (B, T) loss. This choice quietly changes the objective.

    token-mean : every token weighs the same (DAPO). Long answers weigh more.
    seq-mean   : average per sequence, then over sequences (original GRPO).
                 A token in a short answer weighs more than one in a long answer.
    constant   : sum / (B * T_max) (Dr. GRPO). No length bias at all.
    """
    if how == "token-mean":
        return masked_mean(per_token, mask)
    if how == "seq-mean":
        return masked_mean(per_token, mask, dim=1).mean()
    if how == "constant":
        return masked_sum(per_token, mask) / (mask.shape[0] * mask.shape[1])
    raise ValueError(how)
# endregion


# region: grpo-loss
def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps=0.2, kl_coef=0.0,
              agg="token-mean") -> tuple[torch.Tensor, dict]:
    """GRPO = PPO's clipped surrogate with a group baseline instead of a critic,
    every token of a sequence sharing that sequence's advantage, plus a KL
    penalty to the reference model added directly to the loss."""
    adv_t = adv[:, None].expand_as(logp)
    per_token, is_clipped = clipped_surrogate(logp, old_logp, adv_t, clip_eps)
    stats = {"clip_frac": masked_mean(is_clipped, mask).item()}
    if ref_logp is not None and kl_coef > 0:
        kl = kl_estimate(logp, ref_logp, "k3")
        per_token = per_token + kl_coef * kl
        stats["kl"] = masked_mean(kl, mask).item()
    loss = aggregate(per_token, mask, agg)
    stats["loss"] = loss.item()
    return loss, stats
# endregion


# region: dpo-loss
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float = 0.1):
    """Direct Preference Optimisation on sequence log-probs (B,).

    loss = -log sigmoid( beta * [(pi_c - ref_c) - (pi_r - ref_r)] )

    beta * (pi - ref) is the "implicit reward". At initialisation pi == ref,
    so the loss is log 2 for every pair. The gradient on each pair is weighted
    by sigmoid(-margin): pairs the model already ranks correctly stop pushing.
    """
    chosen = beta * (pi_chosen - ref_chosen)
    rejected = beta * (pi_rejected - ref_rejected)
    margin = chosen - rejected
    loss = -F.logsigmoid(margin).mean()
    stats = {"loss": loss.item(), "reward_chosen": chosen.mean().item(),
             "reward_rejected": rejected.mean().item(), "margin": margin.mean().item(),
             "pair_acc": (margin > 0).float().mean().item()}
    return loss, stats
# endregion


# region: gae
def gae(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor,
        gamma: float = 1.0, lam: float = 0.95) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised Advantage Estimation over right-padded token sequences.

    delta_t = r_t + gamma * V_{t+1} - V_t
    A_t     = delta_t + gamma * lam * A_{t+1}

    lam = 0 -> one-step TD (low variance, biased by the critic);
    lam = 1 -> Monte-Carlo return minus V (unbiased, high variance).
    The value after the last real token is 0 (the episode ends).
    """
    b, t = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(b, device=rewards.device, dtype=rewards.dtype)
    for i in reversed(range(t)):
        next_mask = mask[:, i + 1] if i + 1 < t else torch.zeros_like(last)
        next_value = values[:, i + 1] * next_mask if i + 1 < t else torch.zeros_like(last)
        delta = rewards[:, i] + gamma * next_value - values[:, i]
        last = delta + gamma * lam * last * next_mask
        adv[:, i] = last
    adv = adv * mask
    return adv, adv + values
# endregion


# region: value-loss
def value_loss(values, old_values, returns, mask, clip: float = 0.2) -> torch.Tensor:
    """Clipped value regression (PPO2): don't let the critic jump too far either."""
    clipped = old_values + torch.clamp(values - old_values, -clip, clip)
    loss = torch.maximum((values - returns) ** 2, (clipped - returns) ** 2)
    return 0.5 * masked_mean(loss, mask)
# endregion
