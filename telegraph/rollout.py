"""What every RL algorithm here shares: write telegrams, score them, and compute
the log-probabilities of the written tokens under a model.

Only the *loss* differs between GRPO, DPO and PPO; keeping the rest here makes
the comparison fair by construction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .data import Passage
from .generation import GenConfig, generate, is_finished
from .losses import token_logprobs
from .prompts import CLERK_SYSTEM, chat_prompt, clerk_user
from .reward import Score, TelegramScorer
from .tokenizer import strip_eos


def clerk_prompt_ids(tokenizer, context: str, budget: int, style: str,
                     variant: str = "clerk") -> list[int]:
    return tokenizer.encode(chat_prompt(CLERK_SYSTEM, clerk_user(context, budget, variant), style))


@dataclass
class Rollout:
    passage: Passage
    budget: int
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    score: Score | None = None

    @property
    def reward(self) -> float:
        return self.score.reward if self.score else 0.0


# seconds spent in the last collect_rollouts call, for the training logs
LAST_TIMES = {"t_gen": 0.0, "t_score": 0.0}


# region: collect-rollouts
@torch.no_grad()
def collect_rollouts(policy, tokenizer, scorer: TelegramScorer, tasks: list[tuple[Passage, int]],
                     samples_per_task: int, gen: GenConfig, style: str,
                     generator: torch.Generator | None = None,
                     gen_batch: int = 64) -> list[Rollout]:
    """tasks x samples -> scored rollouts, laid out task by task (a GRPO "group"
    is samples_per_task consecutive rollouts)."""
    policy.eval()
    prompts = []
    for passage, budget in tasks:
        ids = clerk_prompt_ids(tokenizer, passage.context, budget, style)
        prompts += [(passage, budget, ids)] * samples_per_task
    rollouts: list[Rollout] = []
    t0 = time.time()
    for i in range(0, len(prompts), gen_batch):
        chunk = prompts[i:i + gen_batch]
        comps = generate(policy, [c[2] for c in chunk], gen, tokenizer.eos_ids,
                         tokenizer.pad_id, generator)
        for (p, b, ids), comp in zip(chunk, comps):
            text = tokenizer.decode(strip_eos(comp, tokenizer.eos_ids)).strip()
            rollouts.append(Rollout(p, b, ids, comp, text))
    t1 = time.time()
    scores = scorer.score([(r.text, r.budget, r.passage) for r in rollouts],
                          [is_finished(r.completion_ids, tokenizer.eos_ids) for r in rollouts])
    for r, s in zip(rollouts, scores):
        r.score = s
    LAST_TIMES.update(t_gen=round(t1 - t0, 2), t_score=round(time.time() - t1, 2))
    return rollouts
# endregion


@dataclass
class Batch:
    input_ids: torch.Tensor        # (B, P + C)
    attention_mask: torch.Tensor   # (B, P + C)
    targets: torch.Tensor          # (B, C) completion tokens
    mask: torch.Tensor             # (B, C) 1 on real completion tokens
    prompt_len: int                # P


# region: collate
def collate(prompts: list[list[int]], completions: list[list[int]], pad_id: int,
            device) -> Batch:
    """LEFT-pad prompts, RIGHT-pad completions.

        [pad pad p p p | c c c pad]
        [p p p p p     | c c c c  ]

    Every completion then starts at the same column P, so the logits we need
    are one contiguous slice hidden[:, P-1 : P+C-1] for every row.
    """
    p_len = max(len(p) for p in prompts)
    c_len = max(1, max(len(c) for c in completions))
    b = len(prompts)
    ids = torch.full((b, p_len + c_len), pad_id, dtype=torch.long)
    attn = torch.zeros((b, p_len + c_len), dtype=torch.long)
    mask = torch.zeros((b, c_len), dtype=torch.float32)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        ids[i, p_len - len(p):p_len] = torch.tensor(p)
        attn[i, p_len - len(p):p_len + len(c)] = 1
        if c:
            ids[i, p_len:p_len + len(c)] = torch.tensor(c)
            mask[i, :len(c)] = 1
    return Batch(ids.to(device), attn.to(device), ids[:, p_len:].to(device), mask.to(device), p_len)
# endregion


# region: completion-logprobs
def completion_logprobs(model, batch: Batch, value_head=None):
    """log pi(c_t | prompt, c_<t) for every completion token -> (B, C).

    Position P-1+t predicts completion token t. We run the trunk once, slice
    the C hidden states we need and only then apply the (huge) LM head.
    Optionally also returns V(s_t) from a value head on the same hidden states.
    """
    out = model(batch.input_ids, attention_mask=batch.attention_mask, logits_to_keep=0)
    p, c = batch.prompt_len, batch.targets.shape[1]
    h = out.hidden[:, p - 1:p + c - 1]
    logp = token_logprobs(model.lm_head(h), batch.targets)
    if value_head is None:
        return logp
    return logp, value_head(h).squeeze(-1).float()
# endregion


def sequence_logprob(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (logp * mask).sum(-1)


def rollout_stats(rollouts: list[Rollout]) -> dict:
    n = max(1, len(rollouts))
    in_budget = [r for r in rollouts if r.score and not r.score.over_budget and r.score.words > 0]
    f1s = [r.score.mean_f1 for r in in_budget if r.score.mean_f1 is not None]
    return {
        "reward": sum(r.reward for r in rollouts) / n,
        "over_budget": sum(1 for r in rollouts if r.score and r.score.over_budget) / n,
        "empty": sum(1 for r in rollouts if r.score and r.score.words == 0) / n,
        "f1_in_budget": sum(f1s) / len(f1s) if f1s else 0.0,
        "words": sum(r.score.words for r in rollouts if r.score) / n,
        "budget_use": sum(r.score.words / r.budget for r in rollouts if r.score) / n,
        "completion_tokens": sum(len(r.completion_ids) for r in rollouts) / n,
    }
