"""DPO: offline. Build (better, worse) telegram pairs ONCE with the reward, then
train with a classification-style loss. No sampling during training."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ..config import DPOConfig
from ..data import Passage, sample_tasks
from ..lora import disable_lora
from ..losses import dpo_loss
from ..rollout import collate, collect_rollouts, completion_logprobs, sequence_logprob
from ..utils import read_jsonl, write_jsonl
from .common import (finish, log_rollouts, make_optimizer, make_scaler, micro_batches, optimizer_step,
                     restore, run_eval, save, save_ckpt, setup, trainable)


# region: build-pairs
def build_pairs(env, cfg: DPOConfig) -> list[dict]:
    """For each prompt: sample k telegrams, chosen = best reward, rejected = worst.
    Pairs whose reward gap is below min_margin are dropped (too noisy to learn from)."""
    tasks = sample_tasks(env.train, cfg.budgets, cfg.pair_prompts, env.rng)
    chunks = [tasks[i:i + 16] for i in range(0, len(tasks), 16)]
    partial = env.out / "pairs.partial.jsonl"     # pairs so far, so a crash keeps them
    first = 0
    if env.resume and env.resume["extra"].get("phase") == "pairs":
        _, extra = restore(env)                    # setup already cut the file back to the checkpoint
        first = extra["chunk"]
    pairs = read_jsonl(partial) if first and partial.exists() else []
    for c in range(first, len(chunks)):
        chunk = chunks[c]
        new = []
        rollouts = collect_rollouts(env.policy, env.tokenizer, env.scorer, chunk,
                                    cfg.samples_per_prompt, env.gen_config(), cfg.chat_style,
                                    env.generator, gen_batch=cfg.gen_batch)
        # step 0 = before training; every sample behind the pairs, not only the chosen/rejected
        log_rollouts(env, 0, rollouts, group_size=cfg.samples_per_prompt,
                     extra={"phase": "pairs", "chunk": c})
        k = cfg.samples_per_prompt
        for g in range(len(chunk)):
            group = sorted(rollouts[g * k:(g + 1) * k], key=lambda r: r.reward)
            worst, best = group[0], group[-1]
            if best.reward - worst.reward >= cfg.min_margin:
                new.append({"passage": best.passage.to_json(), "budget": best.budget,
                              "prompt_ids": best.prompt_ids,
                              "chosen_ids": best.completion_ids, "rejected_ids": worst.completion_ids,
                              "chosen": best.text, "rejected": worst.text,
                              "chosen_reward": best.reward, "rejected_reward": worst.reward})
        if new:
            with open(partial, "a") as f:
                f.write("".join(json.dumps(p) + "\n" for p in new))
        pairs += new
        if cfg.ckpt_every and ((c + 1) % cfg.ckpt_every == 0 or c + 1 == len(chunks)):
            save_ckpt(env, 0, extra={"phase": "pairs", "chunk": c + 1}, force=True)
    return pairs
# endregion


def train_dpo(cfg: DPOConfig) -> dict:
    env = setup(cfg)
    path = Path(cfg.pairs_path) if cfg.pairs_path else env.out / "pairs.jsonl"
    phase = env.resume["extra"].get("phase") if env.resume else None
    if path.exists():
        pairs = read_jsonl(path)
        if phase == "pairs":       # crashed between building the pairs and the first training checkpoint
            restore(env)
    else:
        t0 = time.time()
        pairs = build_pairs(env, cfg)
        write_jsonl(path, pairs)
        (env.out / "pairs.partial.jsonl").unlink(missing_ok=True)
        print(f"[dpo] built pairs in {time.time() - t0:.0f}s", flush=True)
    print(f"[dpo] {len(pairs)} preference pairs, receiver calls for pairs "
          f"{env.scorer.calls}", flush=True)
    if not pairs:
        raise RuntimeError("no preference pairs: lower min_margin or sample more")

    steps_per_epoch = max(1, len(pairs) // cfg.batch_prompts)
    total = steps_per_epoch * cfg.epochs
    params = trainable(env)
    opt, sched = make_optimizer(params, cfg, total)
    scaler = make_scaler(env)
    step, extra = restore(env, opt, sched, scaler) if env.resume else (0, {})
    last = extra["last"] if step else run_eval(env, 0)
    order = list(range(len(pairs)))
    resume_epoch = extra.get("epoch", -1)
    for epoch in range(cfg.epochs):
        if epoch < resume_epoch:
            continue
        if epoch == resume_epoch:                # resume inside this epoch, same shuffle
            order, first = extra["order"], extra["next"]
        else:
            env.rng.shuffle(order)
            first = 0
        for i in range(first, len(pairs) - cfg.batch_prompts + 1, cfg.batch_prompts):
            batch = [pairs[j] for j in order[i:i + cfg.batch_prompts]]
            n_micro = (len(batch) + cfg.micro_batch - 1) // cfg.micro_batch
            stats: dict[str, float] = {}
            env.policy.train()
            t0 = time.time()
            for mb in micro_batches(batch, cfg.micro_batch):
                # region: dpo-step
                # chosen and rejected share one forward pass: [c1..cn, r1..rn]
                prompts = [p["prompt_ids"] for p in mb] * 2
                comps = [p["chosen_ids"] for p in mb] + [p["rejected_ids"] for p in mb]
                b = collate(prompts, comps, env.tokenizer.pad_id, env.device)
                seq = sequence_logprob(completion_logprobs(env.policy, b), b.mask)
                with torch.no_grad(), disable_lora(env.policy):
                    ref = sequence_logprob(completion_logprobs(env.policy, b), b.mask)
                n = len(mb)
                loss, st = dpo_loss(seq[:n], seq[n:], ref[:n], ref[n:], cfg.beta)
                scaler.scale(loss / n_micro).backward()
                # endregion
                for k, v in st.items():
                    stats[k] = stats.get(k, 0.0) + v / n_micro
            norm = optimizer_step(env, opt, sched, scaler, params)
            step += 1
            if step % cfg.log_every == 0:
                env.log.log({"step": step, **stats, "grad_norm": norm, "lr": sched.get_last_lr()[0],
                             "receiver_calls": env.scorer.calls, "sec": round(time.time() - t0, 2)})
            if step % cfg.eval_every == 0 or step == total:
                last = run_eval(env, step)
                env.log.log(last)
            save_ckpt(env, step, opt, sched, scaler, extra={"phase": "train", "last": last, "epoch": epoch,
                                                            "next": i + cfg.batch_prompts, "order": order})
    save(env, "final")
    finish(env)
    return last


def pair_passage(row: dict) -> Passage:
    return Passage.from_json(row["passage"])
