"""Rejection-sampled distillation: build the SFT set.

For every (passage, budget): a teacher writes k telegrams; keep the best one
only if it fits the budget AND the receiver's mean F1 clears a threshold.

Teachers:
    self                               the base model itself (expert iteration; no extra model)
    local:<repo-or-dir>                a bigger local model, e.g. local:Qwen/Qwen3-4B
    openai:<model>@<base_url>          any OpenAI-compatible server. On a Mac with Ollama:
                                       openai:qwen3:8b@http://localhost:11434/v1

    python scripts/make_sft_data.py --model Qwen/Qwen3-0.6B --teacher self --receiver self \
        --data data/squad/train.jsonl --limit 600 --k 8 --out data/sft/mac.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telegraph.data import load_passages  # noqa: E402
from telegraph.generation import GenConfig, generate_text  # noqa: E402
from telegraph.lora import apply_lora  # noqa: E402
from telegraph.model import build_model  # noqa: E402
from telegraph.prompts import CLERK_SYSTEM, chat_prompt, clerk_user  # noqa: E402
from telegraph.receiver import build_receiver  # noqa: E402
from telegraph.reward import RewardConfig, TelegramScorer  # noqa: E402
from telegraph.utils import resolve_device, resolve_dtype, seed_everything, write_jsonl  # noqa: E402


def openai_teacher(spec: str, k: int, temperature: float):
    from openai import OpenAI

    model, _, url = spec.partition("@")
    client = OpenAI(base_url=url or None, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))

    def one(args):
        context, budget = args
        resp = client.chat.completions.create(
            model=model, n=1, temperature=temperature, max_tokens=160,
            messages=[{"role": "system", "content": CLERK_SYSTEM},
                      {"role": "user", "content": clerk_user(context, budget)}])
        text = resp.choices[0].message.content or ""
        # reasoning models may prepend <think>...</think>
        return text.split("</think>")[-1].strip()

    def run(tasks):
        jobs = [(p.context, b) for p, b in tasks for _ in range(k)]
        with ThreadPoolExecutor(16) as pool:
            return list(pool.map(one, jobs))

    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="tiny", help="base model (needed for teacher/receiver=self)")
    ap.add_argument("--teacher", default="self")
    ap.add_argument("--receiver", default="self")
    ap.add_argument("--chat-style", default="qwen3")
    ap.add_argument("--data", default="data/demo/passages.jsonl")
    ap.add_argument("--budgets", default="12,20,30")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--min-f1", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--receiver-batch", type=int, default=64)
    ap.add_argument("--out", default="data/sft/train.jsonl")
    ap.add_argument("--candidates-out", default="", help="every teacher sample (default: <out>.candidates.jsonl.gz)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = resolve_device("auto")
    dtype = resolve_dtype("auto", device)
    passages = load_passages(args.data)[: args.limit or None]
    budgets = [int(b) for b in args.budgets.split(",")]
    tasks = [(p, b) for p in passages for b in budgets]

    base = tok = None
    if args.teacher == "self" or args.receiver == "self":
        base, tok = build_model(args.model, device, dtype, args.seed)
        apply_lora(base, 1, 1.0, 0.0, ["q_proj"])   # zero adapter: base_only() is well defined
    receiver = build_receiver(args.receiver, device, dtype, args.chat_style, policy=base, tokenizer=tok,
                              batch_size=args.receiver_batch)
    scorer = TelegramScorer(receiver, RewardConfig())

    if args.teacher.startswith("openai:"):
        teach = openai_teacher(args.teacher[len("openai:"):], args.k, args.temperature)
    else:
        if args.teacher == "self":
            tmodel, ttok = base, tok
        elif args.teacher == args.receiver and hasattr(receiver, "model"):
            tmodel, ttok = receiver.model, receiver.tok      # same model: load it once
        else:
            tmodel, ttok = build_model(args.teacher.split(":", 1)[1], device, dtype, args.seed)
        gen = GenConfig(args.max_new_tokens, args.temperature, 0.95)

        def teach(chunk):
            prompts = [chat_prompt(CLERK_SYSTEM, clerk_user(p.context, b), args.chat_style)
                       for p, b in chunk for _ in range(args.k)]
            return generate_text(tmodel, ttok, prompts, gen, batch_size=args.gen_batch)

    import gzip

    cand_path = Path(args.candidates_out or str(Path(args.out).with_suffix("")) + ".candidates.jsonl.gz")
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_file = gzip.open(cand_path, "wt", encoding="utf-8")
    rows, seen = [], 0
    per_budget = {b: [0, 0] for b in budgets}      # kept, seen
    for i in range(0, len(tasks), args.chunk):
        chunk = tasks[i:i + args.chunk]
        texts = teach(chunk)
        rep = [t for t in chunk for _ in range(args.k)]
        scores = scorer.score([(t, b, p) for t, (p, b) in zip(texts, rep)])
        for j, (p, b) in enumerate(chunk):
            cands = list(zip(texts[j * args.k:(j + 1) * args.k], scores[j * args.k:(j + 1) * args.k]))
            best = max(range(len(cands)), key=lambda c: cands[c][1].reward)
            text, s = cands[best]
            keep = not s.over_budget and s.words > 0 and (s.mean_f1 or 0) >= args.min_f1
            for c, (t, sc) in enumerate(cands):
                cand_file.write(json.dumps({"passage_id": p.id, "budget": b, "sample": c, "best": c == best,
                                            "kept": keep and c == best, "telegram": t, "words": sc.words,
                                            "over_budget": sc.over_budget, "reward": round(sc.reward, 4),
                                            "f1": sc.mean_f1, "answers": sc.answers},
                                           ensure_ascii=False) + "\n")
            seen += 1
            per_budget[b][1] += 1
            if keep:
                per_budget[b][0] += 1
                rows.append({"context": p.context, "budget": b, "telegram": text,
                             "passage_id": p.id, "reward": round(s.reward, 4), "words": s.words})
        print(f"[sft-data] kept {len(rows)}/{seen}  receiver calls {receiver.calls}", flush=True)
    cand_file.close()
    write_jsonl(args.out, rows)
    print(json.dumps({"kept": len(rows), "seen": seen, "out": args.out, "candidates": str(cand_path),
                      "kept_per_budget": {str(b): f"{k}/{n}" for b, (k, n) in per_budget.items()},
                      "receiver_calls": receiver.calls}))


if __name__ == "__main__":
    main()
