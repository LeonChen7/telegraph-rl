"""Evaluate methods x receivers on a passage file and write results/eval/*.json.

Methods (comma separated):
    full                 the passage itself (fidelity upper bound, ignores budget)
    truncate             first `budget` words
    reference            hand-written telegrams stored in passage meta (demo set only)
    prompt               base model + clerk prompt, greedy
    caveman              base model + caveman prompt, greedy
    bestof:<n>           oracle best-of-n samples of the base model (uses the reward)
    adapter:<dir>        base model + a trained adapter (and its SFT parent), greedy
    llmlingua            LLMLingua-2 (pip install llmlingua)

Receivers (comma separated): lexical | self | local:<repo> | openai:<model>@<url>
Using several receivers on the SAME telegrams is the receiver-transfer experiment.

    python scripts/evaluate.py --model Qwen/Qwen3-0.6B --methods truncate,prompt,caveman \
        --receivers self --data data/squad/test.jsonl --limit 100 --name step0
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from telegraph.data import load_passages  # noqa: E402
from telegraph.evaluate import (BestOfN, Compressor, FixedTelegrams, FullText,  # noqa: E402
                                LLMLingua2, PolicyCompressor, Truncate, evaluate, markdown_table)
from telegraph.generation import GenConfig  # noqa: E402
from telegraph.lora import apply_lora, load_for_inference  # noqa: E402
from telegraph.model import build_model  # noqa: E402
from telegraph.receiver import build_receiver  # noqa: E402
from telegraph.reward import RewardConfig, TelegramScorer  # noqa: E402
from telegraph.utils import resolve_device, resolve_dtype, seed_everything  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--chat-style", default="qwen3")
    ap.add_argument("--methods", default="full,truncate")
    ap.add_argument("--receivers", default="lexical")
    ap.add_argument("--data", default="data/demo/passages.jsonl")
    ap.add_argument("--budgets", default="12,20,30")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--glue-guard", action="store_true")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64, help="telegrams per generate() call")
    ap.add_argument("--receiver-batch", type=int, default=64)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    passages = load_passages(args.data)
    if args.limit:
        passages = passages[: args.limit]
    budgets = [int(b) for b in args.budgets.split(",")]
    tasks = [(p, b) for p in passages for b in budgets]
    methods = [m for m in args.methods.split(",") if m]

    needs_model = any(m in ("prompt", "caveman") or m.startswith(("bestof", "adapter"))
                      for m in methods) or "self" in args.receivers.split(",")
    base = tok = None
    if needs_model:
        base, tok = build_model(args.model, device, dtype, args.seed)
        # a zero LoRA turns "self" into a well-defined base-only receiver
        apply_lora(base, 1, 1.0, 0.0, ["q_proj"])
    gen = GenConfig(args.max_new_tokens, 0.0, 1.0)

    def make(m: str, scorer: TelegramScorer):
        if m == "full":
            return FullText()
        if m == "truncate":
            return Truncate()
        if m == "reference":
            table = {(p.id, int(b)): t for p in passages
                     for b, t in p.meta.get("reference", {}).items()}
            return FixedTelegrams(table)
        if m in ("prompt", "caveman"):
            return PolicyCompressor(base, tok, args.chat_style, variant=m if m == "caveman" else "clerk",
                                    gen=gen, name=m, batch_size=args.batch_size)
        if m.startswith("bestof"):
            n = int(m.split(":")[1]) if ":" in m else 8
            return BestOfN(PolicyCompressor(base, tok, args.chat_style, gen=gen, batch_size=args.batch_size),
                           scorer, n)
        if m.startswith("adapter:"):
            adir = m.split(":", 1)[1]
            model, tok2 = build_model(args.model, device, dtype, args.seed)
            load_for_inference(model, adir)
            return PolicyCompressor(model, tok2, args.chat_style, gen=gen, batch_size=args.batch_size,
                                    name=f"adapter:{Path(adir).parent.name}/{Path(adir).name}")
        if m == "llmlingua":
            return LLMLingua2("cuda" if device.type == "cuda" else "cpu")
        raise ValueError(m)

    # Telegrams are written ONCE per method (with the first receiver for best-of-n,
    # whose selection needs a reward) and then scored by every receiver: that is
    # what makes the receiver-transfer comparison like-for-like.
    # Finished (method, receiver) results are kept in <name>.partial.json, so a crash or
    # disconnect halfway through only costs the method that was running.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f"{args.name}.partial.json"
    results = json.loads(partial.read_text()) if partial.exists() else []
    done = {(r["method_key"], r["receiver_spec"]) for r in results}
    cache = {}
    for r in results:   # telegrams already written, reusable for the other receivers
        if r.get("rows"):
            cache.setdefault(r["method_key"], (r["method"], [row["telegram"] for row in r["rows"]],
                                               [row.get("finished", True) for row in r["rows"]]))
    if results:
        print(f"[eval] resuming: {len(results)} results already in {partial}", flush=True)
    for rspec in [r for r in args.receivers.split(",") if r]:
        if all((m, rspec) in done for m in methods):
            continue
        receiver = build_receiver(rspec, device, dtype, args.chat_style, policy=base, tokenizer=tok,
                                  batch_size=args.receiver_batch)
        scorer = TelegramScorer(receiver, RewardConfig(glue_guard=args.glue_guard,
                                                       query_over_budget=True))
        for m in methods:
            if (m, rspec) in done:
                continue
            if m in cache:
                name, texts, fin = cache[m]
                comp = Compressor()
                comp.name = name
                res = evaluate(comp, tasks, scorer, texts=texts, finished=fin)
            else:
                comp = make(m, scorer)
                texts = comp.compress(tasks)
                cache[m] = (comp.name, texts, comp.finished)
                res = evaluate(comp, tasks, scorer, texts=texts, finished=comp.finished)
                if getattr(comp, "samples", None):
                    res["samples"] = comp.samples      # e.g. all best-of-n candidates
                del comp
            res["method_key"], res["receiver_spec"] = m, rspec
            results.append(res)
            partial.write_text(json.dumps(results, ensure_ascii=False))
            print(f"[eval] {res['method']} x {res['receiver']}: {json.dumps(res['overall'])}", flush=True)
            if device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[eval] GPU memory: {torch.cuda.memory_allocated() / 2**30:.1f} GB allocated, "
                      f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)
        del receiver, scorer
        gc.collect()

    with open(out / f"{args.name}.json", "w") as f:
        json.dump({"name": args.name, "data": args.data, "model": args.model, "budgets": budgets,
                   "results": results}, f, indent=1, ensure_ascii=False)
    table = markdown_table(results)
    (out / f"{args.name}.md").write_text(table + "\n")
    partial.unlink(missing_ok=True)
    print(table)


if __name__ == "__main__":
    main()
