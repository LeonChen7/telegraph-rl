"""Collect runs/* and results/eval/* into web/public/data/runs.json for the dashboard.

    python scripts/export_web.py                # all runs
    python scripts/export_web.py --runs runs/mac-grpo runs/mac-dpo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from telegraph.utils import read_jsonl  # noqa: E402

KEEP_METRICS = {"step", "reward", "over_budget", "f1_in_budget", "words", "kl", "clip_frac",
                "zero_std_groups", "loss", "pg_loss", "v_loss", "margin", "pair_acc",
                "explained_var", "receiver_calls", "grad_norm", "budget_use", "empty"}


def load_run(d: Path) -> dict | None:
    cfg_path = d / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text())
    algo = ("grpo" if "group_size" in cfg else "dpo" if "beta" in cfg else
            "ppo" if "vf_coef" in cfg else "sft")
    metrics = read_jsonl(d / "metrics.jsonl") if (d / "metrics.jsonl").exists() else []
    train = [{k: v for k, v in m.items() if k in KEEP_METRICS} for m in metrics
             if not any(k.startswith("eval/") for k in m)]
    evals = read_jsonl(d / "eval.jsonl") if (d / "eval.jsonl").exists() else []
    evo = read_jsonl(d / "evolution.jsonl") if (d / "evolution.jsonl").exists() else []
    for e in evo:
        e.pop("time", None)
    return {"name": d.name, "algo": algo,
            "config": {k: cfg.get(k) for k in ("model", "receiver", "budgets", "lr", "steps",
                                               "group_size", "kl_coef", "beta", "seed",
                                               "init_adapter", "loss_agg", "scale_rewards")},
            "train": train, "eval": evals, "evolution": evo}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--evals", default="results/eval")
    ap.add_argument("--out", default="web/public/data/runs.json")
    args = ap.parse_args()
    if args.out == ap.get_default("out") and not (ROOT / "web").is_dir():
        print("[export] no web/ directory here (the learning site is not in this checkout); skipping")
        return

    run_dirs = [Path(r) for r in args.runs] if args.runs else sorted((ROOT / "runs").glob("*"))
    runs = [r for r in (load_run(d) for d in run_dirs if d.is_dir()) if r]
    evals = []
    for f in sorted((ROOT / args.evals).glob("*.json")):
        data = json.loads(f.read_text())
        for res in data["results"]:
            res = dict(res)
            res["rows"] = res.get("rows", [])[:60]
            evals.append({"file": f.stem, "model": data.get("model"), **res})
    passages = {}
    for p in read_jsonl(ROOT / "data/demo/passages.jsonl"):
        passages[p["id"]] = {"title": p.get("title", ""), "context": p["context"]}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs": runs, "evals": evals, "passages": passages},
                              ensure_ascii=False))
    print(f"[export] {len(runs)} runs, {len(evals)} eval results -> {out}")


if __name__ == "__main__":
    main()
