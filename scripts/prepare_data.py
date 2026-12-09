"""SQuAD v1.1 -> data/squad/{train,test}.jsonl (one passage with all its questions per line).

    python scripts/prepare_data.py --train 4000 --test 300
    # optional: drop questions the receiver answers with no telegram at all
    python scripts/prepare_data.py --closed-book local:Qwen/Qwen3-0.6B

SQuAD's train and validation splits come from different Wikipedia articles,
so using validation as our test set cannot leak passages.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telegraph.data import filter_passages, length_stats, load_squad, save_passages  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="data/squad")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--max-words", type=int, default=200)
    ap.add_argument("--min-qas", type=int, default=3)
    ap.add_argument("--closed-book", default="", help="receiver spec for the closed-book filter")
    ap.add_argument("--receiver-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    stats = {}
    for split, n, name in (("train", args.train, "train"), ("validation", args.test, "test")):
        raw = load_squad(split)
        stats[f"{name}_raw"] = length_stats(raw)
        kept = filter_passages(raw, args.min_words, args.max_words, args.min_qas)
        rng.shuffle(kept)
        kept = kept[: n * 2 if args.closed_book else n]
        if args.closed_book:
            from telegraph.receiver import build_receiver, closed_book_filter
            from telegraph.utils import resolve_device, resolve_dtype

            device = resolve_device("auto")
            receiver = build_receiver(args.closed_book, device, resolve_dtype("auto", device),
                                      batch_size=args.receiver_batch)
            kept, cb = closed_book_filter(kept, receiver)
            stats[f"{name}_closed_book"] = cb
            kept = kept[:n]
        stats[name] = length_stats(kept)
        save_passages(out / f"{name}.jsonl", kept)
        print(f"[data] {name}: {stats[name]}", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
