"""Train with one algorithm.

    python scripts/train.py sft  --config configs/mac/sft.json
    python scripts/train.py grpo --config configs/mac/grpo.json seed=1 out_dir=runs/grpo-s1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telegraph.config import DPOConfig, GRPOConfig, PPOConfig, SFTConfig  # noqa: E402
from telegraph.utils import load_config  # noqa: E402

ALGOS = {"sft": SFTConfig, "grpo": GRPOConfig, "dpo": DPOConfig, "ppo": PPOConfig}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("algo", choices=sorted(ALGOS))
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*", help="key=value pairs")
    args = ap.parse_args()
    cfg = load_config(ALGOS[args.algo], args.config, args.overrides)
    if args.algo == "sft":
        from telegraph.trainers.sft import train_sft as run
    elif args.algo == "grpo":
        from telegraph.trainers.grpo import train_grpo as run
    elif args.algo == "dpo":
        from telegraph.trainers.dpo import train_dpo as run
    else:
        from telegraph.trainers.ppo import train_ppo as run
    final = run(cfg)
    print(json.dumps({"algo": args.algo, "out_dir": cfg.out_dir, "final": final}, indent=2))


if __name__ == "__main__":
    main()
