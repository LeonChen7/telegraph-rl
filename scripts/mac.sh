#!/usr/bin/env bash
# The whole project on one MacBook (Apple silicon, MPS). Qwen3-0.6B is both the
# clerk and, with its adapters switched off, its own receiver.
#   bash scripts/mac.sh            # every stage
#   bash scripts/mac.sh grpo       # one stage
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTORCH_ENABLE_MPS_FALLBACK=1
STAGE=${1:-all}
run() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

run data    && $PY scripts/prepare_data.py --train 2000 --test 200 --closed-book local:Qwen/Qwen3-0.6B
# step 0: is there a gap for RL to close? (prompting baselines, no training)
run step0   && $PY scripts/evaluate.py --model Qwen/Qwen3-0.6B --methods truncate,prompt,caveman,bestof:8 \
                 --receivers self --data data/squad/test.jsonl --limit 60 --name mac-step0
# SFT data by expert iteration: the base model writes 8 telegrams, keep the best good one
run sftdata && $PY scripts/make_sft_data.py --model Qwen/Qwen3-0.6B --teacher self --receiver self \
                 --data data/squad/train.jsonl --limit 400 --k 8 --out data/sft/mac.jsonl
run sft     && $PY scripts/train.py sft  --config configs/mac/sft.json
run grpo    && $PY scripts/train.py grpo --config configs/mac/grpo.json
run dpo     && $PY scripts/train.py dpo  --config configs/mac/dpo.json
run ppo     && $PY scripts/train.py ppo  --config configs/mac/ppo.json
run eval    && $PY scripts/evaluate.py --model Qwen/Qwen3-0.6B --receivers self \
                 --methods prompt,adapter:runs/mac-sft/final,adapter:runs/mac-grpo/final,adapter:runs/mac-dpo/final,adapter:runs/mac-ppo/final \
                 --data data/squad/test.jsonl --limit 100 --name mac-final
run export  && $PY scripts/export_web.py
true  # a skipped last stage must not make the script exit 1
