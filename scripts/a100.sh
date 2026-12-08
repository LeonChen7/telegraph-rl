#!/usr/bin/env bash
# The full experiment on NVIDIA A100s (bf16, no loss scaling). Clerk = Qwen3-1.7B + LoRA,
# receiver = a separate frozen Qwen3-4B. The configs fit a 40 GB card; on 80 GB you can raise
# micro_batch / receiver_batch on the command line.
#
#   bash scripts/a100.sh                     # every stage
#   bash scripts/a100.sh grpo                # one stage; RL stages run every seed
#   bash scripts/a100.sh grpo scale_rewards=false out_dir=runs/a100-drgrpo   # extra overrides
#   SEEDS="0 1 2 3 4" GPUS="0 1" bash scripts/a100.sh ppo
#
# RL stages spread the seeds over the visible GPUs (one process per GPU; with fewer GPUs than
# seeds, each GPU runs its share one after another). Logs go to logs/<run>-s<seed>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
STAGE=${1:-all}; shift || true
EXTRA=("$@")
SEEDS=(${SEEDS:-0 1 2})
if [[ -n "${GPUS:-}" ]]; then GPU_LIST=($GPUS)
elif command -v nvidia-smi >/dev/null; then GPU_LIST=($(nvidia-smi --query-gpu=index --format=csv,noheader))
else GPU_LIST=(0); fi
MODEL=Qwen/Qwen3-1.7B
RECEIVER=local:Qwen/Qwen3-4B
DATA=data/squad-a100
run() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }
mkdir -p logs

# seeds of one algorithm, spread over the GPUs
sweep() {
  local algo=$1 base="runs/a100-$1" n=${#GPU_LIST[@]} kv
  for kv in ${EXTRA[@]+"${EXTRA[@]}"}; do [[ "$kv" == out_dir=* ]] && base=${kv#out_dir=}; done
  for i in "${!GPU_LIST[@]}"; do
    (
      for j in "${!SEEDS[@]}"; do
        (( j % n == i )) || continue
        local s=${SEEDS[$j]}
        echo "[a100] $algo seed=$s on GPU ${GPU_LIST[$i]} -> $base-s$s"
        CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} $PY scripts/train.py "$algo" --config "configs/a100/$algo.json" \
          ${EXTRA[@]+"${EXTRA[@]}"} seed="$s" out_dir="$base-s$s" > "logs/$(basename "$base")-s$s.log" 2>&1
      done
    ) &
  done
  wait
}
first_gpu() { CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} "$@"; }

run data    && $PY scripts/prepare_data.py --train 4000 --test 300 --out $DATA --closed-book $RECEIVER
# step 0: is there a gap for RL to close? (prompting baselines, no training)
run step0   && first_gpu $PY scripts/evaluate.py --model $MODEL --methods truncate,prompt,caveman,bestof:8 \
                 --receivers $RECEIVER --data $DATA/test.jsonl --limit 150 --name a100-step0
# SFT data by rejection sampling, with the bigger model as the teacher
run sftdata && first_gpu $PY scripts/make_sft_data.py --model $MODEL --teacher $RECEIVER --receiver $RECEIVER \
                 --data $DATA/train.jsonl --limit 2000 --k 8 --out data/sft/a100.jsonl
run sft     && first_gpu $PY scripts/train.py sft --config configs/a100/sft.json ${EXTRA[@]+"${EXTRA[@]}"}
run grpo    && sweep grpo
run dpo     && sweep dpo
run ppo     && sweep ppo
# main table + receiver transfer: score the seed-0 adapters with the training receiver and the base model
run eval    && first_gpu $PY scripts/evaluate.py --model $MODEL --receivers $RECEIVER,self \
                 --methods truncate,prompt,adapter:runs/a100-sft/final,adapter:runs/a100-grpo-s0/final,adapter:runs/a100-dpo-s0/final,adapter:runs/a100-ppo-s0/final \
                 --data $DATA/test.jsonl --limit 300 --name a100-final
run export  && $PY scripts/export_web.py
true  # a skipped last stage must not make the script exit 1
