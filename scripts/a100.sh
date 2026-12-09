#!/usr/bin/env bash
# The full experiment on NVIDIA A100s (bf16, no loss scaling). Clerk = Qwen3-1.7B + LoRA,
# receiver = a separate frozen Qwen3-4B. The configs fit a 40 GB card.
#
#   bash scripts/a100.sh calib               # 10 GRPO steps on the demo set: measures seconds/step
#   bash scripts/a100.sh                     # the main experiment, stage by stage (see STAGES)
#   bash scripts/a100.sh grpo                # one stage; RL stages run every seed
#   bash scripts/a100.sh ablate              # 1-seed ablations (not part of "all")
#   bash scripts/a100.sh grpo scale_rewards=false out_dir=runs/a100-drgrpo   # extra overrides
#   SEEDS="0 1 2 3 4" GPUS="0 1" bash scripts/a100.sh ppo
#
# Every stage skips work that is already on disk (a finished run has <run>/final/adapter.pt),
# so after a disconnect you simply run the same command again.
#
# RL stages spread the seeds over the visible GPUs (one process per GPU; with fewer GPUs than
# seeds, each GPU runs its share one after another). Logs go to logs/<run>.log.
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
TEST_LIMIT=${TEST_LIMIT:-300}          # step 0 and the final eval use the SAME test passages
STAGES="data step0 sftdata sft grpo dpo ppo eval export"
run() { [[ "$STAGE" == "$1" || ( "$STAGE" == all && " $STAGES " == *" $1 "* ) ]]; }
done_run() { [[ -f "$1/final/adapter.pt" ]]; }
say() { echo "[a100] $*"; }
mkdir -p logs results/eval

# run one training job on one GPU; with a single GPU the log is also echoed to the notebook
train_one() {  # GPU ALGO OUT_DIR [overrides...]
  local gpu=$1 algo=$2 out=$3; shift 3
  if done_run "$out"; then say "skip $out (finished)"; return; fi
  say "$algo -> $out on GPU $gpu"
  local cmd=(env CUDA_VISIBLE_DEVICES="$gpu" $PY scripts/train.py "$algo" --config "configs/a100/$algo.json"
             ${EXTRA[@]+"${EXTRA[@]}"} "$@" out_dir="$out")
  if (( ${#GPU_LIST[@]} == 1 )); then "${cmd[@]}" 2>&1 | tee "logs/$(basename "$out").log"
  else "${cmd[@]}" > "logs/$(basename "$out").log" 2>&1; fi
}

# seeds of one algorithm, spread over the GPUs
sweep() {
  local algo=$1 base="runs/a100-$1" n=${#GPU_LIST[@]} kv
  for kv in ${EXTRA[@]+"${EXTRA[@]}"}; do [[ "$kv" == out_dir=* ]] && base=${kv#out_dir=}; done
  local pids=() pid fail=0
  for i in "${!GPU_LIST[@]}"; do
    (
      for j in "${!SEEDS[@]}"; do
        (( j % n == i )) || continue
        train_one "${GPU_LIST[$i]}" "$algo" "$base-s${SEEDS[$j]}" seed="${SEEDS[$j]}"
      done
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
  (( fail == 0 )) || { say "ERROR: a $algo run failed, see logs/"; return 1; }
}
gpu0() { CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} "$@"; }

# ---- calibration: not part of "all". Base model, demo passages, 10 GRPO steps.
if [[ "$STAGE" == calib ]]; then
  rm -rf runs/calib
  gpu0 $PY scripts/train.py grpo --config configs/a100/grpo.json init_adapter= \
    train_path=data/demo/passages.jsonl eval_path=data/demo/passages.jsonl \
    steps=10 eval_every=1000 eval_size=10 probe_size=1 save_every=1000 out_dir=runs/calib \
    ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee logs/calib.log
  $PY - <<'EOF'
import json
rows = [json.loads(l) for l in open("runs/calib/metrics.jsonl") if '"sec"' in l]
secs = [r["sec"] for r in rows[1:]] or [r["sec"] for r in rows]     # drop the warm-up step
s = sum(secs) / len(secs)
print(f"[calib] {s:.1f} s per GRPO step (128 rollouts + receiver + update); "
      f"over-budget rate {sum(r['over_budget'] for r in rows) / len(rows):.0%}")
print(f"[calib] 400 GRPO steps ~ {400 * s / 3600:.1f} h per seed (before periodic evals)")
EOF
  exit 0
fi

# ---- main experiment
if run data; then
  if [[ -f $DATA/test.jsonl ]]; then say "skip data ($DATA exists)"
  else gpu0 $PY scripts/prepare_data.py --train 4000 --test 300 --out $DATA --closed-book $RECEIVER; fi
fi
# step 0: is there a gap for RL to close? (no training; the base model with prompts, and an oracle)
if run step0; then
  if [[ -f results/eval/a100-step0.json ]]; then say "skip step0"
  else gpu0 $PY scripts/evaluate.py --model $MODEL --methods full,truncate,prompt,caveman,bestof:8 \
         --receivers $RECEIVER --data $DATA/test.jsonl --limit $TEST_LIMIT --name a100-step0; fi
fi
# SFT data by rejection sampling, with the bigger model as the teacher (loaded once)
if run sftdata; then
  if [[ -f data/sft/a100.jsonl ]]; then say "skip sftdata"
  else gpu0 $PY scripts/make_sft_data.py --model $MODEL --teacher $RECEIVER --receiver $RECEIVER \
         --data $DATA/train.jsonl --limit 2000 --k 8 --gen-batch 128 --receiver-batch 128 \
         --out data/sft/a100.jsonl 2>&1 | tee logs/sftdata.log; fi
fi
run sft  && train_one "${GPU_LIST[0]}" sft runs/a100-sft
run grpo && sweep grpo
run dpo  && sweep dpo
run ppo  && sweep ppo

# every adapter, every seed, scored by the training receiver AND the clerk's own base model
# (receiver transfer). Telegrams are written once per adapter and reused for both receivers.
evaluate_runs() {  # NAME run_dir...
  local name=$1; shift
  if [[ -f results/eval/$name.json ]]; then say "skip eval $name"; return; fi
  local methods="truncate" d missing=0
  for d in "$@"; do
    if done_run "$d"; then methods+=",adapter:$d/final"; else say "not finished yet: $d"; missing=1; fi
  done
  if (( missing )) && [[ -z "${FORCE_EVAL:-}" ]]; then
    say "skip eval $name until every run above is finished (FORCE_EVAL=1 to evaluate what exists)"; return 0
  fi
  gpu0 $PY scripts/evaluate.py --model $MODEL --receivers $RECEIVER,self --methods "$methods" \
    --data $DATA/test.jsonl --limit $TEST_LIMIT --name "$name"
}
if run eval; then
  runs=(runs/a100-sft)
  for a in grpo dpo ppo; do for s in "${SEEDS[@]}"; do runs+=("runs/a100-$a-s$s"); done; done
  evaluate_runs a100-final "${runs[@]}"
fi

# ---- 1-seed ablations (not part of "all"): each changes one thing from the GRPO run
if [[ "$STAGE" == ablate ]]; then
  train_one "${GPU_LIST[0]}" grpo runs/a100-ablate-nosft seed=0 init_adapter=
  train_one "${GPU_LIST[0]}" grpo runs/a100-ablate-drgrpo seed=0 scale_rewards=false
  train_one "${GPU_LIST[0]}" grpo runs/a100-ablate-glueguard seed=0 glue_guard=true
  train_one "${GPU_LIST[0]}" grpo runs/a100-ablate-softgate seed=0 gate=soft
  evaluate_runs a100-ablate runs/a100-ablate-nosft runs/a100-ablate-drgrpo \
    runs/a100-ablate-glueguard runs/a100-ablate-softgate
fi

run export && $PY scripts/export_web.py
true  # a skipped last stage must not make the script exit 1
