#!/usr/bin/env bash
# Shared GPU pipeline. Do not call directly: use scripts/l4.sh or scripts/a100.sh, which set
#   TIER, MODEL (clerk), RECEIVER (training receiver), TEACHER (SFT data), EVAL_RECEIVERS,
#   SFT_LIMIT, SFT_K, SFT_GEN_BATCH (SFT data), RECEIVER_BATCH, EVAL_BATCH
#
#   bash scripts/l4.sh calib                 # 10 GRPO steps on the demo set: measures seconds/step
#   bash scripts/l4.sh                       # the main experiment, stage by stage (see STAGES)
#   bash scripts/l4.sh grpo                  # one stage; RL stages run every seed
#   bash scripts/l4.sh ablate                # 1-seed ablations (not part of "all")
#   bash scripts/l4.sh grpo scale_rewards=false out_dir=runs/l4-drgrpo   # extra overrides
#   SEEDS="0 1 2 3 4" GPUS="0 1" bash scripts/l4.sh ppo
#
# Every stage skips work that is already on disk (a finished run has <run>/final/adapter.pt),
# so after a crash or disconnect you simply run the same command again.
#
# RL stages spread the seeds over the visible GPUs (one process per GPU; with fewer GPUs than
# seeds, each GPU runs its share one after another). Logs go to logs/<run>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
# fewer "out of memory" errors from fragmentation when batch shapes vary (generation, eval)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
EVAL_BATCH=${EVAL_BATCH:-64}
: "${TIER:?run scripts/l4.sh or scripts/a100.sh}"
PY=${PYTHON:-python}
STAGE=${1:-all}; shift || true
EXTRA=("$@")
SEEDS=(${SEEDS:-0 1 2})
if [[ -n "${GPUS:-}" ]]; then GPU_LIST=($GPUS)
elif command -v nvidia-smi >/dev/null; then GPU_LIST=($(nvidia-smi --query-gpu=index --format=csv,noheader))
else GPU_LIST=(0); fi
CONF=configs/$TIER
DATA=data/squad-$TIER
TEST_LIMIT=${TEST_LIMIT:-300}          # step 0 and the final eval use the SAME test passages
STAGES="data step0 sftdata sft grpo dpo ppo eval export"
run() { [[ "$STAGE" == "$1" || ( "$STAGE" == all && " $STAGES " == *" $1 "* ) ]]; }
done_run() { [[ -f "$1/final/adapter.pt" ]]; }
say() { echo "[$TIER] $*"; }
mkdir -p logs results/eval

# run one training job on one GPU; with a single GPU the log is also echoed to the notebook
train_one() {  # GPU ALGO OUT_DIR [overrides...]
  local gpu=$1 algo=$2 out=$3; shift 3
  if done_run "$out"; then say "skip $out (finished)"; return; fi
  say "$algo -> $out on GPU $gpu"
  local cmd=(env CUDA_VISIBLE_DEVICES="$gpu" $PY scripts/train.py "$algo" --config "$CONF/$algo.json"
             ${EXTRA[@]+"${EXTRA[@]}"} "$@" out_dir="$out")
  if (( ${#GPU_LIST[@]} == 1 )); then "${cmd[@]}" 2>&1 | tee -a "logs/$(basename "$out").log"
  else "${cmd[@]}" >> "logs/$(basename "$out").log" 2>&1; fi
}

# seeds of one algorithm, spread over the GPUs
sweep() {
  local algo=$1 base="runs/$TIER-$1" n=${#GPU_LIST[@]} kv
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
  gpu0 $PY scripts/train.py grpo --config $CONF/grpo.json init_adapter= \
    train_path=data/demo/passages.jsonl eval_path=data/demo/passages.jsonl \
    steps=10 eval_every=1000 eval_size=10 probe_size=1 save_every=1000 out_dir=runs/calib \
    ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee logs/calib.log
  $PY - <<'EOF'
import json
cfg = json.load(open("runs/calib/config.json"))
rows = [json.loads(l) for l in open("runs/calib/metrics.jsonl") if '"sec"' in l]
secs = [r["sec"] for r in rows[1:]] or [r["sec"] for r in rows]     # drop the warm-up step
s = sum(secs) / len(secs)
n = cfg["batch_prompts"] * cfg["group_size"]
print(f"[calib] {cfg['model']} + {cfg['receiver']}: {s:.1f} s per GRPO step ({n} rollouts + receiver + "
      f"update); over-budget rate {sum(r['over_budget'] for r in rows) / len(rows):.0%}")
print(f"[calib] 400 GRPO steps ~ {400 * s / 3600:.1f} h per seed (before periodic evals)")
try:
    import torch
    if torch.cuda.is_available():
        print(f"[calib] GPU: {torch.cuda.get_device_name(0)}")
except Exception:
    pass
EOF
  exit 0
fi

# ---- main experiment
if run data; then
  if [[ -f $DATA/test.jsonl ]]; then say "skip data ($DATA exists)"
  else gpu0 $PY scripts/prepare_data.py --train 4000 --test 300 --out $DATA --closed-book $RECEIVER \
         --receiver-batch $RECEIVER_BATCH; fi
fi
# step 0: is there a gap for RL to close? (no training; the base model with prompts, and an oracle)
if run step0; then
  if [[ -f results/eval/$TIER-step0.json ]]; then say "skip step0"
  else gpu0 $PY scripts/evaluate.py --model $MODEL --methods full,truncate,prompt,caveman,bestof:8 \
         --receivers $RECEIVER --data $DATA/test.jsonl --limit $TEST_LIMIT --name $TIER-step0 \
         --batch-size $EVAL_BATCH --receiver-batch $EVAL_BATCH; fi
fi
# SFT data by rejection sampling: a bigger teacher writes, the training receiver scores
if run sftdata; then
  if [[ -f data/sft/$TIER.jsonl ]]; then say "skip sftdata"
  else gpu0 $PY scripts/make_sft_data.py --model $MODEL --teacher $TEACHER --receiver $RECEIVER \
         --data $DATA/train.jsonl --limit $SFT_LIMIT --k $SFT_K --gen-batch $SFT_GEN_BATCH --receiver-batch $RECEIVER_BATCH \
         --out data/sft/$TIER.jsonl 2>&1 | tee -a logs/$TIER-sftdata.log; fi
fi
run sft  && train_one "${GPU_LIST[0]}" sft runs/$TIER-sft
run grpo && sweep grpo
run dpo  && sweep dpo
run ppo  && sweep ppo

# every adapter, every seed, scored by the training receiver and the transfer receivers.
# Telegrams are written once per adapter and reused for every receiver.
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
  gpu0 $PY scripts/evaluate.py --model $MODEL --receivers $EVAL_RECEIVERS --methods "$methods" \
    --data $DATA/test.jsonl --limit $TEST_LIMIT --name "$name" --batch-size $EVAL_BATCH --receiver-batch $EVAL_BATCH
}
if run eval; then
  runs=(runs/$TIER-sft)
  for a in grpo dpo ppo; do for s in "${SEEDS[@]}"; do runs+=("runs/$TIER-$a-s$s"); done; done
  evaluate_runs $TIER-final "${runs[@]}"
fi

# ---- 1-seed ablations (not part of "all"): each changes one thing from the GRPO run
if [[ "$STAGE" == ablate ]]; then
  train_one "${GPU_LIST[0]}" grpo runs/$TIER-ablate-nosft seed=0 init_adapter=
  train_one "${GPU_LIST[0]}" grpo runs/$TIER-ablate-drgrpo seed=0 scale_rewards=false
  train_one "${GPU_LIST[0]}" grpo runs/$TIER-ablate-glueguard seed=0 glue_guard=true
  train_one "${GPU_LIST[0]}" grpo runs/$TIER-ablate-softgate seed=0 gate=soft
  evaluate_runs $TIER-ablate runs/$TIER-ablate-nosft runs/$TIER-ablate-drgrpo \
    runs/$TIER-ablate-glueguard runs/$TIER-ablate-softgate
fi

run export && $PY scripts/export_web.py
true  # a skipped last stage must not make the script exit 1
