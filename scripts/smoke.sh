#!/usr/bin/env bash
# End-to-end pipeline on a tiny random model, CPU only, about one minute.
# Proves every stage runs; the numbers are meaningless (random weights).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
$PY scripts/train.py sft  --config configs/smoke/sft.json
$PY scripts/train.py grpo --config configs/smoke/grpo.json
$PY scripts/train.py dpo  --config configs/smoke/dpo.json
$PY scripts/train.py ppo  --config configs/smoke/ppo.json
# real baselines on the demo set with the lexical receiver (deterministic, offline)
$PY scripts/evaluate.py --methods full,truncate,reference --receivers lexical --name demo-baselines
$PY scripts/evaluate.py --model tiny --chat-style plain --device cpu --dtype float32 \
    --methods adapter:runs/smoke-grpo/final --receivers lexical --name smoke-policy --max-new-tokens 24
$PY scripts/export_web.py
echo "smoke OK"
