#!/usr/bin/env bash
# Scale-up tier: NVIDIA A100 (40 GB is enough; bf16). Same experiment with a bigger pair:
# clerk = Qwen3-1.7B + LoRA, training receiver = frozen Qwen3-4B (also the SFT teacher).
# Stages and options: see scripts/_pipeline.sh.
#
#   bash scripts/a100.sh calib
#   bash scripts/a100.sh
export TIER=a100
export MODEL=Qwen/Qwen3-1.7B
export RECEIVER=local:Qwen/Qwen3-4B
export TEACHER=$RECEIVER
export EVAL_RECEIVERS="$RECEIVER,self"
export RECEIVER_BATCH=${RECEIVER_BATCH:-128}
export SFT_LIMIT=2000 SFT_K=8
export SFT_GEN_BATCH=128
exec bash "$(dirname "$0")/_pipeline.sh" "$@"
