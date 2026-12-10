#!/usr/bin/env bash
# Main GPU tier: one NVIDIA L4 (24 GB, bf16), e.g. on Google Colab.
# Clerk = Qwen3-0.6B + LoRA, training receiver = frozen Qwen3-1.7B, SFT teacher = Qwen3-4B.
# Receiver transfer scores the same telegrams with a weaker (the clerk's own base) and a
# stronger (Qwen3-4B) reader. Stages and options: see scripts/_pipeline.sh.
#
#   bash scripts/l4.sh calib      # seconds per GRPO step
#   bash scripts/l4.sh            # the main experiment
#   bash scripts/l4.sh ablate     # 1-seed ablations
export TIER=l4
export MODEL=Qwen/Qwen3-0.6B
export RECEIVER=local:Qwen/Qwen3-1.7B
export TEACHER=local:Qwen/Qwen3-4B
export EVAL_RECEIVERS="$RECEIVER,self,local:Qwen/Qwen3-4B"
export RECEIVER_BATCH=${RECEIVER_BATCH:-128}
export SFT_LIMIT=1000 SFT_K=6          # 1000 passages x 3 budgets x 6 samples from the 4B teacher
export SFT_GEN_BATCH=64                 # the 4B teacher + 1.7B receiver leave less room on 24 GB
export EVAL_BATCH=32                    # step 0 / final eval: smaller generate() calls on 24 GB
exec bash "$(dirname "$0")/_pipeline.sh" "$@"
