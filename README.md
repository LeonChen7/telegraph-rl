# STOP. Teaching a small LLM to write telegrams

A small LLM squeezes a passage into a telegram of at most N words; a second model answers questions from the telegram alone. Reward = word-budget gate × answer F1. SFT, GRPO, DPO and PPO are written from scratch and compared head to head.

```text
passage + budget N ──► clerk (Qwen3 + LoRA) ──► telegram ──► over budget? ──yes──► reward 0
                                                                   │ no
                                                                   ▼
                                    receiver answers 5 questions from the telegram ──► reward = mean F1
```

> [!NOTE]
> **Inspiration:** Kevin Wu's [“Qwen, Minus the E”](https://kevin-wu.ca/blog/qwn/), which taught Qwen3-1.7B to answer without the letter *e*. There, quality still needed an LLM judge; here both halves of the reward are checkable by a program.

**What's different**

- **Verifiable reward, no reward model:** a word count plus receiver F1.
- **From scratch:** Qwen3, LoRA, sampling and four trainers in plain PyTorch, matched to HF logits within 1e-4.
- **Fair comparison:** same SFT start, same receiver-call budget, several seeds.
- **Reward hacking on purpose:** glued words like `ArmstrongAldrinLandedEagle` count as one word; the logs show how RL finds it and how `glue_guard` stops it.

## Hardware tiers

Same code everywhere; only the config changes.

| tier | hardware | clerk → receiver | for | run |
|---|---|---|---|---|
| **smoke** | any CPU | 0.2M random model → keyword matcher | pipeline check, ~30 s | `bash scripts/smoke.sh` |
| **mac** | Apple silicon MacBook | Qwen3-0.6B → itself with LoRA off (no extra memory) | real training on a laptop | `bash scripts/mac.sh` |
| **a100** | NVIDIA A100, bf16 | Qwen3-1.7B → frozen Qwen3-4B | final numbers, 3 seeds over the GPUs | `bash scripts/a100.sh` |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                 # fully offline: HF parity, KV cache, LoRA, all four trainers
bash scripts/smoke.sh            # tiny random model through SFT → GRPO → DPO → PPO → eval

# on a Mac, stage by stage
bash scripts/mac.sh data         # SQuAD + closed-book filter
bash scripts/mac.sh step0        # inference only: truncate / prompt / caveman / oracle best-of-8
bash scripts/mac.sh sftdata      # rejection-sampled distillation (teacher = the model itself)
bash scripts/mac.sh sft
bash scripts/mac.sh grpo         # also: dpo, ppo
bash scripts/mac.sh eval
```

**A100:** the default CUDA build of PyTorch works. Training runs in bf16 (no loss scaling) with TF32 for the remaining fp32 matmuls; the configs fit a 40 GB card. `bash scripts/a100.sh` runs the main experiment stage by stage (data → step 0 → SFT data → SFT → GRPO/DPO/PPO → eval → export). Every stage skips work that is already finished, so after a crash or disconnect you rerun the same command.

```bash
bash scripts/a100.sh calib                                        # 10 GRPO steps: seconds per step, to budget the run
bash scripts/a100.sh grpo                                         # seeds 0 1 2, spread over the visible GPUs
SEEDS="0 1 2 3 4" GPUS="0 1" bash scripts/a100.sh ppo            # pick seeds and GPUs
bash scripts/a100.sh ablate                                       # 1-seed ablations: no SFT, Dr. GRPO, glue_guard, soft gate
```

On Google Colab, [`notebooks/colab_a100.ipynb`](notebooks/colab_a100.ipynb) runs the same stages one cell at a time and keeps data, runs and results in Google Drive.

Any config value can be overridden on the command line:

```bash
python scripts/train.py grpo --config configs/mac/grpo.json scale_rewards=false out_dir=runs/mac-drgrpo
```

## Layout

```text
telegraph/
  metrics.py        count_words, token F1, telegraphese stats
  data.py           SQuAD grouped by passage, filters
  model.py          Qwen3: RMSNorm, RoPE, GQA, q/k norm, SwiGLU, KV cache, official-weight loading
  lora.py           LoRA, disable_lora (reference model), base_only (receiver), stacked adapters
  generation.py     left-padded batched sampling, temperature, top-p
  receiver.py       lexical / self / local / openai receivers, closed-book filter
  reward.py         hard gate × mean F1, glue_guard
  losses.py         SFT, GRPO advantages, clipping, KL k1/k2/k3, loss aggregation, DPO, GAE, value loss
  rollout.py        shared by all trainers: sample + score, collate, completion log-probs
  trainers/         sft.py grpo.py dpo.py ppo.py common.py
  evaluate.py       truncate / prompting / oracle best-of-N / LLMLingua-2 baselines, eval loop
scripts/            prepare_data, make_sft_data, train, evaluate, smoke.sh, mac.sh, a100.sh
notebooks/          colab_a100.ipynb: the A100 run on Google Colab
configs/            smoke/ mac/ a100/
data/demo/          10 fictional passages × 5 questions, with hand-written 12/20/30-word reference telegrams
tests/              unit tests and end-to-end trainer tests
```

## Experiments

Results are filled in only from real runs.

1. **Step 0:** over-budget rate and F1 of `prompt` / `caveman`. If prompting already holds the budget, there is no case for RL.
2. **Main table:** SFT, SFT+GRPO, SFT+DPO, SFT+PPO and GRPO without SFT, 3 seeds each, same SFT start, same receiver-call budget.
3. **Ablations:** `scale_rewards=false` (Dr. GRPO), `loss_agg=seq-mean|constant`, `glue_guard=true`, `gate=soft`.
4. **Receiver transfer:** score the same telegrams with 2–3 different receivers.
5. **Reward-hacking log:** each hack observed, the curve that revealed it, and the fix.

Numbers so far (demo set, `lexical` receiver): truncation reaches F1 0.12 / 0.21 / 0.40 at 12 / 20 / 30 words; the hand-written reference telegrams reach 0.83 / 0.97 / 0.98.

## References

Cmprsr (EPFL), LLMLingua-2, TACO-RL, DeepSeekMath (GRPO), Dr. GRPO, DAPO, DPO, PPO / GAE, and Sebastian Raschka's *Build a Reasoning Model (From Scratch)*.
