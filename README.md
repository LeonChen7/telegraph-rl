# telegraph-rl: Teach a small LLM to write telegrams

A small LLM squeezes a passage into a telegram of at most N words; a second model answers questions from the telegram alone. (Reward = word-budget gate × answer F1. Implemented with SFT, GRPO, DPO and PPO)
```text
passage + budget N ──► clerk (Qwen3 + LoRA) ──► telegram ──► over budget, or cut off? ──yes──► reward 0
                                                                   │ no
                                                                   ▼
                                    receiver answers 5 questions from the telegram ──► reward = mean F1
```

> **Inspiration:** Kevin Wu's [“Qwen, Minus the E”](https://kevin-wu.ca/blog/qwn/), which taught Qwen3-1.7B to answer without the letter *e*. There, quality still needed an LLM judge; here both halves of the reward are checkable by a program.

**What's different**

- **Verifiable reward, no reward model:** a word count plus receiver F1. A telegram that never stops by itself (cut off at the 96-token limit) scores 0, so the limit cannot do the clerk's job.
- **Fair comparison:** same SFT start, same receiver-call budget, several seeds.
- **Reward hacking on purpose:** glued words like `ArmstrongAldrinLandedEagle` count as one word; the logs show how RL finds it and how `glue_guard` stops it.

## Hardware tiers

A gemini pro student subscription at 8.99$ will give you 200 units at colab, since it is nearly impossible to get an A100 recently, L4 would be just okay with lower setting.

| tier | hardware | clerk → receiver | for | run |
|---|---|---|---|---|
| **mac** | Apple silicon MacBook | Qwen3-0.6B → itself with LoRA off (no extra memory) | real training on a laptop | `bash scripts/mac.sh` |
| **l4** | one NVIDIA L4, 24 GB (e.g. Colab) | Qwen3-0.6B → frozen Qwen3-1.7B | the main results: 3 seeds per algorithm | `bash scripts/l4.sh` |
| **a100** | NVIDIA A100, ≥ 40 GB | Qwen3-1.7B → frozen Qwen3-4B | scale-up: the same experiment with a bigger pair | `bash scripts/a100.sh` |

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

**GPU (`l4` and `a100`):** the default CUDA build of PyTorch works; training runs in bf16 (no loss scaling). Both scripts run the same stages: data → step 0 → SFT data → SFT → GRPO/DPO/PPO → eval → export. Every stage skips work that is already finished, so after a crash or disconnect you rerun the same command.

```bash
bash scripts/l4.sh calib                       # 10 GRPO steps: seconds per step
bash scripts/l4.sh                             # the whole main experiment
bash scripts/l4.sh grpo                        # one stage (seeds 0 1 2)
SEEDS="0 1 2 3 4" GPUS="0 1" bash scripts/l4.sh ppo
bash scripts/l4.sh ablate                      # no SFT, Dr. GRPO, glue_guard, soft gate
```

On the `l4` tier the SFT data comes from a Qwen3-4B teacher, and the final evaluation scores the same telegrams with a weaker reader (the clerk's own base model) and a stronger one (Qwen3-4B) as well as the training receiver.

On Google Colab, [`notebooks/colab.ipynb`](notebooks/colab.ipynb) picks the tier from the GPU it gets, runs the stages one cell at a time, and keeps data, runs and results in Google Drive.

Any config value can be overridden on the command line:

```bash
python scripts/train.py grpo --config configs/mac/grpo.json scale_rewards=false out_dir=runs/mac-drgrpo
```

## What each run saves

Everything needed for case studies stays on disk (on Colab: in Google Drive).

| file | contents |
|---|---|
| `runs/<run>/metrics.jsonl` | one line per step: reward, over-budget rate, KL, clip fraction, timing, receiver calls |
| `runs/<run>/rollouts.jsonl.gz` | **every sampled telegram** (GRPO/PPO): step, group, passage, budget, text, reward, advantage, the receiver's answers and per-question F1 |
| `runs/<run>/evolution.jsonl` | fixed probe passages re-written at every eval: watch telegraphese (and hacks) develop |
| `runs/<run>/eval.jsonl`, `eval_rows.jsonl.gz` | held-out metrics per budget at every eval, and every held-out telegram behind them |
| `runs/<run>/pairs.jsonl` | DPO's chosen/rejected telegrams with their rewards (all samples behind them are in `rollouts.jsonl.gz`) |
| `runs/<run>/step-*/`, `final/` | LoRA adapters (+ PPO value head) |
| `runs/<run>/ckpt/state.pt` | full training state every 25 steps (adapter, optimizer, LR schedule, RNG). Re-running the same command after a disconnect continues from it with the same result as an uninterrupted run; deleted once `final/` is saved |
| `data/sft/<tier>.jsonl`, `<tier>.candidates.jsonl.gz` | the kept SFT demonstrations, and every teacher sample with its score |
| `results/eval/*.json` | final evaluation: every telegram of every method × receiver, with answers (and all best-of-n candidates) |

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
scripts/            prepare_data, make_sft_data, train, evaluate, smoke.sh, mac.sh, l4.sh, a100.sh
notebooks/          colab.ipynb: the GPU run on Google Colab
configs/            smoke/ mac/ l4/ a100/
data/demo/          10 fictional passages × 5 questions, with hand-written 12/20/30-word reference telegrams
tests/              unit tests and end-to-end trainer tests
```

## References

Cmprsr (EPFL), LLMLingua-2, TACO-RL, DeepSeekMath (GRPO), Dr. GRPO, DAPO, DPO, PPO / GAE, and Sebastian Raschka's *Build a Reasoning Model (From Scratch)*.
