# telegraph-rl: Teach a small LLM to write telegrams

A small LLM squeezes a passage into a telegram of at most N words; a second model answers questions from the telegram alone. (Reward = word-budget gate × answer F1. Implemented with SFT, GRPO, DPO and PPO)
```text
passage + budget N ──► clerk (Qwen3 + LoRA) ──► telegram ──► over budget, or cut off? ──yes──► reward 0
                                                                   │ no
                                                                   ▼
                                    receiver answers 5 questions from the telegram ──► reward = mean F1
```

> **Write-up:** [*Paid by the Word*](https://leonchen7.github.io/blogs/paid-by-the-word) (interactive figures, failure cases, ablations).
>
> **Inspiration:** Kevin Wu's [“Qwen, Minus the E”](https://kevin-wu.ca/blog/qwn/), which taught Qwen3-1.7B to answer without the letter *e*. There, quality still needed an LLM judge; here both halves of the reward are checkable by a program.

**What's different**

- **Verifiable reward, no reward model:** a word count plus receiver F1. A telegram that never stops by itself (cut off at the 96-token limit) scores 0, so the limit cannot do the clerk's job.
- **Fair comparison:** same SFT start, same receiver-call budget, several seeds.
- **Reward hacking, checked for:** glued words like `ArmstrongAldrinLandedEagle` count as one word to the regex. `glue_guard` zeroes them, but RL never made a habit of gluing: the reader still has to understand the word, so glue earns nothing (see Ablations).

## Results (`l4` tier)

Qwen3-0.6B clerk, frozen Qwen3-1.7B receiver. 300 held-out SQuAD passages (1,236 questions) × budgets of 12 / 20 / 30 words, greedy decoding; trained methods are mean ± std over 3 seeds. A telegram over budget or cut off scores 0.

| method | reward @12 | @20 | @30 | mean | over budget | words used (12 / 20 / 30) |
|---|---|---|---|---|---|---|
| prompt the base model | 0.019 | 0.037 | 0.060 | 0.039 | 85% | 35 / 39 / 45 |
| best-of-8 (base model, picked with the reward) | 0.066 | 0.156 | 0.252 | 0.158 | 51% | 28 / 28 / 30 |
| truncate to N words | 0.132 | 0.213 | 0.271 | 0.205 | 0% | 12 / 20 / 30 |
| SFT | 0.079 | 0.141 | 0.213 | 0.144 | 53% | 17 / 22 / 29 |
| SFT → **GRPO** | **0.225 ± 0.008** | **0.276 ± 0.004** | **0.337 ± 0.009** | **0.279** | 12% | 10 / 16 / 23 |
| SFT → DPO | 0.169 ± 0.002 | 0.217 ± 0.005 | 0.258 ± 0.003 | 0.215 | 3% | 7 / 10 / 15 |
| SFT → PPO | 0.091 ± 0.001 | 0.154 ± 0.005 | 0.233 ± 0.010 | 0.159 | 47% | 16 / 21 / 27 |

- **GRPO is the only method that beats truncation at every budget:** +70% at 12 words, +36% on average. One greedy telegram also beats the base model's best of 8 picked with the reward itself. Seeds agree within ±0.01.
- **What it learned is to stop:** over-budget falls from 53% (SFT) to 12% and it keeps a margin (about 80% of the budget used), while the F1 of telegrams that pass stays at SFT's level.
- **DPO learned "shorter is safer":** almost never over budget, but it uses half the budget and ends up level with truncation. Offline pairs mostly reward passing the gate, not packing in information.
- **PPO barely moved from SFT** in the same 250 steps. A critic learned from scratch on one end-of-telegram reward is the likely bottleneck; it was not tuned further.
- **Not tied to its reader:** the same telegrams read by a stronger Qwen3-4B keep the ranking (GRPO 0.297 vs truncation 0.232). With the clerk's own 0.6B base model as reader every method scores low (GRPO 0.107, truncation 0.096).

### Ablations

One change from SFT → GRPO each, seed 0, 250 steps. Scored exactly like the table above: same 300 passages, hard gate, 1.7B reader (last column: the 4B reader).

| run | reward @12 | @20 | @30 | mean | over budget | words @30 | mean, 4B reader |
|---|---|---|---|---|---|---|---|
| SFT → GRPO (3 seeds, from above) | 0.225 ± 0.008 | 0.276 ± 0.004 | 0.337 ± 0.009 | 0.279 | 12% | 23 | 0.297 |
| GRPO from the base model (no SFT) | 0.201 | 0.251 | 0.316 | 0.256 | 12% | 21 | 0.269 |
| advantages not divided by group std (Dr. GRPO style) | 0.129 | 0.197 | 0.267 | 0.198 | 30% | 25 | 0.210 |
| `glue_guard=true` | 0.211 | 0.284 | 0.333 | 0.276 | 13% | 24 | 0.295 |
| soft gate (`gate=soft`: over budget pays F1 − extra/N) | 0.207 | 0.256 | 0.302 | 0.255 | 19% | 26 | 0.277 |

- **No SFT:** GRPO learns the length by itself (eval over-budget 84% → 31% in the first 50 steps) and ends with the same over-budget rate, but 0.02–0.03 lower at every budget: F1 is lower everywhere. SFT's contribution is what goes into the telegram, not how long it is.
- **Dr. GRPO here is a step-size change, not a verdict:** rewards are in [0, 1] and the median group std is 0.12, so ÷std was an ~8× multiplier on the advantages. Without it the pre-clip grad norm is 0.13 vs GRPO's 1.16, the KL term keeps its weight, and the policy stays close to SFT (30% over budget). A fair test needs about 8× the learning rate. Only the std half of Dr. GRPO was tested; length normalization was not changed.
- **`glue_guard` changes nothing measurable:** it fired on 208 of 32,000 training telegrams (0.65%), mostly real long words like *transubstantiation*. Glued words appeared, but each only once; the reader can't read them, so they don't pay.
- **Soft gate: about one word of the four-word margin was fear.** One extra word costs 1/N, so 0.083 at N = 12 and 0.033 at N = 30, and the clerk spends accordingly. The median unused margin goes 3 → 3 words at 12, 5 → 3 at 20, 6–8 → 4 at 30 (4 → 3 pooled). It writes the most informative telegrams at 30 words (F1 0.403 vs GRPO 0.376–0.393), but 24% of them cross the line, so it loses under the hard gate. Its graded penalty also ranks groups where every sample is over budget: in the first 10 steps, groups with no signal drop from about 20% to 1%.
- **Open loophole:** `count_words` treats a run of Chinese characters as one word, and 0.6% of sampled training telegrams drift into Chinese. The rate is flat over training and it almost never shows up in greedy evals (5 of ~14,000 telegrams), so nothing has learned to exploit it yet.

The `a100` scale-up is next.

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
