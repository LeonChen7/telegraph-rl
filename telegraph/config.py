"""All knobs in one place. Every field can be overridden with key=value on the CLI."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class CommonConfig:
    # ---- model ---------------------------------------------------------
    model: str = "tiny"              # "tiny" | HF repo id | local directory
    chat_style: str = "qwen3"        # qwen3 (empty <think> block) | qwen2 | plain
    dtype: str = "auto"
    device: str = "auto"
    seed: int = 0
    # ---- data ----------------------------------------------------------
    train_path: str = "data/demo/passages.jsonl"
    eval_path: str = "data/demo/passages.jsonl"
    budgets: list[int] = field(default_factory=lambda: [12, 20, 30])
    # ---- receiver (who reads the telegram) ------------------------------
    receiver: str = "lexical"        # lexical | local:<repo-or-dir> | openai:<model>@<base_url>
    receiver_max_new_tokens: int = 16
    receiver_batch: int = 64
    # ---- reward --------------------------------------------------------
    gate: str = "hard"               # hard: over budget -> 0 ; soft: linear penalty
    soft_penalty: float = 1.0
    glue_guard: bool = False         # count glued words as several (patches a known hack)
    max_word_chars: int = 16
    # ---- LoRA ----------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(default_factory=lambda: list(DEFAULT_TARGETS))
    init_adapter: str = ""           # adapter merged into the base before training (e.g. SFT)
    # ---- optimisation --------------------------------------------------
    lr: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    steps: int = 200
    batch_prompts: int = 8           # prompts per optimiser step
    micro_batch: int = 8             # sequences per forward/backward
    # ---- generation ----------------------------------------------------
    max_new_tokens: int = 96             # same limit as scripts/evaluate.py: train = test
    temperature: float = 1.0
    top_p: float = 1.0
    gen_batch: int = 64              # sequences per generate() call during rollouts
    # ---- logging -------------------------------------------------------
    out_dir: str = "runs/debug"
    log_every: int = 1
    eval_every: int = 25
    eval_size: int = 32
    probe_size: int = 4              # passages whose telegrams we record over training
    save_every: int = 100
    ckpt_every: int = 25             # full training state -> <out_dir>/ckpt/ (0 = off)
    log_rollouts: bool = True        # every sampled telegram -> <out_dir>/rollouts.jsonl.gz


@dataclass
class SFTConfig(CommonConfig):
    sft_path: str = "data/demo/sft.jsonl"
    epochs: int = 3
    lr: float = 2e-4


@dataclass
class GRPOConfig(CommonConfig):
    group_size: int = 8
    inner_epochs: int = 1
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    scale_rewards: bool = True       # divide by group std (False = Dr.GRPO style)
    loss_agg: str = "token-mean"     # token-mean | seq-mean | constant


@dataclass
class DPOConfig(CommonConfig):
    pairs_path: str = ""             # built on the fly if missing
    pair_prompts: int = 64           # prompts used to build preference pairs
    samples_per_prompt: int = 8
    min_margin: float = 0.2
    beta: float = 0.1
    epochs: int = 1
    lr: float = 5e-6


@dataclass
class PPOConfig(CommonConfig):
    samples_per_prompt: int = 4
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    value_clip: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    kl_coef: float = 0.05
    value_lr: float = 1e-4
