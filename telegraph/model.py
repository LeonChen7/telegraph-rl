"""Qwen3 written from scratch in plain PyTorch.

Module names mirror Hugging Face's ``Qwen3ForCausalLM`` exactly, so official
safetensors load with no renaming and a parity test against ``transformers``
is a one-liner (see tests/test_model.py).

Pieces: RMSNorm -> RoPE -> grouped-query attention with per-head q/k norm ->
SwiGLU MLP -> pre-norm residual blocks -> tied LM head, plus a KV cache.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    @classmethod
    def from_hf(cls, d: dict) -> "ModelConfig":
        rope = d.get("rope_theta") or (d.get("rope_parameters") or {}).get("rope_theta") or 1e6
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d.get("num_key_value_heads", d["num_attention_heads"]),
            head_dim=d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"],
            rope_theta=float(rope),
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=d.get("tie_word_embeddings", True),
        )

    @classmethod
    def tiny(cls, vocab_size: int = 259) -> "ModelConfig":
        """~0.2M parameters: enough to test every code path on a laptop CPU."""
        return cls(vocab_size=vocab_size, hidden_size=64, intermediate_size=128,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=16, rope_theta=10_000.0)


# region: rmsnorm
class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * w. No mean subtraction, no bias (vs LayerNorm).

    Computed in fp32 and cast back: the sum of squares overflows easily in fp16.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)
# endregion


# region: rope
def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float,
                 dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables for absolute ``positions`` (B, T) -> (B, T, head_dim).

    Pair i of the head dimension rotates with frequency theta^(-2i/d): early
    pairs spin fast (local order), late pairs spin slowly (long range).
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device,
                                             dtype=torch.float32) / head_dim))
    freqs = positions.float()[..., None] * inv_freq          # (B, T, d/2)
    emb = torch.cat([freqs, freqs], dim=-1)                  # (B, T, d)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (B, H, T, d) by position. The dot product q_m . k_n then depends
    only on the offset m - n, which is what makes the encoding *relative*."""
    cos, sin = cos[:, None], sin[:, None]                    # broadcast over heads
    return x * cos + rotate_half(x) * sin
# endregion


# region: kv-cache
class KVCache:
    """Pre-allocated key/value buffers for every layer.

    Decoding token t only needs the new token's q/k/v; the keys and values of
    tokens < t are reused instead of recomputed: O(T) work per step, not O(T^2).
    """

    def __init__(self, cfg: ModelConfig, batch: int, max_len: int,
                 device: torch.device, dtype: torch.dtype):
        shape = (cfg.num_hidden_layers, batch, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        s, t = self.length, k.shape[2]
        self.k[layer, :, :, s:s + t] = k
        self.v[layer, :, :, s:s + t] = v
        return self.k[layer, :, :, :s + t], self.v[layer, :, :, :s + t]

    def advance(self, t: int) -> None:
        self.length += t
# endregion


# region: attention
class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.kv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)
        # Qwen3 novelty: RMSNorm on each head's q and k before RoPE (stabilises logits)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask, cache: KVCache | None, layer: int):
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.h, self.d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.kv, self.d)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv, self.d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        # grouped-query attention: each k/v head is shared by h/kv query heads,
        # shrinking the KV cache by that factor
        rep = self.h // self.kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        # softmax(q k^T / sqrt(d) + mask) v, fused
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, self.h * self.d))
# endregion


# region: swiglu
class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x)). The gate learns *which* features pass."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
# endregion


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask, cache, layer):
        # pre-norm residual: the residual stream itself is never normalised
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


@dataclass
class ModelOutput:
    logits: torch.Tensor | None   # (B, K, V) for the last K positions, or None
    hidden: torch.Tensor          # (B, T, D) final hidden states (after norm)


# region: attention-mask
def build_attention_mask(key_mask: torch.Tensor, q_len: int) -> torch.Tensor:
    """(B, S) padding mask over all keys -> (B, 1, T, S) boolean "may attend".

    Query i sits at absolute position S - T + i. It may see key j if j <= i
    (causal) and j is not padding. A query on a padding slot would see nothing
    and softmax would return NaN, so every query may always see itself.
    """
    s = key_mask.shape[1]
    q_pos = torch.arange(s - q_len, s, device=key_mask.device)[:, None]
    k_pos = torch.arange(s, device=key_mask.device)[None, :]
    allowed = (k_pos <= q_pos)[None] & key_mask[:, None, :].bool()
    allowed = allowed | (k_pos == q_pos)[None]
    return allowed[:, None]
# endregion


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, cache: KVCache | None = None,
                logits_to_keep: int | None = None) -> ModelOutput:
        """
        input_ids      (B, T)   new tokens only when a cache is used
        attention_mask (B, S)   1 = real token, over past + new tokens (S = past + T)
        logits_to_keep None = all positions, k > 0 = last k positions, 0 = skip lm_head
        """
        b, t = input_ids.shape
        past = cache.length if cache is not None else 0
        if attention_mask is None:
            attention_mask = torch.ones(b, past + t, dtype=torch.long, device=input_ids.device)
        if position_ids is None:
            # left padding: a row's first real token gets position 0
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -t:]
        mask = build_attention_mask(attention_mask, t)
        x = self.model.embed_tokens(input_ids)
        cos, sin = rope_cos_sin(position_ids, self.config.head_dim, self.config.rope_theta, x.dtype)
        for i, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, mask, cache, i)
        if cache is not None:
            cache.advance(t)
        hidden = self.model.norm(x)
        if logits_to_keep == 0:
            return ModelOutput(None, hidden)
        h = hidden if logits_to_keep is None else hidden[:, -logits_to_keep:]
        return ModelOutput(self.lm_head(h), hidden)


# ------------------------------------------------------------------ loading
def _download(repo: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])


def load_pretrained(spec: str, device: torch.device, dtype: torch.dtype):
    """Build the model on the meta device, then assign real tensors from safetensors
    (no throw-away random init, no 2x memory peak)."""
    from safetensors.torch import load_file

    path = spec if os.path.isdir(spec) else _download(spec)
    with open(os.path.join(path, "config.json")) as f:
        cfg = ModelConfig.from_hf(json.load(f))
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    state: dict[str, torch.Tensor] = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        state.update({k: v.to(dtype) for k, v in load_file(file, device="cpu").items()})
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
        missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device).eval(), path


def build_model(spec: str, device: torch.device, dtype: torch.dtype, seed: int = 0):
    """Return (model, tokenizer). ``tiny`` = random tiny model + byte tokenizer."""
    from .tokenizer import ByteTokenizer, HFTokenizer

    if spec == "tiny":
        tok = ByteTokenizer()
        gen = torch.random.fork_rng(devices=[])
        with gen:
            torch.manual_seed(seed)
            model = Qwen3ForCausalLM(ModelConfig.tiny(tok.vocab_size))
        return model.to(device=device, dtype=dtype).eval(), tok
    model, path = load_pretrained(spec, device, dtype)
    return model, HFTokenizer(path)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) in seen or (trainable_only and not p.requires_grad):
            continue
        seen.add(id(p))
        total += p.numel()
    return total
