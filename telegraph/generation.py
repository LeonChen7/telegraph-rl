"""Batched sampling with a KV cache.

Prompts are LEFT-padded so that every row's next token lands in the same
column; the attention mask hides the padding and position ids restart at 0
on each row's first real token.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import KVCache, Qwen3ForCausalLM


@dataclass
class GenConfig:
    max_new_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0


# region: top-p
def sample_from_logits(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """(B, V) logits -> (B,) token ids.

    temperature: divide logits; < 1 sharpens, > 1 flattens; 0 = greedy.
    top_p: keep the smallest set of tokens whose probability mass reaches p,
           renormalise, sample. Cuts the long tail of junk tokens.
    """
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, idx = probs.sort(dim=-1, descending=True)
        cum = sorted_p.cumsum(-1)
        # drop a token if the mass *before* it already reaches top_p
        # (so the most likely token is always kept)
        sorted_p[(cum - sorted_p) >= top_p] = 0.0
        probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)
        probs = probs / probs.sum(-1, keepdim=True)
    if generator is not None and generator.device.type != probs.device.type:
        # e.g. Apple MPS tensors with a CPU generator: sample where the generator lives.
        # Compare device *types*: a generator made with device="cuda" reports "cuda" while
        # the tensors report "cuda:0", and that is the same device.
        return torch.multinomial(probs.to(generator.device), 1, generator=generator).squeeze(-1).to(probs.device)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
# endregion


def left_pad(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        if s:
            ids[i, width - len(s):] = torch.tensor(s, device=device)
            mask[i, width - len(s):] = 1
    return ids, mask


# region: generate
@torch.no_grad()
def generate(model: Qwen3ForCausalLM, prompts: list[list[int]], gen: GenConfig,
             eos_ids: list[int], pad_id: int,
             generator: torch.Generator | None = None) -> list[list[int]]:
    """Sample a completion for every prompt. Returned completions include the
    stop token when one was produced (the policy must learn to stop)."""
    device = model.device
    ids, mask = left_pad(prompts, pad_id, device)
    b = ids.shape[0]
    cache = KVCache(model.config, b, ids.shape[1] + gen.max_new_tokens, device, model.dtype)
    # prefill: the whole prompt in one forward pass fills the cache
    logits = model(ids, attention_mask=mask, cache=cache, logits_to_keep=1).logits[:, -1]
    eos = torch.tensor(eos_ids, device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    out = []
    for _ in range(gen.max_new_tokens):
        nxt = sample_from_logits(logits, gen.temperature, gen.top_p, generator)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
        out.append(nxt)
        finished |= (nxt[:, None] == eos[None]).any(-1)
        if finished.all():
            break
        # decode: one new token per row; its key/value join the cache
        mask = torch.cat([mask, torch.ones(b, 1, dtype=mask.dtype, device=device)], dim=1)
        logits = model(nxt[:, None], attention_mask=mask, cache=cache, logits_to_keep=1).logits[:, -1]
    tokens = torch.stack(out, dim=1).tolist() if out else [[] for _ in range(b)]
    completions = []
    for row in tokens:
        kept = []
        for t in row:
            kept.append(t)
            if t in eos_ids:
                break
        completions.append(kept)
    return completions
# endregion


def generate_text(model, tokenizer, prompts: list[str], gen: GenConfig,
                  generator: torch.Generator | None = None, batch_size: int = 64,
                  return_finished: bool = False):
    """Texts, and with return_finished also whether each one ended with a stop token."""
    from .tokenizer import strip_eos

    texts: list[str] = []
    finished: list[bool] = []
    for i in range(0, len(prompts), batch_size):
        chunk = [tokenizer.encode(p) for p in prompts[i:i + batch_size]]
        comps = generate(model, chunk, gen, tokenizer.eos_ids, tokenizer.pad_id, generator)
        texts += [tokenizer.decode(strip_eos(c, tokenizer.eos_ids)).strip() for c in comps]
        finished += [is_finished(c, tokenizer.eos_ids) for c in comps]
    return (texts, finished) if return_finished else texts


def is_finished(completion: list[int], eos_ids) -> bool:
    return bool(completion) and completion[-1] in eos_ids
