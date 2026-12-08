"""LoRA from scratch.

W x  ->  W x + (alpha / r) * B A x,   A: (r, in), B: (out, r), r << min(in, out)

B starts at zero, so the wrapped model is *exactly* the base model at step 0.
Turning the adapters off gives the reference model for free -- no second copy
of the weights for the KL term or for DPO.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn


# region: lora-linear
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        # adapters kept in fp32 even if the base runs in bf16/fp16
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   # same as nn.Linear
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True          # trainable adapter on/off
        self.merged = False
        # optional frozen adapter underneath (e.g. the SFT adapter). Kept separate
        # instead of merged so that "base only" stays available as the receiver.
        self.frozen_A: torch.Tensor | None = None
        self.frozen_B: torch.Tensor | None = None
        self.frozen_scaling = 0.0
        self.frozen_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.frozen_A is not None and self.frozen_enabled:
            z = x.to(self.frozen_A.dtype) @ self.frozen_A.T @ self.frozen_B.T
            y = y + (z * self.frozen_scaling).to(y.dtype)
        if self.enabled and not self.merged:
            z = self.dropout(x).to(self.lora_A.dtype) @ self.lora_A.T @ self.lora_B.T
            y = y + (z * self.scaling).to(y.dtype)
        return y

    @torch.no_grad()
    def push_frozen(self, r: int, alpha: float) -> None:
        """Move the current adapter underneath (frozen) and start a fresh one."""
        self.frozen_A = self.lora_A.detach().clone()
        self.frozen_B = self.lora_B.detach().clone()
        self.frozen_scaling = self.scaling
        dev = self.base.weight.device
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, self.base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold BA into W: zero extra latency at inference.
        A frozen adapter underneath (if any) is folded in permanently as well."""
        if self.frozen_A is not None:
            delta = (self.frozen_B @ self.frozen_A) * self.frozen_scaling
            self.base.weight += delta.to(self.base.weight.dtype)
            self.frozen_A = self.frozen_B = None
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False
# endregion


def _parent(model: nn.Module, name: str):
    parent_name, _, child = name.rpartition(".")
    return (model.get_submodule(parent_name) if parent_name else model), child


def apply_lora(model: nn.Module, r: int, alpha: float, dropout: float = 0.0,
               targets: list[str] | tuple[str, ...] = ("q_proj", "v_proj")) -> list[str]:
    """Freeze everything, then wrap every nn.Linear whose name ends with a target."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            parent, child = _parent(model, name)
            setattr(parent, child, LoRALinear(module, r, alpha, dropout))
            wrapped.append(name)
    if not wrapped:
        raise ValueError(f"no Linear layer matched targets {targets}")
    return wrapped


def lora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for m in lora_modules(model) for p in (m.lora_A, m.lora_B)]


# region: disable-lora
@contextmanager
def disable_lora(model: nn.Module):
    """Temporarily become the reference policy (base, or the merged SFT model)."""
    mods = lora_modules(model)
    states = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, s in zip(mods, states):
            m.enabled = s
# endregion


@contextmanager
def base_only(model: nn.Module):
    """Switch off every adapter, frozen ones included: the original base model.
    This is the "self" receiver: the model reads telegrams as its untrained self."""
    mods = lora_modules(model)
    states = [(m.enabled, m.frozen_enabled) for m in mods]
    for m in mods:
        m.enabled, m.frozen_enabled = False, False
    try:
        yield model
    finally:
        for m, (a, b) in zip(mods, states):
            m.enabled, m.frozen_enabled = a, b


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k}


def save_adapter(model: nn.Module, out_dir: str | Path, meta: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), out / "adapter.pt")
    with open(out / "adapter.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_adapter(model: nn.Module, adapter_dir: str | Path) -> dict:
    """Wrap the model as described in adapter.json and load the weights."""
    adapter_dir = Path(adapter_dir)
    with open(adapter_dir / "adapter.json") as f:
        meta = json.load(f)
    apply_lora(model, meta["r"], meta["alpha"], 0.0, meta["targets"])
    state = torch.load(adapter_dir / "adapter.pt", map_location="cpu")
    device = next(model.parameters()).device
    missing, unexpected = model.load_state_dict({k: v.to(device) for k, v in state.items()},
                                                strict=False)
    if unexpected or any("lora_" in k for k in missing):
        raise RuntimeError(f"adapter mismatch: unexpected={unexpected[:3]}")
    return meta


def stack_new_adapter(model: nn.Module, r: int, alpha: float) -> None:
    """Freeze the loaded adapter(s) underneath and add a fresh trainable one."""
    for m in lora_modules(model):
        if m.frozen_A is not None:
            raise RuntimeError("only one frozen adapter level is supported")
        m.push_frozen(r, alpha)


def load_for_inference(model: nn.Module, adapter_dir: str | Path) -> dict:
    """Load an adapter and everything it was trained on top of, all merged."""
    with open(Path(adapter_dir) / "adapter.json") as f:
        meta = json.load(f)
    if meta.get("init_adapter"):
        load_for_inference(model, meta["init_adapter"])
    load_adapter(model, adapter_dir)
    merge_and_unload(model)
    return meta


def merge_and_unload(model: nn.Module) -> nn.Module:
    """Merge every adapter into its base weight and put plain nn.Linear back."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            module.merge()
            parent, child = _parent(model, name)
            setattr(parent, child, module.base)
    return model
