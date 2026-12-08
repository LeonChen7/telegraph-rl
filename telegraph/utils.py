"""Small shared helpers: seeding, device/dtype choice, config loading, jsonl."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
import typing
from pathlib import Path
from typing import Any, Iterable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        # Ampere+ (A100): run the remaining fp32 matmuls (LoRA adapters, value head) in TF32.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """bf16 where the GPU supports it (A100 and other Ampere+), fp16 on older GPUs, fp32 elsewhere."""
    if name != "auto":
        return {"float32": torch.float32, "fp32": torch.float32,
                "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                "float16": torch.float16, "fp16": torch.float16}[name]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# ---------------------------------------------------------------- configs
def _coerce(value: str, tp: Any) -> Any:
    origin = typing.get_origin(tp)
    if tp is bool:
        return value.lower() in ("1", "true", "yes", "y")
    if tp in (int, float, str):
        return tp(value)
    if origin in (list, tuple):
        (inner,) = typing.get_args(tp)[:1] or (str,)
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [inner(v) for v in parsed]
        except json.JSONDecodeError:
            pass
        return [inner(v) for v in value.split(",") if v != ""]
    return value


def load_config(cls: type, path: str | None = None, overrides: Iterable[str] = ()):
    """Dataclass config from an optional JSON file plus ``key=value`` overrides."""
    data: dict[str, Any] = {}
    if path:
        with open(path) as f:
            data.update(json.load(f))
    hints = typing.get_type_hints(cls)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        if key not in hints:
            raise KeyError(f"unknown config key {key!r} for {cls.__name__}")
        data[key] = _coerce(raw, hints[key])
    unknown = set(data) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)} for {cls.__name__}")
    return cls(**data)


def save_config(cfg: Any, out_dir: str | Path) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "config.json", "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)


# ------------------------------------------------------------------ jsonl
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class JsonlLogger:
    """Append-only metrics log; one json object per line, plus a console echo."""

    def __init__(self, path: str | Path, echo: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self.t0 = time.time()

    def log(self, row: dict) -> None:
        row = {"time": round(time.time() - self.t0, 2), **row}
        with open(self.path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.echo:
            shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
            print(" ".join(f"{k}={v}" for k, v in shown.items()), flush=True)


def env_flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes")
