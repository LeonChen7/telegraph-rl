import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from telegraph.model import build_model  # noqa: E402


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model, tok = build_model("tiny", torch.device("cpu"), torch.float32, seed=0)
    return model, tok


@pytest.fixture(autouse=True)
def _chdir(monkeypatch):
    monkeypatch.chdir(ROOT)
