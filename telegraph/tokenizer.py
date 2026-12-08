"""Tokenizers.

``HFTokenizer`` wraps the Rust ``tokenizers`` library reading Qwen's
tokenizer.json. ``ByteTokenizer`` is a 256-byte vocabulary with a few special
tokens: it lets the whole pipeline (and the test-suite) run offline on a tiny
random model.
"""

from __future__ import annotations

import re
from pathlib import Path


class ByteTokenizer:
    SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

    def __init__(self) -> None:
        self.special_ids = {s: 256 + i for i, s in enumerate(self.SPECIALS)}
        self.vocab_size = 256 + len(self.SPECIALS)
        self.pad_id = self.special_ids["<|endoftext|>"]
        self.eos_ids = [self.special_ids["<|im_end|>"], self.special_ids["<|endoftext|>"]]
        self.end_of_turn = self.special_ids["<|im_end|>"]
        self._split = re.compile("(" + "|".join(re.escape(s) for s in self.SPECIALS) + ")")

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._split.split(text):
            if piece in self.special_ids:
                ids.append(self.special_ids[piece])
            elif piece:
                ids.extend(piece.encode("utf-8"))
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        inv = {v: k for k, v in self.special_ids.items()}
        for i in ids:
            if i < 256:
                out.append(i)
            elif not skip_special and i in inv:
                out.extend(inv[i].encode())
        return out.decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, model_dir: str | Path) -> None:
        from tokenizers import Tokenizer

        self.tk = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.vocab_size = self.tk.get_vocab_size()
        eot = self.tk.token_to_id("<|endoftext|>")
        im_end = self.tk.token_to_id("<|im_end|>")
        if eot is None or im_end is None:
            raise ValueError("expected a Qwen-style tokenizer with <|im_end|> and <|endoftext|>")
        self.pad_id = eot
        self.eos_ids = [im_end, eot]
        self.end_of_turn = im_end

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tk.decode(ids, skip_special_tokens=skip_special)


def strip_eos(ids: list[int], eos_ids: list[int]) -> list[int]:
    for i, t in enumerate(ids):
        if t in eos_ids:
            return ids[:i]
    return ids
