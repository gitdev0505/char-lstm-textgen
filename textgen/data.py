from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Vocab:
    char2idx: Dict[str, int]
    idx2char: List[str]

    @property
    def size(self) -> int:
        return len(self.idx2char)

    def encode(self, text: str) -> List[int]:
        return [self.char2idx[c] for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.idx2char[i] for i in ids)


def load_text(path: str | Path, encoding: str = "utf-8") -> str:
    p = Path(path)
    return p.read_text(encoding=encoding)


def build_vocab(text: str) -> Vocab:
    chars = sorted(set(text))
    idx2char = list(chars)
    char2idx = {c: i for i, c in enumerate(idx2char)}
    return Vocab(char2idx=char2idx, idx2char=idx2char)


def save_vocab(vocab: Vocab, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"idx2char": vocab.idx2char}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: str | Path) -> Vocab:
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    idx2char = list(payload["idx2char"])
    char2idx = {c: i for i, c in enumerate(idx2char)}
    return Vocab(char2idx=char2idx, idx2char=idx2char)


def make_training_pairs(
    encoded: List[int], seq_len: int
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Creates input/target sequences.
    Inputs:  [t0..t(seq_len-1)]
    Targets: [t1..t(seq_len)]
    """
    xs: List[List[int]] = []
    ys: List[List[int]] = []
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    if len(encoded) <= seq_len:
        raise ValueError("Text too short for the chosen seq_len")
    for i in range(0, len(encoded) - (seq_len + 1)):
        chunk = encoded[i : i + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return xs, ys

