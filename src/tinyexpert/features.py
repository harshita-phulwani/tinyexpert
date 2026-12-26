"""Hashed word and character features. No vocabulary file to ship."""
from __future__ import annotations

import re
import zlib

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    words = _WORD.findall(text.lower())
    out = ["w" + w for w in words] + [f"b{a} {b}" for a, b in zip(words, words[1:])]
    for w in words:
        padded = f"<{w}>"
        out += ["c" + padded[i:i + n] for n in (3, 4) for i in range(len(padded) - n + 1)]
    return out or ["empty"]


def encode(texts: list[str], buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (ids, starts): text i owns ids[starts[i]:starts[i + 1]]."""
    ids, starts = [], []
    for text in texts:
        starts.append(len(ids))
        ids += [zlib.crc32(t.encode()) % buckets for t in tokens(text)]
    return np.array(ids, dtype=np.int64), np.array(starts, dtype=np.int64)
