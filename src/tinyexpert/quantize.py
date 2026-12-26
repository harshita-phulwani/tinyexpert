"""Eight-bit weights in a single .npz file, and a small runtime for them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import encode
from .model import Net, softmax

_WEIGHTS = ("emb", "hidden", "out")


def _to_int8(w: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(np.abs(w).max(axis=axis, keepdims=True), 1e-8) / 127
    return np.round(w / scale).astype(np.int8), scale.astype(np.float32)


class TinyModel:
    """Embeddings are unpacked only for the rows a text uses."""

    def __init__(self, labels: list[str], arrays: dict[str, np.ndarray]) -> None:
        self.labels, self.arrays = labels, arrays
        self.buckets = arrays["emb"].shape[0]
        self.hidden, self.out = (arrays[k].astype(np.float32) * arrays[k + "_s"] for k in ("hidden", "out"))

    @property
    def bytes(self) -> int:
        return sum(a.nbytes for a in self.arrays.values())

    def logits(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.labels)), np.float32)
        ids, starts = encode(texts, self.buckets)
        lengths = np.diff(np.append(starts, len(ids)))[:, None]
        rows = self.arrays["emb"][ids].astype(np.float32) * self.arrays["emb_s"][ids]
        x = np.add.reduceat(rows, starts, axis=0) / np.sqrt(lengths)
        return np.maximum(x @ self.hidden + self.arrays["hidden_b"], 0) @ self.out + self.arrays["out_b"]

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        p = softmax(self.logits(texts))
        return [(self.labels[i], float(row[i])) for row, i in zip(p, p.argmax(axis=1))]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:  # a file object stops numpy from adding a second .npz
            np.savez_compressed(fh, labels=np.frombuffer(json.dumps(self.labels).encode(), np.uint8), **self.arrays)

    @classmethod
    def load(cls, path: str | Path) -> "TinyModel":
        with np.load(path, allow_pickle=False) as data:  # a model file must never run code
            arrays = {k: data[k] for k in data.files if k != "labels"}
            missing = {"emb", "emb_s", "hidden", "hidden_s", "hidden_b", "out", "out_s", "out_b"} - set(arrays)
            if missing or "labels" not in data.files:
                raise ValueError(f"{path} is not a tinyexpert model")
            return cls(json.loads(data["labels"].tobytes()), arrays)


def quantize(net: Net) -> TinyModel:
    net = net.merged()
    arrays: dict[str, np.ndarray] = {"hidden_b": net.params["hidden_b"], "out_b": net.params["out_b"]}
    for name in _WEIGHTS:
        # One scale per embedding row, and one per output column of each layer.
        arrays[name], arrays[name + "_s"] = _to_int8(net.params[name], 1 if name == "emb" else 0)
    return TinyModel(net.labels, arrays)
