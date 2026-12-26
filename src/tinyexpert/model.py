"""An embedding-bag network with hand-written gradients, and LoRA adapters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import encode


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


@dataclass
class Adam:
    lr: float
    state: dict = field(default_factory=dict)

    def step(self, name: str, param: np.ndarray, grad: np.ndarray, rows: np.ndarray | None = None) -> None:
        """``rows`` updates only the embedding rows seen in this batch."""
        if name not in self.state:
            self.state[name] = [np.zeros_like(param), np.zeros_like(param), 0]
        m, v, t = self.state[name]
        t += 1
        self.state[name][2] = t
        at = slice(None) if rows is None else rows
        m[at] = 0.9 * m[at] + 0.1 * grad
        v[at] = 0.999 * v[at] + 0.001 * grad ** 2
        param[at] -= self.lr * (m[at] / (1 - 0.9 ** t)) / (np.sqrt(v[at] / (1 - 0.999 ** t)) + 1e-8)


class Net:
    """mean(embeddings) -> hidden layer with ReLU -> class scores."""

    LAYERS = ("emb", "hidden", "out")

    def __init__(self, labels: list[str], buckets: int, width: int, hidden: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.labels, self.buckets, self.seed = list(labels), buckets, seed
        self.params = {
            "emb": rng.normal(0, 0.1, (buckets, width)).astype(np.float32),
            "hidden": (rng.normal(0, 1, (width, hidden)) * np.sqrt(2 / width)).astype(np.float32), "hidden_b": np.zeros(hidden, np.float32),
            "out": (rng.normal(0, 1, (hidden, len(labels))) * np.sqrt(1 / hidden)).astype(np.float32), "out_b": np.zeros(len(labels), np.float32),
        }
        self.lora: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def size(self) -> int:
        return sum(p.size for p in self.params.values())

    def weight(self, layer: str) -> np.ndarray:
        w = self.params[layer]
        if layer in self.lora:
            a, b = self.lora[layer]
            w = w + a @ b
        return w

    def _forward(self, ids: np.ndarray, starts: np.ndarray):
        lengths = np.diff(np.append(starts, len(ids)))[:, None].astype(np.float32)
        rows = self.params["emb"][ids]
        if "emb" in self.lora:  # only the rows in use, not the whole table
            a, b = self.lora["emb"]
            rows = rows + a[ids] @ b
        x = np.add.reduceat(rows, starts, axis=0) / np.sqrt(lengths)
        h = x @ self.weight("hidden") + self.params["hidden_b"]
        a = np.maximum(h, 0)
        return x, a, a @ self.weight("out") + self.params["out_b"], lengths

    def logits(self, texts: list[str], batch: int = 512) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.labels)), np.float32)
        return np.vstack([self._forward(*encode(texts[i:i + batch], self.buckets))[2] for i in range(0, len(texts), batch)])

    def predict(self, texts: list[str]) -> list[str]:
        return [self.labels[i] for i in self.logits(texts).argmax(axis=1)]

    def gradients(self, ids, starts, target: np.ndarray, temperature: float = 1.0) -> dict:
        """Cross-entropy against a target distribution, scaled by T squared as in distillation."""
        x, a, z, lengths = self._forward(ids, starts)
        d = (softmax(z, temperature) - target) * temperature / len(z)
        g_out, g_out_b = a.T @ d, d.sum(axis=0)
        dh = (d @ self.weight("out").T) * (a > 0)
        g_hidden, g_hidden_b = x.T @ dh, dh.sum(axis=0)
        dx = dh @ self.weight("hidden").T / np.sqrt(lengths)
        per_id = np.repeat(dx, lengths[:, 0].astype(int), axis=0)
        order = np.argsort(ids, kind="stable")
        rows, first = np.unique(ids[order], return_index=True)
        return {"out": g_out, "out_b": g_out_b, "hidden": g_hidden, "hidden_b": g_hidden_b, "emb": (rows, np.add.reduceat(per_id[order], first, axis=0))}

    def fit(self, texts: list[str], targets: np.ndarray, epochs: int = 10, lr: float = 0.003, batch: int = 64, temperature: float = 1.0) -> "Net":
        """``targets`` holds one probability row per text: one-hot labels or a teacher's opinion."""
        rng, optimiser = np.random.default_rng(self.seed), Adam(lr)
        encoded = [encode([t], self.buckets)[0] for t in texts]
        for _ in range(epochs):
            order = rng.permutation(len(texts))
            for i in range(0, len(order), batch):
                pick = order[i:i + batch]
                parts = [encoded[j] for j in pick]
                starts = np.cumsum([0] + [len(p) for p in parts[:-1]])
                g = self.gradients(np.concatenate(parts), starts, targets[pick], temperature)
                if self.lora:  # only the adapter learns
                    for layer, (a, b) in self.lora.items():
                        if layer == "emb":
                            rows, g_emb = g["emb"]
                            ga, gb = g_emb @ b.T, a[rows].T @ g_emb
                            optimiser.step("emb.a", a, ga, rows)
                            optimiser.step("emb.b", b, gb)
                            continue
                        ga, gb = g[layer] @ b.T, a.T @ g[layer]
                        optimiser.step(layer + ".a", a, ga)
                        optimiser.step(layer + ".b", b, gb)
                    continue
                rows, g_emb = g.pop("emb")
                optimiser.step("emb", self.params["emb"], g_emb, rows)
                for name, grad in g.items():
                    optimiser.step(name, self.params[name], grad)
        return self

    # -- LoRA
    def add_adapter(self, rank: int = 4) -> "Net":
        """Freeze the network and learn a low-rank correction. It starts as exactly zero."""
        rng = np.random.default_rng(self.seed + 1)
        for layer in self.LAYERS:
            rows, cols = self.params[layer].shape
            self.lora[layer] = (rng.normal(0, 0.1, (rows, rank)).astype(np.float32), np.zeros((rank, cols), np.float32))
        return self

    def remove_adapter(self) -> dict:
        adapter, self.lora = self.lora, {}
        return adapter

    def merged(self) -> "Net":
        """A plain network with the adapter folded in."""
        out = object.__new__(Net)
        out.labels, out.buckets, out.seed, out.lora = self.labels, self.buckets, self.seed, {}
        out.params = {k: (self.weight(k) if k in self.LAYERS else v).copy() for k, v in self.params.items()}
        return out


def one_hot(labels: list[str], names: list[str], smoothing: float = 0.05) -> np.ndarray:
    index = {n: i for i, n in enumerate(names)}
    unknown = set(labels) - set(index)
    if unknown:
        raise ValueError(f"unknown labels: {', '.join(sorted(unknown))}")
    y = np.full((len(labels), len(names)), smoothing / len(names), np.float32)
    y[np.arange(len(labels)), [index[l] for l in labels]] += 1 - smoothing
    return y


def distill(teachers: list[Net], texts: list[str], student: Net, temperature: float = 2.0, epochs: int = 12, lr: float = 0.004) -> Net:
    """Teach a small network to copy a group of large ones on unlabelled text."""
    soft = np.mean([softmax(t.logits(texts), temperature) for t in teachers], axis=0)
    return student.fit(texts, soft, epochs, lr, temperature=temperature)
