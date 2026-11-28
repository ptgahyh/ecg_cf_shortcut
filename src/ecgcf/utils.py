from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. `overrides` are strings like 'train.epochs=3'."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


class Normalizer:
    """Global scalar scaling. Deliberately NOT per-sample, so amplitude (gain) stays a
    visible feature and can be audited as a potential shortcut."""

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    @classmethod
    def fit(cls, X: np.ndarray, chunk: int = 1024) -> "Normalizer":
        """Population std of all values, computed chunk by chunk in float64 (two passes), so no
        float32 copy of the whole training set is made (that copy was ~0.8 GB + a temporary)."""
        n = X.size
        tot = 0.0
        for i in range(0, len(X), chunk):
            tot += float(np.asarray(X[i:i + chunk], dtype=np.float64).sum())
        mean = tot / n
        ss = 0.0
        for i in range(0, len(X), chunk):
            d = np.asarray(X[i:i + chunk], dtype=np.float64) - mean
            ss += float(np.dot(d.ravel(), d.ravel()))
        return cls(float(np.sqrt(ss / n)) + 1e-8)

    def __call__(self, x):
        return x / self.scale

    def inverse(self, x):
        return x * self.scale

    def state(self) -> dict:
        return {"scale": self.scale}
