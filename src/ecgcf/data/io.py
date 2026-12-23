from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Standard cache format used by every dataset in this project:
#   X       (N, C, L) float16/float32, millivolts
#   y       (N, K)    uint8 multi-hot
#   fold    (N,)      int; train = fold in train_folds, val/test as configured
#   source  (N,)      int, acquisition source (device / site / hospital code)
#   age, sex, patient_id : (N,)
#   class_names, source_names : unicode arrays


def save_dataset(path, **arrays) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _x_cache(path) -> Path:
    return Path(str(path) + ".X.npy")


def load_dataset(path, mmap: bool = True) -> dict:
    """Load the cache. With mmap=True (default) the big signal array X is returned as a read-only
    memory map of an uncompressed copy (`<path>.X.npy`, written once, ~0.5 GB for PTB-XL 100 Hz):
    only the rows that are actually indexed are read into RAM, instead of the whole dataset.
    Indexing a memory map with an index array returns an ordinary in-memory array, so callers
    do not change. Values are bit-identical to the compressed file."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if not (mmap and k == "X")}
        if mmap:
            cache = _x_cache(path)
            if not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
                X = z["X"]  # decompressed once (same peak as before), then written uncompressed
                tmp = cache.with_name(cache.name + ".tmp.npy")
                np.save(tmp, X)
                del X
                os.replace(tmp, cache)
    if mmap:
        out["X"] = np.load(_x_cache(path), mmap_mode="r")
    return out


def split_indices(fold: np.ndarray, train_folds, val_folds, test_folds):
    tr = np.where(np.isin(fold, train_folds))[0]
    va = np.where(np.isin(fold, val_folds))[0]
    te = np.where(np.isin(fold, test_folds))[0]
    return tr, va, te
