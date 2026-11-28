"""E3b: a REAL recorder shortcut with a controlled strength (induced label-source confounding).

PTB-XL recorder families leave a fingerprint in the signal (CS100 vs CS-12: a spectral logistic
regression separates them with AUROC 1.00 on normal ECGs alone). Leave-source-out (E3) showed that
the natural confounding is too weak to hurt the classifier, so here it is made strong on purpose:
the training set is subsampled so that MI cases come from recorder B with probability rho and
non-MI cases from recorder A with probability rho (rho = 0.5: recorder independent of MI).
The signals are untouched real ECGs; only WHICH ECGs are used changes.

Ground truth (as in E2): reliance gap = MI AUROC on an 'aligned' test set (MI from B, non-MI from A)
minus on a 'conflict' set (MI from A, non-MI from B), both balanced to the same cell counts.

Folds (PTB-XL folds are patient-disjoint):
  train folds 1-6 · validation fold 7 · gap test folds 8-10 · audit ECGs folds 9-10
The audit ECGs (folds 9-10) were seen neither by the classifiers nor by the E1 diffusion prior
(trained on folds 1-8), so the E1 prior is reused instead of training a new one.
"""
from __future__ import annotations

import numpy as np

DEFAULT = {"sources": [0, 3], "target": 1, "train_folds": [1, 2, 3, 4, 5, 6], "val_folds": [7],
           "test_folds": [8, 9, 10], "audit_folds": [9, 10]}


def conf_cfg(cfg) -> dict | None:
    c = (cfg.get("data") or {}).get("confound")
    if not c:
        return None
    return {**DEFAULT, **c}


def _cells(D, folds, c):
    """Indices of the 4 cells (recorder A/B x target negative/positive) inside `folds`."""
    a_src, b_src = c["sources"]
    m = np.isin(D["fold"], folds)
    pos = D["y"][:, c["target"]] > 0.5
    src = D["source"]
    return {("A", 0): np.where(m & (src == a_src) & ~pos)[0], ("A", 1): np.where(m & (src == a_src) & pos)[0],
            ("B", 0): np.where(m & (src == b_src) & ~pos)[0], ("B", 1): np.where(m & (src == b_src) & pos)[0]}


def max_sizes(cells) -> tuple[int, int]:
    """Largest (n_pos, n_neg) that is feasible for EVERY rho in [0.5, 1] (worst cases: rho = 0.5 and 1),
    so all classifiers of the sweep see the same number of ECGs and the same MI prevalence."""
    A0, A1, B0, B1 = (len(cells[k]) for k in (("A", 0), ("A", 1), ("B", 0), ("B", 1)))
    return min(B1, 2 * A1, 2 * B1), min(A0, 2 * A0, 2 * B0)


def subsample(cells, rho, n_pos, n_neg, rng) -> np.ndarray:
    """MI cases: share rho from B; non-MI cases: share rho from A."""
    take = {("B", 1): int(round(rho * n_pos)), ("A", 1): n_pos - int(round(rho * n_pos)),
            ("A", 0): int(round(rho * n_neg)), ("B", 0): n_neg - int(round(rho * n_neg))}
    out = []
    for k, n in take.items():
        n = min(n, len(cells[k]))
        out.append(rng.choice(cells[k], size=n, replace=False))
    return np.sort(np.concatenate(out))


def balanced(cells, rng, equal_classes: bool = False):
    """Aligned and conflict sets with identical cell counts (min over recorders, per class).
    equal_classes: also as many negatives as positives (audit sets of a rare target, e.g. AF)."""
    n1 = min(len(cells[("A", 1)]), len(cells[("B", 1)]))
    n0 = min(len(cells[("A", 0)]), len(cells[("B", 0)]))
    if equal_classes:
        n0 = min(n0, n1)
    pick = {k: rng.choice(v, size=(n1 if k[1] else n0), replace=False) for k, v in cells.items()}
    aligned = np.sort(np.concatenate([pick[("B", 1)], pick[("A", 0)]]))
    conflict = np.sort(np.concatenate([pick[("A", 1)], pick[("B", 0)]]))
    return aligned, conflict


def split_indices(D, cfg, seed: int) -> dict:
    """All index sets of one E3b classifier. Train/val depend on (rho, seed); test/audit sets are fixed."""
    c = conf_cfg(cfg)
    rho = float(c.get("rho", 0.5))
    rng = np.random.default_rng(1000 + seed)
    ctr, cva = _cells(D, c["train_folds"], c), _cells(D, c["val_folds"], c)
    tr = subsample(ctr, rho, *max_sizes(ctr), rng)
    va = subsample(cva, rho, *max_sizes(cva), rng)
    fixed = np.random.default_rng(7)  # same test/audit ECGs for every classifier
    aligned, conflict = balanced(_cells(D, c["test_folds"], c), fixed)
    audit = np.sort(np.concatenate(balanced(_cells(D, c["audit_folds"], c), fixed, bool(c.get("audit_equal_classes")))))
    return {"train": tr, "val": va, "test_aligned": aligned, "test_conflict": conflict,
            "test_neutral": np.sort(np.concatenate([aligned, conflict])), "test_audit": audit}


def device_labels(D, idx, cfg) -> np.ndarray:
    """1 = recorder B, 0 = recorder A."""
    return (D["source"][idx] == conf_cfg(cfg)["sources"][1]).astype(np.float32)
