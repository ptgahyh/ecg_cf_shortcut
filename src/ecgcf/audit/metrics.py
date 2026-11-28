from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

_trapz = getattr(np, 'trapezoid', None) or np.trapz


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    aucs = []
    for k in range(y_true.shape[1]):
        if 0 < y_true[:, k].sum() < len(y_true):
            aucs.append(roc_auc_score(y_true[:, k], y_score[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def budget_curve(flipped: np.ndarray, rel_l2: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    """Flip rate achievable within a relative-L2 edit budget (failures never count)."""
    ok = flipped.astype(bool)
    return np.array([float(np.mean(ok & (rel_l2 <= b))) for b in budgets])


def curve_auc(curve: np.ndarray, budgets: np.ndarray) -> float:
    """Normalised area under the flip-rate-vs-budget curve in [0, 1]."""
    return float(_trapz(curve, budgets) / (budgets[-1] - budgets[0] + 1e-12))


def constraint_cost(auc_free: float, auc_phys: float) -> float:
    """How much flipping power is lost when edits must be physiological.
    ~0 : classifier is flippable by physiological edits as easily as by arbitrary ones.
    >>0: classifier is mostly flippable through non-physiological directions (shortcut-like)."""
    return float(auc_free - auc_phys)


def reliance_gap(metric_aligned: float, metric_conflict: float) -> float:
    return float(metric_aligned - metric_conflict)
