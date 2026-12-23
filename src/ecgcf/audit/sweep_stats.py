"""Statistics for the planted-shortcut sweep (E2).

Primary metrics (decided after the first baseline sweep, 2026-10-21):
  * SER            - share of the minimal edit outside 0.5-40 Hz or along gain. Needs no knowledge of
                     the shortcut, so it is the metric usable on real data.
  * planted share  - share of the minimal edit inside the planted artefact's subspace (ground truth).
Secondary / reported as a negative result:
  * Constraint Cost - AUC_free - AUC_phys. Saturates: a classifier that uses both the shortcut and
                      morphology can always be flipped through morphology.

Every metric is reported for the diffusion counterfactuals ("free") and the PGD baseline
("pgd_free"), so gate G1 (does diffusion beat or complement PGD?) can be read off directly.
"""
from __future__ import annotations

import numpy as np

PRIMARY = ("ser", "planted_share", "device_shift")  # device_shift: E3b (real recorder shortcut) only
SECONDARY = ("constraint_cost", "curve_auc", "median_rel_l2")
METHODS = ("free", "pgd_free")


def _auroc(pos, neg):
    """P(pos > neg) with ties counted half (= ROC AUC); no sklearn needed."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def _spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan"), float("nan")
    r = spearmanr(a, b)
    return float(r.correlation), float(r.pvalue)


def row_from_results(rho, seed, clf: dict, audit: dict, kind: str, strength: float) -> dict:
    """One sweep row from a classifier json and an audit results json."""
    row = {"kind": kind, "strength": strength, "rho": rho, "seed": seed,
           "reliance_gap": clf["reliance_gap"], "auroc_aligned": clf["target_auroc_aligned"],
           "auroc_conflict": clf["target_auroc_conflict"],
           "planted_share_null": audit["free"].get("planted_share_null"),
           "constraint_cost": audit["constraint_cost"], "constraint_cost_pgd": audit["constraint_cost_pgd"]}
    for m in ("free", "phys", "pgd_free", "pgd_phys"):
        a = audit[m]
        row[f"{m}_ser"] = a["edit_shares"]["ser"]
        row[f"{m}_planted_share"] = a.get("planted_share")
        row[f"{m}_flip"] = a["flip_rate"]
        row[f"{m}_curve_auc"] = a["curve_auc"]
        row[f"{m}_median_rel_l2"] = a["median_rel_l2_flipped"]
        row[f"{m}_beat_locked"] = a["edit_shares"]["beat_locked"]
        row[f"{m}_device_shift"] = a.get("device_shift")   # E3b only
    return row


def _metric(rows, method, name):
    if name == "constraint_cost":
        return [r["constraint_cost" if method == "free" else "constraint_cost_pgd"] for r in rows]
    return [r.get(f"{method}_{name}") for r in rows]  # missing (e.g. device_shift outside E3b) -> None


def summarize(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    gap = np.array([r["reliance_gap"] for r in rows], float)
    rho = np.array([r["rho"] for r in rows], float)
    lo, hi = rho == rho.min(), rho >= 0.9
    mid = rho < rho.max()
    out = {"n_classifiers": len(rows), "primary_metrics": list(PRIMARY), "metrics": {}}
    for name in PRIMARY + SECONDARY:
        for method in METHODS:
            v = np.array([np.nan if x is None else x for x in _metric(rows, method, name)], float)
            if np.all(np.isnan(v)):
                continue
            s_all, p_all = _spearman(gap, v)
            s_mid, _ = _spearman(gap[mid], v[mid])
            sign = -1.0 if name in ("curve_auc",) else 1.0  # higher AUC = easier flip = less reliance
            out["metrics"][f"{method}:{name}"] = {
                "spearman": s_all, "p": p_all,
                "spearman_without_top_rho": s_mid,
                "auroc_rho>=0.9_vs_lowest": _auroc(sign * v[hi], sign * v[lo]),
                "mean_by_rho": {str(k): float(np.nanmean(v[rho == k])) for k in sorted(set(rho))},
            }
    # gate G1: is diffusion better than PGD? bootstrap over classifiers
    rng = np.random.default_rng(seed)
    for name in PRIMARY:
        a = np.array([np.nan if x is None else x for x in _metric(rows, "free", name)], float)
        b = np.array([np.nan if x is None else x for x in _metric(rows, "pgd_free", name)], float)
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            continue
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(rows), len(rows))
            if len(set(gap[i])) < 3:
                continue
            sa, _ = _spearman(gap[i], a[i]); sb, _ = _spearman(gap[i], b[i])
            if not (np.isnan(sa) or np.isnan(sb)):
                diffs.append(sa - sb)
        if diffs:
            d = np.array(diffs)
            out[f"g1_spearman_diff_{name}"] = {"diffusion_minus_pgd": float(np.mean(d)),
                                               "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def mean_ci(d, n_boot: int = 4000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap CI of the mean of d, resampling all values together (no strata)."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def print_summary(s: dict) -> None:
    print(f"[sweep] {s['n_classifiers']} classifiers. Spearman with reliance gap (primary metrics first):")
    for k, v in s["metrics"].items():
        print(f"   {k:28s} rho={v['spearman']:+.2f} (p={v['p']:.3g})  without top rho={v['spearman_without_top_rho']:+.2f}"
              f"  AUROC(rho>=0.9 vs lowest)={v['auroc_rho>=0.9_vs_lowest']:.2f}")
    for name in PRIMARY:
        g = s.get(f"g1_spearman_diff_{name}")
        if g:
            print(f"   G1 {name}: diffusion - PGD = {g['diffusion_minus_pgd']:+.2f}  95% CI [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]")
