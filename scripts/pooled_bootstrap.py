"""Pooled comparison of audit methods over all benchmark configurations (paper section 3.10 / report 5.8).

For each configuration (setting x shortcut kind: 12 in the paper) and each method, the label-free read-out
(SER by default) is correlated (Spearman) with the ground-truth reliance gap over that configuration's
classifiers. The pooled statistic is the mean Spearman over configurations; differences between methods
get a bootstrap 95% CI that resamples classifiers inside every configuration (configurations are kept
fixed). Two resampling schemes are reported:

  stratified    resample classifiers within each rho level of each configuration (main analysis: keeps
                the design of 4 rho levels x n seeds in every bootstrap sample)
  unstratified  resample classifiers of a configuration freely (sensitivity analysis)

This analysis was decided after seeing the per-configuration results: report it as exploratory.

Input: runs/attribution/attribution_rows.csv written by scripts/attribution_baseline.py (it already
contains the counterfactual columns free_* / pgd_free_* and the reliance gap of the same classifiers).

    python scripts/pooled_bootstrap.py
    python scripts/pooled_bootstrap.py --metric ser --n-boot 4000 --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METHODS = {"diffusion": "free", "PGD": "pgd_free", "saliency": "saliency", "IG": "ig", "SHAP": "shap"}
REFERENCE = "diffusion"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation with average ranks for ties; nan if either input is constant."""
    ra, rb = rankdata(a), rankdata(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def configurations(df: pd.DataFrame, metric: str):
    cols = {m: f"{p}_{metric}" for m, p in METHODS.items()}
    missing = [c for c in cols.values() if c not in df.columns]
    if missing:
        raise SystemExit(f"columns not found in the rows file: {missing}")
    out = []
    for (setting, kind), g in df.groupby(["setting", "kind"], sort=True):
        g = g.dropna(subset=["reliance_gap", *cols.values()])
        if len(g) < 3:
            continue
        out.append({"setting": setting, "kind": kind, "n": len(g), "rho": g["rho"].to_numpy(float),
                    "gap": g["reliance_gap"].to_numpy(float),
                    "v": {m: g[c].to_numpy(float) for m, c in cols.items()}})
    return out


def resample(rho: np.ndarray, rng, stratified: bool) -> np.ndarray:
    if not stratified:
        return rng.integers(0, len(rho), len(rho))
    parts = []
    for r in np.unique(rho):
        idx = np.flatnonzero(rho == r)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def pooled(configs, n_boot: int, seed: int, stratified: bool) -> dict:
    point = {m: np.array([spearman(c["gap"], c["v"][m]) for c in configs]) for m in METHODS}
    rng = np.random.default_rng(seed)
    boot = {m: np.empty(n_boot) for m in METHODS}
    for b in range(n_boot):
        per = {m: [] for m in METHODS}
        for c in configs:
            i = resample(c["rho"], rng, stratified)
            for m in METHODS:
                per[m].append(spearman(c["gap"][i], c["v"][m][i]))
        for m in METHODS:
            boot[m][b] = np.nanmean(per[m])
    diffs = {}
    for m in METHODS:
        if m == REFERENCE:
            continue
        d = boot[REFERENCE] - boot[m]
        diffs[m] = {"diff": float(np.mean(point[REFERENCE]) - np.mean(point[m])),
                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "share_boot_le_0": float(np.mean(d <= 0))}
    return {"point": point, "diffs": diffs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="runs/attribution/attribution_rows.csv")
    ap.add_argument("--metric", default="ser", help="read-out shared by all methods (default: ser)")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output stem (default: next to --rows, pooled_bootstrap_<metric>)")
    a = ap.parse_args()

    df = pd.read_csv(a.rows)
    configs = configurations(df, a.metric)
    res = {s: pooled(configs, a.n_boot, a.seed, s == "stratified") for s in ("stratified", "unstratified")}
    point = res["stratified"]["point"]

    names = list(METHODS)
    L = [f"# Pooled comparison of audit methods ({a.metric}, label-free)", "",
         f"{len(configs)} configurations, {sum(c['n'] for c in configs)} classifiers, "
         f"{a.n_boot} bootstrap samples, seed {a.seed}. Exploratory (decided after seeing the results).", "",
         "## Spearman with the reliance gap, per configuration", "",
         "| configuration | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for k, c in enumerate(configs):
        L.append(f"| {c['setting']}, {c['kind']} | {c['n']} | "
                 + " | ".join(f"{point[m][k]:+.2f}" for m in names) + " |")
    L.append("| **mean / worst** | | " + " | ".join(f"**{np.mean(point[m]):+.2f} / {np.min(point[m]):+.2f}**"
                                               for m in names) + " |")
    L += ["", f"## {REFERENCE} minus other method (mean Spearman over configurations)", "",
          "| method | difference | 95% CI, stratified by rho (main) | 95% CI, unstratified (sensitivity) |",
          "|---|---|---|---|"]
    for m in names:
        if m == REFERENCE:
            continue
        s, u = res["stratified"]["diffs"][m], res["unstratified"]["diffs"][m]
        L.append(f"| {m} | {s['diff']:+.2f} | [{s['ci95'][0]:+.2f}; {s['ci95'][1]:+.2f}] | "
                 f"[{u['ci95'][0]:+.2f}; {u['ci95'][1]:+.2f}] |")
    L += ["", "A CI that excludes 0 under the stratified scheme but not under the unstratified one should be "
          "reported as sensitive to the resampling scheme."]

    stem = Path(a.out) if a.out else Path(a.rows).parent / f"pooled_bootstrap_{a.metric}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"metric": a.metric, "n_boot": a.n_boot, "seed": a.seed,
          "configurations": [{"setting": c["setting"], "kind": c["kind"], "n": c["n"],
                              "spearman": {m: float(point[m][k]) for m in names}} for k, c in enumerate(configs)],
          "mean": {m: float(np.mean(point[m])) for m in names}, "worst": {m: float(np.min(point[m])) for m in names},
          "differences": {s: res[s]["diffs"] for s in res}}
    stem.with_suffix(".json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[OK] {stem.with_suffix('.md')}, {stem.with_suffix('.json')}")


if __name__ == "__main__":
    main()
