"""Additional statistics for the paper (Results 3.2, 3.5, 3.6, 3.7), from the saved per-classifier rows.

1. Worst-setting robustness: the minimum over the 12 settings of the per-setting Spearman (label-free SER vs
   reliance gap), with a bootstrap 95% CI (classifiers resampled within each rho level of each setting).
2. Pooled differences diffusion - other method with bootstrap p-values and Holm correction over the four
   comparisons (stratified by rho; same scheme as scripts/pooled_bootstrap.py).
3. Edit size as a confounder: partial Spearman of SER with the reliance gap controlling for the classifier's
   median relative edit size (counterfactual methods only; attributions have no edit size).
4. Per-rho means of the reliance gap and the main read-outs for every sweep (tables of Results).
5. If runs/band_probe/band_probe_rows.csv exists: worst-setting CI of the two label-free probes, and the
   band-restriction probe against the diffusion SER over the out-of-band and the source sweeps. These use the
   same bootstrap samples as 1-2.

    python scripts/extra_stats.py                      # writes runs/attribution/extra_stats.{md,json}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

METHODS = {"diffusion": "free_ser", "PGD": "pgd_free_ser", "saliency": "saliency_ser", "IG": "ig_ser",
           "SHAP": "shap_ser"}
PROBES = {"band restriction": "br", "amplitude": "gain"}
FAMILIES = {"out-of-band": ("baseline", "hf"), "source": ("device", "site")}


def sp(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_sp(x, y, z) -> float:
    """Spearman of x and y controlling for z (Pearson of rank residuals)."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def load(rows_path: Path, root: Path) -> pd.DataFrame:
    d = pd.read_csv(rows_path)
    extra = []
    for f, g in d.groupby("folder"):
        s = pd.read_csv(root / f / "sweep_rows.csv")
        keep = ["rho", "seed"] + [c for c in ("free_median_rel_l2", "pgd_free_median_rel_l2", "free_flip",
                                              "pgd_free_flip", "constraint_cost") if c in s.columns]
        extra.append(s[keep].assign(folder=f))
    return d.merge(pd.concat(extra), on=["folder", "rho", "seed"], how="left", validate="one_to_one")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="runs/attribution/attribution_rows.csv")
    ap.add_argument("--probe-rows", default="runs/band_probe/band_probe_rows.csv")
    ap.add_argument("--root", default=".", help="repo root that holds the runs/ folders named in --rows")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/attribution/extra_stats")
    a = ap.parse_args()
    root = Path(a.root)
    d = load(root / a.rows, root)
    probes = {}
    if (root / a.probe_rows).exists():
        b = pd.read_csv(root / a.probe_rows)[["folder", "rho", "seed", *PROBES.values()]]
        d = d.merge(b, on=["folder", "rho", "seed"], how="left", validate="one_to_one")
        probes = PROBES
    groups = [(k, g.reset_index(drop=True)) for k, g in d.groupby(["setting", "kind"], sort=True)]
    names = list(METHODS)

    # 1-2. bootstrap of per-setting Spearman (stratified by rho)
    readouts = {**METHODS, **probes}
    point = {m: np.array([sp(g.reliance_gap, g[c]) for _, g in groups]) for m, c in readouts.items()}
    rng = np.random.default_rng(a.seed)
    boot = {m: np.empty((a.n_boot, len(groups))) for m in readouts}
    strata = [[np.flatnonzero(g.rho.values == r) for r in np.unique(g.rho.values)] for _, g in groups]
    for b in range(a.n_boot):
        for k, (_, g) in enumerate(groups):
            idx = np.concatenate([rng.choice(s, len(s)) for s in strata[k]])
            gap = g.reliance_gap.values[idx]
            for m, c in readouts.items():
                boot[m][b, k] = sp(gap, g[c].values[idx])
    worst = {m: {"point": float(point[m].min()),
                 "ci95": [float(v) for v in np.percentile(np.nanmin(boot[m], 1), [2.5, 97.5])],
                 "setting": " / ".join(groups[int(np.argmin(point[m]))][0])} for m in readouts}
    diffs, pvals = {}, {}
    for m in names[1:]:
        dd = np.nanmean(boot["diffusion"], 1) - np.nanmean(boot[m], 1)
        # two-sided bootstrap p; 2 / n_boot is the smallest value that n_boot samples can resolve
        p = float(min(1.0, max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 2.0 / a.n_boot)))
        diffs[m] = {"diff": float(point["diffusion"].mean() - point[m].mean()),
                    "ci95": [float(v) for v in np.percentile(dd, [2.5, 97.5])], "p_boot": p}
        pvals[m] = p
    for m, ph in holm(pvals).items():
        diffs[m]["p_holm"] = ph

    # 5. band-restriction probe against the diffusion SER, by family of shortcuts
    versus = {}
    if probes:
        q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
        for fam, kinds in FAMILIES.items():
            i = [k for k, (key, _) in enumerate(groups) if key[1] in kinds]
            P, S = boot["band restriction"][:, i], boot["diffusion"][:, i]
            p0, s0 = point["band restriction"][i], point["diffusion"][i]
            versus[fam] = {"n_sweeps": len(i), "br_mean": float(p0.mean()), "ser_mean": float(s0.mean()),
                           "diff": float(p0.mean() - s0.mean()), "diff_ci95": q(np.nanmean(P, 1) - np.nanmean(S, 1)),
                           "br_worst": float(p0.min()), "br_worst_ci95": q(np.nanmin(P, 1)),
                           "ser_worst": float(s0.min()), "ser_worst_ci95": q(np.nanmin(S, 1))}

    # 3. edit size as a confounder
    conf = []
    for (s, k), g in groups:
        r = {"setting": s, "kind": k, "n": len(g)}
        for m, c, z in (("diffusion", "free_ser", "free_median_rel_l2"), ("PGD", "pgd_free_ser", "pgd_free_median_rel_l2")):
            r[f"{m}_size_vs_gap"] = sp(g.reliance_gap, g[z])
            r[f"{m}_ser"] = sp(g.reliance_gap, g[c])
            r[f"{m}_ser_partial"] = partial_sp(g[c].values, g.reliance_gap.values, g[z].values)
        conf.append(r)
    conf = pd.DataFrame(conf)

    # 4. per-rho means
    per_rho = {}
    for (s, k), g in groups:
        cols = [c for c in ("reliance_gap", "free_ser", "pgd_free_ser", "free_device_shift", "pgd_free_device_shift",
                            "free_planted_share", "pgd_free_planted_share", "free_median_rel_l2") if g[c].notna().any()]
        per_rho[f"{s} / {k}"] = g.groupby("rho")[cols].mean().round(4).to_dict()

    L = ["# Additional statistics", "", f"{len(groups)} settings, {len(d)} classifiers, {a.n_boot} bootstrap samples "
         "(classifiers resampled within each rho level), seed " + str(a.seed) + ".", "",
         "## Worst setting (minimum per-setting Spearman of SER with the reliance gap)", "",
         "| method | worst Spearman | 95% CI of the minimum | worst setting |", "|---|---|---|---|"]
    for m in readouts:
        w = worst[m]
        L.append(f"| {m} | {w['point']:+.2f} | [{w['ci95'][0]:+.2f}; {w['ci95'][1]:+.2f}] | {w['setting']} |")
    L += ["", "## Pooled difference, diffusion minus method (mean Spearman over settings)", "",
          "| method | difference | 95% CI | bootstrap p | Holm p |", "|---|---|---|---|---|"]
    for m in names[1:]:
        x = diffs[m]
        L.append(f"| {m} | {x['diff']:+.2f} | [{x['ci95'][0]:+.2f}; {x['ci95'][1]:+.2f}] | {x['p_boot']:.4f} | {x['p_holm']:.3f} |")
    if versus:
        c = lambda v: f"[{v[0]:+.2f}; {v[1]:+.2f}]"
        L += ["", "## Band-restriction probe against the diffusion SER", "",
              "| sweeps | n | probe, mean | SER, mean | difference | 95% CI | probe, worst | 95% CI | SER, worst | 95% CI |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for fam, v in versus.items():
            L.append(f"| {fam} | {v['n_sweeps']} | {v['br_mean']:+.2f} | {v['ser_mean']:+.2f} | {v['diff']:+.2f} | "
                     f"{c(v['diff_ci95'])} | {v['br_worst']:+.2f} | {c(v['br_worst_ci95'])} | {v['ser_worst']:+.2f} | "
                     f"{c(v['ser_worst_ci95'])} |")
    L += ["", "## Edit size as a confounder (Spearman with the reliance gap)", "",
          "| setting | n | diff: size | diff: SER | diff: SER, size partialled out | PGD: size | PGD: SER | PGD: SER, size partialled out |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in conf.iterrows():
        L.append(f"| {r.setting}, {r.kind} | {r.n} | {r.diffusion_size_vs_gap:+.2f} | {r.diffusion_ser:+.2f} | "
                 f"{r.diffusion_ser_partial:+.2f} | {r.PGD_size_vs_gap:+.2f} | {r.PGD_ser:+.2f} | {r.PGD_ser_partial:+.2f} |")
    L.append(f"| **mean** | | {conf.diffusion_size_vs_gap.mean():+.2f} | {conf.diffusion_ser.mean():+.2f} | "
             f"{conf.diffusion_ser_partial.mean():+.2f} | {conf.PGD_size_vs_gap.mean():+.2f} | {conf.PGD_ser.mean():+.2f} | "
             f"{conf.PGD_ser_partial.mean():+.2f} |")
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"worst": worst, "pooled": diffs, "probe_vs_diffusion": versus,
                                                    "confounder": conf.to_dict("records"), "per_rho": per_rho},
                                                   indent=2, default=float), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[OK] {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
