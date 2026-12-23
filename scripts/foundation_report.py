"""Does the benchmark's verdict hold for a pretrained Transformer foundation model (HuBERT-ECG)?

Reads the follow-up sweeps made by `python run.py foundation` and puts them next to the same shortcut kind
for the two CNNs of the main study:

  1. how much the foundation model learns each shortcut (reliance gap G at rho = 0.5 and rho = 1.0);
  2. how well each audit read-out ranks reliance: Spearman(read-out, G) with a 95% bootstrap CI resampled
     within rho, and AUROC separating rho = 0.9 from rho = 0.5;
  3. out-of-sample single-model decisions: PASS / FAIL thresholds fixed on the 48 clean (rho = 0.5) CNN
     classifiers of the main study, applied unchanged to the new architecture (scripts/single_model.py rule);
  4. the same scores for the high-frequency classifiers audited on one fixed set of ECGs, if those audits exist
     (<fm>/sweep_hf_fixedset, written by `python run.py reaudit`).

    python scripts/foundation_report.py                         # -> runs/foundation/report.md, report.json
    python scripts/foundation_report.py --fm runs/quick/foundation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

READOUTS = [  # column, label, which shortcut kinds it is meant for (None = all)
    ("free_ser", "SER, diffusion CF", None),
    ("pgd_free_ser", "SER, PGD CF", None),
    ("br", "Band-restriction probe", None),
    ("gain", "Amplitude probe", None),
    ("saliency_ser", "SER, saliency", None),
    ("ig_ser", "SER, Integrated Gradients", None),
    ("shap_ser", "SER, GradientSHAP", None),
    ("free_planted_share", "Planted share, diffusion CF", ("hf", "baseline", "gain")),
    ("pgd_free_planted_share", "Planted share, PGD CF", ("hf", "baseline", "gain")),
    ("saliency_planted_share", "Planted share, saliency", ("hf", "baseline", "gain")),
    ("free_device_shift", "Device shift, diffusion CF", ("device", "site")),
    ("pgd_free_device_shift", "Device shift, PGD CF", ("device", "site")),
    ("saliency_device_align", "Device alignment, saliency", ("device", "site")),
]
FIXED_SET = ("free_ser", "pgd_free_ser", "free_planted_share", "pgd_free_planted_share")
RULE_MEMBERS = {"br": "Band-restriction probe", "gain": "Amplitude probe", "free_ser": "SER, diffusion CF",
                "pgd_free_ser": "SER, PGD CF", "saliency_ser": "SER, saliency"}
G_RELIANT = 0.25


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank().values, pd.Series(b).rank().values
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def score(df: pd.DataFrame, col: str, n_boot: int, rng=None) -> dict:
    """Spearman with G and two bootstrap CIs.

    lo/hi: classifiers resampled within each rho level (as in the paper, Tables S17/S19).
    lo_u/hi_u: resampled without rho strata (sensitivity analysis, Table S19).
    within: Spearman over the rho levels of each seed.
    Each cell uses its own generator (seed 0 within rho, seed 1 without strata), so a CI does not depend on
    which cells were computed before it; this reproduces the v17 tables exactly (paper submit/v17/nguon_build/ana17.py).
    The `rng` argument is kept for backward compatibility and ignored.
    """
    d = df[["rho", "reliance_gap", col]].dropna()
    nan = float("nan")
    if len(d) < 4 or d.rho.nunique() < 2:
        return {"sp": nan, "lo": nan, "hi": nan, "lo_u": nan, "hi_u": nan, "auc": nan, "n": len(d)}
    sp = spearman(d[col], d.reliance_gap)
    x, g = d[col].values, d.reliance_gap.values
    idx = [np.flatnonzero(d.rho.values == r) for r in sorted(d.rho.unique())]
    r0, r1 = np.random.default_rng(0), np.random.default_rng(1)
    boots, boots_u = [], []
    for _ in range(n_boot):
        take = np.concatenate([r0.choice(v, len(v)) for v in idx])
        boots.append(spearman(x[take], g[take]))
    for _ in range(n_boot):
        take = r1.choice(len(d), len(d))
        boots_u.append(spearman(x[take], g[take]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    lo_u, hi_u = np.nanpercentile(boots_u, [2.5, 97.5])
    auc = auroc(d[d.rho == 0.9][col], d[d.rho == 0.5][col])  # same contrast as the paper: rho = 0.9 vs rho = 0.5
    within = [spearman(s[col], s.reliance_gap) for _, s in df.dropna(subset=[col]).groupby("seed")]
    return {"sp": sp, "lo": float(lo), "hi": float(hi), "lo_u": float(lo_u), "hi_u": float(hi_u), "auc": auc, "n": len(d),
            "within": within}


def load_rows(attr_csv: Path, band_csv: Path) -> pd.DataFrame:
    a = pd.read_csv(attr_csv) if attr_csv.exists() else None
    b = pd.read_csv(band_csv) if band_csv.exists() else None
    if a is None and b is None:
        return pd.DataFrame()
    if a is None:
        return b
    if b is None:
        return a
    extra = [c for c in b.columns if c not in a.columns or c in ("folder", "rho", "seed")]
    return a.merge(b[extra], on=["folder", "rho", "seed"], how="outer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fm", default="runs/foundation", help="foundation-model root (run.py foundation)")
    ap.add_argument("--main-attr", default="runs/attribution/attribution_rows.csv")
    ap.add_argument("--main-band", default="runs/band_probe/band_probe_rows.csv")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--fm-attr", default=None,
                    help="attribution rows of the foundation model (default <fm>/attribution/attribution_rows.csv); "
                         "e.g. <fm>/attribution_blur/attribution_rows.csv for IG with a blurred baseline")
    ap.add_argument("--name", default="report", help="output stem inside <fm> (report -> report.md/json, rows.csv)")
    a = ap.parse_args()
    root = Path(a.fm)
    fm_attr = Path(a.fm_attr) if a.fm_attr else root / "attribution/attribution_rows.csv"
    fm = load_rows(fm_attr, root / "band_probe/band_probe_rows.csv")
    if fm.empty:
        raise SystemExit(f"no rows under {root}/attribution or {root}/band_probe: run `python run.py foundation` first")
    main_rows = load_rows(Path(a.main_attr), Path(a.main_band))
    rng = np.random.default_rng(0)
    if "setting" not in fm.columns:
        fm["setting"] = "PTB-XL HuBERT-ECG"
    fm["setting"] = fm["setting"].fillna("PTB-XL HuBERT-ECG")
    ptb = main_rows[main_rows.setting.astype(str).str.startswith("PTB-XL")] if not main_rows.empty else main_rows

    L = ["# Foundation-model follow-up: HuBERT-ECG (pretrained Transformer) vs the two CNNs", "",
         f"{len(fm)} fine-tuned HuBERT-ECG classifiers. CNN columns: the same shortcut kind on PTB-XL in the main study.",
         "Spearman with a 95% bootstrap CI (resampled within ρ, "
         f"{a.n_boot}×); AUROC separates ρ = 0.9 from ρ = 0.5. Exploratory follow-up, not part of the 12 main configurations.", ""]
    out = {"learned": {}, "scores": {}, "single_model": {}}

    # 1. how much is learned
    L += ["## 1. Reliance gap G learned (median over seeds)", "", "| shortcut | model | G at ρ = 0.5 | G at ρ = 1.0 | n |",
          "|---|---|---|---|---|"]
    for kind in sorted(fm.kind.unique()):
        for setting, df in [("HuBERT-ECG", fm[fm.kind == kind])] + \
                [(s.replace("PTB-XL ", ""), g) for s, g in ptb[ptb.kind == kind].groupby("setting")]:
            g05, g10 = df[df.rho == 0.5].reliance_gap.median(), df[df.rho == 1.0].reliance_gap.median()
            L.append(f"| {kind} | {setting} | {g05:+.3f} | {g10:+.3f} | {len(df)} |")
            out["learned"][f"{kind} / {setting}"] = {"g_rho05": g05, "g_rho10": g10, "n": len(df)}
    L.append("")

    # 2. ranking
    L += ["## 2. Ranking reliance: Spearman [95% CI] / AUROC", ""]
    for kind in sorted(fm.kind.unique()):
        cnn = {s.replace("PTB-XL ", ""): g for s, g in ptb[ptb.kind == kind].groupby("setting")}
        L += [f"### {kind}", "", "| read-out | HuBERT-ECG | " + " | ".join(cnn) + " |", "|---|---|" + "---|" * len(cnn)]
        for col, lbl, kinds in READOUTS:
            if kinds and kind not in kinds or col not in fm.columns:
                continue
            cells, rec = [], {}
            for name, df in [("HuBERT-ECG", fm[fm.kind == kind])] + list(cnn.items()):
                if col not in df.columns:
                    cells.append("–")
                    continue
                s = score(df, col, a.n_boot, rng)
                rec[name] = s
                cells.append("–" if np.isnan(s["sp"]) else f"{s['sp']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] / {s['auc']:.2f}")
            if all(c == "–" for c in cells):
                continue
            L.append(f"| {lbl} | " + " | ".join(cells) + " |")
            out["scores"][f"{kind} / {col}"] = rec
        L.append("")

    # 4. the high-frequency classifiers audited again on one fixed set of ECGs
    fixed = root / "sweep_hf_fixedset/sweep_rows.csv"
    if fixed.exists():
        fx = pd.read_csv(fixed)
        lbl = {c: l for c, l, _ in READOUTS}
        out["fixed_set"] = {f"hf / {c}": score(fx, c, a.n_boot) for c in FIXED_SET}
        L += ["### hf, all classifiers audited on the same ECGs", "",
              "| read-out | HuBERT-ECG | 95% CI without strata | within seed |", "|---|---|---|---|"]
        for c in FIXED_SET:
            s = out["fixed_set"][f"hf / {c}"]
            L.append(f"| {lbl[c]} | {s['sp']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] / {s['auc']:.2f} | "
                     f"[{s['lo_u']:+.2f}, {s['hi_u']:+.2f}] | " + ", ".join(f"{w:.2f}" for w in s["within"]) + " |")
        L.append("")

    # 3. single-model decisions with thresholds frozen on the CNN clean references
    if not main_rows.empty:
        clean = main_rows[main_rows.rho == 0.5]
        fm["truth"] = np.where(fm.rho == 0.5, "clean", np.where(fm.reliance_gap >= G_RELIANT, "reliant", "weak"))
        flags = {}
        for col in RULE_MEMBERS:
            if col in fm.columns and col in clean.columns:
                flags[col] = (fm[col] > clean[col].max()).values
        if "br" in flags and "gain" in flags:
            flags["two_probes"] = flags["br"] | flags["gain"]
        L += ["## 3. Single-model PASS / FAIL with thresholds frozen on the 48 clean CNN classifiers", "",
              f"Reliant: G ≥ {G_RELIANT} (n = {(fm.truth == 'reliant').sum()}); clean: ρ = 0.5 (n = {(fm.truth == 'clean').sum()}).", "",
              "| rule | threshold (max of CNN clean) | reliant flagged | clean flagged |", "|---|---|---|---|"]
        for key, f in flags.items():
            lbl = RULE_MEMBERS.get(key, "Band OR amplitude probe")
            thr = f"{clean[key].max():.3f}" if key in clean.columns else "each member's"
            rel, cl = fm.truth.values == "reliant", fm.truth.values == "clean"
            sens = f[rel].mean() if rel.any() else float("nan")
            fpr = f[cl].mean() if cl.any() else float("nan")
            L.append(f"| {lbl} | {thr} | {sens:.0%} ({rel.sum()}) | {fpr:.0%} ({cl.sum()}) |")
            out["single_model"][key] = {"sens": float(sens), "fpr": float(fpr), "n_reliant": int(rel.sum()), "n_clean": int(cl.sum())}
        L.append("")
    L += ["Note: HuBERT-ECG's first convolution has no bias and is followed by per-channel GroupNorm, so the model is "
          "invariant to a global gain. The amplitude shortcut cannot be learned (G ≈ 0 at every ρ is expected) and the "
          "amplitude probe reads ≈ 0 by construction."]
    (root / f"{a.name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (root / f"{a.name}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    fm.to_csv(root / ("rows.csv" if a.name == "report" else f"{a.name}_rows.csv"), index=False)
    print("\n".join(L))
    print(f"\n[OK] {root}/{a.name}.md")


if __name__ == "__main__":
    main()
