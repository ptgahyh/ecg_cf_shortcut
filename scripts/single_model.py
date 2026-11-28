"""Single-model decisions: can an audit read-out say PASS / FAIL for ONE classifier, without a sweep of peers?

The benchmark scores read-outs by ranking many classifiers. A hospital hands over one model. This script turns
each read-out into a decision rule with a threshold taken from CLEAN REFERENCE classifiers (rho = 0.5, where the
shortcut is independent of the label), and measures how often the rule flags classifiers that really rely on the
shortcut, and how often it flags clean ones.

Ground truth per classifier (its measured reliance gap G, not its rho):
  reliant   G >= 0.25          (material reliance)
  weak      0 < rho-0.5 and G < 0.25
  clean     rho == 0.5         (false-positive set)

Reference sets (threshold = the largest value among the references, i.e. a one-sided conformal test whose
false-positive rate is about 1/(n_ref + 1)):
  same      all rho = 0.5 classifiers of the same dataset x architecture (every shortcut type), the tested
            classifier left out. An auditor with a few clean reference models trained on the same pipeline.
  transfer  all rho = 0.5 classifiers of the OTHER dataset x architecture settings. One absolute threshold
            reused on a new dataset or architecture.
Signed read-outs with a natural zero (device shift) are also tested against 0 with no reference at all.

Input: runs/band_probe/band_probe_rows.csv (band probe, amplitude probe, SER of both counterfactuals) and
runs/attribution/attribution_rows.csv (attribution SER, device shift), merged on folder / rho / seed.

    python scripts/single_model.py            # -> runs/single_model/summary.md, rows.csv, summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

READOUTS = {  # column -> (label, needs)
    "free_ser": ("SER, diffusion CF", "nothing"),
    "pgd_free_ser": ("SER, PGD CF", "nothing"),
    "br": ("Band-restriction probe", "nothing"),
    "gain": ("Amplitude probe", "nothing"),
    "saliency_ser": ("SER, saliency", "nothing"),
    "ig_ser": ("SER, Integrated Gradients", "nothing"),
    "shap_ser": ("SER, GradientSHAP", "nothing"),
}
RULES = {  # combined rules: flag if ANY member flags (each member at its own threshold)
    "two_probes": (("br", "gain"), "Band OR amplitude probe", "nothing"),
    "probes_or_diffusion": (("br", "gain", "free_ser"), "Band OR amplitude probe OR diffusion SER", "nothing"),
}
SIGNED = {"free_device_shift": "Device shift, diffusion CF > 0", "pgd_free_device_shift": "Device shift, PGD CF > 0"}
G_RELIANT = 0.25


def load(root: Path) -> pd.DataFrame:
    b = pd.read_csv(root / "runs/band_probe/band_probe_rows.csv")
    a = pd.read_csv(root / "runs/attribution/attribution_rows.csv")
    keep = ["folder", "rho", "seed", "saliency_ser", "ig_ser", "shap_ser", "free_device_shift", "pgd_free_device_shift"]
    d = b.merge(a[keep], on=["folder", "rho", "seed"], how="left", validate="one_to_one")
    d["config"] = d["setting"]
    d["truth"] = np.where(d.rho == 0.5, "clean", np.where(d.reliance_gap >= G_RELIANT, "reliant", "weak"))
    return d


def thresholds(d: pd.DataFrame, col: str, scheme: str) -> np.ndarray:
    """Per-row threshold = max over the reference rho=0.5 classifiers (tested row left out)."""
    out = np.full(len(d), np.nan)
    clean = d[d.rho == 0.5]
    for i, r in enumerate(d.itertuples(index=False)):
        if scheme == "same":
            ref = clean[(clean.config == r.config) & ~((clean.folder == r.folder) & (clean.seed == r.seed) & (r.rho == 0.5))]
        else:
            ref = clean[clean.config != r.config]
        v = ref[col].dropna()
        out[i] = v.max() if len(v) else np.nan
    return out


def rates(flag: pd.Series, d: pd.DataFrame) -> dict:
    return {t: (float(flag[d.truth == t].mean()) if (d.truth == t).any() else float("nan"), int((d.truth == t).sum()))
            for t in ("reliant", "weak", "clean")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="runs/single_model")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.root) / a.out
    out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    flags = {}
    for scheme in ("same", "transfer"):
        for col in READOUTS:
            flags[(scheme, col)] = d[col] > thresholds(d, col, scheme)
        for key, (members, _, _) in RULES.items():
            flags[(scheme, key)] = np.logical_or.reduce([flags[(scheme, m)] for m in members])
    for col in SIGNED:
        flags[("zero", col)] = d[col] > 0

    def row(scheme, key, label, needs, mask=None):
        m = np.ones(len(d), bool) if mask is None else mask
        f = pd.Series(np.asarray(flags[(scheme, key)])[m], index=d.index[m])
        r = rates(f, d[m])
        return {"scheme": scheme, "readout": key, "label": label, "needs": needs,
                "sens_reliant": r["reliant"][0], "n_reliant": r["reliant"][1],
                "flag_weak": r["weak"][0], "n_weak": r["weak"][1], "fpr_clean": r["clean"][0], "n_clean": r["clean"][1]}

    rows = []
    for scheme in ("same", "transfer"):
        for col, (lbl, nd) in READOUTS.items():
            rows.append(row(scheme, col, lbl, nd))
        for key, (_, lbl, nd) in RULES.items():
            rows.append(row(scheme, key, lbl, nd))
    src = d.kind.isin(["device", "site"]).values
    for col, lbl in SIGNED.items():
        rows.append(row("zero", col, lbl, "source labels", src))
    T = pd.DataFrame(rows)

    # sensitivity by shortcut type (same-pipeline reference) for the main read-outs
    types = {"out-of-band": d.kind.isin(["hf", "baseline"]).values, "amplitude": (d.kind == "gain").values,
             "source": src}
    bytype = []
    for col in ("free_ser", "br", "gain", "two_probes", "probes_or_diffusion", "pgd_free_ser", "saliency_ser", "ig_ser"):
        lbl = READOUTS.get(col, RULES.get(col, ("", "", "")))[0] if col in READOUTS else RULES[col][1]
        r = {"readout": lbl}
        for t, m in types.items():
            f = np.asarray(flags[("same", col)])[m]
            tr = d.truth.values[m]
            r[f"{t}_sens"] = float(f[tr == "reliant"].mean()) if (tr == "reliant").any() else float("nan")
            r[f"{t}_n"] = int((tr == "reliant").sum())
            r[f"{t}_fpr"] = float(f[tr == "clean"].mean())
        bytype.append(r)
    B = pd.DataFrame(bytype)

    # how far apart are the clean baselines? (why transferred thresholds fail)
    base = d[d.rho == 0.5].groupby("config")[list(READOUTS)].median()

    pct = lambda v: "–" if pd.isna(v) else f"{100 * v:.0f}%"
    L = ["# Single-model decisions from reference thresholds", "",
         f"{len(d)} classifiers. Reliant: G ≥ {G_RELIANT} (n = {(d.truth == 'reliant').sum()}); "
         f"weak: ρ > 0.5, G < {G_RELIANT} (n = {(d.truth == 'weak').sum()}); clean: ρ = 0.5 (n = {(d.truth == 'clean').sum()}).",
         "Threshold = the largest value among the clean reference classifiers (tested classifier left out).", ""]
    for scheme, title in (("same", "Reference: clean models of the SAME dataset × architecture"),
                          ("transfer", "Reference: clean models of the OTHER settings (transferred threshold)")):
        L += [f"## {title}", "", "| read-out | needs | reliant flagged | weak flagged | clean flagged (false positive) |",
              "|---|---|---|---|---|"]
        for r in T[T.scheme == scheme].itertuples():
            L.append(f"| {r.label} | {r.needs} | {pct(r.sens_reliant)} (n={r.n_reliant}) | {pct(r.flag_weak)} (n={r.n_weak}) | "
                     f"{pct(r.fpr_clean)} (n={r.n_clean}) |")
        L.append("")
    L += ["## No reference: signed device shift > 0 (source shortcuts only)", "",
          "| read-out | reliant flagged | weak flagged | clean flagged |", "|---|---|---|---|"]
    for r in T[T.scheme == "zero"].itertuples():
        L.append(f"| {r.label} | {pct(r.sens_reliant)} (n={r.n_reliant}) | {pct(r.flag_weak)} (n={r.n_weak}) | {pct(r.fpr_clean)} (n={r.n_clean}) |")
    L += ["", "## Same-pipeline reference, by shortcut type: reliant flagged / clean flagged", "",
          "| read-out | out-of-band | amplitude | source |", "|---|---|---|---|"]
    for _, r in B.iterrows():
        L.append(f"| {r['readout']} | " + " | ".join(f"{pct(r[f'{t}_sens'])} / {pct(r[f'{t}_fpr'])}" for t in types) + " |")
    L += ["", "## Median read-out of clean (ρ = 0.5) classifiers per setting", "",
          "| setting | " + " | ".join(READOUTS[c][0] for c in READOUTS) + " |", "|---|" + "---|" * len(READOUTS)]
    for cfg, r in base.iterrows():
        L.append(f"| {cfg} | " + " | ".join(f"{r[c]:.3f}" for c in READOUTS) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    T.to_csv(out / "rules.csv", index=False)
    B.to_csv(out / "by_type.csv", index=False)
    d.assign(**{f"flag_{s}_{k}": np.asarray(v) for (s, k), v in flags.items()}).to_csv(out / "rows.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"rules": T.to_dict("records"), "by_type": B.to_dict("records"),
                                                  "clean_median": base.to_dict()}, indent=2, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
