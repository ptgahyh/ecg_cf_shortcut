"""Sensitivity analyses of the label-free read-outs and of the two-probe rule (Tables S11 and S16 of the paper).

1. Spearman with the reliance gap G with and without the rho = 1 classifiers, and for the two probes divided by
   the spread of the target logit (sigma_z) or replaced by their flip rate.
2. Two-probe rule (band restriction OR amplitude) with raw, sigma_z-scaled and flip-rate probes, for two sets of
   reference classifiers and several cut-offs on G; rates with references from the same sweep only.

Defined after the main results were known: exploratory. Reads the saved rows only (CPU, a few seconds).

    python scripts/sensitivity.py            # -> runs/sensitivity/summary.{md,json}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_stats import sp  # noqa: E402
from single_model import G_RELIANT, load, thresholds  # noqa: E402

FULL = {"free_ser": "SER, diffusion", "pgd_free_ser": "SER, PGD", "br": "BR", "gain": "AP"}
SCALED = {"br_sz": "BR / sigma_z", "gain_sz": "AP / sigma_z", "br_flip": "BR, flip rate", "gain_flip": "AP, flip rate",
          "logit_sd": "sigma_z"}
RULES = {"raw": ("br", "gain"), "divided by sigma_z": ("br_sz", "gain_sz"), "flip rate": ("br_flip", "gain_flip")}
SCHEMES = {"same": "same setting", "transfer": "other settings"}
CUTOFFS = (0.10, 0.15, 0.20, 0.25)


def same_sweep_thresholds(d: pd.DataFrame, col: str) -> np.ndarray:
    """Per-row threshold = max over the other rho = 0.5 classifiers of the same sweep."""
    clean = d[d.rho == 0.5]
    return np.array([clean[(clean.folder == r.folder) & ~((clean.seed == r.seed) & (r.rho == 0.5))][col].max()
                     for r in d.itertuples(index=False)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="runs/sensitivity")
    a = ap.parse_args()
    d = load(Path(a.root)).reset_index(drop=True)
    d["br_sz"], d["gain_sz"] = d.br / d.logit_sd, d.gain / d.logit_sd

    # 1. correlations per sweep
    rows = []
    for (s, k), g in d.groupby(["setting", "kind"], sort=True):
        h = g[g.rho < 1]
        r = {"setting": s, "kind": k, "n": len(g), "n_without_rho1": len(h)}
        for c in FULL:
            r[c], r[c + "_without_rho1"] = sp(g[c], g.reliance_gap), sp(h[c], h.reliance_gap)
        for c in SCALED:
            r[c] = sp(g[c], g.reliance_gap)
        rows.append(r)
    C = pd.DataFrame(rows)
    num = [c for c in C.columns if c not in ("setting", "kind", "n", "n_without_rho1")]

    # 2. two-probe rule
    src = d.kind.isin(["device", "site"]).values
    truth = {t: (d.truth == t).values for t in ("reliant", "weak", "clean")}
    masks = {**truth, "clean source": truth["clean"] & src}
    flags = {(v, s): np.logical_or.reduce([(d[c] > thresholds(d, c, s)).values for c in cols])
             for v, cols in RULES.items() for s in SCHEMES}
    rules = [{"probes": v, "references": SCHEMES[s], **{m: [int(f[i].sum()), int(i.sum())] for m, i in masks.items()}}
             for (v, s), f in flags.items()]
    linked = (d.rho > 0.5).values
    cut = [{"G_min": g, "n": int((linked & (d.reliance_gap >= g)).sum()),
            **{v: float(flags[(v, "same")][linked & (d.reliance_gap >= g).values].mean()) for v in ("raw", "divided by sigma_z")}}
           for g in CUTOFFS]
    sweep = {}
    for c in ("free_ser", "br"):
        f = (d[c] > same_sweep_thresholds(d, c)).values
        sweep[c] = {"reliant": float(f[truth["reliant"]].mean()), "clean": float(f[truth["clean"]].mean())}

    L = ["# Sensitivity analyses (exploratory)", "", f"{len(d)} classifiers. Spearman with the reliance gap G; "
         "all classifiers / without the rho = 1 classifiers.", "",
         "| sweep | " + " | ".join([*FULL.values(), *SCALED.values()]) + " |", "|---|" + "---|" * (len(FULL) + len(SCALED))]
    line = lambda r: " | ".join([f"{r[c]:+.2f} / {r[c + '_without_rho1']:+.2f}" for c in FULL] + [f"{r[c]:+.2f}" for c in SCALED])
    L += [f"| {r.setting}, {r.kind} | {line(r)} |" for _, r in C.iterrows()]
    L += [f"| **mean** | {line(C[num].mean())} |", "", "## Two-probe rule (band restriction OR amplitude)", "",
          f"Reliant: G >= {G_RELIANT}; weak: rho > 0.5 and G < {G_RELIANT}; clean: rho = 0.5.", "",
          "| probes | references | reliant | weak | clean | clean, source sweeps |", "|---|---|---|---|---|---|"]
    L += [f"| {r['probes']} | {r['references']} | " + " | ".join(f"{r[m][0]}/{r[m][1]} ({r[m][0] / r[m][1]:.0%})" for m in masks) + " |"
          for r in rules]
    L += ["", "## Share flagged by cut-off on G (rho > 0.5, same-setting references)", "", "| G >= | n | raw | divided by sigma_z |", "|---|---|---|---|"]
    L += [f"| {r['G_min']:.2f} | {r['n']} | {r['raw']:.0%} | {r['divided by sigma_z']:.0%} |" for r in cut]
    L += ["", "## References from the same sweep only", "", "| read-out | reliant flagged | clean flagged |", "|---|---|---|"]
    L += [f"| {FULL[c]} | {v['reliant']:.0%} | {v['clean']:.0%} |" for c, v in sweep.items()]

    out = Path(a.root) / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"correlations": C.to_dict("records"), "mean": C[num].mean().to_dict(), "rules": rules,
                                                  "cutoffs": cut, "same_sweep": sweep}, indent=2, default=float), encoding="utf-8")
    print("\n".join(L) + f"\n\n[OK] {out / 'summary.md'}")


if __name__ == "__main__":
    main()
