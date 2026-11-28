"""Ablation of the diffusion inversion depth t_start on E3b (real recorder shortcut, PTB-XL, ResNet1D).

The same 20 E3b classifiers and the same 240 audit ECGs are audited again with t_start in {150, 400}
(main analysis: 250). Nothing is retrained. PGD does not use t_start, so its rows are a sanity check:
they should be identical across folders.

    python scripts/ablation_report.py runs/ablation/tstart150=150 runs/e3b_device=250 runs/ablation/tstart400=400
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf.audit import sweep_stats  # noqa: E402

READOUTS = [("free_device_shift", "device shift, diffusion"), ("free_ser", "SER, diffusion"),
            ("free_flip", "flip rate, diffusion"), ("free_median_rel_l2", "median rel-L2 of flipped, diffusion"),
            ("pgd_free_device_shift", "device shift, PGD (sanity: independent of t_start)")]


def load(folder: str):
    p = Path(folder) / "sweep_rows.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found (run `python run.py ablation` first)")
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")
    return [{k: num(v) for k, v in r.items() if k != "kind"} for r in rows]


def stats(rows, key):
    gap = np.array([r["reliance_gap"] for r in rows])
    rho = np.array([r["rho"] for r in rows])
    v = np.array([r.get(key, np.nan) for r in rows])
    s, _ = sweep_stats._spearman(gap, v)
    return {"spearman": s, "auroc_09_vs_05": sweep_stats._auroc(v[rho == 0.9], v[rho == 0.5]),
            "mean": float(np.nanmean(v)), "n": int(np.sum(~np.isnan(v)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="FOLDER=T_START")
    ap.add_argument("--out", default="runs/ablation/tstart_summary")
    a = ap.parse_args()
    runs = sorted(((int(t), f) for f, t in (x.rsplit("=", 1) for x in a.runs)))
    res = {t: {k: stats(load(f), k) for k, _ in READOUTS} for t, f in runs}
    L = ["# Ablation: diffusion inversion depth t_start (E3b, PTB-XL, ResNet1D)", "",
         "Same 20 classifiers (4 rho x 5 seeds) and 240 audit ECGs; only t_start changes (main analysis 250).",
         "Cells: Spearman with the reliance gap (AUROC rho 0.9 vs 0.5); flip rate and edit size are means.", "",
         "| read-out | " + " | ".join(f"t_start = {t}" for t, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    for k, label in READOUTS:
        cells = []
        for t, _ in runs:
            s = res[t][k]
            if k in ("free_flip", "free_median_rel_l2"):
                cells.append(f"{s['mean']:.3f}")
            else:
                cells.append(f"{s['spearman']:+.2f} ({s['auroc_09_vs_05']:.2f})")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({str(t): r for t, r in res.items()}, indent=2), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[OK] {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
