"""Combine several E2 sweeps (one per planted-shortcut kind) into one table and figure.

    python scripts/analyze_sweeps.py runs/ptbxl_planted_sweep runs/sweep_hf runs/sweep_gain --out runs/e2_all

Rows are rebuilt from each run's clf_*.json + audit_*/results.json, so the statistics are always
recomputed with the current definitions (also for sweeps finished before they existed).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf.audit import sweep_stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", default="runs/e2_all")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

all_s = {}
for d in map(Path, a.dirs):
    if not d.exists():
        print(f"[skip] {d} does not exist")
        continue
    meta = json.loads((d / "sweep_summary.json").read_text(encoding="utf-8")) if (d / "sweep_summary.json").exists() else {}
    kind = (meta.get("shortcut") or {}).get("kind") or ("baseline" if "planted" in d.name else d.name.replace("sweep_", ""))
    strength = (meta.get("shortcut") or {}).get("strength")
    rows = []
    for cj in sorted(d.glob("clf_rho*_s*.json")):
        m = re.match(r"clf_rho([\d.]+)_s(\d+)\.json", cj.name)
        aj = d / f"audit_rho{m.group(1)}_s{m.group(2)}" / "results.json"
        if not aj.exists():
            continue
        rows.append(sweep_stats.row_from_results(float(m.group(1)), int(m.group(2)),
                                                 json.loads(cj.read_text(encoding="utf-8")),
                                                 json.loads(aj.read_text(encoding="utf-8")), kind, strength))
    if len(rows) < 4:
        print(f"[skip] {d}: only {len(rows)} finished classifiers")
        continue
    s = sweep_stats.summarize(rows)
    all_s[kind] = s
    print(f"\n===== {kind} ({d})")
    sweep_stats.print_summary(s)

lines = ["# E2 — planted shortcuts, all kinds", "",
         "Spearman correlation between the audit metric and the true reliance gap "
         "(AUROC: separating rho >= 0.9 from the lowest rho). Primary metrics: SER (label-free) and planted share.", "",
         "| kind | n | metric | diffusion ρ | PGD ρ | diffusion AUROC | PGD AUROC | G1: diffusion − PGD (95% CI) |",
         "|---|---|---|---|---|---|---|---|"]
for kind, s in all_s.items():
    for name in ("ser", "planted_share", "constraint_cost"):
        f, p = s["metrics"].get(f"free:{name}"), s["metrics"].get(f"pgd_free:{name}")
        if not f or not p:
            continue
        g = s.get(f"g1_spearman_diff_{name}")
        gtxt = f"{g['diffusion_minus_pgd']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]" if g else "–"
        lines.append(f"| {kind} | {s['n_classifiers']} | {name} | {f['spearman']:+.2f} | {p['spearman']:+.2f} | "
                     f"{f['auroc_rho>=0.9_vs_lowest']:.2f} | {p['auroc_rho>=0.9_vs_lowest']:.2f} | {gtxt} |")
(out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "summary.json").write_text(json.dumps(all_s, indent=2), encoding="utf-8")
print("\n" + "\n".join(lines))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = list(all_s)
    fig, ax = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.4), squeeze=False)
    for j, kind in enumerate(kinds):
        s = all_s[kind]
        for method, col, lab in (("free", "#C02034", "diffusion"), ("pgd_free", "#8C8C8C", "PGD")):
            mb = s["metrics"][f"{method}:ser"]["mean_by_rho"]
            xs = [float(k) for k in mb]; ax[0, j].plot(xs, list(mb.values()), "o-", color=col, label=lab)
        ax[0, j].set_title(f"{kind}: SER vs ρ"); ax[0, j].set_xlabel("ρ (shortcut–label correlation)")
        ax[0, j].set_ylabel("SER (edit energy outside 0.5–40 Hz / gain)")
        ax[0, j].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "ser_by_rho.png", dpi=160)
    print(f"\nsaved {out / 'summary.md'} and {out / 'ser_by_rho.png'}")
except Exception as e:  # plotting is optional
    print("[plot skipped]", e)
