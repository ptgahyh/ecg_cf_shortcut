"""Collect leave-source-out runs (E3) into one table and relate audit statistics to the AUROC drop.

Layout written by `python run.py e3`:
    <root>/src<k>/clf.pt, clf.json, audit/results.json            (seed 0)
    <root>/src<k>/clf_s<j>.pt, clf_s<j>.json, audit_s<j>/results.json  (seed j)
    <root>/probe/probe_real.csv                                     (invariance probe, optional)

    python scripts/collect_lso.py runs/lso

With 4 sources the per-source table is descriptive; the Spearman over runs (sources x seeds) is
reported with that caveat (seeds of the same source are not independent).
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

root = Path(sys.argv[1])
probe = {}
pf = root / "probe" / "probe_real.csv"
if pf.exists():
    with open(pf, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            probe[r["run"].replace("\\", "/")] = r

rows = []
for cj in sorted(root.glob("src*/clf*.json")):
    m = re.match(r"clf(?:_s(\d+))?\.json", cj.name)
    if not m:
        continue
    seed = int(m.group(1) or 0)
    aj = cj.parent / ("audit" if seed == 0 else f"audit_s{seed}") / "results.json"
    if not aj.exists():
        continue
    c = json.loads(cj.read_text(encoding="utf-8"))
    a = json.loads(aj.read_text(encoding="utf-8"))
    row = {"source": cj.parent.name, "seed": seed, "lso_drop": c.get("lso_drop"),
           "auroc_in": c["test"]["test_neutral"], "auroc_out": c["test"].get("test_holdout"),
           "free_ser": a["free"]["edit_shares"]["ser"], "pgd_ser": a["pgd_free"]["edit_shares"]["ser"],
           "recon_ser": a["recon_edit_shares"]["ser"],
           "free_beat_locked": a["free"]["edit_shares"]["beat_locked"],
           "pgd_beat_locked": a["pgd_free"]["edit_shares"]["beat_locked"],
           "free_median_rel_l2": a["free"]["median_rel_l2_flipped"],
           "pgd_median_rel_l2": a["pgd_free"]["median_rel_l2_flipped"],
           "constraint_cost": a["constraint_cost"]}
    p = probe.get(f"{cj.parent.name}/{cj.stem}")
    if p:
        for k in ("probe_gain", "probe_baseline", "probe_hf", "probe_control", "probe_gain_x2_signed"):
            row[k] = float(p[k])
    rows.append(row)
if not rows:
    sys.exit("no runs found")

keys = list(dict.fromkeys(k for r in rows for k in r))
with open(root / "lso_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

num = [k for k in keys if k not in ("source", "seed")]
print(f"{'source':<7}{'n':>3}" + "".join(f"{k[:13]:>14}" for k in num))
for s in sorted({r["source"] for r in rows}):
    R = [r for r in rows if r["source"] == s]
    vals = [np.nanmean([np.nan if r.get(k) is None else r[k] for r in R]) for k in num]
    print(f"{s:<7}{len(R):>3}" + "".join(f"{v:>14.3f}" for v in vals))

drop = np.array([r["lso_drop"] for r in rows], float)
if len(rows) >= 4 and len(set(drop)) > 2:
    print(f"\nSpearman(lso_drop, ·) over {len(rows)} runs (seeds of one source are correlated -> descriptive):")
    for k in [k for k in num if k not in ("lso_drop", "auroc_in", "auroc_out")]:
        v = np.array([np.nan if r.get(k) is None else r[k] for r in rows], float)
        ok = ~np.isnan(v)
        if ok.sum() >= 4 and len(set(v[ok])) > 1:
            rr, pp = spearmanr(drop[ok], v[ok])
            print(f"   {k:<22} {rr:+.2f}  (p={pp:.3f}, n={ok.sum()})")
print(f"\nsaved {root / 'lso_table.csv'}")
