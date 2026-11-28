"""One markdown report of every robustness check that has finished (run after `python run.py more`).

    python scripts/robustness_report.py --out runs/robustness

Sections (each only if its results exist):
  controls      random equal-norm edits; probe battery with mismatched strengths (specificity matrix)
  e3b           E3b with all seeds (device shift, SER, probes vs reliance gap)
  arch2         Inception1D: E2 per artefact + E3b
  prior2        second diffusion prior: E1 audit and E3b, prior 1 vs prior 2
  d2            second dataset (CinC 2021, AF): E2 per artefact + E3b by site
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf.audit import sweep_stats  # noqa: E402

PROBES = ("gain", "baseline", "hf")


def rows_of(d: Path, kind_hint=None, clf_fallback=()):
    meta = json.loads((d / "sweep_summary.json").read_text(encoding="utf-8")) if (d / "sweep_summary.json").exists() else {}
    kind = (meta.get("shortcut") or {}).get("kind") or kind_hint or d.name
    rows = []
    for aj in sorted(d.glob("audit_rho*_s*/results.json")):
        m = re.match(r"audit_rho([\d.]+)_s(\d+)", aj.parent.name)
        cj = Path(meta.get("clf_dir", d)) / f"clf_rho{m.group(1)}_s{m.group(2)}.json"
        for alt in (d / cj.name, *(Path(c) / cj.name for c in clf_fallback)):
            if cj.exists():
                break
            cj = alt
        if not cj.exists():
            print(f"[robustness] skipped {aj.parent} (no classifier json)")
            continue
        rows.append(sweep_stats.row_from_results(float(m.group(1)), int(m.group(2)), json.loads(cj.read_text(encoding="utf-8")),
                                                 json.loads(aj.read_text(encoding="utf-8")), kind, None))
    return rows


def auroc_09(rows, key):
    a = [r[key] for r in rows if r["rho"] == 0.9 and r.get(key) is not None]
    b = [r[key] for r in rows if r["rho"] == 0.5 and r.get(key) is not None]
    return sweep_stats._auroc(a, b)


def table(rows, keys):
    gap = [r["reliance_gap"] for r in rows]
    out = ["| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |", "|---|---|---|---|"]
    for k, label in keys:
        v = [r.get(k) for r in rows]
        if all(x is None for x in v):
            continue
        s, p = sweep_stats._spearman(gap, [np.nan if x is None else x for x in v])
        by = " / ".join(f"{np.nanmean([r[k] for r in rows if r['rho'] == q and r.get(k) is not None]):.3f}"
                        for q in sorted({r["rho"] for r in rows}))
        out.append(f"| {label} | {s:+.2f} (p={p:.3f}) | {auroc_09(rows, k):.2f} | {by} |")
    gap_by = " / ".join(f"{np.mean([r['reliance_gap'] for r in rows if r['rho'] == q]):.2f}" for q in sorted({r['rho'] for r in rows}))
    out.append(f"\nn = {len(rows)} classifiers; reliance gap by ρ: {gap_by}")
    return out


KEYS = [("free_ser", "SER diffusion"), ("pgd_free_ser", "SER PGD"), ("free_planted_share", "planted share diffusion"),
        ("pgd_free_planted_share", "planted share PGD"), ("free_device_shift", "device shift diffusion"),
        ("pgd_free_device_shift", "device shift PGD")]


def add_probe(rows, probe_csv: Path):
    if not probe_csv.exists():
        return rows
    with open(probe_csv, encoding="utf-8") as f:
        P = {(r["kind"], float(r["rho"]), int(r["seed"])): r for r in csv.DictReader(f)}
    for r in rows:
        p = P.get((r["kind"], r["rho"], r["seed"]))
        if p:
            for k in PROBES:
                r[f"probe_{k}_ratio"] = float(p[f"probe_{k}"]) / (float(p["probe_control"]) + 1e-8)
    return rows


PKEYS = [(f"probe_{k}_ratio", f"probe {k} / control") for k in PROBES]


def section_sweeps(lines, title, dirs):
    found = [d for d in dirs if Path(d).exists() and list(Path(d).glob("audit_rho*"))]
    if not found:
        return
    lines += [f"## {title}", ""]
    for d in found:
        rows = rows_of(Path(d))
        for cand in (Path(d) / "probe" / "probe_rows.csv", Path(d).parent / "e2b_probe" / "probe_rows.csv"):
            add_probe(rows, cand)
        lines += [f"### {d} ({rows[0]['kind'] if rows else '?'})", ""] + table(rows, KEYS + PKEYS) + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/robustness")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = ["# Robustness report", ""]

    rc = Path("runs/controls/random_edits/summary.json")
    if rc.exists():
        S = json.loads(rc.read_text(encoding="utf-8"))
        L += ["## Random equal-norm edits (flip rate; counterfactual flip rate for comparison)", "",
              "| group | n | white @PGD size | in-band @PGD size | white @diffusion size | in-band @diffusion size | white @3× | in-band @3× | max over classifiers (in-band @3×) | counterfactual diffusion / PGD |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for g, v in S.items():
            L.append(f"| {g} | {v['n_classifiers']} | {v['flip_white_pgd']:.3f} | {v['flip_inband_pgd']:.3f} | {v['flip_white_diffusion']:.3f} | "
                     f"{v['flip_inband_diffusion']:.3f} | {v['flip_white_3x_diffusion']:.3f} | {v['flip_inband_3x_diffusion']:.3f} | "
                     f"{v['max_flip_inband_3x_diffusion']:.3f} | {v['cf_flip_diffusion']:.2f} / {v['cf_flip_pgd']:.2f} |")
        L.append("")
    pa = Path("runs/controls/probe_alt/probe_rows.csv")
    if pa.exists():
        with open(pa, encoding="utf-8") as f:
            R = list(csv.DictReader(f))
        L += ["## Probe battery with mismatched strengths: AUROC ρ 0.9 vs 0.5 of probe / control", "",
              "| planted | amplitude | baseline | high-freq. | raw amplitude | Spearman amplitude/control |", "|---|---|---|---|---|---|"]
        for kind in sorted({r["kind"] for r in R}):
            K = [r for r in R if r["kind"] == kind]
            for r in K:
                for k in PROBES:
                    r[f"q_{k}"] = float(r[f"probe_{k}"]) / (float(r["probe_control"]) + 1e-8)
                r["rho"], r["reliance_gap"], r["raw"] = float(r["rho"]), float(r["reliance_gap"]), float(r["probe_gain"])
            cells = [f"{auroc_09(K, f'q_{k}'):.2f}" for k in PROBES]
            s = sweep_stats._spearman([r["reliance_gap"] for r in K], [r["q_gain"] for r in K])[0]
            L.append(f"| {kind} | " + " | ".join(cells) + f" | {auroc_09(K, 'raw'):.2f} | {s:+.2f} |")
        L.append("")

    section_sweeps(L, "E3b, all seeds (ResNet1D)", ["runs/e3b_device"])
    section_sweeps(L, "Second architecture (Inception1D)", ["runs/arch2/sweep_baseline", "runs/arch2/sweep_hf",
                                                             "runs/arch2/sweep_gain", "runs/arch2/e3b_device"])
    section_sweeps(L, "Second dataset (CinC 2021, AF)", ["runs/cinc/sweep_baseline", "runs/cinc/sweep_hf",
                                                          "runs/cinc/sweep_gain", "runs/cinc/e3b_site"])

    p1, p2 = Path("runs/ptbxl_clean/audit_MI/results.json"), Path("runs/prior2/audit_MI/results.json")
    if p1.exists() and p2.exists():
        A, B = (json.loads(p.read_text(encoding="utf-8")) for p in (p1, p2))
        L += ["## Second diffusion prior: E1 audit, prior 1 vs prior 2", "", "| quantity | prior 1 | prior 2 |", "|---|---|---|"]
        for m in ("free", "phys"):
            L.append(f"| {m}: flip rate | {A[m]['flip_rate']:.3f} | {B[m]['flip_rate']:.3f} |")
            L.append(f"| {m}: median edit | {A[m]['median_rel_l2_flipped']:.3f} | {B[m]['median_rel_l2_flipped']:.3f} |")
            L.append(f"| {m}: SER | {A[m]['edit_shares']['ser']:.3f} | {B[m]['edit_shares']['ser']:.3f} |")
            L.append(f"| {m}: beat-locked | {A[m]['edit_shares']['beat_locked']:.3f} | {B[m]['edit_shares']['beat_locked']:.3f} |")
        L.append("")
    if Path("runs/prior2/e3b_device").exists():
        r1 = {(r["rho"], r["seed"]): r for r in rows_of(Path("runs/e3b_device"))}
        r2 = rows_of(Path("runs/prior2/e3b_device"), clf_fallback=("runs/e3b_device",))  # prior-2 run re-audits the E3b classifiers
        for r in r2:  # classifiers are shared: take the gap from the original run
            if (r["rho"], r["seed"]) in r1:
                r["reliance_gap"] = r1[(r["rho"], r["seed"])]["reliance_gap"]
        L += ["## Second diffusion prior: E3b re-audited", ""] + table(r2, KEYS[:2] + KEYS[4:])
        pairs = [(r1[(r["rho"], r["seed"])]["free_device_shift"], r["free_device_shift"]) for r in r2 if (r["rho"], r["seed"]) in r1]
        if len(pairs) > 3:
            s = sweep_stats._spearman([p[0] for p in pairs], [p[1] for p in pairs])[0]
            L.append(f"\nSame classifiers, prior 1 vs prior 2: Spearman of diffusion device shift = {s:+.2f} (n = {len(pairs)})")
        L.append("")

    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
