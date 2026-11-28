"""Compare every audit before and after the Parseval fix of decompose.band_energy_split (20/11/2026).

`python run.py reaudit` moves each old audit to runs/_truoc_sua_parseval/<same path> and audits the same
classifiers again with the fixed read-outs. This script reads both versions and writes

    runs/reaudit/so_sanh.md         human-readable summary (one table per question)
    runs/reaudit/so_sanh.json       the same numbers, for rebuilding the paper tables
    runs/reaudit/so_sanh_rows.csv   one row per classifier: old and new read-outs side by side

Checks:
  1. Reproduction: the counterfactuals must be the same as before (flip rate, edit size, device shift do not
     depend on the read-out). Large differences mean the audit was not reproduced, not a read-out change.
  2. Read-outs: mean SER / planted share old -> new, and the Spearman correlation with G (AUROC rho 0.9 vs 0.5).
  3. Attribution maps (runs/attribution, runs/foundation/attribution*): same comparison.
  4. HuBERT-ECG extras: IG with a blurred baseline, and the audit on one fixed set of ECGs.

CPU only, a few seconds:  python scripts/reaudit_compare.py
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN columns (e.g. no device shift)
OLD = Path("runs/_truoc_sua_parseval")
SWEEPS = [  # (label, folder)
    ("PTB-XL ResNet1D, hf", "runs/sweep_hf"),
    ("PTB-XL ResNet1D, baseline", "runs/ptbxl_planted_sweep"),
    ("PTB-XL ResNet1D, gain", "runs/sweep_gain"),
    ("PTB-XL ResNet1D, recorder", "runs/e3b_device"),
    ("PTB-XL Inception1D, hf", "runs/arch2/sweep_hf"),
    ("PTB-XL Inception1D, baseline", "runs/arch2/sweep_baseline"),
    ("PTB-XL Inception1D, gain", "runs/arch2/sweep_gain"),
    ("PTB-XL Inception1D, recorder", "runs/arch2/e3b_device"),
    ("CinC ResNet1D, hf", "runs/cinc/sweep_hf"),
    ("CinC ResNet1D, baseline", "runs/cinc/sweep_baseline"),
    ("CinC ResNet1D, gain", "runs/cinc/sweep_gain"),
    ("CinC ResNet1D, hospital", "runs/cinc/e3b_site"),
    ("prior 2, recorder", "runs/prior2/e3b_device"),
    ("t_start 150, recorder", "runs/ablation/tstart150"),
    ("t_start 400, recorder", "runs/ablation/tstart400"),
    ("HuBERT-ECG, hf", "runs/foundation/sweep_hf"),
    ("HuBERT-ECG, recorder", "runs/foundation/e3b_device"),
]
SINGLE = [("E1 clean classifier", "runs/ptbxl_clean/audit_MI"), ("E1 with prior 2", "runs/prior2/audit_MI")]
READ = ["free_ser", "pgd_free_ser", "free_planted_share", "pgd_free_planted_share"]
SAME = ["free_flip", "pgd_free_flip", "free_median_rel_l2", "pgd_free_median_rel_l2", "free_device_shift",
        "pgd_free_device_shift"]
ATTR = [("runs/attribution", "main"), ("runs/foundation/attribution", "HuBERT-ECG")]
METHODS = ("saliency", "ig", "shap")


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank().values, pd.Series(b).rank().values
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def score(df, col):
    d = df[["rho", "reliance_gap", col]].dropna()
    if d.empty:
        return float("nan"), float("nan")
    return spearman(d[col], d.reliance_gap), auroc(d[d.rho == 0.9][col], d[d.rho == 0.5][col])


def fmt(sp, au):
    return "–" if np.isnan(sp) else f"{sp:+.2f} ({au:.2f})"


def read_csv(p: Path):
    return pd.read_csv(p) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/reaudit")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Kiểm toán lại sau khi sửa lỗi Parseval: trước / sau", "",
         f"Bản cũ: `{OLD}/…`. Bản mới: thư mục gốc. Ô dạng `Spearman (AUROC ρ 0,9 vs 0,5)`.", ""]
    J = {"sweeps": {}, "single": {}, "attribution": {}, "extras": {}}
    allrows = []

    # 1-2. counterfactual sweeps
    L += ["## 1. Tái lập counterfactual (phải gần như bằng nhau)", "",
          "| sweep | n cũ/mới | max Δ flip | max Δ rel-L2 | max Δ device shift |", "|---|---|---|---|---|"]
    tabs = []
    for label, folder in SWEEPS:
        new, old = read_csv(Path(folder) / "sweep_rows.csv"), read_csv(OLD / Path(folder).relative_to("runs") / "sweep_rows.csv")
        if new is None or old is None:
            L.append(f"| {label} | {'–' if old is None else len(old)}/{'–' if new is None else len(new)} | chưa có | | |")
            continue
        m = old.merge(new, on=["rho", "seed"], suffixes=("_old", "_new"))
        m.insert(0, "sweep", label)
        allrows.append(m)
        dmax = {}
        for c in SAME:
            if f"{c}_old" in m and f"{c}_new" in m:
                dmax[c] = float(np.nanmax(np.abs(m[f"{c}_new"] - m[f"{c}_old"])))
        flip = max(dmax.get("free_flip", np.nan), dmax.get("pgd_free_flip", np.nan))
        rel = max(dmax.get("free_median_rel_l2", np.nan), dmax.get("pgd_free_median_rel_l2", np.nan))
        dsh = dmax.get("free_device_shift", float("nan"))
        L.append(f"| {label} | {len(old)}/{len(new)} | {flip:.3f} | {rel:.4f} | " + ("–" if np.isnan(dsh) else f"{dsh:.3f}") + " |")
        rec = {"n_old": len(old), "n_new": len(new), "max_abs_diff": dmax, "reliance_gap_max_diff":
               float(np.nanmax(np.abs(m.reliance_gap_new - m.reliance_gap_old)))}
        g = m.rename(columns={"reliance_gap_new": "reliance_gap"})
        for c in READ:
            if f"{c}_old" not in m or m[f"{c}_old"].isna().all():
                continue
            so, ao = score(g.rename(columns={f"{c}_old": "v"}), "v")
            sn, an = score(g.rename(columns={f"{c}_new": "v"}), "v")
            rec[c] = {"mean_old": float(m[f"{c}_old"].mean()), "mean_new": float(m[f"{c}_new"].mean()),
                      "mean_by_rho_old": m.groupby("rho")[f"{c}_old"].mean().round(4).to_dict(),
                      "mean_by_rho_new": m.groupby("rho")[f"{c}_new"].mean().round(4).to_dict(),
                      "spearman_old": so, "auroc_old": ao, "spearman_new": sn, "auroc_new": an,
                      "rank_corr_old_new": spearman(m[f"{c}_old"], m[f"{c}_new"])}
        J["sweeps"][label] = rec
        tabs.append((label, rec))
    L += ["", "## 2. Read-out của counterfactual: trung bình và tương quan với G", "",
          "| sweep | read-out | trung bình cũ → mới | theo ρ (mới) | cũ | mới | hạng cũ~mới |",
          "|---|---|---|---|---|---|---|"]
    for label, rec in tabs:
        for c in READ:
            if c not in rec:
                continue
            r = rec[c]
            byrho = " / ".join(f"{v:.3f}" for v in r["mean_by_rho_new"].values())
            L.append(f"| {label} | {c} | {r['mean_old']:.3f} → {r['mean_new']:.3f} | {byrho} | "
                     f"{fmt(r['spearman_old'], r['auroc_old'])} | {fmt(r['spearman_new'], r['auroc_new'])} | "
                     f"{r['rank_corr_old_new']:.3f} |")
    # label-free summary over the 12 main sweeps
    main12 = [lab for lab, _ in SWEEPS[:12]]
    for c in ("free_ser", "pgd_free_ser"):
        so = [J["sweeps"][s][c]["spearman_old"] for s in main12 if s in J["sweeps"] and c in J["sweeps"][s]]
        sn = [J["sweeps"][s][c]["spearman_new"] for s in main12 if s in J["sweeps"] and c in J["sweeps"][s]]
        if sn:
            J["sweeps"][f"12 sweeps / {c}"] = {"mean_old": float(np.mean(so)), "worst_old": float(np.min(so)),
                                               "mean_new": float(np.mean(sn)), "worst_new": float(np.min(sn)), "n": len(sn)}
            L.append(f"| **{len(sn)} sweep chính** | {c} | trung bình/tệ nhất | | {np.mean(so):+.2f}/{np.min(so):+.2f} | "
                     f"{np.mean(sn):+.2f}/{np.min(sn):+.2f} | |")

    # single audits
    L += ["", "## 3. Kiểm toán đơn (E1)", "", "| audit | chế độ | SER cũ → mới | low cũ → mới | flip cũ / mới |",
          "|---|---|---|---|---|"]
    for label, folder in SINGLE:
        pn, po = Path(folder) / "results.json", OLD / Path(folder).relative_to("runs") / "results.json"
        if not (pn.exists() and po.exists()):
            L.append(f"| {label} | chưa có | | | |")
            continue
        n, o = json.loads(pn.read_text(encoding="utf-8")), json.loads(po.read_text(encoding="utf-8"))
        J["single"][label] = {}
        for mode in ("free", "phys", "pgd_free", "pgd_phys"):
            eo, en = o[mode]["edit_shares"], n[mode]["edit_shares"]
            J["single"][label][mode] = {"old": eo, "new": en, "flip_old": o[mode]["flip_rate"], "flip_new": n[mode]["flip_rate"]}
            L.append(f"| {label} | {mode} | {eo['ser']:.4f} → {en['ser']:.4f} | {eo['low']:.4f} → {en['low']:.4f} | "
                     f"{o[mode]['flip_rate']:.3f} / {n[mode]['flip_rate']:.3f} |")
        ro, rn = o.get("recon_edit_shares", {}), n.get("recon_edit_shares", {})
        if ro and rn:
            J["single"][label]["recon"] = {"old": ro, "new": rn}
            L.append(f"| {label} | unguided recon | {ro['ser']:.4f} → {rn['ser']:.4f} | {ro['low']:.4f} → {rn['low']:.4f} | |")

    # attribution
    L += ["", "## 4. Bản đồ attribution: Spearman với G (AUROC), cũ → mới", ""]
    for folder, name in ATTR + [("runs/foundation/attribution_blur", "HuBERT-ECG, IG baseline blur")]:
        new = read_csv(Path(folder) / "attribution_rows.csv")
        old = read_csv(OLD / Path(folder).relative_to("runs") / "attribution_rows.csv")
        if new is None:
            L.append(f"- {name}: chưa có `{folder}/attribution_rows.csv`")
            continue
        L += [f"### {name}", "", "| sweep | " + " | ".join(f"{m} SER" for m in METHODS) + " | IG completeness |",
              "|---|" + "---|" * (len(METHODS) + 1)]
        J["attribution"][name] = {}
        for (s, k), g in new.groupby(["setting", "kind"]):
            cells, rec = [], {}
            go = old[(old.setting == s) & (old.kind == k)] if old is not None else None
            for m in METHODS:
                col = f"{m}_ser"
                sn, an = score(g, col)
                so, ao = score(go, col) if go is not None and len(go) else (float("nan"), float("nan"))
                rec[m] = {"spearman_old": so, "auroc_old": ao, "spearman_new": sn, "auroc_new": an,
                          "mean_new": float(g[col].mean())}
                cells.append(f"{fmt(so, ao)} → {fmt(sn, an)}")
            comp = float(g.ig_completeness_err.median()) if "ig_completeness_err" in g else float("nan")
            rec["ig_completeness_median"] = comp
            J["attribution"][name][f"{s} / {k}"] = rec
            L.append(f"| {s}, {k} | " + " | ".join(cells) + f" | {comp:.3f} |")
        L.append("")

    # HuBERT-ECG fixed audit set
    fx = read_csv(Path("runs/foundation/sweep_hf_fixedset/sweep_rows.csv"))
    ps = read_csv(Path("runs/foundation/sweep_hf/sweep_rows.csv"))
    L += ["## 5. HuBERT-ECG hf: tập ECG cố định (audit_seed = 0) so với tập theo seed", ""]
    if fx is None:
        L.append("- chưa có `runs/foundation/sweep_hf_fixedset/sweep_rows.csv`")
    else:
        L += ["| read-out | theo seed | tập cố định | trung bình theo ρ (cố định) |", "|---|---|---|---|"]
        J["extras"]["hubert_hf_fixed_set"] = {}
        for c in READ:
            if c not in fx or fx[c].isna().all():
                continue
            a1 = score(ps, c) if ps is not None else (float("nan"), float("nan"))
            a2 = score(fx, c)
            within = {int(s): spearman(g[c], g.reliance_gap) for s, g in fx.groupby("seed")}
            J["extras"]["hubert_hf_fixed_set"][c] = {"per_seed_set": a1, "fixed_set": a2, "within_seed": within,
                                                    "mean_by_rho": fx.groupby("rho")[c].mean().round(4).to_dict()}
            L.append(f"| {c} | {fmt(*a1)} | {fmt(*a2)} | " +
                     " / ".join(f"{v:.3f}" for v in fx.groupby('rho')[c].mean().values) + " |")
    if allrows:
        pd.concat(allrows, ignore_index=True).to_csv(out / "so_sanh_rows.csv", index=False)
    (out / "so_sanh.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "so_sanh.json").write_text(json.dumps(J, indent=2, default=float), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[OK] {out}/so_sanh.md")


if __name__ == "__main__":
    main()
