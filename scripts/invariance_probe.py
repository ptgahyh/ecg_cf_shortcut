"""Nuisance-invariance probe (E2b): does the classifier's output move under acquisition nuisances?

Counterfactual audits look for the *smallest* edit that flips the prediction. A global-gain shortcut is
expensive in L2 (doubling the amplitude costs 100% of the signal norm), so the minimal edit always
goes through morphology and the shortcut stays invisible (E2: AUROC 0.56 for gain at rho = 0.9).
This probe asks the complementary question directly: apply a fixed battery of acquisition nuisances
to real test ECGs and measure how much the target logit moves. It needs no labels and no knowledge of
the planted shortcut; the battery is a fixed list of common recording nuisances, decided up front:

  gain      x * 2 and x * 0.5    (10 <-> 20 mm/mV display/amplifier settings)
  gain_small x * 1.25 and x * 0.8
  baseline  + 0.2 mV wander, 0.1-0.5 Hz, random phase   (respiration / electrode motion)
  hf        + 0.05 mV RMS noise in 42-49 Hz              (EMG / mains residue above the ECG band)
  control   + 0.05 mV RMS noise inside 0.5-40 Hz         (same energy as `hf`, but in-band: specificity)

Score per probe = mean over test ECGs of |logit_target(T(x)) - logit_target(x)|
(for two-sided probes the mean of both directions). Also reported: signed shift for x*2, and
the fraction of test ECGs whose prediction crosses the 0.5 threshold.

    # planted-shortcut sweeps (E2): compares the probe with the reliance gap and with SER
    python scripts/invariance_probe.py runs/sweep_hf runs/sweep_gain runs/ptbxl_planted_sweep --out runs/e2b_invariance
    # real classifiers (E1 + E3 leave-source-out): descriptive, joined with the lso drop
    python scripts/invariance_probe.py --lso runs/lso --extra runs/ptbxl_clean/clf.pt --out runs/lso/probe
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf.audit import sweep_stats  # noqa: E402
from ecgcf.data.io import load_dataset, split_indices  # noqa: E402
from ecgcf.pipeline import load_classifier  # noqa: E402
from ecgcf.shortcuts.plant import _band_noise  # noqa: E402
from ecgcf.utils import get_device  # noqa: E402

PROBES = ("gain", "gain_small", "baseline", "hf", "control")
TARGET = 1  # MI on PTB-XL (the label every planted shortcut is tied to); --target 0 = AF on the CinC dataset


BATTERIES = {
    # name: (gain factors, small gain factors, wander mV, wander Hz, hf mV, hf Hz, control mV)
    "main": ((2.0, 0.5), (1.25, 0.8), 0.2, (0.1, 0.5), 0.05, (42.0, 49.0), 0.05),
    # robustness check: strengths and bands deliberately different from the planted artefacts
    # (planted: gain x2, wander 0.3 mV 0.15-0.4 Hz, hf 0.06 mV 42-49 Hz)
    "alt": ((1.5, 1 / 1.5), (1.1, 1 / 1.1), 0.1, (0.05, 0.15), 0.03, (40.5, 45.0), 0.03),
}


def make_battery(X: np.ndarray, fs: int, seed: int = 0, kind: str = "main") -> dict[str, list[tuple]]:
    """Fixed nuisance battery for X (n, C, L) in mV: probe -> list of transforms ("mul", factor) or
    ("add", noise array). Transformed copies are made batch by batch in `logits`, so only the three
    additive noise arrays are held in memory (not 7 full copies of the test set)."""
    rng = np.random.default_rng(seed)
    n, C, L = X.shape
    g, gs, w_mv, (w_lo, w_hi), h_mv, (h_lo, h_hi), c_mv = BATTERIES[kind]
    t = np.arange(L) / fs
    f = rng.uniform(w_lo, w_hi, (n, 1, 1))
    phi = rng.uniform(0, 2 * np.pi, (n, 1, 1))
    wander = (w_mv * np.sin(2 * np.pi * f * t[None, None, :] + phi)).astype(np.float32)
    hi = 0.98 * fs / 2
    if kind == "main":  # exactly as in the original E2b run (same random draws)
        hf = h_mv * _band_noise(n, C, L, fs, h_lo if hi > 44 else 0.85 * hi, hi, rng)
    else:
        hf = h_mv * _band_noise(n, C, L, fs, h_lo, min(h_hi, hi), rng)
    ctrl = c_mv * _band_noise(n, C, L, fs, 0.5, 40.0, rng)
    return {"gain": [("mul", g[0]), ("mul", g[1])], "gain_small": [("mul", gs[0]), ("mul", gs[1])],
            "baseline": [("add", wander)], "hf": [("add", hf)], "control": [("add", ctrl)]}


def apply(X: np.ndarray, tr, i: int = 0, j: int | None = None) -> np.ndarray:
    """Rows i:j of the transformed signal (float32, same arithmetic as transforming the whole array)."""
    xb = X[i:j]
    if tr is None:
        return xb
    op, a = tr
    return xb * a if op == "mul" else xb + a[i:j]


@torch.no_grad()
def logits(clf, X: np.ndarray, scale: float, dev, tr=None, batch: int = 256) -> np.ndarray:
    out = []
    batch = min(batch, getattr(clf, "max_batch", batch))
    for i in range(0, len(X), batch):
        xb = np.ascontiguousarray(apply(X, tr, i, i + batch), dtype=np.float32) / scale
        out.append(clf(torch.from_numpy(xb).to(dev))[:, TARGET].float().cpu().numpy())
    return np.concatenate(out)


def probe_classifier(path, battery, X0, dev) -> dict:
    clf, norm, _ = load_classifier(path, dev)
    z0 = logits(clf, X0, norm.scale, dev)
    res = {}
    for name, trs in battery.items():
        dz = [logits(clf, X0, norm.scale, dev, tr) - z0 for tr in trs]
        res[f"probe_{name}"] = float(np.mean([np.abs(d).mean() for d in dz]))
        res[f"probe_{name}_flip"] = float(np.mean([((z0 > 0) != (z0 + d > 0)).mean() for d in dz]))
    zx2 = logits(clf, X0, norm.scale, dev, battery["gain"][0]) - z0
    res["probe_gain_x2_signed"] = float(zx2.mean())
    res["probe_gain_over_control"] = res["probe_gain"] / (res["probe_control"] + 1e-8)
    return res


def load_test(npz: str, exclude_source=None, n_max: int | None = None):
    D = load_dataset(npz)  # X is memory-mapped: only the test rows are read
    fold, src, fs = D["fold"], D["source"], int(D["fs"])
    _, _, te = split_indices(fold, [1, 2, 3, 4, 5, 6, 7, 8], [9], [10])
    if exclude_source is not None:
        te = te[src[te] != exclude_source]
    if n_max:
        te = te[:n_max]
    X = D["X"][te].astype(np.float32)  # only the ~2k test ECGs are converted to float32
    return X, fs


def summarise_sweeps(rows: list[dict]) -> tuple[list[str], dict]:
    lines = ["# E2b — nuisance-invariance probe vs. true reliance gap", "",
             "Spearman with the reliance gap; AUROC separates rho = 0.9 from rho = 0.5. "
             "SER rows (from the E2 audits) for comparison.", "",
             "| kind | n | score | Spearman | AUROC ρ = 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |", "|---|---|---|---|---|---|"]
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        R = [r for r in rows if r["kind"] == kind]
        gap = np.array([r["reliance_gap"] for r in R])
        rho = np.array([r["rho"] for r in R])
        out[kind] = {}
        for score in [f"probe_{p}" for p in PROBES] + ["probe_gain_over_control", "free_ser", "pgd_free_ser"]:
            v = np.array([r.get(score, np.nan) for r in R], float)
            if np.all(np.isnan(v)):
                continue
            s, p = sweep_stats._spearman(gap, v)
            au = sweep_stats._auroc(v[rho == 0.9], v[rho == rho.min()])  # same contrast as the paper (was rho >= 0.9)
            mb = {str(k): float(np.nanmean(v[rho == k])) for k in sorted(set(rho))}
            out[kind][score] = {"spearman": s, "p": p, "auroc": au, "mean_by_rho": mb}
            lines.append(f"| {kind} | {len(R)} | {score.replace('probe_', 'probe ').replace('free_ser', 'SER diffusion').replace('pgd_SER diffusion', 'SER PGD')} | "
                         f"{s:+.2f} | {au:.2f} | " + " / ".join(f"{x:.3f}" for x in mb.values()) + " |")
    # bootstrap: does the gain probe beat diffusion SER on the gain shortcut? (same classifiers)
    R = [r for r in rows if r["kind"] == "gain" and "free_ser" in r]
    if len(R) >= 8:
        gap = np.array([r["reliance_gap"] for r in R]); a = np.array([r["probe_gain"] for r in R])
        b = np.array([r["free_ser"] for r in R]); c = np.array([r["pgd_free_ser"] for r in R])
        rng = np.random.default_rng(0)
        d_b, d_c = [], []
        for _ in range(2000):
            i = rng.integers(0, len(R), len(R))
            if len(set(gap[i])) < 3:
                continue
            sa = sweep_stats._spearman(gap[i], a[i])[0]
            d_b.append(sa - sweep_stats._spearman(gap[i], b[i])[0]); d_c.append(sa - sweep_stats._spearman(gap[i], c[i])[0])
        for nm, d in (("diffusion SER", d_b), ("PGD SER", d_c)):
            d = np.array([x for x in d if not np.isnan(x)])
            out.setdefault("gain_probe_minus", {})[nm] = [float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            lines.append(f"\nGain shortcut: Spearman(probe gain) − Spearman({nm}) = {d.mean():+.2f} "
                         f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}] (bootstrap 95% CI)")
    return lines, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="E2 sweep folders (clf_rho*_s*.pt)")
    ap.add_argument("--lso", default=None, help="E3 root with src<k>/clf*.pt")
    ap.add_argument("--extra", nargs="*", default=[], help="other classifier .pt files (e.g. E1)")
    ap.add_argument("--npz", default="data/processed/ptbxl_100.npz")
    ap.add_argument("--out", default="runs/e2b_invariance")
    ap.add_argument("--n", type=int, default=None, help="limit test ECGs (quick runs)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--battery", default="main", choices=list(BATTERIES))
    ap.add_argument("--target", type=int, default=1, help="audited label index (1 = MI on PTB-XL, 0 = AF on CinC)")
    a = ap.parse_args()
    global TARGET
    TARGET = a.target
    dev = get_device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    cache: dict = {}

    def battery_for(excl):
        if excl not in cache:
            cache.clear()  # keep at most one battery (~0.4 GB for 2k ECGs) in memory
            X, fs = load_test(a.npz, excl, a.n)
            cache[excl] = (X, make_battery(X, fs, kind=a.battery))
        return cache[excl]

    for d in map(Path, a.dirs):
        meta = json.loads((d / "sweep_summary.json").read_text(encoding="utf-8")) if (d / "sweep_summary.json").exists() else {}
        kind = (meta.get("shortcut") or {}).get("kind") or ("baseline" if "planted" in d.name else d.name.replace("sweep_", ""))
        pts = sorted(d.glob("clf_rho*_s*.pt"))
        print(f"[probe] {d}: {len(pts)} classifiers (kind {kind})", flush=True)
        X0, bat = battery_for(None)
        for pt in pts:
            m = re.match(r"clf_rho([\d.]+)_s(\d+)\.pt", pt.name)
            cj, aj = pt.with_suffix(".json"), d / f"audit_rho{m.group(1)}_s{m.group(2)}" / "results.json"
            if not cj.exists():
                continue
            c = json.loads(cj.read_text(encoding="utf-8"))
            r = {"kind": kind, "rho": float(m.group(1)), "seed": int(m.group(2)), "reliance_gap": c["reliance_gap"]}
            if aj.exists():
                au = json.loads(aj.read_text(encoding="utf-8"))
                r["free_ser"], r["pgd_free_ser"] = au["free"]["edit_shares"]["ser"], au["pgd_free"]["edit_shares"]["ser"]
            r.update(probe_classifier(pt, bat, X0, dev))
            rows.append(r)
            print(f"   {pt.name}: gap {r['reliance_gap']:+.2f}  gain {r['probe_gain']:.3f}  baseline "
                  f"{r['probe_baseline']:.3f}  hf {r['probe_hf']:.3f}  control {r['probe_control']:.3f}", flush=True)

    real = []
    if a.lso:
        for pt in sorted(Path(a.lso).glob("src*/clf*.pt")):
            k = int(re.match(r"src(\d+)", pt.parent.name).group(1))
            cj = pt.with_suffix(".json")
            c = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else {}
            X0, bat = battery_for(k)  # in-source test ECGs only: the audit never sees the new source
            r = {"run": f"{pt.parent.name}/{pt.stem}", "holdout_source": k, "lso_drop": c.get("lso_drop")}
            r.update(probe_classifier(pt, bat, X0, dev)); real.append(r)
    for p in a.extra:
        X0, bat = battery_for(None)
        r = {"run": p, "holdout_source": None, "lso_drop": None}
        r.update(probe_classifier(p, bat, X0, dev)); real.append(r)

    if rows:
        with open(out / "probe_rows.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)
        lines, summ = summarise_sweeps(rows)
        (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("\n" + "\n".join(lines))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            kinds = sorted(summ.keys() - {"gain_probe_minus"})
            cols = [f"probe_{p}" for p in PROBES] + ["free_ser", "pgd_free_ser"]
            M = np.array([[summ[k].get(c, {}).get("spearman", np.nan) for c in cols] for k in kinds])
            fig, ax = plt.subplots(figsize=(8, 0.6 + 0.7 * len(kinds)))
            im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(range(len(cols)), [c.replace("probe_", "probe\n").replace("free_ser", "SER\ndiff").replace("pgd_SER\ndiff", "SER\nPGD") for c in cols], fontsize=8)
            ax.set_yticks(range(len(kinds)), [f"planted: {k}" for k in kinds])
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
            ax.set_title("Spearman with true reliance gap"); fig.colorbar(im, shrink=0.8)
            fig.tight_layout(); fig.savefig(out / "probe_spearman.png", dpi=160)
        except Exception as e:  # plotting is optional
            print("[plot skipped]", e)
    if real:
        with open(out / "probe_real.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in real for k in r)))
            w.writeheader(); w.writerows(real)
        print("\n[probe] real classifiers:")
        for r in real:
            drop = "–" if r["lso_drop"] is None else f"{r['lso_drop']:+.3f}"
            print(f"   {r['run']:<28} lso_drop {drop}  gain {r['probe_gain']:.3f}  baseline {r['probe_baseline']:.3f}  "
                  f"hf {r['probe_hf']:.3f}  control {r['probe_control']:.3f}")
    print(f"\n[OK] saved to {out}")


if __name__ == "__main__":
    main()
