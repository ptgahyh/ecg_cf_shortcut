"""Band-restriction probe: a label-free, prior-free test of reliance on out-of-band content.

The fixed nuisance battery (scripts/invariance_probe.py) ADDS synthetic nuisances to clean ECGs. It was
weak for the real recorder shortcut, whose fingerprint is the ABSENCE of slow baseline content: adding a
sinusoid does not imitate a missing high-pass filter. This probe asks the complementary question on the
audited ECGs themselves, with whatever acquisition content they really contain:

    how much does the target logit move when the ECG is restricted to the diagnostic band?

    BR(f)  = mean_x | z(B x) - z(x) |          B = brick-wall band-pass 0.5-40 Hz (same mask as SER)
    low    = the same with a 0.5 Hz high-pass only   (removes the content below the band)
    high   = the same with a 40 Hz low-pass only     (removes the content above the band)
    signed = mean_x [ z(B x) - z(x) ]                (direction of the shift)
    gain   = mean_x 0.5 (|z(2x) - z(x)| + |z(x/2) - z(x)|)   amplitude probe on the same ECGs, for the
             amplitude shortcut, which band restriction cannot see (it is in band)

It needs no labels, no metadata and no generative model: 6 forward passes per ECG (x, Bx, low, high, 2x, x/2;
the two-probe rule needs only 4: x, Bx, 2x, x/2). It is run on exactly
the ECGs each counterfactual audit used (scripts/attribution_baseline.audited_ecgs), so its rows compare
directly with the SER of the counterfactuals and of the attribution maps.

    python scripts/band_probe.py                 # all finished sweeps -> runs/band_probe/
    python scripts/band_probe.py --quick         # 2 classifiers per sweep, 16 ECGs
    python scripts/band_probe.py --report-only

This probe was added after the main analyses (pilot on 48-80 saved ECGs per sweep, 7 of 12 sweeps):
report it as exploratory.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ecgcf import pipeline  # noqa: E402
from ecgcf.audit import sweep_stats  # noqa: E402
from ecgcf.utils import get_device  # noqa: E402

_spec = importlib.util.spec_from_file_location("attribution_baseline", HERE / "attribution_baseline.py")
attr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attr)

BAND = (0.5, 40.0)
READOUTS = [("br", "band restriction |dz|"), ("br_low", "high-pass 0.5 Hz |dz|"), ("br_high", "low-pass 40 Hz |dz|"),
            ("br_flip", "band restriction, flip rate"), ("gain", "amplitude x2 / x0.5 |dz|"),
            ("free_ser", "SER, diffusion CF"), ("pgd_free_ser", "SER, PGD CF")]


def transforms(X: np.ndarray, fs: float) -> dict:
    lo, hi = BAND
    return {"br": pipeline.band_limit(X, fs, lo, hi), "br_low": pipeline.band_limit(X, fs, lo, None),
            "br_high": pipeline.band_limit(X, fs, None, hi), "gain2": 2.0 * X, "gain05": 0.5 * X}


@torch.no_grad()
def logits(clf, X: np.ndarray, scale: float, target: int, dev, batch: int = 256) -> np.ndarray:
    out = []
    batch = min(batch, getattr(clf, "max_batch", batch))
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch], dtype=np.float32) / scale).to(dev)
        out.append(clf(xb)[:, target].float().cpu().numpy())
    return np.concatenate(out)


def probe(clf, scale, X, T, target, dev) -> dict:
    z0 = logits(clf, X, scale, target, dev)
    dz = {k: logits(clf, v, scale, target, dev) - z0 for k, v in T.items()}
    r = {"n": int(len(X)), "logit_sd": float(z0.std())}
    for k in ("br", "br_low", "br_high"):
        r[k] = float(np.abs(dz[k]).mean())
        r[k + "_signed"] = float(dz[k].mean())
        r[k + "_flip"] = float(((z0 > 0) != (z0 + dz[k] > 0)).mean())
    r["gain"] = float(0.5 * (np.abs(dz["gain2"]).mean() + np.abs(dz["gain05"]).mean()))
    r["gain_x2_signed"] = float(dz["gain2"].mean())
    r["gain_flip"] = float(0.5 * (((z0 > 0) != (z0 + dz["gain2"] > 0)).mean() + ((z0 > 0) != (z0 + dz["gain05"] > 0)).mean()))
    return r


def _cf(folder) -> dict:
    p = Path(folder) / "sweep_rows.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {(float(r["rho"]), int(float(r["seed"]))): r for r in csv.DictReader(f)}


def report(rows, out: Path):
    cache = {}
    for r in rows:
        cf = cache.setdefault(r["folder"], _cf(r["folder"])).get((r["rho"], r["seed"]), {})
        for k in ("free_ser", "pgd_free_ser"):
            if cf.get(k) not in (None, ""):
                r[k] = float(cf[k])
    groups = sorted({(r["setting"], r["kind"]) for r in rows})
    L = ["# Band-restriction probe vs. the reliance gap", "",
         "Spearman with the reliance gap (AUROC rho 0.9 vs 0.5). Label-free read-outs on the audited ECGs.", "",
         "| sweep | n | " + " | ".join(lbl for _, lbl in READOUTS) + " |", "|---|---|" + "---|" * len(READOUTS)]
    summ, per = {}, {k: [] for k, _ in READOUTS}
    for s, kd in groups:
        R = [r for r in rows if (r["setting"], r["kind"]) == (s, kd)]
        gap = np.array([r["reliance_gap"] for r in R]); rho = np.array([r["rho"] for r in R])
        cells, summ[f"{s} / {kd}"] = [], {}
        for k, _ in READOUTS:
            v = np.array([r.get(k, np.nan) for r in R], float)
            if np.all(np.isnan(v)):
                cells.append("–"); continue
            sp, _p = sweep_stats._spearman(gap, v)
            au = sweep_stats._auroc(v[rho == 0.9], v[rho == 0.5])
            summ[f"{s} / {kd}"][k] = {"spearman": sp, "auroc_09_vs_05": au,
                                      "mean_by_rho": {str(q): float(np.nanmean(v[rho == q])) for q in sorted(set(rho))}}
            per[k].append(sp); cells.append(f"{sp:+.2f} ({au:.2f})")
        L.append(f"| {s}, {kd} | {len(R)} | " + " | ".join(cells) + " |")
    L.append("| **mean / worst** | | " + " | ".join(
        (f"**{np.mean(v):+.2f} / {np.min(v):+.2f}**" if v else "–") for v in per.values()) + " |")
    L += ["", "## Direction of the shift under band restriction (mean signed dz by rho)", "",
          "| sweep | " + " | ".join(f"rho {q}" for q in (0.5, 0.7, 0.9, 1.0)) + " |", "|---|---|---|---|---|"]
    for s, kd in groups:
        R = [r for r in rows if (r["setting"], r["kind"]) == (s, kd)]
        L.append(f"| {s}, {kd} | " + " | ".join(
            (lambda v: f"{np.mean(v):+.2f}" if v else "–")([r["br_signed"] for r in R if r["rho"] == q]) for q in (0.5, 0.7, 0.9, 1.0)) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "band_probe_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/band_probe")
    ap.add_argument("--only", nargs="*", default=None, help="substring(s) of sweep folders to include")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 classifiers per folder, 16 ECGs")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = Path("runs/quick/band_probe" if a.quick and a.out == "runs/band_probe" else a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "rows.jsonl"
    rows = [json.loads(l) for l in done.read_text(encoding="utf-8").splitlines() if l.strip()] if done.exists() else []
    if not a.report_only:
        dev = get_device(a.device)
        seen = {(r["folder"], r["rho"], r["seed"]) for r in rows}
        todo = [j for j in attr.jobs(a.only, a.quick) if (j["folder"], j["rho"], j["seed"]) not in seen]
        order = {j["folder"]: i for i, j in reversed(list(enumerate(todo)))}
        todo.sort(key=lambda j: (order[j["folder"]], j["seed"], j["rho"]))  # same ECGs for consecutive jobs
        print(f"[band] {len(todo)} classifiers to do ({len(rows)} already done), device {dev}", flush=True)
        cache_key, cached = None, None
        for k, j in enumerate(todo, 1):
            t0 = time.time()
            # the audited ECGs depend on the sweep and the seed, not on rho: reuse them across rho levels
            key = (j["folder"], j["seed"])
            if key != cache_key:
                X, fs, target = attr.audited_ecgs(j["config"], j["sets"], 16 if a.quick else None)
                cache_key, cached = key, (X, fs, target, transforms(X, fs))
            X, fs, target, T = cached
            clf, norm, _ = pipeline.load_classifier(j["clf"], dev)
            clf.eval()
            row = {x: j[x] for x in ("setting", "kind", "folder", "rho", "seed")}
            row["reliance_gap"] = json.loads(Path(j["clf"]).with_suffix(".json").read_text(encoding="utf-8"))["reliance_gap"]
            row.update(probe(clf, norm.scale, X, T, target, dev))
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            with open(done, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[band] {k}/{len(todo)} {j['folder']} rho {j['rho']} s{j['seed']}: gap {row['reliance_gap']:+.2f}  "
                  f"BR {row['br']:.3f} (low {row['br_low']:.3f}, high {row['br_high']:.3f})  gain {row['gain']:.3f}", flush=True)
    if rows:
        report(rows, out)
        print(f"\n[OK] {out}/summary.md, {out}/band_probe_rows.csv")
    else:
        print("[band] no finished sweep folder found")


if __name__ == "__main__":
    main()
