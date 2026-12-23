"""Closing the loop on the recorder / site shortcut (E3b): does acting on the audit remove the reliance?

The audits point at content outside the diagnostic band (SER, band-restriction probe; on PTB-XL the CS100
fingerprint is a lack of content below 0.5 Hz). The obvious fix is a uniform 0.5-40 Hz band-pass. This
script measures what that fix does to the ground truth, the reliance gap, in two ways:

  test-time   the EXISTING E3b classifiers, evaluated on band-passed aligned / conflicting test sets
              (no training: does removing the content at inference remove the gap?)
  retrained   NEW classifiers trained and tested on band-passed ECGs, same design (rho, seeds, sizes)
              (does standard preprocessing prevent the shortcut from being learned?)

It also retrains the recorder classifier on band-passed ECGs: if it still separates the sources, the
fingerprint is not only out of band and a band-pass cannot be a complete fix.

    python scripts/mitigation.py --config configs/ptbxl_confound.yaml --clf-dir runs/e3b_device --out runs/mitigation/ptbxl
    python scripts/mitigation.py --config configs/cinc_confound.yaml  --clf-dir runs/cinc/e3b_site --out runs/mitigation/cinc
    (or: python run.py mitigate)

Resumable: finished classifiers are reused. Added after the main analyses: report as a follow-up experiment.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf import pipeline  # noqa: E402
from ecgcf.audit import metrics, sweep_stats  # noqa: E402
from ecgcf.utils import get_device, load_config, save_json  # noqa: E402

BAND = [0.5, 40.0]


def gap_of(clf, norm, S, dev) -> dict:
    from sklearn.metrics import roc_auc_score
    tgt = S["confound"]["target"]
    au = {k: float(roc_auc_score(S["y"][f"test_{k}"][:, tgt], pipeline.predict(clf, S["X"][f"test_{k}"], norm, dev)[:, tgt]))
          for k in ("aligned", "conflict")}
    return {"auroc_aligned": au["aligned"], "auroc_conflict": au["conflict"],
            "reliance_gap": metrics.reliance_gap(au["aligned"], au["conflict"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/ptbxl_confound.yaml")
    ap.add_argument("--clf-dir", default="runs/e3b_device", help="finished E3b sweep (original classifiers)")
    ap.add_argument("--out", default="runs/mitigation/ptbxl")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, key=value")
    ap.add_argument("--rhos", nargs="*", type=float, default=[0.5, 0.7, 0.9, 1.0])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-retrain", action="store_true", help="test-time part only (minutes, no training)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = load_config(a.config, a.set)
    dev = get_device(base.get("device", "auto"))
    clf_dir = Path(a.clf_dir)
    ref = clf_dir / "device_clf.pt"
    if not ref.exists():
        raise SystemExit(f"{ref} not found: run the E3b sweep first (python run.py e3b)")
    base["norm_scale"] = float(torch.load(ref, map_location="cpu", weights_only=False)["norm"]["scale"])
    base_bp = copy.deepcopy(base); base_bp["data"]["bandpass"] = BAND

    # recorder classifier: original vs retrained on band-passed ECGs
    dev_orig = json.loads(ref.with_suffix(".json").read_text(encoding="utf-8"))
    dj = out / "device_clf_bandpass.json"
    dev_bp = json.loads(dj.read_text(encoding="utf-8")) if dj.exists() else pipeline.train_device_classifier(base_bp, out / "device_clf_bandpass.pt")

    rows = []
    for rho in a.rhos:
        for seed in a.seeds:
            tag = f"rho{rho}_s{seed}"
            src = clf_dir / f"clf_{tag}.pt"
            if not src.exists():
                print(f"[mitigation] {src} missing -> skipped"); continue
            r = {"rho": rho, "seed": seed}
            orig = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
            r.update({"gap_original": orig["reliance_gap"], "conflict_original": orig["target_auroc_conflict"],
                      "aligned_original": orig["target_auroc_aligned"]})
            c = copy.deepcopy(base_bp); c["seed"] = seed; c["data"]["confound"]["rho"] = rho
            tj = out / f"testtime_{tag}.json"
            if tj.exists():
                t = json.loads(tj.read_text(encoding="utf-8"))
            else:
                clf, norm, _ = pipeline.load_classifier(src, dev)
                t = gap_of(clf, norm, pipeline.prepare_splits(c, test_only=True), dev)
                save_json(t, tj)
            r.update({"gap_testtime": t["reliance_gap"], "conflict_testtime": t["auroc_conflict"], "aligned_testtime": t["auroc_aligned"]})
            if not a.no_retrain:
                c["classifier"]["out"] = str(out / f"clf_{tag}.pt")
                cj = out / f"clf_{tag}.json"
                n = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else pipeline.train_classifier(c)
                r.update({"gap_retrained": n["reliance_gap"], "conflict_retrained": n["target_auroc_conflict"],
                          "aligned_retrained": n["target_auroc_aligned"]})
            rows.append(r)
            print(f"[mitigation] {tag}: gap original {r['gap_original']:+.3f}  test-time band-pass {r['gap_testtime']:+.3f}"
                  + (f"  retrained {r['gap_retrained']:+.3f}" if "gap_retrained" in r else ""), flush=True)

    with open(out / "mitigation_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    arms = [k for k in ("original", "testtime", "retrained") if any(f"gap_{k}" in r for r in rows)]
    name = {"original": "original", "testtime": "band-pass at test time", "retrained": "retrained on band-passed ECGs"}
    rhos = sorted({r["rho"] for r in rows})
    L = [f"# Mitigation by a uniform {BAND[0]}-{BAND[1]} Hz band-pass ({a.config})", "",
         f"Recorder / site classifier, test AUROC: original {dev_orig['test_auroc']:.3f}, "
         f"retrained on band-passed ECGs {dev_bp['test_auroc']:.3f}.", "",
         "## Reliance gap (mean over seeds)", "", "| arm | " + " | ".join(f"rho {q}" for q in rhos) + " |", "|---|" + "---|" * len(rhos)]
    summ = {"device_auroc": {"original": dev_orig["test_auroc"], "bandpass": dev_bp["test_auroc"]}}
    for k in arms:
        m = [float(np.mean([r[f"gap_{k}"] for r in rows if r["rho"] == q and f"gap_{k}" in r])) for q in rhos]
        summ[f"gap_{k}"] = dict(zip(map(str, rhos), m))
        L.append(f"| {name[k]} | " + " | ".join(f"{v:+.3f}" for v in m) + " |")
    L += ["", "## Target AUROC on the conflicting test set (mean over seeds)", "",
          "| arm | " + " | ".join(f"rho {q}" for q in rhos) + " |", "|---|" + "---|" * len(rhos)]
    for k in arms:
        m = [float(np.mean([r[f"conflict_{k}"] for r in rows if r["rho"] == q and f"conflict_{k}" in r])) for q in rhos]
        summ[f"conflict_{k}"] = dict(zip(map(str, rhos), m))
        L.append(f"| {name[k]} | " + " | ".join(f"{v:.3f}" for v in m) + " |")
    L += ["", "## Paired change of the gap against the original classifiers (same rho and seed)", "",
          "95% CI: 4,000 bootstrap samples of the classifiers, not stratified by rho.", "",
          "| arm | mean change | 95% CI | classifiers with a smaller gap | Spearman of new gap with original gap |", "|---|---|---|---|---|"]
    for k in arms[1:]:
        R = [r for r in rows if f"gap_{k}" in r]
        d = np.array([r[f"gap_{k}"] - r["gap_original"] for r in R])
        sp, _ = sweep_stats._spearman(np.array([r["gap_original"] for r in R]), np.array([r[f"gap_{k}"] for r in R]))
        ci = sweep_stats.mean_ci(d)
        summ[f"change_{k}"] = {"mean": float(d.mean()), "ci95": ci, "n_smaller": int((d < 0).sum()), "n": len(d), "spearman": sp}
        L.append(f"| {name[k]} | {d.mean():+.3f} | [{ci[0]:+.3f}; {ci[1]:+.3f}] | {(d < 0).sum()} / {len(d)} | {sp:+.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(summ, out / "summary.json")
    print("\n" + "\n".join(L) + f"\n\n[OK] {out}/summary.md")


if __name__ == "__main__":
    main()
