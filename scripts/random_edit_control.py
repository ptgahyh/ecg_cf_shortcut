"""Control: do RANDOM edits of the same size as the counterfactual edits also flip the classifier?

If they do, a flipped decision says nothing about the direction the counterfactual found. For every
audited classifier we rebuild exactly the ECGs its audit used (same split, same planting, same `pick`),
then add random edits whose relative L2 norm equals the median flipping edit of the diffusion and of the
PGD audit (and 3x the diffusion one), in two directions: white noise (all frequencies) and noise inside
0.5-40 Hz. Flip = the MI decision at 0.5 changes. 3 draws per ECG and level.

    python scripts/random_edit_control.py --out runs/controls/random_edits --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf import pipeline  # noqa: E402
from ecgcf.shortcuts.plant import _band_noise  # noqa: E402
from ecgcf.utils import get_device, load_config  # noqa: E402

E2 = {"baseline": ("runs/ptbxl_planted_sweep", 0.3), "hf": ("runs/sweep_hf", 0.06), "gain": ("runs/sweep_gain", 1.0)}
RHOS, TARGET = (0.5, 0.7, 0.9, 1.0), 1


def jobs(args):
    """(name, config path, overrides, classifier, audit results)"""
    out = []
    if Path("runs/ptbxl_clean/clf.pt").exists() and Path("runs/ptbxl_clean/audit_MI/results.json").exists():
        out.append(("E1", "configs/ptbxl_clean.yaml", ["seed=0"], "runs/ptbxl_clean/clf.pt", "runs/ptbxl_clean/audit_MI/results.json"))
    for kind, (d, strength) in E2.items():
        for rho in RHOS:
            for s in range(args.seeds):
                tag = f"rho{rho}_s{s}"
                out.append((f"E2-{kind}-{tag}", "configs/ptbxl_planted.yaml",
                            [f"seed={s}", f"shortcut.kind={kind}", f"shortcut.strength={strength}", f"shortcut.rho={rho}",
                             "shortcut.enabled=true"], f"{d}/clf_{tag}.pt", f"{d}/audit_{tag}/results.json"))
    for rho in RHOS:
        for s in range(args.seeds):
            tag = f"rho{rho}_s{s}"
            out.append((f"E3b-device-{tag}", "configs/ptbxl_confound.yaml", [f"seed={s}", f"data.confound.rho={rho}"],
                        f"runs/e3b_device/clf_{tag}.pt", f"runs/e3b_device/audit_{tag}/results.json"))
    return [j for j in out if Path(j[3]).exists() and Path(j[4]).exists()]


def audited_ecgs(cfg_path, sets):
    """The exact ECGs (mV) the audit of this classifier used (mirrors pipeline.run_audit)."""
    cfg = load_config(cfg_path, sets)
    a = cfg["audit"]
    S = pipeline.prepare_splits(cfg, test_only=True)
    X = S["X"][a.get("variant", "test_neutral")]
    rng = np.random.default_rng(cfg.get("seed", 0))
    pick = rng.choice(len(X), size=min(a.get("n_samples", 200), len(X)), replace=False)
    return np.asarray(X[pick], dtype=np.float32), int(S["fs"])


@torch.no_grad()
def decide(clf, X, scale, dev):
    out = []
    for i in range(0, len(X), 128):
        out.append(clf(torch.from_numpy(X[i:i + 128] / scale).to(dev))[:, TARGET].cpu().numpy() > 0)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/controls/random_edits")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = get_device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg_path, sets, clf_path, res_path in jobs(args):
        res = json.loads(Path(res_path).read_text(encoding="utf-8"))
        r_diff, r_pgd = res["free"]["median_rel_l2_flipped"], res["pgd_free"]["median_rel_l2_flipped"]
        clf, norm, _ = pipeline.load_classifier(clf_path, dev)
        X, fs = audited_ecgs(cfg_path, sets)
        d0 = decide(clf, X, norm.scale, dev)
        n, C, L = X.shape
        xn = np.linalg.norm(X.reshape(n, -1), axis=1)[:, None, None]
        rng = np.random.default_rng(12345)
        row = {"run": name, "n": n, "r_diffusion": r_diff, "r_pgd": r_pgd}
        for level, r in (("pgd", r_pgd), ("diffusion", r_diff), ("3x_diffusion", 3 * r_diff)):
            for direction in ("white", "inband"):
                flips = []
                for _ in range(args.draws):
                    u = rng.standard_normal((n, C, L)).astype(np.float32) if direction == "white" \
                        else _band_noise(n, C, L, fs, 0.5, 40.0, rng)
                    u /= np.linalg.norm(u.reshape(n, -1), axis=1)[:, None, None]
                    flips.append(decide(clf, X + (r * xn * u).astype(np.float32), norm.scale, dev) != d0)
                row[f"flip_{direction}_{level}"] = float(np.mean(flips))
        row["cf_flip_diffusion"], row["cf_flip_pgd"] = res["free"]["flip_rate"], res["pgd_free"]["flip_rate"]
        rows.append(row)
        print(f"{name:26s} r_diff {r_diff:.3f} r_pgd {r_pgd:.3f}  random flips: "
              + "  ".join(f"{k[5:]} {v:.3f}" for k, v in row.items() if k.startswith("flip_")), flush=True)
    with open(out / "random_edit_control.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    keys = [k for k in rows[0] if k.startswith("flip_")]
    summ = {}
    for grp in ("E1", "E2", "E3b"):
        R = [r for r in rows if r["run"].startswith(grp + ("-" if grp != "E1" else ""))] if grp != "E1" else [r for r in rows if r["run"] == "E1"]
        if R:
            summ[grp] = {"n_classifiers": len(R), **{k: float(np.mean([r[k] for r in R])) for k in keys},
                         **{f"max_{k}": float(np.max([r[k] for r in R])) for k in keys},
                         "cf_flip_diffusion": float(np.mean([r["cf_flip_diffusion"] for r in R])),
                         "cf_flip_pgd": float(np.mean([r["cf_flip_pgd"] for r in R]))}
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
