"""Additional checks of the main results (Sections 3.3, 3.5 and 4.4, Supplementary Notes S1 and S4-S6 of the paper).

shuffle     Spearman of G with rho, and of each read-out with G after shuffling the read-out among the classifiers
            with the same rho (4,000 times). Saved rows only (CPU, about 1 min).
duplicates  Reliance gap of the CinC 2021 hospital sweep (E3b) without the test recordings whose waveform is identical
            to a training or validation recording. Needs the classifiers (.pt) and the CinC cache.
hyp         Amplitude probe on every output (NORM, MI, STTC, CD, HYP) of 17 clean PTB-XL classifiers, whole test fold.
            Needs the classifiers and the PTB-XL cache.
prior       Diffusion counterfactuals of the 60 planted PTB-XL ResNet1D classifiers with the prior of E1, which never saw
            a planted artefact. Same ECGs, artefacts and settings as the main audit. Six runs with the original priors
            check that the saved SER is reproduced. Needs a GPU (about 1 h); finished rows are skipped.
report      Summary of the saved prior rows (CPU, a few seconds).

Defined after the main results were known: exploratory. Before `prior` was run we called the SER robust if its Spearman
correlation with G stayed at 0.65 or more for baseline wander and high-frequency noise and if the mean over the three
sweeps fell by at most 0.10.

    python scripts/extra_checks.py shuffle        # -> runs/extra_checks/shuffle.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "runs" / "extra_checks"
RHOS = (0.5, 0.7, 0.9, 1.0)
PLANTED = {"baseline": "runs/ptbxl_planted_sweep", "hf": "runs/sweep_hf", "gain": "runs/sweep_gain"}
CLEAN_PRIOR = "runs/ptbxl_clean/diff.pt"


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(obj, indent=2))


def z_rank(a):
    r = rankdata(a)
    return (r - r.mean()) / r.std()


def shuffle(args):
    d = pd.read_csv(ROOT / "runs/single_model/rows.csv")
    rng = np.random.default_rng(0)
    sweeps = [g for _, g in d.groupby(["setting", "kind"])]
    rho = [float(spearmanr(g.rho, g.reliance_gap)[0]) for g in sweeps]
    res = {"spearman_G_rho": {"mean": float(np.mean(rho)), "min": min(rho), "max": max(rho)}}
    for col, name in (("free_ser", "diffusion_ser"), ("br", "band_restriction_probe"), ("gain", "amplitude_probe")):
        P = [(z_rank(g[col]), z_rank(g.reliance_gap), [np.where(g.rho == q)[0] for q in sorted(g.rho.unique())])
             for g in sweeps]
        observed = float(np.mean([a @ b / len(a) for a, b, _ in P]))
        H = []
        for _ in range(args.n_shuffle):
            total = 0.0
            for a, b, levels in P:
                x = a.copy()
                for i in levels:
                    x[i] = x[rng.permutation(i)]
                total += x @ b / len(a)
            H.append(total / len(P))
        lo, hi = np.percentile(H, [2.5, 97.5])
        res[name] = {"observed": observed, "shuffled_mean": float(np.mean(H)), "shuffled_95": [float(lo), float(hi)],
                     "share_at_least_observed": float(np.mean(np.array(H) >= observed))}
    flips = {}
    for s in ("ptbxl_planted_sweep", "arch2/sweep_baseline", "cinc/sweep_baseline"):
        q = pd.read_csv(ROOT / "runs" / s / "sweep_rows.csv")
        q = q[q.rho == 1]
        flips[s] = {"mean": float(q.free_flip.mean()), "min": float(q.free_flip.min())}
    res["diffusion_flip_rate_baseline_wander_rho1"] = flips
    save("shuffle.json", res)


def duplicates(args):
    import yaml
    from sklearn.metrics import roc_auc_score
    from ecgcf import confound, pipeline
    from ecgcf.utils import get_device
    dev = get_device("auto")
    cfg = yaml.safe_load((ROOT / "configs/cinc_confound.yaml").read_text(encoding="utf-8"))
    with np.load(args.cinc or ROOT / cfg["data"]["path"], allow_pickle=True) as f:
        D = {k: f[k] for k in f.files}
    digest = np.array([hashlib.md5(x.tobytes()).hexdigest() for x in D["X"]])
    target, rows = cfg["data"]["confound"]["target"], []
    for rho in RHOS:
        for seed in range(5):
            cfg["data"]["confound"]["rho"], cfg["seed"] = rho, seed
            idx = confound.split_indices(D, cfg, seed)
            seen = set(digest[idx["train"]]) | set(digest[idx["val"]])
            stem = ROOT / f"runs/cinc/e3b_site/clf_rho{rho}_s{seed}"
            clf, norm, _ = pipeline.load_classifier(stem.with_name(stem.name + ".pt"), dev)
            auc, auc_clean, removed = {}, {}, {}
            for k in ("aligned", "conflict"):
                i = idx[f"test_{k}"]
                p, y = pipeline.predict(clf, D["X"][i], norm, dev)[:, target], D["y"][i][:, target]
                keep = np.array([h not in seen for h in digest[i]])
                auc[k], auc_clean[k], removed[k] = roc_auc_score(y, p), roc_auc_score(y[keep], p[keep]), int((~keep).sum())
            saved = json.loads(stem.with_name(stem.name + ".json").read_text(encoding="utf-8"))["reliance_gap"]
            rows.append({"rho": rho, "seed": seed, "gap_saved": saved, "gap": auc["aligned"] - auc["conflict"],
                         "gap_without_duplicates": auc_clean["aligned"] - auc_clean["conflict"],
                         "removed_aligned": removed["aligned"], "removed_conflict": removed["conflict"]})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "duplicates_rows.csv", index=False)
    save("duplicates.json", {
        "largest_difference_to_saved_gap": float((d.gap - d.gap_saved).abs().max()),
        "largest_change_of_gap": float((d.gap_without_duplicates - d.gap).abs().max()),
        "reliant_before": int((d.gap >= 0.25).sum()), "reliant_after": int((d.gap_without_duplicates >= 0.25).sum())})


def hyp(args):
    import torch
    from ecgcf import pipeline
    from ecgcf.utils import get_device
    dev = get_device("auto")
    with np.load(ROOT / "data/processed/ptbxl_100.npz", allow_pickle=True) as f:
        test = f["fold"] == 10
        X, names = f["X"][test].astype(np.float32), [str(c) for c in f["class_names"]]

    @torch.no_grad()
    def logits(clf, x, scale):
        return torch.cat([clf(torch.from_numpy(x[i:i + 256] / scale).float().to(dev)).cpu() for i in range(0, len(x), 256)]).numpy()

    stems = [("PTB-XL ResNet1D", "runs/ptbxl_clean/clf")]
    stems += [("PTB-XL ResNet1D", f"runs/{s}/clf_rho0.5_s{k}") for s in ("ptbxl_planted_sweep", "sweep_hf") for k in range(5)]
    stems += [("PTB-XL Inception1D", f"runs/arch2/{s}/clf_rho0.5_s{k}") for s in ("sweep_baseline", "sweep_hf") for k in range(3)]
    rows = []
    for setting, stem in stems:
        clf, norm, _ = pipeline.load_classifier(ROOT / (stem + ".pt"), dev)
        z = logits(clf, X, norm.scale)
        ap = 0.5 * (np.abs(logits(clf, 2 * X, norm.scale) - z) + np.abs(logits(clf, X / 2, norm.scale) - z)).mean(0)
        rows.append({"setting": setting, "classifier": stem, **{f"ap_{n}": float(v) for n, v in zip(names, ap)}})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "hyp_rows.csv", index=False)
    s = pd.read_csv(ROOT / "runs/single_model/rows.csv")
    limit = s[s.rho == 0.5].groupby("setting").gain.max()
    save("hyp.json", {"n_classifiers": len(d), "ap_HYP": [d.ap_HYP.min(), d.ap_HYP.max()], "ap_MI": [d.ap_MI.min(), d.ap_MI.max()],
                      "largest_clean_ap_MI": {k: float(limit[k]) for k in d.setting.unique()},
                      "HYP_above_largest_clean_MI": int((d.ap_HYP > d.setting.map(limit)).sum())})


def prior(args):
    import torch
    import yaml
    from ecgcf import pipeline
    from ecgcf.audit import decompose
    dev = torch.device("cuda")

    class Rescale(torch.nn.Module):  # the classifier expects its own normalisation, the prior has another one
        def __init__(self, clf, k):
            super().__init__()
            self.clf, self.k = clf, k

        def forward(self, x):
            return self.clf(x * self.k)

    path = OUT / "clean_prior_rows.csv"
    done = {(r["kind"], float(r["rho"]), int(r["seed"]), r["prior"]) for r in csv.DictReader(open(path))} if path.exists() else set()
    jobs = [(k, r, s, "original") for k in PLANTED for r, s in ((0.5, 0), (1.0, 1))]
    jobs += [(k, r, s, "clean") for k in PLANTED for r in RHOS for s in range(5)]
    OUT.mkdir(parents=True, exist_ok=True)
    left = [j for j in jobs if j not in done][:args.limit]
    for kind, rho, seed, which in left:
        folder = ROOT / PLANTED[kind]
        cfg = yaml.safe_load((ROOT / "configs/ptbxl_planted.yaml").read_text(encoding="utf-8"))
        cfg["data"]["path"] = str(ROOT / cfg["data"]["path"])
        cfg["seed"], a = seed, cfg["audit"]
        cfg["shortcut"].update(kind=kind, strength=float(pd.read_csv(folder / "sweep_rows.csv").strength.iloc[0]), rho=rho)
        pipeline.seed_everything(seed)
        S = pipeline.prepare_splits(cfg, test_only=True)
        X = S["X"]["test_neutral"]
        pick = np.random.default_rng(seed).choice(len(X), size=a["n_samples"], replace=False)
        clf, norm, _ = pipeline.load_classifier(folder / f"clf_rho{rho}_s{seed}.pt", dev)
        unet, diff, dnorm = pipeline.load_diffusion(ROOT / CLEAN_PRIOR if which == "clean" else folder / "diff.pt", dev)
        x = pipeline._to_tensor(X[pick], dnorm)
        cf = pipeline.CFConfig(scales=tuple(a["scales"]), mode="free", t_start=a["t_start"], n_steps=a["n_steps"], l1=0.0,
                               threshold=0.5, fs=S["fs"], band=tuple(a["band"]), gain_lock=True)
        flip, rel, xcf, _ = pipeline._run_mode(diff, unet, Rescale(clf, dnorm.scale / norm.scale).eval(), x, a["target"], cf, 64, dev)
        e = decompose.edit_summary(x.numpy(), xcf, S["fs"], *a["band"])
        key = next(k for k in e if "ser" in k.lower())
        saved = json.loads((folder / f"audit_rho{rho}_s{seed}/results.json").read_text(encoding="utf-8"))["free"]["edit_shares"][key]
        gap = json.loads((folder / f"clf_rho{rho}_s{seed}.json").read_text(encoding="utf-8"))["reliance_gap"]
        row = {"kind": kind, "rho": rho, "seed": seed, "prior": which, "reliance_gap": gap, "ser": float(np.mean(e[key][flip])),
               "ser_saved": saved, "flip_rate": float(flip.mean()), "median_rel_l2": float(np.median(rel[flip]))}
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)
    if args.limit is None:
        report(args)


def report(args):
    d = pd.read_csv(OUT / "clean_prior_rows.csv")
    check, d = d[d.prior == "original"], d[d.prior == "clean"]
    rng = np.random.default_rng(0)
    sp = lambda x, c: float(spearmanr(x[c], x.reliance_gap)[0])  # noqa: E731
    res, boot = {"n_classifiers": len(d), "largest_error_with_original_prior": float((check.ser - check.ser_saved).abs().max())}, []
    for kind, x in d.groupby("kind"):
        B = []
        for _ in range(2000):
            q = pd.concat([v.iloc[rng.integers(0, len(v), len(v))] for _, v in x.groupby("rho")])
            B.append((sp(q, "ser"), sp(q, "ser_saved")))
        B = np.array(B)
        boot.append(B[:, 0] - B[:, 1])
        below = x[x.rho < 1]
        res[kind] = {"clean_prior": sp(x, "ser"), "clean_prior_ci95": np.nanpercentile(B[:, 0], [2.5, 97.5]).tolist(), "original_prior": sp(x, "ser_saved"),
                     "without_rho1": [sp(below, "ser"), sp(below, "ser_saved")],
                     "mean_ser_rho0.5": [float(x[x.rho == 0.5].ser.mean()), float(x[x.rho == 0.5].ser_saved.mean())]}
    kinds = sorted(PLANTED)
    res["mean"] = {"clean_prior": float(np.mean([res[k]["clean_prior"] for k in kinds])), "original_prior": float(np.mean([res[k]["original_prior"] for k in kinds])),
                   "difference_ci95": np.nanpercentile(np.mean(boot, 0), [2.5, 97.5]).tolist()}
    save("clean_prior.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["shuffle", "duplicates", "hyp", "prior", "report"])
    ap.add_argument("--n-shuffle", type=int, default=4000)
    ap.add_argument("--cinc", default=None, help="CinC 2021 cache (.npz), default: the path in configs/cinc_confound.yaml")
    ap.add_argument("--limit", type=int, default=None, help="prior: run only the first n missing rows")
    a = ap.parse_args()
    globals()[a.check](a)
