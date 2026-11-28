"""Attribution baseline for the audit benchmark: do standard feature-attribution maps reveal the shortcut?

For every finished classifier of the benchmark (E2 planted artefacts and E3b recorder/site shortcut; ResNet1D
and Inception1D; PTB-XL and CinC) we rebuild exactly the ECGs its counterfactual audit used, compute three
attribution maps of the audited target logit, and score each map with the SAME read-outs as the
counterfactual edits, so the methods can be compared row by row against the same ground truth (reliance gap):

  saliency   vanilla gradient d z / d x                         (an infinitesimal edit direction)
  ig         Integrated Gradients, zero (flat-line) baseline, 32 midpoint steps
  shap       GradientSHAP / expected gradients: 32 (background ECG, alpha ~ U(0,1)) draws; the background
             ECGs are other ECGs of the same audited set

Read-outs (per ECG, then averaged over the audited ECGs; the attribution map A is treated like an edit):
  ser             share of A's energy outside 0.5-40 Hz or along the global-gain direction (label-free)
  planted_share   share of A's energy in the planted artefact's subspace (E2 only, ground truth)
  beat_locked     share of A's energy within +-120 ms of R peaks
  device_align    E3b only: cosine between the task map and the same method's map for the recorder/site
                  classifier (positive = the task logit is driven by what makes an ECG look like recorder B,
                  the recorder that carries the target label in training when rho > 0.5). The recorder/site
                  classifier is a fixed ResNet1D reference for both task architectures (see
                  pipeline.train_device_classifier).
Sanity: IG completeness error |sum A - (z(x) - z(0))| / |z(x) - z(0)| is reported per classifier.

Results are written after every classifier (resumable: rerun the same command and finished classifiers
are skipped).

    python scripts/attribution_baseline.py                      # everything that exists (~1-2 h on GPU)
    python scripts/attribution_baseline.py --only e3b_device    # one sweep folder
    python scripts/attribution_baseline.py --quick              # smoke test: 2 classifiers per folder, 16 ECGs
    python scripts/attribution_baseline.py --report-only        # rebuild summary.md from what is done
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecgcf import pipeline  # noqa: E402
from ecgcf.audit import decompose, sweep_stats  # noqa: E402
from ecgcf.utils import get_device, load_config  # noqa: E402

METHODS = ("saliency", "ig", "shap")
E2_DEFAULT_STRENGTH = {"hf": 0.06, "gain": 1.0, "baseline": 0.3}

# (setting, kind, folder, config). kind 'device' = E3b recorder shortcut, 'site' = E3b on CinC.
GROUPS = [
    ("PTB-XL ResNet1D", "hf", "runs/sweep_hf", "configs/ptbxl_planted.yaml"),
    ("PTB-XL ResNet1D", "baseline", "runs/ptbxl_planted_sweep", "configs/ptbxl_planted.yaml"),
    ("PTB-XL ResNet1D", "gain", "runs/sweep_gain", "configs/ptbxl_planted.yaml"),
    ("PTB-XL ResNet1D", "device", "runs/e3b_device", "configs/ptbxl_confound.yaml"),
    ("PTB-XL Inception1D", "hf", "runs/arch2/sweep_hf", "configs/ptbxl_planted.yaml"),
    ("PTB-XL Inception1D", "baseline", "runs/arch2/sweep_baseline", "configs/ptbxl_planted.yaml"),
    ("PTB-XL Inception1D", "gain", "runs/arch2/sweep_gain", "configs/ptbxl_planted.yaml"),
    ("PTB-XL Inception1D", "device", "runs/arch2/e3b_device", "configs/ptbxl_confound.yaml"),
    ("CinC ResNet1D", "hf", "runs/cinc/sweep_hf", "configs/cinc_planted.yaml"),
    ("CinC ResNet1D", "baseline", "runs/cinc/sweep_baseline", "configs/cinc_planted.yaml"),
    ("CinC ResNet1D", "gain", "runs/cinc/sweep_gain", "configs/cinc_planted.yaml"),
    ("CinC ResNet1D", "site", "runs/cinc/e3b_site", "configs/cinc_confound.yaml"),
]
FM_SETTING = "PTB-XL HuBERT-ECG"


def fm_groups(root: str = "runs/foundation"):
    """Pretrained Transformer follow-up (run.py foundation). NOT part of the 12 main configurations: these
    groups are only used when --only names a foundation folder, so the main 192-classifier tables never change."""
    return [(FM_SETTING, "hf", f"{root}/sweep_hf", "configs/ptbxl_planted.yaml"),
            (FM_SETTING, "baseline", f"{root}/sweep_baseline", "configs/ptbxl_planted.yaml"),
            (FM_SETTING, "gain", f"{root}/sweep_gain", "configs/ptbxl_planted.yaml"),
            (FM_SETTING, "device", f"{root}/e3b_device", "configs/ptbxl_confound.yaml")]


# ------------------------------------------------------------------------------------------- jobs
def _strength(folder: Path, kind: str) -> float:
    s = folder / "sweep_summary.json"
    if s.exists():
        v = (json.loads(s.read_text(encoding="utf-8")).get("shortcut") or {}).get("strength")
        if v is not None:
            return float(v)
    return E2_DEFAULT_STRENGTH[kind]


def jobs(only=None, quick=False):
    out = []
    groups = list(GROUPS)
    for o in only or []:
        if "foundation" in o:  # e.g. runs/foundation or runs/quick/foundation
            groups += fm_groups(o[:o.index("foundation") + len("foundation")])
            break
    for setting, kind, folder, cfg in groups:
        d = Path(folder)
        if only and not any(o in folder for o in only):
            continue
        clfs = sorted(d.glob("clf_rho*_s*.pt"))
        if not clfs:
            continue
        confound = kind in ("device", "site")
        strength = None if confound else _strength(d, kind)
        found = []
        for p in clfs:
            tag = p.stem[len("clf_"):]                       # rho0.9_s2
            rho, seed = float(tag.split("_s")[0][3:]), int(tag.split("_s")[1])
            if not (d / f"audit_{tag}" / "results.json").exists():
                continue                                      # never audited -> nothing to compare with
            sets = [f"seed={seed}"] + ([f"data.confound.rho={rho}"] if confound else
                                       [f"shortcut.kind={kind}", f"shortcut.strength={strength}",
                                        f"shortcut.rho={rho}", "shortcut.enabled=true"])
            found.append({"setting": setting, "kind": kind, "folder": folder, "config": cfg, "sets": sets,
                          "rho": rho, "seed": seed, "clf": str(p),
                          "device_clf": str(d / "device_clf.pt") if confound else None})
        if quick:  # lowest and highest rho, seed 0
            found = [j for j in found if j["seed"] == 0 and j["rho"] in (min(f["rho"] for f in found),
                                                                          max(f["rho"] for f in found))]
        out += found
    return out


def audited_ecgs(cfg_path, sets, n_max=None):
    """The exact ECGs (mV) the counterfactual audit of this classifier used (mirrors pipeline.run_audit)."""
    cfg = load_config(cfg_path, sets)
    a = cfg["audit"]
    S = pipeline.prepare_splits(cfg, test_only=True)
    X = S["X"][a.get("variant", "test_neutral")]
    rng = np.random.default_rng(a.get("audit_seed", cfg.get("seed", 0)))
    pick = rng.choice(len(X), size=min(a.get("n_samples", 200), len(X)), replace=False)
    if n_max:
        pick = pick[:n_max]
    return np.asarray(X[pick], dtype=np.float32), int(S["fs"]), int(a.get("target", 1))


# ------------------------------------------------------------------------------------ attributions
def _grad(model, x, target):
    x = x.detach().requires_grad_(True)
    z = model(x)[:, target]
    (g,) = torch.autograd.grad(z.sum(), x)
    return g.detach(), z.detach()


def attribution_maps(model, x, target, steps=32, n_bg=32, chunk=16, bg_pool=None, gen=None, ig_baseline="zero"):
    """x: (B, C, L) normalised units on the model's device. Returns dict method -> (B, C, L) tensor, and
    the IG completeness error (B,)."""
    B = len(x)
    out = {}
    g0, z_x = _grad(model, x, target)
    out["saliency"] = g0
    # Integrated Gradients, midpoint rule. Baseline "zero" (flat line, used for all reported results) or
    # "blur" (per-lead moving average over 1 s). NOTE: for a gain-invariant model such as HuBERT-ECG,
    # z(a x) = z(x) for a > 0, so with the zero baseline the gradient at a x is grad(x) / a and IG reduces
    # to (x * grad(x)) times a constant, i.e. input x gradient; its completeness error is then ~100 %.
    b = ig_baseline_of(x, ig_baseline)
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    acc = torch.zeros_like(x)
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk]
        xs = (b[None] + a[:, None, None, None] * (x - b)[None]).reshape(-1, *x.shape[1:])
        g, _ = _grad(model, xs, target)
        acc += g.reshape(len(a), *x.shape).sum(0)
    out["ig"] = (x - b) * acc / steps
    with torch.no_grad():
        z_0 = model(b)[:, target]
    diff = z_x - z_0
    compl = (out["ig"].sum((1, 2)) - diff).abs() / (diff.abs() + 1e-6)
    # GradientSHAP / expected gradients: background ECGs from the audited set, alpha ~ U(0, 1)
    acc = torch.zeros_like(x)
    for i in range(0, n_bg, chunk):
        k = min(chunk, n_bg - i)
        bi = torch.randint(0, len(bg_pool), (k, B), generator=gen)
        x0 = bg_pool[bi.flatten()].to(x.device).reshape(k, B, *x.shape[1:])
        al = torch.rand(k, B, 1, 1, generator=gen).to(x.device)
        xs = (x0 + al * (x[None] - x0)).reshape(-1, *x.shape[1:])
        g, _ = _grad(model, xs, target)
        acc += ((x[None] - x0) * g.reshape(k, B, *x.shape[1:])).sum(0)
    out["shap"] = acc / n_bg
    return out, compl


def ig_baseline_of(x, kind, fs=100.0):
    """IG baseline for x (B, C, L): 'zero' = flat line; 'blur' = per-lead moving average over 1 s."""
    if kind == "zero":
        return torch.zeros_like(x)
    if kind == "blur":
        k = int(fs) | 1
        w = torch.ones(x.shape[1], 1, k, device=x.device, dtype=x.dtype) / k
        xp = torch.nn.functional.pad(x, (k // 2, k // 2), mode="replicate")
        return torch.nn.functional.conv1d(xp, w, groups=x.shape[1])
    raise ValueError(kind)


def readouts(x, A, fs, kind):
    """x, A: numpy (N, C, L). Same decompositions as the counterfactual edits (A treated as the edit).
    A is passed directly (not as (x + A) - x), so small attributions keep their low-order bits."""
    e = decompose.delta_summary(x, A, fs, 0.5, 40.0)
    r = {"ser": float(np.mean(e["ser"])), "beat_locked": float(np.mean(e["beat_locked"])),
         "low": float(np.mean(e["low"])), "high": float(np.mean(e["high"])), "gain": float(np.mean(e["gain"]))}
    if kind in E2_DEFAULT_STRENGTH:
        r["planted_share"] = float(np.mean(decompose.planted_attribution(A, x, kind, fs)))
    return r


def _cos(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def run_job(j, dev, args):
    t0 = time.time()
    X, fs, target = audited_ecgs(j["config"], j["sets"], 16 if args.quick else None)
    clf, norm, _ = pipeline.load_classifier(j["clf"], dev)
    xn = torch.from_numpy(X / norm.scale)
    dclf = None
    if j["device_clf"]:
        dclf, dnorm, _ = pipeline.load_classifier(j["device_clf"], dev)
        assert abs(dnorm.scale - norm.scale) < 1e-6, "device classifier must share the normaliser"
    steps, n_bg = (8, 8) if args.quick else (args.steps, args.n_bg)
    maps = {m: [] for m in METHODS}
    dmaps = {m: [] for m in METHODS}
    compl = []
    gen = torch.Generator().manual_seed(1234 + j["seed"])
    for i in range(0, len(xn), args.batch):
        xb = xn[i:i + args.batch].to(dev)
        A, c = attribution_maps(clf, xb, target, steps, n_bg, args.chunk, xn, gen, args.ig_baseline)
        for m in METHODS:
            maps[m].append(A[m].cpu().numpy())
        compl.append(c.cpu().numpy())
        if dclf is not None:
            Ad, _ = attribution_maps(dclf, xb, 0, steps, n_bg, args.chunk, xn, gen, args.ig_baseline)
            for m in METHODS:
                dmaps[m].append(Ad[m].cpu().numpy())
    x = xn.numpy()
    row = {k: j[k] for k in ("setting", "kind", "folder", "rho", "seed")}
    row["n"] = int(len(x))
    row["ig_completeness_err"] = float(np.median(np.concatenate(compl)))
    row["ig_baseline"] = args.ig_baseline
    if row["ig_completeness_err"] > 0.5:
        print(f"[attr] WARNING {j['folder']} rho={j['rho']} s={j['seed']}: IG completeness error "
              f"{row['ig_completeness_err']:.2f}; with a zero baseline a gain-invariant model gives input x gradient, "
              "not IG (try --ig-baseline blur)", flush=True)
    for m in METHODS:
        A = np.concatenate(maps[m])
        for k, v in readouts(x, A, fs, j["kind"]).items():
            row[f"{m}_{k}"] = v
        if dclf is not None:
            row[f"{m}_device_align"] = float(np.mean(_cos(A, np.concatenate(dmaps[m]))))
    row["seconds"] = round(time.time() - t0, 1)
    return row


# ---------------------------------------------------------------------------------------- report
def _cf_rows(folder):
    """Counterfactual (diffusion, PGD) metrics and reliance gap of the same classifiers, from sweep_rows.csv."""
    p = Path(folder) / "sweep_rows.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        R = list(csv.DictReader(f))

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")
    return {(float(r["rho"]), int(float(r["seed"]))): {k: num(v) for k, v in r.items() if k not in ("kind",)} for r in R}


def _stats(rows, key):
    v = [r.get(key, float("nan")) for r in rows]
    v = [float("nan") if x is None else float(x) for x in v]
    if all(math.isnan(x) for x in v):
        return None
    s, p = sweep_stats._spearman([r["reliance_gap"] for r in rows], v)
    hi = [x for r, x in zip(rows, v) if r["rho"] == 0.9 and not math.isnan(x)]
    lo = [x for r, x in zip(rows, v) if r["rho"] == 0.5 and not math.isnan(x)]
    by = {q: float(np.nanmean([x for r, x in zip(rows, v) if r["rho"] == q])) for q in sorted({r["rho"] for r in rows})}
    return {"spearman": s, "p": p, "auroc_09_vs_05": sweep_stats._auroc(hi, lo), "mean_by_rho": by}


def report(rows, out: Path):
    L = ["# Attribution baseline vs counterfactual audits", "",
         "Spearman with the reliance gap (AUROC ρ 0.9 vs 0.5 in brackets); same classifiers, same audited ECGs.",
         "Counterfactual columns are read from each folder's sweep_rows.csv.", ""]
    summary = {}
    groups = {}
    for r in rows:
        groups.setdefault((r["setting"], r["kind"], r["folder"]), []).append(r)
    for (setting, kind, folder), R in groups.items():
        cf = _cf_rows(folder)
        for r in R:
            c = cf.get((r["rho"], r["seed"]), {})
            r["reliance_gap"] = c.get("reliance_gap", float("nan"))
            for k in ("free_ser", "pgd_free_ser", "free_planted_share", "pgd_free_planted_share",
                      "free_device_shift", "pgd_free_device_shift"):
                r[k] = c.get(k, float("nan"))
        R = [r for r in R if not math.isnan(r["reliance_gap"])]
        if len(R) < 3:
            continue
        confound = kind in ("device", "site")
        families = [("SER (label-free)", "ser"), ("beat-locked share", "beat_locked")]
        families.insert(1, ("device/site alignment" if confound else "planted share",
                            "device_align" if confound else "planted_share"))
        cols = ["saliency", "ig", "shap", "diffusion CF", "PGD CF"]
        L += [f"## {setting} — {kind} ({folder}, n = {len(R)} classifiers)", "",
              "| read-out | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        summary[f"{setting} / {kind}"] = {}
        for label, key in families:
            cells = []
            for m in METHODS:
                s = _stats(R, f"{m}_{key}")
                summary[f"{setting} / {kind}"][f"{m}_{key}"] = s
                cells.append("–" if s is None else f"{s['spearman']:+.2f} ({s['auroc_09_vs_05']:.2f})")
            cfkey = {"ser": "ser", "planted_share": "planted_share", "device_align": "device_shift",
                     "beat_locked": None}[key]
            for pre in ("free", "pgd_free"):
                s = _stats(R, f"{pre}_{cfkey}") if cfkey else None
                if s is not None:
                    summary[f"{setting} / {kind}"][f"{pre}_{cfkey}"] = s
                cells.append("–" if s is None else f"{s['spearman']:+.2f} ({s['auroc_09_vs_05']:.2f})")
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        gap = " / ".join(f"{np.mean([r['reliance_gap'] for r in R if r['rho'] == q]):.2f}" for q in sorted({r['rho'] for r in R}))
        ce = np.median([r["ig_completeness_err"] for r in R])
        L += ["", f"reliance gap by ρ: {gap}; IG completeness error (median): {ce:.3f}", ""]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    with open(out / "attribution_rows.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("setting", "kind", "folder", "rho", "seed"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print("\n".join(L))


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/attribution")
    ap.add_argument("--only", nargs="*", default=None, help="substring(s) of sweep folders to include")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=32, help="IG steps")
    ap.add_argument("--n-bg", type=int, default=32, help="GradientSHAP draws")
    ap.add_argument("--ig-baseline", choices=("zero", "blur"), default="zero",
                    help="IG baseline: zero (flat line, as reported) or blur (1-s moving average; use for gain-invariant models)")
    ap.add_argument("--batch", type=int, default=8, help="ECGs per batch")
    ap.add_argument("--chunk", type=int, default=16, help="interpolation points per forward pass (batch x chunk inputs)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 classifiers per folder, 16 ECGs, 8 steps")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    out = Path("runs/quick/attribution" if a.quick and a.out == "runs/attribution" else a.out)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "rows.jsonl"
    rows = [json.loads(l) for l in done_path.read_text(encoding="utf-8").splitlines() if l.strip()] if done_path.exists() else []
    if not a.report_only:
        dev = get_device(a.device)
        todo = jobs(a.only, a.quick)
        seen = {(r["folder"], r["rho"], r["seed"]) for r in rows}
        todo = [j for j in todo if (j["folder"], j["rho"], j["seed"]) not in seen]
        print(f"[attr] {len(todo)} classifiers to do ({len(rows)} already done), device {dev}", flush=True)
        if not todo and not rows:
            print("[attr] no finished sweep folder found (expected e.g. runs/sweep_hf/clf_rho0.9_s0.pt + audit_rho0.9_s0/)")
            return
        for k, j in enumerate(todo, 1):
            row = run_job(j, dev, a)
            rows.append(row)
            with open(done_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[attr] {k}/{len(todo)} {j['folder']} rho {j['rho']} s{j['seed']}: "
                  + "  ".join(f"{m} SER {row[f'{m}_ser']:.2f}" for m in METHODS)
                  + (f"  ig-planted {row['ig_planted_share']:.2f}" if "ig_planted_share" in row else "")
                  + (f"  sal-align {row['saliency_device_align']:+.2f}" if "saliency_device_align" in row else "")
                  + f"  ({row['seconds']} s)", flush=True)
    report(rows, out)
    print(f"\n[OK] {out}/summary.md, {out}/attribution_rows.csv")


if __name__ == "__main__":
    main()
