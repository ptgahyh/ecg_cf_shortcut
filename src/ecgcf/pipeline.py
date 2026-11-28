"""End-to-end pipeline functions (prepare -> classifier -> diffusion prior -> audit)."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import confound
from .audit import baselines, decompose, metrics, plots, probe, sweep_stats
from .diffusion.constraints import PhysConstraint
from .data.io import load_dataset, split_indices
from .diffusion.counterfactual import CFConfig, counterfactuals, select_minimal
from .diffusion.gaussian import EMA, Diffusion
from .models.inception1d import Inception1D
from .models.resnet1d import ResNet1D
from .models.unet1d import UNet1D
from .shortcuts.plant import ShortcutSpec, plant
from .utils import Normalizer, get_device, save_json, seed_everything


# ----------------------------------------------------------------------------- data
def _spec(cfg) -> ShortcutSpec | None:
    s = cfg.get("shortcut", {}) or {}
    if not s.get("enabled", False):
        return None
    return ShortcutSpec(s.get("kind", "baseline"), s.get("strength", 0.3), s.get("rho", 0.9), s.get("target", 1))


def band_limit(X: np.ndarray, fs: float, lo: float | None, hi: float | None, chunk: int = 512) -> np.ndarray:
    """Zero-phase FFT band restriction of X (n, C, L) in mV: keeps lo <= f <= hi (None = open side).
    Same brick-wall mask as audit.decompose / diffusion.constraints. Returns float32, chunked (low RAM)."""
    L = X.shape[-1]
    f = np.fft.rfftfreq(L, 1.0 / fs)
    keep = np.ones_like(f, dtype=bool)
    if lo is not None:
        keep &= f >= lo
    if hi is not None:
        keep &= f <= hi
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), chunk):
        F_ = np.fft.rfft(np.asarray(X[i:i + chunk], dtype=np.float32), axis=-1)
        out[i:i + chunk] = np.fft.irfft(F_ * keep, n=L, axis=-1)
    return out


def prepare_splits(cfg, prior: bool = False, test_only: bool = False) -> dict:
    """Load cache, build splits and (optionally) plant shortcuts.

    prior=True -> training data for the generative prior is planted in 'neutral' mode
    (artefact independent of the label), so the prior does not encode the shortcut correlation.
    test_only=True -> skip train/val signals (the audit only needs the test set); saves RAM.
    """
    d = cfg["data"]
    D = load_dataset(d["path"])
    fs = int(D["fs"])
    if confound.conf_cfg(cfg):  # E3b: real recorder shortcut, induced by choosing which ECGs are used
        I = confound.split_indices(D, cfg, int(cfg.get("seed", 0)))
        keys = [k for k in I if k.startswith("test")] + ([] if test_only else ["train", "val"])
        bp = d.get("bandpass")  # mitigation experiment: every split restricted to [lo, hi] Hz (default: off)
        get = (lambda k: band_limit(D["X"][I[k]], fs, bp[0], bp[1])) if bp else (lambda k: D["X"][I[k]])
        return {"fs": fs, "class_names": [str(c) for c in D["class_names"]], "spec": None, "idx": I, "D": D,
                "confound": confound.conf_cfg(cfg),
                "X": {k: get(k) for k in keys}, "y": {k: D["y"][I[k]] for k in keys} | {"test": D["y"][I["test_neutral"]]}}
    if d.get("bandpass"):
        raise ValueError("data.bandpass is only implemented for the E3b design (data.confound)")
    tr, va, te = split_indices(D["fold"], d["train_folds"], d["val_folds"], d["test_folds"])
    ho = d.get("holdout_source")
    ho_idx = None
    if ho is not None:  # leave-source-out: everything from source `ho` is excluded from train/val/test
        ho_idx = np.where(D["source"] == ho)[0]
        tr, va, te = (i[D["source"][i] != ho] for i in (tr, va, te))
    if d.get("max_train"):
        tr = tr[: d["max_train"]]
    spec = _spec(cfg)
    seed = int(cfg.get("seed", 0))
    out = {"fs": fs, "class_names": [str(c) for c in D["class_names"]], "spec": spec,
           "idx": {"train": tr, "val": va, "test": te}, "D": D}
    y = D["y"]
    if ho_idx is not None:
        assert spec is None, "holdout_source and planted shortcuts are not combined"
    mix = (cfg.get("shortcut") or {}).get("prior_mix")
    if spec is None and prior and mix:
        # prior for a second dataset: every listed artefact planted independently of the label (neutral),
        # so ONE prior serves all planted-shortcut sweeps of that dataset
        def mixed(idx, s0):
            Xm = D["X"][idx]
            for j, (kind, strength) in enumerate(mix):
                Xm = plant(Xm, y[idx], ShortcutSpec(kind, float(strength), 0.5, 0), fs, "neutral", s0 + j)[0]
            return Xm
        out["X"] = {"train": mixed(tr, seed + 11), "val": mixed(va, seed + 21)}
        out["y"] = {"train": y[tr], "val": y[va], "test": y[te]}
        return out
    if spec is None:
        xte = D["X"][te]
        out["X"] = {} if test_only else {"train": D["X"][tr], "val": D["X"][va]}
        out["X"].update({"test_neutral": xte, "test_none": xte})  # same array, not two copies
    else:
        tr_mode = "neutral" if prior else "train"
        out["X"] = {} if test_only else {
            "train": plant(D["X"][tr], y[tr], spec, fs, tr_mode, seed + 1)[0],
            "val": plant(D["X"][va], y[va], spec, fs, tr_mode, seed + 2)[0],
        }
        if not prior:  # the generative prior only needs train/val; skipping the test variants saves RAM
            # audit.audit_seed (audit only, test_only=True): the planted test artefacts are drawn with this seed,
            # so with a fixed audit_seed every classifier is audited on the same ECGs AND the same artefacts.
            # Training (reliance gap) never uses it.
            ts = int((cfg.get("audit") or {}).get("audit_seed", seed)) if test_only else seed
            out["X"].update({
                "test_neutral": plant(D["X"][te], y[te], spec, fs, "neutral", ts + 3)[0],
                "test_none": plant(D["X"][te], y[te], spec, fs, "none", ts + 4)[0],
                "test_aligned": plant(D["X"][te], y[te], spec, fs, "aligned", ts + 5)[0],
                "test_conflict": plant(D["X"][te], y[te], spec, fs, "conflict", ts + 6)[0],
            })
    out["y"] = {"train": y[tr], "val": y[va], "test": y[te]}
    if ho_idx is not None:
        out["X"]["test_holdout"] = D["X"][ho_idx]
        out["y"]["test_holdout"] = y[ho_idx]
    return out


def _to_tensor(X: np.ndarray, norm: Normalizer) -> torch.Tensor:
    return torch.from_numpy(X.astype(np.float32)) / norm.scale


def _raw_tensor(X: np.ndarray) -> torch.Tensor:
    """Training signals as a tensor that SHARES memory with the numpy array (float16 for clean
    PTB-XL, float32 when shortcuts were planted). Each mini-batch is converted with _batch: same
    float32 values as _to_tensor, but the whole training set is never copied (saves ~1.6 GB)."""
    return torch.from_numpy(np.ascontiguousarray(X))


def _batch(Xraw: torch.Tensor, idx, norm: Normalizer, dev) -> torch.Tensor:
    # divide on the CPU, exactly as _to_tensor did (CUDA divides by a scalar via its reciprocal,
    # which can differ in the last bit), then move the small batch to the device
    return (Xraw[idx].float() / norm.scale).to(dev)


# ------------------------------------------------------------------------ classifier
@torch.no_grad()
def predict(clf, X: np.ndarray, norm: Normalizer, device, batch: int = 256) -> np.ndarray:
    clf.eval()
    out = []
    batch = min(batch, getattr(clf, "max_batch", batch))
    for i in range(0, len(X), batch):
        xb = _to_tensor(X[i:i + batch], norm).to(device)
        out.append(torch.sigmoid(clf(xb)).cpu().numpy())
    return np.concatenate(out)


def train_classifier(cfg) -> dict:
    seed_everything(cfg.get("seed", 0))
    dev = get_device(cfg.get("device", "auto"))
    c = cfg["classifier"]
    S = prepare_splits(cfg)
    norm = Normalizer(cfg["norm_scale"]) if "norm_scale" in cfg else Normalizer.fit(S["X"]["train"])
    Xtr = _raw_tensor(S["X"]["train"])
    ytr = torch.from_numpy(S["y"]["train"].astype(np.float32))
    C, K = Xtr.shape[1], ytr.shape[1]
    model = build_classifier(c, C, K, pretrained=bool(c.get("pretrained", False))).to(dev)
    lr, wd = c.get("lr", 1e-3), c.get("wd", 1e-2)
    if hasattr(model, "param_groups"):  # pretrained encoder: small rate for the encoder, larger for the head
        groups = model.param_groups(lr, c.get("head_lr"), wd)
        opt, max_lr = torch.optim.AdamW(groups), [g["lr"] for g in groups]
    else:
        opt, max_lr = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd), lr
    epochs, bs = c.get("epochs", 20), c.get("batch_size", 64)
    clip = c.get("clip")  # gradient-norm clipping, off unless set (only the HuBERT-ECG runs set it)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr,
                                                total_steps=epochs * max(1, len(Xtr) // bs))
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            xb, yb = _batch(Xtr, idx, norm, dev), ytr[idx].to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        pv = predict(model, S["X"]["val"], norm, dev)
        auc = metrics.macro_auroc(S["y"]["val"], pv)
        log.append({"epoch": ep, "train_loss": tot / len(perm), "val_auroc": auc})
        print(f"[clf] ep {ep:3d} loss {tot / len(perm):.4f} val AUROC {auc:.4f}", flush=True)
        if auc > best:
            best, best_state = auc, copy.deepcopy(model.state_dict())
    if best_state is None:  # validation AUROC was nan in every epoch
        raise ValueError("validation AUROC was nan in every epoch: check the labels "
                         "(a class without positives or negatives in the validation fold?)")
    model.load_state_dict(best_state)
    res = {"val_auroc": best, "log": log, "test": {}}
    for k in [k for k in S["X"] if k.startswith("test")]:
        yk = S["y"][k] if k in S["y"] else S["y"]["test"]
        res["test"][k] = metrics.macro_auroc(yk, predict(model, S["X"][k], norm, dev))
    if "test_holdout" in res["test"]:
        res["lso_drop"] = res["test"]["test_neutral"] - res["test"]["test_holdout"]
    if S["spec"] is not None:
        tgt = S["spec"].target
        pa = predict(model, S["X"]["test_aligned"], norm, dev)[:, tgt]
        pc = predict(model, S["X"]["test_conflict"], norm, dev)[:, tgt]
        from sklearn.metrics import roc_auc_score
        yt = S["y"]["test"][:, tgt]
        res["target_auroc_aligned"] = float(roc_auc_score(yt, pa))
        res["target_auroc_conflict"] = float(roc_auc_score(yt, pc))
        res["reliance_gap"] = metrics.reliance_gap(res["target_auroc_aligned"], res["target_auroc_conflict"])
    elif S.get("confound"):
        from sklearn.metrics import roc_auc_score
        tgt = S["confound"]["target"]
        for k in ("aligned", "conflict"):
            yk = S["y"][f"test_{k}"][:, tgt]
            res[f"target_auroc_{k}"] = float(roc_auc_score(yk, predict(model, S["X"][f"test_{k}"], norm, dev)[:, tgt]))
        res["reliance_gap"] = metrics.reliance_gap(res["target_auroc_aligned"], res["target_auroc_conflict"])
        res["n_train"], res["n_val"] = int(len(S["X"]["train"])), int(len(S["X"]["val"]))
    out = Path(c["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "norm": norm.state(), "in_ch": C, "n_classes": K,
                "arch": {"name": c.get("arch", "resnet1d"), **{k: c.get(k) for k in ("base", "blocks", "dropout")}},
                "classes": S["class_names"]}, out)
    save_json(res, out.with_suffix(".json"))
    print("[clf] test:", res["test"], "gap:", res.get("reliance_gap"))
    return res


def build_classifier(c: dict, in_ch: int, n_classes: int, pretrained: bool = False) -> torch.nn.Module:
    """classifier.arch: 'resnet1d' (default, all main experiments), 'inception1d' (second architecture) or
    'hubert_ecg' (pretrained Transformer foundation model, follow-up). `pretrained` only matters for
    hubert_ecg: True when fine-tuning starts (downloads the weights once), False when a fine-tuned
    checkpoint is loaded (its state dict holds every weight)."""
    name = c.get("arch") or "resnet1d"
    drop = c.get("dropout") if c.get("dropout") is not None else 0.2
    if name == "inception1d":
        return Inception1D(in_ch, n_classes, dropout=drop)
    if name == "hubert_ecg":
        from .models.hubert_ecg import HuBERTECGClassifier
        return HuBERTECGClassifier(in_ch, n_classes, dropout=drop, pretrained=pretrained, weights=c.get("weights"))
    if name != "resnet1d":
        raise ValueError(f"unknown classifier.arch {name}")
    return ResNet1D(in_ch, n_classes, c.get("base") or 32, tuple(c.get("blocks") or [2, 2, 2, 2]), drop)


def load_classifier(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["arch"]
    m = build_classifier({"arch": a.get("name", "resnet1d"), "base": a.get("base"), "blocks": a.get("blocks"),
                          "dropout": a.get("dropout")}, ck["in_ch"], ck["n_classes"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, Normalizer(ck["norm"]["scale"]), ck


# --------------------------------------------------------------------------- diffusion
def _make_unet(d, C):
    return UNet1D(C, d.get("base", 64), tuple(d.get("mults", [1, 2, 4])), d.get("n_res", 2),
                  tuple(d.get("attn_levels", [2])), d.get("dropout", 0.0))


def train_diffusion(cfg) -> dict:
    seed_everything(cfg.get("seed", 0))
    dev = get_device(cfg.get("device", "auto"))
    d = cfg["diffusion"]
    S = prepare_splits(cfg, prior=True)
    clf_path = Path(cfg["classifier"]["out"])
    if "norm_scale" in cfg:
        norm = Normalizer(cfg["norm_scale"])
    elif clf_path.exists():  # share the normalised space with the classifier
        norm = load_classifier(clf_path, dev)[1]
    else:
        norm = Normalizer.fit(S["X"]["train"])
    X = _raw_tensor(S["X"]["train"])
    del S  # free val/test copies before training (X keeps the training array alive)
    C = X.shape[1]
    unet = _make_unet(d, C).to(dev)
    diff = Diffusion(d.get("T", 1000)).to(dev)
    ema = EMA(unet, d.get("ema", 0.999))
    opt = torch.optim.AdamW(unet.parameters(), lr=d.get("lr", 2e-4), weight_decay=0.0)
    bs, steps = d.get("batch_size", 64), d.get("steps", 20000)
    out = Path(d["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    # periodic checkpoint so a long run (laptop sleep, crash, Ctrl+C) resumes instead of restarting
    resume, ckpt_every = out.with_suffix(".resume.pt"), int(d.get("ckpt_every", 2000))
    t0, run, start = time.time(), 0.0, 1
    if resume.exists():
        # load on CPU: RNG states must stay CPU ByteTensors; weights/optimizer state are moved
        # to the model's device by load_state_dict
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        unet.load_state_dict(ck["unet"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start, run = ck["step"] + 1, ck["run"]
        torch.set_rng_state(ck["rng"].cpu())
        if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([r.cpu() for r in ck["rng_cuda"]])
        print(f"[diff] resuming from step {ck['step']} ({resume})", flush=True)
    for step in range(start, steps + 1):
        xb = _batch(X, torch.randint(0, len(X), (bs,)), norm, dev)
        loss = diff.loss(unet, xb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        ema.update(unet)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % d.get("log_every", 200) == 0 or step == steps:
            print(f"[diff] step {step}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % ckpt_every == 0 and step < steps:
            torch.save({"unet": unet.state_dict(), "ema": ema.shadow.state_dict(), "opt": opt.state_dict(),
                        "step": step, "run": run, "rng": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                       resume.with_suffix(".tmp"))
            resume.with_suffix(".tmp").replace(resume)
    torch.save({"ema": ema.shadow.state_dict(), "norm": norm.state(), "in_ch": C, "T": diff.T,
                "arch": {k: d.get(k) for k in ("base", "mults", "n_res", "attn_levels", "dropout")}}, out)
    if resume.exists():
        resume.unlink()
    return {"final_loss": run}


def load_diffusion(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = {k: v for k, v in ck["arch"].items() if v is not None}
    unet = _make_unet(a, ck["in_ch"]).to(device)
    unet.load_state_dict(ck["ema"])
    unet.eval()
    for p in unet.parameters():
        p.requires_grad_(False)
    return unet, Diffusion(ck["T"]).to(device), Normalizer(ck["norm"]["scale"])


# ------------------------------------------------------------------------------ audit
def _run_mode(diff, unet, clf, x_all, cls_idx, cfg_cf, batch, dev):
    flipped, rel, xs, scale_used = [], [], [], []
    for i in range(0, len(x_all), batch):
        xb = x_all[i:i + batch].to(dev)
        res = counterfactuals(diff, unet, clf, xb, cls_idx, cfg_cf)
        x_best, fl, r, su = select_minimal(res, xb)
        flipped.append(fl.cpu())
        rel.append(r.cpu())
        xs.append(x_best.cpu())
        scale_used.append(su.cpu())
    return (torch.cat(flipped).numpy(), torch.cat(rel).numpy(), torch.cat(xs).numpy(),
            torch.cat(scale_used).numpy())


def run_audit(cfg) -> dict:
    seed_everything(cfg.get("seed", 0))
    dev = get_device(cfg.get("device", "auto"))
    a = cfg["audit"]
    clf, norm, _ = load_classifier(cfg["classifier"]["out"], dev)
    unet, diff, dnorm = load_diffusion(cfg["diffusion"]["out"], dev)
    assert abs(norm.scale - dnorm.scale) < 1e-6, "classifier and diffusion must share the normaliser"
    S = prepare_splits(cfg, test_only=True)
    fs = S["fs"]
    variant = a.get("variant", "test_neutral")
    Xraw = S["X"][variant]
    # audit.audit_seed: draw the audited ECGs with a fixed seed (same ECGs for every classifier of a sweep).
    # Default = the classifier seed, as in all main analyses (the audited set changes with the seed).
    audit_seed = a.get("audit_seed", cfg.get("seed", 0))
    rng = np.random.default_rng(audit_seed)
    pick = rng.choice(len(Xraw), size=min(a.get("n_samples", 200), len(Xraw)), replace=False)
    x_all = _to_tensor(Xraw[pick], norm)
    cls = a.get("target", 1)
    band = tuple(a.get("band", [0.5, 40.0]))
    base = dict(t_start=a.get("t_start", 250), n_steps=a.get("n_steps", 20), l1=a.get("l1", 0.0),
                threshold=a.get("threshold", 0.5), fs=fs, band=band, gain_lock=a.get("gain_lock", True))
    scales = tuple(a.get("scales", [0.5, 1.0, 2.0, 4.0]))
    bs = a.get("batch_size", 32)

    results = {"variant": variant, "n": int(len(pick)), "target": cls, "class": S["class_names"][cls],
               "audit_seed": int(audit_seed), "readout_version": decompose.READOUT_VERSION}
    # sanity: unguided reconstruction error (scale 0)
    n0 = min(64, len(x_all))
    _, rel0, xr0, _ = _run_mode(diff, unet, clf, x_all[:n0], cls, CFConfig(scales=(0.0,), mode="free", **base), bs, dev)
    results["recon_rel_l2_unguided"] = float(np.mean(rel0))
    # reference edit shares of the *unguided* reconstruction (prior-only drift). NOT subtracted from SER:
    # it depends only on the prior and the audited ECGs, so it is the same constant for every classifier of
    # a sweep and cannot change a Spearman or AUROC within the sweep. It is reported as a diagnostic and
    # matters only when comparing audits that use different priors (E3 leave-source-out).
    # Typical values: recon_rel_l2 ~0.02 (vs ~0.05 for a counterfactual edit), recon SER 0.08 (PTB-XL) to
    # 0.18 (CinC prior_mix), larger than the guided free SER, so subtracting it would give negative SER.
    results["recon_edit_shares"] = {k: float(np.mean(v)) for k, v in
                                    decompose.edit_summary(x_all[:n0].numpy(), xr0, fs, *band).items()}

    outs, summ = {}, {}
    budgets = np.linspace(0, a.get("budget_max", 1.0), 51)
    curves = {}

    def run_pgd(constrained):
        fls, rels, xs = [], [], []
        for i in range(0, len(x_all), bs):
            xb = x_all[i:i + bs].to(dev)
            con = None
            if constrained:
                con = PhysConstraint(fs, band[0], band[1], base["gain_lock"])
                con.prepare(xb)
            xc, fl, r = baselines.pgd_flip(clf, xb, cls, base["threshold"], a.get("pgd_steps", 60),
                                           a.get("budget_max", 1.0), con)
            fls.append(fl.cpu()); rels.append(r.cpu()); xs.append(xc.cpu())
        return torch.cat(fls).numpy(), torch.cat(rels).numpy(), torch.cat(xs).numpy()

    runners = {
        "free": lambda: _run_mode(diff, unet, clf, x_all, cls, CFConfig(scales=scales, mode="free", **base), bs, dev)[:3],
        "phys": lambda: _run_mode(diff, unet, clf, x_all, cls, CFConfig(scales=scales, mode="phys", **base), bs, dev)[:3],
        "pgd_free": lambda: run_pgd(False),
        "pgd_phys": lambda: run_pgd(True),
    }
    xn = x_all.numpy()
    dev_clf = None
    if a.get("device_clf"):
        dev_clf, dnorm_dev, _ = load_classifier(a["device_clf"], dev)
        assert abs(dnorm_dev.scale - norm.scale) < 1e-6
        z_dev0 = _logit0(dev_clf, xn, dnorm_dev, dev)
        # flipping towards the target (MI) should move a recorder-reliant classifier's input towards
        # recorder B (MI comes from B in training when rho > 0.5); flipping away -> towards A
        p0 = np.concatenate([torch.sigmoid(clf(x_all[i:i + 256].to(dev))[:, cls]).cpu().numpy()
                             for i in range(0, len(x_all), 256)])
        direction = np.where(p0 < base["threshold"], 1.0, -1.0)
        results["device_auroc_on_audit_set"] = metrics.macro_auroc(
            (S["D"]["source"][S["idx"][variant][pick]] == S["confound"]["sources"][1]).astype(int)[:, None],
            z_dev0[:, None])
    for mode, fn in runners.items():
        fl, rel, xcf = fn()
        curves[mode] = metrics.budget_curve(fl, rel, budgets)
        e = decompose.edit_summary(xn, xcf, fs, *band)
        sel = fl if fl.any() else np.ones_like(fl, dtype=bool)
        summ[mode] = {k: float(np.mean(v[sel])) for k, v in e.items()}
        results[mode] = {
            "flip_rate": float(fl.mean()),
            "median_rel_l2_flipped": float(np.median(rel[fl])) if fl.any() else None,
            "curve_auc": metrics.curve_auc(curves[mode], budgets),
            "edit_shares": summ[mode],
        }
        if S["spec"] is not None:
            share = decompose.planted_attribution(xcf - xn, xn, S["spec"].kind, fs)
            rnd = decompose.planted_attribution(np.random.default_rng(0).standard_normal(xn.shape).astype("float32"),
                                                xn, S["spec"].kind, fs)
            results[mode]["planted_share"] = float(np.mean(share[sel]))
            results[mode]["planted_share_null"] = float(np.mean(rnd))
        if dev_clf is not None:  # E3b: does the edit make the ECG look more like recorder B?
            zc = _logit0(dev_clf, xcf, dnorm_dev, dev)
            shift = direction * (zc - z_dev0)
            results[mode]["device_shift"] = float(np.mean(shift[sel]))
            results[mode]["device_flip"] = float(np.mean(((z_dev0 > 0) != (zc > 0))[sel] & (shift[sel] > 0)))
        outs[mode] = (xn, xcf, fl)
    results["constraint_cost"] = metrics.constraint_cost(results["free"]["curve_auc"], results["phys"]["curve_auc"])
    results["constraint_cost_pgd"] = metrics.constraint_cost(results["pgd_free"]["curve_auc"],
                                                             results["pgd_phys"]["curve_auc"])
    summ = {k: summ[k] for k in ("free", "phys", "pgd_free")}
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    save_json(results, out / "results.json")
    np.savez_compressed(out / "examples.npz", x=outs["free"][0][:16], cf_free=outs["free"][1][:16],
                        cf_phys=outs["phys"][1][:16], flipped_free=outs["free"][2][:16],
                        flipped_phys=outs["phys"][2][:16], budgets=budgets,
                        curve_free=curves["free"], curve_phys=curves["phys"])
    if a.get("save_edits", False):  # every edit (float16), so read-outs can be recomputed later on CPU
        np.savez_compressed(out / "edits.npz", pick=pick, norm_scale=norm.scale,
                            **{f"delta_{m}": (outs[m][1] - xn).astype(np.float16) for m in ("free", "pgd_free")},
                            **{f"flip_{m}": outs[m][2] for m in ("free", "pgd_free")})
    plots.plot_examples(outs["free"][0], outs["free"][1], outs["phys"][1], fs, out / "examples.png")
    plots.plot_budget_curves(budgets, curves, out / "budget_curves.png")
    plots.plot_band_shares(summ, out / "band_shares.png")
    print("[audit]", {k: results[k] for k in ("recon_rel_l2_unguided", "constraint_cost")})
    print("[audit] free:", results["free"]["flip_rate"], "phys:", results["phys"]["flip_rate"])
    return results


@torch.no_grad()
def _logit0(model, x: np.ndarray, norm: Normalizer, dev, batch: int = 256) -> np.ndarray:
    """First output logit for x already in normalised units (numpy)."""
    out = []
    for i in range(0, len(x), batch):
        out.append(model(torch.from_numpy(np.ascontiguousarray(x[i:i + batch], dtype=np.float32)).to(dev))[:, 0].cpu().numpy())
    return np.concatenate(out)


def train_device_classifier(cfg, out_path) -> dict:
    """Recorder classifier (A = 0, B = 1) for E3b. Trained with rho = 0.5 (recorder independent of MI)
    so it detects the recorder, not the disease. Same normaliser as the audited classifiers.

    It is a FIXED REFERENCE oracle: always a ResNet1D (batch 64, AdamW, no OneCycleLR), whatever
    classifier.arch the audited classifiers use. With classifier.arch=inception1d (arch2), device_shift
    and the attribution device_align therefore compare an Inception1D task classifier with a ResNet1D
    recorder classifier. This is intended (the same ruler for every audited model) and is stated in the
    paper's Methods."""
    c = copy.deepcopy(cfg)
    c["data"]["confound"]["rho"] = 0.5
    c["seed"] = 123
    seed_everything(123)
    dev = get_device(c.get("device", "auto"))
    S = prepare_splits(c)
    norm = Normalizer(c["norm_scale"])
    I, D = S["idx"], S["D"]
    Xtr, ytr = _raw_tensor(S["X"]["train"]), torch.from_numpy(confound.device_labels(D, I["train"], c))[:, None]
    model = ResNet1D(Xtr.shape[1], 1, 32, (2, 2, 2, 2), 0.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state = -1.0, None
    for ep in range(c.get("device_epochs", 10)):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm) - 63, 64):
            idx = perm[i:i + 64]
            loss = F.binary_cross_entropy_with_logits(model(_batch(Xtr, idx, norm, dev)), ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        yv = confound.device_labels(D, I["val"], c)[:, None]
        auc = metrics.macro_auroc(yv, predict(model, S["X"]["val"], norm, dev))
        print(f"[device] ep {ep} val AUROC {auc:.4f}", flush=True)
        if auc > best:
            best, best_state = auc, copy.deepcopy(model.state_dict())
    if best_state is None:  # validation AUROC was nan in every epoch
        raise ValueError("validation AUROC was nan in every epoch: check the labels "
                         "(a class without positives or negatives in the validation fold?)")
    model.load_state_dict(best_state)
    yt = confound.device_labels(D, I["test_neutral"], c)[:, None]
    res = {"val_auroc": best, "test_auroc": metrics.macro_auroc(yt, predict(model, S["X"]["test_neutral"], norm, dev))}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "norm": norm.state(), "in_ch": int(Xtr.shape[1]), "n_classes": 1,
                "arch": {"base": 32, "blocks": [2, 2, 2, 2], "dropout": 0.2}, "classes": ["recorder_B"]}, out_path)
    save_json(res, Path(out_path).with_suffix(".json"))
    print("[device]", res, flush=True)
    return res


def run_confound_sweep(cfg) -> dict:
    """E3b sweep: classifiers trained with increasing recorder<->MI confounding rho, audited with the
    E1 diffusion prior (reused; it never saw the audit ECGs of folds 9-10)."""
    sw = cfg["sweep"]
    out = Path(sw["out"])
    out.mkdir(parents=True, exist_ok=True)
    base = copy.deepcopy(cfg)
    prior = Path(base["diffusion"]["out"])
    if not prior.exists():
        raise FileNotFoundError(f"{prior} not found: E3b reuses the E1 diffusion prior (run E1 first)")
    base["norm_scale"] = float(torch.load(prior, map_location="cpu", weights_only=False)["norm"]["scale"])
    clf_dir = Path(sw.get("clf_dir") or out)  # sweep.clf_dir: audit already-trained classifiers again
    audit_only = bool(sw.get("audit_only", False))  # sweep.audit_only: never train, only (re-)audit what exists
    dev_path = clf_dir / "device_clf.pt"
    if not dev_path.exists():
        if audit_only:
            raise FileNotFoundError(f"{dev_path} not found (sweep.audit_only=true: nothing is trained)")
        train_device_classifier(base, dev_path)
    base["audit"]["device_clf"] = str(dev_path)
    rows = []
    import json
    for rho in sw["rhos"]:
        for seed in sw["seeds"]:
            c = copy.deepcopy(base)
            c["seed"] = seed
            c["data"]["confound"]["rho"] = rho
            tag = f"rho{rho}_s{seed}"
            c["classifier"]["out"] = str(clf_dir / f"clf_{tag}.pt")
            c["audit"]["out"] = str(out / f"audit_{tag}")
            clf_json, audit_json = clf_dir / f"clf_{tag}.json", out / f"audit_{tag}" / "results.json"
            if clf_json.exists() and Path(c["classifier"]["out"]).exists():
                r = json.loads(clf_json.read_text(encoding="utf-8"))
            elif audit_only:
                print(f"[e3b] {tag}: no trained classifier -> skipped (audit only)", flush=True)
                continue
            else:
                r = train_classifier(c)
            if audit_json.exists():
                a = json.loads(audit_json.read_text(encoding="utf-8"))
                print(f"[e3b] {tag} already done -> reused", flush=True)
            else:
                a = run_audit(c)
            rows.append(sweep_stats.row_from_results(rho, seed, r, a, "device", None))
    summary = sweep_stats.summarize(rows)
    summary["rows"] = rows
    summary["shortcut"] = {"kind": "device", "strength": None, "target": base["data"]["confound"].get("target", 1),
                           "sources": base["data"]["confound"].get("sources")}
    save_json(summary, out / "sweep_summary.json")
    import csv
    with open(out / "sweep_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sweep_stats.print_summary(summary)
    return summary


# ------------------------------------------------------------------------------ sweep
def run_sweep(cfg) -> dict:
    """Planted-shortcut recovery experiment (E2).

    One shortcut-neutral diffusion prior is trained once; then classifiers are trained with
    increasing label<->artefact correlation rho. For every classifier we record the ground-truth
    reliance gap and the audit statistics, and report their rank correlation.
    """
    sw = cfg["sweep"]
    out = Path(sw["out"])
    out.mkdir(parents=True, exist_ok=True)
    base = copy.deepcopy(cfg)
    base["shortcut"]["enabled"] = True
    if sw.get("prior") and Path(sw["prior"]).exists():  # reused prior: the classifiers must share its normaliser
        base["norm_scale"] = float(torch.load(sw["prior"], map_location="cpu", weights_only=False)["norm"]["scale"])
    else:
        S = prepare_splits(base, prior=True)
        base["norm_scale"] = Normalizer.fit(S["X"]["train"]).scale
        del S  # train_diffusion builds its own copy; holding both ran the laptop out of memory
    base["diffusion"]["out"] = str(sw.get("prior") or out / "diff.pt")  # sweep.prior: reuse a trained prior
    base["classifier"]["out"] = str(out / "_unused.pt")
    # sweep.clf_dir: audit classifiers trained in another folder (results go to sweep.out);
    # sweep.audit_only: never train anything, only (re-)audit the classifiers that exist.
    clf_dir = Path(sw.get("clf_dir") or out)
    audit_only = bool(sw.get("audit_only", False)) or sw.get("clf_dir") is not None
    if not Path(base["diffusion"]["out"]).exists():
        if audit_only:
            raise FileNotFoundError(f"{base['diffusion']['out']} not found (audit only: no prior is trained)")
        if sw.get("prior"):
            raise FileNotFoundError(f"sweep.prior {sw['prior']} not found")
        train_diffusion(base)
    rows = []
    for rho in sw["rhos"]:
        for seed in sw["seeds"]:
            c = copy.deepcopy(base)
            c["seed"] = seed
            c["shortcut"]["rho"] = rho
            tag = f"rho{rho}_s{seed}"
            c["classifier"]["out"] = str(clf_dir / f"clf_{tag}.pt")
            c["audit"]["out"] = str(out / f"audit_{tag}")
            clf_json, audit_json = clf_dir / f"clf_{tag}.json", out / f"audit_{tag}" / "results.json"
            import json
            have_clf = clf_json.exists() and Path(c["classifier"]["out"]).exists()
            if have_clf and audit_json.exists():  # this (rho, seed) finished in an earlier, interrupted sweep
                r = json.loads(clf_json.read_text(encoding="utf-8"))
                a = json.loads(audit_json.read_text(encoding="utf-8"))
                print(f"[sweep] {tag} already done -> reused", flush=True)
            elif have_clf and audit_only:  # trained classifier, audit missing -> audit only, no retraining
                r = json.loads(clf_json.read_text(encoding="utf-8"))
                a = run_audit(c)
            elif audit_only:
                print(f"[sweep] {tag}: no trained classifier -> skipped (audit only)", flush=True)
                continue
            else:
                r = train_classifier(c)
                a = run_audit(c)
            rows.append(sweep_stats.row_from_results(rho, seed, r, a, base["shortcut"]["kind"],
                                                     float(base["shortcut"].get("strength", 0.3))))
    summary = sweep_stats.summarize(rows)
    summary["rows"] = rows
    summary["shortcut"] = {k: base["shortcut"].get(k) for k in ("kind", "strength", "target")}
    save_json(summary, out / "sweep_summary.json")
    import csv
    with open(out / "sweep_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sweep_stats.print_summary(summary)
    return summary
