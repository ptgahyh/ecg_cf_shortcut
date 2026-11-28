"""Gate E0: is the diffusion prior good enough to trust counterfactual audits?

Two checks on real test ECGs:
  1. LOCAL prior test (the one that matters for counterfactuals, which only use t <= t_start):
     noise the real ECG to t_start, denoise it with the prior, compare with the clean ECG.
     A useful prior removes noise (error << error of the noisy input) and keeps the spectrum.
     NOTE: deterministic DDIM invert+denoise reconstructs ANY input almost perfectly even with a
     bad model, so `recon_rel_l2_unguided` in the audit is only a bug check, not a quality gate.
  2. GLOBAL test (stricter than needed): unconditional samples vs real, per-band PSD ratio and
     amplitude ratio. Failing this while passing (1) means the prior is usable only locally.

    python scripts/prior_check.py --config configs/ptbxl_clean.yaml [--set ...]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ecgcf import pipeline
from ecgcf.utils import get_device, load_config, save_json


def psd(x, fs):
    F = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    return np.fft.rfftfreq(x.shape[-1], 1 / fs), F.mean(axis=(0, 1))


ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--steps", type=int, default=200, help="DDIM steps for the global (unconditional) test")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
dev = get_device(cfg.get("device", "auto"))
unet, diff, norm = pipeline.load_diffusion(cfg["diffusion"]["out"], dev)
S = pipeline.prepare_splits(cfg)
fs = S["fs"]
real = S["X"]["test_neutral"][: a.n].astype(np.float32) / norm.scale
shape = (a.n,) + real.shape[1:]
gen = diff.sample(unet, shape, n_steps=a.steps, device=dev).cpu().numpy()

f, pr = psd(real, fs)
_, pg = psd(gen, fs)
bands = {"<0.5": (0, 0.5), "0.5-5": (0.5, 5), "5-15": (5, 15), "15-40": (15, 40), ">40": (40, fs / 2 + 1)}
res = {"psd_log10_ratio_gen_over_real": {}}
for k, (lo, hi) in bands.items():
    m = (f >= lo) & (f < hi)
    res["psd_log10_ratio_gen_over_real"][k] = float(np.log10(pg[m].sum() / pr[m].sum()))
res["amp_std_ratio_gen_over_real"] = float(gen.std() / real.std())
res["global_sampler"] = {"n_steps": a.steps, "min_alpha_bar": 1e-3}
# ---- local (SDEdit-style) test
t0 = cfg.get("audit", {}).get("t_start", 250)
n_steps = cfg.get("audit", {}).get("n_steps", 20)
xr = torch.from_numpy(real).to(dev)
with torch.no_grad():
    xt = diff.q_sample(xr, torch.full((len(xr),), t0, device=dev, dtype=torch.long), torch.randn_like(xr))
    x = xt
    seq = diff.timesteps(t0, n_steps)
    for i, t in enumerate(seq):
        tp = seq[i + 1] if i + 1 < len(seq) else -1
        x = diff.ddim_step(x, unet(x, torch.full((len(xr),), t, device=dev, dtype=torch.long)), t, tp)
rel = lambda u: float((u - xr).flatten(1).norm(dim=1).div(xr.flatten(1).norm(dim=1)).mean())
xd = x.cpu().numpy()
_, pd_ = psd(xd, fs)
res["local"] = {"t_start": t0, "rel_l2_noisy_input": rel(xt), "rel_l2_denoised": rel(x),
                "psd_log10_ratio_denoised_over_real": {k: float(np.log10(pd_[(f >= lo) & (f < hi)].sum() / pr[(f >= lo) & (f < hi)].sum()))
                                                       for k, (lo, hi) in bands.items()}}
print(res)
out = Path(cfg["diffusion"]["out"]).parent
save_json(res, out / "prior_check.json")
fig, ax = plt.subplots(2, 2, figsize=(11, 5))
t = np.arange(shape[-1]) / fs
for i in range(2):
    ax[i, 0].plot(t, real[i, 0], lw=0.8); ax[i, 0].set_title("real")
    ax[i, 1].plot(t, gen[i, 0], lw=0.8, color="tab:red"); ax[i, 1].set_title("generated")
fig.tight_layout(); fig.savefig(out / "prior_samples.png", dpi=120)
plt.figure(figsize=(5, 3.4)); plt.loglog(f[1:], pr[1:], label="real"); plt.loglog(f[1:], pg[1:], label="generated")
plt.xlabel("Hz"); plt.ylabel("mean PSD"); plt.legend(); plt.tight_layout(); plt.savefig(out / "prior_psd.png", dpi=120)
print("saved to", out)
