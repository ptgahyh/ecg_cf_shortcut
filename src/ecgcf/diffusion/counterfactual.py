"""Counterfactual ECG generation = DDIM inversion + classifier-guided denoising.

For each ECG x and a target label k we find x' close to x (on the data manifold learned by
the diffusion prior) such that the classifier's decision for label k flips.

Two modes:
  free : unconstrained guidance  -> reveals whatever the classifier is most sensitive to
         (physiological or not).
  phys : guidance gradient and final edit projected onto the physiological subspace
         (see constraints.py).

Design choices (see docs/METHOD.md):
  * guidance is back-propagated through the classifier only (the U-Net's eps is treated as
    constant, straight-through on x_t -> x0_hat) which is ~10x cheaper than DiME-style full
    back-prop and sufficient for small edits;
  * the gradient is RMS-normalised so `scale` has a consistent meaning across classifiers;
  * a grid of guidance scales is evaluated; per sample we keep the smallest edit that flips,
    which yields a flip-rate-vs-edit-budget curve (see audit/metrics.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .constraints import PhysConstraint
from .gaussian import Diffusion


@dataclass
class CFConfig:
    t_start: int = 250
    n_steps: int = 20
    scales: tuple = (0.5, 1.0, 2.0, 4.0)
    l1: float = 0.0            # weight of |x0_hat - x| proximity term (in normalised-grad units)
    threshold: float = 0.5
    mode: str = "free"         # 'free' | 'phys'
    fs: float = 100.0
    band: tuple = (0.5, 40.0)
    gain_lock: bool = True


def _guided_denoise(diff: Diffusion, unet, clf, x, x_t, cls_idx, desired, scale, cfg, constraint):
    seq = diff.timesteps(cfg.t_start, cfg.n_steps)
    B = x.shape[0]
    for i, t in enumerate(seq):
        tp = seq[i + 1] if i + 1 < len(seq) else -1
        tt = torch.full((B,), t, device=x.device, dtype=torch.long)
        with torch.no_grad():
            eps = unet(x_t, tt)
        a = diff.ac(t)
        xr = x_t.detach().requires_grad_(True)
        with torch.enable_grad():
            x0_hat = (xr - (1 - a).sqrt() * eps) / a.sqrt()
            logit = clf(x0_hat)[:, cls_idx]
            loss = F.binary_cross_entropy_with_logits(logit, desired, reduction="sum")
            if cfg.l1 > 0:
                loss = loss + cfg.l1 * (x0_hat - x).abs().mean(dim=(1, 2)).sum()
            (g,) = torch.autograd.grad(loss, xr)
        if constraint is not None:
            g = constraint.project(g)
        g = g / (g.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() + 1e-8)
        eps = eps + scale * (1 - a).sqrt() * g
        x_t = diff.ddim_step(x_t, eps, t, tp).detach()
    return x_t


def counterfactuals(diff: Diffusion, unet, clf, x: torch.Tensor, cls_idx: int, cfg: CFConfig):
    """Return dict with, for every guidance scale, counterfactuals and classifier outputs.

    x: (B, C, L) in the *normalised* space shared by classifier and diffusion.
    Desired outcome = flip of the classifier's current decision for label `cls_idx`.
    """
    clf.eval()
    unet.eval()
    with torch.no_grad():
        p0 = torch.sigmoid(clf(x)[:, cls_idx])
    pred0 = (p0 >= cfg.threshold).float()
    desired = 1.0 - pred0

    constraint = None
    if cfg.mode == "phys":
        constraint = PhysConstraint(cfg.fs, cfg.band[0], cfg.band[1], cfg.gain_lock)
        constraint.prepare(x)

    x_T = diff.invert(unet, x, cfg.t_start, cfg.n_steps)
    out = {"p0": p0, "pred0": pred0, "scales": list(cfg.scales), "x_cf": [], "p_cf": [], "flipped": []}
    for s in cfg.scales:
        x_cf = _guided_denoise(diff, unet, clf, x, x_T, cls_idx, desired, s, cfg, constraint)
        if constraint is not None:
            x_cf = x + constraint.project(x_cf - x)
        with torch.no_grad():
            p1 = torch.sigmoid(clf(x_cf)[:, cls_idx])
        flipped = ((p1 >= cfg.threshold).float() != pred0)
        out["x_cf"].append(x_cf.detach())
        out["p_cf"].append(p1)
        out["flipped"].append(flipped)
    return out


def select_minimal(res: dict, x: torch.Tensor):
    """Per sample, pick the flipped counterfactual with the smallest relative L2 edit.

    Returns x_best, flipped_any(bool), rel_l2, scale_used (nan if no flip).
    """
    B = x.shape[0]
    best_norm = torch.full((B,), float("inf"), device=x.device)
    x_best = x.clone()
    scale_used = torch.full((B,), float("nan"), device=x.device)
    flipped_any = torch.zeros(B, dtype=torch.bool, device=x.device)
    xn = x.flatten(1).norm(dim=1) + 1e-8
    last = None
    for s, xc, fl in zip(res["scales"], res["x_cf"], res["flipped"]):
        rel = (xc - x).flatten(1).norm(dim=1) / xn
        better = fl & (rel < best_norm)
        x_best[better] = xc[better]
        best_norm[better] = rel[better]
        scale_used[better] = s
        flipped_any |= fl
        last = (xc, rel)
    # failures: report the strongest-scale attempt
    fail = ~flipped_any
    if last is not None and fail.any():
        x_best[fail] = last[0][fail]
        best_norm[fail] = last[1][fail]
    return x_best, flipped_any, best_norm, scale_used
