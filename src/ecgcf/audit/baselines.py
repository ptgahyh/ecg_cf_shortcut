"""Baseline for comparison: minimal-norm gradient flip (adversarial-style, off-manifold).

Reviewers will ask why a diffusion prior is needed. This baseline moves x along the
(optionally physiologically projected) classifier gradient with fixed-size L2 steps until the
decision flips; it does not use any generative prior, so its edits need not look like ECG.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..diffusion.constraints import PhysConstraint


def pgd_flip(clf, x, cls_idx, threshold=0.5, steps=60, max_rel=1.0, constraint: PhysConstraint | None = None):
    clf.eval()
    B = x.shape[0]
    with torch.no_grad():
        pred0 = (torch.sigmoid(clf(x)[:, cls_idx]) >= threshold).float()
    desired = 1.0 - pred0
    xn = x.flatten(1).norm(dim=1)
    step = (max_rel * xn / steps).view(-1, 1, 1)
    delta = torch.zeros_like(x)
    done = torch.zeros(B, dtype=torch.bool, device=x.device)
    for _ in range(steps):
        xr = (x + delta).detach().requires_grad_(True)
        with torch.enable_grad():
            loss = F.binary_cross_entropy_with_logits(clf(xr)[:, cls_idx], desired, reduction="sum")
            (g,) = torch.autograd.grad(loss, xr)
        if constraint is not None:
            g = constraint.project(g)
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)
        delta = delta - step * g * (~done).view(-1, 1, 1).float()
        with torch.no_grad():
            done = (torch.sigmoid(clf(x + delta)[:, cls_idx]) >= threshold).float() != pred0
        if bool(done.all()):
            break
    rel = delta.flatten(1).norm(dim=1) / (xn + 1e-8)
    return (x + delta).detach(), done, rel
