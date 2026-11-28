from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, T, T + 1, dtype=torch.float64)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    betas = 1 - ac[1:] / ac[:-1]
    return betas.clamp(1e-5, 0.999).float()


class Diffusion(nn.Module):
    """Epsilon-prediction DDPM training + deterministic DDIM sampling / inversion.

    Time index t in [0, T-1]; t = -1 denotes the clean signal (alpha_bar = 1).
    """

    def __init__(self, T: int = 1000):
        super().__init__()
        self.T = T
        betas = cosine_betas(T)
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, 0))

    def ac(self, t):
        """alpha_bar at (possibly -1) integer timesteps; t: int or LongTensor."""
        ac = self.alphas_cumprod
        if isinstance(t, int):
            return ac[t] if t >= 0 else ac.new_tensor(1.0)
        return torch.where(t >= 0, ac[t.clamp(min=0)], ac.new_tensor(1.0))

    # ---- training -------------------------------------------------------
    def q_sample(self, x0, t, noise):
        a = self.ac(t).view(-1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    # ---- DDIM -----------------------------------------------------------
    @staticmethod
    def timesteps(t_start: int, n_steps: int):
        """Descending integer timesteps t_start ... 0 (length n_steps)."""
        seq = np.linspace(t_start, 0, n_steps).round().astype(int)
        return [int(s) for s in seq]

    def x0_from_eps(self, xt, t: int, eps):
        a = self.ac(t)
        return (xt - (1 - a).sqrt() * eps) / a.sqrt()

    def ddim_step(self, xt, eps, t: int, t_prev: int):
        a_prev = self.ac(t_prev)
        x0 = self.x0_from_eps(xt, t, eps)
        return a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps

    @torch.no_grad()
    def sample(self, model, shape, n_steps=200, device="cpu", x0_clip: float | None = None,
               min_alpha_bar: float = 1e-3):
        """Unconditional DDIM sampling.

        Starts at the largest t with alpha_bar >= min_alpha_bar instead of t = T-1: the clamped cosine
        schedule gives alpha_bar(T-1) ~ 2e-9, where x0 = (x - sqrt(1-a) eps) / sqrt(a) multiplies tiny
        epsilon errors by ~2e4 and the trajectory never recovers (observed on PTB-XL: generated
        amplitude 12x real). Starting at alpha_bar ~ 1e-3 (t ~ 977 for T = 1000) fixes this; the
        starting x is still pure noise to within sqrt(alpha_bar) ~ 0.03 of signal.
        x0_clip optionally bounds the x0 estimate (off by default).
        """
        ok = torch.nonzero(self.alphas_cumprod >= min_alpha_bar).flatten()
        t_top = int(ok.max()) if len(ok) else self.T - 1
        x = torch.randn(shape, device=device)
        seq = self.timesteps(t_top, n_steps)
        for i, t in enumerate(seq):
            tp = seq[i + 1] if i + 1 < len(seq) else -1
            eps = model(x, torch.full((shape[0],), t, device=device, dtype=torch.long))
            if x0_clip is not None:
                a = self.ac(t)
                x0 = self.x0_from_eps(x, t, eps).clamp(-x0_clip, x0_clip)
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = self.ddim_step(x, eps, t, tp)
        return x

    @torch.no_grad()
    def invert(self, model, x0, t_start: int, n_steps: int):
        """Deterministic DDIM inversion x0 -> x_{t_start}."""
        seq = self.timesteps(t_start, n_steps)[::-1]
        x, cur = x0, -1
        B = x0.shape[0]
        for nt in seq:
            eps = model(x, torch.full((B,), max(cur, 0), device=x0.device, dtype=torch.long))
            x0_hat = self.x0_from_eps(x, cur, eps)
            a_n = self.ac(nt)
            x = a_n.sqrt() * x0_hat + (1 - a_n).sqrt() * eps
            cur = nt
        return x


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
