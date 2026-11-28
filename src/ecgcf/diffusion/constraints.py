"""Physiological edit constraint.

The constrained ("phys") counterfactual may only modify the signal inside a physiological
subspace S(x) = { band-limited to [lo, hi] Hz } intersected with { orthogonal to the
band-limited input itself }:

  * band limit  : forbids baseline drift (< lo Hz) and high-frequency / mains / EMG-like
                  noise (> hi Hz) -- the usual acquisition artefacts.
  * gain lock   : forbids a pure global rescaling of the whole recording (amplifier gain).
                  Morphology-specific amplitude changes (e.g. taller R wave) stay allowed.

`project` is an orthogonal projection (idempotent), used on the guidance gradient during
sampling and again on the final edit, so the constraint holds by construction.
"""
from __future__ import annotations

import torch


def bandpass(z: torch.Tensor, fs: float, lo: float, hi: float) -> torch.Tensor:
    L = z.shape[-1]
    Z = torch.fft.rfft(z, dim=-1)
    f = torch.fft.rfftfreq(L, 1.0 / fs).to(z.device)
    mask = ((f >= lo) & (f <= hi)).to(z.dtype)
    return torch.fft.irfft(Z * mask, n=L, dim=-1)


class PhysConstraint:
    def __init__(self, fs: float, lo: float = 0.5, hi: float = 40.0, gain_lock: bool = True):
        self.fs, self.lo, self.hi, self.gain_lock = fs, lo, hi, gain_lock

    def prepare(self, x: torch.Tensor):
        self.x_bp = bandpass(x, self.fs, self.lo, self.hi)
        self.den = (self.x_bp ** 2).sum(dim=(1, 2), keepdim=True) + 1e-8

    def project(self, z: torch.Tensor) -> torch.Tensor:
        zp = bandpass(z, self.fs, self.lo, self.hi)
        if self.gain_lock:
            coef = (zp * self.x_bp).sum(dim=(1, 2), keepdim=True) / self.den
            zp = zp - coef * self.x_bp
        return zp
