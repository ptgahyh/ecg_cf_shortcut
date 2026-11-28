"""Planted (synthetic, ground-truth) shortcuts.

We inject a known artefact that is statistically tied to a target label. Because we know
exactly what the shortcut is, we can validate that the audit recovers it.

Modes
-----
train   : artefact present iff label positive, with probability `rho` (rho=0.5 -> independent)
neutral : independent of label (p=0.5). Used to train the generative prior so the diffusion
          model does not itself encode the label<->artefact correlation.
aligned : artefact present iff label positive (shortcut agrees with truth)
conflict: artefact present iff label negative (shortcut disagrees with truth)
none    : artefact never present
Shortcut reliance gap = metric(aligned) - metric(conflict).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("baseline", "hf", "gain", "spike", "dc")


@dataclass
class ShortcutSpec:
    kind: str = "baseline"
    strength: float = 0.3      # mV for additive kinds, relative factor for 'gain'
    rho: float = 0.9
    target: int = 1            # index of the label the shortcut is tied to

    def __post_init__(self):
        assert self.kind in KINDS, self.kind


def _band_noise(n, C, L, fs, lo, hi, rng, chunk: int = 512):
    """Unit-variance band-limited noise (n, C, L) float32.

    Built in chunks of `chunk` records: the FFT works in complex128, so doing all ~17k training
    ECGs at once needs > 4 GB of RAM (crashed on the laptop). Drawing the white noise chunk by
    chunk from the same generator gives exactly the same numbers as one big draw.
    """
    f = np.fft.rfftfreq(L, 1.0 / fs)
    keep = ((f >= lo) & (f <= hi))[None, None, :]
    out = np.empty((n, C, L), dtype=np.float32)
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        white = rng.standard_normal((m, C, L)).astype(np.float32)
        F = np.fft.rfft(white, axis=-1) * keep
        o = np.fft.irfft(F, n=L, axis=-1)
        out[i:i + m] = o / (o.std(axis=-1, keepdims=True) + 1e-8)
    return out


def artefact(kind, n, C, L, fs, strength, rng):
    """Additive artefact tensor (n, C, L) in mV. For 'gain' returns zeros (handled multiplicatively)."""
    t = np.arange(L) / fs
    if kind == "baseline":
        f = rng.uniform(0.15, 0.4, (n, 1, 1))
        phi = rng.uniform(0, 2 * np.pi, (n, 1, 1))
        g = (1.0 - 0.5 * np.cos(np.arange(C)))[None, :, None]
        return (strength * g * np.sin(2 * np.pi * f * t[None, None, :] + phi)).astype(np.float32)
    if kind == "hf":
        # must lie OUTSIDE the physiological band (<= 40 Hz) used by the audit
        hi = 0.98 * fs / 2
        lo = 42.0 if hi > 44 else 0.85 * hi
        return (strength * _band_noise(n, C, L, fs, lo, hi, rng)).astype(np.float32)
    if kind == "dc":
        s = np.where(np.arange(C) % 2 == 0, 1.0, -1.0)[None, :, None]
        return (strength * s * np.ones((n, 1, L))).astype(np.float32)
    if kind == "spike":
        a = np.zeros((n, C, L), dtype=np.float32)
        p = int(0.25 * fs)
        a[:, 0, p:p + 2] = strength
        return a
    return np.zeros((n, C, L), dtype=np.float32)


def _add_artefact_inplace(Xn, present, kind, fs, strength, rng, chunk: int = 512):
    """Add the artefact to the rows of Xn where `present` is True, chunk by chunk.

    Consumes the random generator in exactly the same order as `artefact(...)` for all n rows, so the
    planted data is identical to building the full (n, C, L) artefact first - but without holding it
    (another 800 MB for the PTB-XL training set).
    """
    n, C, L = Xn.shape
    t = np.arange(L) / fs
    if kind == "baseline":
        f = rng.uniform(0.15, 0.4, (n, 1, 1))
        phi = rng.uniform(0, 2 * np.pi, (n, 1, 1))
        g = (1.0 - 0.5 * np.cos(np.arange(C)))[None, :, None]
    elif kind == "hf":
        hi = 0.98 * fs / 2
        lo = 42.0 if hi > 44 else 0.85 * hi
        fr = np.fft.rfftfreq(L, 1.0 / fs)
        keep = ((fr >= lo) & (fr <= hi))[None, None, :]
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        if kind == "baseline":
            a = (strength * g * np.sin(2 * np.pi * f[i:i + m] * t[None, None, :] + phi[i:i + m])).astype(np.float32)
        elif kind == "hf":
            white = rng.standard_normal((m, C, L)).astype(np.float32)
            o = np.fft.irfft(np.fft.rfft(white, axis=-1) * keep, n=L, axis=-1)
            a = (strength * (o / (o.std(axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
        elif kind == "dc":
            sgn = np.where(np.arange(C) % 2 == 0, 1.0, -1.0)[None, :, None]
            a = (strength * sgn * np.ones((m, 1, L))).astype(np.float32)
        elif kind == "spike":
            a = np.zeros((m, C, L), dtype=np.float32)
            p = int(0.25 * fs)
            a[:, 0, p:p + 2] = strength
        else:
            return
        sel = present[i:i + m]
        Xn[i:i + m][sel] += a[sel]


def plant(X, y, spec: ShortcutSpec, fs: int, mode: str, seed: int = 0):
    """Return (X_new float32, present bool[N])."""
    n, C, L = X.shape
    rng = np.random.default_rng(seed)
    a = y[:, spec.target] > 0.5
    if mode == "none":
        present = np.zeros(n, dtype=bool)
    else:
        rho = {"train": spec.rho, "neutral": 0.5, "aligned": 1.0, "conflict": 0.0}[mode]
        present = np.where(rng.random(n) < rho, a, ~a)
    Xn = np.array(X, dtype=np.float32, copy=True)
    if spec.kind == "gain":
        Xn[present] *= 1.0 + spec.strength
    else:
        _add_artefact_inplace(Xn, present, spec.kind, fs, spec.strength, rng)
    return Xn, present
