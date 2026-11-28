"""Decompose a counterfactual edit  delta = x_cf - x  into physiological vs non-physiological parts.

All fractions are shares of the edit's energy (sum of squares), so they sum to 1 for the
band split. `ser` (Shortcut Edit Ratio) = share of the edit that lies OUTSIDE the
physiological band or along the global-gain direction.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

# Written into every audit results.json. 2 = one-sided spectrum weighted for Parseval (20/11/2026);
# audits without this key were made with version 1 (DC and Nyquist bins over-weighted).
READOUT_VERSION = 2


def band_energy_split(delta: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0):
    """delta: (N, C, L). Returns dict of per-sample arrays (N,)."""
    L = delta.shape[-1]
    F = np.fft.rfft(delta, axis=-1)
    f = np.fft.rfftfreq(L, 1.0 / fs)
    # One-sided spectrum: every bin except DC (and Nyquist for even L) stands for two two-sided bins.
    # Without this weight the DC/Nyquist bins count double relative to the rest (fixed 20/11/2026;
    # before, "low" was overstated by a few percentage points when the edit had a DC offset).
    w = np.full(len(f), 2.0)
    w[0] = 1.0
    if L % 2 == 0:
        w[-1] = 1.0
    p = ((np.abs(F) ** 2) * w).sum(axis=1)  # (N, F); p.sum(-1) == L * sum of squares (Parseval)
    tot = p.sum(-1) + 1e-12
    return {
        "low": p[:, f < lo].sum(-1) / tot,
        "phys": p[:, (f >= lo) & (f <= hi)].sum(-1) / tot,
        "high": p[:, f > hi].sum(-1) / tot,
    }


def gain_fraction(delta: np.ndarray, x: np.ndarray):
    """Share of edit energy that is a pure global rescaling of x (delta ∥ x)."""
    d = delta.reshape(len(delta), -1)
    xx = x.reshape(len(x), -1)
    proj = (d * xx).sum(1) / ((xx ** 2).sum(1) + 1e-12)
    par = (proj[:, None] * xx)
    return (par ** 2).sum(1) / ((d ** 2).sum(1) + 1e-12)


def r_peak_mask(x: np.ndarray, fs: float, half_width_s: float = 0.12):
    """Boolean mask (N, L) marking +-half_width around detected R peaks (lead with max energy)."""
    N, C, L = x.shape
    mask = np.zeros((N, L), dtype=bool)
    hw = int(half_width_s * fs)
    for i in range(N):
        lead = int(np.argmax((x[i] ** 2).sum(-1)))
        d = np.diff(x[i, lead], prepend=x[i, lead, 0]) ** 2
        k = max(3, int(0.08 * fs))
        env = np.convolve(d, np.ones(k) / k, mode="same")
        peaks, _ = find_peaks(env, distance=int(0.3 * fs), height=0.3 * env.max() if env.max() > 0 else None)
        for p in peaks:
            mask[i, max(0, p - hw): p + hw + 1] = True
    return mask


def beat_locked_fraction(delta: np.ndarray, x: np.ndarray, fs: float):
    """Share of edit energy inside QRS-centred windows (rough proxy for 'beat-locked' edits)."""
    m = r_peak_mask(x, fs)
    e = (delta ** 2).sum(1)  # (N, L)
    return (e * m).sum(-1) / (e.sum(-1) + 1e-12), m.mean(-1)


def planted_attribution(delta: np.ndarray, x: np.ndarray, kind: str, fs: float):
    """Energy share of the edit in the subspace of a *known planted* artefact (ground truth check)."""
    if kind == "baseline":
        return band_energy_split(delta, fs, 0.5, 40.0)["low"]
    if kind == "hf":
        return band_energy_split(delta, fs, 0.5, 40.0)["high"]
    if kind == "gain":
        return gain_fraction(delta, x)
    if kind == "dc":
        mean = delta.mean(-1, keepdims=True)
        return (mean ** 2 * delta.shape[-1]).sum((1, 2)) / ((delta ** 2).sum((1, 2)) + 1e-12)
    if kind == "spike":
        p = int(0.25 * fs)
        w = delta[:, 0, max(0, p - 2): p + 4]
        return (w ** 2).sum(-1) / ((delta ** 2).sum((1, 2)) + 1e-12)
    raise ValueError(kind)


def edit_summary(x: np.ndarray, x_cf: np.ndarray, fs: float, lo=0.5, hi=40.0) -> dict:
    """Read-outs of the counterfactual edit x_cf - x. See delta_summary."""
    return delta_summary(x, x_cf - x, fs, lo, hi)


def delta_summary(x: np.ndarray, delta: np.ndarray, fs: float, lo=0.5, hi=40.0) -> dict:
    """Read-outs of an edit (or an attribution map) `delta` on the input x.

    SER = 1 - phys + gain * phys, where `phys` is the share of delta's energy inside [lo, hi] Hz and
    `gain` is the share of delta's energy along the direction of the *unfiltered* input x
    (gain_fraction). This is the formula behind every reported SER. It differs slightly from the
    orthogonal projection used by diffusion.constraints.PhysConstraint (gain direction = band-passed x,
    applied after band-passing delta): on the saved PTB-XL counterfactuals the two give mean SER that
    differ by less than 0.002, and both are exactly 0 for 'phys' edits.

    Takes delta directly, so an attribution map is read out without forming (x + A) - x.
    """
    b = band_energy_split(delta, fs, lo, hi)
    g = gain_fraction(delta, x)
    bl, mask_frac = beat_locked_fraction(delta, x, fs)
    ser = np.clip(1.0 - b["phys"] + g * b["phys"], 0, 1)
    return {
        "low": b["low"], "phys": b["phys"], "high": b["high"], "gain": g,
        "beat_locked": bl, "beat_window_frac": mask_frac, "ser": ser,
        "rel_l2": np.linalg.norm(delta.reshape(len(delta), -1), axis=1) / (np.linalg.norm(x.reshape(len(x), -1), axis=1) + 1e-8),
    }
