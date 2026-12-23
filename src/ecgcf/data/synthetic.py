"""Tiny synthetic ECG generator.

Purpose: dry-run and unit-test the whole pipeline without downloading anything.
It is NOT meant to produce scientific results. Four labels:
NORM, CD (wide QRS), MI (ST elevation), HYP (tall R wave); labels may overlap.
"""
from __future__ import annotations

import numpy as np

from .io import save_dataset

CLASS_NAMES = ["NORM", "CD", "MI", "HYP"]


def _g(t, mu, amp, w):
    return amp * np.exp(-0.5 * ((t - mu) / w) ** 2)


def synth_ecg(n: int, n_leads: int = 2, length: int = 500, fs: int = 100, seed: int = 0,
              effect: float = 1.0, noise: float = 0.02):
    """effect: strength of the true pathological morphology (1.0 easy ... 0.2 subtle)."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / fs
    X = np.zeros((n, n_leads, length), dtype=np.float32)
    y = np.zeros((n, 4), dtype=np.uint8)
    lead_gain = np.array([1.0, 0.6, 0.8, -0.4, 0.5, 0.7, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3])[:n_leads]
    lead_gain = np.resize(lead_gain, n_leads)
    for i in range(n):
        wide, st, lvh = rng.random(3) < 0.25
        y[i] = [not (wide or st or lvh), wide, st, lvh]
        rr = 60.0 / rng.uniform(55, 100)
        r0 = rng.uniform(0.2, 0.5)
        sig = np.zeros(length)
        k = 0
        while r0 + k * rr < length / fs + 0.5:
            c = r0 + k * rr + rng.normal(0, 0.01)
            qw = 1.0 + 1.2 * effect if wide else 1.0
            ra = 1.0 + 0.6 * effect if lvh else 1.0
            sig += _g(t, c - 0.2, 0.12, 0.025)               # P
            sig += _g(t, c - 0.025 * qw, -0.10, 0.010 * qw)  # Q
            sig += _g(t, c, 1.0 * ra, 0.012 * qw)            # R
            sig += _g(t, c + 0.025 * qw, -0.20 * ra, 0.012 * qw)  # S
            sig += _g(t, c + 0.25, 0.30, 0.05)               # T
            if st:
                sig += _g(t, c + 0.12, 0.25 * effect, 0.06)     # ST elevation
            k += 1
        for c_idx in range(n_leads):
            X[i, c_idx] = lead_gain[c_idx] * sig
        X[i] += noise * rng.standard_normal((n_leads, length))
        X[i] += 0.05 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6.28))[None, :]
    return X, y


def make_synthetic_dataset(path, n=600, n_leads=2, length=500, fs=100, seed=0, effect=1.0, noise=0.02):
    X, y = synth_ecg(n, n_leads, length, fs, seed, effect, noise)
    rng = np.random.default_rng(seed + 1)
    src = rng.integers(0, 2, size=n)
    X[src == 1] *= 1.3                      # source 1: different amplifier gain + extra HF noise
    X[src == 1] += 0.03 * rng.standard_normal(X[src == 1].shape).astype(np.float32)
    fold = rng.integers(1, 11, size=n)  # PTB-XL style folds 1..10
    save_dataset(
        path,
        X=X,
        y=y,
        fold=fold.astype(np.int16),
        source=src.astype(np.int16),
        age=rng.integers(20, 80, size=n).astype(np.int16),
        sex=rng.integers(0, 2, size=n).astype(np.int8),
        patient_id=np.arange(n, dtype=np.int64),
        class_names=np.array(CLASS_NAMES),
        source_names=np.array(["synthetic_A", "synthetic_B"]),
        fs=np.array(fs),
    )
    return path
