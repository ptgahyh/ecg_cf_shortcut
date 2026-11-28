from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_examples(x, cf_free, cf_phys, fs, path, n=3, lead=0, labels=None):
    n = min(n, len(x))
    t = np.arange(x.shape[-1]) / fs
    fig, ax = plt.subplots(n, 2, figsize=(11, 2.6 * n), squeeze=False)
    for i in range(n):
        for j, (name, cf) in enumerate([("free", cf_free), ("phys", cf_phys)]):
            if cf is None:
                continue
            a = ax[i, j]
            a.plot(t, x[i, lead], lw=1.0, label="original", color="0.3")
            a.plot(t, cf[i, lead], lw=1.0, label=f"counterfactual ({name})", color="tab:red")
            a.plot(t, cf[i, lead] - x[i, lead] - 1.5 * np.abs(x[i, lead]).max(), lw=0.8,
                   label="edit", color="tab:blue")
            a.set_title(f"sample {i} - {name}" + (f" - {labels[i]}" if labels is not None else ""), fontsize=9)
            if i == 0 and j == 0:
                a.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_budget_curves(budgets, curves: dict, path):
    fig, a = plt.subplots(figsize=(5, 3.6))
    for name, c in curves.items():
        a.plot(budgets, c, label=name)
    a.set_xlabel("relative L2 edit budget  ||x'-x|| / ||x||")
    a.set_ylabel("flip rate")
    a.set_ylim(0, 1.02)
    a.legend()
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_band_shares(summary: dict, path):
    """summary: {mode: {'low':..,'phys':..,'high':..,'gain':..}} (means)."""
    modes = list(summary)
    keys = ["low", "phys", "high", "gain"]
    w = 0.8 / len(modes)
    fig, a = plt.subplots(figsize=(5.5, 3.4))
    for i, m in enumerate(modes):
        a.bar(np.arange(len(keys)) + i * w, [summary[m][k] for k in keys], w, label=m)
    a.set_xticks(np.arange(len(keys)) + w * (len(modes) - 1) / 2)
    a.set_xticklabels(["<0.5 Hz", "0.5-40 Hz", ">40 Hz", "global gain"])
    a.set_ylabel("share of edit energy")
    a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
