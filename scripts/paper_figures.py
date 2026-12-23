"""Figures of the paper. Every plotted value is read from runs/; nothing is typed by hand.

    python scripts/paper_figures.py --out figures        # fig1 ... fig6, figS1 ... figS3 as .png (600 dpi) and .pdf

Fig. 1 and Fig. 2 are drawings (Fig. 2 uses a synthetic ECG). Inputs of the others:
  Fig. 3, 4   runs/attribution/attribution_rows.csv, runs/band_probe/band_probe_rows.csv
  Fig. 5      runs/single_model/rules.csv
  Fig. 6      runs/foundation/report.json, runs/foundation/report_ig_blur.json
  Fig. S1     runs/e3b_device/sweep_rows.csv
  Fig. S2     runs/mitigation/{ptbxl,cinc}/mitigation_rows.csv
  Fig. S3     runs/foundation/hf_floor.json (scripts/hubert_hf_floor.py)
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_stats import sp  # noqa: E402
from single_model import load  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, TRACE = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95"
WIDTH = 6.3  # inches: text width of the manuscript
RHO = [0.5, 0.7, 0.9, 1.0]
SETTINGS = [("PTB-XL ResNet1D", "PTB-XL, ResNet1D"), ("PTB-XL Inception1D", "PTB-XL, Inception1D"),
            ("CinC ResNet1D", "CinC 2021, ResNet1D")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def r2(v: float) -> str:
    """Two decimals, half away from zero, typographic minus (same rule as the tables)."""
    return str(Decimal(repr(round(float(v), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)).replace("-", "−")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    c, h = (p + z * z / 2 / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return max(0.0, (c - h) / (1 + z * z / n)), min(1.0, (c + h) / (1 + z * z / n))


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=600)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("  ", name)


def series(ax, x, groups, color, marker, label, dodge=0.0, ls="-"):
    """Mean line with the range over seeds as a band. groups: pandas groupby on rho -> one column."""
    xs = np.asarray(x) + dodge
    ax.fill_between(xs, [groups.min()[r] for r in x], [groups.max()[r] for r in x], color=color, alpha=0.18, lw=0)
    ax.plot(xs, [groups.mean()[r] for r in x], color=color, lw=1.6, ls=ls, marker=marker, ms=4.6, mec="white", mew=0.7,
            label=label)


# ------------------------------------------------------------------------------------------------ Fig. 1
def fig1(out: Path) -> None:
    W, H = WIDTH * 72, 254  # points
    blue, orange, green = ("#eef4fc", "#256abf"), ("#fdf0ea", "#c4541f"), ("#e9f7f1", "#137a55")
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.9, ls="-", r=4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))

    def box(x, top, w, h, title, lines, col, dashed=False):
        """Title and lines are placed one by one on a fixed grid, so the line spacing is always the same."""
        rbox(x, top - h, w, h, "white" if dashed else col[0], col[1], ls=(0, (3, 2)) if dashed else "-")
        block = 7 + 10.8 + 9.3 * (len(lines) - 1)
        y = top - (h - block) / 2 - 6.0
        ax.text(x + w / 2, y, title, ha="center", va="baseline", fontsize=8, weight="bold", color=INK)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, y - 10.8 - 9.3 * i, s, ha="center", va="baseline", fontsize=7.2, color=INK)

    def down(x, y1, y2, col):
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>", mutation_scale=7, lw=1.0, color=col,
                                     shrinkA=0, shrinkB=0))

    cols = [(1, 143, blue, "1  Build models with known G"), (157, 139, orange, "2  Audit held-out ECGs"),
            (309, 143.6, green, "3  Score the read-outs")]
    for x, w, c, t in cols:
        rbox(x, 1, w, H - 2, "white", c[1], lw=1.1, r=5)
        rbox(x, H - 21, w, 20, c[1], c[1], lw=1.1, r=5)
        ax.text(x + w / 2, H - 14, t, ha="center", va="baseline", fontsize=8.4, weight="bold", color="white")
    top, bottom = H - 28, 8

    # column 1
    x, w, c = 7, 131, blue
    hs, gap = [38, 57, 38, 38], 0
    gap = (top - bottom - sum(hs)) / 3
    items = [("ECG data", ["PTB-XL (target MI)", "CinC 2021 (target AF)"]),
             ("Link a shortcut to the label", ["E2: baseline wander, gain or", "high-frequency noise", "E3b: recorder or hospital",
                                               "ρ = 0.5, 0.7, 0.9, 1.0"]),
             ("Train classifiers", ["ResNet1D, Inception1D", "192 models (+32 HuBERT-ECG)"]),
             ("Ground truth per model", ["G = AUROC (aligned)", "− AUROC (conflicting)"])]
    y = top
    for i, ((t, ls), h) in enumerate(zip(items, hs)):
        box(x, y, w, h, t, ls, c)
        if i:
            down(x + w / 2, y + gap - 0.8, y + 0.8, c[1])
        y -= h + gap

    # column 2
    x, w, c = 166, 121, orange
    rh = 57
    dash_bottom = bottom + rh + 15
    inner = top - 5 - (dash_bottom + 5)
    bh = (inner - 2 * 6) / 3
    rbox(x - 5, dash_bottom, w + 10, top - dash_bottom, "white", c[1], lw=0.7, ls=(0, (3, 2)))
    y = top - 5
    for t, l in [("Counterfactuals", "diffusion · PGD"), ("Probes", "band restriction · amplitude"),
                 ("Attribution maps", "saliency · IG · GradientSHAP")]:
        box(x, y, w, bh, t, [l], c)
        y -= bh + 6
    box(x, bottom + rh, w, rh, "Read-outs", ["SER, probe scores (no labels)", "planted share (artefact known)",
                                             "device shift, device alignment", "(source labels)"], c)
    down(x + w / 2, dash_bottom - 0.6, bottom + rh + 0.8, c[1])

    # column 3
    x, w, c = 315, 131.6, green
    hs = [51, 51, 57]
    gap = (top - bottom - sum(hs)) / 2
    y = top
    items = [("Rank models", ["Spearman correlation", "between read-out and G,", "AUROC for ρ = 0.9 vs. 0.5"], c, False),
             ("Decide for one model", ["Flag if above the maximum", "of clean reference models", "(ρ = 0.5)"], c, False),
             ("Follow-up experiments", ["E4: does band-pass filtering", "remove the shortcut?", "E5: do the results hold for a",
                                        "pre-trained Transformer?"], ("white", "#7a7975"), True)]
    for i, ((t, ls, col, d), h) in enumerate(zip(items, hs)):
        box(x, y, w, h, t, ls, col, dashed=d)
        if i == 1:
            down(x + w / 2, y + gap - 0.8, y + 0.8, c[1])
        y -= h + gap

    for x1, x2 in [(145.5, 155.5), (297.5, 307.5)]:
        ax.add_patch(FancyArrowPatch((x1, H / 2 - 8), (x2, H / 2 - 8), arrowstyle="simple,head_width=1.2,head_length=0.9,tail_width=0.45",
                                     mutation_scale=7, color=INK2, lw=0, shrinkA=0, shrinkB=0))
    save(fig, out, "fig1")


# ------------------------------------------------------------------------------------------------ Fig. 2
def fig2(out: Path) -> None:
    fs = 100
    t = np.arange(0, 10, 1 / fs)
    g = lambda c, s, a: a * np.exp(-0.5 * ((t - c) / s) ** 2)
    onsets = 0.4 + 0.85 * np.arange(12)
    clean = sum(g(b - 0.18, 0.025, 0.12) + g(b - 0.03, 0.008, -0.12) + g(b, 0.012, 1.0) + g(b + 0.03, 0.01, -0.25) + g(b + 0.28, 0.05, 0.3)
                for b in onsets)
    x = clean + 0.06 * np.sin(2 * np.pi * 45 * t + 0.8) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    F, f = np.fft.rfft(x), np.fft.rfftfreq(len(t), 1 / fs)
    F[(f < 0.5) | (f > 40)] = 0
    bx = np.fft.irfft(F, len(t))                                     # the filter of the paper, applied to this signal
    xcf = clean - 0.05 * sum(g(b + 0.28, 0.05, 1.0) for b in onsets)
    m = t < 2.87
    t, x, bx, xcf, clean = t[m], x[m], bx[m], xcf[m], clean[m]

    W, H = WIDTH * 72, 226
    fig = plt.figure(figsize=(W / 72, H / 72))
    pw, gap = 106.5, (W - 4 * 106.5) / 3
    need = {"none": ("#e9f7f1", "#137a55", "-", "needs no labels"),
            "artefact": ("#fff6e0", "#b07a00", (0, (3.5, 1.8)), "needs the type of artefact"),
            "source": ("#fdecec", "#b8322f", (0, (1, 1.2)), "needs source labels")}
    panels = [
        ("(a) Counterfactual", r"$x$ (grey), $x^{\mathrm{cf}}$ (blue)", [r"Smallest change $\delta$ that flips the", "decision (diffusion or PGD)"],
         [("none", [r"SER: share of $\delta$ outside 0.5–40 Hz", "or along the gain direction"]),
          ("artefact", [r"Planted share: share of $\delta$ in the", "artefact band or gain direction"]),
          ("source", [r"Device shift: does $\delta$ move $x$", "towards the source linked with", "the new decision?"])]),
        ("(b) Band-restriction probe", r"$x$ (grey), $\mathcal{B}x$, 0.5–40 Hz (blue)",
         [r"Change of the target logit $z$ when", "the ECG is band-pass filtered"],
         [("none", [r"BR: mean of $|z(\mathcal{B}x) - z(x)|$"]),
          ("none", ["High-pass and low-pass versions:", "which side of the band matters"])]),
        ("(c) Amplitude probe", r"$2x$ (blue), $x$ (grey), $x/2$ (orange)",
         [r"Change of the target logit $z$ when", "the gain is doubled or halved"],
         [("none", [r"AP: mean of $|z(2x) - z(x)|$", r"and $|z(x/2) - z(x)|$"])]),
        ("(d) Attribution map", r"$x$ (grey), attribution (strip)", ["Gradient-based map of the target", r"logit $z$, scored like $\delta$"],
         [("none", [r"SER, as for $\delta$"]), ("artefact", [r"Planted share, as for $\delta$"]),
          ("source", ["Device alignment: cosine with the", "map of the source classifier"])]),
    ]
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for k, (title, sub, what, boxes) in enumerate(panels):
        x0 = k * (pw + gap)
        ax.text(x0, H - 9, title, fontsize=8.5, color=INK, va="baseline")
        ax.text(x0, H - 19, sub, fontsize=7, color=INK2, va="baseline")
        for i, s in enumerate(what):
            ax.text(x0, 112 - 8.8 * i, s, fontsize=7, color=INK, va="baseline")
        y = 96.5
        for nd, lines in boxes:
            fc, ec, ls, _ = need[nd]
            h = 6.6 + 8.4 * len(lines)
            ax.add_patch(FancyBboxPatch((x0 + 0.4, y - h), pw - 0.8, h, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec, lw=0.8, ls=ls))
            for i, s in enumerate(lines):
                ax.text(x0 + 3.2, y - 9.4 - 8.4 * i, s, fontsize=6.8, color=INK, va="baseline")
            y -= h + 3
        a = fig.add_axes([x0 / W, 124 / H, pw / W, 78 / H])
        a.axis("off"); a.set_xlim(0, t[-1])
        if k == 0:
            a.plot(t, x + 1.0, color=TRACE, lw=0.7); a.plot(t, xcf + 1.0, color=BLUE, lw=0.7)
            a.plot(t, (xcf - x) * 2 - 0.12, color=ORANGE, lw=0.6); a.set_ylim(-0.42, 2.05)
            a.text(0, 0.38, r"$\delta = x^{\mathrm{cf}} - x$ (orange, ×2)", fontsize=6.8, color=INK2)
        elif k == 1:
            a.plot(t, x + 1.15, color=TRACE, lw=0.7); a.plot(t, bx - 0.1, color=BLUE, lw=0.7); a.set_ylim(-0.5, 2.25)
        elif k == 2:
            a.plot(t, 2 * x + 2.15, color=BLUE, lw=0.7); a.plot(t, x + 0.75, color=TRACE, lw=0.7)
            a.plot(t, 0.5 * x - 0.1, color=ORANGE, lw=0.7); a.set_ylim(-0.4, 4.25)
        else:
            att = np.convolve(np.abs(np.gradient(clean, 1 / fs)), np.ones(5) / 5, mode="same")
            a.plot(t, x + 0.95, color=TRACE, lw=0.7)
            a.imshow(att[None], aspect="auto", cmap="Blues", extent=(0, t[-1], -0.3, 0.25), vmin=0, vmax=att.max() * 0.8)
            a.set_ylim(-0.42, 2.05); a.set_xlim(0, t[-1])
    hs = [Patch(fc=v[0], ec=v[1], ls=v[2], lw=0.8, label=v[3]) for v in need.values()]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.4, bbox_to_anchor=(0.5, -0.025), handlelength=2.4, columnspacing=2.0)
    save(fig, out, "fig2")


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig3(d: pd.DataFrame, out: Path) -> None:
    kinds = [(("baseline",), "Baseline wander", BLUE, "o", -0.009), (("hf",), "High-frequency noise", ORANGE, "s", -0.003),
             (("gain",), "Gain ×2", AQUA, "^", 0.003), (("device", "site"), "Recorder / hospital (E3b)", YELLOW, "D", 0.009)]
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.25), sharey=True)
    for ax, (s, title), letter in zip(axs, SETTINGS, "abc"):
        for ks, lab, c, mk, dx in kinds:
            series(ax, RHO, d[(d.setting == s) & d.kind.isin(ks)].groupby("rho").reliance_gap, c, mk, lab, dodge=dx)
        ax.set_title(f"({letter}) {title}", loc="left")
        ax.set_xticks(RHO); ax.set_xlabel("Shortcut strength ρ"); ax.set_ylim(-0.08, 1.06)
        ax.axhline(0, color=INK2, lw=0.6)
    axs[0].set_ylabel("Reliance gap G")
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.52, 1.01), columnspacing=1.6)
    save(fig, out, "fig3")


# ------------------------------------------------------------------------------------------------ Fig. 4
def fig4(d: pd.DataFrame, out: Path) -> None:
    cols = [("free_ser", "Diffusion"), ("pgd_free_ser", "PGD"), ("saliency_ser", "Saliency"), ("ig_ser", "IG"),
            ("shap_ser", "GradientSHAP"), ("br", "Band\nrestriction*"), ("gain", "Amplitude*")]
    groups = [(0, 2, "Counterfactual (SER)"), (2, 5, "Attribution map (SER)"), (5, 7, "Probe")]
    kinds = [("baseline", "Baseline wander"), ("hf", "High-frequency noise"), ("gain", "Gain ×2")]
    M, names = [], []
    for s, _ in SETTINGS:
        for k, lab in kinds + [("site", "Hospital") if s.startswith("CinC") else ("device", "Recorder")]:
            q = d[(d.setting == s) & (d.kind == k)]
            M.append([sp(q[c], q.reliance_gap) for c, _ in cols]); names.append(lab)
    M = np.array(M)
    full = np.vstack([M, M.mean(0), M.min(0)])
    cmap = LinearSegmentedColormap.from_list("div", ["#b8322f", "#e88f8e", "#efefef", "#86b6ef", "#104281"])  # neutral at 0
    gap = 0.2
    off = [0, 0, gap, gap, gap, 2 * gap, 2 * gap]
    ypos = list(range(12)) + [12.5, 13.5]
    W = 7 + 2 * gap

    def lum(c):
        c = np.array(c[:3]); c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    fig = plt.figure(figsize=(WIDTH, 3.45))
    ax = fig.add_axes([0.262, 0.01, 0.655, 0.98])
    ax.grid(False)
    for i in range(14):
        for j in range(7):
            col = cmap((full[i, j] + 1) / 2)
            white = 1.05 / (lum(col) + 0.05) > (lum(col) + 0.05) / 0.053      # the text colour with more contrast
            ax.add_patch(plt.Rectangle((j + off[j] + 0.03, ypos[i] - 0.46), 0.94, 0.92, color=col, lw=0))
            ax.text(j + off[j] + 0.5, ypos[i], r2(full[i, j]), ha="center", va="center_baseline", fontsize=7.4,
                    color="white" if white else INK, weight="bold" if i >= 12 else "normal")
    ax.set_xlim(0, W); ax.set_ylim(14.05, -2.75)
    for j, (_, lab) in enumerate(cols):
        ax.text(j + off[j] + 0.5, -0.62, lab, ha="center", va="bottom", fontsize=7.5, color=INK, linespacing=1.0)
    for a0, a1, name in groups:
        xl, xr = a0 + off[a0] + 0.05, a1 - 1 + off[a1 - 1] + 0.95
        ax.plot([xl, xl, xr, xr], [-1.8, -1.98, -1.98, -1.8], color=INK, lw=0.8, clip_on=False)
        ax.text((xl + xr) / 2, -2.08, name, ha="center", va="bottom", fontsize=8, weight="bold", color=INK)
    ax.set_xticks([]); ax.set_yticks(ypos)
    ax.set_yticklabels(names + ["Mean (12 sweeps)", "Worst sweep"], fontsize=7.5, color=INK)
    for tl in ax.get_yticklabels()[12:]:
        tl.set_weight("bold")
    for name, y in [("PTB-XL\nResNet1D", 1.5), ("PTB-XL\nInception1D", 5.5), ("CinC 2021\nResNet1D", 9.5)]:
        ax.text(-2.4, y, name, ha="center", va="center", fontsize=7.8, weight="bold", color=INK, linespacing=1.1)
    for yb in (3.5, 7.5):
        ax.plot([-2.92, W], [yb, yb], color=INK2, lw=0.6, clip_on=False)
    ax.plot([-2.92, W], [12.0, 12.0], color=INK, lw=0.9, clip_on=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)), cax=fig.add_axes([0.929, 0.03, 0.016, 0.79]),
                      ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1"])
    cb.set_label("Spearman correlation with G", fontsize=7.8); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=2)
    save(fig, out, "fig4")


# ------------------------------------------------------------------------------------------------ rows grouped by family
def grouped_rows(groups, gap):
    y, ys, heads = 0.0, [], []
    for i, (hdr, items) in enumerate(groups):
        y += gap if i else 0
        heads.append((y - 0.68, hdr))
        for _ in items:
            ys.append(y); y += 1
    return ys, heads, y - 1


def draw_heads(ax, heads, text=True, rule=0.3):
    for k, (y, hdr) in enumerate(heads):
        if text:
            ax.annotate(hdr, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-3.5, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7.5, weight="bold", color=INK, annotation_clip=False)
        if k:
            ax.axhline(y - rule, color="#c9c8c3", lw=0.6, zorder=0)


# ------------------------------------------------------------------------------------------------ Fig. 5
def fig5(T: pd.DataFrame, out: Path) -> None:
    groups = [("Counterfactual SER", [("free_ser", "Diffusion"), ("pgd_free_ser", "PGD")]),
              ("Attribution-map SER", [("saliency_ser", "Saliency"), ("ig_ser", "IG"), ("shap_ser", "GradientSHAP")]),
              ("Probe", [("br", "Band restriction"), ("gain", "Amplitude")]),
              ("Combined rule", [("two_probes", "Band OR amplitude"), ("probes_or_diffusion", "Band OR amplitude\nOR diffusion SER")])]
    items = [it for _, its in groups for it in its]
    ys, heads, ymax = grouped_rows(groups, gap=0.62)
    T = T.set_index(["scheme", "readout"])
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.35), sharey=True)
    for ax, scheme, title in zip(axs, ("same", "transfer"), ("(a) References from the same setting", "(b) References from the other settings")):
        for (key, _), y in zip(items, ys):
            r = T.loc[(scheme, key)]
            if key == "two_probes":
                ax.axhspan(y - 0.47, y + 0.47, color="#eef4fc", zorder=0)
            for col, n, c, mk, lab, dy in (("sens_reliant", "n_reliant", BLUE, "o", "Reliant classifiers flagged", 0.0),
                                           ("fpr_clean", "n_clean", ORANGE, "s", "Clean classifiers flagged", 0.0)):
                k = round(r[col] * r[n])
                if not (scheme == "same" and col == "fpr_clean"):
                    lo, hi = wilson(k, int(r[n]))
                    ax.plot([100 * lo, 100 * hi], [y + dy] * 2, color=c, lw=1.1, zorder=2, solid_capstyle="butt")
                ax.scatter(100 * k / r[n], y + dy, s=20, color=c, marker=mk, lw=0, zorder=3,
                           label=lab if key == "free_ser" else None)
        draw_heads(ax, heads, text=ax is axs[0])
        ax.set_xlim(-2, 101); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("Classifiers flagged (%)"); ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(ys); axs[0].set_yticklabels([l for _, l in items], color=INK, linespacing=0.95)
    axs[0].set_ylim(ymax + 0.65, -1.15); axs[0].tick_params(axis="y", length=0); axs[1].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.95))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.01))
    save(fig, out, "fig5")


# ------------------------------------------------------------------------------------------------ Fig. 6
def fig6(rep: dict, blur: dict, out: Path) -> None:
    models = [("ResNet1D", BLUE, "o"), ("Inception1D", ORANGE, "s"), ("HuBERT-ECG", AQUA, "^")]
    cf = [("free_ser", "SER, diffusion"), ("pgd_free_ser", "SER, PGD")]
    am = [("saliency_ser", "SER, saliency"), ("ig_ser", "SER, IG†"), ("shap_ser", "SER, GradientSHAP")]
    panels = [("device", "(a) Recorder shortcut",
               [("Counterfactual", [("free_device_shift", "Device shift, diffusion"), ("pgd_free_device_shift", "Device shift, PGD")] + cf),
                ("Attribution map", [("saliency_device_align", "Device alignment, saliency")] + am),
                ("Probe", [("br", "Band restriction")])]),
              ("hf", "(b) High-frequency noise",
               [("Counterfactual", [("free_planted_share", "Planted share, diffusion"), ("pgd_free_planted_share", "Planted share, PGD")] + cf),
                ("Attribution map", [("saliency_planted_share", "Planted share, saliency")] + am),
                ("Probe", [("br", "Band restriction")])])]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.75))
    for ax, (kind, title, groups) in zip(axs, panels):
        ys, heads, ymax = grouped_rows(groups, gap=0.72)
        items = [it for _, its in groups for it in its]
        for j, (m, c, mk) in enumerate(models):
            for (key, _), y in zip(items, ys):
                src = blur if (m == "HuBERT-ECG" and key == "ig_ser") else rep   # IG of HuBERT-ECG: blurred baseline
                s, yy = src["scores"][f"{kind} / {key}"][m], y + (j - 1) * 0.24
                ax.plot([s["lo"], s["hi"]], [yy, yy], color=c, lw=1.0, zorder=2, solid_capstyle="butt")
                ax.scatter(s["sp"], yy, color=c, marker=mk, s=17, lw=0, zorder=3, label=m if key == items[0][0] else None)
                fx = rep["fixed_set"].get(f"{kind} / {key}") if m == "HuBERT-ECG" else None
                if fx:
                    yy += 0.17
                    ax.plot([fx["lo"], fx["hi"]], [yy, yy], color=c, lw=0.9, ls=(0, (2, 1.2)), zorder=2)
                    ax.scatter(fx["sp"], yy, facecolor="white", edgecolor=c, marker=mk, s=17, lw=0.9, zorder=4,
                               label="HuBERT-ECG, fixed audit set" if key == items[0][0] else None)
        ax.set_yticks(ys); ax.set_yticklabels([l for _, l in items], color=INK); ax.set_ylim(ymax + 0.6, -1.2)
        draw_heads(ax, heads, rule=0.34)
        ax.axvline(0, color=INK2, lw=0.6); ax.set_xlim(-0.85, 1.03); ax.set_title(title, loc="left")
        ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_xticklabels(["−0.5", "0", "0.5", "1"])
        ax.set_xlabel("Spearman correlation with G (95% CI)"); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, 0.95))
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.01), columnspacing=1.6)
    save(fig, out, "fig6")


# ------------------------------------------------------------------------------------------------ supplementary figures
def legend(ax, **kw):
    """Legend on a white patch, so grid lines do not run through its text."""
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.25, **kw)


def figS1(e: pd.DataFrame, out: Path) -> None:
    g = e.groupby("rho")
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.15))
    panels = [("(a) Ground truth", "G and AUROC", (0, 1.32), "upper left", [("reliance_gap", "Reliance gap G"), ("auroc_conflict", "MI AUROC, conflicting set")]),
              ("(b) Device shift", "Device shift (source logit)", None, "upper left", [("free_device_shift", "Diffusion CF"), ("pgd_free_device_shift", "PGD CF")]),
              ("(c) Shortcut edit ratio", "SER", (0, 0.32), "upper left", [("free_ser", "Diffusion CF"), ("pgd_free_ser", "PGD CF")])]
    for ax, (title, ylab, ylim, loc, cols) in zip(axs, panels):
        for (c, lab), col, mk in zip(cols, (BLUE, ORANGE), "os"):
            series(ax, RHO, g[c], col, mk, lab)
        ax.set_title(title, loc="left"); ax.set_ylabel(ylab); ax.set_xticks(RHO); ax.set_xlabel("Shortcut strength ρ")
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.axhline(0, color=INK2, lw=0.6)
        legend(ax, loc=loc, fontsize=7, handlelength=1.8)
    axs[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "figS1")


def figS2(root: Path, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=True)
    for ax, (k, title) in zip(axs, (("ptbxl", "(a) PTB-XL, recorder shortcut"), ("cinc", "(b) CinC 2021, hospital shortcut"))):
        g = pd.read_csv(root / f"runs/mitigation/{k}/mitigation_rows.csv").groupby("rho")
        for c, lab, col, mk in (("gap_original", "Original", BLUE, "o"), ("gap_testtime", "Band-pass at test time", ORANGE, "s"),
                                ("gap_retrained", "Retrained on band-passed ECGs", AQUA, "^")):
            series(ax, RHO, g[c], col, mk, lab)
        ax.set_title(title, loc="left"); ax.set_xticks(RHO); ax.set_xlabel("Shortcut strength ρ"); ax.axhline(0, color=INK2, lw=0.6)
    axs[0].set_ylabel("Reliance gap G"); axs[0].set_ylim(-0.03, 0.85)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.01), columnspacing=1.4)
    save(fig, out, "figS2")


def figS3(s: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    for m, lab, c, mk in (("ResNet1D", "ResNet1D", BLUE, "o"), ("HuBERT", "HuBERT-ECG", AQUA, "^")):
        for key, word, ls in (("with_noise", "with", "-"), ("without_noise", "without", (0, (4, 2)))):
            ax.plot(RHO, [100 * s[m][str(r)][key] for r in RHO], color=c, lw=1.6, ls=ls, marker=mk, ms=4.6, mec="white", mew=0.7,
                    label=f"{lab}, ECGs {word} noise")
    ax.set_xticks(RHO); ax.set_xlabel("Shortcut strength ρ"); ax.set_ylabel("Energy of the change above 40 Hz (%)"); ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.01), fontsize=7, handlelength=3.0, columnspacing=1.5)
    save(fig, out, "figS3")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    js = lambda p: json.loads((root / p).read_text(encoding="utf-8"))
    d = load(root)
    fig1(out); fig2(out); fig3(d, out); fig4(d, out)
    fig5(pd.read_csv(root / "runs/single_model/rules.csv"), out)
    fig6(js("runs/foundation/report.json"), js("runs/foundation/report_ig_blur.json"), out)
    figS1(pd.read_csv(root / "runs/e3b_device/sweep_rows.csv"), out)
    figS2(root, out)
    figS3(js("runs/foundation/hf_floor.json"), out)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
