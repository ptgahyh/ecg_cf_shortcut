# Foundation-model follow-up: HuBERT-ECG (pretrained Transformer) vs the two CNNs

32 fine-tuned HuBERT-ECG classifiers. CNN columns: the same shortcut kind on PTB-XL in the main study.
Spearman with a 95% bootstrap CI (resampled within ρ, 4000×); AUROC separates ρ = 0.9 from ρ = 0.5. Exploratory follow-up, not part of the 12 main configurations.

## 1. Reliance gap G learned (median over seeds)

| shortcut | model | G at ρ = 0.5 | G at ρ = 1.0 | n |
|---|---|---|---|---|
| device | HuBERT-ECG | +0.047 | +0.874 | 20 |
| device | Inception1D | +0.035 | +0.843 | 20 |
| device | ResNet1D | +0.046 | +0.781 | 20 |
| hf | HuBERT-ECG | +0.028 | +1.000 | 12 |
| hf | Inception1D | +0.000 | +1.000 | 12 |
| hf | ResNet1D | -0.001 | +1.000 | 20 |

## 2. Ranking reliance: Spearman [95% CI] / AUROC

### device

| read-out | HuBERT-ECG | Inception1D | ResNet1D |
|---|---|---|---|
| SER, diffusion CF | +0.89 [+0.82, +0.97] / 1.00 | +0.85 [+0.77, +0.95] / 1.00 | +0.84 [+0.72, +0.91] / 0.92 |
| SER, PGD CF | +0.86 [+0.78, +0.97] / 1.00 | +0.86 [+0.76, +0.94] / 1.00 | +0.56 [+0.35, +0.76] / 0.56 |
| Band-restriction probe | +0.94 [+0.89, +0.98] / 1.00 | +0.90 [+0.83, +0.95] / 1.00 | +0.81 [+0.66, +0.93] / 0.92 |
| Amplitude probe | +0.40 [+0.05, +0.73] / 0.40 | +0.27 [-0.12, +0.67] / 0.32 | +0.18 [-0.32, +0.59] / 0.52 |
| SER, saliency | +0.84 [+0.76, +0.95] / 1.00 | +0.86 [+0.77, +0.95] / 1.00 | +0.53 [+0.28, +0.74] / 0.56 |
| SER, Integrated Gradients | +0.32 [+0.01, +0.63] / 0.52 | -0.26 [-0.60, +0.16] / 0.40 | +0.14 [-0.32, +0.52] / 0.36 |
| SER, GradientSHAP | +0.22 [-0.08, +0.55] / 0.48 | -0.41 [-0.77, +0.01] / 0.40 | +0.18 [-0.31, +0.60] / 0.52 |
| Device shift, diffusion CF | +0.95 [+0.94, +0.98] / 1.00 | +0.91 [+0.86, +0.96] / 1.00 | +0.89 [+0.78, +0.95] / 0.96 |
| Device shift, PGD CF | +0.91 [+0.85, +0.97] / 1.00 | +0.89 [+0.83, +0.96] / 1.00 | +0.91 [+0.85, +0.95] / 1.00 |
| Device alignment, saliency | +0.93 [+0.91, +0.97] / 1.00 | +0.93 [+0.91, +0.97] / 1.00 | +0.92 [+0.88, +0.96] / 1.00 |

### hf

| read-out | HuBERT-ECG | Inception1D | ResNet1D |
|---|---|---|---|
| SER, diffusion CF | +0.66 [+0.38, +0.91] / 0.78 | +0.85 [+0.79, +0.98] / 1.00 | +0.94 [+0.92, +0.98] / 1.00 |
| SER, PGD CF | +0.70 [+0.44, +0.91] / 0.89 | +0.94 [+0.93, +0.98] / 1.00 | +0.94 [+0.92, +0.98] / 1.00 |
| Band-restriction probe | +0.94 [+0.92, +0.98] / 1.00 | +0.94 [+0.87, +0.99] / 1.00 | +0.94 [+0.92, +0.97] / 1.00 |
| Amplitude probe | -0.61 [-0.82, -0.39] / 0.00 | +0.54 [+0.24, +0.83] / 0.44 | +0.90 [+0.84, +0.96] / 1.00 |
| SER, saliency | +0.66 [+0.38, +0.91] / 0.78 | +0.90 [+0.81, +0.97] / 1.00 | +0.95 [+0.93, +0.98] / 1.00 |
| SER, Integrated Gradients | +0.62 [+0.29, +0.90] / 0.67 | +0.52 [+0.30, +0.82] / 0.44 | +0.90 [+0.81, +0.98] / 1.00 |
| SER, GradientSHAP | +0.62 [+0.32, +0.90] / 0.56 | +0.52 [+0.30, +0.83] / 0.44 | +0.93 [+0.91, +0.97] / 1.00 |
| Planted share, diffusion CF | +0.60 [+0.35, +0.91] / 0.67 | +0.89 [+0.81, +0.98] / 1.00 | +0.94 [+0.92, +0.98] / 1.00 |
| Planted share, PGD CF | +0.70 [+0.44, +0.91] / 0.89 | +0.91 [+0.83, +0.98] / 1.00 | +0.95 [+0.93, +0.99] / 1.00 |
| Planted share, saliency | +0.66 [+0.38, +0.91] / 0.78 | +0.91 [+0.83, +0.98] / 1.00 | +0.95 [+0.93, +0.99] / 1.00 |

### hf, all classifiers audited on the same ECGs

| read-out | HuBERT-ECG | 95% CI without strata | within seed |
|---|---|---|---|
| SER, diffusion CF | +0.89 [+0.79, +0.99] / 1.00 | [+0.54, +1.00] | 1.00, 0.80, 0.80 |
| SER, PGD CF | +0.84 [+0.74, +0.96] / 1.00 | [+0.42, +0.97] | 1.00, 0.80, 0.80 |
| Planted share, diffusion CF | +0.88 [+0.79, +0.96] / 1.00 | [+0.54, +1.00] | 1.00, 0.80, 0.80 |
| Planted share, PGD CF | +0.85 [+0.74, +0.97] / 1.00 | [+0.44, +0.98] | 1.00, 0.80, 0.80 |

## 3. Single-model PASS / FAIL with thresholds frozen on the 48 clean CNN classifiers

Reliant: G ≥ 0.25 (n = 17); clean: ρ = 0.5 (n = 8).

| rule | threshold (max of CNN clean) | reliant flagged | clean flagged |
|---|---|---|---|
| Band-restriction probe | 0.795 | 100% (17) | 0% (8) |
| Amplitude probe | 3.054 | 0% (17) | 0% (8) |
| SER, diffusion CF | 0.224 | 53% (17) | 38% (8) |
| SER, PGD CF | 0.223 | 41% (17) | 25% (8) |
| SER, saliency | 0.223 | 41% (17) | 25% (8) |
| Band OR amplitude probe | each member's | 100% (17) | 0% (8) |

Note: HuBERT-ECG's first convolution has no bias and is followed by per-channel GroupNorm, so the model is invariant to a global gain. The amplitude shortcut cannot be learned (G ≈ 0 at every ρ is expected) and the amplitude probe reads ≈ 0 by construction.
