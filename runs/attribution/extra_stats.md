# Additional statistics

12 settings, 192 classifiers, 4000 bootstrap samples (classifiers resampled within each rho level), seed 0.

## Worst setting (minimum per-setting Spearman of SER with the reliance gap)

| method | worst Spearman | 95% CI of the minimum | worst setting |
|---|---|---|---|
| diffusion | +0.53 | [+0.22; +0.68] | PTB-XL Inception1D / gain |
| PGD | +0.09 | [-0.41; +0.38] | PTB-XL ResNet1D / gain |
| saliency | +0.04 | [-0.47; +0.31] | PTB-XL ResNet1D / gain |
| IG | -0.26 | [-0.73; -0.09] | PTB-XL Inception1D / device |
| SHAP | -0.41 | [-0.76; -0.16] | PTB-XL Inception1D / device |

## Pooled difference, diffusion minus method (mean Spearman over settings)

| method | difference | 95% CI | bootstrap p | Holm p |
|---|---|---|---|---|
| PGD | +0.14 | [+0.03; +0.23] | 0.007 | 0.007 |
| saliency | +0.17 | [+0.06; +0.28] | 0.002 | 0.003 |
| IG | +0.44 | [+0.31; +0.57] | 0.000 | 0.001 |
| SHAP | +0.39 | [+0.27; +0.52] | 0.000 | 0.001 |

## Edit size as a confounder (Spearman with the reliance gap)

| setting | n | diff: size | diff: SER | diff: SER, size partialled out | PGD: size | PGD: SER | PGD: SER, size partialled out |
|---|---|---|---|---|---|---|---|
| CinC ResNet1D, baseline | 12 | +0.51 | +0.72 | +0.72 | +0.45 | +0.54 | +0.32 |
| CinC ResNet1D, gain | 12 | -0.08 | +0.80 | +0.84 | -0.05 | +0.62 | +0.67 |
| CinC ResNet1D, hf | 12 | +0.52 | +0.90 | +0.88 | -0.16 | +0.97 | +0.97 |
| CinC ResNet1D, site | 20 | +0.03 | +0.62 | +0.62 | +0.12 | +0.29 | +0.36 |
| PTB-XL Inception1D, baseline | 12 | +0.79 | +0.92 | +0.86 | +0.77 | +0.86 | +0.89 |
| PTB-XL Inception1D, device | 20 | +0.28 | +0.85 | +0.84 | +0.16 | +0.86 | +0.89 |
| PTB-XL Inception1D, gain | 12 | +0.30 | +0.53 | +0.48 | +0.82 | +0.52 | +0.17 |
| PTB-XL Inception1D, hf | 12 | +0.68 | +0.85 | +0.86 | +0.69 | +0.94 | +0.91 |
| PTB-XL ResNet1D, baseline | 20 | +0.60 | +0.86 | +0.80 | +0.64 | +0.69 | +0.33 |
| PTB-XL ResNet1D, device | 20 | +0.41 | +0.84 | +0.84 | +0.33 | +0.56 | +0.49 |
| PTB-XL ResNet1D, gain | 20 | -0.17 | +0.68 | +0.71 | +0.12 | +0.09 | +0.04 |
| PTB-XL ResNet1D, hf | 20 | -0.12 | +0.94 | +0.94 | -0.29 | +0.94 | +0.95 |
| **mean** | | +0.31 | +0.79 | +0.78 | +0.30 | +0.66 | +0.58 |
