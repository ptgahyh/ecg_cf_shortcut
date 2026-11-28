# Pooled comparison of audit methods (ser, label-free)

12 configurations, 192 classifiers, 4000 bootstrap samples, seed 0. Exploratory (decided after seeing the results).

## Spearman with the reliance gap, per configuration

| configuration | n | diffusion | PGD | saliency | IG | SHAP |
|---|---|---|---|---|---|---|
| CinC ResNet1D, baseline | 12 | +0.72 | +0.54 | +0.55 | +0.59 | +0.68 |
| CinC ResNet1D, gain | 12 | +0.80 | +0.62 | +0.57 | +0.48 | +0.55 |
| CinC ResNet1D, hf | 12 | +0.90 | +0.97 | +0.98 | +0.85 | +0.93 |
| CinC ResNet1D, site | 20 | +0.62 | +0.29 | +0.29 | +0.18 | +0.18 |
| PTB-XL Inception1D, baseline | 12 | +0.92 | +0.86 | +0.86 | +0.62 | +0.81 |
| PTB-XL Inception1D, device | 20 | +0.85 | +0.86 | +0.86 | -0.26 | -0.41 |
| PTB-XL Inception1D, gain | 12 | +0.53 | +0.52 | +0.34 | -0.15 | -0.13 |
| PTB-XL Inception1D, hf | 12 | +0.85 | +0.94 | +0.90 | +0.52 | +0.52 |
| PTB-XL ResNet1D, baseline | 20 | +0.86 | +0.69 | +0.61 | +0.42 | +0.59 |
| PTB-XL ResNet1D, device | 20 | +0.84 | +0.56 | +0.53 | +0.14 | +0.18 |
| PTB-XL ResNet1D, gain | 20 | +0.68 | +0.09 | +0.04 | -0.06 | -0.02 |
| PTB-XL ResNet1D, hf | 20 | +0.94 | +0.94 | +0.95 | +0.90 | +0.93 |
| **mean / worst** | | **+0.79 / +0.53** | **+0.66 / +0.09** | **+0.62 / +0.04** | **+0.35 / -0.26** | **+0.40 / -0.41** |

## diffusion minus other method (mean Spearman over configurations)

| method | difference | 95% CI, stratified by rho (main) | 95% CI, unstratified (sensitivity) |
|---|---|---|---|
| PGD | +0.14 | [+0.03; +0.23] | [+0.01; +0.26] |
| saliency | +0.17 | [+0.06; +0.28] | [+0.04; +0.29] |
| IG | +0.44 | [+0.31; +0.57] | [+0.27; +0.58] |
| SHAP | +0.39 | [+0.27; +0.52] | [+0.23; +0.53] |

A CI that excludes 0 under the stratified scheme but not under the unstratified one should be reported as sensitive to the resampling scheme.
