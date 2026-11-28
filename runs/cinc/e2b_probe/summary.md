# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| baseline | 12 | probe gain | -0.42 | 0.33 | 1.068 / 0.782 / 1.132 / 0.778 |
| baseline | 12 | probe gain_small | -0.36 | 0.33 | 0.354 / 0.241 / 0.368 / 0.265 |
| baseline | 12 | probe baseline | +0.90 | 1.00 | 0.359 / 0.597 / 1.395 / 9.954 |
| baseline | 12 | probe hf | -0.41 | 0.39 | 0.503 / 0.617 / 0.670 / 0.225 |
| baseline | 12 | probe control | -0.41 | 0.39 | 0.874 / 1.065 / 1.269 / 0.277 |
| baseline | 12 | probe gain_over_control | +0.31 | 0.56 | 1.337 / 0.764 / 0.997 / 3.035 |
| baseline | 12 | SER diffusion | +0.76 | 0.89 | 0.062 / 0.058 / 0.073 / 0.729 |
| baseline | 12 | SER PGD | +0.54 | 0.72 | 0.116 / 0.120 / 0.117 / 0.535 |
| gain | 12 | probe gain | +0.87 | 1.00 | 0.694 / 0.655 / 1.390 / 4.297 |
| gain | 12 | probe gain_small | +0.87 | 1.00 | 0.211 / 0.215 / 0.475 / 1.342 |
| gain | 12 | probe baseline | +0.66 | 0.89 | 0.647 / 0.678 / 0.792 / 1.289 |
| gain | 12 | probe hf | +0.74 | 0.89 | 0.683 / 0.676 / 0.886 / 1.034 |
| gain | 12 | probe control | +0.45 | 0.72 | 1.164 / 1.064 / 1.279 / 1.658 |
| gain | 12 | probe gain_over_control | +0.85 | 1.00 | 0.593 / 0.635 / 1.160 / 2.633 |
| gain | 12 | SER diffusion | +0.80 | 1.00 | 0.057 / 0.054 / 0.066 / 0.102 |
| gain | 12 | SER PGD | +0.62 | 0.89 | 0.119 / 0.140 / 0.154 / 0.173 |
| hf | 12 | probe gain | +0.12 | 0.44 | 1.121 / 1.050 / 0.832 / 1.196 |
| hf | 12 | probe gain_small | +0.08 | 0.39 | 0.347 / 0.312 / 0.250 / 0.375 |
| hf | 12 | probe baseline | +0.06 | 0.67 | 0.705 / 0.889 / 1.620 / 0.676 |
| hf | 12 | probe hf | +0.94 | 1.00 | 0.303 / 0.700 / 2.518 / 14.097 |
| hf | 12 | probe control | -0.34 | 0.44 | 0.860 / 1.036 / 1.096 / 0.451 |
| hf | 12 | probe gain_over_control | +0.25 | 0.50 | 1.317 / 1.099 / 0.817 / 2.656 |
| hf | 12 | SER diffusion | +0.89 | 1.00 | 0.185 / 0.209 / 0.303 / 0.537 |
| hf | 12 | SER PGD | +0.97 | 1.00 | 0.080 / 0.107 / 0.257 / 0.781 |

Gain shortcut: Spearman(probe gain) − Spearman(diffusion SER) = +0.09 [-0.04, +0.36] (bootstrap 95% CI)

Gain shortcut: Spearman(probe gain) − Spearman(PGD SER) = +0.24 [-0.40, +0.99] (bootstrap 95% CI)
