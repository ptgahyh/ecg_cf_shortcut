# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| baseline | 20 | probe gain | +0.34 | 0.60 | 1.387 / 1.433 / 1.287 / 1.896 |
| baseline | 20 | probe gain_small | +0.54 | 0.72 | 0.410 / 0.431 / 0.401 / 0.679 |
| baseline | 20 | probe baseline | +0.95 | 1.00 | 0.296 / 0.764 / 2.146 / 4.652 |
| baseline | 20 | probe hf | -0.30 | 0.42 | 0.357 / 0.410 / 0.391 / 0.293 |
| baseline | 20 | probe control | -0.19 | 0.48 | 0.458 / 0.533 / 0.476 / 0.425 |
| baseline | 20 | probe gain_over_control | +0.29 | 0.56 | 3.251 / 2.792 / 2.814 / 4.671 |
| baseline | 20 | SER diffusion | +0.84 | 0.94 | 0.038 / 0.045 / 0.057 / 0.403 |
| baseline | 20 | SER PGD | +0.70 | 0.78 | 0.136 / 0.130 / 0.146 / 0.255 |
| gain | 20 | probe gain | +0.93 | 1.00 | 0.737 / 1.184 / 2.349 / 8.080 |
| gain | 20 | probe gain_small | +0.96 | 1.00 | 0.209 / 0.447 / 0.903 / 2.649 |
| gain | 20 | probe baseline | +0.74 | 0.86 | 0.666 / 0.610 / 0.789 / 1.660 |
| gain | 20 | probe hf | +0.87 | 0.96 | 0.419 / 0.483 / 0.673 / 1.291 |
| gain | 20 | probe control | +0.92 | 1.00 | 0.556 / 0.728 / 1.003 / 2.201 |
| gain | 20 | probe gain_over_control | +0.88 | 1.00 | 1.354 / 1.675 / 2.352 / 3.666 |
| gain | 20 | SER diffusion | +0.68 | 0.78 | 0.033 / 0.036 / 0.034 / 0.046 |
| gain | 20 | SER PGD | +0.15 | 0.52 | 0.132 / 0.127 / 0.136 / 0.134 |
| hf | 20 | probe gain | +0.63 | 0.82 | 1.297 / 1.366 / 1.503 / 2.043 |
| hf | 20 | probe gain_small | +0.82 | 0.90 | 0.396 / 0.429 / 0.503 / 0.774 |
| hf | 20 | probe baseline | +0.57 | 0.98 | 0.640 / 1.038 / 1.322 / 1.423 |
| hf | 20 | probe hf | +0.96 | 1.00 | 0.214 / 1.064 / 3.097 / 14.607 |
| hf | 20 | probe control | +0.77 | 1.00 | 0.343 / 0.706 / 1.041 / 1.181 |
| hf | 20 | probe gain_over_control | -0.56 | 0.04 | 4.367 / 2.039 / 1.464 / 1.887 |
| hf | 20 | SER diffusion | +0.94 | 1.00 | 0.152 / 0.229 / 0.327 / 0.471 |
| hf | 20 | SER PGD | +0.94 | 1.00 | 0.130 / 0.184 / 0.311 / 0.662 |

Gain shortcut: Spearman(probe gain) − Spearman(diffusion SER) = +0.25 [-0.02, +0.61] (bootstrap 95% CI)

Gain shortcut: Spearman(probe gain) − Spearman(PGD SER) = +0.76 [+0.24, +1.28] (bootstrap 95% CI)
