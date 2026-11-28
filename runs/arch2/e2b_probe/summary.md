# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| baseline | 12 | probe gain | +0.18 | 0.67 | 1.442 / 1.861 / 1.464 / 1.735 |
| baseline | 12 | probe gain_small | +0.18 | 0.67 | 0.445 / 0.565 / 0.458 / 0.544 |
| baseline | 12 | probe baseline | +0.96 | 1.00 | 0.322 / 0.641 / 1.908 / 8.442 |
| baseline | 12 | probe hf | +0.70 | 0.89 | 0.319 / 0.429 / 0.395 / 0.570 |
| baseline | 12 | probe control | +0.18 | 0.67 | 0.435 / 0.534 / 0.453 / 0.486 |
| baseline | 12 | probe gain_over_control | +0.07 | 0.56 | 3.460 / 3.546 / 3.351 / 3.559 |
| baseline | 12 | SER diffusion | +0.89 | 1.00 | 0.043 / 0.048 / 0.056 / 0.243 |
| baseline | 12 | SER PGD | +0.85 | 1.00 | 0.060 / 0.067 / 0.075 / 0.166 |
| gain | 12 | probe gain | +0.87 | 1.00 | 1.272 / 1.356 / 2.932 / 7.571 |
| gain | 12 | probe gain_small | +0.90 | 1.00 | 0.370 / 0.403 / 0.988 / 2.158 |
| gain | 12 | probe baseline | +0.73 | 0.89 | 0.890 / 0.881 / 1.247 / 1.962 |
| gain | 12 | probe hf | +0.92 | 1.00 | 0.714 / 1.120 / 1.840 / 3.486 |
| gain | 12 | probe control | +0.87 | 1.00 | 0.770 / 1.147 / 1.849 / 3.554 |
| gain | 12 | probe gain_over_control | +0.40 | 0.61 | 1.652 / 1.284 / 1.704 / 2.171 |
| gain | 12 | SER diffusion | +0.51 | 0.78 | 0.049 / 0.047 / 0.048 / 0.074 |
| gain | 12 | SER PGD | +0.57 | 0.83 | 0.077 / 0.081 / 0.093 / 0.122 |
| hf | 12 | probe gain | +0.27 | 0.56 | 1.753 / 1.603 / 1.504 / 2.283 |
| hf | 12 | probe gain_small | +0.34 | 0.61 | 0.536 / 0.474 / 0.448 / 0.732 |
| hf | 12 | probe baseline | +0.71 | 0.89 | 0.812 / 0.762 / 1.074 / 5.184 |
| hf | 12 | probe hf | +0.95 | 1.00 | 0.241 / 1.231 / 3.205 / 14.218 |
| hf | 12 | probe control | +0.95 | 1.00 | 0.388 / 1.013 / 2.402 / 5.825 |
| hf | 12 | probe gain_over_control | -0.95 | 0.00 | 4.611 / 1.592 / 0.628 / 0.395 |
| hf | 12 | SER diffusion | +0.85 | 1.00 | 0.107 / 0.121 / 0.175 / 0.499 |
| hf | 12 | SER PGD | +0.93 | 1.00 | 0.088 / 0.106 / 0.159 / 0.498 |

Gain shortcut: Spearman(probe gain) − Spearman(diffusion SER) = +0.36 [-0.01, +0.92] (bootstrap 95% CI)

Gain shortcut: Spearman(probe gain) − Spearman(PGD SER) = +0.30 [-0.17, +0.80] (bootstrap 95% CI)
