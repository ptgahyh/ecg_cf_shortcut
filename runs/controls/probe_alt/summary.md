# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| baseline | 20 | probe gain | +0.53 | 0.72 | 0.773 / 0.805 / 0.734 / 1.193 |
| baseline | 20 | probe gain_small | +0.55 | 0.72 | 0.172 / 0.182 / 0.171 / 0.294 |
| baseline | 20 | probe baseline | +0.71 | 1.00 | 0.159 / 0.289 / 0.608 / 0.422 |
| baseline | 20 | probe hf | -0.36 | 0.38 | 0.180 / 0.205 / 0.180 / 0.143 |
| baseline | 20 | probe control | -0.11 | 0.54 | 0.220 / 0.264 / 0.226 / 0.210 |
| baseline | 20 | probe gain_over_control | +0.39 | 0.62 | 3.701 / 3.162 / 3.322 / 5.868 |
| baseline | 20 | SER diffusion | +0.84 | 0.94 | 0.038 / 0.045 / 0.057 / 0.403 |
| baseline | 20 | SER PGD | +0.70 | 0.78 | 0.136 / 0.130 / 0.146 / 0.255 |
| device | 20 | probe gain | +0.01 | 0.48 | 1.246 / 1.191 / 1.191 / 1.391 |
| device | 20 | probe gain_small | -0.08 | 0.46 | 0.302 / 0.284 / 0.277 / 0.323 |
| device | 20 | probe baseline | +0.55 | 0.78 | 1.069 / 0.900 / 1.085 / 1.968 |
| device | 20 | probe hf | -0.24 | 0.40 | 0.568 / 0.480 / 0.454 / 0.366 |
| device | 20 | probe control | -0.25 | 0.38 | 0.653 / 0.544 / 0.505 / 0.442 |
| device | 20 | probe gain_over_control | +0.45 | 0.74 | 2.355 / 2.740 / 2.745 / 3.164 |
| device | 20 | SER diffusion | +0.82 | 0.94 | 0.077 / 0.093 / 0.124 / 0.243 |
| device | 20 | SER PGD | +0.66 | 0.82 | 0.178 / 0.177 / 0.184 / 0.246 |
| gain | 20 | probe gain | +0.95 | 1.00 | 0.399 / 0.776 / 1.592 / 4.947 |
| gain | 20 | probe gain_small | +0.96 | 1.00 | 0.088 / 0.194 / 0.387 / 1.111 |
| gain | 20 | probe baseline | +0.70 | 0.88 | 0.309 / 0.323 / 0.375 / 0.721 |
| gain | 20 | probe hf | +0.87 | 0.96 | 0.199 / 0.253 / 0.341 / 0.643 |
| gain | 20 | probe control | +0.88 | 1.00 | 0.254 / 0.330 / 0.428 / 0.901 |
| gain | 20 | probe gain_over_control | +0.94 | 1.00 | 1.591 / 2.398 / 3.748 / 5.464 |
| gain | 20 | SER diffusion | +0.68 | 0.78 | 0.033 / 0.036 / 0.034 / 0.046 |
| gain | 20 | SER PGD | +0.15 | 0.52 | 0.132 / 0.127 / 0.136 / 0.134 |
| hf | 20 | probe gain | +0.77 | 0.86 | 0.739 / 0.788 / 0.901 / 1.340 |
| hf | 20 | probe gain_small | +0.83 | 0.90 | 0.167 / 0.183 / 0.216 / 0.336 |
| hf | 20 | probe baseline | +0.52 | 0.88 | 0.322 / 0.443 / 0.519 / 0.536 |
| hf | 20 | probe hf | +0.96 | 1.00 | 0.129 / 0.419 / 1.191 / 4.403 |
| hf | 20 | probe control | +0.68 | 0.98 | 0.178 / 0.312 / 0.422 / 0.433 |
| hf | 20 | probe gain_over_control | -0.25 | 0.14 | 4.595 / 2.640 / 2.141 / 3.397 |
| hf | 20 | SER diffusion | +0.94 | 1.00 | 0.152 / 0.229 / 0.327 / 0.471 |
| hf | 20 | SER PGD | +0.94 | 1.00 | 0.130 / 0.184 / 0.311 / 0.662 |

Gain shortcut: Spearman(probe gain) − Spearman(diffusion SER) = +0.27 [+0.00, +0.66] (bootstrap 95% CI)

Gain shortcut: Spearman(probe gain) − Spearman(PGD SER) = +0.78 [+0.29, +1.28] (bootstrap 95% CI)
