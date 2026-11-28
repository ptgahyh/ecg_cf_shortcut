# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| device | 20 | probe gain | +0.38 | 0.58 | 1.751 / 1.490 / 1.598 / 2.189 |
| device | 20 | probe gain_small | +0.30 | 0.54 | 0.548 / 0.468 / 0.486 / 0.640 |
| device | 20 | probe baseline | +0.47 | 0.78 | 1.396 / 1.434 / 1.248 / 1.803 |
| device | 20 | probe hf | -0.07 | 0.28 | 0.821 / 0.452 / 0.418 / 0.670 |
| device | 20 | probe control | -0.07 | 0.28 | 0.867 / 0.504 / 0.434 / 0.678 |
| device | 20 | probe gain_over_control | +0.55 | 0.94 | 2.235 / 3.074 / 3.720 / 3.431 |
| device | 20 | SER diffusion | +0.85 | 1.00 | 0.079 / 0.085 / 0.224 / 0.357 |
| device | 20 | SER PGD | +0.85 | 1.00 | 0.114 / 0.119 / 0.204 / 0.283 |
