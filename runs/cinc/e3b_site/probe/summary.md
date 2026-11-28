# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| device | 20 | probe gain | +0.24 | 0.68 | 1.120 / 1.182 / 1.146 / 1.352 |
| device | 20 | probe gain_small | +0.16 | 0.66 | 0.359 / 0.374 / 0.355 / 0.425 |
| device | 20 | probe baseline | +0.75 | 0.90 | 1.023 / 1.130 / 1.506 / 2.615 |
| device | 20 | probe hf | +0.41 | 0.72 | 0.630 / 0.886 / 0.635 / 1.151 |
| device | 20 | probe control | +0.27 | 0.68 | 0.734 / 0.977 / 0.669 / 1.452 |
| device | 20 | probe gain_over_control | -0.33 | 0.34 | 1.731 / 1.267 / 1.817 / 1.032 |
| device | 20 | SER diffusion | +0.68 | 0.86 | 0.082 / 0.082 / 0.098 / 0.131 |
| device | 20 | SER PGD | +0.33 | 0.66 | 0.181 / 0.174 / 0.203 / 0.224 |
