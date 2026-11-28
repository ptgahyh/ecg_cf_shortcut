# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| device | 20 | probe gain | +0.10 | 0.44 | 0.000 / 0.000 / 0.000 / 0.000 |
| device | 20 | probe gain_small | +0.08 | 0.44 | 0.000 / 0.000 / 0.000 / 0.000 |
| device | 20 | probe baseline | +0.76 | 0.98 | 1.057 / 0.834 / 1.688 / 2.899 |
| device | 20 | probe hf | -0.34 | 0.16 | 2.567 / 2.141 / 1.683 / 2.026 |
| device | 20 | probe control | -0.12 | 0.30 | 2.628 / 2.311 / 1.864 / 2.304 |
| device | 20 | probe gain_over_control | +0.42 | 0.70 | 0.000 / 0.000 / 0.000 / 0.000 |
| device | 20 | SER diffusion | +0.92 | 1.00 | 0.059 / 0.066 / 0.128 / 0.272 |
| device | 20 | SER PGD | +0.86 | 1.00 | 0.138 / 0.139 / 0.159 / 0.208 |
