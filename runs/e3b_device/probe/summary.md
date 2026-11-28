# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| device | 20 | probe gain | +0.23 | 0.62 | 2.065 / 2.030 / 2.103 / 2.443 |
| device | 20 | probe gain_small | -0.09 | 0.46 | 0.698 / 0.658 / 0.648 / 0.757 |
| device | 20 | probe baseline | +0.28 | 0.54 | 2.001 / 1.522 / 1.704 / 2.774 |
| device | 20 | probe hf | -0.29 | 0.32 | 1.058 / 0.807 / 0.808 / 0.694 |
| device | 20 | probe control | -0.26 | 0.38 | 1.194 / 0.931 / 0.885 / 0.839 |
| device | 20 | probe gain_over_control | +0.56 | 0.84 | 1.946 / 2.628 / 2.646 / 2.898 |
| device | 20 | SER diffusion | +0.82 | 0.94 | 0.077 / 0.093 / 0.124 / 0.243 |
| device | 20 | SER PGD | +0.66 | 0.82 | 0.178 / 0.177 / 0.184 / 0.246 |
