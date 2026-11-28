# E2b — nuisance-invariance probe vs. true reliance gap

Spearman with the reliance gap; AUROC separates rho >= 0.9 from rho = 0.5. SER rows (from the E2 audits) for comparison.

| kind | n | score | Spearman | AUROC ρ≥0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|---|---|
| hf | 12 | probe gain | -0.47 | 0.00 | 0.000 / 0.000 / 0.000 / 0.000 |
| hf | 12 | probe gain_small | -0.78 | 0.00 | 0.000 / 0.000 / 0.000 / 0.000 |
| hf | 12 | probe baseline | -0.55 | 0.00 | 0.683 / 0.597 / 0.562 / 0.569 |
| hf | 12 | probe hf | +0.98 | 1.00 | 0.865 / 1.560 / 4.180 / 18.750 |
| hf | 12 | probe control | +0.97 | 1.00 | 1.125 / 1.704 / 4.132 / 17.484 |
| hf | 12 | probe gain_over_control | -0.96 | 0.00 | 0.000 / 0.000 / 0.000 / 0.000 |
| hf | 12 | SER diffusion | +0.66 | 0.89 | 0.335 / 0.333 / 0.348 / 0.426 |
| hf | 12 | SER PGD | +0.70 | 0.94 | 0.234 / 0.234 / 0.252 / 0.340 |
