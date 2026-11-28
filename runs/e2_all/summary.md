# E2 — planted shortcuts, all kinds

Spearman correlation between the audit metric and the true reliance gap (AUROC: separating rho >= 0.9 from the lowest rho). Primary metrics: SER (label-free) and planted share.

| kind | n | metric | diffusion ρ | PGD ρ | diffusion AUROC | PGD AUROC | G1: diffusion − PGD (95% CI) |
|---|---|---|---|---|---|---|---|
| hf | 20 | ser | +0.94 | +0.94 | 1.00 | 1.00 | -0.00 [-0.06, +0.09] |
| hf | 20 | planted_share | +0.94 | +0.95 | 1.00 | 1.00 | -0.01 [-0.07, +0.03] |
| hf | 20 | constraint_cost | +0.38 | +0.68 | 0.62 | 0.90 | – |
| gain | 20 | ser | +0.68 | +0.09 | 0.80 | 0.50 | +0.55 [-0.16, +1.17] |
| gain | 20 | planted_share | +0.78 | +0.89 | 0.92 | 0.98 | -0.11 [-0.31, +0.00] |
| gain | 20 | constraint_cost | +0.01 | +0.02 | 0.49 | 0.46 | – |
| baseline | 20 | ser | +0.86 | +0.69 | 0.96 | 0.78 | +0.17 [-0.19, +0.67] |
| baseline | 20 | planted_share | +0.90 | +0.89 | 1.00 | 1.00 | +0.00 [-0.12, +0.17] |
| baseline | 20 | constraint_cost | +0.53 | +0.69 | 0.76 | 0.82 | – |
