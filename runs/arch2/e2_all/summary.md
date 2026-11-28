# E2 — planted shortcuts, all kinds

Spearman correlation between the audit metric and the true reliance gap (AUROC: separating rho >= 0.9 from the lowest rho). Primary metrics: SER (label-free) and planted share.

| kind | n | metric | diffusion ρ | PGD ρ | diffusion AUROC | PGD AUROC | G1: diffusion − PGD (95% CI) |
|---|---|---|---|---|---|---|---|
| hf | 12 | ser | +0.85 | +0.94 | 1.00 | 1.00 | -0.08 [-0.39, +0.10] |
| hf | 12 | planted_share | +0.89 | +0.91 | 1.00 | 1.00 | -0.02 [-0.15, +0.06] |
| hf | 12 | constraint_cost | +0.52 | +0.90 | 0.67 | 1.00 | – |
| gain | 12 | ser | +0.53 | +0.52 | 0.72 | 0.78 | +0.01 [-0.38, +0.38] |
| gain | 12 | planted_share | +0.87 | +0.94 | 1.00 | 1.00 | -0.07 [-0.41, +0.17] |
| gain | 12 | constraint_cost | +0.14 | +0.30 | 0.44 | 0.67 | – |
| baseline | 12 | ser | +0.92 | +0.86 | 1.00 | 1.00 | +0.06 [-0.06, +0.24] |
| baseline | 12 | planted_share | +0.96 | +0.92 | 1.00 | 1.00 | +0.04 [-0.11, +0.32] |
| baseline | 12 | constraint_cost | +0.60 | +0.77 | 0.67 | 0.89 | – |
