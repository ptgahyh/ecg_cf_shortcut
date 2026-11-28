# E2 — planted shortcuts, all kinds

Spearman correlation between the audit metric and the true reliance gap (AUROC: separating rho >= 0.9 from the lowest rho). Primary metrics: SER (label-free) and planted share.

| kind | n | metric | diffusion ρ | PGD ρ | diffusion AUROC | PGD AUROC | G1: diffusion − PGD (95% CI) |
|---|---|---|---|---|---|---|---|
| hf | 12 | ser | +0.90 | +0.97 | 1.00 | 1.00 | -0.08 [-0.36, +0.09] |
| hf | 12 | planted_share | +0.92 | +0.97 | 1.00 | 1.00 | -0.06 [-0.30, +0.11] |
| hf | 12 | constraint_cost | +0.64 | +0.94 | 0.83 | 1.00 | – |
| gain | 12 | ser | +0.80 | +0.62 | 1.00 | 0.89 | +0.15 [-0.60, +0.91] |
| gain | 12 | planted_share | +0.25 | +0.75 | 0.50 | 1.00 | -0.48 [-1.17, -0.02] |
| gain | 12 | constraint_cost | +0.26 | +0.47 | 0.56 | 0.89 | – |
| baseline | 12 | ser | +0.72 | +0.54 | 0.89 | 0.72 | +0.19 [-0.41, +0.82] |
| baseline | 12 | planted_share | +0.78 | +0.81 | 0.94 | 0.89 | -0.04 [-0.44, +0.32] |
| baseline | 12 | constraint_cost | +0.52 | +0.72 | 0.78 | 0.78 | – |
