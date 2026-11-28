# Ablation: diffusion inversion depth t_start (E3b, PTB-XL, ResNet1D)

Same 20 classifiers (4 rho x 5 seeds) and 240 audit ECGs; only t_start changes (main analysis 250).
Cells: Spearman with the reliance gap (AUROC rho 0.9 vs 0.5); flip rate and edit size are means.

| read-out | t_start = 150 | t_start = 250 | t_start = 400 |
|---|---|---|---|
| device shift, diffusion | +0.88 (0.96) | +0.89 (0.96) | +0.93 (1.00) |
| SER, diffusion | +0.80 (0.88) | +0.84 (0.92) | +0.87 (0.96) |
| flip rate, diffusion | 0.947 | 0.999 | 1.000 |
| median rel-L2 of flipped, diffusion | 0.026 | 0.038 | 0.056 |
| device shift, PGD (sanity: independent of t_start) | +0.91 (1.00) | +0.91 (1.00) | +0.91 (1.00) |
