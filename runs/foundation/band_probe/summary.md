# Band-restriction probe vs. the reliance gap

Spearman with the reliance gap (AUROC rho 0.9 vs 0.5). Label-free read-outs on the audited ECGs.

| sweep | n | band restriction |dz| | high-pass 0.5 Hz |dz| | low-pass 40 Hz |dz| | band restriction, flip rate | amplitude x2 / x0.5 |dz| | SER, diffusion CF | SER, PGD CF |
|---|---|---|---|---|---|---|---|---|
| PTB-XL HuBERT-ECG, device | 20 | +0.94 (1.00) | +0.91 (1.00) | +0.13 (0.32) | +0.93 (1.00) | +0.40 (0.40) | +0.89 (1.00) | +0.86 (1.00) |
| PTB-XL HuBERT-ECG, hf | 12 | +0.94 (1.00) | -0.65 (0.22) | +0.94 (1.00) | +0.97 (1.00) | -0.61 (0.00) | +0.66 (0.78) | +0.70 (0.89) |
| **mean / worst** | | **+0.94 / +0.94** | **+0.13 / -0.65** | **+0.54 / +0.13** | **+0.95 / +0.93** | **-0.10 / -0.61** | **+0.77 / +0.66** | **+0.78 / +0.70** |

## Direction of the shift under band restriction (mean signed dz by rho)

| sweep | rho 0.5 | rho 0.7 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|
| PTB-XL HuBERT-ECG, device | -0.01 | +0.34 | +1.35 | +4.32 |
| PTB-XL HuBERT-ECG, hf | +0.29 | -0.51 | -1.90 | -8.92 |
