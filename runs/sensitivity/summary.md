# Sensitivity analyses (exploratory)

192 classifiers. Spearman with the reliance gap G; all classifiers / without the rho = 1 classifiers.

| sweep | SER, diffusion | SER, PGD | BR | AP | BR / sigma_z | AP / sigma_z | BR, flip rate | AP, flip rate | sigma_z |
|---|---|---|---|---|---|---|---|---|---|
| CinC ResNet1D, baseline | +0.72 / +0.33 | +0.54 / -0.08 | +0.96 / +0.92 | +0.76 / +0.42 | +0.99 | +0.79 | +0.82 | +0.36 | +0.76 |
| CinC ResNet1D, gain | +0.80 / +0.57 | +0.62 / +0.85 | +0.59 / +0.15 | +0.90 / +0.82 | +0.66 | +0.94 | +0.38 | +0.81 | +0.23 |
| CinC ResNet1D, hf | +0.90 / +0.80 | +0.97 / +0.93 | +0.94 / +0.90 | +0.85 / +0.70 | +0.94 | +0.87 | +0.87 | +0.77 | +0.52 |
| CinC ResNet1D, site | +0.62 / +0.47 | +0.29 / +0.29 | +0.52 / +0.12 | +0.21 / -0.03 | +0.58 | -0.43 | +0.07 | -0.45 | +0.34 |
| PTB-XL Inception1D, baseline | +0.92 / +0.82 | +0.86 / +0.68 | +0.95 / +0.90 | +0.67 / +0.23 | +0.96 | +0.51 | +0.89 | +0.22 | +0.84 |
| PTB-XL Inception1D, device | +0.85 / +0.72 | +0.86 / +0.74 | +0.90 / +0.77 | +0.27 / -0.20 | +0.96 | -0.00 | +0.93 | -0.24 | +0.42 |
| PTB-XL Inception1D, gain | +0.53 / -0.10 | +0.52 / +0.07 | +0.38 / -0.47 | +0.93 / +0.85 | -0.66 | +0.98 | -0.46 | +0.96 | +0.69 |
| PTB-XL Inception1D, hf | +0.85 / +0.65 | +0.94 / +0.85 | +0.94 / +0.85 | +0.54 / -0.10 | +0.95 | +0.44 | +0.96 | +0.69 | +0.68 |
| PTB-XL ResNet1D, baseline | +0.86 / +0.69 | +0.69 / +0.26 | +0.96 / +0.92 | +0.82 / +0.58 | +0.97 | +0.68 | +0.97 | +0.77 | +0.84 |
| PTB-XL ResNet1D, device | +0.84 / +0.65 | +0.56 / +0.20 | +0.81 / +0.55 | +0.18 / -0.17 | +0.93 | +0.08 | +0.87 | +0.18 | -0.09 |
| PTB-XL ResNet1D, gain | +0.68 / +0.25 | +0.09 / +0.19 | +0.63 / +0.16 | +0.93 / +0.86 | -0.02 | +0.95 | -0.12 | +0.97 | +0.73 |
| PTB-XL ResNet1D, hf | +0.94 / +0.90 | +0.94 / +0.89 | +0.94 / +0.92 | +0.90 / +0.80 | +0.96 | +0.72 | +0.97 | +0.80 | +0.81 |
| **mean** | +0.79 / +0.56 | +0.66 / +0.49 | +0.79 / +0.56 | +0.66 / +0.40 | +0.68 | +0.55 | +0.60 | +0.49 | +0.56 |

## Two-probe rule (band restriction OR amplitude)

Reliant: G >= 0.25; weak: rho > 0.5 and G < 0.25; clean: rho = 0.5.

| probes | references | reliant | weak | clean | clean, source sweeps |
|---|---|---|---|---|---|
| raw | same setting | 72/80 (90%) | 25/64 (39%) | 5/48 (10%) | 4/15 (27%) |
| raw | other settings | 69/80 (86%) | 25/64 (39%) | 3/48 (6%) | 3/15 (20%) |
| divided by sigma_z | same setting | 77/80 (96%) | 33/64 (52%) | 5/48 (10%) | 0/15 (0%) |
| divided by sigma_z | other settings | 77/80 (96%) | 29/64 (45%) | 4/48 (8%) | 1/15 (7%) |
| flip rate | same setting | 76/80 (95%) | 22/64 (34%) | 4/48 (8%) | 2/15 (13%) |
| flip rate | other settings | 71/80 (89%) | 20/64 (31%) | 3/48 (6%) | 1/15 (7%) |

## Share flagged by cut-off on G (rho > 0.5, same-setting references)

| G >= | n | raw | divided by sigma_z |
|---|---|---|---|
| 0.10 | 126 | 75% | 82% |
| 0.15 | 107 | 81% | 88% |
| 0.20 | 89 | 87% | 93% |
| 0.25 | 80 | 90% | 96% |

## References from the same sweep only

| read-out | reliant flagged | clean flagged |
|---|---|---|
| SER, diffusion | 84% | 25% |
| BR | 88% | 25% |
