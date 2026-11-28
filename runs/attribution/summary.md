# Attribution baseline vs counterfactual audits

Spearman with the reliance gap (AUROC ρ 0.9 vs 0.5 in brackets); same classifiers, same audited ECGs.
Counterfactual columns are read from each folder's sweep_rows.csv.

## PTB-XL ResNet1D — hf (runs/sweep_hf, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.95 (1.00) | +0.90 (1.00) | +0.93 (1.00) | +0.94 (1.00) | +0.94 (1.00) |
| planted share | +0.95 (1.00) | +0.95 (1.00) | +0.94 (1.00) | +0.94 (1.00) | +0.95 (1.00) |
| beat-locked share | -0.93 (0.00) | -0.86 (0.08) | -0.92 (0.00) | – | – |

reliance gap by ρ: 0.00 / 0.14 / 0.52 / 1.00; IG completeness error (median): 0.013

## PTB-XL ResNet1D — baseline (runs/ptbxl_planted_sweep, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.61 (0.56) | +0.42 (0.48) | +0.59 (0.48) | +0.86 (0.92) | +0.69 (0.56) |
| planted share | +0.88 (1.00) | +0.76 (0.92) | +0.83 (1.00) | +0.90 (1.00) | +0.89 (1.00) |
| beat-locked share | -0.72 (0.28) | -0.59 (0.44) | -0.63 (0.36) | – | – |

reliance gap by ρ: 0.01 / 0.19 / 0.61 / 1.00; IG completeness error (median): 0.015

## PTB-XL ResNet1D — gain (runs/sweep_gain, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.04 (0.56) | -0.06 (0.48) | -0.02 (0.48) | +0.68 (0.60) | +0.09 (0.56) |
| planted share | +0.95 (1.00) | -0.06 (0.36) | +0.61 (0.72) | +0.78 (0.84) | +0.89 (0.96) |
| beat-locked share | -0.79 (0.08) | -0.82 (0.12) | -0.72 (0.28) | – | – |

reliance gap by ρ: -0.01 / 0.17 / 0.48 / 0.97; IG completeness error (median): 0.017

## PTB-XL ResNet1D — device (runs/e3b_device, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.53 (0.56) | +0.14 (0.36) | +0.18 (0.52) | +0.84 (0.92) | +0.56 (0.56) |
| device/site alignment | +0.92 (1.00) | +0.36 (0.64) | +0.80 (0.84) | +0.89 (0.96) | +0.91 (1.00) |
| beat-locked share | -0.12 (0.52) | -0.26 (0.40) | -0.22 (0.48) | – | – |

reliance gap by ρ: 0.05 / 0.17 / 0.38 / 0.75; IG completeness error (median): 0.036

## PTB-XL Inception1D — hf (runs/arch2/sweep_hf, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.90 (1.00) | +0.52 (0.44) | +0.52 (0.44) | +0.85 (1.00) | +0.94 (1.00) |
| planted share | +0.91 (1.00) | +0.45 (0.33) | +0.45 (0.33) | +0.89 (1.00) | +0.91 (1.00) |
| beat-locked share | -0.78 (0.11) | -0.69 (0.22) | -0.66 (0.44) | – | – |

reliance gap by ρ: 0.00 / 0.14 / 0.45 / 1.00; IG completeness error (median): 0.007

## PTB-XL Inception1D — baseline (runs/arch2/sweep_baseline, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.86 (1.00) | +0.62 (0.67) | +0.81 (1.00) | +0.92 (1.00) | +0.86 (1.00) |
| planted share | +0.92 (1.00) | +0.71 (0.78) | +0.85 (1.00) | +0.96 (1.00) | +0.92 (1.00) |
| beat-locked share | -0.60 (0.44) | -0.70 (0.22) | -0.74 (0.33) | – | – |

reliance gap by ρ: 0.00 / 0.15 / 0.45 / 1.00; IG completeness error (median): 0.008

## PTB-XL Inception1D — gain (runs/arch2/sweep_gain, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.34 (0.44) | -0.15 (0.22) | -0.13 (0.22) | +0.53 (0.44) | +0.52 (0.56) |
| planted share | +0.97 (1.00) | +0.50 (0.56) | +0.60 (0.78) | +0.87 (1.00) | +0.94 (1.00) |
| beat-locked share | -0.85 (0.00) | -0.69 (0.11) | -0.69 (0.22) | – | – |

reliance gap by ρ: -0.01 / 0.13 / 0.40 / 0.96; IG completeness error (median): 0.010

## PTB-XL Inception1D — device (runs/arch2/e3b_device, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.86 (1.00) | -0.26 (0.40) | -0.41 (0.40) | +0.85 (1.00) | +0.86 (1.00) |
| device/site alignment | +0.93 (1.00) | +0.84 (1.00) | +0.76 (1.00) | +0.91 (1.00) | +0.89 (1.00) |
| beat-locked share | -0.82 (0.00) | -0.82 (0.04) | -0.70 (0.20) | – | – |

reliance gap by ρ: 0.04 / 0.14 / 0.48 / 0.83; IG completeness error (median): 0.011

## CinC ResNet1D — hf (runs/cinc/sweep_hf, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.98 (1.00) | +0.85 (1.00) | +0.93 (1.00) | +0.90 (1.00) | +0.97 (1.00) |
| planted share | +0.98 (1.00) | +0.89 (1.00) | +0.90 (1.00) | +0.92 (1.00) | +0.97 (1.00) |
| beat-locked share | +0.38 (0.89) | +0.27 (0.89) | -0.11 (1.00) | – | – |

reliance gap by ρ: 0.00 / 0.02 / 0.17 / 1.00; IG completeness error (median): 0.014

## CinC ResNet1D — baseline (runs/cinc/sweep_baseline, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.55 (0.44) | +0.59 (0.56) | +0.68 (0.67) | +0.72 (0.78) | +0.54 (0.44) |
| planted share | +0.79 (0.89) | +0.61 (0.67) | +0.77 (0.78) | +0.78 (0.89) | +0.81 (0.78) |
| beat-locked share | +0.83 (1.00) | +0.63 (0.56) | +0.83 (1.00) | – | – |

reliance gap by ρ: 0.00 / 0.03 / 0.17 / 1.00; IG completeness error (median): 0.030

## CinC ResNet1D — gain (runs/cinc/sweep_gain, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.57 (1.00) | +0.48 (0.78) | +0.55 (1.00) | +0.80 (1.00) | +0.62 (1.00) |
| planted share | +0.92 (1.00) | +0.68 (0.89) | +0.71 (0.89) | +0.25 (0.00) | +0.75 (1.00) |
| beat-locked share | +0.73 (0.89) | +0.86 (1.00) | +0.93 (1.00) | – | – |

reliance gap by ρ: -0.01 / 0.01 / 0.05 / 0.57; IG completeness error (median): 0.035

## CinC ResNet1D — site (runs/cinc/e3b_site, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.29 (0.60) | +0.18 (0.60) | +0.18 (0.56) | +0.62 (0.88) | +0.29 (0.60) |
| device/site alignment | +0.96 (1.00) | +0.90 (0.96) | +0.85 (0.88) | +0.90 (1.00) | +0.90 (0.92) |
| beat-locked share | +0.51 (0.80) | +0.58 (0.84) | +0.86 (0.96) | – | – |

reliance gap by ρ: 0.03 / 0.05 / 0.14 / 0.27; IG completeness error (median): 0.015

