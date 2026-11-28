# Attribution baseline vs counterfactual audits

Spearman with the reliance gap (AUROC ρ 0.9 vs 0.5 in brackets); same classifiers, same audited ECGs.
Counterfactual columns are read from each folder's sweep_rows.csv.

## PTB-XL HuBERT-ECG — hf (runs/foundation/sweep_hf, n = 12 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.66 (0.78) | +0.58 (0.44) | +0.62 (0.56) | +0.66 (0.78) | +0.70 (0.89) |
| planted share | +0.66 (0.78) | +0.25 (0.44) | +0.62 (0.56) | +0.60 (0.67) | +0.70 (0.89) |
| beat-locked share | -0.77 (0.22) | -0.76 (0.33) | -0.55 (0.78) | – | – |

reliance gap by ρ: 0.02 / 0.22 / 0.61 / 1.00; IG completeness error (median): 0.174

## PTB-XL HuBERT-ECG — device (runs/foundation/e3b_device, n = 20 classifiers)

| read-out | saliency | ig | shap | diffusion CF | PGD CF |
|---|---|---|---|---|---|
| SER (label-free) | +0.84 (1.00) | +0.14 (0.40) | +0.22 (0.48) | +0.89 (1.00) | +0.86 (1.00) |
| device/site alignment | +0.93 (1.00) | +0.46 (0.84) | +0.62 (0.56) | +0.95 (1.00) | +0.91 (1.00) |
| beat-locked share | -0.63 (0.24) | -0.58 (0.32) | -0.76 (0.24) | – | – |

reliance gap by ρ: 0.05 / 0.17 / 0.46 / 0.88; IG completeness error (median): 0.168

