# Mitigation by a uniform 0.5-40.0 Hz band-pass (configs/ptbxl_confound.yaml)

Recorder / site classifier, test AUROC: original 0.997, retrained on band-passed ECGs 0.893.

## Reliance gap (mean over seeds)

| arm | rho 0.5 | rho 0.7 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|
| original | +0.049 | +0.169 | +0.377 | +0.753 |
| band-pass at test time | +0.071 | +0.124 | +0.205 | +0.373 |
| retrained on band-passed ECGs | +0.048 | +0.133 | +0.241 | +0.334 |

## Target AUROC on the conflicting test set (mean over seeds)

| arm | rho 0.5 | rho 0.7 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|
| original | 0.842 | 0.767 | 0.591 | 0.233 |
| band-pass at test time | 0.831 | 0.798 | 0.734 | 0.556 |
| retrained on band-passed ECGs | 0.848 | 0.797 | 0.706 | 0.614 |

## Paired change of the gap against the original classifiers (same rho and seed)

95% CI: 4,000 bootstrap samples of the classifiers, not stratified by rho.

| arm | mean change | 95% CI | classifiers with a smaller gap | Spearman of new gap with original gap |
|---|---|---|---|---|
| band-pass at test time | -0.144 | [-0.211; -0.079] | 15 / 20 | +0.95 |
| retrained on band-passed ECGs | -0.148 | [-0.223; -0.079] | 16 / 20 | +0.95 |
