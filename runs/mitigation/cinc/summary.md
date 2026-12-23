# Mitigation by a uniform 0.5-40.0 Hz band-pass (configs/cinc_confound.yaml)

Recorder / site classifier, test AUROC: original 0.997, retrained on band-passed ECGs 0.959.

## Reliance gap (mean over seeds)

| arm | rho 0.5 | rho 0.7 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|
| original | +0.025 | +0.049 | +0.137 | +0.267 |
| band-pass at test time | +0.025 | +0.047 | +0.117 | +0.220 |
| retrained on band-passed ECGs | +0.020 | +0.059 | +0.099 | +0.247 |

## Target AUROC on the conflicting test set (mean over seeds)

| arm | rho 0.5 | rho 0.7 | rho 0.9 | rho 1.0 |
|---|---|---|---|---|
| original | 0.952 | 0.931 | 0.856 | 0.727 |
| band-pass at test time | 0.953 | 0.934 | 0.875 | 0.774 |
| retrained on band-passed ECGs | 0.954 | 0.929 | 0.891 | 0.746 |

## Paired change of the gap against the original classifiers (same rho and seed)

95% CI: 4,000 bootstrap samples of the classifiers, not stratified by rho.

| arm | mean change | 95% CI | classifiers with a smaller gap | Spearman of new gap with original gap |
|---|---|---|---|---|
| band-pass at test time | -0.018 | [-0.028; -0.009] | 18 / 20 | +0.99 |
| retrained on band-passed ECGs | -0.013 | [-0.029; +0.002] | 11 / 20 | +0.93 |
