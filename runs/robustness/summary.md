# Robustness report

## Random equal-norm edits (flip rate; counterfactual flip rate for comparison)

| group | n | white @PGD size | in-band @PGD size | white @diffusion size | in-band @diffusion size | white @3× | in-band @3× | max over classifiers (in-band @3×) | counterfactual diffusion / PGD |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 1 | 0.000 | 0.001 | 0.001 | 0.001 | 0.013 | 0.006 | 0.006 | 1.00 / 1.00 |
| E2 | 60 | 0.002 | 0.002 | 0.004 | 0.004 | 0.017 | 0.017 | 0.039 | 0.97 / 1.00 |
| E3b | 20 | 0.004 | 0.004 | 0.007 | 0.006 | 0.024 | 0.024 | 0.044 | 1.00 / 1.00 |

## Probe battery with mismatched strengths: AUROC ρ 0.9 vs 0.5 of probe / control

| planted | amplitude | baseline | high-freq. | raw amplitude | Spearman amplitude/control |
|---|---|---|---|---|---|
| baseline | 0.40 | 1.00 | 0.40 | 0.48 | +0.39 |
| device | 0.76 | 0.64 | 0.48 | 0.40 | +0.45 |
| gain | 1.00 | 0.12 | 0.60 | 1.00 | +0.94 |
| hf | 0.00 | 0.04 | 1.00 | 0.72 | -0.25 |

## E3b, all seeds (ResNet1D)

### runs/e3b_device (device)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.84 (p=0.000) | 0.92 | 0.066 / 0.078 / 0.100 / 0.190 |
| SER PGD | +0.56 (p=0.010) | 0.56 | 0.173 / 0.173 / 0.178 / 0.227 |
| device shift diffusion | +0.89 (p=0.000) | 0.96 | -0.060 / 0.048 / 0.140 / 0.895 |
| device shift PGD | +0.91 (p=0.000) | 1.00 | -0.015 / 0.010 / 0.031 / 0.155 |
| probe gain / control | +0.56 (p=0.010) | 0.76 | 1.946 / 2.628 / 2.646 / 2.898 |
| probe baseline / control | +0.69 (p=0.001) | 0.64 | 1.780 / 1.867 / 1.962 / 3.356 |
| probe hf / control | -0.12 (p=0.622) | 0.44 | 0.950 / 0.942 / 0.900 / 0.839 |

n = 20 classifiers; reliance gap by ρ: 0.05 / 0.17 / 0.38 / 0.75

## Second architecture (Inception1D)

### runs/arch2/sweep_baseline (baseline)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.92 (p=0.000) | 1.00 | 0.037 / 0.042 / 0.048 / 0.217 |
| SER PGD | +0.86 (p=0.000) | 1.00 | 0.057 / 0.063 / 0.069 / 0.152 |
| planted share diffusion | +0.96 (p=0.000) | 1.00 | 0.019 / 0.023 / 0.031 / 0.185 |
| planted share PGD | +0.92 (p=0.000) | 1.00 | 0.011 / 0.012 / 0.018 / 0.076 |
| probe gain / control | +0.07 (p=0.828) | 0.44 | 3.460 / 3.546 / 3.351 / 3.559 |
| probe baseline / control | +0.97 (p=0.000) | 1.00 | 0.737 / 1.237 / 4.457 / 17.451 |
| probe hf / control | +0.89 (p=0.000) | 0.89 | 0.727 / 0.807 / 0.874 / 1.166 |

n = 12 classifiers; reliance gap by ρ: 0.00 / 0.15 / 0.45 / 1.00

### runs/arch2/sweep_hf (hf)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.85 (p=0.000) | 1.00 | 0.101 / 0.113 / 0.166 / 0.486 |
| SER PGD | +0.94 (p=0.000) | 1.00 | 0.083 / 0.099 / 0.146 / 0.476 |
| planted share diffusion | +0.89 (p=0.000) | 1.00 | 0.076 / 0.087 / 0.136 / 0.438 |
| planted share PGD | +0.91 (p=0.000) | 1.00 | 0.068 / 0.079 / 0.116 / 0.403 |
| probe gain / control | -0.95 (p=0.000) | 0.00 | 4.611 / 1.592 / 0.628 / 0.395 |
| probe baseline / control | -0.48 (p=0.118) | 0.00 | 2.087 / 0.745 / 0.449 / 0.905 |
| probe hf / control | +0.96 (p=0.000) | 1.00 | 0.611 / 1.214 / 1.334 / 2.493 |

n = 12 classifiers; reliance gap by ρ: 0.00 / 0.14 / 0.45 / 1.00

### runs/arch2/sweep_gain (gain)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.53 (p=0.075) | 0.44 | 0.042 / 0.040 / 0.041 / 0.062 |
| SER PGD | +0.52 (p=0.080) | 0.56 | 0.073 / 0.073 / 0.082 / 0.103 |
| planted share diffusion | +0.87 (p=0.000) | 1.00 | 0.003 / 0.003 / 0.004 / 0.018 |
| planted share PGD | +0.94 (p=0.000) | 1.00 | 0.000 / 0.000 / 0.001 / 0.006 |
| probe gain / control | +0.40 (p=0.199) | 0.44 | 1.652 / 1.284 / 1.704 / 2.171 |
| probe baseline / control | -0.41 (p=0.191) | 0.33 | 1.150 / 0.838 / 0.750 / 0.568 |
| probe hf / control | +0.62 (p=0.031) | 1.00 | 0.925 / 0.985 / 0.999 / 0.979 |

n = 12 classifiers; reliance gap by ρ: -0.01 / 0.13 / 0.40 / 0.96

### runs/arch2/e3b_device (device)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.85 (p=0.000) | 1.00 | 0.063 / 0.067 / 0.180 / 0.295 |
| SER PGD | +0.86 (p=0.000) | 1.00 | 0.105 / 0.108 / 0.175 / 0.239 |
| device shift diffusion | +0.91 (p=0.000) | 1.00 | 0.031 / 0.144 / 0.634 / 1.013 |
| device shift PGD | +0.89 (p=0.000) | 1.00 | 0.011 / 0.049 / 0.209 / 0.364 |
| probe gain / control | +0.55 (p=0.012) | 0.96 | 2.235 / 3.074 / 3.720 / 3.431 |
| probe baseline / control | +0.54 (p=0.014) | 1.00 | 1.636 / 2.722 / 2.946 / 2.818 |
| probe hf / control | -0.08 (p=0.743) | 0.60 | 0.945 / 0.904 / 0.969 / 0.966 |

n = 20 classifiers; reliance gap by ρ: 0.04 / 0.14 / 0.48 / 0.83

## Second dataset (CinC 2021, AF)

### runs/cinc/sweep_baseline (baseline)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.72 (p=0.008) | 0.78 | 0.055 / 0.052 / 0.063 / 0.670 |
| SER PGD | +0.54 (p=0.071) | 0.44 | 0.114 / 0.119 / 0.115 / 0.479 |
| planted share diffusion | +0.78 (p=0.003) | 0.89 | 0.016 / 0.013 / 0.025 / 0.635 |
| planted share PGD | +0.81 (p=0.001) | 0.78 | 0.004 / 0.003 / 0.005 / 0.304 |
| probe gain / control | +0.31 (p=0.331) | 0.22 | 1.337 / 0.764 / 0.997 / 3.035 |
| probe baseline / control | +0.86 (p=0.000) | 1.00 | 0.431 / 0.557 / 1.235 / 39.250 |
| probe hf / control | +0.49 (p=0.106) | 0.33 | 0.598 / 0.581 / 0.548 / 0.821 |

n = 12 classifiers; reliance gap by ρ: 0.00 / 0.03 / 0.17 / 1.00

### runs/cinc/sweep_hf (hf)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.90 (p=0.000) | 1.00 | 0.180 / 0.202 / 0.290 / 0.527 |
| SER PGD | +0.97 (p=0.000) | 1.00 | 0.078 / 0.104 / 0.247 / 0.773 |
| planted share diffusion | +0.92 (p=0.000) | 1.00 | 0.153 / 0.176 / 0.265 / 0.503 |
| planted share PGD | +0.97 (p=0.000) | 1.00 | 0.075 / 0.100 / 0.241 / 0.769 |
| probe gain / control | +0.25 (p=0.430) | 0.00 | 1.317 / 1.099 / 0.817 / 2.656 |
| probe baseline / control | +0.58 (p=0.048) | 1.00 | 0.800 / 0.873 / 1.469 / 1.477 |
| probe hf / control | +0.97 (p=0.000) | 1.00 | 0.345 / 0.673 / 2.390 / 31.355 |

n = 12 classifiers; reliance gap by ρ: 0.00 / 0.02 / 0.17 / 1.00

### runs/cinc/sweep_gain (gain)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.80 (p=0.002) | 1.00 | 0.052 / 0.049 / 0.058 / 0.084 |
| SER PGD | +0.62 (p=0.033) | 1.00 | 0.117 / 0.138 / 0.151 / 0.165 |
| planted share diffusion | +0.25 (p=0.430) | 0.00 | 0.004 / 0.002 / 0.002 / 0.011 |
| planted share PGD | +0.75 (p=0.005) | 1.00 | 0.000 / 0.000 / 0.000 / 0.003 |
| probe gain / control | +0.85 (p=0.001) | 1.00 | 0.593 / 0.635 / 1.160 / 2.633 |
| probe baseline / control | +0.37 (p=0.236) | 0.56 | 0.566 / 0.635 / 0.697 / 0.775 |
| probe hf / control | +0.31 (p=0.331) | 0.89 | 0.592 / 0.638 / 0.718 / 0.654 |

n = 12 classifiers; reliance gap by ρ: -0.01 / 0.01 / 0.05 / 0.57

### runs/cinc/e3b_site (device)

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.62 (p=0.003) | 0.88 | 0.073 / 0.073 / 0.082 / 0.101 |
| SER PGD | +0.29 (p=0.222) | 0.60 | 0.178 / 0.170 / 0.196 / 0.203 |
| device shift diffusion | +0.90 (p=0.000) | 1.00 | 0.083 / 0.696 / 4.396 / 10.087 |
| device shift PGD | +0.90 (p=0.000) | 0.92 | 0.363 / 0.505 / 2.544 / 6.764 |
| probe gain / control | -0.33 (p=0.158) | 0.56 | 1.731 / 1.267 / 1.817 / 1.032 |
| probe baseline / control | +0.41 (p=0.076) | 0.80 | 1.515 / 1.202 / 2.491 / 2.026 |
| probe hf / control | -0.07 (p=0.767) | 0.60 | 0.934 / 0.919 / 0.980 / 0.836 |

n = 20 classifiers; reliance gap by ρ: 0.03 / 0.05 / 0.14 / 0.27

## Second diffusion prior: E1 audit, prior 1 vs prior 2

| quantity | prior 1 | prior 2 |
|---|---|---|
| free: flip rate | 1.000 | 1.000 |
| free: median edit | 0.067 | 0.068 |
| free: SER | 0.041 | 0.042 |
| free: beat-locked | 0.591 | 0.593 |
| phys: flip rate | 1.000 | 1.000 |
| phys: median edit | 0.066 | 0.066 |
| phys: SER | 0.000 | 0.000 |
| phys: beat-locked | 0.595 | 0.597 |

## Second diffusion prior: E3b re-audited

| score | Spearman with gap | AUROC ρ 0.9 vs 0.5 | mean by ρ (0.5 / 0.7 / 0.9 / 1.0) |
|---|---|---|---|
| SER diffusion | +0.84 (p=0.000) | 0.92 | 0.066 / 0.077 / 0.100 / 0.191 |
| SER PGD | +0.56 (p=0.010) | 0.56 | 0.173 / 0.173 / 0.178 / 0.227 |
| device shift diffusion | +0.86 (p=0.000) | 0.88 | -0.058 / 0.044 / 0.128 / 0.880 |
| device shift PGD | +0.91 (p=0.000) | 1.00 | -0.015 / 0.009 / 0.031 / 0.155 |

n = 20 classifiers; reliance gap by ρ: 0.05 / 0.17 / 0.38 / 0.75

Same classifiers, prior 1 vs prior 2: Spearman of diffusion device shift = +1.00 (n = 20)

