# Single-model decisions from reference thresholds

192 classifiers. Reliant: G ≥ 0.25 (n = 80); weak: ρ > 0.5, G < 0.25 (n = 64); clean: ρ = 0.5 (n = 48).
Threshold = the largest value among the clean reference classifiers (tested classifier left out).

## Reference: clean models of the SAME dataset × architecture

| read-out | needs | reliant flagged | weak flagged | clean flagged (false positive) |
|---|---|---|---|---|
| SER, diffusion CF | nothing | 54% (n=80) | 16% (n=64) | 6% (n=48) |
| SER, PGD CF | nothing | 59% (n=80) | 14% (n=64) | 6% (n=48) |
| Band-restriction probe | nothing | 75% (n=80) | 39% (n=64) | 6% (n=48) |
| Amplitude probe | nothing | 49% (n=80) | 3% (n=64) | 6% (n=48) |
| SER, saliency | nothing | 52% (n=80) | 11% (n=64) | 6% (n=48) |
| SER, Integrated Gradients | nothing | 28% (n=80) | 9% (n=64) | 6% (n=48) |
| SER, GradientSHAP | nothing | 35% (n=80) | 8% (n=64) | 6% (n=48) |
| Band OR amplitude probe | nothing | 90% (n=80) | 39% (n=64) | 10% (n=48) |
| Band OR amplitude probe OR diffusion SER | nothing | 90% (n=80) | 41% (n=64) | 15% (n=48) |

## Reference: clean models of the OTHER settings (transferred threshold)

| read-out | needs | reliant flagged | weak flagged | clean flagged (false positive) |
|---|---|---|---|---|
| SER, diffusion CF | nothing | 41% (n=80) | 11% (n=64) | 2% (n=48) |
| SER, PGD CF | nothing | 36% (n=80) | 8% (n=64) | 4% (n=48) |
| Band-restriction probe | nothing | 72% (n=80) | 38% (n=64) | 2% (n=48) |
| Amplitude probe | nothing | 51% (n=80) | 6% (n=64) | 6% (n=48) |
| SER, saliency | nothing | 32% (n=80) | 6% (n=64) | 4% (n=48) |
| SER, Integrated Gradients | nothing | 21% (n=80) | 9% (n=64) | 2% (n=48) |
| SER, GradientSHAP | nothing | 31% (n=80) | 8% (n=64) | 4% (n=48) |
| Band OR amplitude probe | nothing | 86% (n=80) | 39% (n=64) | 6% (n=48) |
| Band OR amplitude probe OR diffusion SER | nothing | 86% (n=80) | 41% (n=64) | 8% (n=48) |

## No reference: signed device shift > 0 (source shortcuts only)

| read-out | reliant flagged | weak flagged | clean flagged |
|---|---|---|---|
| Device shift, diffusion CF > 0 | 96% (n=23) | 91% (n=22) | 47% (n=15) |
| Device shift, PGD CF > 0 | 100% (n=23) | 95% (n=22) | 53% (n=15) |

## Same-pipeline reference, by shortcut type: reliant flagged / clean flagged

| read-out | out-of-band | amplitude | source |
|---|---|---|---|
| SER, diffusion CF | 79% / 14% | 0% / 0% | 57% / 0% |
| Band-restriction probe | 100% / 5% | 11% / 0% | 87% / 13% |
| Amplitude probe | 61% / 0% | 74% / 0% | 9% / 20% |
| Band OR amplitude probe | 100% / 5% | 74% / 0% | 87% / 27% |
| Band OR amplitude probe OR diffusion SER | 100% / 14% | 74% / 0% | 87% / 27% |
| SER, PGD CF | 74% / 0% | 5% / 0% | 78% / 20% |
| SER, saliency | 63% / 0% | 5% / 0% | 74% / 20% |
| SER, Integrated Gradients | 53% / 5% | 0% / 0% | 9% / 13% |

## Median read-out of clean (ρ = 0.5) classifiers per setting

| setting | SER, diffusion CF | SER, PGD CF | Band-restriction probe | Amplitude probe | SER, saliency | SER, Integrated Gradients | SER, GradientSHAP |
|---|---|---|---|---|---|---|---|
| CinC ResNet1D | 0.070 | 0.124 | 0.275 | 1.037 | 0.120 | 0.168 | 0.157 |
| PTB-XL Inception1D | 0.058 | 0.083 | 0.384 | 1.464 | 0.088 | 0.133 | 0.134 |
| PTB-XL ResNet1D | 0.049 | 0.131 | 0.307 | 1.197 | 0.129 | 0.173 | 0.168 |
