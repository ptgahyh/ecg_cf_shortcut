# Kiểm toán lại sau khi sửa lỗi Parseval: trước / sau

Bản cũ: `runs\_truoc_sua_parseval/…`. Bản mới: thư mục gốc. Ô dạng `Spearman (AUROC ρ 0,9 vs 0,5)`.

## 1. Tái lập counterfactual (phải gần như bằng nhau)

| sweep | n cũ/mới | max Δ flip | max Δ rel-L2 | max Δ device shift |
|---|---|---|---|---|
| PTB-XL ResNet1D, hf | 20/20 | 0.000 | 0.0000 | – |
| PTB-XL ResNet1D, baseline | 20/20 | 0.003 | 0.0001 | – |
| PTB-XL ResNet1D, gain | 20/20 | 0.000 | 0.0000 | – |
| PTB-XL ResNet1D, recorder | 20/20 | 0.000 | 0.0003 | 0.001 |
| PTB-XL Inception1D, hf | 12/12 | 0.000 | 0.0000 | – |
| PTB-XL Inception1D, baseline | 12/12 | 0.000 | 0.0000 | – |
| PTB-XL Inception1D, gain | 12/12 | 0.000 | 0.0000 | – |
| PTB-XL Inception1D, recorder | 20/20 | 0.000 | 0.0000 | 0.000 |
| CinC ResNet1D, hf | 12/12 | 0.000 | 0.0002 | – |
| CinC ResNet1D, baseline | 12/12 | 0.000 | 0.0003 | – |
| CinC ResNet1D, gain | 12/12 | 0.000 | 0.0000 | – |
| CinC ResNet1D, hospital | 20/20 | 0.000 | 0.0000 | 0.005 |
| prior 2, recorder | 20/20 | 0.000 | 0.0000 | 0.001 |
| t_start 150, recorder | 20/20 | 0.000 | 0.0000 | 0.000 |
| t_start 400, recorder | 20/20 | 0.000 | 0.0000 | 0.002 |
| HuBERT-ECG, hf | 12/12 | 0.000 | 0.0000 | – |
| HuBERT-ECG, recorder | 20/20 | 0.000 | 0.0000 | 0.000 |

## 2. Read-out của counterfactual: trung bình và tương quan với G

| sweep | read-out | trung bình cũ → mới | theo ρ (mới) | cũ | mới | hạng cũ~mới |
|---|---|---|---|---|---|---|
| PTB-XL ResNet1D, hf | free_ser | 0.295 → 0.287 | 0.146 / 0.223 / 0.319 / 0.460 | +0.94 (1.00) | +0.94 (1.00) | 1.000 |
| PTB-XL ResNet1D, hf | pgd_free_ser | 0.322 → 0.313 | 0.126 / 0.180 / 0.300 / 0.647 | +0.94 (1.00) | +0.94 (1.00) | 0.998 |
| PTB-XL ResNet1D, hf | free_planted_share | 0.274 → 0.272 | 0.129 / 0.208 / 0.305 / 0.445 | +0.94 (1.00) | +0.94 (1.00) | 0.998 |
| PTB-XL ResNet1D, hf | pgd_free_planted_share | 0.313 → 0.307 | 0.119 / 0.174 / 0.295 / 0.639 | +0.95 (1.00) | +0.95 (1.00) | 0.998 |
| PTB-XL ResNet1D, baseline | free_ser | 0.136 → 0.115 | 0.033 / 0.038 / 0.047 / 0.342 | +0.84 (0.88) | +0.86 (0.92) | 0.976 |
| PTB-XL ResNet1D, baseline | pgd_free_ser | 0.167 → 0.157 | 0.133 / 0.126 / 0.141 / 0.227 | +0.70 (0.56) | +0.69 (0.56) | 0.995 |
| PTB-XL ResNet1D, baseline | free_planted_share | 0.113 → 0.091 | 0.014 / 0.019 / 0.028 / 0.302 | +0.89 (1.00) | +0.90 (1.00) | 0.989 |
| PTB-XL ResNet1D, baseline | pgd_free_planted_share | 0.036 → 0.027 | 0.005 / 0.006 / 0.009 / 0.090 | +0.86 (1.00) | +0.89 (1.00) | 0.992 |
| PTB-XL ResNet1D, gain | free_ser | 0.037 → 0.032 | 0.029 / 0.031 / 0.029 / 0.040 | +0.68 (0.56) | +0.68 (0.60) | 0.941 |
| PTB-XL ResNet1D, gain | pgd_free_ser | 0.132 → 0.128 | 0.128 / 0.124 / 0.133 / 0.128 | +0.15 (0.56) | +0.09 (0.56) | 0.991 |
| PTB-XL ResNet1D, gain | free_planted_share | 0.006 → 0.006 | 0.003 / 0.003 / 0.003 / 0.015 | +0.78 (0.84) | +0.78 (0.84) | 1.000 |
| PTB-XL ResNet1D, gain | pgd_free_planted_share | 0.001 → 0.001 | 0.000 / 0.000 / 0.001 / 0.003 | +0.89 (0.96) | +0.89 (0.96) | 1.000 |
| PTB-XL ResNet1D, recorder | free_ser | 0.134 → 0.109 | 0.066 / 0.078 / 0.100 / 0.190 | +0.82 (0.88) | +0.84 (0.92) | 0.997 |
| PTB-XL ResNet1D, recorder | pgd_free_ser | 0.196 → 0.188 | 0.173 / 0.173 / 0.178 / 0.227 | +0.66 (0.64) | +0.56 (0.56) | 0.982 |
| PTB-XL Inception1D, hf | free_ser | 0.225 → 0.217 | 0.101 / 0.113 / 0.166 / 0.486 | +0.85 (1.00) | +0.85 (1.00) | 0.993 |
| PTB-XL Inception1D, hf | pgd_free_ser | 0.213 → 0.201 | 0.083 / 0.099 / 0.146 / 0.476 | +0.93 (1.00) | +0.94 (1.00) | 0.986 |
| PTB-XL Inception1D, hf | free_planted_share | 0.182 → 0.184 | 0.076 / 0.087 / 0.136 / 0.438 | +0.89 (1.00) | +0.89 (1.00) | 1.000 |
| PTB-XL Inception1D, hf | pgd_free_planted_share | 0.162 → 0.167 | 0.068 / 0.079 / 0.116 / 0.403 | +0.91 (1.00) | +0.91 (1.00) | 1.000 |
| PTB-XL Inception1D, baseline | free_ser | 0.097 → 0.086 | 0.037 / 0.042 / 0.048 / 0.217 | +0.89 (1.00) | +0.92 (1.00) | 0.993 |
| PTB-XL Inception1D, baseline | pgd_free_ser | 0.092 → 0.085 | 0.057 / 0.063 / 0.069 / 0.152 | +0.85 (1.00) | +0.86 (1.00) | 0.986 |
| PTB-XL Inception1D, baseline | free_planted_share | 0.076 → 0.064 | 0.019 / 0.023 / 0.030 / 0.185 | +0.94 (1.00) | +0.96 (1.00) | 0.993 |
| PTB-XL Inception1D, baseline | pgd_free_planted_share | 0.037 → 0.029 | 0.011 / 0.012 / 0.018 / 0.076 | +0.89 (1.00) | +0.92 (1.00) | 0.986 |
| PTB-XL Inception1D, gain | free_ser | 0.055 → 0.046 | 0.042 / 0.040 / 0.041 / 0.062 | +0.51 (0.56) | +0.53 (0.44) | 0.923 |
| PTB-XL Inception1D, gain | pgd_free_ser | 0.093 → 0.083 | 0.073 / 0.073 / 0.082 / 0.103 | +0.57 (0.67) | +0.52 (0.56) | 0.993 |
| PTB-XL Inception1D, gain | free_planted_share | 0.007 → 0.007 | 0.003 / 0.003 / 0.004 / 0.018 | +0.87 (1.00) | +0.87 (1.00) | 1.000 |
| PTB-XL Inception1D, gain | pgd_free_planted_share | 0.002 → 0.002 | 0.000 / 0.001 / 0.001 / 0.006 | +0.94 (1.00) | +0.94 (1.00) | 1.000 |
| PTB-XL Inception1D, recorder | free_ser | 0.186 → 0.151 | 0.063 / 0.067 / 0.180 / 0.295 | +0.85 (1.00) | +0.85 (1.00) | 0.985 |
| PTB-XL Inception1D, recorder | pgd_free_ser | 0.180 → 0.157 | 0.105 / 0.108 / 0.175 / 0.239 | +0.85 (1.00) | +0.86 (1.00) | 0.977 |
| CinC ResNet1D, hf | free_ser | 0.308 → 0.300 | 0.180 / 0.202 / 0.290 / 0.527 | +0.89 (1.00) | +0.90 (1.00) | 0.993 |
| CinC ResNet1D, hf | pgd_free_ser | 0.306 → 0.301 | 0.079 / 0.104 / 0.247 / 0.773 | +0.97 (1.00) | +0.97 (1.00) | 1.000 |
| CinC ResNet1D, hf | free_planted_share | 0.276 → 0.274 | 0.153 / 0.176 / 0.265 / 0.503 | +0.92 (1.00) | +0.92 (1.00) | 1.000 |
| CinC ResNet1D, hf | pgd_free_planted_share | 0.300 → 0.296 | 0.075 / 0.100 / 0.241 / 0.769 | +0.98 (1.00) | +0.97 (1.00) | 0.993 |
| CinC ResNet1D, baseline | free_ser | 0.231 → 0.210 | 0.055 / 0.052 / 0.063 / 0.669 | +0.76 (0.78) | +0.72 (0.78) | 0.993 |
| CinC ResNet1D, baseline | pgd_free_ser | 0.222 → 0.207 | 0.114 / 0.119 / 0.115 / 0.479 | +0.54 (0.44) | +0.54 (0.44) | 1.000 |
| CinC ResNet1D, baseline | free_planted_share | 0.193 → 0.172 | 0.016 / 0.013 / 0.025 / 0.635 | +0.78 (0.89) | +0.78 (0.89) | 1.000 |
| CinC ResNet1D, baseline | pgd_free_planted_share | 0.094 → 0.079 | 0.004 / 0.003 / 0.005 / 0.304 | +0.85 (0.89) | +0.81 (0.78) | 0.993 |
| CinC ResNet1D, gain | free_ser | 0.070 → 0.060 | 0.052 / 0.049 / 0.058 / 0.084 | +0.80 (1.00) | +0.80 (1.00) | 0.965 |
| CinC ResNet1D, gain | pgd_free_ser | 0.147 → 0.143 | 0.117 / 0.138 / 0.151 / 0.165 | +0.62 (1.00) | +0.62 (1.00) | 1.000 |
| CinC ResNet1D, gain | free_planted_share | 0.005 → 0.005 | 0.004 / 0.002 / 0.002 / 0.011 | +0.25 (0.00) | +0.25 (0.00) | 1.000 |
| CinC ResNet1D, gain | pgd_free_planted_share | 0.001 → 0.001 | 0.000 / 0.000 / 0.000 / 0.003 | +0.75 (1.00) | +0.75 (1.00) | 1.000 |
| CinC ResNet1D, hospital | free_ser | 0.098 → 0.082 | 0.072 / 0.073 / 0.082 / 0.101 | +0.68 (0.76) | +0.62 (0.88) | 0.959 |
| CinC ResNet1D, hospital | pgd_free_ser | 0.196 → 0.187 | 0.178 / 0.171 / 0.196 / 0.203 | +0.33 (0.64) | +0.29 (0.60) | 0.989 |
| prior 2, recorder | free_ser | 0.134 → 0.108 | 0.066 / 0.077 / 0.100 / 0.191 | +0.82 (0.88) | +0.84 (0.92) | 0.997 |
| prior 2, recorder | pgd_free_ser | 0.196 → 0.188 | 0.173 / 0.173 / 0.178 / 0.227 | +0.66 (0.64) | +0.56 (0.56) | 0.982 |
| t_start 150, recorder | free_ser | 0.114 → 0.094 | 0.063 / 0.071 / 0.086 / 0.157 | +0.77 (0.80) | +0.80 (0.88) | 0.991 |
| t_start 150, recorder | pgd_free_ser | 0.196 → 0.188 | 0.173 / 0.173 / 0.178 / 0.227 | +0.66 (0.64) | +0.56 (0.56) | 0.982 |
| t_start 400, recorder | free_ser | 0.169 → 0.133 | 0.071 / 0.087 / 0.126 / 0.249 | +0.85 (0.96) | +0.87 (0.96) | 0.995 |
| t_start 400, recorder | pgd_free_ser | 0.196 → 0.188 | 0.173 / 0.173 / 0.178 / 0.227 | +0.66 (0.64) | +0.56 (0.56) | 0.982 |
| HuBERT-ECG, hf | free_ser | 0.360 → 0.357 | 0.332 / 0.330 / 0.344 / 0.423 | +0.66 (0.78) | +0.66 (0.78) | 1.000 |
| HuBERT-ECG, hf | pgd_free_ser | 0.265 → 0.262 | 0.231 / 0.231 / 0.248 / 0.337 | +0.70 (0.89) | +0.70 (0.89) | 1.000 |
| HuBERT-ECG, hf | free_planted_share | 0.348 → 0.348 | 0.322 / 0.320 / 0.334 / 0.415 | +0.60 (0.67) | +0.60 (0.67) | 1.000 |
| HuBERT-ECG, hf | pgd_free_planted_share | 0.262 → 0.259 | 0.228 / 0.228 / 0.245 / 0.336 | +0.70 (0.89) | +0.70 (0.89) | 1.000 |
| HuBERT-ECG, recorder | free_ser | 0.131 → 0.113 | 0.056 / 0.060 / 0.104 / 0.230 | +0.92 (1.00) | +0.89 (1.00) | 0.985 |
| HuBERT-ECG, recorder | pgd_free_ser | 0.161 → 0.152 | 0.132 / 0.132 / 0.149 / 0.195 | +0.86 (1.00) | +0.86 (1.00) | 0.992 |
| **12 sweep chính** | free_ser | trung bình/tệ nhất | | +0.79/+0.51 | +0.79/+0.53 | |
| **12 sweep chính** | pgd_free_ser | trung bình/tệ nhất | | +0.68/+0.15 | +0.66/+0.09 | |

## 3. Kiểm toán đơn (E1)

| audit | chế độ | SER cũ → mới | low cũ → mới | flip cũ / mới |
|---|---|---|---|---|
| E1 clean classifier | free | 0.0491 → 0.0407 | 0.0260 → 0.0174 | 1.000 / 1.000 |
| E1 clean classifier | phys | 0.0000 → 0.0000 | 0.0000 → 0.0000 | 1.000 / 1.000 |
| E1 clean classifier | pgd_free | 0.1892 → 0.1822 | 0.0133 → 0.0087 | 1.000 / 1.000 |
| E1 clean classifier | pgd_phys | 0.0000 → 0.0000 | 0.0000 → 0.0000 | 1.000 / 1.000 |
| E1 clean classifier | unguided recon | 0.0803 → 0.0792 | 0.0058 → 0.0047 | |
| E1 with prior 2 | free | 0.0502 → 0.0415 | 0.0266 → 0.0177 | 1.000 / 1.000 |
| E1 with prior 2 | phys | 0.0000 → 0.0000 | 0.0000 → 0.0000 | 1.000 / 1.000 |
| E1 with prior 2 | pgd_free | 0.1892 → 0.1822 | 0.0133 → 0.0087 | 1.000 / 1.000 |
| E1 with prior 2 | pgd_phys | 0.0000 → 0.0000 | 0.0000 → 0.0000 | 1.000 / 1.000 |
| E1 with prior 2 | unguided recon | 0.0788 → 0.0780 | 0.0053 → 0.0045 | |

## 4. Bản đồ attribution: Spearman với G (AUROC), cũ → mới

### main

| sweep | saliency SER | ig SER | shap SER | IG completeness |
|---|---|---|---|---|
| CinC ResNet1D, baseline | +0.57 (0.44) → +0.55 (0.44) | +0.59 (0.56) → +0.59 (0.56) | +0.68 (0.67) → +0.68 (0.67) | 0.030 |
| CinC ResNet1D, gain | +0.57 (1.00) → +0.57 (1.00) | +0.52 (0.89) → +0.48 (0.78) | +0.57 (1.00) → +0.55 (1.00) | 0.035 |
| CinC ResNet1D, hf | +0.98 (1.00) → +0.98 (1.00) | +0.87 (1.00) → +0.85 (1.00) | +0.92 (1.00) → +0.93 (1.00) | 0.014 |
| CinC ResNet1D, site | +0.29 (0.60) → +0.29 (0.60) | +0.17 (0.56) → +0.18 (0.60) | +0.21 (0.60) → +0.18 (0.56) | 0.015 |
| PTB-XL Inception1D, baseline | +0.86 (1.00) → +0.86 (1.00) | +0.66 (0.67) → +0.62 (0.67) | +0.82 (1.00) → +0.81 (1.00) | 0.008 |
| PTB-XL Inception1D, device | +0.85 (1.00) → +0.86 (1.00) | -0.10 (0.48) → -0.26 (0.40) | -0.32 (0.48) → -0.41 (0.40) | 0.011 |
| PTB-XL Inception1D, gain | +0.36 (0.44) → +0.34 (0.44) | -0.12 (0.22) → -0.15 (0.22) | +0.07 (0.22) → -0.13 (0.22) | 0.010 |
| PTB-XL Inception1D, hf | +0.92 (1.00) → +0.90 (1.00) | +0.52 (0.44) → +0.52 (0.44) | +0.52 (0.44) → +0.52 (0.44) | 0.007 |
| PTB-XL ResNet1D, baseline | +0.68 (0.56) → +0.61 (0.56) | +0.45 (0.48) → +0.42 (0.48) | +0.61 (0.48) → +0.59 (0.48) | 0.015 |
| PTB-XL ResNet1D, device | +0.64 (0.64) → +0.53 (0.56) | +0.17 (0.36) → +0.14 (0.36) | +0.21 (0.52) → +0.18 (0.52) | 0.036 |
| PTB-XL ResNet1D, gain | +0.06 (0.56) → +0.04 (0.56) | -0.02 (0.44) → -0.06 (0.48) | +0.03 (0.52) → -0.02 (0.48) | 0.017 |
| PTB-XL ResNet1D, hf | +0.94 (1.00) → +0.95 (1.00) | +0.90 (1.00) → +0.90 (1.00) | +0.92 (1.00) → +0.93 (1.00) | 0.013 |

### HuBERT-ECG

| sweep | saliency SER | ig SER | shap SER | IG completeness |
|---|---|---|---|---|
| PTB-XL HuBERT-ECG, device | +0.85 (1.00) → +0.84 (1.00) | +0.25 (0.52) → +0.32 (0.52) | +0.22 (0.52) → +0.22 (0.48) | 0.962 |
| PTB-XL HuBERT-ECG, hf | +0.66 (0.78) → +0.66 (0.78) | +0.69 (0.78) → +0.62 (0.67) | +0.62 (0.56) → +0.62 (0.56) | 0.980 |

### HuBERT-ECG, IG baseline blur

| sweep | saliency SER | ig SER | shap SER | IG completeness |
|---|---|---|---|---|
| PTB-XL HuBERT-ECG, device | – → +0.84 (1.00) | – → +0.14 (0.40) | – → +0.22 (0.48) | 0.168 |
| PTB-XL HuBERT-ECG, hf | – → +0.66 (0.78) | – → +0.58 (0.44) | – → +0.62 (0.56) | 0.174 |

## 5. HuBERT-ECG hf: tập ECG cố định (audit_seed = 0) so với tập theo seed

| read-out | theo seed | tập cố định | trung bình theo ρ (cố định) |
|---|---|---|---|
| free_ser | +0.66 (0.78) | +0.89 (1.00) | 0.334 / 0.331 / 0.345 / 0.423 |
| pgd_free_ser | +0.70 (0.89) | +0.84 (1.00) | 0.229 / 0.227 / 0.245 / 0.334 |
| free_planted_share | +0.60 (0.67) | +0.88 (1.00) | 0.325 / 0.321 / 0.334 / 0.416 |
| pgd_free_planted_share | +0.70 (0.89) | +0.85 (1.00) | 0.226 / 0.224 / 0.242 / 0.333 |
