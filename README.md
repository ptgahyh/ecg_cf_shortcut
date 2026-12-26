# ecg_cf_shortcut — a ground-truth benchmark for auditing shortcut learning in ECG classifiers

Code for *Ground-truth benchmark for auditing shortcut learning in ECG classifiers: counterfactuals,
probes and attribution maps*.

**Question.** Does an ECG classifier decide from physiology (QRS, ST, T) or from acquisition traces
(baseline wander, high-frequency noise, amplifier gain, recorder, hospital)? And which audit tools can tell?

**Design.** We train classifiers whose reliance on a shortcut is known (the *reliance gap*: AUROC on a test
set where the shortcut agrees with the label minus AUROC where it disagrees), then score how well each audit
method ranks that reliance.

| | |
|---|---|
| Shortcuts | planted artefacts with a known subspace (baseline 0.15–0.4 Hz, high-frequency 42–49 Hz, global gain ×2); a **real recorder / hospital shortcut** made by subsampling so that the label goes with one recorder (strength ρ ∈ {0.5, 0.7, 0.9, 1.0}) |
| Audit methods | diffusion counterfactuals (DDIM inversion + classifier guidance), PGD counterfactuals, fixed nuisance-invariance probes, saliency, Integrated Gradients, GradientSHAP |
| Read-outs | SER (label-free share of the edit outside 0.5–40 Hz or along gain), planted share, device shift, beat-locked share |
| Replication | 2 datasets (PTB-XL, target MI; PhysioNet/CinC 2021 Georgia + Chapman-Shaoxing, target AF) × 2 architectures (ResNet1D, Inception1D) × 2 diffusion priors; **192 audited classifiers**, plus 32 fine-tuned HuBERT-ECG models as a further test |

**Main findings**

1. Without prior knowledge of the shortcut, no audit method detected every type. Minimal counterfactual changes
   and label-free attribution scores largely missed the gain shortcut, which an amplitude probe detected (Spearman
   0.90–0.93); the probes detected the hospital shortcut only in part.
2. If the source is known, device shift and saliency aligned with a source classifier gave the highest
   correlations (0.89–0.96), but a positive device shift also appeared in about half of the clean classifiers.
3. Without labels, the shortcut edit ratio (SER) of diffusion counterfactuals ranked classifiers most robustly
   (mean Spearman over 12 sweeps 0.79, worst sweep 0.53 [95% CI 0.22, 0.68]; worst sweep for PGD 0.09).
   Diffusion − PGD +0.14 [0.03, 0.23] when resampling within ρ; the lower bound is 0.01 without
   stratification. Integrated Gradients and GradientSHAP each failed in five of the 12 sweeps; their maps put 70% and 63%
   of their energy within ±120 ms of the R peaks (saliency 34%).
4. A band-restriction probe (0.5–40 Hz) and the amplitude probe need only forward passes. Together they
   flagged 90% of reliant classifiers at 10% false positives, but 27% false positives on clean recorder/hospital
   classifiers. The band-restriction probe also worked for HuBERT-ECG, which does not respond to gain.
   Exploratory (added after the main results).
5. A 0.5–40 Hz band-pass removed about half of the recorder shortcut and little of the hospital shortcut.

Negative results are reported: the originally proposed Constraint Cost did not follow reliance; diffusion does
not beat PGD when the shortcut location is known; leave-one-recorder-out on PTB-XL changed macro-AUROC by at
most 1.5 points.

## Install

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt && pip install -e .
python -m pytest tests -q                                   # 29 tests, about 1 min on CPU
```

The HuBERT-ECG follow-up also needs `transformers`, `huggingface_hub` and `safetensors` (in requirements.txt,
or `pip install -e .[fm]`); its weights (CC BY-NC 4.0) are downloaded once from Hugging Face.

Requires Python ≥ 3.9 and PyTorch ≥ 2.0. All results were produced on one laptop RTX 4050 (6 GB).
On Windows, `python run.py setup` does all of the above and checks the GPU.

## Data

- **PTB-XL 1.0.3** (PhysioNet). Put the folder that contains `ptbxl_database.csv` anywhere, then
  `python run.py data --root <that folder>` → `data/processed/ptbxl_100.npz` (21,388 records, 12 × 1000, 100 Hz).
- **PhysioNet/CinC 2021**, Georgia and Chapman-Shaoxing subsets:
  `python scripts/prepare_cinc2021.py download --out <dir>` (~2.5 GB), then pass `--cinc-root <dir>` to `run.py d2`.

## Reproduce

Every step is resumable (finished parts are skipped; diffusion training resumes from its checkpoint).
`python run.py` without arguments shows a menu. Add `--quick` to any step for a few-minute smoke run
(written to `runs/quick/`).

| Step | Command | Time (RTX 4050) | Output |
|---|---|---|---|
| E1 clean PTB-XL audit + prior quality gate E0 | `python run.py e1` | 4–6 h | `runs/ptbxl_clean/` |
| E2 planted shortcuts, 3 kinds × 4 ρ × 5 seeds | `python run.py e2 --kind all` | ~11 h | `runs/ptbxl_planted_sweep`, `runs/sweep_hf`, `runs/sweep_gain`, `runs/e2_all` |
| E2b invariance probes | `python run.py probe` | minutes | `runs/e2b_invariance/` |
| E3 leave-one-recorder-out | `python run.py e3` | ~1 day | `runs/lso/` |
| E3b real recorder shortcut, 4 ρ × 5 seeds | `python run.py e3b` | ~45 min | `runs/e3b_device/` |
| Second architecture (Inception1D) | `python run.py arch2` | ~3 h | `runs/arch2/` |
| Random-edit and alternative-probe controls | `python run.py controls` | minutes | `runs/controls/` |
| Second dataset (CinC 2021, AF) | `python run.py d2 --cinc-root <dir>` | ~1 day | `runs/cinc/` |
| Second diffusion prior | `python run.py prior2` | 15–20 h | `runs/prior2/` |
| Attribution baselines (192 classifiers) | `python run.py attr` | 1–2 h | `runs/attribution/` |
| Pooled 12-configuration bootstrap; worst-sweep, probe and Holm statistics | `python run.py pooled` | ~2 min (CPU) | `runs/attribution/pooled_bootstrap_ser.md`, `runs/attribution/extra_stats.md` |
| t_start ablation (150, 400) on E3b | `python run.py ablation` | ~1.5 h | `runs/ablation/tstart_summary.md` |
| Band-restriction probe (label-free, no prior; exploratory) | `python run.py bandprobe` | 20–40 min | `runs/band_probe/summary.md` |
| Mitigation by a 0.5–40 Hz band-pass on E3b (test-time + retrained; follow-up) | `python run.py mitigate` | 30–60 min per dataset | `runs/mitigation/*/summary.md` |
| Single-model PASS / FAIL from clean reference classifiers; sensitivity analyses | `python run.py single` | seconds (CPU) | `runs/single_model/summary.md`, `runs/sensitivity/summary.md` |
| Foundation model HuBERT-ECG (pretrained Transformer): E3b + planted hf, all read-outs (follow-up) | `python run.py foundation` | 6–9 h | `runs/foundation/report.md` |
| HuBERT-ECG tables S17/S19 (4,000 bootstrap samples, within ρ and without strata) | `python scripts/foundation_report.py` and `python scripts/foundation_report.py --fm-attr runs/foundation/attribution_blur/attribution_rows.csv --name report_ig_blur` | ~1 min (CPU) | `runs/foundation/report*.md/json` |
| Extra checks: shuffling within ρ, duplicate CinC recordings, amplitude probe on the HYP output, prior that never saw the artefact (exploratory) | `python scripts/extra_checks.py shuffle` (also `duplicates`, `hyp`, `prior`, `report`) | ~1 min each; `prior` ~1 h (GPU) | `runs/extra_checks/` |
| Figures of the paper (every value is read from `runs/`) | `python scripts/paper_figures.py --out figures` | ~1 min (CPU) | `figures/fig1` … `figS3` (.png, .pdf) |
| Robustness tables | `python scripts/robustness_report.py` | seconds | `runs/robustness/summary.md` |
| All audits again from the saved classifiers and priors, then every report | `python run.py reaudit` | 15–20 h | the folders above, `runs/reaudit/` |

Every sweep folder contains `sweep_rows.csv` (one row per classifier: ρ, seed, reliance gap, every read-out)
and `sweep_summary.json`.

**Results in this repository.** `runs/` holds the per-classifier results behind every table and figure of the
manuscript: `sweep_rows.csv`, `sweep_summary.json`, `clf_rho*_s*.json` (training log and test AUROCs) and
`audit_rho*_s*/results.json` (all read-outs of one audit), plus the summary tables written by the report
scripts. Model weights (`*.pt`, about 6 GB), saved counterfactual examples (`*.npz`) and per-audit figures are
not included; they are available from the author on request. The datasets are not redistributed.

## Layout

```
run.py                     single entry point (menu, resumable steps)
configs/                   YAML configs (ptbxl_*, cinc_*, smoke*)
src/ecgcf/
  data/                    PTB-XL loader, cache format, synthetic ECGs for tests
  shortcuts/plant.py       planted artefacts (train / neutral / aligned / conflict modes)
  confound.py              real recorder/site shortcut by controlled subsampling (E3b)
  models/                  resnet1d.py, inception1d.py, hubert_ecg.py (classifiers), unet1d.py (diffusion prior)
  diffusion/               DDPM/DDIM + inversion, guided counterfactuals, physiological projection
  audit/                   decompose.py (read-outs), baselines.py (PGD), sweep_stats.py, metrics.py
  pipeline.py              training, audit, sweeps
scripts/                   attribution_baseline.py, invariance_probe.py, random_edit_control.py,
                           pooled_bootstrap.py, extra_stats.py, band_probe.py, mitigation.py,
                           single_model.py, sensitivity.py, extra_checks.py, foundation_report.py, ablation_report.py,
                           paper_figures.py, prepare_cinc2021.py, robustness_report.py, ...
tests/                     unit tests
runs/                      per-classifier results (json/csv/md) of every experiment; see above
```

The `*.bat` files and `scripts/run_*.sh` are first-week helpers kept for reference; use `run.py`.

## Notes on definitions

- SER = 1 − phys + gain · phys, with phys the share of the edit's energy in 0.5–40 Hz and gain its share
  along the unfiltered input (`decompose.delta_summary`).
- The recorder/site classifier used for device shift is a fixed ResNet1D reference for every audited
  architecture.
- The unguided reconstruction (`recon_*` in each `results.json`) is a diagnostic and is not subtracted from SER:
  it is constant within a sweep.

## Citation

To be added on publication.
