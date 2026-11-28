#!/usr/bin/env bash
# Experiment E1: real-data audit on PTB-XL, no planted shortcut.
# NOTE: first-week helper script. The maintained entry point is `python run.py <step>` (see README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
PTBXL_ROOT=${1:?usage: run_ptbxl_clean.sh /path/to/folder/with/ptbxl_database.csv}
[ -f data/processed/ptbxl_100.npz ] || python -m ecgcf.cli prepare-ptbxl --root "$PTBXL_ROOT" --out data/processed/ptbxl_100.npz
python -m ecgcf.cli train-clf  --config configs/ptbxl_clean.yaml
python -m ecgcf.cli train-diff --config configs/ptbxl_clean.yaml
python -m ecgcf.cli audit      --config configs/ptbxl_clean.yaml
# other target labels:  --set audit.target=3 audit.out=runs/ptbxl_clean/audit_CD
