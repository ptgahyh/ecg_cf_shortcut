#!/usr/bin/env bash
# Experiment E2: planted-shortcut recovery sweep (ground truth known).
# NOTE: first-week helper script. The maintained entry point is `python run.py <step>` (see README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/processed/ptbxl_100.npz ] || { echo "run scripts/run_ptbxl_clean.sh first (builds the cache)"; exit 1; }
python -m ecgcf.cli sweep --config configs/ptbxl_planted.yaml
# other shortcut kinds:  --set shortcut.kind=gain shortcut.strength=1.0 sweep.out=runs/sweep_gain   (strengths of the paper: see run.py)
