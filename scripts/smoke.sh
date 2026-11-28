#!/usr/bin/env bash
# Dry run of the whole pipeline on tiny synthetic data (~2 min on CPU). No downloads needed.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest tests -q
python -m ecgcf.cli synth --out data/processed/synthetic.npz --n 700
python -m ecgcf.cli all --config configs/smoke.yaml
echo "OK -> runs/smoke/audit (examples.png, budget_curves.png, results.json)"
