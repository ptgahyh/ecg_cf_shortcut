#!/usr/bin/env bash
# Experiment E3: does the audit statistic predict the AUROC drop on an unseen acquisition source?
# NOTE: first-week helper script. The maintained entry point is `python run.py <step>` (see README.md).
# usage: scripts/run_lso.sh configs/ptbxl_clean.yaml "0 1 2 3"     (source ids from scripts/list_sources.py)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?config}; SOURCES=${2:?source ids, e.g. "0 1 2"}
ROOT=runs/lso
mkdir -p $ROOT
# one diffusion prior trained on the sources that are never held out is NOT assumed; we retrain per hold-out
# for cleanliness (the prior must not see the held-out source). Reduce diffusion.steps for a cheaper run.
for k in $SOURCES; do
  D=$ROOT/src$k; mkdir -p $D
  OV="data.holdout_source=$k classifier.out=$D/clf.pt diffusion.out=$D/diff.pt audit.out=$D/audit"
  python -m ecgcf.cli train-clf  --config "$CFG" --set $OV
  python -m ecgcf.cli train-diff --config "$CFG" --set $OV
  python -m ecgcf.cli audit      --config "$CFG" --set $OV
done
python scripts/collect_lso.py $ROOT
