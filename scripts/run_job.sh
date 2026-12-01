#!/bin/bash
# Run a training job: for every config*.json in a job folder, in name order, train with
# scripts/train.py and then plot with scripts/plot.py (which picks the plotting script for the
# config's task). Every job, on any task, is a folder in scripts/ holding one or more configs.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/run_job.sh scripts/25_11_26_2afc_bp_long
#     bash scripts/run_job.sh scripts/25_11_26_2afc_bp_long/config_p08.json   # just one config
# Each config's log goes to its results folder (its `out`), next to its config, provenance and results.
#
# Resumable: if it's interrupted, run the same command again and finished agents are skipped.
# On a Mac, caffeinate stops it sleeping while training runs (keep it plugged in).

set -eo pipefail  # stop at the first error, including one in train.py piped into tee

if [ -d "$1" ]; then CONFIGS=("$1"/config*.json); else CONFIGS=("$@"); fi
KEEP_AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -i" || echo "")

for CONFIG in "${CONFIGS[@]}"; do
    OUT=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['out'])" "$CONFIG")
    mkdir -p "$OUT"
    echo "=== $CONFIG -> $OUT"
    $KEEP_AWAKE python scripts/train.py --config "$CONFIG" 2>&1 | tee -a "$OUT/train.log"
    python scripts/plot.py --results "$OUT"
done
