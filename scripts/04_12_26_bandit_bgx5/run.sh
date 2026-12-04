#!/bin/bash
# Hyperparameter search: 1 conditions (gamma 1 x batch 1 x lr 1 x bgx 1)
# x 8 variants x 5 seeds = 40 networks, all in one pool of
# workers. Written by scripts/make_search.py from scripts/04_12_26_bandit_bgx5/search.json (edit that and rerun make_search.py
# rather than editing the configs). Then summarise: success rate, trials to the plateau and
# test measures per condition, and heatmaps over each pair of settings.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/04_12_26_bandit_bgx5/run.sh
# Resumable: run the same command again and finished networks are skipped.

set -eo pipefail
mkdir -p results/01_12_26_bandit_reversal
KEEP_AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -i" || echo "")
$KEEP_AWAKE python scripts/train.py --config scripts/04_12_26_bandit_bgx5/configs/*.json 2>&1 | tee -a results/01_12_26_bandit_reversal/train.log
python scripts/summarise_search.py --search scripts/04_12_26_bandit_bgx5/search.json
python scripts/plot_search.py --results results/01_12_26_bandit_reversal
