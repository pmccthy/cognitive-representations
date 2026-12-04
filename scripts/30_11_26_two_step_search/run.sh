#!/bin/bash
# Hyperparameter search: 54 conditions (gamma 3 x batch 3 x lr 3 x bgx 2)
# x 2 variants x 5 seeds = 540 networks, all in one pool of
# workers. Written by scripts/make_search.py from scripts/30_11_26_two_step_search/search.json (edit that and rerun make_search.py
# rather than editing the configs). Then summarise: success rate, trials to the plateau and
# test measures per condition, and heatmaps over each pair of settings.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/30_11_26_two_step_search/run.sh
# Resumable: run the same command again and finished networks are skipped.

set -eo pipefail
mkdir -p results/30_11_26_two_step_search
KEEP_AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -i" || echo "")
$KEEP_AWAKE python scripts/train.py --config scripts/30_11_26_two_step_search/configs/*.json 2>&1 | tee -a results/30_11_26_two_step_search/train.log
python scripts/summarise_search.py --search scripts/30_11_26_two_step_search/search.json
python scripts/plot_search.py --results results/30_11_26_two_step_search
