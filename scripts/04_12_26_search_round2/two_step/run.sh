#!/bin/bash
# Hyperparameter search: 30 conditions (gamma 3 x batch 1 x lr 5 x bgx 2)
# x 3 variants x 5 seeds = 450 networks, all in one pool of
# workers. Written by scripts/make_search.py from scripts/04_12_26_search_round2/two_step/search.json (edit that and rerun make_search.py
# rather than editing the configs). Then summarise: success rate, trials to the plateau and
# test measures per condition, and heatmaps over each pair of settings.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/04_12_26_search_round2/two_step/run.sh
# Resumable: run the same command again and finished networks are skipped.

set -eo pipefail
mkdir -p results/30_11_26_two_step_search
KEEP_AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -i" || echo "")
$KEEP_AWAKE python scripts/train.py --config scripts/04_12_26_search_round2/two_step/configs/*.json 2>&1 | tee -a results/30_11_26_two_step_search/train.log
python scripts/summarise_search.py --search scripts/04_12_26_search_round2/two_step/search.json
python scripts/plot_search.py --results results/30_11_26_two_step_search
