#!/bin/bash
# Queue: the rest of search round 2 (scripts/04_12_26_search_round2) with the 2AFC first, then the
# two-step (the bandit part is done). Replaces the end of scripts/04_12_26_queue_after_batch1_long.sh,
# which was stopped on 7 Dec at about 12:30, 34 min into the two-step part, to put the 2AFC first.
# About 28 h for the 2AFC, then about 9 h for the two-step.
#
# Run from the repo root, in the background:
#     nohup bash scripts/07_12_26_queue_round2_2afc_first.sh > results/07_12_26_queue_round2_2afc_first.log 2>&1 &
# Resumable: every step skips finished networks, so rerun the same command after an interruption.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cogtasks

echo "$(date '+%F %T') starting search round 2, 2AFC"
bash scripts/04_12_26_search_round2/2afc/run.sh || echo "$(date '+%F %T') 2AFC search stopped early; rerun to resume"

echo "$(date '+%F %T') starting search round 2, two-step"
bash scripts/04_12_26_search_round2/two_step/run.sh || echo "$(date '+%F %T') two-step search stopped early; rerun to resume"

echo "$(date '+%F %T') queue finished"
