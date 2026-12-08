#!/bin/bash
# Queue: wait for the 2AFC batch-1 long job (scripts/04_12_26_2afc_batch1_long) to finish, then run
# the bandit BG x5 job (about 1 h) and then search round 2 (about 1.5-2 days), in that order
# (both write results/01_12_26_bandit_reversal/gamma0_batch1_lr0.01_bgx5, so not at once).
#
# Run from the repo root, in the background:
#     nohup bash scripts/04_12_26_queue_after_batch1_long.sh <pid of the batch-1 long job> \
#         > results/04_12_26_queue_after_batch1_long.log 2>&1 &
# Without a pid it waits until no train.py process for the batch-1 long job is running.
# Resumable: every step skips finished networks, so rerun it (without a pid) after an interruption.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cogtasks

echo "$(date '+%F %T') waiting for the 2AFC batch-1 long job"
if [ -n "$1" ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 300; done
else
    while pgrep -f "04_12_26_2afc_batch1_long" >/dev/null; do sleep 300; done
fi

echo "$(date '+%F %T') starting the bandit BG x5 job"
bash scripts/04_12_26_bandit_bgx5/run.sh || echo "$(date '+%F %T') bandit BG x5 job stopped early; rerun to resume"

echo "$(date '+%F %T') starting search round 2"
bash scripts/04_12_26_search_round2/run_all.sh

echo "$(date '+%F %T') queue finished"
