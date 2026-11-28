#!/bin/bash
# Train the variants and strategy baselines in config.json (this folder) on the two-step task with
# 8 episodes per update instead of 1 (otherwise the same as 24_11_26_two_step_bp_long), for 5,000
# updates, testing every 250 updates, then plot.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/25_11_26_two_step_bp_batch8/run.sh
# which is the same as: bash scripts/run_job.sh scripts/25_11_26_two_step_bp_batch8
# (trains with every config*.json in this folder, then plots; see scripts/run_job.sh).

bash scripts/run_job.sh "$(dirname "$0")"
