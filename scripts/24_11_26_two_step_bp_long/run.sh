#!/bin/bash
# Train the variants and strategy baselines in config.json (this folder) on the two-step task for
# 10,000 updates, testing every 250 updates to find where each one's performance saturates,
# then plot.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/24_11_26_two_step_bp_long/run.sh
# which is the same as: bash scripts/run_job.sh scripts/24_11_26_two_step_bp_long
# (trains with every config*.json in this folder, then plots; see scripts/run_job.sh).

bash scripts/run_job.sh "$(dirname "$0")"
