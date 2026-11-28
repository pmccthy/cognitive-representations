#!/bin/bash
# Train the variants and strategy baselines in config.json (this folder) on the two-step task,
# then plot.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/24_11_26_two_step_bp/run.sh
# which is the same as: bash scripts/run_job.sh scripts/24_11_26_two_step_bp
# (trains with every config*.json in this folder, then plots; see scripts/run_job.sh).

bash scripts/run_job.sh "$(dirname "$0")"
