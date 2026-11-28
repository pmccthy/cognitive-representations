#!/bin/bash
# Train the variants and baselines on the TwoAFC reversal task at four reward probabilities, with
# the same network and training settings as the two-step job 24_11_26_two_step_bp_long (batch
# size 1, paper learning rates, 10,000 updates, tests every 250 updates), then plot each.
# One config per reward probability in this folder; results in results/25_11_26_2afc_bp_long/.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/25_11_26_2afc_bp_long/run.sh
# which is the same as: bash scripts/run_job.sh scripts/25_11_26_2afc_bp_long
# (trains with every config*.json in this folder, then plots; see scripts/run_job.sh).

bash scripts/run_job.sh "$(dirname "$0")"
