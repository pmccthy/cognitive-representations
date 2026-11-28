#!/bin/bash
# Train the core variants and the PFC-BG model (pfc_nextobs_bg_obs_rl_bp_win30) on the two-step
# task, 30 seeds each, all with the PFC-BG settings of scripts/27_11_26_two_step_pfcbg/
# config_64x16.json (64 GRU units, 16 BG units, 30-step history, prediction through a masked
# step with squared error, no gradient clipping, lr 0.01 / 0.05, 100-trial episodes, one per
# update), but for 2,000 updates instead of 500, since the variants trained by RL alone learned
# more slowly in earlier jobs (tests every 50 updates show where each one is at 500). Each network
# is also tested with greedy actions. Then plot.
# The same models on the TwoAFC task: scripts/27_11_26_2afc_64x16_variants.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/27_11_26_two_step_64x16_variants/run.sh
# which is the same as: bash scripts/run_job.sh scripts/27_11_26_two_step_64x16_variants

bash scripts/run_job.sh "$(dirname "$0")"
