#!/bin/bash
# Which settings make the PFC-BG model (pfc_nextobs_bg_obs_rl_bp_win30, 16 x 10 units) learn
# reliably? scripts/27_11_26_two_step_pfcbg (28/30 seeds learned) differs from the earlier
# 24_11_26_two_step_bp_long (6/27 learned and kept it) in three settings, crossed here,
# 30 seeds each, everything else as in 27_11_26_two_step_pfcbg/config_16x10.json (500 updates):
#     predict_via  core (action through a masked GRU step) | readout (action at the readout)
#     obs_loss     mse (squared error on probabilities)    | ce (cross-entropy)
#     clip_grad    noclip (none)                           | clip (gradient norm 1.0)
# core_mse_noclip is the paper's setting (repeats 27_11_26_two_step_pfcbg/16x10); readout_ce_clip
# is the earlier jobs'. Each network is also tested with greedy actions (greedy_test). Then plot
# each, and compare the eight in results/27_11_26_two_step_pfcbg_ablation/comparison.png/.csv.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/27_11_26_two_step_pfcbg_ablation/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
OUT=results/27_11_26_two_step_pfcbg_ablation
python scripts/compare_jobs.py --out $OUT/comparison --results \
    $OUT/core_mse_noclip $OUT/core_mse_clip $OUT/core_ce_noclip $OUT/core_ce_clip \
    $OUT/readout_mse_noclip $OUT/readout_mse_clip $OUT/readout_ce_noclip $OUT/readout_ce_clip
