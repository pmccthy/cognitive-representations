#!/bin/bash
# Fixing the TwoAFC job (27_11_26_2afc_64x16_variants), with the same networks as the two-step
# jobs (64 GRU units, 16 BG units, 30-step history, masked-step prediction with squared error).
# Two things went wrong there:
#   1. BG ReLU units died (lr_bg 0.05, no clipping): here every condition uses lr_bg 0.01 (the
#      PFC's rate) and gradient clipping at 1.0 - "stable". two_step_stable checks that this also
#      stops the two-step collapse (27_11_26_two_step_64x16_variants) and doesn't hurt learning.
#   2. Even with live units, little was learned: crossed here, all with one episode per update
#      (as in the paper and the two-step jobs), are
#        gamma 0.9 | 0 (TwoAFC reward is immediate, so gamma 0.9 only adds later trials'
#                       rewards to each choice's return), and
#        2,000 | 16,000 updates (_long: 8x the experience; tests every 400 updates).
# Four variants that span the architectures (RL only, prediction without BG, the PFC-BG model,
# end-to-end BG), 15 seeds each, task as in 27_11_26_2afc_64x16_variants. The _long conditions
# take about 3 hours each, the rest about 2 hours together; they run in this order:
# 2afc_stable, 2afc_stable_gamma0, 2afc_stable_gamma0_long, 2afc_stable_long, two_step_stable. Then
# plot each condition, and compare each variant across conditions (and with the original runs)
# in results/29_11_26_2afc_fix/compare_<task>_<variant>.png/.csv.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/29_11_26_2afc_fix/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
OUT=results/29_11_26_2afc_fix
for V in pfc_rl pfc_nextobs_rl pfc_nextobs_bg_obs_rl pfc_bg_obs_e2e_rl; do
    python scripts/compare_jobs.py --agent $V --out $OUT/compare_2afc_$V \
        --results results/27_11_26_2afc_64x16_variants $OUT/2afc_stable $OUT/2afc_stable_gamma0 \
                  $OUT/2afc_stable_long $OUT/2afc_stable_gamma0_long \
        --labels original stable "stable, gamma 0" "stable, 16k updates" "stable, gamma 0, 16k updates"
    python scripts/compare_jobs.py --agent $V --out $OUT/compare_two_step_$V \
        --results results/27_11_26_two_step_64x16_variants $OUT/two_step_stable \
        --labels original stable
done
