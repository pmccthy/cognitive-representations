#!/bin/bash
# Search round 2: the same three variants on every task and setting, PFC (no obs pred) (pfc_rl),
# PFC (pfc_nextobs_rl) and PFC-BG (pfc_nextobs_bg_obs_rl), 5 seeds each, learning rate 0.001,
# 0.003, 0.01, 0.02, 0.03 x BG learning rate 1 or 5 x the PFC's x three gammas; batch size 1, except
# on the 2AFC (1, 4, 16). Written into the round-1 results folders: networks already trained with
# the same settings are skipped, so only the gaps are trained.
#   bandit    28 settings (gamma 0, 0.5, 0.9), 420 networks; gamma 0 and 0.9 at lr 0.01, ratio 1
#             are the main job's gamma0/ and gamma09/ folders, and gamma 0, lr 0.01, ratio 5 is
#             scripts/04_12_26_bandit_bgx5 (run that first and its 15 are skipped here)
#   two-step  30 settings (gamma 0.5, 0.9, 0.97), 450 networks, 180 already trained
#   2AFC      90 settings (gamma 0, 0.5, 0.9), 1,350 networks, 270 already trained
# About 1,755 networks to train; the 2AFC is most of the time. Each search is summarised and
# plotted at the end (plot_search.py --where training.batch_size=1 keeps round 1's batch 4 and 16
# two-step runs out of the plots).
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/04_12_26_search_round2/run_all.sh
# Resumable: run it again and finished networks are skipped.

bash scripts/04_12_26_search_round2/bandit/run.sh || echo "bandit search stopped early; rerun to resume"
bash scripts/04_12_26_search_round2/two_step/run.sh || echo "two-step search stopped early; rerun to resume"
bash scripts/04_12_26_search_round2/2afc/run.sh || echo "2AFC search stopped early; rerun to resume"
