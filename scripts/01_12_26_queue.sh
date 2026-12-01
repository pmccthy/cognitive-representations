#!/bin/bash
# Run the 01/12/26 jobs one after another. Each is
# resumable: if this stops, run it again and finished networks are skipped. Rough times on the
# Mac (13 workers):
#   1. two-step reference, continue pfc_bg_obs_rl and pfc_readout_rl to 8,000 updates   ~2 h
#   2. 2AFC no-wrong-reward, continue all networks to 8,000 updates (batch 1, batch 8)  ~9 h
#   3. reversal bandit, 8 variants x 15 seeds, gamma 0 and 0.9                          ~3.5 h
#   4. 2AFC hyperparameter search (54 conditions x 2 variants x 5 seeds)                ~8-9 h
#   5. two-step hyperparameter search (54 conditions x 2 variants x 5 seeds)            ~7 h
# About 30 h in all. To run only some, run their own run.sh files instead.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/01_12_26_queue.sh

set -e
bash scripts/01_12_26_two_step_reference_extend/run.sh
bash scripts/01_12_26_2afc_nowrong_extend/run.sh
bash scripts/01_12_26_bandit_reversal/run.sh
bash scripts/30_11_26_2afc_search/run.sh
bash scripts/30_11_26_two_step_search/run.sh
