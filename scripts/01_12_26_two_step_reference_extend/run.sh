#!/bin/bash
# Continue the two 30_11_26_two_step_reference variants with an untrained-by-prediction PFC that
# plateaued below the others, pfc_bg_obs_rl (PFC-BG, no observation prediction) and
# pfc_readout_rl (PFC with an RL readout, no observation prediction), all 30 seeds, from update
# 2,000 to 8,000 (6,000 more updates of 1 episode each), in the same results folder
# (results/30_11_26_two_step_reference). The other 6 variants there are left as they are.
# The config is the original with these two variants, n_updates 8000 and "extend": true; see
# "Continuing training" in scripts/train.py and the note in 01_12_26_2afc_nowrong_extend/run.sh.
# Then plot again (all 8 variants).
#
# Rough time on the Mac: ~2 h. Disk: ~10 MB of checkpoint weights per network (~0.6 GB).
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/01_12_26_two_step_reference_extend/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
