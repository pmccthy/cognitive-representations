#!/bin/bash
# Train the Blanco-Pozo et al. (2024) PFC-BG model (variant pfc_nextobs_bg_obs_rl_bp_win30) on the
# two-step task with the settings of the authors' code (PFC-BG_model/code/model.py), 30 seeds:
#     config_16x10.json  the paper's network: 16 GRU units (PFC), 10 ReLU units (BG)
#     config_64x16.json  the same with 64 GRU units and 16 ReLU units
# Matched: 500 episodes of 100 trials (at most 600 steps), one episode per update, continuing
# sessions, bootstrapped returns, gamma 0.9, Adam with lr 0.01 (PFC) and 0.05 (BG), no gradient
# clipping, entropy 0.05, critic weighted equally with the actor, the PFC trained to predict the
# next observation (squared error on its probabilities) through a masked step, 30-step history
# (n_back), inputs of observation and previous action, BG given the observation. Tested on
# 10 sessions of 100 trials (the paper analyses its last 10 training episodes), and every 25
# updates to show learning. Then plot each.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/27_11_26_two_step_pfcbg/run.sh
# which is the same as: bash scripts/run_job.sh scripts/27_11_26_two_step_pfcbg
# (trains with every config*.json in this folder, then plots; see scripts/run_job.sh).

bash scripts/run_job.sh "$(dirname "$0")"
