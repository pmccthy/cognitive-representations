#!/bin/bash
# A probabilistic reversal bandit, with settings matched to the 2AFC and two-step jobs: two arms
# paying 0.8 and 0.2 (p_left [0.2, 0.8]: which is better is drawn at the session start) that swap
# after blocks of 20-39 trials, as the 2AFC rule does; 100-trial episodes of continuing sessions;
# reward in the observation. The 8 core variants, 64 GRU / 16 BG units, 30-step history,
# masked-step prediction (squared error), lr 0.01 for PFC and BG, gradient clipping 1.0, critic
# 2, entropy 0.05, 1 episode per update, 4,000 updates (400,000 trials; 2,000 is the
# 2AFC/two-step budget, readable from the checkpoints), 15 seeds, in two configs:
#     config_gamma0.json   gamma 0, as the 2AFC jobs
#     config_gamma09.json  gamma 0.9, as the two-step reference
# Baselines: the ideal observer (TwoAFCInference: knows the arms are linked and swap; 0.714
# reward per trial, 86% correct), Thompson sampling with forgetting (0.2) and Q-learning (0.652).
# "Learned" is 0.57 reward per trial, the same share of the way from chance (0.5) to the ideal
# observer as in the 2AFC jobs. Test sessions: 50 (20 at checkpoints), fresh, ~3 swaps each.
# Reversal measures (summary.csv): test_correct_after_reversal (P(correct) over the first 10
# trials after a swap: ideal 0.63, Q-learning 0.38), test_win_stay, test_lose_shift; the plots
# include P(correct) around reversals, per variant and per seed.
#
# Rough time on the Mac: ~4 h.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/01_12_26_bandit_reversal/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
