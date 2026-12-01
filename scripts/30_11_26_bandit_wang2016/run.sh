#!/bin/bash
# The core variants on the dependent two-armed bandit of Wang et al. (2016), "Learning to
# reinforcement learn" (cogreps.tasks.TwoArmedBandit): LEFT pays p, RIGHT 1 - p, with p drawn
# from U(0, 1) for each 100-trial episode (a new bandit every episode, fresh sessions), 20,000
# episodes of training (here 2,500 updates of 8), tests on 300 new bandits with fixed weights.
# Same networks and settings as the TwoAFC jobs (64 GRU / 16 BG units, 30-step history,
# masked-step prediction with squared error, which here means predicting the reward; lr 0.01 for
# PFC and BG, clipping 1.0, gamma 0); inputs are the observation (trial-start cue, then REWARD or
# NO-REWARD) and the previous action. Wang et al. also gave the trial number as an input; ours
# don't have it. Baselines: Bayesian greedy (the ideal here), Thompson sampling, Q-learning.
# Their easy / medium / hard tasks: copy config_uniform.json and set "p_left" to [0.1, 0.9],
# [0.25, 0.75] or [0.4, 0.6]. Then plot (correct_by_trial.png: how fast each finds the better arm).
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/30_11_26_bandit_wang2016/run.sh

bash scripts/run_job.sh "$(dirname "$0")"
