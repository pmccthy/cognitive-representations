#!/bin/bash
# Reference ("gold standard") two-step results: the 8 core variants, 30 seeds each, with the
# settings the TwoAFC and bandit jobs are based on (two_step_stable in 29_11_26_2afc_fix, where
# all seeds of the 4 variants tried learned, plateauing by ~400-800 updates):
#     64 GRU units (PFC), 16 ReLU units (BG), 30-step history (n_back), next-observation
#     prediction through a masked step with squared error, inputs observation and previous action
#     lr 0.01 for PFC and BG, gradient clipping 1.0 (stops BG units dying), entropy 0.05,
#     critic weight 2.0, gamma 0.9, bootstrapped returns
#     one 100-trial episode per update (at most 600 steps), continuing sessions, 2,000 updates
#     tests: 10 sessions of 100 trials, every 50 updates too, and with greedy actions
#     task: Blanco-Pozo et al. (2024) settings (blocks of 20-39 trials, 0.8 / 0.2)
# Then plot.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/30_11_26_two_step_reference/run.sh

bash scripts/run_job.sh "$(dirname "$0")"
