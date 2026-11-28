#!/bin/bash
# The models and training of scripts/27_11_26_two_step_64x16_variants (core variants and the
# PFC-BG model, 64 x 16 units, PFC-BG settings, 2,000 updates, 30 seeds) on a TwoAFC reversal
# task set up to match the two-step task:
#     outcome observed as REWARD or NO-REWARD (reward_obs), so, as in the two-step task, reward
#         reaches the network through its observation and inputs are observation and previous
#         action only, and predicting the next observation means predicting reward
#     correct choice rewarded with p 0.8, wrong choice with p 0.2 (the two-step good/bad ports)
#     the rule reverses after blocks of 20-39 trials (the two-step blocks)
#     100-trial episodes (200 steps: a TwoAFC trial is 2 steps, a two-step trial 3), and tests
#         on 10 sessions of 100 trials
# The ideal observer earns 0.73 per trial (chance 0.5) and chooses correctly on 87% of trials,
# as in the two-step task; "learned" is set at 0.58, the same share of the way from chance to
# the ideal observer as the two-step job's 0.55. Then plot.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/27_11_26_2afc_64x16_variants/run.sh

bash scripts/run_job.sh "$(dirname "$0")"
