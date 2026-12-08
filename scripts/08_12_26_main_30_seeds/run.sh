#!/bin/bash
# The main jobs for the cross-task analyses: 30 networks per variant on every task, each at the
# chosen settings (lr 0.01, BG lr ratio 1, batch 1; gamma 0 bandit, 0.5 2AFC, 0.9 two-step) and
# trained until learning has levelled off. The two-step already has this
# (results/30_11_26_two_step_reference: 30 seeds, all learned, plateaued by 1,000 updates).
#
# config_1_bandit_gamma0.json: results/01_12_26_bandit_reversal/gamma0, seeds 15 -> 30 (adds
#   seeds 15-29; everything else as scripts/01_12_26_bandit_reversal/config_gamma0.json). The
#   15 existing networks plateau by about 3,000 of their 4,000 updates. 120 networks x ~10 min.
# config_2_2afc_batch1_long.json: results/04_12_26_2afc_batch1_long, "extend": true to 64,000
#   updates (6.4M training trials, from 3.2M), and seeds 15 -> 30 (new seeds trained from scratch
#   to 64,000). PFC-BG was still improving at 3.2M (learners' test reward 0.60 -> 0.67 over the
#   last 8,000 updates); the PFC-only and e2e variants had levelled off by 0.8-1.2M. Leaves out
#   pfc_readout_rl (untrained core, PFC (readout RL)): at chance (0.40) throughout all 32,000
#   updates in all 15 seeds; its 15 networks stay as they are. 7 variants: 105 networks
#   continued (~1.5 h each) and 105 new (~3 h each).
# Rough time: ~1.5 h for the bandit, then ~38 h for the 2AFC on 13 workers (keep the Mac
# plugged in and awake: runs that slept took 36 h instead of 1-2 h in the first long job).
#
# Run from the repo root, in the background:
#     nohup bash scripts/08_12_26_main_30_seeds/run.sh > results/08_12_26_main_30_seeds.log 2>&1 &
# Resumable: rerun the same command; finished networks are skipped and extended ones not redone.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cogtasks
echo "$(date '+%F %T') starting"
bash scripts/run_job.sh "$(dirname "$0")"
echo "$(date '+%F %T') finished"
