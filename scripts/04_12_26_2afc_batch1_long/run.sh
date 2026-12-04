#!/bin/bash
# Can the 2AFC (no reward for wrong choices) be learned at batch size 1 by all 8 variants, with
# every variant on the same settings? A longer-budget confirmation of the best batch-1 setting.
#
# Same task, model and loss weights as scripts/30_11_26_2afc_nowrong/config_batch1.json, except:
#   gamma 0.5 (not 0), lr 0.01 for PFC and BG (ratio 1): the best batch-1 setting in search
#     round 1 (test reward 0.735 for pfc_rl and pfc_nextobs_bg_obs_e2e_rl, 5/5 seeds learned).
#     If search round 2 (scripts/04_12_26_search_round2) finds a better batch-1 setting, change
#     agent.gamma / lr / lr_bg here BEFORE launching (never after: the results folder keeps its config).
#   32,000 updates x 1 episode x 100 trials = 3.2 million training trials, 4x the main batch-1 job
#     and the searches (800k) and half of batch 8 extended to 8,000 updates (6.4M), so the
#     learning curves show whether batch 1 just needs more data.
#   checkpoint every 400 updates (80 checkpoints), weights saved, so networks can be
#     performance-matched later and curves checked for plateaus.
#   all 8 variants x 15 seeds = 120 networks, including the PFC-BG variants that often failed at
#     batch 1 (pfc_nextobs_bg_obs_rl 6/15, pfc_bg_obs_rl 8/15, pfc_nextobs_bg_rl 10/15 learned).
# Rough time: the batch-1 job ran at about 20-40 min per 8,000 updates per network, so about
# 1.5-2.5 h per network here; 120 networks on 13 workers is roughly 15-25 h.
# Compare with the main jobs afterwards, e.g.
#     python scripts/compare_jobs.py --agent pfc_nextobs_bg_obs_rl --out results/04_12_26_2afc_batch1_long/compare_pfc_nextobs_bg_obs_rl \
#         --results results/30_11_26_2afc_nowrong/batch1 results/30_11_26_2afc_nowrong/batch8 results/04_12_26_2afc_batch1_long \
#         --labels "batch 1" "batch 8" "batch 1 long"
#
# Run from the repo root, in the cogtasks environment (resumable: rerun the same command):
#     bash scripts/04_12_26_2afc_batch1_long/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
