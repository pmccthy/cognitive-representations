#!/bin/bash
# The TwoAFC with wrong choices never rewarded (as in the rule-switching tasks with mouse frontal
# recordings, e.g. Siniscalchi et al. 2016): correct choices rewarded with p 0.8, wrong never.
# Otherwise as scripts/30_11_26_2afc_batch8 (which this replaces): the 8 core variants, 64 GRU /
# 16 BG units, 30-step history, masked-step prediction (squared error), reward in the
# observation, blocks of 20-39 trials, 100-trial continuing sessions, lr 0.01 for PFC and BG,
# gradient clipping 1.0, gamma 0, 2,000 updates, 15 seeds, with
#     config_batch1.json  1 episode per update (200,000 trials)
#     config_batch8.json  8 episodes per update (1.6 million trials)
# The ideal observer earns 0.755 per trial here (chance 0.4) and is correct on 91% of trials;
# "learned" is 0.52, the same share of the way from chance to it as in the other jobs. Then plot,
# and compare the two in results/30_11_26_2afc_nowrong/compare_<variant>.png/.csv.
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/30_11_26_2afc_nowrong/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
OUT=results/30_11_26_2afc_nowrong
for V in pfc_rl pfc_readout_rl pfc_nextobs_bg_obs_rl pfc_nextobs_bg_rl pfc_nextobs_bg_obs_e2e_rl \
         pfc_bg_obs_rl pfc_bg_obs_e2e_rl pfc_nextobs_rl; do
    python scripts/compare_jobs.py --agent $V --out $OUT/compare_$V \
        --results $OUT/batch1 $OUT/batch8 --labels "batch 1" "batch 8"
done
