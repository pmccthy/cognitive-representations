#!/bin/bash
# Continue the 30_11_26_2afc_nowrong networks (all 8 variants x 15 seeds, batch 1 and batch 8)
# from update 2,000 to 8,000, in the same results folders (results/30_11_26_2afc_nowrong/batch1
# and batch8). The configs are the originals with n_updates 8000, "extend": true and W&B logging
# (runs named <variant>_seed<n>_extended, tagged "extended"). See "Continuing training" in
# scripts/train.py: the saved weights are loaded, Adam restarts with its learning rates raised
# from 0 over 100 updates (these runs predate saving the optimiser), sessions restart, and the
# history, checkpoint tests and checkpoint weights are extended in place. The original
# config.json in each results folder is kept; this one is saved in extensions/.
# Then plot again, and compare the two batch sizes again.
#
# Rough time on the Mac: batch 1 ~2.5 h, batch 8 ~5-8 h. Disk: ~10 MB of checkpoint weights per
# network (240 networks, ~2.3 GB).
#
# Run from the repo root, in the cogtasks environment:
#     bash scripts/01_12_26_2afc_nowrong_extend/run.sh

set -e
bash scripts/run_job.sh "$(dirname "$0")"
OUT=results/30_11_26_2afc_nowrong
for V in pfc_rl pfc_readout_rl pfc_nextobs_bg_obs_rl pfc_nextobs_bg_rl pfc_nextobs_bg_obs_e2e_rl \
         pfc_bg_obs_rl pfc_bg_obs_e2e_rl pfc_nextobs_rl; do
    python scripts/compare_jobs.py --agent $V --out $OUT/compare_$V \
        --results $OUT/batch1 $OUT/batch8 --labels "batch 1" "batch 8"
done
