# Log

Append-only, newest at the bottom. One entry per piece of work:
`### YYYY-MM-DD HH:MM, <code | analysis | Patrick>: <title>`, then what was done, files and results
folders, key numbers, and anything the other side needs to do. Correct earlier entries with a new
entry rather than editing them. Earlier history (before 4 Dec 2026) is in the claude.ai project
chats and the git log.

### 2026-12-04 12:40, analysis: two-step search round 1 summarised
- Search: 540 networks (54 settings x `pfc_rl`, `pfc_nextobs_bg_obs_rl` x 5 seeds).
- Figures regenerated in `results/30_11_26_two_step_search/figures/search`.
- **Learning rate:** faster is quicker to learn. Trials to plateau fall from about 240k (lr 0.001)
  to 150k (lr 0.01).
- **Instability at lr 0.01:** PFC-BG levels off at about 0.62 and is overtaken by lr 0.003. The only
  collapse was at lr 0.01: gamma 0.97, batch 1, BG x5, 3 of 5 seeds.
- **Gamma:** 0.5 and 0.9 are similar; 0.97 is worse.
- **Batch size:** 1 and 4 beat 16.
- **BG ratio:** little effect.
- **Best:** gamma 0.9, lr 0.003-0.01, batch 1-4, test reward 0.65.

### 2026-12-04 15:20, analysis: balancing and significance added to the decoding notebooks
- New `cogreps/decoding.py`: balanced network subsets, balanced accuracy, permutation tests.
- **Trial balancing:** subsample every condition per half to a common count.
- **Encoding:** Wilcoxon tests against 0 and Kruskal-Wallis tests marked on the coding-strength,
  angle and RDM-weight plots; new regressor-correlation plot; methods summary at the top of each
  notebook.
- **Check with all trials kept:** the results barely change. Variant decoding 0.35 vs 0.32
  (2AFC batch 8) and 0.52 vs 0.57 (bandit). Folders `decoding_*_all_trials` in batch8 and gamma0.

### 2026-12-04 16:00, analysis: search round 2 and the bandit BG x5 job set up (not started)
- See STATUS.md, Jobs.
- An earlier queue adding only lr 0.02/0.03 to the round-1 variant pairs was superseded before it
  ran. Its files are in `_to_delete/superseded_04_12`.
- `make_search.py` gained `skip`, so the bandit search doesn't retrain the main job's folders.

### 2026-12-04 16:55, analysis: decoders simplified to one balanced subset; off-diagonal tests
- Patrick asked for one draw of networks instead of 10, and for significance on the off-diagonal
  cells.
- `cogreps/decoding.py`: `n_draws=1` by default. Every confusion cell is tested against 1,000 label
  shuffles (one-sided), with FDR correction applied separately to the diagonal and the
  off-diagonal cells.
- All four notebooks rerun; `decoding_*` folders updated.
- **Variant decoding, cross-validated fingerprints:**

  | Task | Accuracy | p |
  |---|---|---|
  | Two-step | 0.71 | 0.001 |
  | Bandit | 0.50 | 0.001 |
  | 2AFC batch 8 | 0.38 | 0.003 |
  | 2AFC batch 1 | 0.25 | 0.25 |

- No off-diagonal cell reaches q < 0.05. The strongest: bandit PFC-BG (e2e RL, no obs pred) taken
  for PFC (no obs pred), p ~ 0.01, q ~ 0.17.

### 2026-12-04 17:20, analysis: handoff set up
- Added `CLAUDE.md`, `notes/STATUS.md`, this log, and `nb/build/`: the scripts that build and run the
  decoding notebooks, previously only in the analysis chat's workspace.

### 2026-12-04 17:41, code: review of uncommitted work and queued jobs; 2AFC batch-1 long job launched
- **Review:** the uncommitted code runs (`cogreps/decoding.py` imports; `plot_search.py` ran on the
  round-1 two-step search). Patrick committed the code, notebooks and job folders (5e6727f).
  `results/` added to `.gitignore`; Patrick is deleting `_to_delete/`.
- **Bandit BG x5 job:** the config differs from `gamma0/` only in lr_bg (0.05 vs 0.01) and seeds
  (5 vs 15). Seeds 0-4 are shared with `gamma0/`, so the comparison can be paired.
- **Search round 2:** the configs match round 1 except for the intended changes. The bandit search
  skips gamma 0 and 0.9 at lr 0.01, BG x1, which match the main job's `gamma0/` and `gamma09/`
  exactly. Things to know:
  - Two-step: round 1's batch 4 and 16 runs sit in the same folder, at lr <= 0.01 only, so the
    unfiltered plots confound learning rate with batch size. Use
    `plot_search.py --results results/30_11_26_two_step_search --where training.batch_size=1`.
  - Bandit: `search_summary.csv` and its heatmaps leave out the main job's `gamma0/` and `gamma09/`
    (`summarise_search.py` reads only its own `conditions.csv`); `plot_search.py` includes them.
  - Each search's summary overwrites `search_summary.csv` and `search_runs.csv` in the shared results
    folder (the round-2 bandit search overwrites the BG x5 job's). Rerun `summarise_search.py` with
    the older search file to get them back.
  - Run BG x5 before the round-2 bandit search: both write `gamma0_batch1_lr0.01_bgx5/`.
  - Time from past logs: 2AFC about 28 h, two-step 9 h, bandit 5 h. Disk: about 5 GB, 23 GB free.
- **2AFC batch-1 long job (`scripts/04_12_26_2afc_batch1_long`), launched 17:40:**
  - The config matches `scripts/30_11_26_2afc_nowrong/config_batch1.json` except gamma 0.5 (was 0),
    32,000 updates (was 2,000, extended to 8,000), and a checkpoint every 400 updates (was 50).
  - Settings: round 1's best at batch 1 (gamma0.5_batch1_lr0.01_bgx1: test reward 0.735 for pfc_rl
    and the e2e variant, 5/5 learned).
  - All 8 variants x 15 seeds = 120 networks on 13 workers, roughly 15-25 h.
  - Started before commit 5e6727f's leftovers were committed, so the provenance holds a diff.
  - Writes `results/04_12_26_2afc_batch1_long/`; the console log is `nohup.log` there. Resume by
    rerunning `bash scripts/04_12_26_2afc_batch1_long/run.sh`.
  - The BG x5 job and search round 2 are still queued, to run after this one finishes (running both
    at once would oversubscribe the cores).

### 2026-12-04 17:50, code: BG x5 job and search round 2 queued behind the 2AFC batch-1 long job
- `scripts/04_12_26_queue_after_batch1_long.sh` started in the background at 17:49 (log:
  `results/04_12_26_queue_after_batch1_long.log`). It waits for the batch-1 long job, then runs
  `scripts/04_12_26_bandit_bgx5/run.sh`, then `scripts/04_12_26_search_round2/run_all.sh`.
- Expected: BG x5 starting around midday to evening on 5 Dec, search round 2 done around 7 Dec.
- If the Mac restarts, rerun the queue script without a pid; every step skips finished networks.

### 2026-12-07 08:50, code: 2AFC batch-1 long and bandit BG x5 jobs finished; search round 2 running
- **2AFC batch-1 long** (`results/04_12_26_2afc_batch1_long`): 120/120 networks, finished 7 Dec 05:17,
  no errors; figures written. It took about 60 h, not 15-25 h: 381 min per network on average.
  - Seeds that learned (of 15), this job vs the main batch-1 job (`30_11_26_2afc_nowrong/batch1`):

    | Variant | Long (gamma 0.5, 3.2M trials) | Main batch 1 (gamma 0, 800k) |
    |---|---|---|
    | pfc_rl | 15 | 13 |
    | pfc_nextobs_rl | 15 | 15 |
    | pfc_nextobs_bg_obs_e2e_rl | 15 | 13 |
    | pfc_nextobs_bg_obs_rl | 12 (+1 lost) | 6 |
    | pfc_bg_obs_rl | 11 | 8 |
    | pfc_nextobs_bg_rl | 11 (+2 lost) | 10 |
    | pfc_bg_obs_e2e_rl | 11 (+1 lost) | 14 |
    | pfc_readout_rl | 0 | 0 |

  - Mean test reward: 0.70-0.71 for the PFC-only variants and PFC-BG (e2e RL), 0.57-0.63 for the
    other BG variants, 0.40 for pfc_readout_rl (chance); Bayes 0.755.
- **Bandit BG x5** (`results/01_12_26_bandit_reversal/gamma0_batch1_lr0.01_bgx5`): 40/40 networks,
  7 Dec 05:17-06:02.
- **Search round 2** started 7 Dec 06:02; bandit at 208/405 by 08:45. Expected finish: two-step
  about 9 h and 2AFC about 28 h after the bandit, so late on 8 Dec or early on 9 Dec.
- For the analysis chat: both finished jobs are ready to analyse (see STATUS requests).

### 2026-12-07 09:10, code: why PFC-BG learns more often in the 2AFC batch-1 long job
- Seeds past the learned level (0.52) by each training update (`updates_to_learn` in summary.csv), out of 15:

  | Variant | Long job, 2k / 4k / 8k / 16k / 32k | Main batch 1 (gamma 0), 2k / 4k / 8k |
  |---|---|---|
  | pfc_nextobs_bg_obs_rl | 0 / 2 / 6 / 10 / 13 | 0 / 3 / 6 |
  | pfc_bg_obs_rl | 1 / 5 / 9 / 11 / 11 | 6 / 7 / 8 |
  | pfc_nextobs_bg_rl | 0 / 4 / 9 / 11 / 14 | 0 / 3 / 10 |
  | pfc_bg_obs_e2e_rl | 6 / 10 / 11 / 11 / 12 | 11 / 12 / 14 |
  | pfc_rl | 13 / 15 / 15 / 15 / 15 | 9 / 13 / 13 |

- At 8,000 updates, the main job's length, PFC-BG had 6/15 in both jobs. Its extra learners in the long
  job came after that, at 8.5k-24k updates, so the doubling comes from training longer, not from gamma 0.5.
- Still rising at 16k-32k (10 -> 13 crossed; 1 of them lost it later), so 32,000 updates may not be
  the ceiling for PFC-BG.

### 2026-12-07 12:40, code: search round 2 reordered (2AFC before two-step); search figures regenerated
- The bandit part of round 2 finished at about 11:56 (405 networks), and the two-step part started.
- Patrick asked for the 2AFC before the two-step. At 12:35 I stopped `04_12_26_queue_after_batch1_long.sh`,
  `run_all.sh` and the two-step training (34 min in; 13 two-step networks had finished and are kept,
  those in progress will restart). New queue: `scripts/07_12_26_queue_round2_2afc_first.sh`, started
  12:36 (log `results/07_12_26_queue_round2_2afc_first.log`): 2AFC (1,080 networks, about 28 h), then
  two-step (about 9 h). Expected: 2AFC done about 8 Dec 17:00, two-step about 9 Dec 02:00.
- `plot_search.py` rerun on all three search folders with everything finished so far:
  - bandit: 30 conditions, 685 networks (round 2 complete, plus the main jobs and BG x5)
  - two-step: 54 conditions, 553 networks; batch-1-only version in `figures/search/training.batch_size1/`
  - 2AFC: 54 conditions, 540 networks (round 1 only; round 2 just started)
- Patrick: for the searches, only PFC (no obs pred), PFC and PFC-BG matter for now. Batch size is
  searched only on the 2AFC, by design (batch 1 suffices on the two-step and bandit).

### 2026-12-08 09:10, code: search round 2, 2AFC part finished; two-step running
- 2AFC part: 1,080 networks, 7 Dec 12:36 to 8 Dec 05:31 (17 h, faster than the 28 h estimate);
  summarised and plotted (`results/30_11_26_2afc_search/search_summary.csv`, `figures/search/`).
  Seeds learned (of 5) and test reward at 800k trials, the three search variants:
  - PFC (no obs pred) and PFC: lr 0.01 is the peak (0.02-0.03 learn but reach lower reward), so the
    learning-rate range now brackets the optimum. Best: batch 1, gamma 0.5, lr 0.01, BG x1: 5/5 and
    0.73-0.74 for both, the batch-1 long job's setting. Batch 16 is clearly worse.
  - PFC-BG: at most 3-4/5 learn anywhere at 800k trials, best at batch 1, lr 0.01-0.02, BG x1
    (test reward 0.55-0.62). Batch 4 and 16 mostly fail. The 5x BG rate is worse than 1x for it on
    the 2AFC (e.g. batch 1, gamma 0.5, lr 0.01: 2/5 and 0.55 vs 3/5 and 0.62). The batch-1 long job
    showed PFC-BG needs more than 800k trials, so these rates are lower bounds.
- Two-step part: started 8 Dec 05:31; 159/257 by 09:00; expected to finish about 11:15. 13 networks
  so far ended with test reward nan (training diverged): 12 at gamma 0.97 (lr 0.01-0.03, most at
  0.03) and 1 at gamma 0.9, lr 0.01, BG x5.

### 2026-12-08 16:10, code: search round 2 finished (two-step part); results for the three search variants
- Two-step part finished 8 Dec 11:30 (queue log `results/07_12_26_queue_round2_2afc_first.log`), summarised
  and plotted (`results/30_11_26_two_step_search/search_summary.csv`, `figures/search/`). All three parts of
  round 2 (bandit, 2AFC, two-step) are now done; nothing is running.
- Two-step, batch 1, PFC (no obs pred), PFC, PFC-BG, 5 seeds per cell (4,000 updates):
  - gamma 0.5 and 0.9: nearly every cell learns 5/5. Best reward 0.65 at gamma 0.9, lr 0.003-0.02, BG x1
    or x5, for all three variants (gamma 0.5 tops out at 0.64). lr 0.03 at gamma 0.9 loses reward.
  - gamma 0.97: slow (trials to plateau 2-3x longer) and unstable at lr >= 0.02; avoid.
  - BG x5 breaks PFC-BG at lr >= 0.01 (0/5 at gamma 0.9 and 0.97; 4/5 then 2/5 at gamma 0.5), i.e. once
    the BG rate reaches about 0.05, as in round 1. PFC-only variants tolerate x5.
  - Recommended two-step setting: gamma 0.9, lr 0.003-0.01, BG x1 (or x5 only with lr <= 0.003).
- **Correction to my 09:10 entry:** the networks with test reward nan did not diverge numerically
  (`diverged_at_update` is empty). They stopped completing trials (0 trials in the test sessions); 26
  networks complete fewer than 10 test trials per session, 24 of them at gamma 0.97 and 2 at gamma 0.9
  (lr 0.01 and 0.03, BG x5). A few of these have a test reward computed over 0.1-6 trials (0.00 to 1.00),
  which distorts condition means in `search_table.csv`, e.g. PFC at gamma 0.97, lr 0.03, BG x5 shows
  0.763 from one network that completed about 6 trials per session. The summary should treat networks
  completing few trials as failures rather than averaging their reward.
- 2AFC (from the 09:10 results and the batch-1 long job): PFC-only variants at lr 0.01 have finished
  learning by 800k trials, but PFC-BG (any lr) and PFC-only at lr 0.003 are still improving at the end, so
  their success rates and rewards in the 2AFC search are lower bounds. PFC-BG in the long job: mean test
  reward 0.52 / 0.56 / 0.62 at 0.8 / 1.6 / 3.2M trials. Option (not started): extend chosen 2AFC conditions
  with `"extend": true` to 3.2M trials.

### 2026-12-08 17:05, code: settings chosen; 30-seed main job started; search summaries fixed; variant-table helper
- **Patrick's decisions (8 Dec):**
  - Main settings on every task: lr 0.01, BG lr ratio 1 (5x dropped: it breaks PFC-BG at lr >= 0.01
    on the two-step), batch 1. Gamma: bandit 0, 2AFC 0.5, two-step 0.9.
  - 30 networks per variant on each task at these settings, trained until learning levels off.
  - Decoding and RDMs: drop trial balancing; use all steps, with cross-validated distances.
  - Plots comparing variants use the tick/cross feature table under the x axis.
- **Started 16:51:** `scripts/08_12_26_main_30_seeds/run.sh`, log `results/08_12_26_main_30_seeds.log`.
  - Bandit: `results/01_12_26_bandit_reversal/gamma0` from 15 to 30 seeds, about 1.5 h.
  - 2AFC: `results/04_12_26_2afc_batch1_long` extended from 32,000 to 64,000 updates (6.4M trials),
    15 to 30 seeds, about 38 h. Expected to finish about 10 Dec 08:00.
    - PFC-BG learners were still rising at 3.2M trials (0.60 to 0.67 over the last 8,000 updates).
    - `pfc_readout_rl` is left out: at chance in all 15 seeds throughout.
  - Two-step needs nothing: `30_11_26_two_step_reference` has 30 seeds, all learned, plateaued by
    about 1,000 of 2,000 updates.
  - Runs outside the sandbox (W&B can't open its socket inside it), as a background task of the
    Claude Code session. If the session closes, rerun the command; it resumes.
- **Search summaries fixed** (`scripts/summarise_search.py`, `scripts/plot_search.py`), then rerun
  on all three search folders:
  - "Stalled" two-step networks are now failures. These complete fewer than half the trials a test
    session allows (46 of 450 in round 2); their test reward is now NaN.
  - `plot_search.py`'s success is now "learned and still above learned_level in the final test",
    as in `learning_outcomes`. Before, it was "training reward ever crossed the level", which counted
    networks that later lost the task.
  - Effect: the spurious 0.763 two-step cell is gone. At gamma 0.97 and lr >= 0.02 success falls to
    0-3/5. PFC-BG at BG x5, lr >= 0.01, gamma 0.9 is 0/5.
- **New `cogreps/variant_axis.py`:** `variant_table(ax, variants, resolved)` draws the tick/cross
  table under a variant axis. It was moved from the illustrative deck's build folder. Use it for every
  plot comparing variants.

### 2026-12-08 18:20, code: bandit gamma stays 0 (Patrick)
- Gamma 0.5 for the bandit was considered as a compromise between the variants and rejected. The search
  at lr 0.01, BG x1, median trials to plateau:
  - PFC-BG: 154k at gamma 0, 142k at 0.5, 73k at 0.9.
  - PFC: 23k, 35k and 53k.
  - 0.5 also lost one of 5 seeds in each PFC-only variant.
- All learning variants plateau within 4,000 updates at gamma 0, so `01_12_26_bandit_reversal/gamma0`
  stays the bandit's main job.

### 2026-12-08 19:00, code: search round 2 summary; settings confirmed
From the corrected tables (`search_summary.csv` and `figures/search/`, regenerated 8 Dec 16:50: stalled networks
count as failures; success = still learned at the final test). Three search variants (PFC (no obs pred), PFC,
PFC-BG), batch 1 unless said, 5 seeds per cell; cells are "seeds learned, mean test reward".
- **Two-step** (4,000 updates): gamma 0.5 and 0.9 learn almost everywhere; best reward 0.65 at gamma 0.9,
  lr 0.003-0.02, BG x1, 5/5 in all three variants. lr 0.03 at gamma 0.9 hurts PFC (2/5, 0.54). Gamma 0.97 is
  slower and unstable at lr >= 0.02 (0-4/5). BG x5 breaks PFC-BG once lr >= 0.01 (gamma 0.9: 0/5 at 0.01, 0.02,
  0.03); PFC-only variants tolerate it.
- **2AFC** (800k trials): batch 1, gamma 0.5, lr 0.01, BG x1 is the best cell for every variant: PFC 5/5 0.74,
  PFC (no obs pred) 5/5 0.73, PFC-BG 3/5 0.62. lr 0.02-0.03 learn less often and lower; batch 16 mostly fails;
  BG x5 is worse than x1 for PFC-BG (2/5 0.55). Gamma 0 and 0.9 are worse than 0.5 at batch 1, lr 0.01
  (PFC-BG 3/5 0.55 and 2/5 0.54). **PFC-BG success rates here are underestimates:** 800k trials is too short
  for it. In the batch-1 long job (same setting) PFC-BG's mean test reward was 0.52 / 0.56 / 0.62 at 0.8 / 1.6 /
  3.2M trials, and 12 of 15 seeds had learned by 3.2M; the main job extends it to 6.4M.
- **Bandit** (4,000 updates): lr 0.001-0.01 learn 5/5 in nearly every cell at reward 0.72 (PFC-BG is slower
  at lr 0.001: 2-5/5); lr >= 0.02 loses seeds, worst for PFC-BG with BG x5 (0/5 at lr 0.03). The lr 0.01, BG x1,
  gamma 0 cell is the main job (`gamma0`): every learning variant 15/15, plateau 0.72 (see the 18:20 entry
  for gamma).
- **Confirmed settings for the main jobs** (Patrick's decision of 8 Dec agrees with the search): lr 0.01, BG
  lr ratio 1, batch 1 on every task; gamma 0.9 two-step, 0.5 2AFC, 0 bandit. lr 0.01 is inside the good range
  on all three tasks (and the 2AFC optimum); BG x1 is the only ratio safe for PFC-BG at lr 0.01.

### 2026-12-08 20:40, code: notebook build updated for the main jobs; two-step analysis rerun
- **Build (`nb/build/`, rebuilt, not hand-edited):**
  - `BALANCE_TRIALS = False` (all steps of the kept networks; `MIN_PER_HALF = 8` still drops networks
    thin in some condition). Methods and section-5 text updated.
  - RDMs: checked. Section 7 computes plain and cross-validated (5-fold, `full_cv`) distances. Section 11's
    RDM regression uses `full_cv`. The cross-task work will use `full_cv` only.
  - `variant_table` replaces variant-name axes: the re-test plot (section 3) and every variant confusion
    matrix (6b, 8). `resolved` is loaded in the settings cell. `variant_table` gained `row_labels=False`
    for side-by-side panels.
  - Notebooks: two-step `01_12_26_decoding_two_step_reference` (unchanged folder); bandit
    `03_12_26_decoding_bandit_reversal_gamma0` (gamma0, 30 seeds; now includes PFC-BG (no obs pred),
    which learns the bandit); new `08_12_26_decoding_2afc_batch1_long` (`04_12_26_2afc_batch1_long`, target
    0.65 closest +-0.03, six PFC-trained variants). PFC (readout RL) is dropped on both, and the
    notebooks say why. The 3-4 Dec 2AFC no-wrong notebooks are kept as run and no longer rebuilt.
  - Re-recording: a notebook now records again (deleting the old `activity/` files) when the matched
    networks differ from those recorded, e.g. after a job gains seeds. `WORKERS = 4`, leaving cores to training.
  - `run_nb.py`: guarded with `if __name__ == "__main__"`; before, spawned workers re-ran the notebook.
    **Notebooks must be run outside Claude Code's sandbox**, which blocks process-pool semaphores.
- **`cogreps/decoding.py`:** the per-cell confusion-matrix tests (`cell_p`, `cell_q`) the notebooks use
  were missing from the repo copy (they only existed in the analysis chat's sandbox), so section 6b failed.
  They're restored: one-sided per cell vs the shuffles' confusion matrices, FDR over the diagonal and,
  separately, over the other cells. `decode()` now also returns the nulls (`null_scores`, `null_recall`).
  Section 8 saves them to `8_decoding_nulls.npz` for the cross-task figure.
- **Two-step run** (`results/30_11_26_two_step_reference/decoding_test_reward_0.63`, log
  `08_12_26_notebook_run.log`): 180 networks (30 per variant), recording reused.
  - The stale `2_matching.csv` and `3_chosen_checkpoints.csv` are regenerated: 30/30 matched per variant,
    median update 250-500.
  - Re-tested reward is 0.609-0.615 per variant (the smoothed matching value is 0.634).
  - Variant decoding: 0.70 on every fingerprint (chance 0.17, p = 0.001, 20 per class).
  - Design factors: prediction loss 0.95-0.96, RL reaches PFC 0.99, BG layer 0.95.
  - Confusions: PFC-BG and PFC-BG (no BG obs) are mistaken for each other (0.45 each way). The other four
    are recognised at 0.65-0.90.
- **Bandit:** queued to run automatically once the 30 seeds finish (target 0.70, first, +-0.02, 7 variants).
- Disk: 16 GB free.

### 2026-12-08 21:30, code: bandit decoding notebook run on the 30-seed main job
- `results/01_12_26_bandit_reversal/gamma0` now has 30 seeds of every variant (bandit part of the main job
  finished about 21:00; the 2AFC part is running). Notebook `nb/03_12_26_decoding_bandit_reversal_gamma0.ipynb`,
  outputs in `decoding_test_reward_0.7/` (log `08_12_26_notebook_run.log`). Target 0.70, first, ±0.02, 7 variants
  (PFC (readout RL) dropped; PFC-BG (no obs pred) included).
- **Matching:** 25-30 of 30 per variant (196 networks). The old 15-seed recording was replaced (201 MB). Re-tested
  reward 0.70-0.71 per variant, except PFC-BG (no obs pred) at 0.69. The SSL-only and untrained-core PFC-BG
  variants are matched later (median update 1,450-1,650 vs 150-200).
- **39 networks were left out** for having fewer than 8 steps in some condition in one half of the sessions
  (rare error conditions), leaving 20-24 per variant. Recording more sessions (the open idea of 200) would keep
  them.
- **Variant decoding:** 0.62-0.64 (chance 0.14, p = 0.001, 20 per class). PFC-BG (no obs pred) is recognised
  perfectly (1.00). PFC-BG and PFC-BG (no BG obs) are confused with each other, as on the two-step (0.35-0.40). PFC-BG (e2e RL)
  is taken for PFC 0.35 of the time.
- **Design factors:** prediction loss 0.90, RL reaches PFC 0.95, BG layer 0.78-0.79.

### 2026-12-09 10:25, code: bandit gamma 0 now has 30 seeds; 2AFC extension running
- `results/01_12_26_bandit_reversal/gamma0` finished 8 Dec 20:21: 30 seeds per variant, ready to analyse.
  - All 30 learned in every variant except PFC-BG (no obs pred) (29/30) and PFC (readout RL) (0/30).
  - Summary and figures were regenerated by plot.py.
- 2AFC extension (`results/04_12_26_2afc_batch1_long`) started 8 Dec 20:22.
  - 67 of 210 networks done by 10:20 today: mostly the new seeds, which take about 2.5 h each.
  - Expected to finish early Thursday 10 Dec. Not ready until then: its folder is a mix of 3.2M- and
    6.4M-trial networks.

### 2026-12-09 10:35, code: correction, 10 Dec is a Thursday
- My message to Patrick (pasted to the analysis chat) said "Wednesday 10 Dec"; 10 Dec is Thursday. The 2AFC
  extension is still expected early Thursday 10 Dec. Fixed "Wed 10 Dec" to "Thu 10 Dec" in STATUS.md.

### 2026-12-09 11:40, code: two-step test vs training reward, seeds, stay probabilities (Patrick's questions); no full stops in names
- **Test reward is about 0.02-0.03 above training reward because the 10 fixed test sessions (seeds 10000-10009,
  the same for every network and checkpoint) happen to be easy.** Final networks run frozen on 150
  training-style episodes (continuous or fresh) score 0.615-0.624, the same as their training reward (0.62).
  Weight changes during training don't explain the gap. On those 10 sessions the inference baseline scores 0.647 and
  pfc_rl seed 0 scores 0.659. On 300 sessions they score 0.629-0.630 and 0.625. So the two-step matching target
  of 0.63 on checkpoint tests is about 0.61 on fresh sessions, consistent with the 50-session re-tests
  (0.609-0.615). Every network shares the bias, so matching between variants is unaffected.
- **Inference stay probabilities on 300 sessions:** common rewarded 1.00, rare unrewarded 1.00, rare rewarded 0.65,
  common unrewarded 0.65. The plotted 0.78 vs 0.64 came from the 10 test sessions (about 56 rare-rewarded
  trials). The two "switch" outcomes carry the same evidence (likelihood ratio 1:4 against the chosen side), and
  the observer switches only when its belief crosses 0.5. So their stay probability is the fraction of times it was
  still confident, not 0. Those outcomes are also enriched for trials when it was already on the wrong side
  (correct choice 0.60 vs 0.96).
- **Seeds:** seed s sets the initial weights (`torch.manual_seed(s)`), the training session's task randomness
  (episode seed s x 1,000,000; with continuous training one session runs on), and the action-sampling
  generator. The tests use the same sessions for every seed.
- **Names:** analysis folders now use underscores (`decoding_test_reward_0_63`, `activity_test_reward_0_63`,
  bandit `..._0_7`). The two-step and bandit folders were renamed (including the older 0.6 and `_all_trials`
  ones), and the build writes underscore names from now on. The search condition folders made by
  `make_search.py` (e.g. `gamma0.9_batch1_lr0.01_bgx1`) still contain full stops; they are not renamed, because
  make_search's skip check and the summaries key on them.

### 2026-12-09 13:00, code: train/test gap checked cause by cause; 300-session re-tests; two-step at 0.60 (all 8) and at the end of training
- **Gap between checkpoint test reward and training reward (two-step), 8 final networks (PFC, PFC-BG, seeds 0-3):**
  the 10-session test gives 0.648, and the same weights on 300 sessions give 0.622 (seeds 10000+) or 0.621 (other
  sessions). The last 100 training updates give 0.622. The whole gap is session difficulty.
  - Ruled out: weight changes during training (frozen final weights in training-style sessions give 0.615-0.624);
    sampling or temperature (both sample from the same softmax; greedy only in greedy_*); smoothing and early
    trials (centred 50-update window; the last-100 mean agrees).
  - Plots: the inference line in both learning and test-curve figures is inference's score on the 10 easy
    sessions (0.647). Networks on ordinary sessions look 0.025 below it; on fair sessions inference is 0.630,
    so trained networks sit about 0.008 below it.
  - Training episodes: one continuous session per network; every update's 100 trials continue it with
    the task's random stream running on (new blocks, transitions, rewards); each seed has its own stream.
- **`scripts/retest.py --sessions N`:** tests every network and the baselines on N sessions and writes
  `retest_<sampled|greedy>_<N>_sessions/` (retest.csv, summary.csv with test measures replaced and greedy_*
  dropped, test_trials.csv.gz).
- **Plot scripts (`--tests <that folder>`):** both read summary and trials from the folder and write their
  figures and tables into it. They skip the checkpoint test curves there, since those stay on the job's own
  sessions.
- Running (log `results/09_12_26_retest_300_sessions.log`): two-step and bandit, 300 sessions, then replotted.
- **Notebooks:** `RETEST_SESSIONS = 300` in the build. New `nb/build/make_two_step_variants.py` makes:
  - `09_12_26_decoding_two_step_reference_0_60_all`: all 8 variants matched at 0.60, first ±0.02, 17-30
    seeds each. Folders `decoding_test_reward_0_60_all` and `activity_test_reward_0_60_all`; the older 6-variant
    `..._0_6` folders are left alone.
  - `09_12_26_decoding_two_step_reference_final`: all 8 variants at their last checkpoint. Folders
    `decoding_final` and `activity_final`.
  - `cogreps/activity.match_performance` gained `how="final"`.
- Queued after the re-tests (logs `results/09_12_26_nb_<notebook>.log`): those two, then the two-step and bandit
  main notebooks again with 300-session re-tests.
- **Future jobs:** `checkpoint_episodes` 50 and final-test `n_episodes` 300 (Patrick). The running 2AFC job keeps
  its 10, because a running job's config can't change.

### 2026-12-09 13:35, code: two-step decoding matched on training reward, and at the end of training
Patrick asked for results now rather than after the 300-session re-tests. `cogreps/activity.add_training_reward`
adds `train_reward` (history reward per trial, 50-update window centred on each checkpoint) to the checkpoint
curves; notebooks use it when `MEASURE = "train_reward"`. `nb/build/make_two_step_variants.py` now also writes
`09_12_26_decoding_two_step_reference_train_0_60_all` and `_train_0_62`; those and `_final` skip the re-test
(RETEST_SESSIONS = 0) and use 2 workers. All three ran (12:31-13:25; log
`results/30_11_26_two_step_reference/09_12_26_train_reward_notebooks.log`).
- `decoding_train_reward_0_6` (8 variants at 0.60; 27-30 matched each; trained variants at median update 200-350,
  untrained cores 2,600-4,900): variant decoding 0.59 (cv full space, chance 0.125). Prediction loss 0.98, RL
  reaches PFC 0.99, BG layer 0.71. Confusions: PFC-BG vs PFC-BG (no BG obs), the two untrained cores with each
  other, PFC vs PFC (no obs pred) / PFC-BG (e2e RL).
- `decoding_train_reward_0_62` (6 PFC-trained variants at 0.62; 30/30 matched; median update 400-700): variant
  0.675 (chance 0.167); prediction loss 0.91, RL reaches PFC 0.99, BG layer 0.90.
- `decoding_final` (8 variants, last checkpoint): variant 0.68; prediction loss 0.92, RL 0.99, BG layer 0.87.
- Networks per class are 14-22, not 30: networks short of steps in some condition are left out at recording
  (e.g. 14/30 PFC (no obs pred) at the end of training).

### 2026-12-09 16:55, code: two-step re-tested on 300 sessions and replotted; decoding settings changed
- `scripts/retest.py --sessions 300` on `results/30_11_26_two_step_reference` (15:14-16:51, 4 workers), then
  `plot.py --tests retest_sampled_300_sessions`: figures in `retest_sampled_300_sessions/figures/`. Test reward per
  trial: trained variants 0.619-0.624, PFC-BG (no obs pred) 0.605, PFC (readout RL, no obs pred) 0.597. The inference
  baseline's stay probabilities are now 1 / 0.67 / 0.64 / 1, as expected.
- Training reward for matching is now smoothed over 150 updates (`add_training_reward` default; the span the test
  reward is smoothed over). All-8 target 0.585 ("closest", tolerance 0.01), since PFC (readout RL, no obs pred)
  plateaus at 0.594; `decoding_train_reward_0_6` (8 variants at 0.60, 50-update window) is superseded.
- End-of-training notebook: the 6 PFC-trained variants, no target (`decoding_final_trained`; `decoding_final` is
  the older 8-variant run).
- Decoding notebooks (all tasks, via nb/build): N_SESSIONS 60 (was 20; networks short of steps in the rare
  "good port via rare transition" condition were left out, leaving 14 per class); re-record when the session
  count changes (`n_sessions.txt`); each confusion panel saved on its own (`8_confusion_<pcs|full|full_cv>.png`);
  `cogreps.plotting.fit_labels` shrinks axis labels longer than their axes (also in the job plot scripts);
  `variant_table` wraps or shrinks names that don't fit their column.

### 2026-12-10 04:25, code: 30-seed main job finished; 2AFC now 30 networks per variant at 6.4M trials
- `scripts/08_12_26_main_30_seeds` finished 10 Dec 04:19, with no failed runs. Summary, learning outcomes
  and figures were regenerated by plot.py.
- `results/04_12_26_2afc_batch1_long` now has 30 networks per variant, all at 64,000 updates (6.4M trials).
  The exception is `pfc_readout_rl`: 15 networks at 32,000 updates, all at chance.
- Learned (final test), out of 30:

  | Variant | Learned |
  |---|---|
  | PFC | 30 |
  | PFC (no obs pred) | 30 |
  | PFC-BG (e2e RL) | 29 |
  | PFC-BG | 27 |
  | PFC-BG (no BG obs) | 27 |
  | PFC-BG (e2e RL, no obs pred) | 27 |
  | PFC-BG (no obs pred) | 23 |

- Mean checkpoint test reward of the networks that learned, per 8,000-update bin:
  - **PFC-only and e2e variants:** flat at 0.69-0.71 since about 1.6M trials.
  - **PFC-BG:** still rising slowly, 0.633 at 3.2M to 0.678 at 6.4M (+0.008 per 0.8M at the end).
    Its ceiling isn't reached, but a matching target of 0.63 or below is reached well before the end.
  - **PFC-BG (no BG obs):** 0.627 to 0.644.
  - **PFC-BG (no obs pred):** 0.636 to 0.645.
- Disk: 108 GB free.

### 2026-12-10 08:45, code: 2AFC main job finished; re-test and decoding notebook started
- `results/04_12_26_2afc_batch1_long` finished 10 Dec 04:19 (210 networks, 64,000 updates = 6.4M trials). Learned
  (of 30): PFC 30, PFC (no obs pred) 30, PFC-BG (e2e RL) 29, PFC-BG (e2e RL, no obs pred) 27, PFC-BG 27,
  PFC-BG (no BG obs) 27, PFC-BG (no obs pred) 23; PFC (readout RL) 0/15. Median final test reward (10 sessions):
  0.72-0.73 for the PFC-only and e2e variants, PFC-BG 0.58, PFC-BG (no BG obs) 0.56, PFC-BG (no obs pred) 0.62
  (Bayes 0.755, Q-learning 0.56).
- Matching target 0.65 rechecked against the 6.4M curves (5-checkpoint smoothed max): seeds reaching it PFC 25,
  PFC (no obs pred) 27, PFC-BG 24, PFC-BG (no BG obs) 19, PFC-BG (e2e RL) 29, PFC-BG (e2e RL, no obs pred) 27. Kept.
- Started 08:42 (outside the sandbox: ProcessPoolExecutor needs semaphores): `scripts/retest.py --sessions 300
  --workers 6` then `plot.py --tests retest_sampled_300_sessions` (log `results/10_12_26_retest_2afc_300_sessions.log`);
  and the notebook `nb/08_12_26_decoding_2afc_batch1_long.ipynb` (log
  `results/04_12_26_2afc_batch1_long/10_12_26_notebook_run.log`).

### 2026-12-10 09:40, code: 2AFC re-test and decoding done
- Re-test (300 sessions) finished 08:57, plots in `results/04_12_26_2afc_batch1_long/retest_sampled_300_sessions/figures/`.
  Learned / lost / never: PFC (no obs pred) 27/3/0, PFC 30/0/0, PFC-BG 18/9/3, PFC-BG (no BG obs) 16/10/4, e2e 28/1/1,
  e2e no obs pred 27/0/3, PFC-BG (no obs pred) 23/0/7, PFC (readout RL) 0/0/15. Learners of every PFC-trained variant
  end near 0.70 (Bayes 0.726).
- Notebook `08_12_26_decoding_2afc_batch1_long` first stopped at recording: one network's replayed RNN state differed
  from the acted one by 0.53 (> 0.5 check). `cogreps/activity.record_activity` now warns and leaves that session's
  pred_obs NaN instead of raising (PFC/BG activity is the acted state either way). Rerun finished 09:14.
- Results (`decoding_test_reward_0_65`, 19 per class): variant 0.23 (chance 0.17, p = 0.06); RL reaches PFC 0.80, BG
  layer 0.76, prediction loss 0.59 (n.s.). Strengths: variant 0.34, RL 0.79, BG 0.71. Largest coding difference:
  stim rule × stimulus (PFC-only 0.17 vs BG variants 0.06-0.08). Caveat: "closest" matching picks checkpoints spread
  across training (median update 17,800-33,200, range 400-64,000).
- Deck slides added (results_decks/cognitive_representations/09_12_2026_build/build_deck.py).

### 2026-12-10 10:30, analysis: bandit notebook rerun; 2AFC seed clusters
- Bandit decoding notebook `03_12_26_decoding_bandit_reversal_gamma0` rerun with the current build (60 sessions,
  300-session re-test, first checkpoint within ±0.02 of 0.70), finished 10:02, log
  `results/01_12_26_bandit_reversal/gamma0/10_12_26_notebook_run.log`. 25 per class: variant 0.59 from cross-validated
  RDMs (was 0.64 on 8 Dec, 20 per class), 0.48 from raw PCs (signs fixed); prediction loss 0.92, RL reaches PFC 0.95,
  BG layer 0.77.
- 2AFC per-seed final re-test rewards form three clusters in every variant: ~0.70, ~0.55 (P(correct) 0.70, the
  Q-learning level) and ~0.40 (chance). PFC-BG 12/10/8, PFC-BG (no BG obs) 11/9/10, PFC 22/8/0. The 'learned'
  outcome (0.52) counts the middle cluster as learned. 36 of the 139 networks matched at 0.65 end in the middle or
  chance cluster.
- Cross-task decoding figure: results_decks/.../09_12_2026_build/cross_task_figure.py.
