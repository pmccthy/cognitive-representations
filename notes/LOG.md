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
