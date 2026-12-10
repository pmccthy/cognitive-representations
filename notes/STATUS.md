# Status

Shared between Claude Code and the analysis chat (see CLAUDE.md). Rewrite in place; keep it
current and short; history goes in LOG.md.

Last updated: 2026-12-09 13:00, Claude Code

## Jobs

**Running.** Nothing.

**Done, ready to analyse (10 Dec 04:19).** All three main jobs now have 30 networks per variant:
- 2AFC `results/04_12_26_2afc_batch1_long`: 6.4M trials. PFC-BG is still rising slowly.
- Bandit `results/01_12_26_bandit_reversal/gamma0`.
- Two-step `results/30_11_26_two_step_reference`.

See LOG 2026-12-10 04:25.

**Done, ready to analyse (8 Dec).** Search round 2, all three parts: bandit (7 Dec), 2AFC and two-step
(8 Dec 11:30); summaries and figures in each search folder. See LOG 2026-12-08 16:10.

**Done, ready to analyse (7 Dec).** `results/04_12_26_2afc_batch1_long` (120 networks) and
`results/01_12_26_bandit_reversal/gamma0_batch1_lr0.01_bgx5` (40 networks). See LOG 2026-12-07.

**Done.**
- Search round 2 (8 Dec).
- Bandit BG x5 and 2AFC batch-1 long (7 Dec).
- Two-step reference.
- 2AFC no-wrong batch 1 and batch 8, extended to 8,000 updates.
- Reversal bandit, gamma 0 and 0.9.
- Search round 1: two-step and 2AFC, 54 settings x 2 variants x 5 seeds each.

## Current defaults and decisions

- **Decoding notebooks (main jobs, 8 Dec):** `01_12_26_decoding_two_step_reference` (run 8 Dec, 180 networks),
  `03_12_26_decoding_bandit_reversal_gamma0` (run 8 Dec, 196 matched, 157 kept),
  `08_12_26_decoding_2afc_batch1_long` (to run Thu 10 Dec). Built by `nb/build/` (see LOG 20:40). Run them
  outside Claude Code's sandbox.
- **Matching targets:** two-step 0.63 (first, ±0.02; 6 PFC-trained variants); bandit 0.70 (first, ±0.02;
  7 variants, adding PFC-BG (no obs pred)); 2AFC 0.65 (closest, ±0.03; 6 PFC-trained variants). The bandit and
  2AFC targets are proposed and awaiting Patrick's OK; the 2AFC one gets rechecked on the 6.4M data.
- **Trial balancing: dropped (Patrick, 8 Dec).**
  - Use all steps, with cross-validated distances for the RDMs.
  - All 180 two-step networks are kept; variant decoding is unchanged (0.71).
- **Decoders:**
  - One balanced subset of networks, with each variant contributing as many as the smallest variant has.
  - Stratified 5-fold cross-validation; logistic regression (L2, C = 0.1) on z-scored features.
  - Scored by balanced accuracy; chance is 1 / number of classes.
  - 1,000 label shuffles. Every confusion-matrix cell is tested, with FDR correction applied
    separately to the diagonal and to the off-diagonal cells.
- **Encoding (section 10):**
  - Per-unit OLS on ±1-coded regressors, fitted separately on even and odd sessions.
  - Coding strength is tested against 0 with a Wilcoxon test within each variant.
  - Kruskal-Wallis tests across variants, with FDR correction.
- **Main settings (Patrick, 8 Dec):**
  - lr 0.01, BG lr ratio 1, batch 1.
  - Gamma: 0 for the bandit, 0.5 for the 2AFC, 0.9 for the two-step.
  - 30 networks per variant, trained to a plateau.
  - Main results: two-step `30_11_26_two_step_reference`; bandit `01_12_26_bandit_reversal/gamma0`;
    2AFC `04_12_26_2afc_batch1_long`. The last two are being filled to 30 seeds.
- **Test sessions (Patrick, 9 Dec):** new jobs use `checkpoint_episodes` 50 and a final test of 300 sessions
  (`n_episodes`). Finished jobs are re-tested on 300 with `scripts/retest.py --sessions 300`, then plotted with
  `scripts/plot.py --tests retest_sampled_300_sessions`. Notebook re-tests use 300 sessions.
- **Names: no full stops in file or folder names (Patrick, 9 Dec);** use underscores, e.g.
  `decoding_test_reward_0_63`.
- **Checkpoint test reward on the two-step reads about 0.02 high:** the 10 fixed test sessions are easy
  (LOG 9 Dec 11:40).
- **Plots comparing variants:** tick/cross feature table under the x axis,
  `cogreps.variant_axis.variant_table`.
- **Search variants from round 2 on:** PFC (no obs pred), PFC, PFC-BG on every task.

## Key findings so far

- **Two-step:**
  - Variant decodable at 0.71 balanced accuracy (chance 0.17, 20 networks per variant).
  - Design factors decodable at 0.94-1.00.
- **Bandit (gamma 0):**
  - Variant decodable at 0.50 (10 networks per variant).
  - RL-trained PFCs code choice more strongly; PFCs trained by SSL alone code the previous reward
    more strongly.
- **2AFC batch 8:**
  - Variant decodable at 0.38 (p = 0.003, 8 networks per variant).
  - Rule x stimulus is coded strongly only in the PFC-only variants (0.21-0.29 vs 0.06-0.09; q < 0.001).
- **2AFC batch 1:**
  - Not decodable (0.25, p = 0.25).
  - Only 4 networks per variant in two variants, and 12 half-solved networks.
- **Search round 1:**
  - Two-step: best at gamma 0.9, lr 0.003-0.01, batch 1-4 (reward 0.65). Gamma 0.97 and batch 16
    hurt. At lr 0.01 PFC-BG levels off lower than at 0.003.
  - 2AFC: lr 0.01 is best and at the top of the range, so round 2 adds 0.02 and 0.03.

## Open requests

### For Claude Code
- [ ] Start and monitor the queued jobs when Patrick asks. Log the start and finish in LOG.md.

### For the analysis chat
- [x] Build updated (no balancing, cross-validated RDMs, `variant_table`, main folders); two-step run (LOG 20:40).
- [x] Bandit decoding notebook run on 30 seeds (LOG 21:30).
- [ ] Running in Claude Code (9 Dec): 300-session re-tests and replots of two-step and bandit; then the notebooks
      `09_12_26_decoding_two_step_reference_0_60_all` (8 variants at 0.60), `..._final` (8 variants, end of
      training), and the two-step and bandit main notebooks again (300-session re-tests). LOG 9 Dec 13:00.
- [ ] 2AFC decoding notebook, Thu 10 Dec after the job ends:
      `cd nb && PYTHONPATH=.. ~/miniforge3/envs/cogtasks/bin/python build/run_nb.py 08_12_26_decoding_2afc_batch1_long.ipynb`
      (outside the sandbox). Recheck the 0.65 target against the 6.4M curves first.
- [ ] Cross-task figure (variant decodability, shared factors choice / outcome / previous reward, RDM similarity
      between variants; normalised to chance, with nulls, `variant_table` axes): layout proposed to Patrick,
      build after his OK.
- [ ] When the bandit BG x5 job finishes: compare it with `gamma0/` (learning, reward, reversal
      measures). Then recommend whether 5x becomes the default.
- [ ] When the 2AFC batch-1 long job finishes: compare it with `30_11_26_2afc_nowrong/batch1` and
      `batch8` (`scripts/compare_jobs.py`, command in its run.sh). Gamma differs from batch1 (0.5 vs 0).
- [ ] Two-step search plots: use `--where training.batch_size=1` (see LOG 17:41).
- [x] Round-2 search summary and settings confirmation: LOG 19:00.

### For Patrick
- [ ] Empty `_to_delete/`.

## Open questions and ideas (not started)

- **More trials instead of discarding them:** record 200 test sessions instead of 20, with
  `MIN_PER_HALF = 50`, keeping only the analysed steps.
  - 200 sessions reach 50 per half in 94-100% of networks.
  - Some 2AFC networks never produce some condition (11 in batch 1, 1 in batch 8).
- **Defining learners statistically:** a test against chance alone is too lenient.
  - With 5,000 test trials, 0.52 vs 0.50 passes.
  - Better: require the lower confidence bound to clear the learned level, or a baseline such as
    Q-learning. Compute chance per task with a random policy.
- **Power:**
  - 2AFC batch 1 has 4 networks in two variants.
  - Off-diagonal confusion tests have little power at 10 networks per variant.
  - More seeds would help both.
- **Stability:** single-split decoding moves by about 0.05 between random fold splits. Repeating
  the fold split would steady it.

- 9 Dec 13:35 (code): two-step decoding matched on training reward done: `decoding_train_reward_0_6` (all 8), `decoding_train_reward_0_62` (6), `decoding_final`. Re-tests skipped there; 300-session re-tests still to run (LOG 9 Dec 13:35).
