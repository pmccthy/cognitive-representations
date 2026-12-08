# cognitive-representations

Do representations of cognitive tasks in RNNs carry a signature of how they were learned:
reinforcement learning (RL, A2C), self-supervised next-observation prediction (SSL), or both?
`OVERVIEW.md` has the original plan (it is gitignored). Patrick McCarthy (DPAG, Oxford) owns the project.

## Two Claude sessions share this repo

- **Claude Code** (a terminal on Patrick's Mac, in this repo): code changes, job configs,
  launching and monitoring training jobs and hyperparameter searches, git.
- **The analysis chat** (claude.ai, project "SSL-RL-RNNs", with the Claude Science plugin): reads
  results, runs and writes the decoding notebooks, interprets the findings. It reaches this repo
  through the Claude desktop app's folder bridge, so it can read and write files here, but it cannot
  run the `cogtasks` environment on the Mac and cannot delete files (it moves them to `_to_delete/`).

They talk through two files in `notes/`; read both at the start of a session and update them
before ending one:

- `notes/STATUS.md`: the current state, rewritten in place. Jobs (queued, running, done), the
  current defaults and decisions, open questions, and requests for the other side
  ("For Claude Code", "For the analysis chat", "For Patrick"). Keep it short and current: move
  finished items out of it into the log.
- `notes/LOG.md`: append-only, newest at the bottom. One entry per piece of work:
  `### YYYY-MM-DD HH:MM, <code | analysis | Patrick>: <title>`, then what was done, the files and
  results folders involved, the key numbers, and anything the other side needs to do. Never edit
  another side's entries; correct them with a new entry.

When you finish something the other side asked for, tick it off in STATUS.md and say so in LOG.md.
Before editing a file the other side may also be editing (`cogreps/decoding.py`, the notebooks,
`scripts/make_search.py`), check `git status` / `git diff` and note the change in LOG.md.
Claude Code makes the git commits (git can't work from the analysis chat's bridge).

## Environment

    conda activate cogtasks          # environment.yml; Python, PyTorch, scikit-learn, W&B
    pip install -e .                 # the cogreps package

Run everything from the repo root. Jobs use all cores but one (13 workers on the Mac) and
`caffeinate` keeps the Mac awake. W&B project: `cognitive-representations`.

## Layout

- `cogreps/`: the package.
  - `tasks.py`: TwoStepTask, TwoAFC, TwoArmedBandit.
  - `models.py`, `agents.py`: GRU "PFC" (64 units), optional ReLU "BG" readout layer (16 units),
    policy, value and prediction heads; RNNAgent (A2C plus prediction loss); baseline agents.
  - `variants.py`: the model variants and their display names (below).
  - `training.py`, `evaluation.py`, `tracking.py` (W&B), `losses.py`, `plotting.py`.
  - `activity.py`: performance matching, retesting and recording activity for the decoding
    notebooks.
  - `decoding.py`: balanced, cross-validated decoders with permutation tests (used by the
    notebooks).
- `scripts/`: entry points and one dated folder per job.
  - `train.py --config <config.json> [...]`: trains every variant and seed of one or more configs
    in one pool of workers. Its docstring documents every config setting. Resumable: finished
    networks are skipped. `"extend": true` continues finished runs to a larger `n_updates`.
  - `run_job.sh <job folder>`: trains each `config*.json` in a job folder, then plots it.
  - `make_search.py --search <search.json>`: writes one config per grid combination, plus
    `conditions.csv` and `run.sh`. Its docstring explains the search file (`grid`, `set`,
    `total_trials`, `tag`, `skip`). Searches that share an `out` folder add conditions beside each
    other, and runs with identical settings are skipped, so later rounds only fill in the gaps.
  - `summarise_search.py`, `plot_search.py --results <out> [--where key=value]`: search tables and
    figures (written to `<out>/figures/search`).
  - `plot.py --results <out>`: per-job figures; `record_activity.py`, `retest.py`.
  - Job folders are named `DD_MM_YY_<name>/` with `config*.json` (or `search.json`) and `run.sh`;
    queues of several jobs are `DD_MM_YY_queue*.sh` or `run_all.sh`.
- `results/<job>/` (not in git): `config.json`, `summary.csv`, `checkpoints.csv.gz`, `train.log`,
  `figures/`, `runs/<variant>_seed<k>/` (`model.pt`, `checkpoints.pt`, `summary.json`,
  `history.csv.gz`, `trials.csv.gz`, `checkpoints.csv.gz`). The decoding notebooks add
  `activity_<measure>_<target>/` (recorded activity) and `decoding_<measure>_<target>/` (figures
  and tables, numbered by notebook section).
- `nb/`: notebooks, named `DD_MM_YY_<name>.ipynb`. The decoding notebooks are built by the scripts
  in `nb/build/` (see its README); edit those and rebuild rather than hand-editing four copies.
- `_to_delete/`: files the analysis chat set aside (it cannot delete). Patrick empties it.

## Variants

| Key | Display name | PFC trained by |
|---|---|---|
| `pfc_rl` | PFC (no obs pred) | RL (Wang et al. style) |
| `pfc_nextobs_rl` | PFC | RL + SSL |
| `pfc_readout_rl` | PFC (readout RL, no obs pred) | nothing (untrained core) |
| `pfc_nextobs_bg_obs_rl` | PFC-BG | SSL only; RL trains the BG layer (Blanco-Pozo et al. style) |
| `pfc_nextobs_bg_rl` | PFC-BG (no BG obs) | SSL only; BG layer doesn't see the observation |
| `pfc_nextobs_bg_obs_e2e_rl` | PFC-BG (e2e RL) | RL + SSL |
| `pfc_bg_obs_rl` | PFC-BG (no obs pred) | nothing (untrained core) |
| `pfc_bg_obs_e2e_rl` | PFC-BG (e2e RL, no obs pred) | RL |

The learning-rate settings are `agent.lr` (PFC) and `agent.lr_bg` (the BG group: the readout, i.e. BG
layer, policy and value heads); in searches, `lr_bg_ratio` sets `lr_bg` as a multiple of `lr`.

## Tasks and main jobs

- Two-step: `results/30_11_26_two_step_reference` (8 variants x 30 seeds, gamma 0.9; the two
  untrained-core variants extended to 8,000 updates).
- 2AFC reversal with no reward for wrong choices: `results/30_11_26_2afc_nowrong/{batch1,batch8}`
  (8 variants x 15 seeds, gamma 0, extended to 8,000 updates).
- Reversal bandit (arms 0.8/0.2, swapping every 20-39 trials):
  `results/01_12_26_bandit_reversal/{gamma0,gamma09}` (8 variants x 15 seeds).
- Searches: `results/30_11_26_two_step_search`, `results/30_11_26_2afc_search` (round 1; round 2
  writes into the same folders and into `results/01_12_26_bandit_reversal`).

## Conventions

- Dates in names are the day the job or notebook was made (DD_MM_YY).
- Never edit a finished job's config in place: make a new job folder, or use `"extend": true`.
  `make_search.py` refuses to reuse a condition folder trained with other settings.
- Scripts start with a docstring or comment saying what they do, how to run them and roughly how
  long they take.
- Long jobs: give Patrick the exact command; they are all resumable by rerunning the same command.
