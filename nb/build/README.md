# Building and running the decoding notebooks

The four decoding notebooks in `nb/` share one design. The two-step notebook is the original;
the others are generated from it, and every notebook then gets the same added sections. To change
the analysis, change the scripts here and rebuild all four, rather than editing four notebooks by
hand.

| File | What it does |
|---|---|
| `two_step_base.ipynb` | Patrick's two-step decoding notebook, before any additions: the source for all four |
| `make_task_nbs.py SRC OUT_DIR` | Writes the 2AFC batch 8, 2AFC batch 1 and reversal bandit notebooks from SRC, replacing only the task-specific cells. Each task's settings are in its `TASKS` dict: results folder, matching target and tolerance, conditions, regressors, model RDM terms. |
| `add_sections.py NB [OUT]` | Adds the condition-count plot (section 5), decoding from raw PCs (6b) and the regressor-code table (10). |
| `add_stats.py NB [...]` | Adds trial balancing (5); balanced decoders from `cogreps/decoding.py`, with significance on every confusion-matrix cell (6b, 8, 9); tests against 0 and between variants on the coding plots, and the regressor-correlation plot (10, 11); and the "Methods in brief" cell. Skips notebooks it has already patched. |
| `run_nb.py NB [OUT]` | Runs a notebook's code cells in one namespace and saves their outputs (for machines without nbconvert). Run it from `nb/`, with the repo on `PYTHONPATH`. |

Rebuild all four (from the repo root):

    python nb/build/make_task_nbs.py nb/build/two_step_base.ipynb nb
    cp nb/build/two_step_base.ipynb nb/01_12_26_decoding_two_step_reference.ipynb
    for f in nb/01_12_26_decoding_two_step_reference.ipynb nb/03_12_26_decoding_2afc_nowrong_batch8.ipynb \
             nb/03_12_26_decoding_bandit_reversal_gamma0.ipynb nb/04_12_26_decoding_2afc_nowrong_batch1.ipynb; do
        python nb/build/add_sections.py "$f" && python nb/build/add_stats.py "$f"
    done

Then the two-step notebook's variants (all 8 variants matched at 0.60, and all 8 at the end of training):

    python nb/build/make_two_step_variants.py nb/01_12_26_decoding_two_step_reference.ipynb nb

The main notebooks (8 Dec on) are the two-step, the bandit (`03_12_26_..._gamma0`, now on the 30-seed job) and
`08_12_26_decoding_2afc_batch1_long`; the 3-4 Dec 2AFC no-wrong notebooks are kept as run and not rebuilt
(`make_task_nbs.py` builds only the tasks in `BUILD`). Replace `03_12_26_decoding_2afc_nowrong_batch8.ipynb` and
`04_12_26_decoding_2afc_nowrong_batch1.ipynb` in the loop above with `08_12_26_decoding_2afc_batch1_long.ipynb`.

Run them outside Claude Code's sandbox (it blocks the semaphores process pools need). Run one (about 10 minutes on 2 cores; most of it is re-testing the chosen checkpoints, which
`RETEST_SESSIONS = 0` skips):

    cd nb && PYTHONPATH=.. python build/run_nb.py 03_12_26_decoding_bandit_reversal_gamma0.ipynb

or open it in Jupyter. Figures and tables go to `results/<job>/decoding_<measure>_<target>/`.
The recorded activity is reused from `activity_<measure>_<target>/` unless `RECORD_AGAIN = True`.

For a new task or job, add an entry to `TASKS` in `make_task_nbs.py`, with its own notebook
name, results folder and conditions.
