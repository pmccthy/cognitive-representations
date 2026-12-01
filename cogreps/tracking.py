"""
Live logging of training runs to Weights & Biases (wandb), for scripts/train.py.
Author: patrick.mccarthy@dpag.ox.ac.uk

Turned on by a "wandb" section in a job's config (absent: nothing is logged):
    "wandb": {"project": "cogreps", "entity": null, "group": null, "tags": [],
              "mode": "online", "log_every": 10}
    project   W&B project; put jobs you want to compare (e.g. a hyperparameter search) in one
    entity    W&B user or team (null: your default)
    group     runs are grouped by this (null: the results folder below results/, e.g.
              "29_11_26_2afc_fix/two_step_stable"; a hyperparameter search sets it to the
              search's name, so all its conditions are one group)
    mode      "online", "offline" (saved in <out>/wandb/, upload later with `wandb sync`) or
              "disabled"
    log_every training measures are averaged over and logged every this many updates
Install and log in once, in the cogtasks environment: pip install wandb; wandb login.

Each network (variant x seed) is one W&B run, named <variant>_seed<n>, with job type <variant>
and tags: the variant, its plot label (e.g. "PFC-BG") and the task, plus any in the config's
"tags". Filter runs by a tag to see all seeds of one model.
Logged against "update", and "trials" (training trials so far, over all episodes of each update:
the x-axis to compare runs with different batch sizes or episode lengths; choose it in a panel's
x-axis setting):
    train/reward_per_trial, train/trials_per_episode, train/<loss term>  every log_every updates
    test/<measure>   at each checkpoint (checkpoint_every): frozen-weight test sessions, e.g.
                     test/reward, test/correct, test/mb_index (two-step), test/inference (TwoAFC),
                     test/regret (bandit)
End-of-run values, final/<name>, written once when a network finishes (one number per run,
so they appear in the runs table, parallel coordinates, bar and scatter panels and the heatmap
chart, not in line charts against update, which show "no data" for them): every measure in the
job's summary.csv (final/test_reward, final/mb_index or final/test_inference,
final/updates_to_learn, final/plateau_reward, final/updates_to_plateau, final/trials_to_learn,
final/trials_to_plateau, final/gain_last_quarter, final/greedy_*, ...), plus
    final/learned   1 if the final test reward is above learned_level, else 0 (its mean over a
                    group of runs is the success rate)
    final/lost      1 if it was above learned_level at a checkpoint but isn't at the end
    final/outcome   "learned", "learned, then lost it" or "never learned" (as learning_outcomes.csv)
A measure that is undefined for a run (e.g. updates_to_plateau of one that never learned) is
left out, so group means cover only the runs that have it.
Run config: the variant, its label, the seed, the job (its results folder below results/), and
every setting flattened to one level,
so hyperparameters can be grouped and plotted against by name: the model and agent settings by
their own names (hidden_size, lr, lr_bg, gamma, clip_grad, ...), loss weights as w_<term>, task
settings as task_<name>, and training settings by name (batch_size, n_updates, ...).

Comparing hyperparameters in W&B: in the runs table, "Group" by a setting (e.g. lr_bg) to see
each final/ value averaged over that group's runs (final/learned -> success rate); add a Parallel
coordinates panel (settings -> final/learned, final/updates_to_plateau, final/mb_index), or a heatmap of a summary
value over two settings with the custom chart in scripts/wandb_heatmap.json. Panels show runs as
they finish, so they fill in while a job runs.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .variants import display_name

SECTIONS_BY_NAME = ("model", "agent")  # settings logged by their own names


def run_config(config, settings, variant, seed, group):
    """The run's settings, flattened to one level (see the module docstring)."""
    flat = {"variant": variant, "label": display_name(variant), "seed": seed, "job": job_group(config),
            "task": config["task"].get("name", "two_step")}

    def add(key, value):
        if key in flat and flat[key] != value:
            raise ValueError(f"two settings would both be logged as {key!r}")
        flat[key] = list(value) if isinstance(value, tuple) else value

    for section in SECTIONS_BY_NAME:
        for k, v in settings[section].items():
            add(k, v)
    for k, v in settings["loss_weights"].items():
        add(f"w_{k}", v)
    for k, v in config["task"].items():
        if k != "name":
            add(f"task_{k}", v)
    for k, v in config["training"].items():
        if k not in ("seeds", "workers"):
            add(k, v)
    return flat


def run_tags(config, variant):
    """Tags to filter runs by: the variant, its plot label and the task, then the config's own.
    W&B allows 64 characters per tag."""
    tags = [variant, display_name(variant), config["task"].get("name", "two_step"),
            *(config.get("wandb", {}).get("tags") or [])]
    return list(dict.fromkeys(t[:64] for t in tags))


def job_group(config):
    out = Path(config["out"])
    parts = out.parts[out.parts.index("results") + 1:] if "results" in out.parts else out.parts[-2:]
    return "/".join(parts)


def check_setup(config):
    """In the main process, before training: wandb is installed and (online) logged in."""
    settings = config.get("wandb")
    if not settings or settings.get("mode", "online") == "disabled":
        return
    try:
        import wandb
    except ImportError:
        raise SystemExit('The config has a "wandb" section but wandb isn\'t installed: '
                         "pip install wandb, then wandb login (or remove the section)")
    if settings.get("mode", "online") == "online":
        wandb.login()  # asks for the API key the first time; then uses the saved one
    entity = settings.get("entity")
    print(f"Logging to W&B: project {settings.get('project', 'cogreps')}"
          f"{f' ({entity})' if entity else ''}, group {settings.get('group') or job_group(config)}")


class Tracker:
    """Logs one training run to W&B; does nothing if the config has no "wandb" section, or if
    W&B can't start (training carries on either way)."""

    def __init__(self, config, settings, variant, seed):
        self.run = None
        options = config.get("wandb")
        if not options or options.get("mode", "online") == "disabled":
            return
        self.log_every = options.get("log_every", 10)
        self.batch_size = config["training"]["batch_size"]
        self.buffer, self.trials = [], 0.0
        os.environ.setdefault("WANDB_SILENT", "true")  # keep the job's log readable
        try:
            import wandb
            group = options.get("group") or job_group(config)
            out = Path(config["out"])
            out.mkdir(parents=True, exist_ok=True)
            self.run = wandb.init(
                project=options.get("project", "cogreps"), entity=options.get("entity"),
                # continued training (training "extend"): a separate run in the same group, logged
                # from the update it starts at, so it carries on the first run's curves
                group=group, job_type=variant,
                name=f"{variant}_seed{seed}" + ("_extended" if config["training"].get("extend") else ""),
                tags=run_tags(config, variant) + (["extended"] if config["training"].get("extend") else []),
                mode=options.get("mode", "online"),
                dir=str(out), config=run_config(config, settings, variant, seed, group),
                reinit="create_new")
            self.run.define_metric("update")
            self.run.define_metric("trials")
            for prefix in ("train", "test"):
                self.run.define_metric(f"{prefix}/*", step_metric="update")
        except Exception as error:  # never let logging stop training
            print(f"W&B logging is off for {variant}_seed{seed}: {error!r}", flush=True)
            self.run = None

    def update(self, row):
        """Called with every training update's history row; logs means every log_every."""
        if self.run is None:
            return
        self.buffer.append(row)
        self.trials += row["trials_per_episode"] * self.batch_size
        if len(self.buffer) >= self.log_every:
            keys = [k for k in self.buffer[0] if k != "update"]
            means = {f"train/{k}": float(np.mean([r[k] for r in self.buffer])) for k in keys}
            self.run.log({"update": row["update"] + 1, "trials": self.trials, **means})  # updates done
            self.buffer = []

    def checkpoint(self, n_done, measures):
        if self.run is None:
            return
        tests = {f"test/{k.removeprefix('test_')}": v for k, v in measures.items() if _number(v)}
        self.run.log({"update": n_done, "trials": self.trials, **tests})

    def finish(self, summary, checkpoints, level, failed=False):
        if self.run is None:
            return
        if not failed:
            reward = summary.get("test_reward")
            final_ok = _number(reward) and reward > level
            rewards = pd.Series([c.get("test_reward") for c in checkpoints], dtype=float)
            if rewards.notna().any():  # smoothed over 3 checkpoints, as learning_outcomes
                ever = rewards.rolling(3, center=True, min_periods=1).mean().max() > level
            else:
                ever = _number(summary.get("updates_to_learn"))
            outcome = "learned" if final_ok else "learned, then lost it" if ever else "never learned"
            final = {k: v for k, v in summary.items()
                     if k not in ("agent", "seed", "commit") and (_number(v) or isinstance(v, str))}
            final.update(learned=int(final_ok), lost=int(ever and not final_ok), outcome=outcome)
            self.run.summary.update({f"final/{k}": v for k, v in final.items()})
        self.run.finish(exit_code=1 if failed else 0)
        self.run = None


def _number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and np.isfinite(v)
