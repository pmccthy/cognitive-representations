"""
Train RNN variants and baseline agents on a task (the two-step task or the TwoAFC), with every
setting taken from a JSON config file.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/train.py --config scripts/24_11_26_two_step_bp/config.json
    python scripts/train.py --config <config> <config> ...  # several, sharing one pool of workers
    python scripts/train.py --config <config> --dry-run    # show resolved settings only
    python scripts/train.py --config <config> --workers 4
(scripts/train_two_step.py runs this same script, for older job scripts.)

Config sections (examples: scripts/24_11_26_two_step_bp/config.json, two-step task;
scripts/25_11_26_2afc_bp_long/config_p08.json, TwoAFC):
    out           results folder
    task          "name": "two_step", "2afc" or "bandit" (default two_step), and the task's
                  arguments (TwoStepTask, TwoAFC or TwoArmedBandit in cogreps/tasks.py).
                  two_step: block_len is [low, high], inclusive; training episodes last n_steps,
                  or end after n_trials completed trials if set.
                  2afc: training episodes last n_trials trials; p_stim1 is a probability or a
                  [low, high] range sampled per session.
                  bandit: the dependent two-armed bandit of Wang et al. (2016); training
                  episodes last n_trials trials; p_left is "uniform", a probability, or a list
                  of values, drawn per session ([0.1, 0.9] is their easy task); block_len
                  [low, high] (or p_reversal) swaps the arms within sessions, a probabilistic
                  reversal task (e.g. p_left [0.2, 0.8] with continuous sessions).
    model         ModelConfig settings for every variant (cogreps/models.py), e.g. core,
                  hidden_size, readout_hidden, n_back (the RNN sees only its last n_back inputs
                  at each step, as in Blanco-Pozo et al.'s code; default 30; null = it runs through
                  the whole episode) and predict_via (how the action just taken reaches the
                  prediction heads: "core", the default, an extra RNN step given the action with
                  the observation blanked; or "readout", concatenated at the heads). Unset
                  settings take ModelConfig's defaults.
    agent         RNNAgent defaults for every variant: inputs, gamma, lr (PFC), lr_bg (BG; null =
                  one learning rate for the whole model), bootstrap (add the value of the next
                  state to the returns of cut-off episodes), clip_grad (maximum gradient norm
                  per parameter group, default 1.0; null = no clipping), obs_loss (next-
                  observation prediction loss: "cross_entropy", the default, or "mse" on the
                  predicted probabilities) and history_trials for the "history" input of the
                  feedforward control
    loss_weights  actor, critic and entropy weights for every variant. The critic term is
                  0.5 x mean squared error, so critic = 2 weighs the squared error equally with
                  the actor term.
    training      n_updates, batch_size (episodes per update), continuous (each update's episodes
                  continue the previous update's sessions instead of starting new ones),
                  checkpoint_every (test the network every this many updates; null = only after
                  training), save_checkpoints (also save the weights at each checkpoint),
                  seeds (a count or a list),
                  workers (null = all CPU cores but one), learned_level (smoothed reward per
                  trial that counts as learned; random choices earn 0.5 in the two-step task
                  and 0.5 x (p_reward + p_reward_wrong) in the TwoAFC),
                  extend (true: continue the finished runs of these variants and seeds in `out`
                  from where they stopped up to n_updates in all, in the same folders; see
                  "Continuing training" below)
    evaluation    frozen-weight test sessions: n_episodes, their length (two_step: n_steps,
                  and optionally n_trials to end each after that many trials; 2afc: n_trials),
                  first seed, checkpoint_episodes (sessions per test at a checkpoint;
                  default 10), and greedy_test (true: test each network again on the same
                  sessions taking its most likely action instead of sampling; measures saved
                  as greedy_*)
    variants      names from cogreps/variants.py
    overrides     per-variant changes, e.g. {"pfc_rl": {"agent": {"lr": 0.003}, "model": {...},
                  "loss_weights": {...}}}
    baselines     name: {"class": ..., and its arguments}. two_step: TwoStepInference,
                  TwoStepModelBased, TwoStepModelFree; 2afc: TwoAFCInference, QLearner
    wandb         optional: log every run live to Weights & Biases, e.g. {"project": "cogreps"}
                  (training reward and losses, checkpoint tests, and final measures and learning
                  outcome; see cogreps/tracking.py for the settings and what is logged)

Each variant's settings are resolved in this order, later entries winning:
    model:         config `model`  ->  the variant's model settings (cogreps/variants.py)  ->  `overrides`
    agent:         config `agent`  ->  the variant's inputs and learning rates, if it sets them  ->  `overrides`
    loss weights:  the variant's weights  ->  config `loss_weights`  ->  `overrides`
so the settings that define a variant (readout, gradient flow, prediction heads) are kept and the
rest come from the config. --dry-run prints the result for every variant.

Saves, in the config's `out` folder:
    config.json             the config. A rerun into the same folder must use the same task,
                            training and evaluation settings, and give each variant already
                            there the same resolved settings; seeds, variants and workers may
                            change (to add runs).
    resolved_variants.json  every variant's resolved settings, in full (defaults included)
    provenance/<date_time>/ for each invocation: the config, this script, a copy of the cogreps
                            package, git.json (commit, uncommitted files) and git_diff.patch
                            (uncommitted changes to tracked files), and the command line
    runs/<variant>_seed<n>/ one folder per trained agent: model.pt, optimizer.pt (to continue
                            training), summary.json (includes the
                            commit), history.csv.gz (every update), trials.csv.gz (test trials),
                            and with checkpoint_every: checkpoints.csv.gz (test measures at each
                            checkpoint) and checkpoints.pt (weights at each, if save_checkpoints)
    summary.csv             one row per agent (variant x seed), plus the baselines
    history.csv.gz          all agents' training histories combined
    test_trials.csv.gz      all agents' test trials combined (including the baselines)
    checkpoints.csv.gz      all agents' checkpoint tests combined (with checkpoint_every)
Test measures (summary.csv): see evaluate_two_step and evaluate_2afc in cogreps/evaluation.py
(with evaluation greedy_test, also greedy_* for the RNNs: the same measures with greedy actions).
With checkpoint_every, summary.csv also has plateau_reward, updates_to_plateau and
gain_last_quarter (see saturation in cogreps/evaluation.py). trials_to_learn and trials_to_plateau
are the training trials (over all episodes of each update) before updates_to_learn and
updates_to_plateau: comparable across batch sizes and episode lengths.
Continuing training: a config with "extend": true and a larger n_updates, the same `out` and
otherwise the same task, training and evaluation settings, continues each finished run of its
variants and seeds from its saved weights (model.pt) to n_updates in all. Its history,
checkpoint tests and checkpoint weights are extended in place, and it is tested again at the end
(its summary.json is replaced; n_updates in it says how many updates it has had). The optimiser's
state is restored if the run saved it (optimizer.pt, saved by every run from 01/12/26); runs
from before then restart Adam with the learning rates raised from 0 over the first 100 updates,
as fresh Adam statistics would otherwise make the first steps large. Sessions restart (the task
and network state at the end of the first part aren't saved). The results folder's config.json
is kept as it was; each extension's config is saved in extensions/<date_time>_config.json and
in provenance/. Runs whose training diverged aren't continued.

If a run's training diverges (non-finite loss or gradients), it stops there and is saved with
diverged_at_update and diverged_because in its summary, its checkpoints up to then, and a test
of its last good weights. Any other error in a run is reported at the end and the run isn't
saved, so rerunning the same command retries it; the other runs carry on either way.
Plot the results with scripts/plot.py --results <out>, which runs the plotting script for the
config's task (scripts/18_11_26_plot_two_step_variants.py or scripts/10_11_26_plot_2afc_variants.py).

Setting up a job, on any task: make a folder scripts/<date>_<name>/ with one or more config*.json
(one per condition, e.g. per reward probability) and a run.sh that calls scripts/run_job.sh,
which trains with each config and then plots (copy one from an existing job folder).

Resumable: agents whose folder in runs/ is complete are skipped, so an interrupted job can be
restarted with the same command, and seeds or variants can be added to the config later.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cogreps import agents
from cogreps.agents import RNNAgent
from cogreps.evaluation import (LEGACY_NAMES, STAY_CONDITIONS, TRIAL_COLUMNS, evaluate_2afc,
                                evaluate_bandit, evaluate_two_step, saturation, updates_to_learn)
from cogreps.tasks import TwoAFC, TwoArmedBandit, TwoStepTask
from cogreps.tracking import Tracker, check_setup
from cogreps.training import train_rnn
from cogreps.variants import VARIANTS, full_settings, renamed

REPO = Path(__file__).resolve().parents[1]

# What differs between tasks: the environment, its tests, baselines, chance level, and plots
TASKS = {
    "two_step": dict(
        env=TwoStepTask, evaluate=evaluate_two_step, trial_columns=TRIAL_COLUMNS,
        baselines=("TwoStepInference", "TwoStepModelBased", "TwoStepModelFree"),
        chance=lambda task: 0.5,
        measures=["test_reward", "test_correct", "test_steps_per_trial", "test_trials",
                  *STAY_CONDITIONS, "reward_effect", "mb_index"],
        key_measure=("mb_index", "model-based index"),
        plot="scripts/18_11_26_plot_two_step_variants.py"),
    "2afc": dict(
        env=TwoAFC, evaluate=evaluate_2afc,
        trial_columns=["trial", "stimulus", "rule", "action", "correct_action", "reward"],
        baselines=("TwoAFCInference", "QLearner"),
        chance=lambda task: 0.5 * (task.get("p_reward", 1.0) + task.get("p_reward_wrong", 0.0)),
        measures=["test_reward", "test_correct", "test_inference"],
        key_measure=("test_inference", "inference"),
        plot="scripts/10_11_26_plot_2afc_variants.py"),
    "bandit": dict(
        env=TwoArmedBandit, evaluate=evaluate_bandit,
        trial_columns=["trial", "rule", "p_left", "action", "correct_action", "reward", "regret",
                       "trials_since_reversal"],
        # TwoAFCInference: the ideal observer when the arms keep two fixed probabilities and swap
        baselines=("BanditBayes", "QLearner", "TwoAFCInference"),
        chance=lambda task: 0.5,  # random choices, whatever p_left is
        measures=["test_reward", "test_correct", "test_correct_late", "test_regret", "test_win_stay",
                  "test_lose_shift", "test_correct_after_reversal"],
        key_measure=("test_regret", "regret"),
        plot="scripts/10_11_26_plot_2afc_variants.py"),
}
# Config entries that may change between runs into the same results folder. The settings that
# make up each variant (model, agent, loss_weights, overrides) are compared once resolved
# instead, variant by variant (see check_resolved), so that how they're written can change.
CHANGEABLE = [("training", "seeds"), ("training", "workers"), ("training", "extend"), ("variants",),
              ("model",), ("agent",), ("loss_weights",), ("overrides",), ("wandb",)]


# ---------------------------------------------------------------------- config

def load_config(path):
    config = json.loads(Path(path).read_text())
    missing = {"out", "task", "model", "agent", "loss_weights", "training", "evaluation",
               "variants", "baselines"} - set(config)
    if missing:
        raise SystemExit(f"{path} is missing sections: {sorted(missing)}")
    config.setdefault("overrides", {})
    config["overrides"] = config["overrides"] or {}
    renamed(config["model"], config["agent"])  # old setting names
    for override in config["overrides"].values():
        renamed(override.get("model"), override.get("agent"))
    unknown = [v for v in config["variants"] + list(config["overrides"]) if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants in {path}: {unknown} (see cogreps/variants.py)")
    return config


def seed_list(seeds):
    return list(range(seeds)) if isinstance(seeds, int) else list(seeds)


def task_name(config):
    name = config["task"].get("name", "two_step")
    if name not in TASKS:
        raise SystemExit(f"Unknown task {name!r}: use one of {list(TASKS)}")
    return name


def task_settings(config):
    """The task's arguments (ranges as tuples), without its name."""
    task = {k: v for k, v in config["task"].items() if k != "name"}
    for key in ("block_len", "p_stim1"):
        if isinstance(task.get(key), list):
            task[key] = tuple(task[key])
    return task


def make_env_fn(config):
    """A function returning a new training environment."""
    name, task = task_name(config), task_settings(config)
    if name in ("2afc", "bandit"):  # these need telling that episodes are chunks of a session
        task["continuous"] = config["training"].get("continuous", False)
    return partial(TASKS[name]["env"], **task)


def evaluation_settings(config, checkpoint=False):
    """Arguments for the task's evaluate function (fewer sessions at checkpoints)."""
    evaluation = {k: v for k, v in config["evaluation"].items()
                  if k not in ("checkpoint_episodes", "greedy_test")}
    if checkpoint:
        evaluation["n_episodes"] = config["evaluation"].get("checkpoint_episodes", 10)
    return evaluation


def resolve_variant(name, config):
    """Every setting for one variant, in the order described in the module docstring."""
    spec = VARIANTS[name]
    override = config["overrides"].get(name, {}) or {}
    model = {**config["model"], **spec["model"], **override.get("model", {})}
    agent = dict(config["agent"])
    if "inputs" in spec:
        agent["inputs"] = spec["inputs"]
    agent.update(spec.get("lr", {}))
    agent.update(override.get("agent", {}))
    weights = {**spec["weights"], **config["loss_weights"], **override.get("loss_weights", {})}
    return full_settings({"model": model, "agent": agent, "loss_weights": weights})


def comparable(config, extend=False):
    """The config without the entries that may change between runs into the same folder (and,
    when extending runs, the number of updates)."""
    config = copy.deepcopy(config)
    config["task"].setdefault("name", "two_step")  # configs saved before tasks were named
    for keys in CHANGEABLE + ([("training", "n_updates")] if extend else []):
        section = config
        for key in keys[:-1]:
            section = section.get(key, {})
        section.pop(keys[-1], None)
    return config


def check_resolved(out, resolved):
    """Refuse to add runs of a variant whose settings differ from those of its runs already in
    `out`. Returns every variant's settings to save: those already there and the new ones."""
    path = out / "resolved_variants.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved = {name: full_settings(s, saved=True) for name, s in saved.items()}
    differ = []
    for name, settings in resolved.items():
        if name in saved and saved[name] != settings:
            diff = {part: {k: (saved[name][part].get(k), settings[part].get(k))
                           for k in set(saved[name][part]) | set(settings[part])
                           if saved[name][part].get(k) != settings[part].get(k)}
                    for part in settings}
            differ.append(f"  {name}: " + "; ".join(f"{k}: was {a!r}, now {b!r}"
                                                    for part in diff.values() for k, (a, b) in part.items()))
    if differ:
        raise SystemExit(f"{out} holds runs of these variants with different settings (see {path}):\n"
                         + "\n".join(differ) + "\nUse another `out`, or set these in the config "
                         "(e.g. under `model`) to match the saved runs.")
    return {**saved, **resolved}


def make_agent(settings, env, seed):
    agent_kwargs = dict(settings["agent"])
    agent_kwargs["inputs"] = tuple(agent_kwargs["inputs"])
    model = dict(settings["model"], predict=tuple(settings["model"]["predict"]))
    return RNNAgent(env, model=model, weights=settings["loss_weights"], seed=seed, **agent_kwargs)


# ---------------------------------------------------------------------- provenance

def git(*args):
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def record_provenance(out, config_path):
    """Save everything needed to reproduce this invocation. Returns the git commit."""
    folder = out / "provenance" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    shutil.copy(config_path, folder / "config.json")
    shutil.copy(__file__, folder / Path(__file__).name)
    shutil.copytree(REPO / "cogreps", folder / "cogreps",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))

    commit = (git("rev-parse", "HEAD") or "unknown").strip()
    status = (git("status", "--porcelain") or "").splitlines()
    diff = git("diff", "HEAD") or ""
    info = {"commit": commit, "branch": (git("rev-parse", "--abbrev-ref", "HEAD") or "").strip(),
            "uncommitted_changes": bool(status), "status": status,
            "command": " ".join([sys.executable, *sys.argv]), "time": datetime.now().isoformat()}
    (folder / "git.json").write_text(json.dumps(info, indent=2))
    if diff:
        (folder / "git_diff.patch").write_text(diff)
    if status:
        print(f"Note: the repo has uncommitted changes; they are saved in {folder}/ "
              "(git_diff.patch, and a copy of cogreps/). Commit first for a clean record.")
    return commit, bool(status)


# ---------------------------------------------------------------------- one training run

def train_one(variant, seed, settings, config, out, commit, dirty):
    torch.set_num_threads(1)  # runs are parallel across processes instead
    tracker = Tracker(config, settings, variant, seed)  # live logging to W&B, if configured
    try:
        return _train_one(variant, seed, settings, config, out, commit, dirty, tracker)
    except BaseException:
        tracker.finish({}, [], 0, failed=True)
        raise


def _train_one(variant, seed, settings, config, out, commit, dirty, tracker):
    start = time.time()
    task, training = task_settings(config), config["training"]
    spec = TASKS[task_name(config)]
    make_env = make_env_fn(config)
    agent = make_agent(settings, make_env(), seed)
    run_dir = out / "runs" / f"{variant}_seed{seed}"

    # Tests part-way through training (frozen weights, the same sessions every time)
    checkpoints, weights = [], {}

    # Continuing a finished run (training "extend"): its weights, history and checkpoints so far
    start_update, warmup, earlier, minutes_before = 0, 0, None, 0.0
    if training.get("extend") and (run_dir / "summary.json").exists():
        earlier = pd.read_csv(run_dir / "history.csv.gz").drop(columns=["agent", "seed"], errors="ignore")
        start_update = len(earlier)
        agent.model.load_state_dict(torch.load(run_dir / "model.pt"))
        if (run_dir / "optimizer.pt").exists():
            agent.optimizer.load_state_dict(torch.load(run_dir / "optimizer.pt"))
        else:
            warmup = 100  # fresh Adam statistics: raise the learning rates gradually
        if (run_dir / "checkpoints.csv.gz").exists():
            checkpoints = (pd.read_csv(run_dir / "checkpoints.csv.gz")
                           .drop(columns=["agent", "seed"], errors="ignore").to_dict("records"))
        if (run_dir / "checkpoints.pt").exists():
            weights = torch.load(run_dir / "checkpoints.pt")
        minutes_before = json.loads((run_dir / "summary.json").read_text()).get("minutes") or 0.0
        agent.generator.manual_seed(seed + 1_000_003 * start_update)  # new action samples too
        tracker.trials = float(earlier.trials_per_episode.sum() * training["batch_size"])

    def checkpoint(n_done, agent):
        training_rng = agent.generator  # tests use their own random numbers, so training is unchanged
        agent.generator = torch.Generator().manual_seed(seed)
        measures, _ = spec["evaluate"](agent, task, **evaluation_settings(config, checkpoint=True))
        agent.generator = training_rng
        checkpoints.append({"update": n_done, **measures})
        tracker.checkpoint(n_done, measures)
        if training.get("save_checkpoints"):
            weights[n_done] = {k: v.clone() for k, v in agent.model.state_dict().items()}

    every = training.get("checkpoint_every")
    history = train_rnn(agent, make_env, training["n_updates"], training["batch_size"],
                        seed=seed * 1_000_000, log_every=0,
                        continuous=training.get("continuous", False),
                        checkpoint=checkpoint if every else None, checkpoint_every=every,
                        on_update=tracker.update, start_update=start_update, warmup_updates=warmup)
    diverged_at = history.attrs.get("diverged_at")
    if earlier is not None:
        attrs = dict(history.attrs)
        history = pd.concat([earlier, history], ignore_index=True)
        history.attrs.update(attrs)

    # Test the trained network (if training diverged: its last good weights, if they still work)
    try:
        measures, trials = spec["evaluate"](agent, task, **evaluation_settings(config))
    except RuntimeError:
        if diverged_at is None:
            raise
        measures, trials = {}, pd.DataFrame(columns=spec["trial_columns"])
    if config["evaluation"].get("greedy_test") and measures:
        measures.update(greedy_test(agent, spec, task, config, seed))
    plateau = (saturation(pd.DataFrame(checkpoints), training["learned_level"], chance=spec["chance"](task))
               if checkpoints else {})
    learn_update = updates_to_learn(history, training["learned_level"])
    summary = {
        "agent": variant,
        "seed": seed,
        "n_updates": len(history),
        "updates_to_learn": learn_update,
        "trials_to_learn": trials_by_update(history, training["batch_size"], learn_update + 1),
        "train_reward_last100": history.reward_per_trial.tail(100).mean(),
        **measures,
        **plateau,
        "trials_to_plateau": trials_by_update(history, training["batch_size"],
                                              plateau.get("updates_to_plateau", np.nan)),
        "diverged_at_update": diverged_at,
        "diverged_because": history.attrs.get("diverged_because"),
        "minutes": minutes_before + (time.time() - start) / 60,
        "continued_from_update": start_update or None,
        "commit": commit,
        "uncommitted_changes": dirty,
    }
    for table in (history, trials):
        table["agent"], table["seed"] = variant, seed

    # Save everything for this agent in its own folder; summary.json last, marking it complete
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(agent.model.state_dict(), run_dir / "model.pt")
    torch.save(agent.optimizer.state_dict(), run_dir / "optimizer.pt")
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    history.to_csv(run_dir / "history.csv.gz", index=False)
    trials.to_csv(run_dir / "trials.csv.gz", index=False)
    if checkpoints:
        table = pd.DataFrame(checkpoints).assign(agent=variant, seed=seed)
        table.to_csv(run_dir / "checkpoints.csv.gz", index=False)
    if weights:
        torch.save(weights, run_dir / "checkpoints.pt")
    (run_dir / "summary.json").write_text(json.dumps(summary, default=float))
    tracker.finish(summary, checkpoints, training["learned_level"])
    return summary


def trials_by_update(history, batch_size, n_updates):
    """Trials completed in training (all episodes of each batch) over the first n_updates
    updates: how much experience a network had, comparable across batch sizes and episode
    lengths. NaN if n_updates is NaN (e.g. it never learned)."""
    if n_updates is None or not np.isfinite(n_updates):
        return np.nan
    done = history.trials_per_episode.iloc[:int(n_updates)] * batch_size
    return float(done.sum())


def greedy_test(agent, spec, task, config, seed):
    """The same test sessions with the network taking its most likely action at every step
    instead of sampling from its policy: measures prefixed "greedy_"."""
    agent.greedy, agent.generator = True, torch.Generator().manual_seed(seed)
    try:
        measures, _ = spec["evaluate"](agent, task, **evaluation_settings(config))
    finally:
        agent.greedy = False
    return {f"greedy_{k}": v for k, v in measures.items()}


# ---------------------------------------------------------------------- main

def prepare(config_path):
    """Check a config against its results folder, save the config and provenance, and test the
    baselines. Returns everything the training and combining steps need."""
    config = load_config(config_path)
    resolved = {v: resolve_variant(v, config) for v in config["variants"]}
    task, spec = task_settings(config), TASKS[task_name(config)]

    # Results folder: refuse to mix runs with different settings
    out = Path(config["out"])
    (out / "runs").mkdir(parents=True, exist_ok=True)
    saved = out / "config.json"
    extend = bool(config["training"].get("extend"))
    if extend and not saved.exists():
        raise SystemExit(f'"extend" continues runs in {out}, but there are none there')
    if saved.exists() and comparable(json.loads(saved.read_text()), extend) != comparable(config, extend):
        raise SystemExit(f"{out} holds runs with different task, training or evaluation settings "
                         f"(see {saved}). Use another `out`, or change only seeds, variants or workers"
                         f'{"" if extend else " (or n_updates, with extend)"}.')
    all_resolved = check_resolved(out, resolved)
    if extend:  # the folder's config.json stays as it was; the extension's config is kept beside it
        (out / "extensions").mkdir(exist_ok=True)
        shutil.copy(config_path, out / "extensions" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_config.json")
    elif Path(config_path).resolve() != saved.resolve():  # rerun from the saved copy: nothing to copy
        shutil.copy(config_path, saved)
    (out / "resolved_variants.json").write_text(json.dumps(all_resolved, indent=2))
    commit, dirty = record_provenance(out, config_path)

    # Baselines, on the same test sessions as the networks
    rows, all_trials = [], []
    for name, params in config["baselines"].items():
        params = dict(params)
        cls = params.pop("class")
        if cls not in spec["baselines"]:
            raise SystemExit(f"Baseline {name}: class must be one of {spec['baselines']}")
        Baseline = getattr(agents, cls)
        measures, trials = spec["evaluate"](lambda env: Baseline(env, seed=0, **params), task,
                                            **evaluation_settings(config))
        rows.append({"agent": name, **measures})
        trials["agent"] = name
        all_trials.append(trials)

    jobs = [(v, s) for v in config["variants"] for s in seed_list(config["training"]["seeds"])]
    todo = [j for j in jobs if not (out / "runs" / f"{j[0]}_seed{j[1]}" / "summary.json").exists()]
    if extend:  # also finished runs with fewer updates than n_updates (not those that diverged)
        diverged = []
        for v, s in jobs:
            run_dir = out / "runs" / f"{v}_seed{s}"
            if not (run_dir / "summary.json").exists():
                continue
            summary = json.loads((run_dir / "summary.json").read_text())
            if summary.get("diverged_at_update") is not None:
                diverged.append(f"{v}_seed{s}")
                continue
            done = summary.get("n_updates") or len(pd.read_csv(run_dir / "history.csv.gz", usecols=["update"]))
            if done < config["training"]["n_updates"]:
                todo.append((v, s))
        if diverged:
            print(f"Not continued (training diverged): {' '.join(diverged)}")
    return {"path": config_path, "config": config, "resolved": resolved, "spec": spec, "out": out,
            "commit": commit, "dirty": dirty, "rows": rows, "all_trials": all_trials,
            "n_jobs": len(jobs), "todo": todo}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, nargs="+",
                        help="JSON config file(s). With several (e.g. the conditions of a "
                             "hyperparameter search), all their runs share one pool of workers, "
                             "and each config's results are combined in its own `out` at the end")
    parser.add_argument("--workers", type=int, help="parallel runs (overrides the config)")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved settings and stop")
    args = parser.parse_args()

    if args.dry_run:
        for path in args.config:
            config = load_config(path)
            resolved = {v: resolve_variant(v, config) for v in config["variants"]}
            print(json.dumps({"config": path, "task": config["task"], "training": config["training"],
                              "evaluation": config["evaluation"], "baselines": config["baselines"],
                              "variants": resolved}, indent=2))
        return

    configs = [load_config(path) for path in args.config]
    for config in configs:
        check_setup(config)  # W&B, if the config asks for it
    prepared = [prepare(path) for path in args.config]

    # RNN variants, in parallel: one job per config, variant and seed. The runs with the most
    # updates go first, so the slowest don't start last and leave workers idle.
    first = configs[0]["training"]
    workers = args.workers or first.get("workers") or max(1, (os.cpu_count() or 2) - 1)
    todo = sorted(((job, v, s) for job in prepared for v, s in job["todo"]),
                  key=lambda t: -t[0]["config"]["training"]["n_updates"])
    several = len(prepared) > 1
    for job in prepared:
        training = job["config"]["training"]
        print(f"{job['out']}: {job['n_jobs']} agents requested, {job['n_jobs'] - len(job['todo'])} "
              f"already done, {len(job['todo'])} to train or continue ({training['n_updates']} updates x "
              f"{training['batch_size']} episodes)")
    print(f"Training {len(todo)} agents on {workers} workers...", flush=True)
    if todo:
        failed = []
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            futures = {pool.submit(train_one, v, s, job["resolved"][v], job["config"], job["out"],
                                   job["commit"], job["dirty"]): (job, v, s)
                       for job, v, s in todo}
            for i, future in enumerate(as_completed(futures), 1):
                job, variant, seed = futures[future]
                where = f"{job['out'].name}: " if several else ""
                try:
                    summary = future.result()
                except Exception as error:  # one run's failure shouldn't stop the others
                    failed.append(f"{where}{variant}_seed{seed}")
                    print(f"  [{i}/{len(todo)}] {where}{variant} (seed {seed}): FAILED: {error!r}", flush=True)
                    continue
                if summary["diverged_at_update"] is not None:
                    print(f"  [{i}/{len(todo)}] {where}{variant} (seed {seed}): training DIVERGED at update "
                          f"{summary['diverged_at_update']} (kept the last good weights and the "
                          f"checkpoints before it), {summary['minutes']:.1f} min", flush=True)
                    continue
                key, label = job["spec"]["key_measure"]
                print(f"  [{i}/{len(todo)}] {where}{variant} (seed {seed}): "
                      f"test reward {summary['test_reward']:.3f}, correct {summary['test_correct']:.3f}, "
                      f"{label} {summary[key]:.2f}, {summary['minutes']:.1f} min", flush=True)
        if failed:
            print(f"{len(failed)} runs failed with an error and weren't saved (rerunning the same "
                  f"command retries them): {' '.join(failed)}")

    for job in prepared:
        combine(job, quiet=several)
    if several:
        print(f"\nCombined the results of {len(prepared)} configs, each in its own folder.")


def combine(job, quiet=False):
    """Combine every completed agent in a config's runs/ into its summary files, and print them
    (with quiet, only where they were saved)."""
    out, spec, config = job["out"], job["spec"], job["config"]
    training = config["training"]
    rows, all_trials = list(job["rows"]), list(job["all_trials"])
    if not quiet:
        print("Combining results...")
    histories, all_checkpoints = [], []
    for run_dir in sorted((out / "runs").iterdir()):
        if not (run_dir / "summary.json").exists():
            continue  # incomplete (interrupted) run
        summary = json.loads((run_dir / "summary.json").read_text())
        rows.append({LEGACY_NAMES.get(k, k): v for k, v in summary.items()})  # older runs' names
        histories.append(pd.read_csv(run_dir / "history.csv.gz"))
        all_trials.append(pd.read_csv(run_dir / "trials.csv.gz"))
        if (run_dir / "checkpoints.csv.gz").exists():
            all_checkpoints.append(pd.read_csv(run_dir / "checkpoints.csv.gz").rename(columns=LEGACY_NAMES))
    greedy = [f"greedy_{m}" for m in spec["measures"]
              if any(f"greedy_{m}" in row for row in rows)]  # with evaluation greedy_test
    columns = ["agent", "seed", "n_updates", "updates_to_learn", "trials_to_learn", "train_reward_last100",
               *spec["measures"], *greedy,
               "plateau_reward", "updates_to_plateau", "trials_to_plateau", "gain_last_quarter",
               "diverged_at_update", "diverged_because", "continued_from_update", "minutes", "commit",
               "uncommitted_changes"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    table.to_csv(out / "summary.csv", index=False)
    if histories:
        pd.concat(histories).to_csv(out / "history.csv.gz", index=False)
    if all_trials:
        pd.concat(all_trials).to_csv(out / "test_trials.csv.gz", index=False)
    if all_checkpoints:
        pd.concat(all_checkpoints).to_csv(out / "checkpoints.csv.gz", index=False)
    if quiet:
        print(f"Saved to {out}/")
        return

    shown = ["agent", "seed", "updates_to_learn",
             *[m for m in spec["measures"] if m in ("test_reward", "test_correct", "test_steps_per_trial",
                                                    "reward_effect", "mb_index", "test_inference")]]
    print(f"\nupdates_to_learn: first update with smoothed reward per trial > {training['learned_level']}\n")
    if table.updates_to_plateau.notna().any():
        shown += ["plateau_reward", "updates_to_plateau", "gain_last_quarter"]
    if table.seed.nunique() <= 5:
        print(table[shown].round(3).to_string(index=False))
    else:
        print(table[table.seed.isna()][shown].drop(columns=["seed", "updates_to_learn"])
              .round(3).to_string(index=False))
    rnn = table.dropna(subset=["seed"])
    if rnn.seed.nunique() > 1:
        stats = rnn.groupby("agent")[[c for c in ["updates_to_learn", "test_reward", "test_correct",
                                                  "reward_effect", "mb_index", "test_inference",
                                                  "updates_to_plateau", "gain_last_quarter"]
                                      if c in table and table[c].notna().any()]]
        print("\nAcross seeds (mean ± sd; updates_to_learn counts only seeds that learned):")
        print(stats.agg(["mean", "std"]).round(3).to_string())
        print(rnn.groupby("agent").updates_to_learn
              .apply(lambda x: f"{x.notna().sum()}/{len(x)} seeds learned").to_string())
        diverged = rnn.groupby("agent").diverged_at_update.apply(lambda x: x.notna().sum())
        if diverged.any():
            print("\nRuns whose training diverged (stopped early, last good weights kept):")
            print(diverged[diverged > 0].to_string())
    print(f"\nSaved to {out}/  (plot with: python scripts/plot.py --results {out})")


if __name__ == "__main__":
    main()
