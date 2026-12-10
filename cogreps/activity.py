"""
Network activity for representation analyses: pick performance-matched networks from a finished
scripts/train.py job, run them on test sessions, and save their activity with trial labels.
Author: patrick.mccarthy@dpag.ox.ac.uk

Jobs whose config has "checkpoint_every" and "save_checkpoints": true keep each network's weights
at every checkpoint (runs/<variant>_seed<n>/checkpoints.pt) and its test measures there
(checkpoints.csv.gz), so any network can be taken back to the point where it performed at a
given level. In a notebook, from the repo root:

    from cogreps import activity as act
    results = "results/30_11_26_two_step_reference"
    curves = act.checkpoint_curves(results)            # test measures at every checkpoint
    act.seeds_reaching(curves, [0.58, 0.60, 0.62])     # how many seeds of each variant get there
    chosen = act.match_performance(curves, target=0.60)  # one checkpoint per network
    chosen = act.retest(results, chosen)               # optional: its performance, more precisely
    act.record(results, chosen, "results/30_11_26_two_step_reference/activity_r060")
    steps, X = act.load_activity("results/30_11_26_two_step_reference/activity_r060", layer="pfc")
    conditions, means = act.condition_means(steps[steps.stage_step == 0], X,
                                            ["agent", "seed", "stage", "prev_common", "prev_rewarded"])

or from the command line: scripts/record_activity.py.

Functions:
    load_network(results, variant, seed, update)  a trained network, at a checkpoint or the end
    checkpoint_curves(results)          test measures at every checkpoint, smoothed over checkpoints
    seeds_reaching(curves, levels)      seeds of each variant whose smoothed curve reaches each level
    match_performance(curves, target)   for each network, the checkpoint where it performs at target
    retest(results, chosen)             test the chosen checkpoints on more (held-out) sessions
    record_activity(agent, env, ...)    run test sessions and return every step's activity and labels
    record(results, chosen, out)        record_activity for every chosen network, saved in `out`
    load_activity(out, layer)           the saved steps table and one layer's activity, row-aligned
    condition_means(steps, X, by)       mean activity in each condition (e.g. for a PCA)

Activity saved for every step (each a row of the steps table):
    pfc      RNN state the policy read at this step [hidden_size] (with n_back, the RNN's output
             after its window of the last n_back inputs). Feedforward variants: their input.
    bg       the ReLU readout layer's output [readout_hidden], for variants that have one
    policy   action probabilities [n_actions];  value  the value estimate
    pred_obs predicted probabilities of the next observation, for variants with that head

Every network sees the same test sessions (the same environment seeds), so block lengths,
transitions and stimuli line up trial by trial across networks as long as they complete the same
trials; only their own choices differ. These sessions use different seeds from the job's tests
and from retest(), so the networks weren't chosen on the sessions they're recorded on.
"""

import json
import warnings
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .agents import RNNAgent
from .evaluation import (evaluate_2afc, evaluate_bandit, evaluate_two_step, inference_trials,
                         stay_measures, trial_table)
from .tasks import TwoAFC, TwoArmedBandit, TwoStepTask
from .training import run_episode
from .variants import full_settings, renamed

ENVS = {"two_step": TwoStepTask, "2afc": TwoAFC, "bandit": TwoArmedBandit}
EVALUATE = {"two_step": evaluate_two_step, "2afc": evaluate_2afc, "bandit": evaluate_bandit}
LAYERS = ("pfc", "bg", "policy", "value", "pred_obs")

# Session seeds: the job's tests start at 10,000 (evaluation "seed"); these are kept apart
RETEST_SEED = 20_000
RECORD_SEED = 30_000

# Trial-level labels that also get a prev_ version (the previous trial's)
TRIAL_LABELS = {"two_step": ["choice", "common", "second_step", "rewarded", "correct", "block"],
                "2afc": ["stimulus", "choice", "rewarded", "correct", "rule"],
                "bandit": ["choice", "rewarded", "correct", "rule"]}


# ---------------------------------------------------------------------- loading networks

def load_config(results):
    """The job's config (results/config.json), with old setting names updated."""
    config = json.loads((Path(results) / "config.json").read_text())
    renamed(config["model"], config["agent"])
    config["task"].setdefault("name", "two_step")
    return config


def task_settings(config):
    """The task's arguments (ranges as tuples), without its name."""
    task = {k: v for k, v in config["task"].items() if k != "name"}
    for key in ("block_len", "p_stim1"):
        if isinstance(task.get(key), list):
            task[key] = tuple(task[key])
    return task


def test_env(config, n_trials=None, n_steps=None):
    """A test-session environment, with sessions as long as the job's tests unless given."""
    name, task, evaluation = config["task"]["name"], task_settings(config), config["evaluation"]
    if name == "two_step":
        return TwoStepTask(**{**task, "n_steps": n_steps or evaluation.get("n_steps", 1500),
                              "n_trials": n_trials or evaluation.get("n_trials")})
    default = 500 if name == "2afc" else 100  # evaluate_2afc's and evaluate_bandit's
    return ENVS[name](**{**task, "n_trials": n_trials or evaluation.get("n_trials", default),
                         "continuous": False})


def run_settings(results, variant, seed):
    """A network's resolved settings: its settings.json, or the job's resolved_variants.json."""
    path = Path(results) / "runs" / f"{variant}_seed{seed}" / "settings.json"
    if path.exists():
        settings = json.loads(path.read_text())
    else:
        settings = json.loads((Path(results) / "resolved_variants.json").read_text())[variant]
    return full_settings(settings, saved=True)


def saved_updates(results, variant, seed):
    """The updates at which this network's weights were saved (checkpoints.pt)."""
    path = Path(results) / "runs" / f"{variant}_seed{seed}" / "checkpoints.pt"
    return sorted(torch.load(path)) if path.exists() else []


def load_network(results, variant, seed, update=None, config=None):
    """An RNNAgent with a trained network's weights, ready to run (not to train further).

    update: a checkpoint (an update count in checkpoints.pt), or None for the weights at the end
    of training (model.pt). The agent samples its actions with a generator seeded by `seed`, as
    in the job's tests (set agent.greedy = True for its most likely actions instead).
    """
    config = config or load_config(results)
    run_dir = Path(results) / "runs" / f"{variant}_seed{seed}"
    settings = run_settings(results, variant, seed)
    agent_kwargs = dict(settings["agent"], inputs=tuple(settings["agent"]["inputs"]))
    model = dict(settings["model"], predict=tuple(settings["model"]["predict"]))
    agent = RNNAgent(test_env(config), model=model, weights=settings["loss_weights"], seed=seed,
                     **agent_kwargs)
    if update is None:
        weights = torch.load(run_dir / "model.pt")
    else:
        saved = torch.load(run_dir / "checkpoints.pt")
        if int(update) not in saved:
            raise KeyError(f"{run_dir.name} has no weights saved at update {update} "
                           f"(saved: {sorted(saved)})")
        weights = saved[int(update)]
    agent.model.load_state_dict(weights)
    agent.model.eval()
    agent.generator = torch.Generator().manual_seed(int(seed))
    return agent


# ---------------------------------------------------------------------- choosing networks

def checkpoint_curves(results, window=3):
    """Every network's test measures at every checkpoint (one row per network and checkpoint).

    Adds, for each measure, smoothed_<measure>: a centred moving average over `window`
    checkpoints within each network (as summary.csv's plateau measures use), since each
    checkpoint test is short (evaluation "checkpoint_episodes" sessions). Adds the learning
    outcome (learned / lost / never) if the job has been plotted (learning_outcomes.csv), and
    whether the checkpoint's weights were saved.
    """
    results = Path(results)
    path = results / "checkpoints.csv.gz"
    if path.exists():
        curves = pd.read_csv(path)
    else:  # job still running: the networks finished so far
        curves = pd.concat([pd.read_csv(p) for p in sorted(results.glob("runs/*/checkpoints.csv.gz"))],
                           ignore_index=True)
    curves = curves.sort_values(["agent", "seed", "update"], ignore_index=True)
    measures = [c for c in curves.columns if c not in ("agent", "seed", "update")]
    grouped = curves.groupby(["agent", "seed"])
    for m in measures:
        curves[f"smoothed_{m}"] = grouped[m].transform(
            lambda s: s.rolling(window, center=True, min_periods=1).mean())
    outcomes = results / "learning_outcomes.csv"
    if outcomes.exists():
        curves = curves.merge(pd.read_csv(outcomes)[["agent", "seed", "outcome"]],
                              on=["agent", "seed"], how="left")
    saved = {(a, s): set(saved_updates(results, a, s)) for a, s in grouped.groups}
    curves["weights_saved"] = [u in saved[(a, s)] for a, s, u in
                               zip(curves.agent, curves.seed, curves["update"])]
    return curves


def add_training_reward(curves, results, window=150):
    """Add train_reward (and the same as smoothed_train_reward) to checkpoint_curves' table: each network's
    reward per trial during training, averaged over `window` updates centred on the checkpoint
    (150 by default, the span checkpoint_curves smooths the test reward over: 3 checkpoints 50 apart; Patrick, 9 Dec). Training
    sessions are ordinary (unlike the job's fixed checkpoint test sessions, which can be easy or hard) and there
    are many more trials, so it can be matched on instead of test_reward. An update's episode is collected with
    the weights saved at the checkpoint of the same number, so the window is centred on those weights."""
    history = pd.read_csv(Path(results) / "history.csv.gz", usecols=["agent", "seed", "update", "reward_per_trial"])
    rows = []
    for (agent, seed), h in history.groupby(["agent", "seed"]):
        h = h.sort_values("update")
        x = h.reward_per_trial.to_numpy(float)
        kernel = np.ones(window)
        total = np.convolve(x, kernel, mode="same")
        count = np.convolve(np.ones_like(x), kernel, mode="same")
        rows.append(pd.DataFrame({"agent": agent, "seed": seed, "update": h["update"].to_numpy(),
                                  "train_reward": total / count}))
    smoothed = pd.concat(rows, ignore_index=True)
    curves = curves.drop(columns=["train_reward", "smoothed_train_reward"], errors="ignore")
    curves = curves.merge(smoothed, on=["agent", "seed", "update"], how="left")
    curves["smoothed_train_reward"] = curves["train_reward"]
    return curves


def seeds_reaching(curves, levels, measure="test_reward"):
    """Number of seeds of each variant whose smoothed curve ever reaches each level (with the
    total in the last column), to choose a target every variant reaches."""
    best = curves.groupby(["agent", "seed"])[f"smoothed_{measure}"].max()
    table = pd.DataFrame({level: (best >= level).groupby("agent").sum() for level in levels})
    table["seeds"] = best.groupby("agent").size()
    return table


def match_performance(curves, target, measure="test_reward", how="first", tolerance=0.02,
                      outcomes=None):
    """For each network, the checkpoint at which it performs at `target`.

    how:
        "first"    the first checkpoint whose smoothed measure reaches target (the point in
                   learning where it got there; for a measure that falls as the network learns,
                   such as regret, pass a target and use "closest")
        "closest"  the checkpoint whose smoothed measure is closest to target (earliest if tied);
                   can fall after learning, if a network passes target and comes back
        "final"    the last checkpoint with saved weights (the end of training), whatever its
                   performance: target and tolerance are ignored
    Otherwise a network is matched only if the chosen checkpoint's smoothed measure is within `tolerance` of
    target (a network that jumps past it, or never gets there, isn't) and its weights were saved.
    outcomes: keep only networks with these learning outcomes, e.g. ("learned",).
    Returns one row per network: agent, seed, update (NaN if unmatched), the raw and smoothed
    measure there, and matched.
    """
    col = f"smoothed_{measure}"
    rows = []
    for (agent, seed), curve in curves.groupby(["agent", "seed"]):
        if outcomes is not None and curve.get("outcome", pd.Series([None])).iloc[0] not in outcomes:
            continue
        curve = curve[curve.weights_saved].reset_index(drop=True)
        if how == "first":
            reached = np.flatnonzero(curve[col].to_numpy() >= target)
            i = reached[0] if len(reached) else None
        elif how == "closest":
            i = int((curve[col] - target).abs().idxmin()) if len(curve) else None
        elif how == "final":
            i = len(curve) - 1 if len(curve) else None
        else:
            raise ValueError(f'how must be "first", "closest" or "final", not {how!r}')
        row = {"agent": agent, "seed": seed, "update": np.nan, measure: np.nan, col: np.nan}
        if i is not None:
            row.update(update=int(curve["update"][i]), **{measure: curve[measure][i], col: curve[col][i]})
        row["matched"] = i is not None and (how == "final" or abs(row[col] - target) <= tolerance)
        if not row["matched"]:
            row["update"] = np.nan
        rows.append(row)
    chosen = pd.DataFrame(rows)
    chosen["update"] = chosen["update"].astype("Int64")
    chosen.attrs.update(target=target, measure=measure, how=how, tolerance=tolerance)
    return chosen


def _retest_one(results, config, row, n_sessions, seed, greedy):
    torch.set_num_threads(1)
    agent = load_network(results, row["agent"], row["seed"], row["update"], config)
    agent.greedy = greedy
    evaluation = {k: v for k, v in config["evaluation"].items()
                  if k not in ("checkpoint_episodes", "greedy_test")}
    evaluation.update(n_episodes=n_sessions, seed=seed)
    measures, _ = EVALUATE[config["task"]["name"]](agent, task_settings(config), **evaluation)
    return {f"retest_{k}": v for k, v in measures.items()}


def retest(results, chosen, n_sessions=50, seed=RETEST_SEED, greedy=False, workers=None):
    """Test each matched network at its chosen checkpoint on n_sessions new test sessions (as the
    job's tests, but more, and different sessions), adding the measures as retest_<measure>.
    Checkpoint tests are short, so this gives each network's performance there more precisely."""
    config = load_config(results)
    todo = chosen[chosen.matched]
    run = partial(_retest_one, results, config, n_sessions=n_sessions, seed=seed, greedy=greedy)
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(run, [r for _, r in todo.iterrows()]))
    tested = pd.DataFrame(out, index=todo.index)
    out = chosen.drop(columns=[c for c in tested.columns if c in chosen], errors="ignore").join(tested)
    out.attrs.update(chosen.attrs)  # keep how the networks were matched (record saves it in info.json)
    return out


# ---------------------------------------------------------------------- recording activity

@torch.no_grad()
def record_activity(agent, env, n_sessions=20, seed=RECORD_SEED, task=None):
    """Run the agent on n_sessions test sessions (weights frozen) and return its activity.

    Each session is run step by step as in the job's tests (training.run_episode); the RNN states the
    agent acted on are recorded, and the readout layers computed from them. The session is also
    replayed through the network in one pass (for the prediction heads) and the replayed states
    checked against the acted ones.
    Returns (steps, activity): steps, one row per step with the session's ground truth and labels
    (see label_steps); activity, a dict of arrays with one row per step (see the module docstring).
    """
    task = task or {TwoStepTask: "two_step", TwoArmedBandit: "bandit", TwoAFC: "2afc"}[type(env)]
    model = agent.model
    sessions, arrays = [], {k: [] for k in LAYERS}
    for i in range(n_sessions):
        steps = run_episode(agent, env, seed=seed + i)
        obs = torch.tensor([env.OBSERVATIONS.index(o) for o in steps.obs])[None]
        actions = torch.tensor([env.ACTIONS.index(a) for a in steps.action])[None]
        batch = {"obs": obs, "actions": actions,
                 "rewards": torch.tensor(steps.reward.to_numpy(), dtype=torch.float32)[None],
                 "mask": agent.counts[obs].float(), "start": agent.start_state(1)}
        x, obs_onehot = agent.sequence_inputs(batch)
        out = model(x, obs_onehot)
        acted = np.stack(steps.pop("hidden").to_numpy())
        # The replay runs the GRU over each n_back window in one pass, acting ran it step by step, so float32
        # rounding differs. Usually by < 1e-5, but some networks late in training amplify it (in 2AFC batch 8,
        # up to ~0.1 within a window, against activity of ~0.7). Their recorded activity is therefore the
        # state they acted on, and the readout layers are computed from it; the replay is only checked.
        gap = np.abs(out["hidden"][0].numpy() - acted).max()
        # Only the prediction head (pred_obs) uses the replay. Past 0.5 (one 2AFC main-job network, 10 Dec 2026:
        # 0.53) the replay can't stand in for the acted states, so that session's pred_obs is left NaN; every other
        # layer still comes from the acted states.
        replay_ok = gap <= 0.5
        if not replay_ok:
            warnings.warn(f"replayed RNN state differs from the acted one by up to {gap:.2g}; recording the acted "
                          "state, pred_obs left NaN for this session")
        elif gap > 1e-3:
            warnings.warn(f"replayed RNN state differs from the acted one by up to {gap:.2g} (float rounding "
                          "amplified by the network); recording the acted state")
        hidden = torch.as_tensor(acted, dtype=torch.float32)[None]

        readout_in = hidden
        if model.cfg.readout_obs:
            readout_in = torch.cat([readout_in, obs_onehot], dim=-1)
        features = model.readout(readout_in)
        arrays["pfc"].append(hidden[0])
        if model.cfg.readout_hidden is not None:
            arrays["bg"].append(features[0])
        arrays["policy"].append(F.softmax(model.policy(features)[0], -1))
        arrays["value"].append(model.value(features).squeeze(-1)[0])
        if "obs" in model.pred:
            masked = agent.masked_inputs(batch) if model.cfg.predict_via == "core" else None
            preds = model.predictions(out, agent.one_hot(actions, agent.n_actions), masked)
            pred = F.softmax(preds["obs"][0], -1)
            arrays["pred_obs"].append(pred if replay_ok else torch.full_like(pred, float("nan")))
        sessions.append(label_steps(steps.assign(session=i), task))

    activity = {k: torch.cat(v).numpy().astype(np.float32) for k, v in arrays.items() if v}
    return pd.concat(sessions, ignore_index=True), activity


def label_steps(steps, task):
    """Add labels to one session's steps (run_episode's table plus a session column).

    Added (or replaced) columns, the same for every task:
        step          step number within the session
        stage         CHOICE, SECOND-STEP or OUTCOME (two-step task; START before the first
                      trial), or STIM or OUTCOME (TwoAFC, bandit)
        stage_step    0 on the first step of a stage in a trial, 1, 2, ... on repeats (invalid
                      pokes in the two-step task); stage_step == 0 picks one step per stage
        valid         the action did something (two-step: the poke the state asks for; TwoAFC
                      and bandit: the choice, on STIM steps)
        and the trial's events, on every step of the trial (NaN for a trial cut off by the end of
        the session; the ground-truth columns of run_episode that were set only once they happened
        are replaced by these):
            two-step: choice, common, second_step, rewarded, correct (choice commonly leads to the
                      good port; NaN in a neutral block), block
            TwoAFC:   stimulus, choice, rewarded, correct, rule
            bandit:   choice, rewarded, correct, rule (and p_left, from the task)
        prev_<label>  the previous trial's, for each of those (NaN on the session's first trial)
        trials_since_switch  trials since the block (two-step) or rule (TwoAFC, bandit) last
                      changed, 0 on the first trial of a new one; NaN until the first change
    """
    steps = steps.copy()
    steps["step"] = np.arange(len(steps))
    if task == "two_step":
        trials = trial_table(steps)
        trials["correct"] = (trials.choice == trials.correct_action).where(trials.block != "NEUTRAL")
        steps = steps.drop(columns=["choice", "common", "second_step", "rewarded"])
        steps["stage"] = steps.phase.where(steps.trial >= 0, "START")
        port = steps.obs.str.removesuffix("-ACTIVE")
        steps["valid"] = (((steps.stage == "CHOICE") & steps.action.isin(["LEFT", "RIGHT"]))
                          | ((steps.stage == "SECOND-STEP") & (steps.action == port))
                          | (steps.stage.isin(["OUTCOME", "START"]) & (steps.action == "CENTER")))
        switch_on = "block"
    else:
        stim = steps[steps.phase == "STIM"]
        trials = pd.DataFrame({"trial": stim.trial, "choice": stim.action,
                               "rewarded": stim.reward > 0,
                               "correct": stim.action == stim.correct_action, "rule": stim.rule})
        if task == "2afc":
            trials["stimulus"] = stim.stimulus
        steps = steps.drop(columns=["choice", "rewarded", "rule", "stimulus"], errors="ignore")
        steps["stage"] = steps.phase
        steps["valid"] = steps.phase == "STIM"
        switch_on = "rule"
    steps["stage_step"] = steps.groupby(["trial", "stage"]).cumcount()

    labels = TRIAL_LABELS[task]
    trials = trials[["trial", *labels]].reset_index(drop=True)
    for label in labels:
        trials[f"prev_{label}"] = trials[label].shift(1)
    changed = trials[switch_on].ne(trials[switch_on].shift(1))
    changed.iloc[0] = False
    run = changed.cumsum()
    since = trials.groupby(run).cumcount().astype(float)
    trials["trials_since_switch"] = since.where(run > 0)
    if task == "two_step":
        steps = steps.drop(columns=["block"])
    return steps.merge(trials, on="trial", how="left")


def _record_one(results, config, row, out, n_sessions, seed, session):
    torch.set_num_threads(1)
    agent = load_network(results, row["agent"], row["seed"], row["update"], config)
    steps, activity = record_activity(agent, test_env(config, **session), n_sessions, seed,
                                      config["task"]["name"])
    name = f"{row['agent']}_seed{row['seed']}_update{row['update']}"
    np.savez_compressed(Path(out) / "activity" / f"{name}.npz", **activity)
    steps.insert(0, "row", np.arange(len(steps)))
    steps.insert(0, "network", name)
    trials = steps.drop_duplicates(["session", "trial"]).query("trial >= 0").dropna(subset=["rewarded"])
    summary = {"network": name, "recorded_reward": float(trials.rewarded.astype(float).mean()),
               "recorded_correct": float(trials.correct.astype(float).mean()),
               "recorded_trials": len(trials), "recorded_steps": len(steps),
               "layers": ",".join(activity)}
    return steps, summary


def record(results, chosen, out, n_sessions=20, seed=RECORD_SEED, n_trials=None, n_steps=None,
           workers=None):
    """Record every matched network in `chosen` (match_performance's table) on the same
    n_sessions test sessions, and save:
        out/networks.csv        the chosen networks, with the reward and correct choices per trial
                                on the recorded sessions (recorded_*), and their file names
        out/steps.csv.gz        every step of every network: network, row (its row in that
                                network's arrays), agent, seed, update, then label_steps' columns
        out/activity/<network>.npz  that network's arrays (pfc, bg, policy, value, pred_obs)
        out/info.json           how the networks were chosen and recorded
    Sessions last as long as the job's tests, unless n_trials (or n_steps, two-step) is given.
    """
    config, out = load_config(results), Path(out)
    (out / "activity").mkdir(parents=True, exist_ok=True)
    todo = chosen[chosen.matched]
    run = partial(_record_one, results, config, out=out, n_sessions=n_sessions, seed=seed,
                  session={"n_trials": n_trials, "n_steps": n_steps} if config["task"]["name"] == "two_step"
                  else {"n_trials": n_trials})
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(run, [r for _, r in todo.iterrows()]))
    steps = []
    for (_, row), (table, _) in zip(todo.iterrows(), done):
        steps.append(table.assign(agent=row["agent"], seed=row["seed"], update=row["update"]))
    steps = pd.concat(steps, ignore_index=True)
    front = ["network", "row", "agent", "seed", "update", "session", "step", "trial", "stage", "stage_step"]
    steps = steps[front + [c for c in steps.columns if c not in front]]
    steps.to_csv(out / "steps.csv.gz", index=False)
    networks = todo.reset_index(drop=True).join(pd.DataFrame([s for _, s in done]))
    networks.to_csv(out / "networks.csv", index=False)
    info = {"results": str(results), "n_networks": len(networks), "n_sessions": n_sessions,
            "session_seed": seed, "n_trials": n_trials, "n_steps": n_steps,
            "matching": {k: (v.item() if hasattr(v, "item") else v) for k, v in chosen.attrs.items()},
            "unmatched": chosen.loc[~chosen.matched, ["agent", "seed"]].to_dict("records")}
    (out / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return networks


def load_activity(out, layer="pfc", networks=None):
    """The saved steps table and one layer's activity, with row i of the array for row i of the
    table. Networks without that layer (e.g. no BG layer) are left out of both. networks: only
    these (names, as in networks.csv)."""
    out = Path(out)
    steps = pd.read_csv(out / "steps.csv.gz", low_memory=False)
    names = steps.network.unique() if networks is None else list(networks)
    tables, arrays = [], []
    for name in names:
        data = np.load(out / "activity" / f"{name}.npz")
        if layer not in data:
            continue
        table = steps[steps.network == name]
        X = data[layer]
        if X.ndim == 1:
            X = X[:, None]
        tables.append(table)
        arrays.append(X[table.row.to_numpy()])
    if not arrays:
        raise ValueError(f"no network in {out} has the layer {layer!r}")
    if len({a.shape[1] for a in arrays}) > 1:
        raise ValueError(f"the networks' {layer} layers differ in size: load them separately")
    return pd.concat(tables, ignore_index=True), np.concatenate(arrays)


def condition_means(steps, X, by):
    """Mean activity for each combination of the `by` columns (rows with a missing label are
    left out). Returns (conditions: one row per combination with its step count, means: array
    [conditions, units]), e.g. by = ["agent", "seed", "stage", "prev_common", "prev_rewarded"]
    on steps with stage_step == 0."""
    keep = steps[by].notna().all(axis=1).to_numpy()
    steps, X = steps[keep], X[keep]
    groups = steps.groupby(by, sort=True).indices
    conditions = pd.DataFrame(list(groups), columns=by)
    conditions["n_steps"] = [len(i) for i in groups.values()]
    means = np.stack([X[i].mean(0) for i in groups.values()])
    return conditions, means
