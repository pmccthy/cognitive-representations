"""
Plot the results of a TwoAFC or two-armed bandit job: scripts/train.py with a "2afc" or
"bandit" config, or scripts/10_11_26_train_2afc_variants.py.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root:
    python scripts/10_11_26_plot_2afc_variants.py
    python scripts/10_11_26_plot_2afc_variants.py --results results/2afc_variants
    python scripts/10_11_26_plot_2afc_variants.py --exclude ff_history --figures figures_no_ff

Saves to <results>/figures/:
    settings.png          tables of the job's settings and code version (jobs run from a config)
    learning_outcomes.png share of seeds per variant that learned, learned then lost it, or never
                          learned (cogreps/plotting.py, learning_outcomes); saved as learning_outcomes.csv
and the figures below in two subfolders, all/ (every seed) and learners/ (only the seeds whose
final test reward is above the learned level; the baselines are in both):
    test_curves.png       (with checkpoint tests) reward, correct choices and inference score over
                          training, mean +- s.e.m. over seeds
    test_curves_by_seed.png  (with checkpoint tests) test reward over training, one panel per variant
    learning_curves.png   reward per trial over training, for each RNN variant (mean over seeds)
    learning_curves_by_seed.png  the same, one panel per variant with every seed shown
    test_summary.png      frozen-weight test performance of every agent and seed
    reversals.png         correct choices and reward around reversals (frozen-weight test)
    reward_over_session.png  cumulative reward over a test session
    example_sessions.png  trial-by-trial behaviour of each agent in one test session
    reversals_by_seed.png    P(correct) around reversals for each seed separately, one panel per variant
    reversal_rasters.png     individual reversals, no averaging: every choice around 30 reversals,
                             for a few example seeds of each agent
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cogreps.plotting import (fit_labels, learned_level, learning_outcomes, plot_learning_outcomes, plot_settings,
                              smooth, use_style)
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from cogreps.variants import CORE_VARIANTS, VARIANTS, display_name

BASELINES = ["bayes (ideal)", "thompson", "q_learning"]
LEARNED_FRACTION = 0.6  # without a config, "learned" = reward per trial above 60% correct (0.6 x p_reward)
BASELINE_STYLE = {"bayes (ideal)": dict(color="black", ls="--"),
                  "thompson": dict(color="dimgrey", ls=":"),
                  "q_learning": dict(color="grey", ls="--")}


def agent_order(names):
    """Baselines first, then core variants in their listed order, then any other variants."""
    known = BASELINES + CORE_VARIANTS + [v for v in VARIANTS if v not in CORE_VARIANTS]
    return [n for n in known if n in names] + sorted(set(names) - set(known))


def colours(agents):
    """Fixed colour per agent, so every figure matches."""
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    variants = [a for a in agents if a not in BASELINES]
    styles = {a: dict(color=cycle[i % len(cycle)], ls="-") for i, a in enumerate(variants)}
    return {**BASELINE_STYLE, **styles}


# ---------------------------------------------------------------------- figures

def plot_learning_curves(history, summary, style, path, p_reward, window=50):
    """Reward per trial at each training update (mean over seeds), with test baselines."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for agent in agent_order(history.agent.unique()):
        curve = history[history.agent == agent].groupby("update").reward_per_trial.mean()
        ax.plot(curve.index, smooth(curve.values, min(window, len(curve))), label=display_name(agent), **style[agent])
    for agent in BASELINES:
        reward = summary.loc[summary.agent == agent, "test_reward"]
        if len(reward):
            ax.axhline(reward.iloc[0], label=display_name(agent), lw=1.5, **style[agent])
    ax.axhline(0.5 * p_reward, color="lightgrey", lw=1, zorder=0)  # chance
    ax.set(xlabel="Training update", ylabel="Reward per trial", ylim=(0.5 * p_reward - 0.1, 1.0))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves_by_seed(history, summary, style, path, p_reward, window=50):
    """One panel per variant: each seed as a thin line, the mean across seeds in bold."""
    agents = agent_order(history.agent.unique())
    n_cols = min(3, len(agents))  # fewer panels than columns: no empty ones
    n_rows = int(np.ceil(len(agents) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, agent in zip(axes, agents):
        data = history[history.agent == agent]
        for _, run in data.groupby("seed"):
            run = run.sort_values("update")
            ax.plot(run["update"], smooth(run.reward_per_trial.to_numpy(), min(window, len(run))),
                    color=style[agent]["color"], lw=1, alpha=min(0.6, 5 / data.seed.nunique()))
        mean = data.groupby("update").reward_per_trial.mean()
        ax.plot(mean.index, smooth(mean.values, min(window, len(mean))), color=style[agent]["color"], lw=3)
        for baseline in BASELINES:  # test performance of the baselines, for reference
            reward = summary.loc[summary.agent == baseline, "test_reward"]
            if len(reward):
                ax.axhline(reward.iloc[0], lw=1.2, **style[baseline])
        ax.axhline(0.5 * p_reward, color="lightgrey", lw=1, zorder=0)  # chance
        ax.set_title(f"{display_name(agent)} ({data.seed.nunique()} seeds)", fontsize=14)
        ax.set_ylim(0.5 * p_reward - 0.1, 1.0)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supxlabel("Training update")
    fig.supylabel("Reward per trial")
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_test_summary(summary, style, path):
    """Frozen-weight test performance: one dot per seed, a bar at the mean, baselines as lines."""
    rnn = summary.dropna(subset=["seed"])
    agents = agent_order(rnn.agent.unique())
    measures = [m for m in ["test_correct", "test_correct_late", "test_inference", "test_correct_after_reversal",
                            "test_win_stay", "test_lose_shift"]
                if m in summary and summary[m].notna().any()]
    labels = {"test_correct": "P(correct choice)", "test_correct_late": "P(correct), late in session",
              "test_inference": "Inference score",
              "test_correct_after_reversal": "P(correct), 10 trials after a reversal",
              "test_win_stay": "P(stay | rewarded)", "test_lose_shift": "P(switch | unrewarded)"}
    fig, axes = plt.subplots(1, len(measures), figsize=(7 * len(measures), 5.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, measure in zip(np.atleast_1d(axes), measures):
        for x, agent in enumerate(agents):
            values = rnn.loc[rnn.agent == agent, measure].to_numpy()
            jitter = rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(x + jitter, values, color=style[agent]["color"], s=40, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [values.mean()] * 2, color=style[agent]["color"], lw=3)
        for baseline in BASELINES:
            value = summary.loc[summary.agent == baseline, measure]
            if len(value):
                ax.axhline(value.iloc[0], lw=1.5, label=display_name(baseline), **style[baseline])
        ax.axhline(0.5, color="lightgrey", lw=1, zorder=0)  # chance
        ax.set_xticks(range(len(agents)), [display_name(a) for a in agents], rotation=40, ha="right", fontsize=13)
        low = 0.4 if measure in ("test_correct", "test_correct_late", "test_inference") else 0.0
        ax.set(ylabel=labels[measure], ylim=(low, 1.02), xlim=(-0.5, len(agents) - 0.5))
    np.atleast_1d(axes)[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def reversal_windows(trials, before=5, after=15):
    """Trials around each reversal, as rows of [before + after] values per variable.

    A reversal at trial i means the rule changed between trials i-1 and i. Reversals with
    another reversal inside the window are skipped, so each window shows one switch.
    """
    windows = {"correct": [], "reward": []}
    for _, session in trials.groupby(["seed", "episode"], dropna=False):  # baselines have no seed
        rule = session.rule.to_numpy()
        switches = np.flatnonzero(np.diff(rule)) + 1
        for i in switches:
            if i - before < 0 or i + after > len(rule):
                continue
            if np.count_nonzero(np.diff(rule[i - before:i + after])) > 1:
                continue  # another reversal inside the window
            for key in windows:
                windows[key].append(session[key].to_numpy(dtype=float)[i - before:i + after])
    return {k: np.array(v) for k, v in windows.items()}


def plot_reversals(trials, style, path, p_reward, before=5, after=15):
    """Probability of a correct choice, and of reward, on trials around a reversal."""
    x = np.arange(-before, after)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for agent in agent_order(trials.agent.unique()):
        windows = reversal_windows(trials[trials.agent == agent], before, after)
        if not len(windows["correct"]):
            continue
        for ax, key in zip(axes, ["correct", "reward"]):
            mean = windows[key].mean(0)
            sem = windows[key].std(0) / np.sqrt(len(windows[key]))
            ax.plot(x, mean, label=display_name(agent), **style[agent])
            ax.fill_between(x, mean - sem, mean + sem, color=style[agent]["color"], alpha=0.15, lw=0)
    for ax, ylabel, chance in zip(axes, ["P(correct choice)", "P(reward)"], [0.5, 0.5 * p_reward]):
        ax.axvline(-0.5, color="lightgrey", lw=1, zorder=0)  # reversal happens here
        ax.axhline(chance, color="lightgrey", lw=1, zorder=0)
        ax.set(xlabel="Trials from reversal", ylabel=ylabel, ylim=(0, 1.02))
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_reversals_by_seed(trials, style, path, before=5, after=15):
    """P(correct) around reversals, averaged within each seed only: one thin line per seed,
    the mean across seeds in bold, and the ideal observer (dashed) for reference."""
    x = np.arange(-before, after)
    agents = [a for a in agent_order(trials.agent.unique()) if a not in BASELINES]
    bayes = reversal_windows(trials[trials.agent == "bayes (ideal)"], before, after)["correct"]
    n_cols = min(3, len(agents))  # fewer panels than columns: no empty ones
    n_rows = int(np.ceil(len(agents) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, agent in zip(axes, agents):
        data = trials[trials.agent == agent]
        curves = []
        for _, run in data.groupby("seed"):
            windows = reversal_windows(run, before, after)["correct"]
            if len(windows):
                curves.append(windows.mean(0))
        curves = np.array(curves)
        alpha = min(0.6, 5 / len(curves))
        for curve in curves:
            ax.plot(x, curve, color=style[agent]["color"], lw=1, alpha=alpha)
        ax.plot(x, curves.mean(0), color=style[agent]["color"], lw=3)
        if len(bayes):
            ax.plot(x, bayes.mean(0), lw=1.5, **style["bayes (ideal)"])
        ax.axvline(-0.5, color="lightgrey", lw=1, zorder=0)
        ax.axhline(0.5, color="lightgrey", lw=1, zorder=0)
        ax.set_title(f"{display_name(agent)} ({len(curves)} seeds)", fontsize=14)
        ax.set_ylim(0, 1.02)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supxlabel("Trials from reversal")
    fig.supylabel("P(correct choice)")
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_reversal_rasters(trials, path, n_events=30, n_seeds=3, before=5, after=15):
    """Individual reversals, before any averaging. Each panel is one agent (one seed):
    each row is one reversal, each column one trial, coloured by what happened."""
    agents = agent_order(trials.agent.unique())
    colours_by_outcome = ["#3a3a3a", "#f4a261", "#dcdcdc"]  # wrong, correct unrewarded, correct rewarded
    cmap = ListedColormap(colours_by_outcome)
    fig, axes = plt.subplots(len(agents), n_seeds, figsize=(4.2 * n_seeds, 3.2 * len(agents)),
                             sharex=True, squeeze=False)
    for row, agent in zip(axes, agents):
        data = trials[trials.agent == agent]
        seeds = sorted(data.seed.unique())[:n_seeds]
        for ax, seed in zip(row, seeds):
            windows = reversal_windows(data[data.seed == seed], before, after)
            outcome = (windows["correct"] + windows["reward"])[:n_events]  # 0, 1 or 2
            ax.imshow(outcome, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest",
                      extent=(-before - 0.5, after - 0.5, len(outcome) + 0.5, 0.5))
            ax.axvline(-0.5, color="black", lw=1.5)  # the reversal
            ax.set_title(display_name(agent) if len(seeds) == 1 else f"{display_name(agent)}, seed {int(seed)}", fontsize=12)
            ax.set_yticks([])
        for ax in row[len(seeds):]:
            ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Trials from reversal")
    fig.supylabel(f"Individual reversals (first {n_events} per agent)")
    labels = ["wrong", "correct, unrewarded", "correct, rewarded"]
    fig.legend([Patch(color=c) for c in colours_by_outcome], labels, loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_reward_over_session(trials, style, path, p_reward):
    """Cumulative reward over a test session, averaged over sessions (the ideal agent sets the ceiling)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for agent in agent_order(trials.agent.unique()):
        data = trials[trials.agent == agent]
        per_session = data.pivot_table(index="trial", columns=["seed", "episode"], values="reward")
        cumulative = per_session.cumsum().mean(axis=1)
        ax.plot(cumulative.index + 1, cumulative.values, label=display_name(agent), **style[agent])
    n = trials.trial.max() + 1
    ax.plot([0, n], [0, n * 0.5 * p_reward], color="lightgrey", lw=1, zorder=0)  # chance
    ax.set(xlabel="Trial in session", ylabel="Cumulative reward")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_example_sessions(trials, style, path, n_trials=150, episode=0, window=5):
    """One test session per agent: correct choices (smoothed), rewarded trials, and reversals."""
    agents = agent_order(trials.agent.unique())
    fig, axes = plt.subplots(len(agents), 1, figsize=(14, 1.9 * len(agents)), sharex=True)
    for ax, agent in zip(np.atleast_1d(axes), agents):
        data = trials[(trials.agent == agent) & (trials.episode == episode)]
        data = data[data.seed == data.seed.min()]  # first seed only
        data = data.sort_values("trial").head(n_trials)
        t = data.trial.to_numpy()

        # Reversals (rule changes) as vertical lines
        for i in np.flatnonzero(np.diff(data.rule.to_numpy())) + 1:
            ax.axvline(t[i] - 0.5, color="lightgrey", lw=1.5, zorder=0)
        # Rewarded trials as ticks along the top, correct choices smoothed below
        rewarded = t[data.reward.to_numpy() > 0]
        ax.plot(rewarded, np.full(len(rewarded), 1.12), "|", color=style[agent]["color"], ms=6)
        ax.plot(t, smooth(data.correct.to_numpy(dtype=float), window), color=style[agent]["color"])
        ax.set(ylim=(-0.05, 1.25), yticks=[0, 1])
        ax.set_title(display_name(agent), loc="left", fontsize=12, pad=2)
    np.atleast_1d(axes)[-1].set_xlabel("Trial in session")
    fig.supylabel("P(correct), smoothed")
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def has_reversals(trials):
    """Whether the rule ever changes within a test session (not in a bandit of fixed arms)."""
    return bool(trials.groupby(["agent", "seed", "episode"]).rule.nunique().gt(1).any())


def plot_correct_by_trial(trials, style, path, window=3):
    """P(correct choice) at each trial of a test session, mean over sessions and seeds: how fast
    each agent works out the rule (for a bandit, which arm is better) from the session start."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for agent in agent_order(trials.agent.unique()):
        by_trial = trials[trials.agent == agent].groupby("trial").correct.mean()
        ax.plot(by_trial.index + 1, smooth(by_trial.to_numpy(dtype=float), window), label=display_name(agent),
                **style[agent])
    ax.axhline(0.5, color="lightgrey", lw=1, zorder=0)
    ax.set(xlabel="Trial in session", ylabel="P(correct choice)", ylim=(0.4, 1.02))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- main

def first_existing(folder, *names):
    """The first of these files that exists in folder, or None."""
    for name in names:
        if (folder / name).exists():
            return folder / name
    return None


def task_p_reward(results):
    """Twice the reward per trial of random choices: p_reward + p_reward_wrong, from the job's
    config.json (scripts/train.py) or task.json (scripts/10_11_26_train_2afc_variants.py), or
    1.0. Chance lines are drawn at half of it."""
    for name in ("config.json", "task.json"):
        if (results / name).exists():
            settings = json.loads((results / name).read_text())
            task = settings.get("task", settings)
            return task.get("p_reward", 1.0) + task.get("p_reward_wrong", 0.0)
    return 1.0


def plot_test_curves(checkpoints, summary, style, path, p_reward):
    """Frozen-weight test measures at checkpoints during training, mean +- s.e.m. over seeds."""
    chance = 0.5 * p_reward
    measures = {"test_reward": ("Reward per trial", (chance - 0.1, 1.0), chance),
                "test_correct": ("P(correct choice)", (0.4, 1.0), 0.5),
                "test_inference": ("Inference score", (-0.05, 1.05), None),
                "test_regret": ("Regret per session", (0, None), None),  # (TwoArmedBandit)
                "test_correct_after_reversal": ("P(correct), 10 trials after a reversal", (0.2, 1.0), 0.5)}
    measures = {m: v for m, v in measures.items() if m in checkpoints and checkpoints[m].notna().any()}
    fig, axes = plt.subplots(1, len(measures), figsize=(8.3 * len(measures), 6.5), layout="constrained")
    for ax, (measure, (label, ylim, null)) in zip(axes, measures.items()):
        for agent in agent_order(checkpoints.agent.unique()):
            by_update = checkpoints[checkpoints.agent == agent].groupby("update")[measure]
            mean, sem = by_update.mean(), by_update.sem().fillna(0)
            ax.plot(mean.index, mean.values, label=display_name(agent), **style[agent])
            ax.fill_between(mean.index, mean - sem, mean + sem, color=style[agent]["color"], alpha=0.15, lw=0)
        for baseline in BASELINES:
            value = summary.loc[summary.agent == baseline, measure]
            if len(value):
                ax.axhline(value.iloc[0], lw=1.5, label=display_name(baseline), **style[baseline])
        if null is not None:
            ax.axhline(null, color="lightgrey", lw=1, zorder=0)
        ax.set(xlabel="Training update", ylim=ylim)
        ax.set_ylabel(label, fontsize=18)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11)
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_test_curves_by_seed(checkpoints, summary, style, path, p_reward):
    """Test reward over training for every seed, one panel per variant, with the median update at
    which seeds reach their plateau (dashed; see saturation in cogreps/evaluation.py)."""
    agents = agent_order(checkpoints.agent.unique())
    n_cols = min(3, len(agents))  # fewer panels than columns: no empty ones
    n_rows = int(np.ceil(len(agents) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4.5 * n_rows), sharex=True,
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, agent in zip(axes, agents):
        data = checkpoints[checkpoints.agent == agent]
        colour = style[agent]["color"]
        for _, run in data.groupby("seed"):
            ax.plot(run["update"], run.test_reward, color=colour, lw=0.8, alpha=0.35)
        mean = data.groupby("update").test_reward.mean()
        ax.plot(mean.index, mean.values, color=colour, lw=3)
        for baseline in BASELINES:
            value = summary.loc[summary.agent == baseline, "test_reward"]
            if len(value):
                ax.axhline(value.iloc[0], lw=1.5, **style[baseline])
        ax.axhline(0.5 * p_reward, color="lightgrey", lw=1, zorder=0)
        runs = summary[summary.agent == agent]
        title = f"{display_name(agent)} ({data.seed.nunique()} seeds)"
        if "updates_to_plateau" in runs and runs.updates_to_plateau.notna().any():
            median = runs.updates_to_plateau.median()
            ax.axvline(median, color="k", ls="--", lw=1.2)
            title += f"\nplateau reached by ~{median:.0f} updates"
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0.5 * p_reward - 0.1, 1.0)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supxlabel("Training update")
    fig.supylabel("Test reward per trial")
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def make_figures(folder, summary, history, trials, checkpoints, style, p_reward):
    """Every per-agent figure, from the given (possibly filtered) tables, into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(history, summary, style, folder / "learning_curves.png", p_reward)
    plot_learning_curves_by_seed(history, summary, style, folder / "learning_curves_by_seed.png", p_reward)
    plot_test_summary(summary, style, folder / "test_summary.png")
    if checkpoints is not None and len(checkpoints):
        plot_test_curves(checkpoints, summary, style, folder / "test_curves.png", p_reward)
        plot_test_curves_by_seed(checkpoints, summary, style, folder / "test_curves_by_seed.png", p_reward)
    if trials is not None:
        if has_reversals(trials):
            plot_reversals(trials, style, folder / "reversals.png", p_reward)
            plot_reversals_by_seed(trials, style, folder / "reversals_by_seed.png")
            plot_reversal_rasters(trials, folder / "reversal_rasters.png")
        plot_correct_by_trial(trials, style, folder / "correct_by_trial.png")
        plot_reward_over_session(trials, style, folder / "reward_over_session.png", p_reward)
        plot_example_sessions(trials, style, folder / "example_sessions.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results/2afc_variants")
    parser.add_argument("--exclude", nargs="+", default=[],
                        help="leave out agents whose name starts with any of these, e.g. ff_history")
    parser.add_argument("--figures", default="figures", help="folder (inside --results) for the figures")
    parser.add_argument("--tests", default=None,
                        help="folder inside --results made by scripts/retest.py --sessions: its summary.csv and "
                             "test_trials.csv.gz replace the job's, and the figures and tables go in it")
    args = parser.parse_args()
    results = Path(args.results)
    tests = results / args.tests if args.tests else results   # test measures and trials, and the tables written
    figures = tests / args.figures
    figures.mkdir(exist_ok=True)

    def keep(table):
        """Drop the excluded agents from a table."""
        return table[~table.agent.str.startswith(tuple(args.exclude))] if args.exclude else table

    def read(*names):
        path = first_existing(tests if names[0] in ("summary.csv", "test_trials.csv.gz") else results, *names)
        return keep(pd.read_csv(path)) if path is not None else None

    use_style()
    summary = read("summary.csv")
    history = read("history.csv.gz", "history.csv")
    trials = read("test_trials.csv.gz", "test_trials.csv")
    checkpoints = read("checkpoints.csv.gz")
    if trials is None:
        print("No test_trials.csv; the figures that need test trials are skipped.")
    else:
        trials["seed"] = trials.seed.fillna(0)  # baselines have no seed
    style = colours(agent_order(summary.agent.unique()))  # the same colours in every folder
    p_reward = task_p_reward(results)
    baselines = set(summary.agent[summary.seed.isna()])

    # Figures about the whole job
    if (results / "config.json").exists() and (results / "resolved_variants.json").exists():
        plot_settings(results, figures / "settings.png")
    level = (learned_level(results) if (results / "config.json").exists()
             else LEARNED_FRACTION * p_reward)
    outcomes = learning_outcomes(summary, level, checkpoints)
    outcomes.to_csv(tests / "learning_outcomes.csv", index=False)
    plot_learning_outcomes(outcomes, level, figures / "learning_outcomes.png", order=agent_order)

    # Every agent, then only the seeds that learned (baselines in both)
    # With --tests, the checkpoint test curves (on the job's own sessions) aren't redrawn: their reference lines
    # would come from the new sessions. They stay in the job's figures/.
    figure_checkpoints = None if args.tests else checkpoints
    make_figures(figures / "all", summary, history, trials, figure_checkpoints, style, p_reward)
    learned = {(a, s) for a, s, o in zip(outcomes.agent, outcomes.seed, outcomes.outcome) if o == "learned"}

    def learners(table):
        if table is None:
            return None
        return table[[a in baselines or (pd.notna(s) and (a, int(s)) in learned)
                      for a, s in zip(table.agent, table.seed)]]

    if learners(summary).seed.notna().any():
        make_figures(figures / "learners", learners(summary), learners(history), learners(trials),
                     learners(figure_checkpoints), style, p_reward)
    else:
        print("No seed learned, so there are no learners/ figures")
    print(f"Figures saved to {figures}/ (all/ for every seed, learners/ for the seeds that learned)")


if __name__ == "__main__":
    main()
