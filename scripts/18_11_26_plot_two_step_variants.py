"""
Plot the results of scripts/train_two_step.py (or scripts/18_11_26_train_two_step_variants.py).
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root:
    python scripts/18_11_26_plot_two_step_variants.py
    python scripts/18_11_26_plot_two_step_variants.py --results results/two_step_variants

Saves to <results>/figures/:
    settings.png                 tables of the job's settings (task, training, evaluation, each
                                 variant's network and training settings, baselines) and the code
                                 version, for results trained from a config (scripts/train_two_step.py)
    learning_outcomes.png        share of seeds per variant that learned, learned then lost it, or
                                 never learned (see learning_outcomes), with diverged runs noted
and the same set of figures in two subfolders, all/ (every seed) and learners/ (only the seeds
whose final test reward is above the learned level; the baselines are in both):
    learning_curves.png          training reward per trial over training, mean over seeds
    learning_curves_by_seed.png  the same, one panel per variant with every seed shown
    test_summary.png             frozen-weight test measures: reward, correct choices, reward effect
                                 on staying and model-based index (one dot per seed)
    stay_probabilities.png       P(stay) after common/rare x rewarded/unrewarded trials, per agent
                                 (as in Blanco-Pozo et al. 2024, Fig. 1d)
    stay_regression.png          logistic regression of staying on the previous trial's correct choice,
                                 side, outcome, transition and transition x outcome (as in Blanco-Pozo
                                 et al. 2024, Fig. 1e), fitted per seed to its test trials
    block_switches.png           P(correct choice) around block switches (correct for the block in
                                 force on each trial), mean +- s.e.m. over seeds
    test_curves.png              (with checkpoint tests) reward, correct choices and model-based
                                 index over training, mean +- s.e.m. over seeds
    test_curves_by_seed.png      (with checkpoint tests) test reward over training, one panel per
                                 variant with every seed, and where it reaches its plateau
Tables, saved next to summary.csv: learning_outcomes.csv (each seed's outcome),
stay_regression.csv (regression coefficients per seed), and with checkpoint tests
saturation.csv and saturation_learners.csv (per variant: plateau reward, updates to reach it,
seeds still improving at the end).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cogreps.evaluation import LEGACY_NAMES, REGRESSORS, stay_regression
from cogreps.plotting import (fit_labels, learned_level, learning_outcomes, plot_learning_outcomes, plot_settings,
                              smooth, use_style)
from cogreps.variants import CORE_VARIANTS, VARIANTS, display_name

BASELINES = ["inference", "model_based", "model_free"]
BASELINE_STYLE = {"inference": dict(color="black", ls="--"),
                  "model_based": dict(color="dimgrey", ls="-."),
                  "model_free": dict(color="darkgrey", ls=":")}
STAY_COLUMNS = ["stay_common_rewarded", "stay_rare_rewarded",
                "stay_common_unrewarded", "stay_rare_unrewarded"]
STAY_LABELS = ["Common\nrewarded", "Rare\nrewarded", "Common\nunrewarded", "Rare\nunrewarded"]
CHANCE = 0.5  # reward per trial and P(correct) for random choices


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


def baseline_lines(ax, summary, style, measure="test_reward", label=True):
    for baseline in BASELINES:
        value = summary.loc[summary.agent == baseline, measure]
        if len(value):
            ax.axhline(value.iloc[0], lw=1.5, label=display_name(baseline) if label else None, **style[baseline])


# ---------------------------------------------------------------------- figures

def plot_learning_curves(history, summary, style, path, window=50):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for agent in agent_order(history.agent.unique()):
        curve = history[history.agent == agent].groupby("update").reward_per_trial.mean()
        ax.plot(curve.index, smooth(curve.values, min(window, len(curve))), label=display_name(agent), **style[agent])
    baseline_lines(ax, summary, style)
    ax.axhline(CHANCE, color="lightgrey", lw=1, zorder=0)
    ax.set(xlabel="Training update", ylabel="Reward per trial", ylim=(0.4, 0.7))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves_by_seed(history, summary, style, path, window=50):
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
        baseline_lines(ax, summary, style, label=False)
        ax.axhline(CHANCE, color="lightgrey", lw=1, zorder=0)
        ax.set_title(f"{display_name(agent)} ({data.seed.nunique()} seeds)", fontsize=14)
        ax.set_ylim(0.4, 0.7)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supxlabel("Training update")
    fig.supylabel("Reward per trial")
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_test_summary(summary, style, path):
    """One dot per seed, a bar at the mean, baselines as lines."""
    rnn = summary.dropna(subset=["seed"])
    agents = agent_order(rnn.agent.unique())
    measures = {"test_reward": ("Reward per trial", (0.4, 0.7), CHANCE),
                "test_correct": ("P(correct choice)", (0.3, 1.0), 0.5),
                "reward_effect": ("Reward effect on stay", (-0.2, 0.6), 0.0),
                "mb_index": ("Model-based index", (-0.3, 1.3), 0.0)}
    fig, axes = plt.subplots(1, len(measures), figsize=(6.5 * len(measures), 6.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (measure, (label, ylim, null)) in zip(axes, measures.items()):
        for x, agent in enumerate(agents):
            values = rnn.loc[rnn.agent == agent, measure].to_numpy()
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values,
                       color=style[agent]["color"], s=30, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.nanmean(values)] * 2, color=style[agent]["color"], lw=3)
        baseline_lines(ax, summary, style, measure)
        ax.axhline(null, color="lightgrey", lw=1, zorder=0)
        ax.set_xticks(range(len(agents)), [display_name(a) for a in agents], rotation=50, ha="right", fontsize=11)
        ax.set(ylim=ylim, xlim=(-0.5, len(agents) - 0.5))
        ax.set_ylabel(label, fontsize=16)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_stay_probabilities(summary, path):
    """Bars: mean over seeds (with s.e.m.) for RNN variants; single values for the baselines."""
    agents = agent_order(summary.agent.unique())
    n_cols = 4
    n_rows = int(np.ceil(len(agents) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, agent in zip(axes, agents):
        values = summary.loc[summary.agent == agent, STAY_COLUMNS]
        err = values.sem() if len(values) > 1 else None
        ax.bar(range(4), values.mean(), yerr=err, capsize=3,
               color=["#4477aa", "#4477aa", "#ee6677", "#ee6677"], alpha=0.85)
        ax.axhline(0.5, color="k", lw=1, ls=":")
        ax.set_xticks(range(4), STAY_LABELS, fontsize=9)
        ax.set_title(display_name(agent) + (f" ({len(values)} seeds)" if len(values) > 1 else ""), fontsize=12)
        ax.set_ylim(0, 1)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supylabel("Stay probability")
    fig.tight_layout()
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_block_switches(trials, style, path, before=5, after=25):
    """P(correct choice) around each switch between good-port blocks: on every trial, whether the
    choice was the one that commonly leads to the good port in the block in force on that trial
    (so it falls at the switch and recovers as the agent adapts). Each seed's switches are
    averaged first; the line is the mean over seeds, the band +- s.e.m. over seeds."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(-before, after)
    for agent in agent_order(trials.agent.unique()):
        by_seed, n_switches = [], 0
        for _, seed_trials in trials[trials.agent == agent].groupby("seed", dropna=False):  # baselines: no seed
            windows = []
            for _, session in seed_trials.groupby("episode"):
                block = session.block.to_numpy()
                choice = session.choice.to_numpy()
                correct = session.correct_action.to_numpy()
                for i in np.flatnonzero(block[1:] != block[:-1]) + 1:
                    if i < before or i + after > len(block) or "NEUTRAL" in block[i - before:i + after]:
                        continue
                    if len(set(block[i:i + after])) > 1 or len(set(block[i - before:i])) > 1:
                        continue  # another switch inside the window
                    windows.append(choice[i - before:i + after] == correct[i - before:i + after])
            if windows:
                by_seed.append(np.mean(windows, axis=0))
                n_switches += len(windows)
        if not by_seed:
            continue
        by_seed = np.array(by_seed)
        mean = by_seed.mean(0)
        seeds = f"{len(by_seed)} seeds, " if len(by_seed) > 1 else ""
        line, = ax.plot(x, mean, label=f"{display_name(agent)} ({seeds}{n_switches} switches)", **style[agent])
        if len(by_seed) > 1:
            sem = by_seed.std(0, ddof=1) / np.sqrt(len(by_seed))
            ax.fill_between(x, mean - sem, mean + sem, color=line.get_color(), alpha=0.15, lw=0)
    ax.axvline(-0.5, color="k", lw=1, ls="--")
    ax.axhline(0.5, color="lightgrey", lw=1, zorder=0)
    ax.set(xlabel="Trials from block switch", ylabel="P(correct choice)", ylim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11)
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


STILL_IMPROVING = 0.01  # gain in test reward over the last quarter of training that counts as "still improving"


def saturation_table(summary):
    """Per variant: plateau reward, updates to reach it (median and quartiles over seeds that
    learned), and how many seeds were still improving when training stopped."""
    rnn = summary.dropna(subset=["seed"])
    rows = []
    for agent in agent_order(rnn.agent.unique()):
        d = rnn[rnn.agent == agent]
        reached = d.updates_to_plateau.dropna()
        rows.append({"agent": agent, "seeds": len(d), "learned": len(reached),
                     "plateau_reward": d.plateau_reward.mean(),
                     "updates_to_plateau_median": reached.median(),
                     "updates_to_plateau_q25": reached.quantile(0.25),
                     "updates_to_plateau_q75": reached.quantile(0.75),
                     "still_improving": int((d.gain_last_quarter > STILL_IMPROVING).sum()),
                     "diverged": int(d.diverged_at_update.notna().sum()) if "diverged_at_update" in d else 0})
    return pd.DataFrame(rows)


def plot_test_curves(checkpoints, summary, style, path):
    """Frozen-weight test measures at checkpoints during training, mean +- s.e.m. over seeds."""
    measures = {"test_reward": ("Reward per trial", (0.45, 0.68)),
                "test_correct": ("P(correct choice)", (0.4, 0.9)),
                "mb_index": ("Model-based index", (-0.3, 1.6))}
    fig, axes = plt.subplots(1, 3, figsize=(25, 6.5), layout="constrained")
    for ax, (measure, (label, ylim)) in zip(axes, measures.items()):
        for agent in agent_order(checkpoints.agent.unique()):
            by_update = checkpoints[checkpoints.agent == agent].groupby("update")[measure]
            mean, sem = by_update.mean(), by_update.sem()
            ax.plot(mean.index, mean.values, label=display_name(agent), **style[agent])
            ax.fill_between(mean.index, mean - sem, mean + sem, color=style[agent]["color"], alpha=0.15, lw=0)
        baseline_lines(ax, summary, style, measure, label=False)
        ax.set(xlabel="Training update", ylim=ylim)
        ax.set_ylabel(label, fontsize=18)
    for baseline in BASELINES:
        if baseline in summary.agent.values:
            axes[-1].plot([], [], label=display_name(baseline), **style[baseline])
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11)
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def plot_test_curves_by_seed(checkpoints, summary, style, path):
    """Test reward over training for every seed, one panel per variant, with the median update
    at which seeds reach their plateau (dashed). A diverged run's curve stops where it diverged."""
    agents = agent_order(checkpoints.agent.unique())
    table = saturation_table(summary).set_index("agent")
    n_cols = min(3, len(agents))  # fewer panels than columns: no empty ones
    n_rows = int(np.ceil(len(agents) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4.5 * n_rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, agent in zip(axes, agents):
        data = checkpoints[checkpoints.agent == agent]
        colour = style[agent]["color"]
        for _, run in data.groupby("seed"):
            ax.plot(run["update"], run.test_reward, color=colour, lw=0.8, alpha=0.35)
        mean = data.groupby("update").test_reward.mean()
        ax.plot(mean.index, mean.values, color=colour, lw=3)
        baseline_lines(ax, summary, style, label=False)
        ax.axhline(CHANCE, color="lightgrey", lw=1, zorder=0)
        title = agent
        if agent in table.index:
            row = table.loc[agent]
            if not np.isnan(row.updates_to_plateau_median):
                ax.axvline(row.updates_to_plateau_median, color="k", ls="--", lw=1.2)
            title += (f"\nplateau {row.plateau_reward:.3f}, reached by ~{row.updates_to_plateau_median:.0f} "
                      f"updates ({int(row.learned)}/{int(row.seeds)} learned, {int(row.still_improving)} still improving"
                      + (f", {int(row.diverged)} diverged" if row.diverged else "") + ")")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0.4, 0.7)
    for ax in axes[len(agents):]:
        ax.axis("off")
    fig.supxlabel("Training update")
    fig.supylabel("Test reward per trial")
    fig.tight_layout()
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


def regression_table(trials, summary):
    """stay_regression (cogreps/evaluation.py) fitted to each agent's test trials, one row per
    agent and seed (baselines: one row, seed NaN)."""
    baselines = set(summary.agent[summary.seed.isna()])
    rows = []
    for (agent, seed), d in trials.groupby(["agent", "seed"]):
        rows.append({"agent": agent, "seed": np.nan if agent in baselines else seed,
                     **stay_regression(d)})
    return pd.DataFrame(rows)


def plot_stay_regression(regression, style, path):
    """Regression coefficients per predictor: one dot per seed, a bar at the mean, baselines as lines."""
    rnn = regression.dropna(subset=["seed"])
    agents = agent_order(rnn.agent.unique())
    labels = {"correct": "Correct", "bias": "Bias (left)", "outcome": "Outcome",
              "transition": "Transition", "transition_x_outcome": "Transition × outcome"}
    fig, axes = plt.subplots(1, len(REGRESSORS), figsize=(5.5 * len(REGRESSORS), 6.5),
                             sharey=True, layout="constrained")
    rng = np.random.default_rng(0)
    for ax, predictor in zip(axes, REGRESSORS):
        column = f"reg_{predictor}"
        for x, agent in enumerate(agents):
            values = rnn.loc[rnn.agent == agent, column].to_numpy()
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values,
                       color=style[agent]["color"], s=25, zorder=3)
            if np.isfinite(values).any():
                ax.plot([x - 0.3, x + 0.3], [np.nanmean(values)] * 2, color=style[agent]["color"], lw=3)
        for baseline in BASELINES:
            value = regression.loc[regression.agent == baseline, column]
            if len(value) and np.isfinite(value.iloc[0]):
                ax.axhline(value.iloc[0], lw=1.5, label=display_name(baseline), **style[baseline])
        ax.axhline(0, color="lightgrey", lw=1, zorder=0)
        ax.set_xticks(range(len(agents)), [display_name(a) for a in agents], rotation=50, ha="right", fontsize=10)
        ax.set_title(labels[predictor], fontsize=16)
    axes[0].set_ylabel("Coefficient (log-odds of staying)", fontsize=16)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("stay ~ correct + bias + outcome + transition + transition × outcome "
                 "(previous trial; fitted per seed to its test trials)", fontsize=14)
    fit_labels(fig)  # shrink axis labels longer than their axes
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- main

def make_figures(folder, summary, history, checkpoints, trials, regression, style):
    """Every per-agent figure, from the given (possibly filtered) tables, into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    if history is not None:
        plot_learning_curves(history, summary, style, folder / "learning_curves.png")
        plot_learning_curves_by_seed(history, summary, style, folder / "learning_curves_by_seed.png")
    if summary.seed.notna().any():
        plot_test_summary(summary, style, folder / "test_summary.png")
    plot_stay_probabilities(summary, folder / "stay_probabilities.png")
    if checkpoints is not None and len(checkpoints):
        plot_test_curves(checkpoints, summary, style, folder / "test_curves.png")
        plot_test_curves_by_seed(checkpoints, summary, style, folder / "test_curves_by_seed.png")
    plot_block_switches(trials, style, folder / "block_switches.png")
    plot_stay_regression(regression, style, folder / "stay_regression.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results/two_step_variants")
    parser.add_argument("--exclude", nargs="+", default=[],
                        help="leave out agents whose name starts with any of these")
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
        return table[~table.agent.str.startswith(tuple(args.exclude))] if args.exclude else table

    def read(name):
        path = (tests if name in ("summary.csv", "test_trials.csv.gz") else results) / name
        return keep(pd.read_csv(path)).rename(columns=LEGACY_NAMES) if path.exists() else None

    # Everything the figures are made from
    use_style()
    summary = read("summary.csv")
    history = read("history.csv.gz")
    checkpoints = read("checkpoints.csv.gz")
    trials = read("test_trials.csv.gz")
    trials["seed"] = trials.seed.fillna(0)  # baselines have no seed
    regression = regression_table(trials, summary)
    regression.to_csv(tests / "stay_regression.csv", index=False)
    style = colours(agent_order(summary.agent.unique()))  # the same colours in every folder
    baselines = set(summary.agent[summary.seed.isna()])

    # Figures about the whole job
    if (results / "config.json").exists() and (results / "resolved_variants.json").exists():
        plot_settings(results, figures / "settings.png")
    trained = summary.seed.notna().any()
    if trained:
        level = learned_level(results)
        outcomes = learning_outcomes(summary, level, checkpoints)
        outcomes.to_csv(tests / "learning_outcomes.csv", index=False)
        plot_learning_outcomes(outcomes, level, figures / "learning_outcomes.png", order=agent_order)

    # Every agent, then only the seeds that learned (baselines in both)
    # With --tests, the checkpoint test curves (on the job's own sessions) aren't redrawn: their reference lines
    # would come from the new sessions. They stay in the job's figures/.
    figure_checkpoints = None if args.tests else checkpoints
    make_figures(figures / "all", summary, history, figure_checkpoints, trials, regression, style)
    if trained:
        learned = set(zip(outcomes.agent, outcomes.seed)) - {
            (a, s) for a, s, o in zip(outcomes.agent, outcomes.seed, outcomes.outcome) if o != "learned"}

        def learners(table):
            if table is None:
                return None
            is_learner = [a in baselines or (pd.notna(s) and (a, int(s)) in learned)
                          for a, s in zip(table.agent, table.seed)]
            return table[is_learner]

        if learners(summary).seed.notna().any():
            make_figures(figures / "learners", learners(summary), learners(history), learners(figure_checkpoints),
                         learners(trials), learners(regression), style)
        else:
            print("No seed learned, so there are no learners/ figures")

    if checkpoints is not None:
        for name, table in [("saturation.csv", summary)] + (
                [("saturation_learners.csv", learners(summary))] if trained else []):
            saturation_table(table).to_csv(tests / name, index=False)
        print(f"Saturation, all seeds (gain over the last quarter of training > {STILL_IMPROVING} = "
              f"still improving):")
        print(saturation_table(summary).round(3).to_string(index=False))
    print(f"Figures saved to {figures}/ (all/ for every seed, learners/ for the seeds that learned)")


if __name__ == "__main__":
    main()
