"""
Compare finished scripts/train.py jobs side by side, one column per results folder (e.g. the
conditions of an ablation): how many seeds learned, and test measures of the seeds that learned.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment, after the jobs (and their plots, which
write learning_outcomes.csv) have finished:
    python scripts/compare_jobs.py --results results/27_11_26_two_step_pfcbg_ablation/* \
        --out results/27_11_26_two_step_pfcbg_ablation/comparison

Each folder's label is its name (or --labels). With several variants in a folder, --agent picks
one (default: the folder's only RNN variant). Saves <out>.png and <out>.csv:
    outcomes        share of seeds that learned, learned then lost it, or never learned
    test reward     each learner's test reward per trial (dots) and the mean; with greedy
                    tests (evaluation greedy_test) also the mean with greedy actions (open
                    diamond); lines: the strategy baselines of the first folder
    model-based index (two-step) or inference score (TwoAFC), updates to learn: the same for
                    the learners
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cogreps.plotting import OUTCOME_COLOURS, use_style
from cogreps.variants import display_name

BASELINE_STYLE = {"inference": ("k", "--"), "model_based": ("0.35", "-."), "model_free": ("0.6", ":"),
                  "bayes (ideal)": ("k", "--"), "q_learning": ("0.6", ":")}


def load(folder, agent):
    """The chosen agent's summary rows and learning outcomes, and the folder's baselines."""
    summary = pd.read_csv(folder / "summary.csv")
    baselines = summary[summary.seed.isna()]
    runs = summary[summary.seed.notna()]
    if agent is None:
        if runs.agent.nunique() != 1:
            raise SystemExit(f"{folder} has several variants ({sorted(runs.agent.unique())}): pick one with --agent")
        agent = runs.agent.iloc[0]
    runs = runs[runs.agent == agent].astype({"seed": int})
    outcomes_path = folder / "learning_outcomes.csv"
    if not outcomes_path.exists():
        raise SystemExit(f"No {outcomes_path}: plot the job first (scripts/plot.py)")
    outcomes = pd.read_csv(outcomes_path).query("agent == @agent").astype({"seed": int})
    runs = runs.merge(outcomes[["seed", "outcome"]], on="seed")
    return runs, baselines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", required=True, help="results folders, in plotting order")
    parser.add_argument("--labels", nargs="+", help="one per folder (default: folder names)")
    parser.add_argument("--agent", help="the variant to compare, if a folder has several")
    parser.add_argument("--out", required=True, help="path for <out>.png and <out>.csv")
    args = parser.parse_args()
    folders = [Path(f) for f in args.results if (Path(f) / "summary.csv").exists()]
    labels = args.labels or [f.name for f in folders]
    if len(labels) != len(folders):
        raise SystemExit("give one label per results folder")

    data = [load(f, args.agent) for f in folders]
    rows = []
    for label, (runs, _) in zip(labels, data):
        learners = runs[runs.outcome == "learned"]
        row = {"condition": label, "seeds": len(runs)}
        row.update({o: (runs.outcome == o).mean() for o in OUTCOME_COLOURS})
        for m in ("test_reward", "greedy_test_reward", "test_correct", "greedy_test_correct",
                  "mb_index", "test_inference", "updates_to_learn"):
            if m in learners:
                row[f"{m} (learners)"] = learners[m].mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)
    print(table.round(3).to_string(index=False))

    use_style()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 4, figsize=(6 + 2.6 * len(labels), 5.5), layout="constrained")

    # Learning outcomes
    ax = axes[0]
    bottom = np.zeros(len(labels))
    for outcome, colour in OUTCOME_COLOURS.items():
        share = table[outcome].to_numpy()
        ax.bar(x, share, bottom=bottom, color=colour, label=outcome, width=0.7)
        bottom += share
    ax.set(ylim=(0, 1), ylabel="Share of seeds", title="Learning outcome")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=10, frameon=False)

    # Learners' test measures: dots per seed, bar = mean
    rng = np.random.default_rng(0)
    greedy_labelled = False
    signature = (("mb_index", "Model-based index") if any("mb_index" in r for r, _ in data)
                 else ("test_inference", "Inference score"))  # two-step | TwoAFC
    for ax, measure, title in ((axes[1], "test_reward", "Test reward per trial"),
                               (axes[2], *signature),
                               (axes[3], "updates_to_learn", "Updates to learn")):
        for i, (runs, _) in enumerate(data):
            if measure not in runs:
                continue
            values = runs.loc[runs.outcome == "learned", measure].dropna()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=12, color="C0", alpha=0.5)
            if len(values):
                ax.hlines(values.mean(), i - 0.3, i + 0.3, color="C0", lw=3)
            greedy = f"greedy_{measure}"
            if greedy in runs and runs.loc[runs.outcome == "learned", greedy].notna().any():
                ax.scatter(i, runs.loc[runs.outcome == "learned", greedy].mean(), marker="D", s=60,
                           facecolor="none", edgecolor="C3", lw=1.5, zorder=3,
                           label=None if greedy_labelled else "greedy actions (mean)")
                greedy_labelled = True
        baselines = data[0][1]
        if measure in baselines:
            for _, b in baselines.iterrows():
                colour, ls = BASELINE_STYLE.get(b.agent, ("0.5", "-"))
                ax.axhline(b[measure], color=colour, ls=ls, lw=1.2, label=display_name(b.agent))
        ax.set_title(title + " (learners)")
        if measure == "test_reward":
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=10, frameon=False, ncol=2)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=40, ha="right", fontsize=10)
    fig.savefig(out.with_suffix(".png"))
    print(f"Saved {out.with_suffix('.png')} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
