"""
Summarise a hyperparameter search set up by scripts/make_search.py: how often networks learned,
how much experience they needed, and how well they did, per condition and over each pair of
settings. Works part-way through a search too (with the networks finished so far).
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/summarise_search.py --search scripts/01_12_26_2afc_search/search.json

Saves in the search's results folder:
    search_runs.csv      one row per network: its condition's settings, learning outcome
                         (learned / learned, then lost it / never learned, as learning_outcomes.csv)
                         and summary measures. A two-step network completing fewer than half the
                         trials its test sessions allow has stalled: its test reward is NaN and it
                         counts as not learned
    search_summary.csv   one row per condition and variant: networks finished, success rate (share
                         learned), lost rate, mean test reward, and over the networks that learned:
                         the task's key measure (mb_index, test_inference or test_regret) and the
                         median training trials to the plateau (trials_to_plateau)
    figures/search_<variant>_<measure>.png  heatmaps over each pair of searched settings, each
                         cell pooling the networks of every condition with that pair (so averaged
                         over the other settings), labelled with its number of networks
and prints the best conditions for each variant.
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cogreps.plotting import learning_outcomes
from cogreps.variants import display_name
from train import TASKS, load_config, task_name


STALLED_SHARE = 0.5


def load_runs(search, conditions):
    """Every finished network of every condition, with its condition's settings."""
    keys = list(search["grid"])
    tables = []
    for _, cond in conditions.iterrows():
        config = load_config(cond["config"])
        out = Path(config["out"])
        summaries = [json.loads(p.read_text()) for p in sorted(out.glob("runs/*/summary.json"))]
        if not summaries:
            continue
        summary = pd.DataFrame(summaries)
        # Stalled networks (two-step: fewer than half the test session's trials completed) have a
        # test reward from a handful of trials or none: NaN, so they count as not learned
        min_trials = STALLED_SHARE * (config["evaluation"].get("n_trials") or 0)
        if "test_trials" in summary:
            summary.loc[summary.test_trials < min_trials, "test_reward"] = np.nan
        checkpoints = [pd.read_csv(p) for p in sorted(out.glob("runs/*/checkpoints.csv.gz"))]
        level = config["training"]["learned_level"]
        outcomes = learning_outcomes(summary, level, pd.concat(checkpoints) if checkpoints else None)
        table = summary.merge(outcomes[["agent", "seed", "outcome"]], on=["agent", "seed"])
        for k in keys:
            table[k] = cond[k]
        table["condition"] = cond["condition"]
        tables.append(table)
    if not tables:
        raise SystemExit("No finished networks yet")
    return pd.concat(tables, ignore_index=True)


def summarise(runs, key):
    def stats(g):
        learned = g[g.outcome == "learned"]
        return pd.Series({
            "networks": len(g),
            "success_rate": (g.outcome == "learned").mean(),
            "lost_rate": (g.outcome == "learned, then lost it").mean(),
            "test_reward": g.test_reward.mean(),
            f"{key}_learners": learned[key].mean() if len(learned) else np.nan,
            "trials_to_plateau_learners": learned.trials_to_plateau.median() if len(learned) else np.nan,
        })
    return runs.groupby(["condition", "agent"]).apply(stats, include_groups=False).reset_index()


# name: (which networks count, how to pool them, colour map, title). A cell's n is the number of
# networks that count: all of them for the success rate, those that learned for the rest.
ALL = lambda g: g
LEARNED = lambda g: g[g.outcome == "learned"]
MEASURES = {
    "success_rate": (ALL, lambda g: (g.outcome == "learned").mean(), "viridis",
                     "share of networks that learned"),
    "trials_to_plateau": (LEARNED, lambda g: g.trials_to_plateau.median(), "viridis_r",
                          "median training trials to the plateau (networks that learned; n = those)"),
}


def number(v):
    return f"{v / 1000:.0f}k" if abs(v) >= 10_000 else f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"


def heatmaps(runs, keys, variant, measure, which, pool, cmap, title, path):
    keys = [k for k in keys if runs[k].nunique() > 1]
    pairs = list(itertools.combinations(keys, 2))
    if not pairs:
        return
    n_cols = min(3, len(pairs))
    n_rows = int(np.ceil(len(pairs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), squeeze=False,
                             layout="constrained")
    data = runs[runs.agent == variant]
    def cell_stats(g):
        g = which(g)
        return pd.Series({"value": pool(g) if len(g) else np.nan, "n": len(g)})

    cells = {pair: data.groupby(list(pair)).apply(cell_stats, include_groups=False) for pair in pairs}
    values = pd.concat([c.value for c in cells.values()])
    lo, hi = (np.nanmin(values), np.nanmax(values)) if values.notna().any() else (0, 1)
    if measure == "success_rate":
        lo, hi = 0, 1
    for ax, (x, y) in zip(axes.flat, pairs):
        cell = cells[(x, y)]
        xs, ys = sorted(data[x].unique()), sorted(data[y].unique())
        grid = np.full((len(ys), len(xs)), np.nan)
        counts = np.zeros_like(grid)
        present = np.zeros(grid.shape, bool)  # some network of the variant has this pair
        for (vx, vy), row in cell.iterrows():
            grid[ys.index(vy), xs.index(vx)] = row.value
            counts[ys.index(vy), xs.index(vx)] = row.n
            present[ys.index(vy), xs.index(vx)] = True
        image = ax.imshow(grid, origin="lower", cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        for i, j in itertools.product(range(len(ys)), range(len(xs))):
            if present[i, j]:
                text = "–" if np.isnan(grid[i, j]) else number(grid[i, j])
                shade = 0.5 if np.isnan(grid[i, j]) else (grid[i, j] - lo) / ((hi - lo) or 1)
                if cmap.endswith("_r"):
                    shade = 1 - shade
                colour = "grey" if np.isnan(grid[i, j]) else "black" if shade > 0.6 else "white"
                ax.text(j, i, f"{text}\nn={int(counts[i, j])}", ha="center", va="center", fontsize=8,
                        color=colour)
        ax.set_xticks(range(len(xs)), [f"{v:g}" if isinstance(v, (int, float)) else v for v in xs])
        ax.set_yticks(range(len(ys)), [f"{v:g}" if isinstance(v, (int, float)) else v for v in ys])
        ax.set_xlabel(x.split(".")[-1])
        ax.set_ylabel(y.split(".")[-1])
    for ax in axes.flat[len(pairs):]:
        ax.axis("off")
    fig.colorbar(image, ax=axes, shrink=0.8, label=measure)
    fig.suptitle(f"{display_name(variant)}: {title}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", required=True, help="search file (JSON)")
    args = parser.parse_args()
    path = Path(args.search)
    search = json.loads(path.read_text())
    conditions = pd.read_csv(path.parent / "conditions.csv")
    out = Path(search["out"])
    (out / "figures").mkdir(parents=True, exist_ok=True)

    task = task_name(load_config(conditions.config[0]))
    key = TASKS[task]["key_measure"][0]
    runs = load_runs(search, conditions)
    runs.to_csv(out / "search_runs.csv", index=False)
    table = summarise(runs, key).merge(conditions.drop(columns=["config"]), on="condition")
    table.to_csv(out / "search_summary.csv", index=False)

    keys = list(search["grid"])
    measures = {**MEASURES, key: (LEARNED, lambda g: g[key].mean(),
                                  "viridis_r" if key == "test_regret" else "viridis",
                                  f"mean {key} (networks that learned; n = those)")}
    for variant in runs.agent.unique():
        for measure, (which, pool, cmap, title) in measures.items():
            heatmaps(runs, keys, variant, measure, which, pool, cmap, title,
                     out / "figures" / f"search_{variant}_{measure}.png")

    pd.set_option("display.width", 220)
    print(f"{len(runs)} networks finished, in {runs.condition.nunique()} of {len(conditions)} conditions\n")
    for variant, t in table.groupby("agent"):
        best = t.sort_values(["success_rate", "trials_to_plateau_learners"], ascending=[False, True])
        print(f"{display_name(variant)} ({variant}): best conditions")
        print(best.drop(columns=["agent"]).head(8).round(3).to_string(index=False), "\n")
    print(f"Saved to {out}/ (search_summary.csv, search_runs.csv, figures/search_*.png)")


if __name__ == "__main__":
    main()
