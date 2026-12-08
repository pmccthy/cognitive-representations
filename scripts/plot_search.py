"""
Plot a hyperparameter search from whatever is in its results folder: every condition folder
(<results>/<condition>/config.json) and every network that has finished in it
(runs/<variant>_seed<n>/summary.json), so it works part-way through a search, and after more
conditions are trained into the same folder. The settings that vary are read from the
conditions' configs, not from a search file, so a later sweep over other settings (written into
the same results folder by scripts/make_search.py with the same "out") is picked up and plotted
with the rest: rerun this script after it.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/plot_search.py --results results/30_11_26_2afc_search
    python scripts/plot_search.py --results results/30_11_26_two_step_search --where agent.gamma=0.9
    python scripts/plot_search.py --results <folder> --params agent.lr agent.gamma --measures success test_reward

Settings that vary: any config entry (task, model, agent, loss_weights, training, evaluation)
that differs between condition folders, except bookkeeping (seeds, workers, n_updates and
checkpoint_every, which follow from total_trials and batch size). agent.lr_bg is shown as
lr_bg_ratio (lr_bg / lr). A setting missing from some configs (added in a later sweep) is
"default" in those conditions.

Measures (those present are plotted): success (fraction of seeds that learned and still perform
above the condition's learned_level in the final test, as in learning_outcomes.csv), test_reward,
the task's own (TwoAFC test_inference, two-step mb_index, bandit test_correct_after_reversal),
and trials_to_plateau (seeds that learned only).
Stalled networks: a two-step network that completes fewer than half the trials a test session
allows (evaluation n_trials) has stopped doing the task; its test reward, from a handful of trials
or none, is set to NaN (left out of the means) and it counts as not learned.

Writes, in <results>/figures/search/ (or --out; a --where filter adds its own subfolder):
    search_table.csv        one row per condition and variant: its settings, networks finished,
                            and mean, s.e.m. of each measure over seeds
    marginals.png           each measure (rows) against each varied setting (columns), one line
                            per variant: the mean over conditions with that value (± s.e.m. over
                            those conditions), each condition's mean a faint dot behind it
    heatmaps/<measure>_<variant>.png   the measure over every pair of varied settings, averaged
                            over the others, values in the cells
    curves_<setting>.png    test reward through training, one panel per variant, one line per
                            value of the setting (mean over all conditions and seeds with it)
    ranking.png             each variant's best conditions by test reward, with every seed
"""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from cogreps.variants import display_name
except Exception:  # plotting doesn't need the models
    def display_name(agent):
        return agent

SECTIONS = ["task", "model", "agent", "loss_weights", "training", "evaluation"]
BOOKKEEPING = {"training.seeds", "training.workers", "training.extend", "training.n_updates",
               "training.checkpoint_every", "agent.lr_bg"}
TASK_MEASURE = {"2afc": "test_inference", "two_step": "mb_index", "bandit": "test_correct_after_reversal"}
LABELS = {"success": "Seeds that learned", "test_reward": "Test reward per trial",
          "test_inference": "Inference score", "mb_index": "Model-based index",
          "test_correct_after_reversal": "P(correct), 10 trials\nafter a reversal",
          "trials_to_plateau": "Trials to plateau", "test_correct": "P(correct choice)"}
STALLED_SHARE = 0.5  # a test session with fewer than this share of its n_trials completed: stalled
LEARNERS_ONLY = {"trials_to_plateau", *TASK_MEASURE.values()}  # averaged over seeds that learned only
TICK = {"agent.gamma": "γ", "agent.lr": "lr", "training.batch_size": "batch", "agent.lr_bg_ratio": "BG×"}
SHORT = {"agent.gamma": "gamma", "training.batch_size": "batch size", "agent.lr": "learning rate",
         "agent.lr_bg_ratio": "BG lr ÷ PFC lr", "task.n_trials": "trials per episode",
         "agent.entropy_weight": "entropy weight", "agent.critic_weight": "critic weight",
         "model.hidden_size": "PFC units", "model.n_back": "history (steps)"}
# Okabe-Ito, colour-vision safe; one colour per variant in every figure
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100})


def short(key):
    return SHORT.get(key, key.split(".")[-1].replace("_", " "))


def flatten(config):
    flat = {}
    for section in SECTIONS:
        for key, value in (config.get(section) or {}).items():
            flat[f"{section}.{key}"] = json.dumps(value) if isinstance(value, (list, dict)) else value
    if flat.get("agent.lr_bg") is not None and flat.get("agent.lr"):
        flat["agent.lr_bg_ratio"] = round(flat["agent.lr_bg"] / flat["agent.lr"], 6)
    return flat


def collect(results):
    """One row per finished network (its summary.json plus its condition's settings), the
    varied settings, the task, and the networks' checkpoint tests."""
    conditions = sorted(p.parent for p in results.glob("*/config.json"))
    if not conditions:
        raise SystemExit(f"No condition folders (<condition>/config.json) in {results}")
    configs = {c.name: json.loads((c / "config.json").read_text()) for c in conditions}
    flat = pd.DataFrame({name: flatten(cfg) for name, cfg in configs.items()}).T
    varied = [k for k in flat.columns if k not in BOOKKEEPING
              and flat[k].astype(str).nunique(dropna=False) > 1]
    flat = flat[varied].astype(object).where(flat[varied].notna(), "default")
    tasks = {cfg["task"].get("name", "two_step") for cfg in configs.values()}

    rows, curves = [], []
    for c in conditions:
        level = configs[c.name]["training"].get("learned_level")
        min_trials = STALLED_SHARE * (configs[c.name]["evaluation"].get("n_trials") or 0)
        per_update = configs[c.name]["training"]["batch_size"] * configs[c.name]["task"].get("n_trials", 1)
        for summary in sorted((c / "runs").glob("*/summary.json")):
            s = json.loads(summary.read_text())
            if s.get("test_trials") is not None and s["test_trials"] < min_trials:
                s["test_reward"] = np.nan  # stalled: see the docstring
            rows.append({"condition": c.name, **s, **flat.loc[c.name].to_dict(), "_level": level})
            ck = summary.parent / "checkpoints.csv.gz"
            if ck.exists():
                d = pd.read_csv(ck, usecols=lambda col: col in ("update", "test_reward"))
                d["trials"] = d["update"] * per_update
                d["condition"], d["agent"], d["seed"] = c.name, s["agent"], s["seed"]
                curves.append(d)
    if not rows:
        raise SystemExit(f"No finished networks (runs/*/summary.json) in {results} yet")
    runs = pd.DataFrame(rows)
    # learned and kept it: final test reward above the condition's learned level (NaN counts as not)
    runs["success"] = (runs["test_reward"] > runs.pop("_level").astype(float)).astype(float)
    for m in LEARNERS_ONLY & set(runs.columns):  # meaningless for seeds still at chance
        runs.loc[runs["success"] == 0, m] = np.nan
    curves = pd.concat(curves, ignore_index=True).merge(flat, left_on="condition", right_index=True) if curves else None
    return runs, varied, tasks, curves


def ordered(values):
    """Setting values in a sensible order: numbers ascending, "default" first."""
    vals = list(pd.unique(values))
    num = [v for v in vals if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)]
    other = sorted([v for v in vals if v not in num], key=lambda v: (v != "default", str(v)))
    return other + sorted(num)


def same(a, b):
    """Setting values equal, as numbers where both are numbers (so 0.9 matches "0.9")."""
    try:
        return math.isclose(float(a), float(b))
    except (TypeError, ValueError):
        return str(a) == str(b)


def fmt(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def condition_table(runs, varied, measures):
    g = runs.groupby(["condition", "agent"], sort=False)
    table = g[varied].first()
    table["networks"] = g.size()
    for m in measures:
        table[m] = g[m].mean()
        table[f"{m}_sem"] = g[m].sem()
    return table.reset_index()


def marginals(table, varied, measures, variants, colours, path):
    fig, axes = plt.subplots(len(measures), len(varied), figsize=(max(3.2, 1.9 * len(varied)), 1.7 * len(measures) + 0.4),
                             squeeze=False, sharey="row", layout="constrained")
    rng = np.random.default_rng(0)
    for j, key in enumerate(varied):
        values = ordered(table[key])
        for i, m in enumerate(measures):
            ax = axes[i, j]
            for k, v in enumerate(variants):
                d = table[table.agent == v]
                offset = (k - (len(variants) - 1) / 2) * 0.12
                means, sems = [], []
                for x, val in enumerate(values):
                    cell = d[d[key].astype(str) == str(val)][m].dropna()
                    ax.scatter(np.full(len(cell), x + offset) + rng.uniform(-0.03, 0.03, len(cell)), cell,
                               s=6, color=colours[v], alpha=0.25, lw=0, zorder=1)
                    means.append(cell.mean() if len(cell) else np.nan)
                    sems.append(cell.sem() if len(cell) > 1 else np.nan)
                xs = np.arange(len(values)) + offset
                ax.errorbar(xs, means, yerr=sems, color=colours[v], marker="o", ms=3.5, lw=1.2, capsize=0,
                            zorder=3, label=display_name(v) if (i, j) == (0, 0) else None)
            ax.set_xticks(range(len(values)), [fmt(v) for v in values])
            ax.margins(x=0.12, y=0.06)
            if i == len(measures) - 1:
                ax.set_xlabel(short(key))
            if j == 0:
                ax.set_ylabel(LABELS.get(m, m) + ("\n(seeds that learned)" if m in LEARNERS_ONLY else ""))
            if m == "trials_to_plateau":
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y / 1000:.0f}k"))
    n_seeds = int(table["networks"].median())
    fig.legend(loc="outside upper left", ncol=min(len(variants), 3),
               title=f"Line: mean ± s.e.m. over conditions with that value; dot: one condition (mean of up to {n_seeds} seeds)",
               title_fontsize=7, alignment="left")
    fig.savefig(path)
    return fig


def heatmaps(table, varied, measure, variant, path):
    d = table[table.agent == variant]
    pairs = list(combinations(varied, 2))
    if not pairs:
        return None
    n = len(varied) - 1
    fig, axes = plt.subplots(n, n, figsize=(2.2 * n + 0.6, 2.0 * n + 0.4), squeeze=False, layout="constrained")
    vmin, vmax = (0, 1) if measure == "success" else (np.nanmin(d[measure]), np.nanmax(d[measure]))
    cmap = "viridis_r" if measure == "trials_to_plateau" else "viridis"
    image = None
    for r in range(n):
        for c in range(n):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            ykey, xkey = varied[r + 1], varied[c]
            grid = d.pivot_table(index=d[ykey].astype(str), columns=d[xkey].astype(str), values=measure, aggfunc="mean")
            yv, xv = [fmt(v) for v in ordered(d[ykey])], [fmt(v) for v in ordered(d[xkey])]
            grid = grid.reindex(index=[str(v) for v in ordered(d[ykey])], columns=[str(v) for v in ordered(d[xkey])])
            image = ax.imshow(grid.to_numpy(float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
            for (yi, xi), val in np.ndenumerate(grid.to_numpy(float)):
                if np.isfinite(val):
                    text = f"{val / 1000:.0f}k" if measure == "trials_to_plateau" else f"{val:.2f}"
                    shade = (val - vmin) / (vmax - vmin + 1e-12)
                    if cmap.endswith("_r"):
                        shade = 1 - shade
                    ax.text(xi, yi, text, ha="center", va="center", fontsize=7,
                            color="black" if shade > 0.55 else "white")
            ax.set_xticks(range(len(xv)), xv)
            ax.set_yticks(range(len(yv)), yv)
            ax.set_xlabel(short(xkey)) if r == n - 1 else ax.set_xticklabels([])
            ax.set_ylabel(short(ykey)) if c == 0 else ax.set_yticklabels([])
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.7, label=LABELS.get(measure, measure).replace("\n", " ")
                 + (", seeds that learned" if measure in LEARNERS_ONLY else "") + "\n(mean over the other settings)")
    fig.suptitle(display_name(variant), x=0.02, ha="left", fontsize=9)
    fig.savefig(path)
    return fig


def resampled(curves, n_points=41):
    """Each network's test reward interpolated onto a common grid of training trials (conditions test at
    different points), up to the shortest network's last test."""
    end = curves.groupby(["condition", "agent", "seed"])["trials"].max().min()
    grid = np.linspace(0, end, n_points)
    out = []
    for (cond, agent, seed), d in curves.groupby(["condition", "agent", "seed"], sort=False):
        d = d.sort_values("trials")
        out.append(pd.DataFrame({"condition": cond, "agent": agent, "seed": seed, "trials": grid,
                                 "test_reward": np.interp(grid, d["trials"], d["test_reward"])}))
    return pd.concat(out, ignore_index=True)


def curves_by(curves, key, variants, path):
    values = ordered(curves[key])
    colours = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(values)))
    on_grid = resampled(curves).merge(curves.groupby("condition")[[key]].first(), left_on="condition", right_index=True)
    fig, axes = plt.subplots(1, len(variants), figsize=(3.0 * len(variants) + 1.2, 2.4), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, v in zip(axes[0], variants):
        d = on_grid[on_grid.agent == v]
        for colour, val in zip(colours, values):
            sel = d[d[key].astype(str) == str(val)]
            if sel.empty:
                continue
            m = sel.groupby("trials")["test_reward"]
            n = sel.groupby(["condition", "seed"]).ngroups
            ax.plot(m.mean().index, m.mean(), color=colour, lw=1.3, label=f"{fmt(val)} (n={n})" if v == variants[0] else None)
        ax.set_title(display_name(v))
        ax.set_xlabel("Training trials")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        ax.margins(x=0.02)
    axes[0, 0].set_ylabel("Test reward per trial\n(mean over conditions and seeds)")
    fig.legend(title=short(key), loc="outside right center", fontsize=7, title_fontsize=7)
    fig.savefig(path)
    return fig


def ranking(runs, table, varied, variants, colours, path, top=12):
    fig, axes = plt.subplots(1, len(variants), figsize=(3.6 * len(variants), 0.22 * top + 0.9),
                             squeeze=False, layout="constrained")
    for ax, v in zip(axes[0], variants):
        d = table[table.agent == v].sort_values("test_reward", ascending=False).head(top).iloc[::-1]
        for y, (_, row) in enumerate(d.iterrows()):
            seeds = runs[(runs.agent == v) & (runs.condition == row.condition)]
            ax.scatter(seeds["test_reward"], np.full(len(seeds), y), s=8, color=colours[v], alpha=0.35, lw=0)
            ax.scatter(row.test_reward, y, s=26, color=colours[v], marker="|", lw=2)
            ax.text(1.0, y, f"{int(row.success * row.networks)}/{int(row.networks)}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7)
        ax.set_yticks(range(len(d)), [", ".join(f"{TICK.get(k, short(k))} {fmt(row[k])}" for k in varied)
                                      for _, row in d.iterrows()], fontsize=7)
        ax.set_xlabel("Test reward per trial")
        ax.set_title(f"{display_name(v)}: best {len(d)} conditions")
    fig.suptitle("Bar: mean over seeds; dots: seeds; right: seeds that learned. "
                 + "; ".join(f"{TICK[k]} = {short(k)}" for k in varied if k in TICK), fontsize=7, x=0.01, ha="left")
    fig.savefig(path)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="the search's results folder")
    parser.add_argument("--out", help="figures folder (default <results>/figures/search)")
    parser.add_argument("--params", nargs="+", help="settings to plot (default: all that vary)")
    parser.add_argument("--measures", nargs="+", help="measures to plot (default: all present)")
    parser.add_argument("--where", nargs="+", default=[], metavar="KEY=VALUE",
                        help="only conditions with these settings, e.g. agent.gamma=0.9")
    args = parser.parse_args()
    style()

    results = Path(args.results)
    runs, varied, tasks, curves = collect(results)
    for cond in args.where:
        key, value = cond.split("=", 1)
        if key not in runs:
            raise SystemExit(f"{key} doesn't vary in this search (varied: {', '.join(varied)})")
        runs = runs[runs[key].map(lambda x: same(x, value))]
    if curves is not None:
        curves = curves[curves.condition.isin(set(runs.condition))]
    if runs.empty:
        raise SystemExit(f"No finished networks with {' '.join(args.where)}")
    varied = [k for k in (args.params or varied) if runs[k].astype(str).nunique() > 1]
    measures = args.measures or [m for m in ["success", "test_reward", *[TASK_MEASURE[t] for t in tasks if t in TASK_MEASURE],
                                             "trials_to_plateau"] if m in runs and runs[m].notna().any()]
    variants = list(pd.unique(runs["agent"]))
    colours = dict(zip(variants, PALETTE))

    out = Path(args.out) if args.out else results / "figures" / "search"
    if args.where:
        out = out / "_".join(c.replace("=", "") for c in args.where)
    (out / "heatmaps").mkdir(parents=True, exist_ok=True)
    table = condition_table(runs, varied, measures)
    table.to_csv(out / "search_table.csv", index=False)
    print(f"{runs.condition.nunique()} conditions, {len(runs)} networks finished; varied: "
          f"{', '.join(short(k) for k in varied)}; measures: {', '.join(measures)}")
    if not varied:
        raise SystemExit("Nothing varies between the conditions left")

    plt.close(marginals(table, varied, measures, variants, colours, out / "marginals.png"))
    for v in variants:
        for m in measures:
            fig = heatmaps(table, varied, m, v, out / "heatmaps" / f"{m}_{v}.png")
            if fig:
                plt.close(fig)
    if curves is not None and not curves.empty:
        for key in varied:
            plt.close(curves_by(curves, key, variants, out / f"curves_{key.split('.')[-1]}.png"))
    plt.close(ranking(runs, table, varied, variants, colours, out / "ranking.png"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
