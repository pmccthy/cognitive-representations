"""
Shared plotting style and helpers.
Author: patrick.mccarthy@dpag.ox.ac.uk
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .variants import display_name, full_settings

STYLE_PATH = Path(__file__).parent / "cogreps.mplstyle"


def use_style():
    """Apply the repo-wide matplotlib style globally."""
    plt.style.use(str(STYLE_PATH))


def fit_labels(fig, min_size=6):
    """Shrink any axis label that is longer than its axes (the repo style's large labels can overflow a short
    axis and be cut off in the saved figure). Call before saving."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_window_extent(renderer)
        for label, room, along in ((ax.yaxis.label, box.height, "height"), (ax.xaxis.label, box.width, "width")):
            if not label.get_text() or not label.get_visible():
                continue
            size = label.get_fontsize()
            while size > min_size and getattr(label.get_window_extent(renderer), along) > room:
                size -= 1
                label.set_fontsize(size)


def smooth(x, window):
    """Centred moving average over `window` samples.

    Edges average over the samples that exist, so the output has the same length as the
    input and isn't pulled towards zero at the start and end.
    """
    x = np.asarray(x, dtype=float)
    kernel = np.ones(window)
    total = np.convolve(x, kernel, mode="same")
    count = np.convolve(np.ones_like(x), kernel, mode="same")
    return total / count


# ---------------------------------------------------------------------- shared result figures
# Used by the plotting scripts for both tasks.

def show(value):
    """A setting as table text."""
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(show(v) for v in value) if value else "–"
    if isinstance(value, dict):
        return ", ".join(f"{k} {show(v)}" for k, v in value.items())
    return str(value)


def draw_table(ax, title, rows, columns=None, fontsize=11):
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    table = ax.table(cellText=rows, colLabels=columns, loc="upper left", cellLoc="left",
                     colLoc="left", edges="horizontal")
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.auto_set_column_width(list(range(len(rows[0]))))
    table.scale(1, 1.5)
    if columns:
        for i in range(len(columns)):
            table[0, i].set_text_props(fontweight="bold")


def plot_settings(results, path):
    """Tables of everything a job was run with, from its config.json, resolved_variants.json
    and provenance records (written by scripts/train_two_step.py)."""
    config = json.loads((results / "config.json").read_text())
    resolved = json.loads((results / "resolved_variants.json").read_text())
    launches = [json.loads(f.read_text()) for f in sorted((results / "provenance").glob("*/git.json"))]

    # Settings shared by the whole job
    training = {k: v for k, v in config["training"].items() if k != "workers"}
    if isinstance(training.get("seeds"), list):
        training["seeds"] = f"{len(training['seeds'])} ({min(training['seeds'])}-{max(training['seeds'])})"
    shared = {"Task": config["task"], "Training": training, "Evaluation (test sessions)": config["evaluation"]}

    # One row per variant
    columns = ["Variant", "Core", "PFC units", "BG units", "BG gets obs", "RL to PFC", "Predicts",
               "Action to pred.", "n_back", "Inputs", "lr PFC / BG", "Clip grad", "Gamma", "Bootstrap",
               "Loss weights"]
    variant_rows = []
    for name, s in resolved.items():
        s = full_settings(s, saved=True)  # older results: their names and what they did
        m, a = s["model"], s["agent"]
        variant_rows.append([
            name, m["core"], show(m["hidden_size"]), show(m["readout_hidden"]),
            show(m["readout_obs"]), show(not m["detach_readout"]),
            show(m["predict"]) + (" (mse)" if "obs" in m["predict"] and a["obs_loss"] == "mse" else ""),
            show(m["predict_via"] if m["predict"] else None), show(m["n_back"]),
            show(a.get("inputs")), f"{show(a.get('lr'))} / {show(a.get('lr_bg'))}", show(a["clip_grad"]),
            show(a.get("gamma")), show(a.get("bootstrap", False)), show(s["loss_weights"]),
        ])
    baseline_rows = [[name, p["class"], show({k: v for k, v in p.items() if k != "class"})]
                     for name, p in config.get("baselines", {}).items()]

    # Layout: header, shared settings side by side, variants, baselines
    n_shared = max(len(v) for v in shared.values())
    heights = [0.9, 0.35 * n_shared + 0.6, 0.35 * len(variant_rows) + 0.9,
               0.35 * max(len(baseline_rows), 1) + 0.9]
    fig = plt.figure(figsize=(22, sum(heights)))
    grid = fig.add_gridspec(4, 3, height_ratios=heights, hspace=0.25)

    ax = fig.add_subplot(grid[0, :])
    ax.axis("off")
    lines = [f"Results: {results}"]
    for launch in launches:
        state = "with uncommitted changes" if launch.get("uncommitted_changes") else "clean"
        lines.append(f"Launched {launch.get('time', '?')[:16].replace('T', ' ')}  |  commit "
                     f"{launch.get('commit', '?')[:10]} ({state})")
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=13, family="monospace")

    for i, (title, settings) in enumerate(shared.items()):
        draw_table(fig.add_subplot(grid[1, i]), title, [[k, show(v)] for k, v in settings.items()])
    draw_table(fig.add_subplot(grid[2, :]), "Variants", variant_rows, columns, fontsize=10)
    if baseline_rows:
        draw_table(fig.add_subplot(grid[3, :]), "Baselines", baseline_rows,
                   ["Name", "Class", "Parameters"])
    fig.savefig(path)
    plt.close(fig)


OUTCOME_COLOURS = {"learned": "#228833", "learned, then lost it": "#ccbb44", "never learned": "#bbbbbb"}


def learned_level(results):
    """The job's learned level (config.json), or 0.55 for results without a config."""
    config = results / "config.json"
    return json.loads(config.read_text())["training"].get("learned_level", 0.55) if config.exists() else 0.55


def learning_outcomes(summary, level, checkpoints=None):
    """Classify each trained seed by its frozen-weight test reward per trial:
        learned                final test reward (summary.csv) above `level`
        learned, then lost it  final test reward at or below `level` (or no completed trials),
                               but above it at some point during training: at a checkpoint test
                               (smoothed over 3 checkpoints) if there are any, otherwise its
                               smoothed training reward passed it (updates_to_learn)
        never learned          neither
    Also flags runs whose training diverged (they are classified by their last good weights)."""
    rnn = summary.dropna(subset=["seed"]).copy()
    rnn["seed"] = rnn.seed.astype(int)
    if checkpoints is not None:
        ck = checkpoints.assign(seed=checkpoints.seed.astype(int)).sort_values("update")
        peak = ck.groupby(["agent", "seed"]).test_reward.apply(
            lambda r: r.rolling(3, center=True, min_periods=1).mean().max())
        ever = [peak.get((a, sd), np.nan) > level for a, sd in zip(rnn.agent, rnn.seed)]
    else:
        ever = rnn.updates_to_learn.notna().to_list()
    final = (rnn.test_reward > level).to_list()  # NaN (no completed trials) counts as not learned
    outcome = ["learned" if f else "learned, then lost it" if e else "never learned"
               for f, e in zip(final, ever)]
    diverged = rnn.diverged_at_update.notna() if "diverged_at_update" in rnn else False
    return pd.DataFrame({"agent": rnn.agent, "seed": rnn.seed, "outcome": outcome,
                         "final_test_reward": rnn.test_reward, "diverged": diverged})


def plot_learning_outcomes(outcomes, level, path, order=sorted):
    """Stacked bars: share of seeds in each learning outcome, per variant (in order(names))."""
    agents = order(outcomes.agent.unique())
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(agents) + 4), 6.5), layout="constrained")
    bottom = np.zeros(len(agents))
    totals = np.array([(outcomes.agent == a).sum() for a in agents])
    for outcome, colour in OUTCOME_COLOURS.items():
        counts = np.array([((outcomes.agent == a) & (outcomes.outcome == outcome)).sum() for a in agents])
        share = counts / totals
        ax.bar(range(len(agents)), share, bottom=bottom, color=colour, label=outcome, width=0.75)
        for x, (c, sh, b) in enumerate(zip(counts, share, bottom)):
            if c:
                ax.text(x, b + sh / 2, str(c), ha="center", va="center", fontsize=11)
        bottom += share
    for x, a in enumerate(agents):
        d = outcomes[outcomes.agent == a]
        label = f"n={len(d)}" + (f"\n{int(d.diverged.sum())} diverged" if d.diverged.any() else "")
        ax.text(x, 1.02, label, ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(agents)), [display_name(a) for a in agents], rotation=50, ha="right", fontsize=11)
    ax.set(ylim=(0, 1.15), ylabel="Share of seeds")
    ax.set_title(f"Learning outcome (test reward per trial vs learned level {level})", fontsize=14)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=12)
    fig.savefig(path)
    plt.close(fig)
