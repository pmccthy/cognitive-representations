"""Patch the decoding notebooks (after make_task_nbs.py and add_sections.py): trial balancing per condition, balanced
network draws for every decoder, balanced accuracy with per-class permutation tests marked on the confusion matrices,
tests of coding strengths / weights / angles against 0 marked on their plots, regressor correlations, and a methods
summary. Usage: python add_stats.py notebook.ipynb [...]"""
import json
import sys

MARK = "### **Methods in brief**"

METHODS = r"""### **Methods in brief**

**Steps analysed.** Every matched network runs on the same `N_SESSIONS` test sessions. Each analysis uses the first
step of each trial stage, grouped into the conditions of section 5. A network is left out if some condition has
fewer than `MIN_PER_HALF` steps in either half of the sessions (even or odd sessions; section 10 fits each half
separately). **Every step of the kept networks is used** (`BALANCE_TRIALS = False`, the default since 8 Dec), so
conditions keep their natural frequencies: rare conditions have noisier means. Plain distances between condition
means are inflated by that noise, so the RDMs used for comparisons (section 7's "full space, cross-validated", section
11 and the cross-task notebook) use cross-validated distances, which it doesn't inflate. The regressors of section 10
keep the task's own correlations, shown there. (With `BALANCE_TRIALS = True`, every condition is subsampled, in each
half, to the smallest count among the kept networks, drawn once at random, seed 0.)

**Features (one vector per network):** condition means and their PCs (section 6); condition × condition distance
matrices ("fingerprints", plain and cross-validated; section 7); raw and Procrustes-aligned PC coordinates
(sections 6b and 9); coding strengths and angles (section 10); RDM-regression weights (section 11).

**Decoders (sections 6b, 8, 9, 10 and 11)**, code in `cogreps/decoding.py`:
- **Model:** logistic regression with an L2 penalty (C = 0.1; multinomial for more than two classes) on
  standardised features (z-scored with the training networks' mean and s.d.). There is one sample per network.
- **Targets:** the variant, and each design factor (prediction loss, RL reaching the PFC, a BG layer).
- **Balancing networks:** each decoder uses one random subset of the networks (seed 0) in which every variant
  contributes the same number, equal to the smallest variant's count. For a factor, every class has the same number
  of networks, spread evenly over the variants in that class. The "networks used" column gives the count.
  (`N_DRAWS` > 1 repeats this with different subsets and averages, so that no network is left out entirely.)
- **Cross-validation:** stratified 5-fold (fewer folds if a class has fewer than 5 networks).
  Anything fitted across networks, such as section 9's Procrustes reference, is fitted on the training folds only.
  Each network's own features use only its own activity.
- **Score:** balanced accuracy (the mean of the classes' recalls). Chance is 1 / number of classes.
- **Significance:** a permutation test with `N_PERM_FP` (sections 6b, 8), `N_PERM` (9) or `N_PERM_CODING` (10, 11)
  shuffles. Each shuffle permutes the labels across the networks and reruns the whole cross-validation, and
  p = (1 + shuffles scoring at least the real score) / (1 + shuffles). With 1,000 shuffles the smallest p is 0.001.
  The same shuffles give a null for every cell of the confusion matrix, which is marked * q < 0.05, ** q < 0.01,
  *** q < 0.001 (one-sided; Benjamini–Hochberg over the diagonal, and separately over the other cells). On the diagonal: that variant is
  recognised more often than chance. Off the diagonal: that variant is mistaken for the other more often than
  chance, i.e. the decoder finds them alike. A q-value is a p-value adjusted for the number of tests: calling every
  test with q < 0.05 significant keeps the expected share of false positives among them at 5% or less.

**Encoding model (section 10):**
- **Fit:** for each network and stage, ordinary least squares, with no regularisation, of every unit's activity on
  an intercept plus ±1-coded task variables and their products. The regressors and what +1 means are in the table
  `10_regressor_codes`.
- **Collinearity:** the regressors' correlations over steps are plotted (median over networks), and the largest
  variance inflation factor is printed. Below about 5 is fine.
- **Cross-validation:** the regression is fitted separately on even and odd sessions.
- **Coding strength:** sign · √|β_even · β_odd| ÷ the network's activity spread. Noise is independent between the
  halves, so a variable that isn't coded scores around 0, positive or negative.
- **Angles:** cosines between coding vectors, cross-validated the same way.
- **Significance within a variant:** a Wilcoxon signed-rank test across its networks against 0 (one-sided, > 0,
  for strengths; two-sided for cosines), with Benjamini–Hochberg FDR over every variant × feature of the plot.
  Filled markers: q < 0.05; open: not significant; grey: too few networks (fewer than 5) to reach 0.05. On the
  angle maps, dots mark cosines with q < 0.05.
- **Differences between variants:** a Kruskal–Wallis test per feature, with FDR over the features and effect size
  ε². Stars above a feature mark q < 0.05 / 0.01 / 0.001.
- **Networks used:** these rank tests allow unequal group sizes, so all kept networks are used. Set
  `MATCH_NETWORKS_FOR_TESTS = True` to use one balanced draw (equal per variant) instead.

**RDM regression (section 11):** for each network and stage, ordinary least squares with no intercept of the
within-stage cross-validated squared distances (÷ the network's mean distance²) on binary model RDMs, one per task
term. The weights are tested and marked like the coding strengths (one-sided, > 0).
"""

CELL13_TAIL = r'''MIN_PER_HALF = 8        # steps a network needs in every condition in each half of the sessions (even / odd sessions,
                        # which section 10 fits separately); networks with fewer are left out
BALANCE_TRIALS = False  # True: subsample every condition, in each half, to the same number of steps in every network.
                        # Off since 8 Dec (Patrick): every step is used, and the RDMs that matter use cross-validated
                        # distances (section 7), which noise doesn't inflate however many steps a condition has
half_of = s.session.to_numpy() % 2
counts = s.groupby(["network", "condition"]).size().unstack().reindex(columns=CONDITIONS).fillna(0).astype(int)
counts_all = counts.copy()   # every network, before leaving any out or balancing (plotted next)
by_half = (s.groupby([s.network.to_numpy(), s.condition.to_numpy(), half_of]).size().unstack([1, 2])
           .reindex(index=counts.index, columns=pd.MultiIndex.from_product([CONDITIONS, [0, 1]])).fillna(0).astype(int))
thin = by_half.index[(by_half < MIN_PER_HALF).any(axis=1)]
if len(thin):   # e.g. networks too accurate to make enough errors of some kind
    print(f"Left out ({len(thin)}), with fewer than {MIN_PER_HALF} steps in some condition in one half of the "
          "sessions: " + ", ".join(thin))
    keep_net = ~s.network.isin(thin).to_numpy()
    s, Xs, counts, by_half = s[keep_net], Xs[keep_net], counts.drop(thin), by_half.drop(thin)
print(f"{len(CONDITIONS)} conditions; steps per condition and network: min {counts.min().min()}, "
      f"median {int(counts.median().median())}")
N_PER_HALF = None
if BALANCE_TRIALS:
    N_PER_HALF = int(by_half.min().min())
    cells = pd.Series(np.arange(len(s))).groupby([s.network.to_numpy(), s.condition.to_numpy(),
                                                  s.session.to_numpy() % 2]).indices
    rng = np.random.default_rng(0)
    take = np.sort(np.concatenate([rng.choice(ix, N_PER_HALF, replace=False) for ix in cells.values()]))
    print(f"Balanced: {N_PER_HALF} steps per condition in each half ({2 * N_PER_HALF} per condition) in every "
          f"network; {len(take):,} of {len(s):,} steps kept")
    s, Xs = s.iloc[take], Xs[take]
agent_of_net = networks.set_index("network").agent
print("networks per variant:", agent_of_net.loc[s.network.unique()].map(display_name).value_counts().to_dict())
'''

CELL22 = r'''from cogreps import decoding as dec

N_PERM_FP = 1000  # label shuffles per decoder (here and in section 8; enough for p down to 0.001)
N_DRAWS = 1       # balanced subsets of networks per decoder (equal per variant; equal per class)

factor = lambda f: info.agent.map(lambda v: f(resolved[v]["model"]))
targets = {
    "variant": info.agent.map(display_name),
    "prediction loss": factor(lambda m: "obs" in m["predict"]),
    "RL reaches PFC": factor(lambda m: not m["detach_readout"]),
    "BG layer": factor(lambda m: m["readout_hidden"] is not None),
}
CLASS_ORDER = {"variant": [display_name(v) for v in VARIANTS]}

def decode(features, y, n_perm=N_PERM_FP, transform=None, name=None):
    """Balanced draws of networks, stratified 5-fold CV of standardised L2 logistic regression, balanced accuracy,
    permutation test overall and per class (see the methods summary at the top and cogreps/decoding.py)."""
    return dec.decode(features, y, info.agent.to_numpy(), n_perm=n_perm, n_draws=N_DRAWS, transform=transform,
                      classes=CLASS_ORDER.get(name))

def result_row(r):
    return {"networks used (per class)": f"{r['networks']} ({r['per_class']})", "balanced accuracy": r["accuracy"],
            "chance": r["chance"], "shuffled labels (mean)": r["null"], "p (permutation)": r["p"]}

NOTE = ("Rows sum to 1. * q < 0.05, ** q < 0.01, *** q < 0.001 vs shuffled labels (FDR over the diagonal, and over the "
        "other cells). Diagonal: recognised above chance; off the diagonal: mistaken for that variant above chance")

def draw_confusion(ax, r, title, first=True):
    cm, labels = r["confusion"], r["classes"]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            star = dec.stars(r["cell_q"][i, j])
            ax.text(j, i, f"{cm[i, j]:.2f}" + (f"\n{star}" if star else ""), ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > 0.6 else "black")
    keys = [v for v in VARIANTS if display_name(v) in labels]
    if len(keys) == len(labels):   # the variants: names and the feature table under the x axis
        variant_table(ax, keys, resolved, fontsize=8, row_labels=first)
    else:
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels if first else [], fontsize=9)
    ax.set_title(f"Predicted ({title})\nbalanced accuracy {r['accuracy']:.2f} (chance {r['chance']:.2f}), p = {r['p']:.3f}; "
                 f"{r['per_class']} networks per class", fontsize=9)
    if first:
        ax.set_ylabel("True", fontsize=10)

def plot_confusions(results, titles, name, suptitle, keys=None):
    """All panels side by side (shown, and saved as <name>.png), and each panel on its own as <name>_<key>.png
    (key: from `keys`, or the title), e.g. for slides (Patrick, 9 Dec)."""
    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 6.4), squeeze=False, layout="constrained")
    for k, (ax, r, title) in enumerate(zip(axes.flat, results, titles)):
        draw_confusion(ax, r, title, first=k == 0)
    fig.suptitle(suptitle + "\n" + NOTE, fontsize=10)
    save_fig(fig, name)
    plt.show()
    keys = keys or ["_".join("".join(ch if ch.isalnum() else " " for ch in t.lower()).split()) for t in titles]
    for r, title, key in zip(results, titles, keys):
        fig, ax = plt.subplots(figsize=(7.5, 7.2), layout="constrained")
        draw_confusion(ax, r, title)
        fig.suptitle(suptitle, fontsize=10)
        save_fig(fig, f"{name}_{key}")
        plt.close(fig)

def unit_size(p):   # centre the conditions and scale the configuration to unit size
    p = p - p.mean(0)
    return p / np.linalg.norm(p)

RAW = {"as returned": np.stack([unit_size(p) for p in P])}            # [networks, conditions, N_PCS]
RAW["signs fixed"] = RAW["as returned"] * np.sign(RAW["as returned"][:, :1, :] + 1e-12)
rows, raw_results = [], {}
for name, y in targets.items():
    if y.nunique() < 2:
        continue
    for key, coords in RAW.items():
        r = raw_results[name, key] = decode(coords.reshape(len(coords), -1), y, name=name)
        rows.append({"target": name, "PC signs": key, "features": coords[0].size, **result_row(r)})
decoding_raw = pd.DataFrame(rows).round(3)
save_table(decoding_raw, "6b_decoding_raw_pcs", index=False)
display(decoding_raw)
plot_confusions([raw_results["variant", k] for k in RAW], [f"Raw PCs, {k}" for k in RAW], "6b_confusion_raw_pcs",
                "Variant decoding from raw PC coordinates (cross-validated)")
'''

CELL26 = r'''# Decoder, targets and network balancing: section 6b (and the methods summary at the top)
rows, results = [], {}
for name, y in targets.items():
    if y.nunique() < 2:
        continue
    for key, features in FPS.items():
        r = results[name, key] = decode(features, y, name=name)
        rows.append({"target": name, "fingerprint": FP_NAMES[key], "classes": y.nunique(), **result_row(r)})
decoding = pd.DataFrame(rows).round(3)
save_table(decoding, "8_decoding", index=False)
# Every decoder's permutation null (balanced accuracy per shuffle, and recall per class per shuffle), for the
# cross-task comparison
np.savez_compressed(ANALYSIS_DIR / "8_decoding_nulls.npz", **{
    f"{kind}|{name}|{key}": r[field] for (name, key), r in results.items()
    for kind, field in [("accuracy", "null_scores"), ("recall", "null_recall")]},
    **{f"classes|{name}|{key}": np.array(r["classes"], dtype=str) for (name, key), r in results.items()})
display(decoding)
display(decoding.pivot(index="target", columns="fingerprint", values="balanced accuracy")
        .loc[[t for t in targets if t in set(decoding.target)], list(FP_NAMES.values())])
'''

CELL27 = r'''plot_confusions([results["variant", k] for k in FPS], [FP_NAMES[k] for k in FPS], "8_confusion",
                "Variant decoding from fingerprints (cross-validated)", keys=list(FPS))
for key in FPS:
    r = results["variant", key]
    save_table(pd.DataFrame(r["confusion"], index=r["classes"], columns=r["classes"]).assign(
        **{"recall q (FDR)": r["class_q"]}), f"8_confusion_{key}")
'''

CELL29 = r'''N_PERM = 20     # label shuffles per decoder; raise (e.g. 200) for a final p-value: each aligned shuffle takes a few seconds

Pu = np.stack([dec.unit(p) for p in P])                                  # [networks, conditions, N_PCS]
rows, pc_results = [], {}
for name, y in targets.items():
    if y.nunique() < 2:
        continue
    for method, transform in [("raw PCs", None), ("Procrustes-aligned PCs", dec.procrustes)]:
        r = pc_results[name, method] = decode(Pu, y, n_perm=N_PERM, transform=transform, name=name)
        rows.append({"target": name, "features": method, **result_row(r)})
decoding_pcs = pd.DataFrame(rows).round(3)
save_table(decoding_pcs, "9_decoding_pcs", index=False)
display(decoding_pcs)
'''

HELPERS_31 = r'''def fdr(p):   # Benjamini-Hochberg q-values
    return dec.fdr(p)

MATCH_NETWORKS_FOR_TESTS = False   # True: the tests of sections 10-11 use one balanced draw of networks (equal per
                                   # variant); False: every kept network (the rank tests allow unequal group sizes)
TEST_ROWS = np.ones(len(info), bool)
if MATCH_NETWORKS_FOR_TESTS:
    TEST_ROWS[:] = False
    TEST_ROWS[dec.balanced_draws(info.agent, info.agent, 1)[0]] = True

def compare_variants(table):
    """Kruskal-Wallis test across variants for each column of table (networks × features), with FDR q-values,
    effect size ε² = H / (n - 1) (0: no difference, 1: variants fully separated) and each variant's mean."""
    rows = []
    for col in table:
        vals = {display_name(v): table.loc[(info.agent == v).to_numpy() & TEST_ROWS, col].dropna() for v in VARIANTS}
        vals = {k: x for k, x in vals.items() if len(x) > 1}
        if len(vals) < 2 or pd.concat(vals.values()).nunique() < 2:
            continue
        H, p = kruskal(*vals.values())
        n = sum(len(x) for x in vals.values())
        rows.append({"feature": col, "effect (ε²)": H / (n - 1), "p": p, **{k: x.mean() for k, x in vals.items()}})
    out = pd.DataFrame(rows)
    out.insert(3, "q (FDR)", fdr(out.p.to_numpy()))
    return out.sort_values("effect (ε²)", ascending=False).reset_index(drop=True)

def against_zero(table, alternative="greater"):
    """For each variant and column: Wilcoxon signed-rank test of the networks' values against 0 (one-sided > 0 by
    default; "two-sided" for cosines), with FDR q-values over all variants × columns. Needs ≥ 5 networks."""
    rows = []
    for v in VARIANTS:
        sel = (info.agent == v).to_numpy() & TEST_ROWS
        for col in table:
            x = table.loc[sel, col].dropna()
            p = wilcoxon(x, alternative=alternative).pvalue if len(x) >= 5 and (x != 0).any() else np.nan
            rows.append({"variant": display_name(v), "feature": col, "networks": len(x), "mean": x.mean(), "p": p})
    out = pd.DataFrame(rows)
    ok = out.p.notna().to_numpy()
    out["q (FDR)"] = np.nan
    if ok.any():
        out.loc[ok, "q (FDR)"] = fdr(out.p[ok].to_numpy())
    return out

def plot_by_variant(table, ylabel, title, name, alternative="greater"):
    """Mean ± s.e.m. over networks of each variant, for every column of table (named "<stage>: <feature>"),
    one panel per stage. Filled: > 0 across that variant's networks (Wilcoxon, FDR q < 0.05); open: not; grey: fewer
    than 5 networks. Stars over a feature: the variants differ (Kruskal-Wallis, FDR q)."""
    zero = against_zero(table, alternative).set_index(["variant", "feature"])
    between = compare_variants(table).set_index("feature")["q (FDR)"]
    save_table(zero.reset_index(), f"{name}_vs_zero", index=False)
    groups = [(st, [c for c in table if c.startswith(STAGE_SHORT[st] + ":")]) for st in STAGES]
    groups = [(st, cols) for st, cols in groups if cols]
    widths = [len(cols) for _, cols in groups]
    fig, axes = plt.subplots(1, len(groups), figsize=(0.75 * sum(widths) + 3, 4.6), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": widths}, layout="constrained")
    for ax, (st, cols) in zip(axes.flat, groups):
        for j, v in enumerate(VARIANTS):
            rows = (info.agent == v).to_numpy()
            if not rows.any():
                continue
            vals = table.loc[rows, cols]
            x = np.arange(len(cols)) + (j - (len(VARIANTS) - 1) / 2) * 0.8 / len(VARIANTS)
            q = np.array([zero.loc[(display_name(v), c), "q (FDR)"] for c in cols])
            ax.errorbar(x, vals.mean(), vals.sem(), fmt="none", lw=1, color=f"C{j}")
            face = np.where(np.isnan(q), "0.75", np.where(q < 0.05, f"C{j}", "white"))
            ax.scatter(x, vals.mean(), s=18, facecolors=list(face), edgecolors=f"C{j}", lw=1, zorder=3,
                       label=display_name(v) if ax is axes.flat[0] else None)
        ax.axhline(0, color="k", lw=0.6)
        for b in np.arange(len(cols) - 1) + 0.5:
            ax.axvline(b, color="0.9", lw=0.8, zorder=0)
        for i, c in enumerate(cols):
            ax.text(i, 1.0, dec.stars(between.get(c, 1.0)), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=9)
        ax.set_xticks(range(len(cols)), [c.split(": ", 1)[1] for c in cols], rotation=40, ha="right", fontsize=8)
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_title(st, fontsize=10, pad=14)
    axes.flat[0].set_ylabel(ylabel, fontsize=10)
    fig.legend(loc="outside right center", fontsize=8)
    test = "> 0" if alternative == "greater" else "≠ 0"
    fig.suptitle(title + f"\nFilled: {test} across the variant's networks (Wilcoxon, FDR q < 0.05); open: not; grey: "
                 "< 5 networks. Stars: variants differ (Kruskal-Wallis, FDR q < 0.05 / 0.01 / 0.001)", fontsize=10)
    save_fig(fig, name)
    plt.show()

def decode_table(feature_sets, n_perm=N_PERM_CODING):
    rows = []
    for name, y in targets.items():
        if y.nunique() < 2:
            continue
        for set_name, features in feature_sets.items():
            r = decode(features, y, n_perm=n_perm, name=name)
            rows.append({"target": name, "features": set_name, "n features": features.shape[1], **result_row(r)})
    return pd.DataFrame(rows).round(3)

'''

CORR_PLOT = r'''
# Correlations between the regressors over steps, per stage (median over networks): with balanced conditions, those
# built from the condition variables are uncorrelated; the rest keep the task's own correlations
fig, axes = plt.subplots(1, len(STAGES), figsize=(4.4 * len(STAGES), 4.4), squeeze=False, layout="constrained")
for ax, st in zip(axes.flat, STAGES):
    R = np.median(np.stack(corrs[st]), 0)
    worst = np.abs(np.stack(corrs[st]) - np.eye(len(R))).max()
    names = REGRESSORS[st]
    image = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    for a in range(len(R)):
        for b in range(len(R)):
            ax.text(b, a, f"{R[a, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(R[a, b]) > 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title(f"{st} (largest |r| in any network: {worst:.2f})", fontsize=9)
cb = fig.colorbar(image, ax=axes, shrink=0.7)
cb.set_label("Correlation over steps\n(median over networks)", fontsize=9)
cb.ax.tick_params(labelsize=8)
fig.suptitle("Correlations between the regressors", fontsize=11)
save_fig(fig, "10_regressor_correlations")
plt.show()
'''

ANGLE_TESTS = r'''angle_tests = against_zero(ANGLES, "two-sided")
save_table(angle_tests, "10_coding_angles_vs_zero", index=False)
pair_of = {c: (a, b) for c, a, b in zip(ANGLES.columns, *ia)}
'''

ANGLE_DOTS = r'''    sig = angle_tests[(angle_tests.variant == display_name(v)) & (angle_tests["q (FDR)"] < 0.05)].feature
    for c in sig:
        a, b = pair_of[c]
        ax.scatter([b, a], [a, b], s=4, color="k", zorder=3)
'''


def src(cell):
    return "".join(cell["source"])


def put(cell, text):
    cell["source"] = text.splitlines(keepends=True)
    if cell["cell_type"] == "code":
        cell["outputs"], cell["execution_count"] = [], None


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old[:60], text.count(old))
    return text.replace(old, new)


def find(cells, needle, kind=None):
    hits = [i for i, c in enumerate(cells) if needle in src(c) and (kind is None or c["cell_type"] == kind)]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def patch(path):
    nb = json.load(open(path))
    cells = nb["cells"]
    if any(MARK in src(c) for c in cells):
        print(path, "already patched")
        return
    md = lambda text: {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    # Section 5: leaving out thin networks, then balancing
    i = find(cells, "MIN_STEPS = 5", "code")
    t = src(cells[i])
    put(cells[i], t[:t.index("MIN_STEPS = 5")] + CELL13_TAIL)
    i = find(cells, "ax.axhline(MIN_STEPS", "code")
    t = replace(src(cells[i]),
                'ax.axhline(MIN_STEPS, color="0.4", lw=0.8, ls="--")\n'
                'ax.text(len(CONDITIONS) - 0.5, MIN_STEPS, f" minimum ({MIN_STEPS})", va="center", fontsize=7, color="0.4")\n',
                'if N_PER_HALF:\n'
                '    ax.axhline(2 * N_PER_HALF, color="0.4", lw=0.8, ls="--")\n'
                '    ax.text(len(CONDITIONS) - 0.5, 2 * N_PER_HALF, f" used ({2 * N_PER_HALF})", va="center", fontsize=7,\n'
                '            color="0.4")\n')
    t = replace(t, '"networks; x: networks left out"',
                'f"networks;\\nx: networks left out (fewer than {MIN_PER_HALF} in some condition in one half of the sessions); "\n'
                '             f"dashed: steps per condition used after balancing"')
    put(cells[i], t)
    i = find(cells, "### **5. Conditions**", "markdown")
    put(cells[i], src(cells[i]).rstrip() + "\n\n**Steps used.** Networks with fewer than `MIN_PER_HALF` steps in some "
        "condition in either half of the sessions are left out. Every step of the others is used (`BALANCE_TRIALS = "
        "False`; with True, every condition, in each half, would be subsampled to the smallest count left, and the "
        "dashed line would show that number).\n")

    # Decoders: section 6b defines them; 8 and 9 use them
    put(cells[find(cells, "N_PERM_FP = 200   # label shuffles per decoder (here and in section 8)", "code")], CELL22)
    put(cells[find(cells, "N_PERM_FP = 200   # label shuffles per decoder\n", "code")], CELL26)
    put(cells[find(cells, 'predictions["variant", key]', "code")], CELL27)
    put(cells[find(cells, "N_PERM = 20     # label shuffles per decoder", "code")], CELL29)
    i = find(cells, "### **8. Decoding**", "markdown")
    t = src(cells[i])
    start, end = t.index("**Cross-validation:**"), t.index("Targets:")
    put(cells[i], t[:start] + (
        "**Balancing, cross-validation and the permutation test** are as in the methods summary at the top. In short:\n"
        "- one subset of networks with equal numbers per variant (and per class);\n"
        "- stratified 5-fold cross-validation;\n"
        "- balanced accuracy, with chance = 1 / number of classes;\n"
        "- `N_PERM_FP` label shuffles, each rerunning the whole cross-validation (with 1,000, the smallest possible p "
        "is 1/1001 ≈ 0.001).\n\nOn the confusion matrices, stars on the diagonal mark variants recognised above chance, and stars off it pairs of variants confused more often than chance.\n\n") + t[end:])
    i = find(cells, "`N_PERM` label shuffles per decoder give the null", "markdown")
    put(cells[i], replace(src(cells[i]), "`N_PERM` label shuffles per decoder give the null (fewer than section 8, as each alignment refits).",
                          "`N_PERM` label shuffles per decoder give the null (fewer than section 8, as each alignment "
                          "refits); networks are balanced as in section 8."))

    # Section 10: tests against 0 and between variants on the plots, regressor correlations
    i = find(cells, "def plot_by_variant", "code")
    t = src(cells[i])
    t = replace(t, "from scipy.stats import kruskal, spearmanr", "from scipy.stats import kruskal, spearmanr, wilcoxon")
    t = t[:t.index("def fdr(p)")] + HELPERS_31 + t[t.index("# ---- Fit: per network"):]
    t = replace(t, "vif = {}\n", "vif, corrs = {}, {}\n")
    t = replace(t, "        vifs.append(np.diag(np.linalg.inv(np.corrcoef(Z[mine, 1:], rowvar=False))).max())\n",
                "        R = np.corrcoef(Z[mine, 1:], rowvar=False)\n"
                "        corrs.setdefault(st, []).append(R)\n"
                "        vifs.append(np.diag(np.linalg.inv(R)).max())\n")
    anchor = "      {st: tuple(np.round(v, 2)) for st, v in vif.items()})\n"
    t = replace(t, anchor, anchor + CORR_PLOT)
    put(cells[i], t)
    i = find(cells, "### **10. Where the variants differ (1)", "markdown")
    put(cells[i], src(cells[i]).rstrip() + "\n\nThe regressors' correlations are plotted after the fit. **Significance** "
        "is marked on the plots. Filled markers: coded in that variant (strength > 0 across its networks, Wilcoxon "
        "signed-rank, FDR over variants × features); open: not. Stars above a feature: the variants differ "
        "(Kruskal-Wallis, FDR). The tables `10_coding_strength_vs_zero` and `10_coding_differences` give the numbers.\n")
    i = find(cells, "image = ax.imshow(np.nanmean(COS[rows], 0)", "code")
    t = src(cells[i])
    t = ANGLE_TESTS + replace(t, "        image = ax.imshow(np.nanmean(COS[rows], 0), cmap=\"RdBu_r\", vmin=-1, vmax=1)\n",
                              "        image = ax.imshow(np.nanmean(COS[rows], 0), cmap=\"RdBu_r\", vmin=-1, vmax=1)\n" + ANGLE_DOTS)
    t = replace(t, 'fig.suptitle("Angles between coding vectors, mean over networks", fontsize=12)',
                'fig.suptitle("Angles between coding vectors, mean over networks (dots: cosine ≠ 0 across the '
                'variant\'s networks, Wilcoxon, FDR q < 0.05)", fontsize=12)')
    t = replace(t, 'values="accuracy"', 'values="balanced accuracy"')
    put(cells[i], t)
    i = find(cells, "Each variant's mean cosine between every pair of coding vectors", "markdown")
    put(cells[i], src(cells[i]).rstrip() + " Dots mark cosines that differ from 0 across the variant's networks "
        "(Wilcoxon, FDR q < 0.05).\n")
    i = find(cells, "### **11. Where the variants differ (2)", "markdown")
    put(cells[i], src(cells[i]).rstrip() + " The weights are marked like the coding strengths (filled: > 0 across "
        "the variant's networks; stars: the variants differ).\n")

    main_settings(cells)
    cells.insert(1, md(METHODS))
    json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
    print(path, "patched")


def main_settings(cells):
    """Changes for the 30-seed main jobs (8 Dec): variant_table on every variant axis, the job's resolved variants
    loaded once, fewer workers (training jobs share the machine), and re-recording when the matched networks differ
    from those recorded (e.g. the job has gained seeds)."""
    i = find(cells, "WORKERS = None", "code")
    t = replace(src(cells[i]), "from cogreps.variants import display_name\n",
                "from cogreps.variants import display_name\nfrom cogreps.variant_axis import variant_table\n")
    t = replace(t, "WORKERS = None         # parallel processes (None: all cores)",
                "WORKERS = 4            # parallel processes for re-testing and recording (None: all cores; 4 leaves the\n"
                "                       # rest to training jobs)")
    t = replace(t, "ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)\n",
                'resolved = json.loads((RESULTS / "resolved_variants.json").read_text())   # model settings per variant\n'
                "ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)\n")
    t = replace(t, "from cogreps.plotting import use_style\n",
                "from cogreps.plotting import fit_labels, use_style\n")
    t = replace(t, 'fig.savefig(ANALYSIS_DIR / f"{name}.png", dpi=200)',
                'fit_labels(fig)   # shrink axis labels longer than their axes (Patrick, 9 Dec)\n'
                '    fig.savefig(ANALYSIS_DIR / f"{name}.png", dpi=200, bbox_inches="tight")')
    t = replace(t, "N_SESSIONS = 20        # test sessions to record (100 trials each)",
                "N_SESSIONS = 60        # test sessions to record (100 trials each); 60 since 9 Dec: with 20, well-trained\n"
                "                       # networks reached the good port by a rare transition too seldom and up to half were left out")
    t = replace(t, "RETEST_SESSIONS = 50   # sessions to re-test each chosen checkpoint on (0: skip)",
                "RETEST_SESSIONS = 300  # sessions to re-test each chosen checkpoint on (0: skip); 300 since 9 Dec, as the\n"
                "                       # job's own checkpoint tests (10 sessions) are noisy and can be lucky")
    # no full stops in file or folder names (Patrick, 9 Dec): e.g. decoding_test_reward_0_63
    t = replace(t, 'ANALYSIS = f"decoding_{MEASURE}_{TARGET}"',
                'NAME_TARGET = str(TARGET).replace(".", "_")   # no full stops in folder names\n'
                'ANALYSIS = f"decoding_{MEASURE}_{NAME_TARGET}"')
    t = replace(t, 'OUT = RESULTS / f"activity_{MEASURE}_{TARGET}"', 'OUT = RESULTS / f"activity_{MEASURE}_{NAME_TARGET}"')
    put(cells[i], t)
    i = find(cells, "ax.set_ylabel(\"Re-tested reward per trial\")", "code")
    put(cells[i], replace(src(cells[i]),
                          '    ax.set_xticks(range(len(VARIANTS)), [display_name(v) for v in VARIANTS], rotation=30, ha="right")\n',
                          "    variant_table(ax, VARIANTS, resolved)\n"))
    put(cells[i], replace(src(cells[i]), 'ax.set_ylabel("Re-tested reward per trial")',
                          'ax.set_ylabel("Re-tested reward\\nper trial", fontsize=10)'))
    i = find(cells, "if RECORD_AGAIN or not (OUT / \"networks.csv\").exists():", "code")
    put(cells[i], replace(src(cells[i]), 'if RECORD_AGAIN or not (OUT / "networks.csv").exists():\n',
        'want = {f"{r.agent}_seed{r.seed}_update{r.update}" for r in chosen[chosen.matched].itertuples()}\n'
        'stale = (OUT / "networks.csv").exists() and set(pd.read_csv(OUT / "networks.csv").network) != want\n'
        '# the number of sessions recorded (n_sessions.txt; folders recorded before 9 Dec have none and hold 20)\n'
        'recorded_sessions = int((OUT / "n_sessions.txt").read_text()) if (OUT / "n_sessions.txt").exists() else 20\n'
        'stale = stale or ((OUT / "networks.csv").exists() and recorded_sessions != N_SESSIONS)\n'
        'if stale:   # other networks (e.g. the job has gained seeds) or sessions: record afresh (old files removed)\n'
        '    import shutil\n'
        '    print(f"{OUT.name} holds other networks or sessions than wanted now: recording again")\n'
        '    shutil.rmtree(OUT / "activity", ignore_errors=True)\n'
        'if RECORD_AGAIN or stale or not (OUT / "networks.csv").exists():\n'))
    put(cells[i], replace(src(cells[i]), "    networks = act.record(RESULTS, chosen, OUT, n_sessions=N_SESSIONS, workers=WORKERS)\n",
        "    networks = act.record(RESULTS, chosen, OUT, n_sessions=N_SESSIONS, workers=WORKERS)\n"
        "    (OUT / \"n_sessions.txt\").write_text(str(N_SESSIONS))\n"))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        patch(p)
