"""Add to a decoding notebook (two-step, 2AFC or bandit version):
  - a plot and table of how many trials each network has in each condition (after section 5),
  - section 6b: decoding from each network's raw PC coordinates (no alignment), before the fingerprints,
  - in section 10, a table of what +1 means for every regressor.
Usage: python add_sections.py <notebook.ipynb> [<out.ipynb>]"""
import json
import sys

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else path
nb = json.load(open(path))
cells = nb["cells"]


def src(cell):
    return "".join(cell["source"])


def make(kind, text):
    cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    return cell


def find(pred):
    hits = [i for i, c in enumerate(cells) if pred(src(c))]
    assert len(hits) == 1, hits
    return hits[0]


if any("5_condition_counts" in src(c) for c in cells):
    raise SystemExit(f"{path} already has these sections")

# ---- 1. Keep all networks' counts before thin ones are left out (and leave them out in the two-step one too)
i = find(lambda s: "CONDITIONS = sorted(" in s and "condition_label" in s)
s13 = src(cells[i])
if "MIN_STEPS" not in s13:
    old = 'counts = s.groupby(["network", "condition"]).size().unstack()[CONDITIONS]\n'
    assert s13.count(old) == 1
    s13 = s13.replace(old, """MIN_STEPS = 5   # steps a network needs in every condition (section 7's cross-validated distances split them 5 ways)
counts = s.groupby(["network", "condition"]).size().unstack().reindex(columns=CONDITIONS).fillna(0).astype(int)
thin = counts.index[(counts < MIN_STEPS).any(axis=1)]
if len(thin):   # e.g. networks too accurate to make enough errors of some kind
    print(f"Left out ({len(thin)}), with fewer than {MIN_STEPS} steps in some condition: " + ", ".join(thin))
    keep_net = ~s.network.isin(thin).to_numpy()
    s, Xs, counts = s[keep_net], Xs[keep_net], counts.drop(thin)
""")
old = "thin = counts.index[(counts < MIN_STEPS).any(axis=1)]\n"
assert s13.count(old) == 1
s13 = s13.replace(old, "counts_all = counts.copy()   # every network, including any left out below (plotted next)\n" + old)
cells[i]["source"] = s13.splitlines(keepends=True)

COUNTS = '''# Trials per condition (the first step of each stage, as analysed): median over each variant's analysed networks,
# with bars from its fewest to its most. Networks left out above are drawn as crosses (0 drawn at the bottom).
agent_of = networks.set_index("network").agent
fig, ax = plt.subplots(figsize=(0.6 * len(CONDITIONS) + 3.5, 4.4), layout="constrained")
width = 0.8 / len(VARIANTS)
for j, v in enumerate(VARIANTS):
    c = counts_all[agent_of.loc[counts_all.index].to_numpy() == v]
    if c.empty:
        continue
    x = np.arange(len(CONDITIONS)) + (j - (len(VARIANTS) - 1) / 2) * width
    dropped = c.index.isin(thin)
    kept = c[~dropped]
    if len(kept):
        med = kept.median()
        ax.errorbar(x, med, [med - kept.min(), kept.max() - med], fmt="o", ms=3, lw=0.8, color=f"C{j}",
                    label=display_name(v))
    for _, row in c[dropped].iterrows():
        ax.scatter(x, row.clip(lower=0.8), marker="x", s=12, color=f"C{j}", lw=0.8)
ax.axhline(MIN_STEPS, color="0.4", lw=0.8, ls="--")
ax.text(len(CONDITIONS) - 0.5, MIN_STEPS, f" minimum ({MIN_STEPS})", va="center", fontsize=7, color="0.4")
for b in [j for j in range(1, len(CONDITIONS)) if CONDITIONS[j].split(" | ")[0] != CONDITIONS[j - 1].split(" | ")[0]]:
    ax.axvline(b - 0.5, color="k", lw=0.6)
ax.set_yscale("log")
ax.set_xticks(range(len(CONDITIONS)), [c.replace(" | ", " · ") for c in CONDITIONS], rotation=60, ha="right", fontsize=7)
ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)
ax.set_ylabel("Trials per network (log scale)", fontsize=9)
ax.set_title(f"Trials per condition ({N_SESSIONS} recorded sessions per network): median and range over the analysed "
             "networks; x: networks left out", fontsize=9)
fig.legend(fontsize=7, loc="outside right center")
save_fig(fig, "5_condition_counts")
plt.show()
table = counts_all.assign(agent=agent_of.loc[counts_all.index].to_numpy(), left_out=counts_all.index.isin(thin))
save_table(table, "5_condition_counts")
'''
cells.insert(i + 1, make("code", COUNTS))

# ---- 2. Section 6b: decoding from the raw PCs, before the fingerprints (section 7)
j = find(lambda s: s.startswith("### **7. Fingerprints"))
MD_6B = """### **6b. Decoding from the raw PCs**

The simplest version: treat each network's PCs as if they were the same axes in every network (PC1 is PC1, and so
on), and decode from its condition means' coordinates on them: `P[n]`, conditions × `N_PCS`, flattened to one
feature vector per network after centring and scaling to unit size. Nothing is aligned, so this only works to the
extent that the leading PCs carry the same contrasts, in the same order, in networks of a kind.

A PC's sign is arbitrary (the PCA can return PC1 or −PC1), which alone would scramble the features across networks,
so two versions:

- **As returned:** the PCA's own signs.
- **Signs fixed:** each PC flipped so that the first condition (in `CONDITIONS` order) has a positive coordinate.
  Any fixed rule like this makes the sign consistent wherever a PC means the same thing in two networks.

Same decoder, cross-validation and permutation test as section 8 (described there). Section 9 compares this with
coordinates aligned by Procrustes rotation, and section 8 with distances (fingerprints), which need no alignment."""
CODE_6B = """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

N_PERM_FP = 200   # label shuffles per decoder (here and in section 8)

resolved = json.loads((RESULTS / "resolved_variants.json").read_text())
factor = lambda f: info.agent.map(lambda v: f(resolved[v]["model"]))
targets = {
    "variant": info.agent.map(display_name),
    "prediction loss": factor(lambda m: "obs" in m["predict"]),
    "RL reaches PFC": factor(lambda m: not m["detach_readout"]),
    "BG layer": factor(lambda m: m["readout_hidden"] is not None),
}

def decode(features, y, n_perm=N_PERM_FP):
    y = np.asarray(y)
    folds = min(5, pd.Series(y).value_counts().min())
    cv = StratifiedKFold(folds, shuffle=True, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    score, perm, p = permutation_test_score(model, features, y, cv=cv, n_permutations=n_perm,
                                            random_state=0, n_jobs=-1)
    pred = cross_val_predict(model, features, y, cv=cv)
    chance = pd.Series(y).value_counts(normalize=True).max()
    return score, chance, perm.mean(), p, pred

def unit_size(p):   # centre the conditions and scale the configuration to unit size
    p = p - p.mean(0)
    return p / np.linalg.norm(p)

RAW = {"as returned": np.stack([unit_size(p) for p in P])}            # [networks, conditions, N_PCS]
RAW["signs fixed"] = RAW["as returned"] * np.sign(RAW["as returned"][:, :1, :] + 1e-12)
rows, raw_predictions = [], {}
for name, y in targets.items():
    if y.nunique() < 2:
        continue
    for key, coords in RAW.items():
        score, chance, perm, p, pred = decode(coords.reshape(len(coords), -1), y)
        raw_predictions[name, key] = pred
        rows.append({"target": name, "PC signs": key, "features": coords[0].size, "accuracy": score,
                     "chance (majority)": chance, "shuffled labels (mean)": perm, "p (permutation)": p})
decoding_raw = pd.DataFrame(rows).round(3)
save_table(decoding_raw, "6b_decoding_raw_pcs", index=False)
display(decoding_raw)

y = targets["variant"].to_numpy()
labels = [display_name(v) for v in VARIANTS if display_name(v) in set(y)]
fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
for ax, key in zip(axes, RAW):
    cm = confusion_matrix(y, raw_predictions["variant", key], labels=labels, normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for a in range(len(labels)):
        for b in range(len(labels)):
            ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[a, b] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [], fontsize=9)
    ax.set(xlabel="Predicted", title=f"Raw PCs, {key}: accuracy {np.mean(raw_predictions['variant', key] == y):.2f}")
axes[0].set_ylabel("True")
fig.suptitle("Variant decoding from raw PC coordinates (cross-validated), rows sum to 1")
save_fig(fig, "6b_confusion_raw_pcs")
plt.show()
"""
cells[j:j] = [make("markdown", MD_6B), make("code", CODE_6B)]

# ---- 3. Section 10: what +1 means for each regressor
k = find(lambda s: "VECTORS = [(st, f) for st in STAGES for f in REGRESSORS[st]]" in s)
s10 = src(cells[k])
old = 'print("variance inflation (largest over regressors; median, max over networks):",\n      {st: tuple(np.round(v, 2)) for st, v in vif.items()})\n'
assert s10.count(old) == 1, "vif print not found"
s10 = s10.replace(old, old + '''
# What each regressor's +1 is (−1 is everything else), and how balanced it is: its coding vector points from the
# −1 trials to the +1 trials (2 × the weights = the difference between their mean activity, others held fixed)
def plus_one(name):
    terms = [f"{MAIN[p][0]} = {MAIN[p][1]}" for p in parts(name)]
    if len(terms) == 1:
        return terms[0]
    which = {2: "both or neither", 3: "all three, or exactly one,"}.get(len(terms), "an odd number")
    return f"{which} of: " + "; ".join(terms)
balance = []
for st in STAGES:
    for n in REGRESSORS[st]:
        needed = sorted({MAIN[p][0] for p in parts(n)})
        x = s[(s.stage == st) & s[needed].notna().all(axis=1)]
        share = pd.Series(code(x, n) > 0, index=x.index).groupby(x.network.to_numpy()).mean()
        balance.append({"regressor": f"{STAGE_SHORT[st]}: {n}", "+1 when": plus_one(n),
                        "share of trials +1 (median over networks)": round(share.median(), 2),
                        "min": round(share.min(), 2), "max": round(share.max(), 2)})
balance = pd.DataFrame(balance)
save_table(balance, "10_regressor_codes", index=False)
display(balance)
''')
cells[k]["source"] = s10.splitlines(keepends=True)

# Section 8's markdown: point to 6b
m8 = find(lambda s: s.startswith("### **8. Decoding**"))
s8 = src(cells[m8])
cells[m8]["source"] = (s8 + "\n\nThe decoder setup (targets, `decode`) is defined in section 6b.").splitlines(keepends=True)

json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out)
