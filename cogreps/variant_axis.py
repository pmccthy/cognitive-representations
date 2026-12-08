"""A variant axis: under each variant's tick, its name and a ✓ / ✗ for each model feature, so plots that compare
variants can be read without decoding the names.

    from cogreps.variant_axis import variant_table
    ax.scatter(...)                       # variants at x = 0, 1, 2, ...
    variant_table(ax, variants, resolved) # resolved: results/<job>/resolved_variants.json, loaded

The features are read from each variant's resolved model settings, so they stay correct for any job. A row whose
value is the same for every plotted variant is left out unless keep_constant=True (it tells the reader nothing).
The house style for every plot that compares variants (agreed 08/12/26; examples in
phd/results_decks/cognitive_representations/illustrative). Leave room below the axes for the table
(about 13 points per row plus the names), e.g. with bbox_inches="tight" when saving.
"""

from cogreps.variants import display_name

# (row label, function of the resolved model settings -> True / False / None for "not applicable")
FEATURES = [
    ("Next-obs prediction", lambda m: "obs" in m["predict"]),
    ("RL gradients reach PFC", lambda m: not m["detach_readout"]),
    ("PFC trained", lambda m: ("obs" in m["predict"]) or not m["detach_readout"]),
    ("BG layer", lambda m: m["readout_hidden"] is not None),
    ("BG sees observation", lambda m: m["readout_obs"] if m["readout_hidden"] is not None else None),
]
YES, NO, NA = "✓", "✗", "–"
YES_COLOUR, NO_COLOUR = "#262626", "#B0B0B0"
MARK_FONT = "DejaVu Sans"   # has ✓ and ✗


def short_name(variant):
    """Display name split over lines for a narrow column, e.g. 'PFC-BG\\n(e2e RL,\\nno obs pred)'."""
    return display_name(variant).replace(" (", "\n(").replace(", ", ",\n")


def feature_rows(variants, resolved, keep_constant=False, features=FEATURES):
    rows = []
    for label, f in features:
        values = [f(resolved[v]["model"]) for v in variants]
        if keep_constant or len(set(values)) > 1:
            rows.append((label, values))
    return rows


def variant_table(ax, variants, resolved, names=True, keep_constant=False, fontsize=9, row_height=13,
                  name_height=None, label_offset=8):
    """Replace the x tick labels of `ax` (variants at x = 0 .. n-1) with names and a feature table below.
    Sizes are in points, so the table looks the same whatever the size of the axes. Returns the rows drawn."""
    rows = feature_rows(variants, resolved, keep_constant)
    ax.set_xticks(range(len(variants)), [""] * len(variants))
    ax.tick_params(axis="x", length=3)
    y = 6
    if names:
        lines = max(short_name(v).count("\n") + 1 for v in variants)
        for i, v in enumerate(variants):
            ax.annotate(short_name(v), (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -y),
                        textcoords="offset points", ha="center", va="top", fontsize=fontsize, color="#595959",
                        linespacing=1.0)
        y += name_height or lines * fontsize * 1.05 + 6
    for k, (label, values) in enumerate(rows):
        yy = y + k * row_height
        ax.annotate(label, (0, 0), xycoords="axes fraction", xytext=(-label_offset, -yy),
                    textcoords="offset points", ha="right", va="top", fontsize=fontsize, color="#262626")
        for i, val in enumerate(values):
            mark, colour = (NA, NO_COLOUR) if val is None else (YES, YES_COLOUR) if val else (NO, NO_COLOUR)
            ax.annotate(mark, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -yy),
                        textcoords="offset points", ha="center", va="top", fontsize=fontsize + 1,
                        color=colour, fontfamily=MARK_FONT, fontweight="bold" if val else "normal")
    return rows
