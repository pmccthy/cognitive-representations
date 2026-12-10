"""Make the 2AFC and bandit decoding notebooks from the two-step one (the user's current version),
replacing only its task-specific cells."""
import copy
import json
import sys

SRC = sys.argv[1]
OUT_DIR = sys.argv[2]
nb0 = json.load(open(SRC))


def src(cell):
    return "".join(cell["source"])


def set_src(cell, text):
    cell["source"] = text.splitlines(keepends=True)
    cell["outputs"] = [] if cell["cell_type"] == "code" else cell.get("outputs")
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
    else:
        cell.pop("outputs", None)


def replace(cell, old, new, count=1):
    s = src(cell)
    assert s.count(old) == count, (old[:60], s.count(old))
    set_src(cell, s.replace(old, new))


PARTS = '''def parts(name):   # "a × b × c" -> its variables; "prev" carries from the first to the rest
    names = name.split(" × ")
    if names[0].startswith("prev "):
        names = [names[0]] + [n if n.startswith("prev ") else "prev " + n for n in names[1:]]
    return names
'''
OLD_PARTS = '''def parts(name):
    if " × " not in name:
        return [name]
    a, b = name.split(" × ")
    return [a, "prev " + b if a.startswith("prev ") and not b.startswith("prev ") else b]
'''

TASKS = {
    "2afc": dict(
        nb="03_12_26_decoding_2afc_nowrong_batch8.ipynb",
        results="results/30_11_26_2afc_nowrong/batch8",
        title="2AFC, no-wrong-reward job, batch 8",
        job_desc="`results/30_11_26_2afc_nowrong/batch8` (8 variants × 15 seeds, 8,000 updates of 8 episodes, weights saved every 50 updates)",
        target=0.65, levels="[0.55, 0.6, 0.62, 0.65, 0.68, 0.7]", how="closest", tol=0.04,
        how_comment="""# This job's checkpoint tests are short (10 sessions) and the 2AFC networks learn in jumps, so the first checkpoint
# past TARGET usually overshoots it by more than 0.02; the closest checkpoint, within 0.04, matches 9-15 seeds a variant.""",
        target_comment="# test reward per trial to match at (chance 0.40, the constant-hazard Bayesian observer 0.755; the variants plateau at 0.68-0.74)",
        variants_comment="""# Which variants to compare: the six whose PFC is trained (as in the two-step notebook). PFC (readout RL, no obs pred)
# never learns this task, so it can't be matched. The SSL-only PFC variants learn late (after update ~3,000), so
# matching by performance compares them at a later point in training than the others: see section 2.""",
        n_cond=20,
        stage_colour='{"STIM": "tab:blue", "OUTCOME": "tab:green"}',
        filled='"rule 1"',
        filled_desc="filled = rule 1, open = rule 0",
        stage_desc="Colour = stage (blue STIM, green OUTCOME)",
        cond_md="""### **5. Conditions**

20 conditions, each defined by what is relevant at that stage of the trial (`stage_step == 0`):

| Stage | Split by |
|---|---|
| STIM (the stimulus is shown; the network chooses) | rule × this trial's stimulus × previous outcome (rewarded or not) |
| OUTCOME (REWARD or NO-REWARD is shown) | rule × stimulus × outcome type: correct & rewarded, correct & unrewarded, wrong |

Wrong choices are never rewarded in this job, hence three outcome types. "Correct but unrewarded" and "wrong" look the
same to the network (NO-REWARD) but only "wrong" is evidence that the rule has changed. "rule" is the true rule, not
the network's belief. Edit `condition_label` to try other splits (e.g. early vs late in the block, with
`trials_since_switch`).""",
        cond_code='''def condition_label(s):
    rule = "rule " + s.rule.astype("Int64").astype(str)
    prev = s.prev_rewarded.map({True: "prev rew", False: "prev unrew"})
    known = s.correct.notna() & s.rewarded.notna()
    correct, rewarded = s.correct.fillna(False).astype(bool), s.rewarded.fillna(False).astype(bool)
    outcome = pd.Series(np.select([correct & rewarded, correct], ["correct rew", "correct unrew"], "wrong"),
                        index=s.index).where(known)
    labels = pd.Series(np.nan, index=s.index, dtype=object)
    stim, out = s.stage == "STIM", s.stage == "OUTCOME"
    labels[stim] = ("STIM | " + rule + " | " + s.stimulus + " | " + prev)[stim]
    labels[out] = ("OUTCOME | " + rule + " | " + s.stimulus + " | " + outcome)[out]
    return labels
''',
        stage_order='["STIM", "OUTCOME"]',
        short_label='''def short_label(c):  # e.g. "stim · rule 1 · S1 · prev rew", for tick labels
    stage, rule, *rest = c.split(" | ")
    stage = {"STIM": "stim", "OUTCOME": "out"}[stage]
    rest = " ".join(rest).replace("STIM", "S").replace("unrew", "no rew").replace("correct", "corr")
    return f"{stage} · {rule} · {rest}"
''',
        reg_md="""| Stage | Regressors |
|---|---|
| STIM | rule, stimulus, rule × stimulus (the correct side), previous stimulus, previous choice, previous reward, prev stimulus × choice × reward (the evidence about the rule from the last trial) |
| OUTCOME | rule, stimulus, choice, reward, rule × stimulus, stimulus × choice (the mapping just used), stimulus × choice × reward (the evidence about the rule from this trial) |""",
        reg_code='''STAGES = ["STIM", "OUTCOME"]
STAGE_SHORT = {"STIM": "stim", "OUTCOME": "outcome"}
MAIN = {"rule": ("rule", 1), "stimulus": ("stimulus", "STIM1"), "choice": ("choice", "LEFT"),
        "reward": ("rewarded", True), "prev stimulus": ("prev_stimulus", "STIM1"),
        "prev choice": ("prev_choice", "LEFT"), "prev reward": ("prev_rewarded", True)}
REGRESSORS = {   # per stage; "a × b" is the product of the ±1 codes ("prev" carries to every part)
    "STIM": ["rule", "stimulus", "rule × stimulus", "prev stimulus", "prev choice", "prev reward",
             "prev stimulus × choice × reward"],
    "OUTCOME": ["rule", "stimulus", "choice", "reward", "rule × stimulus", "stimulus × choice",
                "stimulus × choice × reward"],
}
''',
        rdm_md_extra="""The terms are limited to how the conditions were defined in section 5: STIM conditions aren't split by the
previous stimulus or choice, so the evidence from the last trial can't appear here (section 10 has it). At OUTCOME,
"choice" is derived from the rule, stimulus and whether the choice was correct, and "rule × stimulus × choice" is
whether it was correct.""",
        rdm_code='''MODEL_TERMS = {
    "STIM": ["rule", "stimulus", "prev reward", "rule × stimulus"],
    "OUTCOME": ["rule", "stimulus", "choice", "reward", "rule × stimulus", "rule × stimulus × choice"],
}

def condition_codes(c):   # ±1 codes of the variables that define condition c
    stage, rule, stimulus, rest = c.split(" | ")
    codes = {"rule": 1.0 if rule == "rule 1" else -1.0, "stimulus": 1.0 if stimulus == "STIM1" else -1.0}
    if stage == "STIM":
        codes["prev reward"] = 1.0 if rest == "prev rew" else -1.0
    else:
        correct = 1.0 if rest.startswith("correct") else -1.0
        codes.update({"reward": 1.0 if rest == "correct rew" else -1.0,
                      "choice": codes["rule"] * codes["stimulus"] * correct})   # same side as the correct one, or not
    return stage, codes
''',
        notes_extra="""- **Ideal observer:** the reference Bayesian observer assumes reversals happen with a constant probability, while
  blocks here last 20-39 trials, so it isn't an upper bound; the networks switch faster after reversals than it does.""",
    ),
    "bandit": dict(
        nb="03_12_26_decoding_bandit_reversal_gamma0.ipynb",
        results="results/01_12_26_bandit_reversal/gamma0",
        title="reversal bandit, gamma 0",
        job_desc="`results/01_12_26_bandit_reversal/gamma0`, the bandit's main job (8 variants × 30 seeds, gamma 0, lr 0.01, BG lr ratio 1, batch 1; 4,000 updates of 1 episode, weights saved every 50 updates)",
        variants='["pfc_rl", "pfc_nextobs_rl", "pfc_nextobs_bg_obs_rl", "pfc_nextobs_bg_rl",\n            "pfc_nextobs_bg_obs_e2e_rl", "pfc_bg_obs_e2e_rl", "pfc_bg_obs_rl"]',
        target=0.70, levels="[0.62, 0.65, 0.68, 0.7, 0.72]", how="first", tol=0.02,
        how_comment="""# Networks learn this task within a few hundred updates, so the first checkpoint past a lower TARGET (e.g. 0.68)
# often overshoots it; at 0.70, 13-15 seeds a variant are matched.""",
        target_comment="# test reward per trial to match at (chance 0.50, the constant-hazard Bayesian observer 0.717; the variants plateau at 0.70-0.72)",
        variants_comment="""# Which variants to compare: every variant that learns the task. PFC (readout RL, no obs pred) is left out: it never
# learns the bandit (test reward 0.50-0.53, chance 0.50), so performance matching would drop it anyway. PFC-BG (no obs
# pred) is included, unlike on the two-step: its PFC is untrained, but its BG layer learns the bandit (14 of 15 seeds
# reach 0.70).""",
        n_cond=16,
        stage_colour='{"STIM": "tab:blue", "OUTCOME": "tab:green"}',
        filled='"RIGHT better"',
        filled_desc="filled = RIGHT arm better, open = LEFT arm better",
        stage_desc="Colour = stage (blue STIM, green OUTCOME)",
        cond_md="""### **5. Conditions**

16 conditions, each defined by what is relevant at that stage of the trial (`stage_step == 0`):

| Stage | Split by |
|---|---|
| STIM (GO is shown; the network chooses) | which arm is better × previous choice × previous outcome |
| OUTCOME (REWARD or NO-REWARD is shown) | which arm is better × this choice × outcome |

Previous choice × previous outcome at STIM is the win-stay / lose-shift state. The STIM conditions largely repeat the
previous trial's OUTCOME conditions (nothing new is observed in between). "Better arm" is the truth, not the network's
belief. Edit `condition_label` to try other splits.""",
        cond_code='''def condition_label(s):
    better = s.rule.map({0: "LEFT better", 1: "RIGHT better"})
    rew = lambda r: r.map({True: "rew", False: "unrew"})
    labels = pd.Series(np.nan, index=s.index, dtype=object)
    stim, out = s.stage == "STIM", s.stage == "OUTCOME"
    labels[stim] = ("STIM | " + better + " | prev " + s.prev_choice + " " + rew(s.prev_rewarded))[stim]
    labels[out] = ("OUTCOME | " + better + " | " + s.choice + " " + rew(s.rewarded))[out]
    return labels
''',
        stage_order='["STIM", "OUTCOME"]',
        short_label='''def short_label(c):  # e.g. "stim · R better · prev L no rew", for tick labels
    stage, better, rest = c.split(" | ")
    stage = {"STIM": "stim", "OUTCOME": "out"}[stage]
    rest = rest.replace("LEFT", "L").replace("RIGHT", "R").replace("unrew", "no rew")
    return f"{stage} · {better.replace('LEFT', 'L').replace('RIGHT', 'R')} · {rest}"
''',
        reg_md="""| Stage | Regressors |
|---|---|
| STIM | better arm, choice (this trial's), previous choice, previous reward, prev choice × reward (the evidence about the arms from the last trial) |
| OUTCOME | better arm, choice, reward, better arm × choice (the choice was correct), choice × reward (the evidence from this trial) |""",
        reg_code='''STAGES = ["STIM", "OUTCOME"]
STAGE_SHORT = {"STIM": "stim", "OUTCOME": "outcome"}
MAIN = {"better arm": ("rule", 1), "choice": ("choice", "RIGHT"), "reward": ("rewarded", True),
        "prev choice": ("prev_choice", "RIGHT"), "prev reward": ("prev_rewarded", True)}
REGRESSORS = {   # per stage; "a × b" is the product of the ±1 codes ("prev" carries to every part)
    "STIM": ["better arm", "choice", "prev choice", "prev reward", "prev choice × reward"],
    "OUTCOME": ["better arm", "choice", "reward", "better arm × choice", "choice × reward"],
}
''',
        rdm_md_extra="""The terms are those the conditions in section 5 were defined by, so the two analyses cover the same variables
here, apart from this trial's choice at STIM (section 10 only).""",
        rdm_code='''MODEL_TERMS = {
    "STIM": ["better arm", "prev choice", "prev reward", "prev choice × reward"],
    "OUTCOME": ["better arm", "choice", "reward", "better arm × choice", "choice × reward"],
}

def condition_codes(c):   # ±1 codes of the variables that define condition c
    stage, better, rest = c.split(" | ")
    codes = {"better arm": 1.0 if better.startswith("RIGHT") else -1.0}
    words = rest.replace("prev ", "").split(" ")
    side, outcome = 1.0 if words[0] == "RIGHT" else -1.0, 1.0 if words[1] == "rew" else -1.0
    if stage == "STIM":
        codes.update({"prev choice": side, "prev reward": outcome})
    else:
        codes.update({"choice": side, "reward": outcome})
    return stage, codes
''',
        notes_extra="""- **Ideal observer:** the reference Bayesian observer assumes reversals happen with a constant probability, while
  blocks here last 20-39 trials, so it isn't an upper bound; the networks recover from reversals faster than it does.""",
    ),
}

TASKS["2afc_main"] = {**TASKS["2afc"],
    "nb": "08_12_26_decoding_2afc_batch1_long.ipynb",
    "results": "results/04_12_26_2afc_batch1_long",
    "title": "2AFC, main job (batch 1, long)",
    "job_desc": "`results/04_12_26_2afc_batch1_long`, the 2AFC's main job (no reward for wrong choices; 30 seeds, gamma 0.5, lr 0.01, BG lr ratio 1, batch 1; 64,000 updates of 1 episode = 6.4M trials, weights saved every 400 updates)",
    "target": 0.65, "levels": "[0.6, 0.62, 0.64, 0.65, 0.66, 0.68, 0.7]", "how": "closest", "tol": 0.03,
    "target_comment": "# test reward per trial to match at (chance 0.40, the constant-hazard Bayesian observer 0.755; learners plateau at 0.70-0.75)",
    "how_comment": """# Checkpoints are 400 updates apart and tested on 10 sessions, and the 2AFC networks learn in jumps, so the first
# checkpoint past TARGET usually overshoots it; the closest checkpoint within 0.03 is used instead.""",
    "variants": '["pfc_rl", "pfc_nextobs_rl", "pfc_nextobs_bg_obs_rl", "pfc_nextobs_bg_rl",\n            "pfc_nextobs_bg_obs_e2e_rl", "pfc_bg_obs_e2e_rl"]',
    "variants_comment": """# Which variants to compare: the six whose PFC is trained. PFC (readout RL, no obs pred) is left out: it never learns
# the 2AFC (at chance in all 15 seeds, so the job's extra seeds leave it out), and performance matching would drop it
# anyway. PFC-BG (no obs pred) is left out too: its BG layer only partly learns (median plateau 0.61 at 3.2M trials;
# 3 of 15 seeds reach 0.65). The SSL-only PFC variants learn late, so matching by performance compares them at a later
# point in training than the others: see section 2.""",
}

TASKS["2afc_batch1"] = {**TASKS["2afc"],
    "nb": "04_12_26_decoding_2afc_nowrong_batch1.ipynb",
    "results": "results/30_11_26_2afc_nowrong/batch1",
    "title": "2AFC, no-wrong-reward job, batch 1",
    "job_desc": "`results/30_11_26_2afc_nowrong/batch1` (8 variants × 15 seeds, 8,000 updates of 1 episode, weights saved every 50 updates)",
    "target": 0.60, "levels": "[0.5, 0.55, 0.58, 0.6, 0.62, 0.65]", "how": "closest", "tol": 0.04,
    "target_comment": "# test reward per trial to match at (chance 0.40, the constant-hazard Bayesian observer 0.755; at batch 1 the variants end at 0.52-0.70)",
    "how_comment": """# This job's checkpoint tests are short (10 sessions) and the 2AFC networks learn in jumps, so the first checkpoint
# past TARGET usually overshoots it; the closest checkpoint, within 0.04, matches 6-13 seeds a variant (65 in all).""",
    "variants_comment": """# Which variants to compare: the six whose PFC is trained (as in the two-step notebook). PFC (readout RL, no obs pred)
# never learns this task, so it can't be matched. At batch 1 only 6 (PFC-BG) and 10 (PFC-BG, no BG obs) of 15 seeds of
# the SSL-only PFC variants learn, late (after update ~4,000), so they have fewer networks here and are compared at a
# later point in training than the others: see section 2.""",
}

BUILD = ["bandit", "2afc_main"]   # the main jobs (8 Dec); the 2AFC no-wrong notebooks of 3-4 Dec are kept as run, not rebuilt
for task, t in ((k, TASKS[k]) for k in BUILD):
    nb = copy.deepcopy(nb0)
    c = nb["cells"]
    for cell in c:
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None

    # 0: intro
    replace(c[0], "## **Decoding model identity from performance-matched networks (two-step reference job)**",
            f"## **Decoding model identity from performance-matched networks ({t['title']})**")
    replace(c[0], "A first pass at the representation analysis, on `results/30_11_26_two_step_reference` (8 variants × 30 seeds,\nweights saved every 50 updates):",
            f"The two-step decoding notebook (`01_12_26_decoding_two_step_reference.ipynb`) applied to {t['job_desc']}. Only the\ntask-specific parts differ: the matching level, the conditions (section 5) and the regressors and model RDMs\n(sections 10 and 11).")
    replace(c[0], "in 24 task conditions (stage × block × trial type)", f"in {t['n_cond']} task conditions (stage × rule or better arm × trial type)")

    # 1: settings
    replace(c[1], 'RESULTS = REPO / "results/30_11_26_two_step_reference"', f'RESULTS = REPO / "{t["results"]}"')
    s1 = src(c[1])
    start = s1.index("# Which variants to compare.")
    end = s1.index("VARIANTS = [")
    set_src(c[1], s1[:start] + t["variants_comment"] + "\n" + s1[end:])
    if "variants" in t:
        replace(c[1], 'VARIANTS = ["pfc_rl", "pfc_nextobs_rl", "pfc_nextobs_bg_obs_rl", "pfc_nextobs_bg_rl",\n            "pfc_nextobs_bg_obs_e2e_rl", "pfc_bg_obs_e2e_rl"]',
                f'VARIANTS = {t["variants"]}')
    s1 = src(c[1])
    line = [l for l in s1.splitlines() if l.startswith("TARGET =")][0]
    replace(c[1], line, f"TARGET = {t['target']}          {t['target_comment']}\nLEVELS = {t['levels']}   # levels tabulated in section 1")
    s1 = src(c[1])
    how_line = [l for l in s1.splitlines() if l.startswith("HOW =")][0]
    tol_line = [l for l in s1.splitlines() if l.startswith("TOLERANCE =")][0]
    replace(c[1], how_line, t["how_comment"] + "\n" + how_line.replace('HOW = "first" ', f'HOW = "{t["how"]}"').replace('"closest""', '"closest"'))
    replace(c[1], tol_line, tol_line.replace("TOLERANCE = 0.02", f"TOLERANCE = {t['tol']}"))
    replace(c[1], 'RECORD_AGAIN = False', f'RECORD_AGAIN = False\n\nSTAGE_ORDER = {t["stage_order"]}\nSTAGE_COLOUR = {t["stage_colour"]}\nFILLED = {t["filled"]}   # condition group drawn filled in the PC plots ({t["filled_desc"]})')

    # 3: levels, x range
    replace(c[3], "[0.57, 0.6, 0.62, 0.63, 0.64, 0.65]", "LEVELS")
    replace(c[3], "xlim=(0, 1000)", 'xlim=(0, curves["update"].max())')
    # 9: re-test columns
    replace(c[9], 'cols = [f"smoothed_{MEASURE}", "retest_test_reward", "retest_mb_index"]',
            'cols = [f"smoothed_{MEASURE}", "retest_test_reward",\n            *[c for c in ["retest_test_inference", "retest_test_correct_after_reversal"] if c in chosen]]')
    # 12-13: conditions
    set_src(c[12], t["cond_md"])
    s13 = src(c[13])
    end = s13.index("keep = (steps.stage_step == 0)")
    set_src(c[13], t["cond_code"] + "\n" + s13[end:])
    replace(c[13], '(["CHOICE", "SECOND-STEP", "OUTCOME"].index(c.split(" | ")[0]), c)', '(STAGE_ORDER.index(c.split(" | ")[0]), c)')
    replace(c[13], 'counts = s.groupby(["network", "condition"]).size().unstack()[CONDITIONS]\n',
            """MIN_STEPS = 5   # steps a network needs in every condition (section 7's cross-validated distances split them 5 ways)
counts = s.groupby(["network", "condition"]).size().unstack().reindex(columns=CONDITIONS).fillna(0).astype(int)
thin = counts.index[(counts < MIN_STEPS).any(axis=1)]
if len(thin):   # e.g. networks too accurate to make enough errors of some kind
    print(f"Left out ({len(thin)}), with fewer than {MIN_STEPS} steps in some condition: " + ", ".join(thin))
    keep_net = ~s.network.isin(thin).to_numpy()
    s, Xs, counts = s[keep_net], Xs[keep_net], counts.drop(thin)
""")
    # 14: md numbers
    s = src(c[14]).replace("**24 conditions × 64 units**", "**conditions × 64 units**").replace(
        "Stacked, `M` is networks × 24 × 64.", "Stacked, `M` is networks × conditions × 64.").replace(
        "the 24 conditions are the samples", "the conditions are the samples").replace(
        "With 24 samples there are at most 23 non-zero PCs", f"With {t['n_cond']} samples there are at most {t['n_cond'] - 1} non-zero PCs").replace(
        "24 × `N_PCS` coordinates per network", f"{t['n_cond']} × `N_PCS` coordinates per network").replace(
        "; median about 157 steps per condition and network", "")
    set_src(c[14], s)
    # 16-17: PC plot
    set_src(c[16], f"One network per variant on its own PC1 and PC2. {t['stage_desc']}; {t['filled_desc']}.")
    replace(c[17], 'stage_colour = {"CHOICE": "tab:blue", "SECOND-STEP": "tab:orange", "OUTCOME": "tab:green"}', "stage_colour = STAGE_COLOUR")
    replace(c[17], 'facecolors=stage_colour[stage] if block.startswith("UP") else "none")', 'facecolors=stage_colour[stage] if block == FILLED else "none")')
    # 18 md mentions 24
    set_src(c[18], src(c[18]).replace("(24 conditions × 64 units)", "(conditions × 64 units)"))
    # 19: short labels
    s19 = src(c[19])
    a, b = s19.index("def short_label(c):"), s19.index("def unit_order(m, how):")
    set_src(c[19], s19[:a] + t["short_label"] + "\n" + s19[b:])
    # 20, 22, 25 md numbers
    set_src(c[20], src(c[20]).replace("its 24 condition means", "its condition means").replace(
        "The upper triangle (276 condition pairs)", f"The upper triangle ({t['n_cond'] * (t['n_cond'] - 1) // 2} condition pairs)").replace(
        "in all 64 units (the same as in all 23 PCs)", f"in all 64 units (the same as in all {t['n_cond'] - 1} PCs)"))
    set_src(c[22], src(c[22]).replace("(networks × 276)", f"(networks × {t['n_cond'] * (t['n_cond'] - 1) // 2})"))
    set_src(c[25], src(c[25]).replace("`P[n]` (24 conditions × `N_PCS`) flattened\nto 24 × `N_PCS` = 192 features",
                                       f"`P[n]` ({t['n_cond']} conditions × `N_PCS`) flattened\nto {t['n_cond']} × `N_PCS` = {t['n_cond'] * 8} features (with `N_PCS` = 8)"))
    # 27: regressor table
    s27 = src(c[27])
    a, b = s27.index("| Stage | Regressors |"), s27.index("Every regressor gets a **coding vector**")
    s27 = s27[:a] + t["reg_md"] + "\n\n" + s27[b:]
    s27 = s27.replace("""This is what an RDM leaves out: e.g. is
  the block coded along the same direction at CHOICE and at OUTCOME (a belief shared across the trial), and is the
  rewarded port coded like the block (a model-based update)?""", """This is what an RDM leaves out: e.g. is
  the rule (or better arm) coded along the same direction at STIM and at OUTCOME (a belief kept across the trial), and
  is the evidence from an outcome coded along the rule's direction (an update of that belief)?""")
    set_src(c[27], s27)
    # 28: regressor definitions and n-way products
    s28 = src(c[28])
    a, b = s28.index("STAGES = ["), s28.index("def parts(name):")
    s28 = s28[:a] + t["reg_code"] + "\n" + s28[b:]
    assert s28.count(OLD_PARTS) == 1
    s28 = s28.replace(OLD_PARTS, PARTS)
    set_src(c[28], s28)
    # 31: RDM regression md
    s31 = src(c[31])
    a, b = s31.index("The terms are limited to how the conditions were defined"), s31.index("The agreement table compares")
    s31 = s31[:a] + t["rdm_md_extra"] + " " + s31[b:]
    s31 = s31.replace("each stage is fitted on its own (28 pairs)", "each stage is fitted on its own")
    set_src(c[31], s31)
    # 32: model terms
    s32 = src(c[32])
    a, b = s32.index("MODEL_TERMS = {"), s32.index("cond_stage, cond_codes = zip(")
    set_src(c[32], t["rdm_code"] + "\n" + s32[b:])
    # 33: notes
    s33 = src(c[33]).replace("Matching at a different `TARGET` (e.g. 0.60, mid-learning)", "Matching at a different `TARGET` (mid-learning)")
    s33 = s33.replace("- **The BG layer:**", t["notes_extra"] + "\n- **The BG layer:**")
    set_src(c[33], s33)

    leftovers = [i for i, cell in enumerate(c) if any(w in src(cell) for w in ("SECOND-STEP", "mb_index", "two_step_reference\""))]
    print(task, "cells still mentioning two-step terms:", leftovers)
    json.dump(nb, open(f"{OUT_DIR}/{t['nb']}", "w"), indent=1, ensure_ascii=False)
    print("wrote", t["nb"])
