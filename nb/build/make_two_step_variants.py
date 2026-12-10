"""Make the two-step notebook's variants (Patrick, 9 Dec), from the built two-step notebook (after add_sections.py
and add_stats.py), changing only its settings cell and title:
    09_12_26_decoding_two_step_reference_0_60_all   all 8 variants, matched at test reward 0.60 (first checkpoint
                                                    past it), a level the two untrained-core variants reach too
    09_12_26_decoding_two_step_reference_final      the 6 PFC-trained variants at the end of training (last saved
                                                    checkpoint, 2,000 updates), no target
    09_12_26_decoding_two_step_reference_train_0_585_all  all 8 variants matched on training reward (0.585), not
                                                    on the checkpoint tests (10 fixed sessions, which read high)
    09_12_26_decoding_two_step_reference_train_0_62       the 6 PFC-trained variants matched on training reward 0.62
The training-reward and final versions skip the re-test (RETEST_SESSIONS = 0) so they run in about 15 minutes.
Usage: python nb/build/make_two_step_variants.py nb/01_12_26_decoding_two_step_reference.ipynb nb [--force] [<notebook name> ...]
Notebooks that already exist are left alone (they may hold run outputs) unless --force is given."""
import os
import copy
import json
import sys

SRC, OUT_DIR = sys.argv[1], sys.argv[2]
nb0 = json.load(open(SRC))
ALL8 = '''VARIANTS = ["pfc_rl", "pfc_nextobs_rl", "pfc_readout_rl", "pfc_nextobs_bg_obs_rl", "pfc_nextobs_bg_rl",
            "pfc_nextobs_bg_obs_e2e_rl", "pfc_bg_obs_rl", "pfc_bg_obs_e2e_rl"]'''
SIX = '''VARIANTS = ["pfc_rl", "pfc_nextobs_rl", "pfc_nextobs_bg_obs_rl", "pfc_nextobs_bg_rl",
            "pfc_nextobs_bg_obs_e2e_rl", "pfc_bg_obs_e2e_rl"]'''
OLD_COMMENT = """# Which variants to compare. PFC (readout RL, no obs pred) and PFC-BG (no obs pred) are left out by
# default: no loss reaches their PFC (it keeps its random weights) and they plateau near 0.58-0.60,
# below the level the others reach. To include them, add them here and lower TARGET to about 0.57
# (which then catches the other variants early in learning)."""

TRAIN = {"MEASURE =": "MEASURE = \"train_reward\"   # reward per trial during training, a 150-update window centred on the checkpoint",
         "WORKERS =": "WORKERS = 2            # parallel processes for recording (2 while the 2AFC job trains)",
         "RETEST_SESSIONS =": "RETEST_SESSIONS = 0    # skipped here for speed; matched on training reward instead"}
TRAIN_SUBS = {"curves = act.checkpoint_curves(RESULTS)\n":
              "curves = act.checkpoint_curves(RESULTS)\n"
              "if MEASURE == \"train_reward\":\n"
              "    curves = act.add_training_reward(curves, RESULTS)   # training reward at each checkpoint (LOG 9 Dec)\n",
              "                       # job's own checkpoint tests (10 sessions) are noisy and can be lucky\n": "",
              "                       # rest to training jobs)\n": "",
              "[0.57, 0.6, 0.62, 0.63, 0.64, 0.65]": "[0.57, 0.6, 0.61, 0.62, 0.63, 0.64]",
              "\"Smoothed test reward per trial\"": "f\"Smoothed {MEASURE.replace('_', ' ')} per trial\""}
FINAL_SUBS = {**TRAIN_SUBS,
              'ax.axhline(TARGET, color="k", ls="--", lw=1)':
              'if TARGET is not None: ax.axhline(TARGET, color="k", ls="--", lw=1)',
              'ax.set_title("Mean over seeds (band: 10th-90th percentile); dashed: TARGET")':
              'ax.set_title("Mean over seeds (band: 10th-90th percentile)" + ("; dashed: TARGET" if TARGET is not None else ""))'}
TRAIN_COMMENT = """# Matched on training reward (Patrick, 9 Dec): each network's reward per trial over the training sessions, averaged
# over the 150 updates centred on a checkpoint (15,000 trials; the same span the test reward is smoothed over),
# instead of the checkpoint tests (10 fixed sessions, which read about 0.02-0.03 high). Ordinary sessions, many more
# trials, but the window includes weights up to 75 updates either side of the checkpoint."""

VERSIONS = {
    "09_12_26_decoding_two_step_reference_0_60_all.ipynb": dict(
        title="two-step reference job, all 8 variants matched at 0.60",
        comment="""# All 8 variants, including the two whose PFC is untrained (PFC (readout RL, no obs pred) and PFC-BG (no obs pred)),
# matched at a level they reach too. 0.60 on the checkpoint tests (10 fixed sessions, which read about 0.02 high;
# LOG 9 Dec) catches the six trained variants early in learning (median update 200-300) and the untrained cores
# late (about 1,900-3,000); 17-30 seeds a variant.""",
        lines={"TARGET =": "TARGET = 0.60          # test reward per trial to match at (all 8 variants reach it)",
               "ANALYSIS =": "ANALYSIS = \"decoding_test_reward_0_60_all\"   # (decoding_test_reward_0_6 is an older 6-variant run)",
               "OUT =": "OUT = RESULTS / \"activity_test_reward_0_60_all\""}),
    "09_12_26_decoding_two_step_reference_final.ipynb": dict(
        title="two-step reference job, PFC-trained variants at the end of training",
        variants="six",
        comment="""# No target (Patrick, 9 Dec): the six variants whose PFC is trained, at the end of training (HOW = "final": each
# network's last saved checkpoint, 2,000 updates). They all plateau at about the same training reward (0.618-0.620
# over the last 1,000 updates), so they need no matching. The two untrained-core variants are left out: they plateau
# lower (0.594 and 0.604).""",
        lines={"TARGET =": "TARGET = None          # no target: HOW = \"final\" takes every network's last checkpoint",
               "HOW =": "HOW = \"final\"          # the last saved checkpoint of every network (end of training)",
               "ANALYSIS =": "ANALYSIS = \"decoding_final_trained\"   # (decoding_final is an older run with all 8 variants)",
               "OUT =": "OUT = RESULTS / \"activity_final_trained\"", **TRAIN}, subs=FINAL_SUBS),
    "09_12_26_decoding_two_step_reference_train_0_585_all.ipynb": dict(
        title="two-step reference job, all 8 variants matched on training reward 0.585",
        comment=TRAIN_COMMENT + """
# All 8 variants at 0.585, below the plateau of PFC (readout RL, no obs pred) (0.594 over its last 1,000 updates; at
# 0.60 it was only matched on upward fluctuations). HOW = "closest" with TOLERANCE 0.01: the checkpoint nearest 0.585
# (18-30 networks a variant; the trained ones learn fast enough to pass 0.585 between checkpoints 50 updates apart).""",
        lines={"TARGET =": "TARGET = 0.585         # training reward per trial to match at (below every variant's plateau)",
               "HOW =": "HOW = \"closest\"        # the checkpoint nearest TARGET",
               "TOLERANCE =": "TOLERANCE = 0.01       # networks whose chosen checkpoint is further than this from TARGET are left out",
               "ANALYSIS =": "ANALYSIS = \"decoding_train_reward_0_585_all\"",
               "OUT =": "OUT = RESULTS / \"activity_train_reward_0_585_all\"", **TRAIN},
        subs=TRAIN_SUBS),
    "09_12_26_decoding_two_step_reference_train_0_62.ipynb": dict(
        title="two-step reference job, PFC-trained variants matched on training reward 0.62",
        variants="six",
        comment=TRAIN_COMMENT + """
# The six variants whose PFC is trained, at 0.62, which all 30 seeds of each reach (median update 400-700). The untrained
# cores are left out: PFC (readout RL, no obs pred) never reaches 0.62 and PFC-BG (no obs pred) only in 18 of 30.""",
        lines={"TARGET =": "TARGET = 0.62          # training reward per trial to match at", **TRAIN},
        subs=TRAIN_SUBS),
}

FORCE = "--force" in sys.argv
ONLY = [a for a in sys.argv[3:] if a != "--force"]   # notebook names to (re)write; default all
for name, v in VERSIONS.items():
    if ONLY and name not in ONLY:
        continue
    if os.path.exists(f"{OUT_DIR}/{name}") and not FORCE:
        print("exists, left alone:", name)
        continue
    nb = copy.deepcopy(nb0)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    (i,) = [k for k, c in enumerate(cells) if c["cell_type"] == "code" and SIX in "".join(c["source"])]
    text = "".join(cells[i]["source"])
    assert text.count(OLD_COMMENT) == 1
    text = text.replace(OLD_COMMENT, v["comment"])
    if v.get("variants", "all8") == "all8":
        text = text.replace(SIX, ALL8)
    lines = text.splitlines()
    for start, new in v["lines"].items():
        hits = [k for k, l in enumerate(lines) if l.startswith(start)]
        assert len(hits) == 1, (start, hits)
        lines[hits[0]] = new
    cells[i]["source"] = ("\n".join(lines) + "\n").splitlines(keepends=True)
    for old, new in v.get("subs", {}).items():
        hits = [c for c in cells if c["cell_type"] == "code" and old in "".join(c["source"])]
        assert hits, old
        for c in hits:
            c["source"] = "".join(c["source"]).replace(old, new).splitlines(keepends=True)
    (j,) = [k for k, c in enumerate(cells) if "xlim=(0, 1000)" in "".join(c["source"])]
    cells[j]["source"] = "".join(cells[j]["source"]).replace(
        "xlim=(0, 1000)", 'xlim=(0, curves["update"].max())').splitlines(keepends=True)
    head = "".join(cells[0]["source"]) if "## **Decoding" in "".join(cells[0]["source"]) else None
    k0 = next(k for k, c in enumerate(cells) if "## **Decoding model identity" in "".join(c["source"]))
    cells[k0]["source"] = "".join(cells[k0]["source"]).replace(
        "(two-step reference job)", f"({v['title']})").splitlines(keepends=True)
    json.dump(nb, open(f"{OUT_DIR}/{name}", "w"), indent=1, ensure_ascii=False)
    print("wrote", name)
