"""
Set up a hyperparameter search: write one scripts/train.py config per combination of settings
(a grid) from a short search file, and a run.sh that trains them all in one pool of workers and
then summarises them.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/make_search.py --search scripts/01_12_26_2afc_search/search.json
then
    bash scripts/01_12_26_2afc_search/run.sh

The search file (JSON):
    base          a job config to start from (every setting not set below comes from it)
    out           results folder for the search; each condition gets <out>/<condition>/
    variants      variants to train in every condition
    seeds         seeds per variant and condition
    total_trials  training trials per network, the same in every condition, so conditions differ
                  in how experience is used, not how much there is: n_updates = total_trials /
                  (batch_size x trials per episode). Leave out to keep each config's n_updates.
    checkpoints   tests during training per network (checkpoint_every = n_updates / checkpoints)
    grid          settings to cross, "<section>.<name>": [values], e.g. "agent.gamma": [0, 0.9],
                  "training.batch_size": [1, 8], "task.n_trials": [50, 100]. Also
                  "lr_bg_ratio": [1, 5], which sets agent.lr_bg to that multiple of agent.lr.
    set           settings changed in every condition, "<section>.<name>": value
    wandb         the configs' "wandb" section (its group is set to the search's name, so all
                  conditions are one W&B group; null or absent: no W&B logging)
    tag           optional: a prefix for this search's condition names, e.g. "ent0.1"
    skip          optional: combinations not to write, as a list of settings, e.g.
                  [{"agent.gamma": 0, "agent.lr": 0.01, "lr_bg_ratio": 1}], for settings already
                  trained in another folder of "out" (e.g. a main job); a combination is skipped
                  if it matches every setting of an entry
Writes, next to the search file: configs/<condition>.json (one per combination, named by its
settings), conditions.csv (each condition's settings) and run.sh.
Summarise the results (also part-way through) with scripts/summarise_search.py, and plot them
with scripts/plot_search.py (run.sh does both at the end).

Sweeping more settings later into the same results folder: write another search file with the
same "out" (e.g. a new grid, or the same grid with a changed "set"). Its conditions go beside
the earlier ones and scripts/plot_search.py plots them all together, reading each condition's
settings from its config. Condition names come from the grid values (and the tag), so two
searches can produce the same name; if that folder already holds runs with other settings,
this script stops and asks for a "tag" rather than let them mix.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

from train import load_config, task_name

TRIALS_PER_EPISODE = {"two_step": "n_trials", "2afc": "n_trials", "bandit": "n_trials"}


def short(key):
    """A short name for a setting in condition names, e.g. agent.gamma -> gamma."""
    return {"training.batch_size": "batch", "lr_bg_ratio": "bgx", "task.n_trials": "trials",
            "training.continuous": "cont"}.get(key, key.split(".")[-1])


def assign(config, key, value):
    section, name = key.split(".", 1)
    config.setdefault(section, {})[name] = value


def make_condition(base, search, settings):
    config = json.loads(json.dumps(base))  # deep copy
    for key, value in {**search.get("set", {}), **settings}.items():
        if key == "lr_bg_ratio":
            continue
        assign(config, key, value)
    if "lr_bg_ratio" in settings:
        config["agent"]["lr_bg"] = round(config["agent"]["lr"] * settings["lr_bg_ratio"], 10)

    training = config["training"]
    if search.get("total_trials"):
        per_episode = config["task"].get(TRIALS_PER_EPISODE[task_name(config)])
        if not per_episode:
            raise SystemExit("total_trials needs episodes of a fixed number of trials (task n_trials)")
        per_update = training["batch_size"] * per_episode
        if search["total_trials"] % per_update:
            raise SystemExit(f"total_trials ({search['total_trials']}) isn't a multiple of "
                             f"batch_size x n_trials ({per_update})")
        training["n_updates"] = search["total_trials"] // per_update
    if search.get("checkpoints"):
        training["checkpoint_every"] = max(1, training["n_updates"] // search["checkpoints"])
    training["seeds"] = search["seeds"]
    config["variants"] = search["variants"]
    config["overrides"] = {}
    name = "_".join(([search["tag"]] if search.get("tag") else []) + [f"{short(k)}{v}" for k, v in settings.items()])
    config["out"] = f"{search['out'].rstrip('/')}/{name}"
    if search.get("wandb"):
        config["wandb"] = {**search["wandb"], "group": Path(search["out"]).name}
    else:
        config.pop("wandb", None)
    return name, config


SAME_FOLDER_OK = {"out", "variants", "overrides", "wandb"}


def check_existing(saved, config, search_path):
    """Stop if a condition folder of this name already holds runs trained with other settings
    (seeds, workers and the variants trained may differ)."""
    if not saved.exists():
        return
    old = json.loads(saved.read_text())
    def settings(c):
        c = {k: v for k, v in c.items() if k not in SAME_FOLDER_OK}
        c["training"] = {k: v for k, v in c.get("training", {}).items() if k not in ("seeds", "workers", "extend")}
        return c
    if settings(old) != settings(config):
        diff = sorted(f"{s}.{k}" for s in set(settings(old)) | set(settings(config)) if isinstance(config.get(s), dict)
                      for k in set(old.get(s, {})) | set(config.get(s, {})) if old.get(s, {}).get(k) != config.get(s, {}).get(k))
        raise SystemExit(f"{saved.parent} already holds runs with other settings ({', '.join(diff)}). "
                         f'Add a "tag" to {search_path} so this search\'s conditions get their own names.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", required=True, help="search file (JSON)")
    args = parser.parse_args()
    path = Path(args.search)
    search = json.loads(path.read_text())
    base = json.loads(Path(search["base"]).read_text())
    folder = path.parent
    (folder / "configs").mkdir(exist_ok=True)

    keys = list(search["grid"])
    rows = []
    for values in itertools.product(*search["grid"].values()):
        settings = dict(zip(keys, values))
        if any(all(settings.get(k) == v for k, v in skip.items()) for skip in search.get("skip", [])):
            print("skipped (trained elsewhere):", settings)
            continue
        name, config = make_condition(base, search, settings)
        check_existing(Path(config["out"]) / "config.json", config, path)
        config_path = folder / "configs" / f"{name}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        load_config(config_path)  # checks the config is complete and its variants exist
        rows.append({"condition": name, **settings, "lr_bg": config["agent"].get("lr_bg"),
                     "n_updates": config["training"]["n_updates"],
                     "checkpoint_every": config["training"]["checkpoint_every"],
                     "config": str(config_path)})
    with open(folder / "conditions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    out = search["out"].rstrip("/")
    n_runs = len(rows) * len(search["variants"]) * search["seeds"]
    (folder / "run.sh").write_text(f"""#!/bin/bash
# Hyperparameter search: {len(rows)} conditions ({' x '.join(f'{short(k)} {len(v)}' for k, v in search['grid'].items())})
# x {len(search['variants'])} variants x {search['seeds']} seeds = {n_runs} networks, all in one pool of
# workers. Written by scripts/make_search.py from {path} (edit that and rerun make_search.py
# rather than editing the configs). Then summarise: success rate, trials to the plateau and
# test measures per condition, and heatmaps over each pair of settings.
#
# Run from the repo root, in the cogtasks environment:
#     bash {folder}/run.sh
# Resumable: run the same command again and finished networks are skipped.

set -eo pipefail
mkdir -p {out}
KEEP_AWAKE=$(command -v caffeinate >/dev/null && echo "caffeinate -i" || echo "")
$KEEP_AWAKE python scripts/train.py --config {folder}/configs/*.json 2>&1 | tee -a {out}/train.log
python scripts/summarise_search.py --search {path}
python scripts/plot_search.py --results {out}
""")
    print(f"{len(rows)} conditions, {n_runs} networks: configs in {folder}/configs/, "
          f"run with: bash {folder}/run.sh")


if __name__ == "__main__":
    main()
