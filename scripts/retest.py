"""
Test the trained networks of a finished scripts/train.py job again, on its test sessions, from
the weights saved in runs/<variant>_seed<seed>/model.pt. Nothing is retrained.

With --greedy, each network takes its most likely action at every step instead of sampling from
its policy: this separates what a network believes (which side is better) from the randomness
its policy keeps (the entropy bonus keeps it stochastic). New jobs can do this as they train,
with "greedy_test": true under evaluation in the config.
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/retest.py --results results/27_11_26_two_step_pfcbg/16x10 --greedy

Saves <results>/retest_greedy.csv (or retest_sampled.csv): one row per run with the test
measures, and prints the mean over runs, also over the seeds that learned (learning_outcomes.csv).

With --sessions N, every network and the job's baselines are tested on N sessions (the job's
test seed onwards; the job itself used evaluation n_episodes) and everything goes in a folder,
<results>/retest_<sampled|greedy>_<N>_sessions/:
    retest.csv          one row per run, as above
    summary.csv         the job's summary.csv with the test measures replaced by these (and the
                        job's greedy_* columns dropped, since they come from the original sessions)
    test_trials.csv.gz  every test trial, networks and baselines
Plot it with the job's figures: python scripts/plot.py --results <results> --tests <that folder>
Two-step, 300 sessions: about 1 min per network on one core (use --workers to leave cores free).
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from cogreps import agents
from cogreps.variants import full_settings
from train import TASKS, evaluation_settings, load_config, make_agent, make_env_fn, task_name, task_settings


def test_settings(config, sessions):
    evaluation = evaluation_settings(config)
    if sessions:
        evaluation["n_episodes"] = sessions
    return evaluation


def retest(run_dir, settings, config, greedy, sessions=None):
    torch.set_num_threads(1)
    variant, seed = re.fullmatch(r"(.+)_seed(\d+)", run_dir.name).groups()
    spec = TASKS[task_name(config)]
    agent = make_agent(settings, make_env_fn(config)(), int(seed))
    agent.model.load_state_dict(torch.load(run_dir / "model.pt"))
    agent.greedy, agent.generator = greedy, torch.Generator().manual_seed(int(seed))
    measures, trials = spec["evaluate"](agent, task_settings(config), **test_settings(config, sessions))
    trials["agent"], trials["seed"] = variant, int(seed)
    return {"agent": variant, "seed": int(seed), **measures}, trials


def retest_baseline(name, params, config, sessions):
    params = dict(params)
    Baseline = getattr(agents, params.pop("class"))
    spec = TASKS[task_name(config)]
    measures, trials = spec["evaluate"](lambda env: Baseline(env, seed=0, **params), task_settings(config),
                                        **test_settings(config, sessions))
    trials["agent"] = name
    return {"agent": name, **measures}, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True)
    parser.add_argument("--greedy", action="store_true", help="most likely action instead of sampling")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--sessions", type=int, default=None,
                        help="test sessions per network (and baseline); results go in their own folder")
    args = parser.parse_args()
    results = Path(args.results)
    config = load_config(results / "config.json")
    resolved = json.loads((results / "resolved_variants.json").read_text())
    runs = sorted(d for d in (results / "runs").iterdir() if (d / "model.pt").exists())
    settings = {name: full_settings(s, saved=True) for name, s in resolved.items()}

    mode = "greedy" if args.greedy else "sampled"
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(retest, d, settings[re.fullmatch(r"(.+)_seed\d+", d.name).group(1)],
                            config, args.greedy, args.sessions) for d in runs]
        if args.sessions:
            jobs += [pool.submit(retest_baseline, name, params, config, args.sessions)
                     for name, params in config.get("baselines", {}).items()]
        done = [job.result() for job in jobs]
    table = pd.DataFrame([row for row, _ in done])
    if args.sessions:
        folder = results / f"retest_{mode}_{args.sessions}_sessions"
        folder.mkdir(exist_ok=True)
        path = folder / "retest.csv"
        pd.concat([trials for _, trials in done], ignore_index=True).to_csv(folder / "test_trials.csv.gz", index=False)
        summary = pd.read_csv(results / "summary.csv")
        summary = summary.drop(columns=[c for c in summary if c.startswith("greedy_")])
        key = ["agent", "seed"]
        new = table.copy()
        replaced = [c for c in new if c not in key and c in summary]
        summary["seed_key"] = summary.seed.fillna(-1)
        new["seed_key"] = new.seed.fillna(-1) if "seed" in new else -1
        merged = summary.drop(columns=replaced).merge(new.drop(columns=["seed"]), on=["agent", "seed_key"], how="left")
        merged = merged.drop(columns="seed_key")[[c for c in summary.columns if c != "seed_key"]]
        merged.to_csv(folder / "summary.csv", index=False)
        (folder / "info.json").write_text(json.dumps({"sessions": args.sessions, "greedy": args.greedy,
                                                       "session_seed": test_settings(config, args.sessions).get("seed")}, indent=2))
    else:
        path = results / f"retest_{mode}.csv"
    table.to_csv(path, index=False)
    table = table[table.seed.notna()] if "seed" in table else table

    measures = [c for c in ("test_reward", "test_correct", "mb_index", "reward_effect") if c in table]
    print(f"{'Greedy' if args.greedy else 'Sampled'} actions, {len(table)} runs (mean):")
    print(table.groupby("agent")[measures].mean().round(3).to_string())
    outcomes = results / "learning_outcomes.csv"
    if outcomes.exists():
        learned = pd.read_csv(outcomes).query("outcome == 'learned'")[["agent", "seed"]]
        learners = table.merge(learned.astype({"seed": int}), on=["agent", "seed"])
        print(f"\nSeeds that learned ({len(learners)}):")
        print(learners.groupby("agent")[measures].mean().round(3).to_string())
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
