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
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from cogreps.variants import full_settings
from train import TASKS, evaluation_settings, load_config, make_agent, make_env_fn, task_name, task_settings


def retest(run_dir, settings, config, greedy):
    torch.set_num_threads(1)
    variant, seed = re.fullmatch(r"(.+)_seed(\d+)", run_dir.name).groups()
    spec = TASKS[task_name(config)]
    agent = make_agent(settings, make_env_fn(config)(), int(seed))
    agent.model.load_state_dict(torch.load(run_dir / "model.pt"))
    agent.greedy, agent.generator = greedy, torch.Generator().manual_seed(int(seed))
    measures, _ = spec["evaluate"](agent, task_settings(config), **evaluation_settings(config))
    return {"agent": variant, "seed": int(seed), **measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True)
    parser.add_argument("--greedy", action="store_true", help="most likely action instead of sampling")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    results = Path(args.results)
    config = load_config(results / "config.json")
    resolved = json.loads((results / "resolved_variants.json").read_text())
    runs = sorted(d for d in (results / "runs").iterdir() if (d / "model.pt").exists())
    settings = {name: full_settings(s, saved=True) for name, s in resolved.items()}

    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(retest, d, settings[re.fullmatch(r"(.+)_seed\d+", d.name).group(1)],
                            config, args.greedy) for d in runs]
        table = pd.DataFrame([job.result() for job in jobs])
    path = results / f"retest_{'greedy' if args.greedy else 'sampled'}.csv"
    table.to_csv(path, index=False)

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
