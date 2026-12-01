"""
Plot a job's results with the plotting script for its task, read from the config.json that
scripts/train.py saved in the results folder (task "name"; see TASKS in scripts/train.py).
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment:
    python scripts/plot.py --results results/24_11_26_two_step_bp_long
    python scripts/plot.py --results <folder> --exclude ff_history    # any other arguments go
                                                                      # to the task's script
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from train import REPO, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="results folder of a scripts/train.py job")
    args, rest = parser.parse_known_args()
    config = Path(args.results) / "config.json"
    if not config.exists():
        raise SystemExit(f"No {config}: plot jobs that weren't run by scripts/train.py with their "
                         "task's script directly")
    name = json.loads(config.read_text())["task"].get("name", "two_step")
    if name not in TASKS:
        raise SystemExit(f"Unknown task {name!r} in {config}: use one of {list(TASKS)}")
    script = REPO / TASKS[name]["plot"]
    subprocess.run([sys.executable, str(script), "--results", args.results, *rest], check=True)


if __name__ == "__main__":
    main()
