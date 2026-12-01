"""
Pick a performance-matched checkpoint of every network in a finished scripts/train.py job, test
those checkpoints on more sessions, and record their activity on the same test sessions, with
trial labels, for representation analyses. (The same steps, one at a time, in a notebook: see
cogreps/activity.py.)
Author: patrick.mccarthy@dpag.ox.ac.uk

Run from the repo root, in the cogtasks environment. First see which levels each variant reaches:
    python scripts/record_activity.py --results results/30_11_26_two_step_reference --levels 0.58 0.6 0.62 0.64
then record at one:
    python scripts/record_activity.py --results results/30_11_26_two_step_reference --target 0.6

Matching (see match_performance): each network's checkpoint test measure (--measure, default
test_reward) is smoothed over 3 checkpoints; --how first takes the first checkpoint at which it
reaches --target (a point in learning), --how closest the checkpoint closest to it. Networks whose
chosen checkpoint is further than --tolerance from target are left out (listed in info.json).

Saves in --out (default <results>/activity_<measure>_<target>):
    networks.csv   the chosen networks: checkpoint, its measures there, retest_* (on --retest new
                   sessions) and recorded_* (on the recorded sessions)
    steps.csv.gz   every recorded step of every network, with trial labels
    activity/      one .npz per network: pfc, bg, policy, value, pred_obs (where it has them)
    info.json      the settings used
Load with cogreps.activity.load_activity(out, layer).
"""

import argparse
from pathlib import Path

import pandas as pd

from cogreps import activity as act


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="the job's results folder")
    parser.add_argument("--levels", type=float, nargs="+",
                        help="only print how many seeds of each variant reach these levels")
    parser.add_argument("--target", type=float, help="level of --measure to match networks at")
    parser.add_argument("--measure", default="test_reward", help="checkpoint test measure to match on")
    parser.add_argument("--how", default="first", choices=["first", "closest"])
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--learned-only", action="store_true",
                        help='only networks whose learning outcome is "learned" (needs the job plotted)')
    parser.add_argument("--retest", type=int, default=50,
                        help="sessions to retest each chosen checkpoint on (0: don't)")
    parser.add_argument("--sessions", type=int, default=20, help="sessions to record")
    parser.add_argument("--trials", type=int, help="trials per recorded session (default: as the job's tests)")
    parser.add_argument("--out", help="output folder")
    parser.add_argument("--workers", type=int, help="parallel processes (default: all cores)")
    args = parser.parse_args()

    pd.set_option("display.width", 200)
    curves = act.checkpoint_curves(args.results)
    if args.levels:
        print(f"Seeds whose smoothed {args.measure} reaches each level:")
        print(act.seeds_reaching(curves, args.levels, args.measure))
        return
    if args.target is None:
        parser.error("give --target (or --levels to choose one)")

    chosen = act.match_performance(curves, args.target, args.measure, args.how, args.tolerance,
                                   outcomes=("learned",) if args.learned_only else None)
    print(f"Matched at {args.measure} = {args.target} ({args.how}, tolerance {args.tolerance}): "
          "networks matched / total, and the median checkpoint:")
    print(chosen.groupby("agent").agg(matched=("matched", "sum"), networks=("matched", "size"),
                                      median_update=("update", "median")))
    if args.retest:
        chosen = act.retest(args.results, chosen, args.retest, workers=args.workers)
    out = Path(args.out or Path(args.results) / f"activity_{args.measure}_{args.target}")
    networks = act.record(args.results, chosen, out, args.sessions, n_trials=args.trials,
                          workers=args.workers)
    cols = [c for c in [f"smoothed_{args.measure}", f"retest_{args.measure}", "recorded_reward"]
            if c in networks]
    print("\nPerformance of the chosen checkpoints, mean (sd) over seeds:")
    print(networks.groupby("agent")[cols].agg(lambda x: f"{x.mean():.3f} ({x.std():.3f})"))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
