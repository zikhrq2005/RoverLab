"""Repeat each controller or planner on one layout, then save replay and metrics."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.fleet import Fleet
from rover.metrics import bench, write_csv
from rover.planning import LOCAL, SOLVERS
from rover.worlds import SCENES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES, default="Home")
    p.add_argument("--robots", type=int, choices=[1, 2], default=2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--suite", choices=["drive", "route"], default="drive")
    p.add_argument("--mode", choices=LOCAL, default="sac")
    p.add_argument("--planner", choices=SOLVERS, default="A*")
    args = p.parse_args()
    s = Fleet(
        args.scene,
        args.seed,
        mode=args.mode,
        planner=args.planner,
        robots=args.robots,
        vision=False,
    )
    s.close()

    def progress(index, value, percent):
        if not percent:
            print("Running", value, flush=True)

    rows = bench(s.config(), s.items, args.suite, progress)
    print(write_csv("runs/" + args.suite + "-results.csv", rows))
    for row in rows:
        print(
            row["drive"], row["planner"], row["seconds"], row["state"], row["contacts"]
        )
    if any(r["state"] != "complete" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
