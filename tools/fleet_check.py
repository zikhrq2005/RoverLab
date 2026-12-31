"""Run paired V4 trials with common starting geometry and seed."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.fleet import Fleet
from rover.planning import LOCAL, SOLVERS
from rover.worlds import SCENES


def one(job):
    scene, n, seed, mode, planner = job
    s = Fleet(scene, seed, robots=n, mode=mode, planner=planner, vision=False)
    for _ in range(42000):
        if s.done:
            break
        s.step(False)
    state = (
        "COMPLETE"
        if all(a.state == "COMPLETE" for a in s.units)
        else "/".join(u.state for u in s.units)
    )
    row = [
        scene,
        n,
        seed,
        mode,
        planner,
        state,
        s.grid.cleaned,
        s.grid.count,
        int(s.present.sum()),
        s.contacts,
        round(s.d.time, 1),
        round(sum(a.path for a in s.units), 2),
        sum(a.stops for a in s.units),
        round(s.min_sep, 3) if n > 1 else "",
        sum(a.replans for a in s.units),
        sum(a.router.fallbacks for a in s.units),
    ]
    print(*row, flush=True)
    s.close()
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=["Home"])
    p.add_argument("--mode", choices=LOCAL, default="sac")
    p.add_argument("--planner", choices=SOLVERS, default="A*")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    jobs = [
        (scene, n, seed, args.mode, args.planner)
        for seed in args.seeds
        for scene in args.scenes
        for n in (1, 2)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, jobs))
    dest = Path("runs/fleet-results.csv")
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "scene robots seed mode planner status clean available remaining_spots contacts seconds meters services min_separation_m replans astar_fallbacks".split()
        )
        writer.writerows(rows)
    if any(r[5] != "COMPLETE" or r[6] != r[7] or r[8] or r[9] for r in rows):
        sys.exit(1)
