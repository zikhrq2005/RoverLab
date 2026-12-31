"""Reproduce the Studio validation table without rendering. Run from checkout."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.sim import SCENES, StudioSim


def check(job):
    scene, mode, vision = job
    sim = StudioSim(scene, mode=mode, vision=vision)
    t = sim.pilot
    try:
        for _ in range(50000):
            if t.done:
                break
            sim.step(mapping=vision)
        result = (
            scene,
            sim.seed,
            mode,
            int(vision),
            t.state,
            sim.grid.cleaned,
            sim.grid.count,
            len(sim.dirt) - int(sim.present.sum()),
            len(sim.dirt),
            t.stops,
            sim.contacts,
            round(sim.d.time, 1),
            round(t.path, 2),
            sim.seen,
        )
        print(*result, flush=True)
        return result
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--vision",
        action="store_true",
        help="Append a Home run with RGB and occupancy updates",
    )
    args = p.parse_args()
    jobs = [(scene, "ppo", False) for scene in SCENES] + [
        ("Home", m, False) for m in ("classic", "ddqn")
    ]
    if args.vision:
        jobs.append(("Home", "ppo", True))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(check, jobs))
    dest = Path("runs/coverage.csv")
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "scene seed controller rgb_and_map state cleaned_cells accessible_cells spots_cleared spots_total services contacts time_s path_m positive_frames".split()
        )
        w.writerows(rows)
    if any(r[4] != "COMPLETE" or r[5] != r[6] or r[7] != r[8] or r[10] for r in rows):
        sys.exit(1)
