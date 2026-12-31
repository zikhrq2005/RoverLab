"""Compare the fixed 3D mission across controllers and mover settings."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/cleaning_slam"))
from cleaning_slam_code.desktop import Simulation


def evaluate():
    sim = Simulation()
    for moving in (False, True):
        for mode in ("classic", "ddqn", "ppo"):
            sim.reset(mode, moving)
            while not sim.mission.done:
                sim.step(mapping=False)
            t = sim.mission
            yield [
                "moving" if moving else "parked",
                mode,
                t.state,
                t.index,
                sim.contacts,
                round(sim.d.time, 2),
                round(t.length, 3),
                round(sim.min_range, 3),
                t.learned,
                t.guards,
            ]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "scene controller outcome cleaned contacts seconds path_m closest_ray_m blended_steps yield_steps".split()
    )
    out.writerows(evaluate())
