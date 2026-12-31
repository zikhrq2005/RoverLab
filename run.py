"""Run RoverLab from a source checkout without installing ROS."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "cleaning_slam"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from cleaning_slam_code.console3d import MODES, save_csv, window
from cleaning_slam_code.desktop import Simulation

from rover import ui
from rover.metrics import record
from rover.fleet import Fleet
from rover.planning import LOCAL, SOLVERS
from rover.sim import SCENES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=LOCAL, default=None)
    parser.add_argument("--robots", type=int, choices=(1, 2), default=2)
    parser.add_argument("--planner", choices=SOLVERS, default="A*")
    for flag in ("explore", "noise", "fog"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument(
        "--static", action="store_true", help="Park all moving obstacles"
    )
    parser.add_argument(
        "--low", action="store_true", help="Use a smaller 3D framebuffer"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run to termination and save a CSV"
    )
    parser.add_argument("--scene", choices=SCENES, default="Home")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--legacy", action="store_true", help="Run the original four-stop V2 facility"
    )
    parser.add_argument(
        "--vision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Onboard RGB sensor. Off by default for headless runs",
    )
    parser.add_argument(
        "--load", type=Path, help="Restore a Studio checkpoint including its settings"
    )
    parser.add_argument(
        "--limit", type=int, default=50000, help="Maximum headless fleet control steps"
    )
    args = parser.parse_args()
    if args.legacy:
        if args.mode and args.mode not in MODES:
            parser.error("Legacy supports ppo, ddqn or classic")
        sim = Simulation(args.mode or "ppo", not args.static)
        if args.headless:
            while not sim.mission.done:
                sim.step()
            print(sim.mission.state, round(sim.d.time, 1), "s", save_csv(sim, "runs"))
            sys.exit(0 if sim.mission.state == "DOCKED" else 1)
        window(sim, args.low)
    else:
        s = (
            Fleet.load(args.load)
            if args.load
            else Fleet(
                args.scene,
                args.seed,
                mode=args.mode or "sac",
                moving=not args.static,
                robots=args.robots,
                planner=args.planner,
                noise=args.noise,
                explore=args.explore,
                fog=args.fog,
            )
        )
        s.vision = (
            (s.vision and not args.headless) if args.vision is None else args.vision
        )
        if not args.headless:
            ui.window(s, args.low)
        else:
            try:
                s.pilot.manual = False
                for _ in range(args.limit):
                    if s.done:
                        break
                    s.step()
                print(
                    s.scene,
                    s.pilot.mode,
                    "/".join(a.state for a in s.units),
                    f"{s.grid.cleaned}/{s.grid.count}",
                    round(s.d.time, 1),
                    "s",
                    s.contacts,
                    "contacts",
                    ui.export(s),
                    record(s, source="CLI") if s.tick else "",
                )
                sys.exit(0 if all(a.state == "COMPLETE" for a in s.units) else 1)
            finally:
                s.close()
