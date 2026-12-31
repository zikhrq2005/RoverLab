# RoverLab Fleet 5

A desktop robotics lab for testing how two autonomous cleaners share a room. Change a route planner, close a lane, or call one rover home. Watch the other adapt, then replay the mission and measure the cost of the change.

**[Download for Windows x64](https://github.com/zikhrq2005/RoverLab/releases/download/v5.0.0/RoverLab-Windows.zip)** · [Release notes and checksums](https://github.com/zikhrq2005/RoverLab/releases/tag/v5.0.0)

[الدليل بالعربي](docs/windows-ar.md) · [Example mission report](docs/mission.pdf) · [Comparison PDF](docs/comparison.pdf) · [Training notebook](notebooks/Train_SAC.ipynb) · [ROS 2 and Gazebo](docs/ros.md)

![Two robots dividing a furnished room, with paths and shared coverage](docs/fleet.png)

## Run on Windows

Extract **RoverLab-Windows.zip** completely. Open **RoverLab.exe** from the extracted folder. Keep the adjacent **runtime** folder. Alternatively, **Install.exe** copies the same files to your user profile and adds shortcuts. Both options include Python, Tcl/Tk, MuJoCo, NumPy and the learned policies. No download or administrator access is needed at launch.

The target is Windows 10 or 11 x64 with an OpenGL driver. Builds are unsigned. The [build guide](packaging/windows/README.md) covers verification and troubleshooting. If you downloaded the source instead, see [Run from source](#run-from-source).

## Try a mission

1. Press **Start** in Home and click the speed control to reach **25×**. The mint and blue paths show where each robot has travelled. Select **Q** to switch robots or **C** to cycle cameras.
2. Choose **Close lane** and click free floor ahead of a rover. The closure lasts 22 simulated seconds. Compare the new route with the path taken by its teammate.
3. Open **Insights → Live** to see each robot's contribution. **Archive** keeps a partial run. Completed and halted missions enter **History** automatically.
4. Open **Compare** and click **Replay** next to any result. Ten included trials work even before your first run. Drag the timeline or switch to an overhead camera. **Esc** returns to the paused mission.

![Live comparison of battery, bin fill, coverage and speed](docs/insights.png)

## What changes when you switch controllers?

On Home, with two robots and seed 17, every drive controller covered **5,859 reachable cells** and cleared **26 dirt spots** with **zero recorded contacts**. The geometric follower finished fastest on this layout. SAC was the fastest of the three learned hybrids.

| Local control with A* | Simulated seconds | Combined travel | Service visits |
| --- | ---: | ---: | ---: |
| Geometric | 556.0 | 252.35 m | 4 |
| DWA | 613.8 | 263.20 m | 4 |
| PPO | 634.7 | 259.82 m | 4 |
| DDQN | 634.0 | 257.93 m | 4 |
| SAC | 611.0 | 256.46 m | 4 |

A separate [run with RGB cameras and shared mapping](docs/mission.pdf) took 631.4 simulated seconds with A* and SAC. Both robots docked, with full coverage and no contacts.

The second suite held SAC fixed. Theta* finished in 609.6 s, just 1.4 s ahead of A*. It also triggered 101 replans against 19 for A*. These are single runs on one seed. Repeat across rooms and seeds before drawing a general conclusion. The A* and SAC pairing appears once in each suite.

![Measured results and per-run replay buttons](docs/compare.png)

**Run your own experiment.** In **AI lab**, choose a fixed planner or controller. Select **Insights → Compare → Compare controllers** or **Compare planners**, then **Run 5 trials**. Each trial begins at the docks with the same scene, furniture, seed and team size. Settings for the focused robot apply to both units. The trial excludes live commands, temporary closures, RGB, mapping updates, noise, exploration and fog. The range guards and physics remain active. A trial ends on completion, a halt or 42,000 control steps. A short halted run is a failure. Check status and coverage before comparing times.

[Controller CSV](docs/drive-results.csv) · [Planner CSV](docs/route-results.csv) · [Earlier single vs paired runs in seven scenes](docs/fleet-results.csv)

## Review and export

![Reconstructed mission with recorded positions and a movable time cursor](docs/replay.png)

| Control | Output |
| --- | --- |
| Save / Load | One resumable physics checkpoint in `runs/fleet.json`. Trusted V4 Fleet saves remain compatible. |
| Live → Full CSV | One row per robot per 100 ms control tick, including proposals, commands and measured velocities |
| History → Replay CSV | Sampled poses, charge, bin, distance and coverage per rover at 5 Hz plus the last tick |
| History → PDF report | Floor plan, recorded routes, team metrics and per-robot totals |
| Compare → Results CSV or Comparison PDF | Metrics for the displayed suite |
| Open runs | Opens the data directory on Windows. Other platforms display the path. |

The EXE stores data under `%LOCALAPPDATA%\RoverLab\runs`. Source runs use the working directory. Keep both files for each [history entry](docs/history.png), a small JSON summary and a compressed track. Replay reconstructs a separate scene from measured poses. Brush animation, disappearing dirt and moving props are approximations. It stores no video or camera frames. Reports use the simulation clock. The speed selector is a target. Live also shows achieved speed and drawing rate.

## Run from source

Use Python 3.12 with Tk. On Windows, **Start-RoverLab.cmd** creates a virtual environment and downloads the dependencies once. For manual setup, activate a clean environment in the repository root and run the following commands.

```sh
python -m pip install -r requirements-3d.txt
python run.py
```

```sh
python run.py --low --no-vision
python run.py --scene Office --robots 1 --mode ppo
python run.py --scene Hospital --planner "D* Lite" --mode dwa --noise --explore --fog
python run.py --headless --seed 17
python tools/compare.py --suite drive --planner "A*" --seed 17
python tools/compare.py --suite route --mode sac --seed 17
python -m unittest discover -s tests -v
```

The CLI writes a summary table to `runs/<suite>-results.csv` and preserves individual tracks in `runs/history`. Each CLI suite replaces its own table. Headless missions keep occupancy updates and disable RGB by default. Use `--vision` to enable both. On Linux with EGL, set `MUJOCO_GL=egl` and `ROVER_RENDER=1` for offscreen rendering tests. Optional training checks need [training dependencies](requirements-train.txt).

## Inside the simulator

- **Planning.** [Routing](rover/planning.py) uses a known 10 cm floor grid inflated for clearance. A*, Theta*, Dijkstra, D* Lite and RRT* share visibility shortcuts. RRT* can fall back to A* after 230 attempts. The lab shows fallback counts.
- **Driving.** A geometric follower, a dynamic window controller and three hybrid controllers share range and collision checks. PPO, DDQN and SAC propose corrections on eligible straight segments. Learned proposals contribute 22% of forward speed and 15% of turn rate before safety checks. [Train SAC locally or in Colab](docs/sac.md).
- **Fleet.** [Dispatch](rover/fleet.py) divides cells by travel cost to the two berths. A cell counts only once. Both rovers share one charger. Recall a unit through **AI lab** to transfer work to its teammate.
- **Perception.** Each robot casts 72 rays. The [survey](rover/localization.py) integrates scans at 1 Hz per unit and can correct noisy odometry locally. Control still uses simulator poses and known geometry. Floor cameras slow brushing near detected spots. Physical brush overlap clears them.
- **Analysis.** [Metrics](rover/metrics.py), [Insights](rover/insights.py) and [reports](rover/reports.py) share the same mission records. Coverage excludes clearance margins and disconnected cells. Power use sums decreases in battery percentage points across both robots, including cycles after charging.

The [Fleet field guide](V4.md) covers the editor, manual control, settings and survey. Use **Insights** in place of the earlier Charts button. Narrow passages or conflicting manual targets may stall a run. This project models simulated robots only.

## Project and verification

RoverLab started as Group 17's AI Planning for Robot Systems project. The original team supplied PPO and DDQN. The desktop edition extends that work with MuJoCo, multi-robot coverage, SAC and reproducible experiments. The [ROS 2 workflow](docs/ros.md) and `python run.py --legacy` retain the four-stop mission.

[Simulation CI](.github/workflows/checks.yml) covers Python and the ROS package. [Windows packaging](.github/workflows/windows-release.yml) builds both ZIPs and tests portable and installed entry points when manually triggered. It does not publish a release. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
