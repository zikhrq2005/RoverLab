# Learned controllers

## Training with Python

From the repository root in PowerShell, use Python 3.12 and a virtual environment. The default commands below are short **smoke tests**. They create separate files and leave the bundled policies intact.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
$env:PYTHONPATH = "$PWD\src\cleaning_slam"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m cleaning_slam_code.ddqn_main --steps 100 --max-episode-steps 25
.\.venv\Scripts\python.exe -m cleaning_slam_code.ppo_main --steps 100 --rollout-steps 50 --max-episode-steps 25 --minibatch-size 10 --update-epochs 2
```

For a longer experiment in a Bash shell with the training dependencies installed, run the following.

```bash
export PYTHONPATH="$PWD/src/cleaning_slam"
export OMP_NUM_THREADS=1
python -m cleaning_slam_code.ddqn_main --steps 100000 --seed 0
python -m cleaning_slam_code.ppo_main --steps 200000 --seed 0
```

Both commands write weights and episode metrics to `runs/`. Supply a different `--out runs/name.npz` for each experiment to retain older trials. A log includes only completed episodes. The shared room randomizes clear starts and goals at least 4 m apart. DDQN uses replay, an online network for action selection and a target network for evaluation. PPO collects on-policy rollouts, estimates advantages and clips the probability ratio with a default margin of 0.20. Both reward progress and penalize time, turning, proximity and contact. The DDQN turn cost is 0.04 and the PPO cost is 0.025 per unit of absolute yaw rate.

### Weight provenance

The original PyTorch state dictionaries were converted to float32 NumPy arrays by parameter name. NumPy loads them with pickle disabled. The optional PyTorch test compares the network outputs against NumPy across 64 seeded observations. To evaluate a different model, use a separate checkout, replace its matching NPZ file under src/cleaning_slam/models, and rerun the mission benchmark. Floating point rounding can change trajectories near decision boundaries.

| Original checkpoint | SHA-256 before conversion |
| --- | --- |
| ddqn_robot.pt | `db26b039570f75b0a59ee26869e0d93e171419b89601ae18fb03f071643d22e5` |
| ppo_robot.pt | `b111878cc20d75fed6b92f1f62e54c528e261563e2cb042e89b9d11eed491f59` |

The included CSV files beside the models are historical training logs. They predate the full-footprint collision check. Rerunning training changes the data distribution, so it should produce a new experiment. The default models have not been retrained. Compare on held-out starts, goals and motion schedules before drawing a broader conclusion.
