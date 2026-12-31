# Training the local controller

The desktop executable path uses NumPy. The training script uses PyTorch on CPU. For a hosted session, open [Train_SAC.ipynb](../notebooks/Train_SAC.ipynb) in Colab, upload a trusted RoverLab ZIP in the first cell and run the notebook. The notebook copies just the trainer and its 2D environment. It plots the log and packages the outputs for download. It does not need a graphics driver or ROS.

## Train locally

Open PowerShell in the project root after starting Studio once.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe tools/train_sac.py --steps 30000 --seed 17
```

To continue an interrupted run, use the same target step count, seed and output directory with `--resume`. To extend a completed run, increase the total. For example, after step 30,000 run the following.

```powershell
.\.venv\Scripts\python.exe tools/train_sac.py --steps 40000 --seed 17 --resume
```

- Every 2,000 steps and on the last step, the trainer logs a block to `runs/sac/training.csv`. **AI lab → Training history** reads that log when available. Close and reopen the panel after another checkpoint. A clean checkout shows the bundled log.
- `runs/sac/latest.pt` holds the optimizer states, critics, targets, actor, random states and replay buffer. Resume begins a fresh episode. Only resume your own checkpoints. A fresh run overwrites files in that output directory. Use `--out` to keep experiments separate.
- `runs/sac/sac.npz` is the best validation actor. The score is ten times the goals reached minus collisions, breaking ties in favour of later checkpoints. To try new weights, make a separate copy of Studio and replace its `rover/sac.npz` with the exported actor. Restart Studio. Copying a training log only changes the charts.
- The original [PPO and DDQN training instructions](training.md) are separate.

## What is being learned

The training environment is the team's 9 m local goal simulator. It produces 24 normalized scan sectors, normalized goal distance, sine and cosine of heading error, forward speed and turn rate. The actor has two 64-unit ReLU layers. It predicts a diagonal Gaussian with a tanh transform, trained through reparameterized samples. The desktop adapter runs the deterministic tanh of the mean. A* or another global solver still supplies the next waypoint.

Two critics fit the lower soft target from slowly updated copies. The entropy weight is 0.10, the discount is 0.985, and target interpolation uses 0.009. The replay buffer holds up to 50,000 transitions. Batches contain 96 samples. Actor and critic learning rates are 0.0005 and 0.0007. The first 700 actions are random.

Training starts with short goals and a single obstacle. At 22% and 55% of the requested total, the maximum target distance and heading uncertainty increase. Later stages have four obstacles. Positions, radii, motor gains and range noise are randomized. Reward shaping adds progress and heading alignment to the original task, penalizes turning and retains its collision, clearance and success terms. The curriculum is tied to the requested step count, so changing the target also changes stage boundaries.

## Measured run

The [bundled log](sac-training.csv) records 30,000 steps with seed 17. The selected step-30,000 model reached 16 out of 16 validation goals with zero contacts for the validation seed 194. An independent evaluation with seed 941 reached **37 of 40 goals**. There was one collision and two timeouts. These are single-robot waypoint trials with a 125-step limit, separate from the 3D floor-coverage checks. They do not establish that SAC is the best controller overall.

To reproduce the independent evaluation from the project root after installing the optional training packages, use Python.

```python
from pathlib import Path
import numpy as np
import torch
from tools.train_sac import evaluate, net

actor = net(29, 4)
with np.load(Path("rover/sac.npz"), allow_pickle=False) as model:
    actor.load_state_dict({k: torch.from_numpy(model[k]) for k in model.files if k != "step"})
print(evaluate(actor, 941, 40))
```
