"""Train a Double DQN navigation policy in a randomized 2-D simulator.

Observation: 29 values:
24 LiDAR beams, normalized goal distance, sin/cos goal heading,
normalized linear velocity and normalized angular velocity.

Training is numerical; it does not step Gazebo.
"""

import argparse
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .room import ACTIONS, RoomEnv


class QNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(29, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, capacity=20000):
        self.data = deque(maxlen=capacity)

    def add(self, *transition):
        self.data.append(transition)

    def sample(self, n):
        batch = random.sample(self.data, n)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.asarray(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.asarray(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.data)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = RoomEnv(args.seed, args.max_episode_steps, turn_cost=0.04)

    online = QNet()
    target = QNet()
    target.load_state_dict(online.state_dict())

    optimizer = torch.optim.Adam(
        online.parameters(),
        lr=1e-3,
    )

    replay = Replay(args.replay_capacity)

    obs = env.reset()
    episode_return = 0.0
    episode = 0
    epsilon = 1.0
    rows = []

    for step in range(1, args.steps + 1):
        if random.random() < epsilon:
            action = random.randrange(len(ACTIONS))
        else:
            with torch.no_grad():
                state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

                action = int(online(state).argmax(dim=1).item())

        next_obs, reward, terminated, truncated, info = env.step(ACTIONS[action])

        # Only a true terminal state disables bootstrapping.
        replay.add(
            obs,
            action,
            reward,
            next_obs,
            terminated,
        )

        obs = next_obs
        episode_return += reward

        epsilon = max(
            args.epsilon_min,
            1.0 - (step / args.steps) * (1.0 - args.epsilon_min),
        )

        if len(replay) >= args.batch_size and step % 4 == 0:
            states, actions, rewards, next_states, dones = replay.sample(
                args.batch_size
            )

            q_values = online(states).gather(1, actions[:, None]).squeeze(1)

            with torch.no_grad():
                # Double DQN: online chooses, target evaluates.
                next_actions = online(next_states).argmax(dim=1)

                next_q = target(next_states).gather(1, next_actions[:, None]).squeeze(1)

                targets = rewards + args.gamma * (1.0 - dones) * next_q

            loss = F.smooth_l1_loss(q_values, targets)

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(online.parameters(), 10.0)

            optimizer.step()

        if step % args.target_update == 0:
            target.load_state_dict(online.state_dict())

        if terminated or truncated:
            episode += 1

            rows.append(
                [
                    episode,
                    step,
                    episode_return,
                    int(info["success"]),
                    int(info["collision"]),
                ]
            )

            print(
                f"episode={episode} step={step} "
                f"return={episode_return:.1f} "
                f"success={info['success']} "
                f"collision={info['collision']} "
                f"epsilon={epsilon:.3f}"
            )

            obs = env.reset()
            episode_return = 0.0

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.suffix != ".npz":
        raise ValueError("Use an .npz output path")
    np.savez(
        output,
        **{
            name: value.detach().cpu().numpy()
            for name, value in online.state_dict().items()
        },
    )

    csv_path = output.with_suffix(".csv")

    np.savetxt(
        csv_path,
        np.asarray(rows, dtype=float).reshape(-1, 5),
        delimiter=",",
        header="episode,step,return,success,collision",
        comments="",
    )

    print(f"Saved policy: {output}")
    print(f"Saved episode metrics: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/ddqn_robot.npz")
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument("--replay-capacity", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-update", type=int, default=1000)
    parser.add_argument("--epsilon-min", type=float, default=0.05)

    train(parser.parse_args())
