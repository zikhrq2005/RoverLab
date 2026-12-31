"""Train a PPO continuous-velocity navigation policy in a 2-D simulator.

Observation: 29 values:
24 LiDAR beams, normalized goal distance, sin/cos goal heading,
normalized linear velocity and normalized angular velocity.

Training is numerical; it does not step Gazebo.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .room import RoomEnv


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()

        self.body = nn.Sequential(
            nn.Linear(29, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        self.mu = nn.Linear(128, 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

        self.value = nn.Linear(128, 1)

    def forward(self, x):
        features = self.body(x)

        mu = self.mu(features)
        log_std = self.log_std.expand_as(mu)
        value = self.value(features).squeeze(-1)

        return mu, log_std, value


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = RoomEnv(
        seed=args.seed,
        max_steps=args.max_episode_steps,
    )

    net = ActorCritic()

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=args.learning_rate,
    )

    obs = env.reset()

    total_steps = 0
    episode = 0
    episode_return = 0.0
    history = []

    while total_steps < args.steps:
        states = []
        actions = []
        old_log_probs = []
        values = []
        next_values = []
        rewards = []
        episode_ends = []

        rollout_steps = min(
            args.rollout_steps,
            args.steps - total_steps,
        )

        for _ in range(rollout_steps):
            state_tensor = torch.tensor(
                obs,
                dtype=torch.float32,
            )

            with torch.no_grad():
                mu, log_std, value = net(state_tensor)

                distribution = Normal(
                    mu,
                    log_std.exp(),
                )

                # Store the unsquashed action. The environment receives tanh.
                raw_action = distribution.sample()
                log_prob = distribution.log_prob(raw_action).sum()

                action = torch.tanh(raw_action)

            next_obs, reward, terminated, truncated, info = env.step(action.numpy())

            # Bootstrap from the actual next state.
            # A true terminal state has no bootstrap value.
            with torch.no_grad():
                if terminated:
                    next_value = 0.0
                else:
                    next_state_tensor = torch.tensor(
                        next_obs,
                        dtype=torch.float32,
                    )
                    next_value = float(net(next_state_tensor)[2].item())

            states.append(obs)
            actions.append(raw_action.numpy())
            old_log_probs.append(float(log_prob.item()))
            values.append(float(value.item()))
            next_values.append(next_value)
            rewards.append(float(reward))

            episode_end = bool(terminated or truncated)
            episode_ends.append(float(episode_end))

            obs = next_obs
            total_steps += 1
            episode_return += reward

            if episode_end:
                episode += 1

                history.append(
                    [
                        episode,
                        total_steps,
                        episode_return,
                        int(info["success"]),
                        int(info["collision"]),
                    ]
                )

                print(
                    f"episode={episode} step={total_steps} "
                    f"return={episode_return:.1f} "
                    f"success={info['success']} "
                    f"collision={info['collision']}"
                )

                obs = env.reset()
                episode_return = 0.0

        # Generalized Advantage Estimation.
        advantages = np.zeros(
            len(rewards),
            dtype=np.float32,
        )

        gae = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + args.gamma * next_values[t] - values[t]

            # Do not carry GAE across an episode reset.
            continuation = 1.0 - episode_ends[t]

            gae = delta + args.gamma * args.gae_lambda * continuation * gae

            advantages[t] = gae

        returns = advantages + np.asarray(values, dtype=np.float32)

        S = torch.tensor(
            np.asarray(states),
            dtype=torch.float32,
        )

        A = torch.tensor(
            np.asarray(actions),
            dtype=torch.float32,
        )

        OLD_LOGP = torch.tensor(
            old_log_probs,
            dtype=torch.float32,
        )

        ADV = torch.tensor(
            advantages,
            dtype=torch.float32,
        )

        RET = torch.tensor(
            returns,
            dtype=torch.float32,
        )

        ADV = (ADV - ADV.mean()) / (ADV.std(unbiased=False) + 1e-8)

        n = len(S)
        indices = np.arange(n)

        for _ in range(args.update_epochs):
            np.random.shuffle(indices)

            for start in range(0, n, args.minibatch_size):
                batch_indices = indices[start : start + args.minibatch_size]

                mu, log_std, value = net(S[batch_indices])

                distribution = Normal(
                    mu,
                    log_std.exp(),
                )

                new_log_prob = distribution.log_prob(A[batch_indices]).sum(dim=-1)

                ratio = torch.exp(new_log_prob - OLD_LOGP[batch_indices])

                surr1 = ratio * ADV[batch_indices]

                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - args.clip,
                        1.0 + args.clip,
                    )
                    * ADV[batch_indices]
                )

                policy_loss = -torch.minimum(
                    surr1,
                    surr2,
                ).mean()

                value_loss = (value - RET[batch_indices]).pow(2).mean()

                entropy = distribution.entropy().sum(dim=-1).mean()

                loss = (
                    policy_loss
                    + args.value_coef * value_loss
                    - args.entropy_coef * entropy
                )

                optimizer.zero_grad()
                loss.backward()

                nn.utils.clip_grad_norm_(
                    net.parameters(),
                    args.max_grad_norm,
                )

                optimizer.step()

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.suffix != ".npz":
        raise ValueError("Use an .npz output path")
    np.savez(
        output,
        **{
            name: value.detach().cpu().numpy()
            for name, value in net.state_dict().items()
        },
    )

    csv_path = output.with_suffix(".csv")

    np.savetxt(
        csv_path,
        np.asarray(history, dtype=float).reshape(-1, 5),
        delimiter=",",
        header="episode,step,return,success,collision",
        comments="",
    )

    print(f"Saved PPO actor-critic checkpoint: {output}")
    print(f"Saved episode metrics: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/ppo_robot.npz")

    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=10)

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.20)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    train(parser.parse_args())
