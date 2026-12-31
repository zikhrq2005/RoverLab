"""CPU Soft Actor-Critic on a randomized version of the original local goal task."""

import argparse
import csv
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/cleaning_slam"))
from cleaning_slam_code.room import OBSTACLES, RoomEnv

torch.set_num_threads(1)


def net(n, m):
    return nn.Sequential(
        nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, m)
    )


def sample(actor, x):
    mu, log = actor(x).chunk(2, -1)
    log = log.clamp(-5, 1)
    z = torch.randn_like(mu)
    a = (mu + log.exp() * z).tanh()
    logp = (
        -0.5 * (z.square() + math.log(2 * math.pi))
        - log
        - torch.log(1 - a.square() + 1e-6)
    ).sum(-1, keepdim=True)
    return a, logp


def episode(env, stage):
    env.reset()
    r = env.rng
    env.obstacles = OBSTACLES.copy()
    env.obstacles[:, :2] += r.uniform(-0.19, 0.19, (4, 2))
    env.obstacles[:, 2] *= r.uniform(0.8, 1.1, 4)
    if stage == 1:
        env.obstacles = env.obstacles[:1]
    env.x, env.y = env._sample_free_point()
    for _ in range(400):
        direction = r.uniform(-np.pi, np.pi)
        dist = r.uniform(0.65, [2, 3.7, 6.5][stage - 1])
        g = np.array(
            [env.x + dist * math.cos(direction), env.y + dist * math.sin(direction)]
        )
        if max(abs(g)) < 4.1 and all(
            math.dist(g, (x, y)) > radius + 0.45 for x, y, radius in env.obstacles
        ):
            break
    else:
        g = np.array(env._sample_free_point())
    env.goal = g
    env.prev_dist = env.dist()
    env.yaw = direction + r.uniform(-1, 1) * [0.5, 1.8, np.pi][stage - 1]
    env.gain = r.uniform(0.88, 1.10, 2)
    return env.observation()


def advance(env, a, stage):
    old = env.prev_dist
    y, r, term, timeout, info = env.step(a * env.gain)
    # Progress, alignment and approach clearance supplement the original sparse bonuses.
    r += 5 * (old - env.prev_dist) + 0.045 * (float(y[26]) - 1) - 0.02 * abs(a[1])
    y[:24] = np.clip(y[:24] + env.rng.normal(0, 0.002 * stage, 24), 0, 1)
    return y, r, term, timeout, info


def evaluate(actor, seed, n=16):
    e = RoomEnv(seed, max_steps=125)
    hits = crashes = 0
    with torch.no_grad():
        for _ in range(n):
            x = episode(e, 3)
            while True:
                a = actor(torch.from_numpy(x))[:2].tanh().numpy()
                x, _, done, end, info = advance(e, a, 3)
                if done or end:
                    break
            hits += info["success"]
            crashes += info["collision"]
    return hits, crashes


def train(args):
    torch.manual_seed(args.seed)
    path = args.out
    path.mkdir(parents=True, exist_ok=True)
    actor = net(29, 4)
    critics = nn.ModuleList([net(31, 1) for _ in range(2)])
    targets = deepcopy(critics)
    opt_p = torch.optim.Adam(actor.parameters(), lr=0.0005)
    opt_q = torch.optim.Adam(critics.parameters(), lr=0.0007)
    replay = torch.zeros(50000, 62)
    env = RoomEnv(args.seed, max_steps=120)
    start = 0
    best = -1e6
    if args.resume:
        state = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        for k, obj in zip(
            ["actor", "critics", "targets", "opt_p", "opt_q"],
            [actor, critics, targets, opt_p, opt_q],
        ):
            obj.load_state_dict(state[k])
        replay = state["replay"]
        start = state["step"]
        best = state["best"]
        torch.set_rng_state(state["rng"])
        env.rng.bit_generator.state = state["environment_rng"]
    if args.steps <= start:
        raise ValueError("Target step must exceed current checkpoint")
    log = path / "training.csv"
    if not args.resume:
        log.write_text(
            "step,stage,episodes,mean_return,success,collision,actor_loss,critic_loss,eval_goals,eval_collisions\n"
        )
    scores = []
    hits = []
    collisions = []
    new = True
    alpha = 0.10
    for i in range(start, args.steps):
        if new:
            stage = 1 + (i >= args.steps * 0.22) + (i >= args.steps * 0.55)
            x = episode(env, stage)
            ret = 0.0
            new = False
        with torch.no_grad():
            action = (
                2 * torch.rand(2) - 1
                if i < 700
                else sample(actor, torch.from_numpy(x))[0]
            )
        y, r, term, end, info = advance(env, action.numpy(), stage)
        replay[i % len(replay)] = torch.as_tensor(
            np.concatenate((x, action.numpy(), [r, term], y)), dtype=torch.float32
        )
        x = y
        ret += r
        if term or end:
            scores.append(ret)
            hits.append(int(info["success"]))
            collisions.append(int(info["collision"]))
            new = True
        if i >= 512:
            bx, ba, br, bt, by = replay[
                torch.randint(min(i + 1, len(replay)), (96,))
            ].split([29, 2, 1, 1, 29], dim=1)
            with torch.no_grad():
                act, lp = sample(actor, by)
                pair = torch.cat((by, act), 1)
                target = br + 0.985 * (1 - bt) * (
                    torch.minimum(targets[0](pair), targets[1](pair)) - alpha * lp
                )
            pair = torch.cat((bx, ba), 1)
            qloss = sum((q(pair) - target).square().mean() for q in critics)
            opt_q.zero_grad()
            qloss.backward()
            opt_q.step()
            act, lp = sample(actor, bx)
            pair = torch.cat((bx, act), 1)
            ploss = (
                alpha * lp - torch.minimum(critics[0](pair), critics[1](pair))
            ).mean()
            opt_p.zero_grad()
            ploss.backward()
            opt_p.step()
            with torch.no_grad():
                for tq, q in zip(targets.parameters(), critics.parameters()):
                    tq.lerp_(q, 0.009)
        if (i + 1) % 2000 == 0 or i + 1 == args.steps:
            wins, crash = evaluate(actor, 194)
            row = [
                i + 1,
                stage,
                len(scores),
                *[
                    round(float(np.mean(v)), 4) if v else 0
                    for v in (scores, hits, collisions)
                ],
                round(ploss.item(), 4),
                round(qloss.item(), 4),
                wins,
                crash,
            ]
            print(row, flush=True)
            with log.open("a", newline="") as f:
                csv.writer(f).writerow(row)
            if wins * 10 - crash >= best:
                best = wins * 10 - crash
                np.savez_compressed(
                    path / "sac.npz",
                    **{k: v.detach().numpy() for k, v in actor.state_dict().items()},
                    step=i + 1,
                )
            checkpoint = {
                k: v.state_dict()
                for k, v in zip(
                    ["actor", "critics", "targets", "opt_p", "opt_q"],
                    [actor, critics, targets, opt_p, opt_q],
                )
            }
            torch.save(
                dict(
                    checkpoint,
                    step=i + 1,
                    best=best,
                    replay=replay,
                    rng=torch.get_rng_state(),
                    environment_rng=env.rng.bit_generator.state,
                ),
                path / "writing.pt",
            )
            (path / "writing.pt").replace(path / "latest.pt")
            scores = []
            hits = []
            collisions = []
            new = True
    actor.load_state_dict(
        {
            k: torch.from_numpy(v)
            for k, v in np.load(path / "sac.npz").items()
            if k != "step"
        }
    )
    print("Holdout (goals, collisions) / 40", evaluate(actor, 941, 40), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/sac"))
    args = p.parse_args()
    if args.steps < 1000:
        p.error("Use at least 1000 steps")
    train(args)
