"""Global route solvers on the Studio footprint graph, plus local policies."""

from heapq import heappop, heappush
from math import dist, inf
from pathlib import Path
from random import Random

import numpy as np

from .sweep import rc, xy

SOLVERS = ("A*", "Theta*", "Dijkstra", "D* Lite", "RRT*")
LOCAL = {
    "classic": "Geometric",
    "dwa": "DWA",
    "ppo": "PPO",
    "ddqn": "DDQN",
    "sac": "SAC",
}


class SAC:
    def __init__(self, path=None):
        self.layers = []
        with np.load(
            path or Path(__file__).with_name("sac.npz"), allow_pickle=False
        ) as a:
            self.step = int(a["step"])
            for k, shape in zip([0, 2, 4], [(64, 29), (64, 64), (4, 64)]):
                w, b = a[f"{k}.weight"], a[f"{k}.bias"]
                if (
                    w.shape != shape
                    or b.shape != (shape[0],)
                    or not np.isfinite(w).all()
                    or not np.isfinite(b).all()
                ):
                    raise ValueError("Invalid SAC weights")
                self.layers.append((w, b))

    def __call__(self, x):
        for j, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if j != 2:
                x = np.maximum(x, 0)
        return np.tanh(x[:2])


def costs(grid, start):
    q = [(0.0, start)]
    best = {start: 0.0}
    while q:
        d, u = heappop(q)
        if d != best[u]:
            continue
        for cost, v in grid.edges[u]:
            if d + cost < best.get(v, inf):
                best[v] = d + cost
                heappush(q, (d + cost, v))
    return best


def blocked(grid, circles):
    return {
        tuple(c)
        for x, y, r in circles
        for c in grid.coords[
            np.square(grid.coords - rc((x, y))).sum(axis=1) < (r * 10 + 0.4) ** 2
        ]
    }


class Lite:
    """D* Lite reverse shortest paths. Repair inconsistent vertices on cost changes."""

    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal
        self.km = 0.0
        self.g = {}
        self.rhs = {goal: 0.0}
        self.closed = set()
        self.queue = []
        self.keys = {}
        self.push(goal)

    def key(self, u):
        k = min(self.g.get(u, inf), self.rhs.get(u, inf))
        return (k + 0.099999 * dist(self.start, u) + self.km, k)

    def push(self, u):
        self.keys[u] = self.key(u)
        heappush(self.queue, (self.keys[u], u))

    def successors(self, u):
        return [
            (c + self.g.get(v, inf), v)
            for c, v in self.grid.edges[u]
            if v not in self.closed
        ]

    def update(self, u):
        if u != self.goal:
            self.rhs[u] = (
                min(self.successors(u), default=(inf, None))[0]
                if u not in self.closed
                else inf
            )
        self.keys.pop(u, None)
        if self.g.get(u, inf) != self.rhs.get(u, inf):
            self.push(u)

    def solve(self, start, closed):
        self.km += 0.099999 * dist(start, self.start)
        self.start = start
        change = self.closed ^ closed
        self.closed = closed.copy()
        for u in change:
            self.update(u)
            for _, v in self.grid.edges[u]:
                self.update(v)
        while self.queue and (
            self.queue[0][0] < self.key(start)
            or self.rhs.get(start, inf) != self.g.get(start, inf)
        ):
            key, u = heappop(self.queue)
            if self.keys.get(u) != key:
                continue
            self.keys.pop(u)
            if key < self.key(u):
                self.push(u)
                continue
            if self.g.get(u, inf) > self.rhs.get(u, inf):
                self.g[u] = self.rhs[u]
            else:
                self.g[u] = inf
                self.update(u)
            for _, v in self.grid.edges[u]:
                self.update(v)
        if self.g.get(start, inf) == inf:
            return []
        path = [start]
        while path[-1] != self.goal:
            cost, v = min(self.successors(path[-1]), default=(inf, None))
            if cost == inf or v in path:
                return []
            path.append(v)
        return path


class Router:
    def __init__(self, grid, solver="A*", seed=17):
        if solver not in SOLVERS:
            raise ValueError(solver)
        self.grid = grid
        self.solver = solver
        self.seed = seed
        self.lite = None
        self.circles = []
        self.calls = 0
        self.fallbacks = 0

    def visible(self, a, b):
        for x, y, r in self.circles:
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            u = max(
                0,
                min(
                    1,
                    ((x - a[0]) * dx + (y - a[1]) * dy) / max(1e-10, dx * dx + dy * dy),
                ),
            )
            if dist((x, y), (a[0] + dx * u, a[1] + dy * u)) < r:
                return False
        return self.grid.line(a, b)

    def search(self, s, g, closed, kind):
        if kind == "D* Lite":
            if not self.lite or self.lite.goal != g:
                self.lite = Lite(self.grid, s, g)
            return self.lite.solve(s, closed)
        prev = {s: None}
        d = {s: 0.0}
        q = [(0.0, 0.0, s)]
        while q:
            _, cost, u = heappop(q)
            if cost > d[u]:
                continue
            if u == g:
                path = []
                while u is not None:
                    path.append(u)
                    u = prev[u]
                return path[::-1]
            for delta, v in self.grid.edges[u]:
                if v in closed:
                    continue
                p = u
                value = cost + delta
                if kind == "Theta*" and prev[u] is not None:
                    w = prev[u]
                    alt = d[w] + 0.1 * dist(w, v)
                    if alt < min(value, d.get(v, inf)) - 1e-7 and self.visible(
                        xy(w), xy(v)
                    ):
                        p = w
                        value = alt
                if value < d.get(v, inf) - 1e-9:
                    d[v] = value
                    prev[v] = p
                    heappush(
                        q,
                        (
                            value
                            + (0 if kind == "Dijkstra" else 0.099999 * dist(v, g)),
                            value,
                            v,
                        ),
                    )
        return []

    def rrt(self, s, g, closed):
        rng = Random(self.seed + int(g[0]) * 121 + int(g[1]))
        vertices = [s]
        parent = {s: None}
        cost = {s: 0.0}
        samples = self.grid.coords
        for k in range(230):
            target = g if k % 6 == 0 else tuple(samples[rng.randrange(len(samples))])
            if target in cost:
                continue
            u = min(vertices, key=lambda p: dist(p, target))
            lam = min(1, 11 / max(1, dist(u, target)))
            v = tuple(round(x + (y - x) * lam) for x, y in zip(u, target))
            if v in cost or v not in self.grid.edges or v in closed:
                continue
            near = [p for p in vertices if dist(p, v) <= 14]
            options = sorted((cost[p] + dist(p, v), p) for p in near)
            choice = next(
                ((c, p) for c, p in options if self.visible(xy(p), xy(v))), None
            )
            if not choice:
                continue
            vertices.append(v)
            cost[v], parent[v] = choice
            for p in near:
                value = cost[v] + dist(p, v)
                if value + 1e-6 < cost[p] and self.visible(xy(p), xy(v)):
                    diff = cost[p] - value
                    parent[p] = v
                    todo = [p]
                    while todo:
                        w = todo.pop()
                        cost[w] -= diff
                        todo.extend(z for z in vertices if parent[z] == w)
        options = sorted((cost[p] + dist(p, g), p) for p in vertices if dist(p, g) < 26)
        u = next((p for _, p in options if self.visible(xy(p), xy(g))), None)
        if u is None:
            return []
        result = [] if u == g else [g]
        while u is not None:
            result.append(u)
            u = parent[u]
        return result[::-1]

    def route(self, a, b):
        self.calls += 1
        if self.visible(a, b):
            return [b]
        s = self.grid.nearest(a)
        g = self.grid.nearest(b)
        closed = blocked(self.grid, self.circles)
        closed.discard(s)
        if g in closed:
            return []
        if self.solver == "RRT*":
            path = self.rrt(s, g, closed)
            if not path:
                self.fallbacks += 1
                path = self.search(s, g, closed, "A*")
        else:
            path = self.search(s, g, closed, self.solver)
        if not path:
            return []
        points = [a, *[xy(p) for p in path[1:-1]], b]
        out = []
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self.visible(points[i], points[j]):
                j -= 1
            out.append(points[j])
            i = j
        return out


def window_control(vel, v, w, error, scan, angles):
    """Choose a feasible velocity from a dynamic window by forward rollout."""
    vs = np.linspace(max(0, vel[0] - 0.14), min(0.4, max(0.06, vel[0] + 0.14)), 4)
    ws = np.linspace(max(-1.4, vel[1] - 0.62), min(1.4, vel[1] + 0.62), 7)
    speed, turn = np.meshgrid(vs, ws)
    tau = np.array([0.22, 0.44, 0.66])
    yaw = turn.ravel()[:, None] * tau
    radius = speed.ravel()[:, None] * tau * np.sinc(yaw / (2 * np.pi))
    x = radius * np.cos(yaw / 2)
    y = radius * np.sin(yaw / 2)
    near = scan < 1
    score = (
        (speed.ravel() - v) ** 2 * 6
        + 0.18 * (turn.ravel() - w) ** 2
        + 0.45 * (error - yaw[:, -1]) ** 2
    )
    if near.any():
        ox = scan[near] * np.cos(angles[near])
        oy = scan[near] * np.sin(angles[near])
        gap = np.sqrt(
            ((x[:, :, None] - ox) ** 2 + (y[:, :, None] - oy) ** 2).min(axis=(1, 2))
        )
        score += np.maximum(0.34 - gap, 0) * 3 + 100 * (gap < 0.255)
        if score.min() > 80:
            return 0.0, w
    i = score.argmin()
    return float(speed.ravel()[i]), float(turn.ravel()[i])
