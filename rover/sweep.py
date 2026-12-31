"""Coverage, robot footprint, shortest paths, battery and service decisions."""

import math
from collections import deque
from heapq import heappop, heappush

import numpy as np
from cleaning_slam_code.desktop import PACKAGE
from cleaning_slam_code.facility import DOCK, START
from cleaning_slam_code.mission import observation, wrap
from cleaning_slam_code.policy import Policy

from .worlds import corridors

ROWS, COLS = 101, 121
Y, X = np.mgrid[-50:51, -60:61] * 0.1


def xy(cell):
    r, c = cell
    return ((c - 60) * 0.1, (r - 50) * 0.1)


def rc(p):
    return (round(float(p[1]) * 10) + 50, round(float(p[0]) * 10) + 60)


class Grid:
    def __init__(self, scene, items):
        self.boxes = np.array(
            [(-5.25, -3.9, 0.275, 0.375), *corridors(scene), *[it.box for it in items]]
        )
        self.gap = np.minimum(5.90 - np.abs(X), 4.9 - np.abs(Y))
        for x, y, w, h in self.boxes:
            self.gap = np.minimum(
                self.gap,
                np.hypot(np.maximum(abs(X - x) - w, 0), np.maximum(abs(Y - y) - h, 0)),
            )
        self.valid = self.gap >= 0.3599
        self.home = rc(DOCK)
        if not self.valid[self.home] or not self.valid[rc(START)]:
            raise ValueError("Leave space around the dock and start")
        # Static connectivity and route home. Diagonal edges cannot cross blocked corners.
        self.safe = np.zeros_like(self.valid)
        self.homecost = {self.home: 0.0}
        self.parents = {}
        self.edges = {}
        todo = [(0.0, self.home)]
        while todo:
            d, u = heappop(todo)
            if self.safe[u]:
                continue
            self.safe[u] = True
            r, c = u
            options = []
            for a, b in (
                (1, 0),
                (-1, 0),
                (0, -1),
                (0, 1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ):
                v = (r + a, c + b)
                if not (
                    self.valid[v] and self.valid[r + a, c] and self.valid[r, c + b]
                ):
                    continue
                cost = 0.141421356 if a * b else 0.10
                options.append((cost, v))
                if d + cost < self.homecost.get(v, 1e9):
                    self.homecost[v] = d + cost
                    self.parents[v] = u
                    heappush(todo, (d + cost, v))
            self.edges[u] = options
        if not self.safe[rc(START)]:
            raise ValueError("The robot cannot reach the dock")
        self.count = int(self.safe.sum())
        self.coords = np.argwhere(self.safe)
        self.heat = np.zeros_like(X, dtype=np.uint16)
        self.cleaned = 0

    def nearest(self, p):
        u = rc(p)
        if u in self.edges:
            return u
        return tuple(self.coords[np.square(self.coords - u).sum(axis=1).argmin()])

    def accessible(self, p):
        return (
            np.isfinite(p).all()
            and abs(p[0]) < 6
            and abs(p[1]) < 5
            and rc(p) in self.edges
        )

    def clear(self, p):
        x, y = p
        bx, by, w, h = self.boxes.T
        return min(
            5.90 - abs(x),
            4.90 - abs(y),
            np.hypot(
                np.maximum(abs(x - bx) - w, 0), np.maximum(abs(y - by) - h, 0)
            ).min(),
        )

    def line(self, a, b):
        # Clip segment against rectangles expanded by the tracking margin.
        x, y, w, h = self.boxes.T
        enter = np.zeros(len(x))
        leave = np.ones(len(x))
        for i, pos, r in ((0, x, w), (1, y, h)):
            d = b[i] - a[i]
            if abs(d) < 1e-8:
                enter[abs(a[i] - pos) > r + 0.305] = 2.0
            else:
                t = (pos - a[i]) / d
                delta = (r + 0.305) / abs(d)
                enter = np.maximum(enter, t - delta)
                leave = np.minimum(leave, t + delta)
        return not np.any(enter <= leave)

    def path(self, a, b):
        s = self.nearest(a)
        g = self.nearest(b)
        if self.line(a, b):
            return [b]
        prev = {s: None}
        dist = {s: 0.0}
        open_ = [(0.0, 0.0, s)]
        while open_:
            _, value, u = heappop(open_)
            if value > dist[u]:
                continue
            if u == g:
                break
            for cost, v in self.edges[u]:
                d = value + cost
                if d < dist.get(v, 1e9):
                    dist[v] = d
                    prev[v] = u
                    heappush(open_, (d + 0.1 * math.dist(v, g), d, v))
        points = [b]
        p = g
        while p != s:
            p = prev[p]
            if p != s:
                points.append(xy(p))
        points.append(a)
        points.reverse()
        k = 0
        result = []
        while k < len(points) - 1:
            j = len(points) - 1
            while j > k + 1 and not self.line(points[k], points[j]):
                j -= 1
            result.append(points[j])
            k = j
        return result

    def lanes(self):
        """Alternate horizontal sweeps at 40 cm spacing."""
        result = []
        for i, r in enumerate(range(6, 96, 4)):
            free = np.flatnonzero(self.safe[r])
            segments = np.split(free, np.flatnonzero(np.diff(free) > 1) + 1)
            targets = []
            for segment in segments:
                if len(segment) > 0:
                    targets.append(xy((r, segment[0])))
                if len(segment) > 1:
                    targets.append(xy((r, segment[-1])))
            result.extend(targets[::-1] if i % 2 else targets)
        return result

    def missed(self, p):
        points = np.argwhere(self.safe & (self.heat == 0))
        if len(points):
            return xy(points[np.square(points - rc(p)).sum(axis=1).argmin()])

    def brush(self, p):
        r, c = rc(p)
        sl = np.s_[max(0, r - 3) : r + 4, max(0, c - 3) : c + 4]
        mask = self.safe[sl] & ((X[sl] - p[0]) ** 2 + (Y[sl] - p[1]) ** 2 <= 0.24**2)
        extra = int(np.sum(mask & (self.heat[sl] == 0)))
        self.heat[sl][mask] += 1
        self.cleaned += extra
        return extra


class Autopilot:
    def __init__(self, grid, mode="ppo", speed=0.32, capacity=100, bin_size=100):
        self.grid = grid
        self.dock = DOCK
        self.mode = mode
        self.speed = speed
        self.capacity = capacity
        self.bin_size = bin_size
        self.switch(mode)
        self.reset()

    def switch(self, mode):
        self.net = (
            Policy(mode, PACKAGE / "models" / f"{mode}_robot.npz")
            if mode != "classic"
            else None
        )
        self.mode = mode

    def reset(self):
        self.jobs = deque(self.grid.lanes())
        self.route = []
        self.goal = None
        self.battery = 100.0
        self.bin = 0.0
        self.stops = 0
        self.docked_for = 0.0
        self.path = 0.0
        self.turns = 0.0
        self.learned = 0
        self.trail = []
        self.state = "READY"
        self.manual = False
        self.service = ""
        self.spot = None
        self.raw = (0.0, 0.0)
        self.brushing = False
        self.wait = 0

    @property
    def done(self):
        return self.state in ("COMPLETE", "CONTACT", "STOPPED", "EMPTY")

    def point(self, target):
        if not self.grid.accessible(target):
            raise ValueError("Choose reachable floor outside the crossing lane")
        self.spot = xy(rc(target))
        self.route = []
        self.manual = False

    def request(self, why):
        self.service = why
        self.route = []
        self.manual = False
        self.goal = self.dock

    def target(self, p):
        if self.service:
            return self.dock
        if self.spot is not None:
            return self.spot
        if self.jobs:
            return self.jobs[0]
        goal = self.grid.missed(p)
        if goal is not None:
            return goal
        self.request("Finish")
        return self.dock

    def budget(self, p):
        # Distance from the precomputed shortest-path tree plus a turn allowance.
        d = self.grid.homecost[self.grid.nearest(p)]
        return (12.0 + 1.2 * d) * 100 / self.capacity

    def spend(self, p, q, dt, removed):
        length = math.dist(p[:2], q[:2])
        angle = abs(wrap(p[2] - q[2]))
        self.path += length
        self.turns += angle
        if not self.trail or math.dist(q[:2], self.trail[-1]) > 0.09:
            self.trail.append(tuple(q[:2]))
        if self.state in ("CHARGING", "COMPLETE", "RESUME"):
            return
        self.battery = max(
            0,
            self.battery
            - (dt * (0.022 + 0.028 * self.brushing) + 0.61 * length + 0.072 * angle)
            * 100
            / self.capacity,
        )
        if self.brushing:
            new = self.grid.brush(q[:2])
            self.bin = min(
                100, self.bin + (0.019 * new + 3 * removed) * 100 / self.bin_size
            )

    def finished(self):
        return self.grid.cleaned == self.grid.count

    def navigate(self, p):
        return self.grid.path(p, self.goal)

    def drive(self, pose, vel, scan, angles, keys, dt=0.1):
        p = pose[:2]
        self.raw = (0.0, 0.0)
        self.brushing = False
        if self.done:
            return 0.0, 0.0
        if self.battery <= 0:
            self.state = "EMPTY"
            return 0.0, 0.0
        if not self.service:
            if self.battery <= self.budget(p):
                self.request("Battery")
            elif self.bin >= 99.9:
                self.request("Bin full")
            elif self.finished() and not self.manual and self.spot is None:
                self.request("Finish")
        if self.service and math.dist(p, self.dock) < 0.066:
            self.state = "CHARGING"
            self.docked_for += dt
            self.battery = min(100.0, self.battery + dt * 5)
            self.bin = max(0.0, self.bin - dt * 40)
            if self.docked_for > 2.5 and self.battery >= 100 and self.bin == 0:
                self.stops += 1
                self.docked_for = 0.0
                self.route = []
                self.state = "COMPLETE" if self.service == "Finish" else "RESUME"
                self.service = ""
            return 0.0, 0.0
        self.brushing = not self.service
        if self.manual:
            self.state = "MANUAL"
            v = self.speed * (int("w" in keys) - int("s" in keys))
            w = 1.25 * (int("a" in keys) - int("d" in keys))
            return self.guard(v, w, pose, scan, angles)
        if not self.route:
            self.goal = self.target(p)
            self.route = self.navigate(p)
            if not self.route:
                self.state = "YIELD"
                return 0.0, 0.0
        while self.route and math.dist(p, self.route[0]) < (
            0.048 if len(self.route) > 1 else 0.061
        ):
            self.route.pop(0)
        if not self.route:
            if not self.service:
                if self.spot is not None:
                    self.spot = None
                elif self.jobs:
                    self.jobs.popleft()
            return 0.0, 0.0
        self.state = (
            "RETURN"
            if self.service
            else "TARGET"
            if self.spot is not None
            else "SWEEP"
            if self.jobs
            else "TOUCH UP"
        )
        q = self.route[0]
        dist = math.dist(p, q)
        a = wrap(math.atan2(q[1] - p[1], q[0] - p[0]) - pose[2])
        v = min(self.speed, 2.1 * dist) * max(0, 1 - abs(a) / 0.58)
        w = float(np.clip(3.6 * a, -1.4, 1.4))
        if self.net and abs(a) < 0.35 and dist > 0.22:
            act = self.net(observation(scan, angles, a, dist, *vel))
            self.raw = float(act[0] * 0.3), float(act[1])
            self.learned += 1
            v = min(self.speed, max(0.045, 0.78 * v + 0.22 * self.raw[0]))
            w = 0.85 * w + 0.15 * self.raw[1]
        if self.mode == "dwa" and dist > 0.19 and abs(a) < 0.45:
            from .planning import window_control

            v, w = window_control(vel, v, w, a, scan, angles)
        return self.guard(v, w, pose, scan, angles)

    def guard(self, v, w, pose, scan, angles):
        if abs(v) < 0.001:
            return 0.0, w
        direction = 1 if v > 0 else -1
        if self.manual:
            # Do not allow a manual detour to strand the robot beyond a reserved lane.
            x, y, theta = pose
            if not self.grid.accessible(
                (x + 0.3 * v * math.cos(theta), y + 0.3 * v * math.sin(theta))
            ):
                return 0.0, w
        front = scan[direction * np.cos(angles) > 0.88]
        if front.size and front.min() < 0.265 + abs(v) * 0.19:
            self.state = "YIELD"
            self.wait += 1
            if self.wait > 120 and not self.manual:
                self.state = "STOPPED"
            return 0.0, 0.0 if not self.manual else w
        self.wait = 0
        return v, w
