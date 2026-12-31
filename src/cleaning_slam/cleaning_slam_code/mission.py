"""Task sequencing, clearance-aware A* and locally checked policy commands."""

import math
from heapq import heappop, heappush

import numpy as np

from .facility import DOCK, JOBS, layout
from .policy import Policy


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Plan:
    """10 cm lattice. Prevent corner cutting; test shortcuts along the entire edge."""

    res = 0.10

    def __init__(self, path):
        self.boxes = np.asarray(list(layout(path)))
        y, x = np.mgrid[-50:51, -60:61]
        self.gaps = self.clearance(x * self.res, y * self.res)

    def clearance(self, x, y):
        return np.minimum.reduce(
            [
                np.hypot(np.maximum(abs(x - a) - w, 0), np.maximum(abs(y - b) - h, 0))
                for a, b, w, h in self.boxes
            ]
        )

    def cell(self, pos):
        return round(pos[1] / self.res) + 50, round(pos[0] / self.res) + 60

    def xy(self, rc):
        return np.array([(rc[1] - 60) * self.res, (rc[0] - 50) * self.res])

    def visible(self, a, b):
        points = np.linspace(a, b, 1 + max(1, math.ceil(math.dist(a, b) / 0.04)))
        return self.clearance(points[:, 0], points[:, 1]).min() > 0.302

    def route(self, start, goal):
        start, goal = np.array(start), np.array(goal)
        if not all(
            self.clearance(*p) > 0.31 and abs(p[0]) < 6 and abs(p[1]) < 5
            for p in (start, goal)
        ):
            return []
        s, g = self.cell(start), self.cell(goal)
        cost = {s: 0.0}
        prev = {s: None}
        todo = [(0, 0, s)]
        while todo:
            _, score, p = heappop(todo)
            if score > cost[p]:
                continue
            if p == g:
                pts = [goal]
                while prev[p] is not None:
                    p = prev[p]
                    if p != s:
                        pts.append(self.xy(p))
                pts.append(start)
                pts.reverse()
                route = []
                i = 0
                while i < len(pts) - 1:
                    j = len(pts) - 1
                    while j > i and not self.visible(pts[i], pts[j]):
                        j -= 1
                    if j == i:
                        return []
                    route.append(pts[j])
                    i = j
                return route
            r, c = p
            for dr, dc in (
                (0, 1),
                (1, 0),
                (0, -1),
                (-1, 0),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ):
                q = r + dr, c + dc
                gap = self.gaps[q]
                if min(gap, self.gaps[r + dr, c], self.gaps[r, c + dc]) < 0.32:
                    continue
                value = score + math.hypot(dr, dc) * (1 + 2 * max(0, 0.5 - gap))
                if value < cost.get(q, math.inf):
                    cost[q] = value
                    prev[q] = p
                    heappush(todo, (value + math.dist(q, g), value, q))
        return []


def observation(scan, angles, heading, distance, v, w):
    samples = np.arange(24) * (math.pi / 12) - math.pi
    indices = np.cos(samples[:, None] - angles).argmax(axis=1)
    return np.array(
        [
            *np.clip(scan[indices] / 5, 0, 1),
            min(distance / 8, 1),
            math.sin(heading),
            math.cos(heading),
            np.clip(v / 0.30, -1, 1),
            np.clip(w, -1, 1),
        ],
        np.float32,
    )


class Mission:
    """One decision loop for Gazebo and MuJoCo. World position in metres."""

    def __init__(self, package, controller="ppo", jobs=JOBS):
        self.plan = Plan(package / "worlds/cleaning_room.sdf")
        self.jobs = list(jobs) + [DOCK]
        self.mode = controller
        self.net = (
            Policy(controller, package / "models" / f"{controller}_robot.npz")
            if controller != "classic"
            else None
        )
        self.route = []
        self.index = 0
        self.dwell = 0
        self.state = "READY"
        self.guards = 0
        self.decisions = 0
        self.learned = 0
        self.last_pos = None
        self.length = 0.0
        self.trail = []
        self.raw = (0.0, 0.0)
        self.closest = 8.0
        self.wait = 0

    @property
    def done(self):
        return self.state in ("DOCKED", "NO ROUTE", "BLOCKED", "TIME LIMIT", "CONTACT")

    @property
    def target(self):
        return self.jobs[min(self.index, len(self.jobs) - 1)]

    def command(self, pose, v, w, scan, angles, dt=0.1):
        if self.done:
            return 0.0, 0.0
        if (
            len(scan) < 24
            or len(scan) != len(angles)
            or not np.isfinite([*pose, v, w, *angles]).all()
            or np.isnan(scan).any()
            or min(scan) < 0
        ):
            self.state = "SENSOR HOLD"
            return 0.0, 0.0
        scan = np.minimum(scan, 8)
        self.closest = float(scan.min())
        x, y, yaw = pose
        p = np.array([x, y])
        if self.last_pos is not None:
            self.length += math.dist(p, self.last_pos)
        self.last_pos = p
        if not self.trail or math.dist(p, self.trail[-1]) > 0.1:
            self.trail.append(p)
        dock = self.index == len(self.jobs) - 1
        if math.dist(p, self.target) < 0.12:
            self.state = "DOCKING" if dock else "CLEANING"
            self.dwell += dt
            if self.dwell >= 1.5:
                self.dwell = 0
                if dock:
                    self.state = "DOCKED"
                else:
                    self.index += 1
                    self.route = []
                    self.state = "NEXT TARGET"
            return 0.0, 0.0
        self.dwell = 0
        if not self.route:
            self.route = self.plan.route(p, self.target)
            if not self.route:
                self.state = "NO ROUTE"
                return 0.0, 0.0
        while len(self.route) > 1 and math.dist(self.route[0], p) < 0.095:
            self.route.pop(0)
        dx, dy = self.route[0] - p
        distance = math.hypot(dx, dy)
        heading = wrap(math.atan2(dy, dx) - yaw)
        self.state = "RETURN" if dock else "TRANSIT"
        # Regulate heading near a turn. Use the trained policy to adjust the
        # tracking command inside a bounded speed and steering envelope.
        speed = min(0.30, 1.5 * distance) * max(0, 1 - abs(heading) / 0.62)
        turn = max(-1.0, min(1.0, 2.35 * heading))
        if self.net is not None:
            act = self.net(observation(scan, angles, heading, distance, v, w))
            self.raw = (float(0.30 * act[0]), float(act[1]))
            self.decisions += 1
            if abs(heading) < 0.45 and distance > 0.24:
                speed = min(0.30, max(0.05, speed * 0.72 + self.raw[0] * 0.28))
                turn = 0.78 * turn + 0.22 * self.raw[1]
                self.learned += 1
        # A short horizon of constant-curvature samples guards both the
        # mapped clearance and unmodelled obstacles seen by the LiDAR.
        if speed > 0:
            times = np.array([0.1, 0.25, 0.4, 0.55])
            a = turn * times
            length = speed * times * np.sinc(a / (2 * math.pi))
            fx = length * np.cos(a / 2)
            fy = length * np.sin(a / 2)
            cloud = scan * np.exp(1j * angles)
            margin = np.abs(cloud[:, None] - (fx + 1j * fy)).min()
            pred = (fx + 1j * fy) * np.exp(1j * yaw)
            mapped = self.plan.clearance(x + pred.real, y + pred.imag).min()
            if margin < 0.256 or mapped < 0.259:
                speed = 0.0
                turn = float(np.clip(2.5 * heading, -1, 1))
                self.state = "YIELD"
                self.guards += 1
                self.wait += dt
                if self.wait >= 9:
                    self.state = "BLOCKED"
                    return 0.0, 0.0
            else:
                self.wait = 0
        return float(speed), float(turn)
