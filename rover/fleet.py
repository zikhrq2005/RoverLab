"""Coordinated cleaning in one MuJoCo world. All units share a clock and a brush map."""

import math
from collections import deque

import mujoco as mj
import numpy as np

from .localization import Survey
from .planning import LOCAL, SAC, Router, costs
from .sim import StudioSim, detect
from .sweep import DOCK, Autopilot, X, rc, xy


def assignment(zone, start):
    """Order alternating sweeps by nearest unserved segment, considering both ends."""
    strips = []
    for r in range(6, 96, 4):
        cells = np.flatnonzero(zone[r])
        for seq in np.split(cells, np.flatnonzero(np.diff(cells) > 1) + 1):
            if len(seq):
                strips.append([xy((r, seq[0])), xy((r, seq[-1]))])
    p = start
    order = []
    while strips:
        _, j, k = min(
            (math.dist(p, q), i, k)
            for i, pair in enumerate(strips)
            for k, q in enumerate(pair)
        )
        pair = strips.pop(j)[:: 1 if k == 0 else -1]
        order.extend(pair if pair[0] != pair[1] else pair[:1])
        p = pair[-1]
    return deque(order)


class Unit(Autopilot):
    def __init__(self, g, index, dock, mode, speed, capacity, bin_size, solver, seed):
        super().__init__(g, mode, speed, capacity, bin_size)
        self.index = index
        self.prefix = "b_" if index else ""
        self.dock = dock
        self.homecost = g.homecost if not index else costs(g, rc(dock))
        self.router = Router(g, solver, seed)
        self.offline = False
        self.wash = 0
        self.history = []
        self.estimate = None
        self.previous = None
        self.visits = []
        self.frame = None
        self.mask = None
        self.last_eye = None
        self.seen = 0
        self.boost = 0.0
        self.angle = 0.0
        self.delays = 0
        self.replans = 0
        self.cooldown = 0
        self.scouting = False

    def switch(self, mode):
        if mode not in LOCAL:
            raise ValueError("Unknown local policy")
        if mode == "sac":
            self.net = SAC()
            self.mode = mode
        elif mode == "dwa":
            self.net = None
            self.mode = mode
        else:
            super().switch(mode)

    def budget(self, p):
        return (12 + 1.2 * self.homecost[self.grid.nearest(p)]) * 100 / self.capacity

    def finished(self):
        return self.grid.cleaned == self.grid.count or (
            not self.jobs and not np.any(self.zone & (self.grid.heat == 0))
        )

    def target(self, p):
        if self.service:
            return self.dock
        if self.spot is not None:
            return self.spot
        while (
            self.jobs
            and self.grid.heat[rc(self.jobs[0])] > 0
            and len(self.jobs) % 2 == 0
            and self.grid.heat[rc(self.jobs[1])] > 0
        ):
            # Only skip a segment if the cells between its endpoints have been covered.
            r, x = rc(self.jobs[0])
            q, y = rc(self.jobs[1])
            if r != q or not self.grid.heat[r, min(x, y) : max(x, y) + 1].all():
                break
            self.jobs.popleft()
            self.jobs.popleft()
        if self.jobs:
            return self.jobs[0]
        missed = np.argwhere(self.zone & (self.grid.heat == 0))
        if len(missed):
            return xy(missed[np.square(missed - rc(p)).sum(axis=1).argmin()])
        self.request("Finish")
        return self.dock

    def navigate(self, p):
        return self.router.route(p, self.goal)


class Fleet(StudioSim):
    def __init__(
        self,
        scene="Home",
        seed=17,
        items=None,
        mode="sac",
        moving=True,
        speed=0.32,
        capacity=100,
        bin_size=100,
        light="Day",
        vision=True,
        robots=2,
        planner="A*",
        noise=False,
        explore=False,
        fog=False,
    ):
        if robots not in (1, 2):
            raise ValueError("Choose 1 or 2 robots")
        super().__init__(
            scene,
            seed,
            items,
            "classic",
            moving,
            speed,
            capacity,
            bin_size,
            light,
            vision,
            robots == 2,
        )
        self.noise = noise
        self.explore = explore
        self.fog = fog
        self.planner = planner
        self.robots = robots
        self.rng = np.random.default_rng(seed + 42)
        self.units = [
            Unit(self.grid, i, dock, mode, speed, capacity, bin_size, planner, seed)
            for i, dock in enumerate([DOCK, self.second][:robots])
        ]
        self.survey = Survey(self.mapper)
        self.hazard = None
        self.expires = 0.0
        self.reassigned = 0
        self.min_sep = 99.0
        self.lock = None
        self.tick = 0
        for a in self.units:
            a.body = self.m.body(a.prefix + "base_link").id
            a.site = self.m.site(a.prefix + "lidar").id
            a.spin = [(self.m.body(a.prefix + f"brush{j}").id, j) for j in (-1, 1)]
            a.charges = [self.m.geom(a.prefix + f"charge{j}").id for j in range(5)]
        n = len(self.angles)
        self._ray_dirs = np.zeros((n, 3))
        self._ray_ranges = np.empty(n)
        self._ray_ids = np.empty(n, np.int32)
        self._ray_groups = np.array([0, 0, 0, 1, 0, 0], np.uint8)
        self.sensors()
        self.allocate()
        self.focus(0)

    def config(self):
        return dict(
            super().config(),
            robots=self.robots,
            planner=self.planner,
            noise=self.noise,
            explore=self.explore,
            fog=self.fog,
        )

    @property
    def done(self):
        return all(a.done for a in self.units) or any(
            a.done and a.state != "COMPLETE" for a in self.units
        )

    def focus(self, i):
        self.pilot = self.units[i]
        self.sync()

    def sync(self):
        a = self.pilot
        for key in (
            "pose",
            "vel",
            "scan",
            "frame",
            "mask",
            "seen",
            "boost",
            "history",
            "angle",
        ):
            setattr(self, key, getattr(a, key))

    def allocate(self):
        active = [a for a in self.units if not a.offline]
        zones = np.zeros_like(X)
        if len(active) > 1:
            left, right = active
            for c in self.grid.edges:
                zones[c] = left.homecost[c] - right.homecost[c]
            # A weighted Voronoi cut balances reachable cells even in asymmetric rooms.
            boundary = np.median(zones[self.grid.safe])
            left.zone = self.grid.safe & (zones <= boundary)
            right.zone = self.grid.safe & ~left.zone
        else:
            active[0].zone = self.grid.safe.copy()
        for a in active:
            a.jobs = assignment(a.zone & (self.grid.heat == 0), a.pose[:2])
            a.route = []
            if a.done or a.service == "Finish":
                a.state = "RESUME"
                a.service = ""

    def retire(self, index):
        a = self.units[index]
        if self.done or a.offline or sum(not u.offline for u in self.units) < 2:
            raise ValueError("Keep at least one active unit")
        a.offline = True
        a.zone = np.zeros_like(self.grid.safe)
        a.jobs.clear()
        a.spot = None
        a.request("Finish")
        self.reassigned += 1
        self.allocate()
        self.focus(1 - index)

    def close_lane(self, p, seconds=22):
        if not self.grid.accessible(p) or any(
            min(math.dist(p, a.pose[:2]), math.dist(p, a.dock)) < 0.9
            for a in self.units
        ):
            raise ValueError("Choose open floor away from robots and docks")
        self.hazard = (*p, 0.62)
        self.expires = self.d.time + seconds
        self.replan()

    def replan(self):
        for a in self.units:
            a.route = []
            a.replans += 1
            a.cooldown = 0
            a.router.circles = [self.hazard] if self.hazard else []

    def sensors(self):
        for a in self.units:
            rot = self.d.xmat[a.body].reshape(3, 3)
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            a.pose = (*self.d.xpos[a.body, :2], yaw)
            v = self.d.qvel[8 * a.index : 8 * a.index + 6]
            a.vel = (float(np.dot(v[:2], rot[:2, 0])), float(v[5]))
        for a in self.units:
            n = len(self.angles)
            ranges = self._ray_ranges
            origin = self.d.site_xpos[a.site]
            dirs = self._ray_dirs
            angles = self.angles + a.pose[2]
            np.cos(angles, out=dirs[:, 0])
            np.sin(angles, out=dirs[:, 1])
            mj.mj_multiRay(
                self.m,
                self.d,
                origin,
                dirs.ravel(),
                self._ray_groups,
                1,
                -1,
                self._ray_ids,
                ranges,
                n,
                8.0,
            )
            ranges[ranges < 0] = 8.0
            for b in self.units:
                if a is b or (b.offline and b.done):
                    continue
                delta = b.pose[:2] - origin[:2]
                proj = dirs[:, :2] @ delta
                det = proj**2 - delta @ delta + 0.21**2
                mask = (det > 0) & (proj > 0)
                ranges[mask] = np.minimum(ranges[mask], proj[mask] - np.sqrt(det[mask]))
            if self.noise:
                ranges += self.rng.normal(0, 0.008, n)
            a.scan = ranges.clip(0.01, 8)
            self.min_range = min(self.min_range, float(a.scan.min()))

    def observe(self, a):
        if self.eye is None:
            self.eye = mj.Renderer(self.m, 72, 112)
        self.eye.update_scene(
            self.d, camera=a.prefix + "scanner", scene_option=self.rgb_opt
        )
        self.eye.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        a.frame = self.eye.render()
        a.mask = detect(a.frame)
        a.last_eye = a.pose
        if a.mask.sum() >= 6:
            a.boost = 2.0
            a.seen += 1

    def command(self, a):
        if a.done:
            return 0.0, 0.0
        if a.service and math.dist(a.pose[:2], a.dock) < 0.066:
            if self.lock not in (None, a.index):
                a.state = "QUEUE"
                a.brushing = False
                return 0.0, 0.0
            self.lock = a.index
        if (
            self.explore
            and self.tick % 10 == 0
            and not a.offline
            and not a.manual
            and not a.service
            and a.spot is None
            and len(a.visits) < 12
        ):
            point = self.survey.frontier(a)
            if point:
                a.point(point)
                a.visits.append(point)
                a.scouting = True
            else:
                a.scouting = False
        if a.cooldown > 0:
            a.cooldown -= 1
            if not a.cooldown:
                a.router.circles = [self.hazard] if self.hazard else []
                a.route = []
        if a.state == "YIELD" and not a.route and self.tick % 10 and not a.manual:
            return 0.0, 0.0
        # Re-validate the shortcut from the actual pose. Small steering errors can
        # invalidate a previously clear tangent around a convex corner.
        if (
            not a.manual
            and a.route
            and a.scan.min() < 0.51
            and math.dist(a.pose[:2], a.route[0]) > 0.36
        ):
            if (
                not a.router.visible(a.pose[:2], a.route[0])
                and self.grid.clear(a.pose[:2]) > 0.307
            ):
                a.route = []
                a.replans += 1
        v, w = a.drive(
            a.pose, a.vel, a.scan, self.angles, self.keys if a is self.pilot else set()
        )
        if self.lock == a.index and a.state != "CHARGING":
            self.lock = None
        if a.scouting and a.state == "TARGET":
            a.state = "EXPLORE"
        if a.spot is None:
            a.scouting = False
        if a.manual and self.hazard:
            x, y, r = self.hazard
            px, py, angle = a.pose
            if (
                math.dist(
                    (px + v * 0.3 * math.cos(angle), py + v * 0.3 * math.sin(angle)),
                    (x, y),
                )
                < r
            ):
                v = 0.0
        if v > 0 and not a.manual and a.scan.min() < 0.46:
            x, y, theta = a.pose
            ahead = (
                x + 0.65 * v * math.cos(theta + 0.325 * w),
                y + 0.65 * v * math.sin(theta + 0.325 * w),
            )
            if self.grid.clear(ahead) < 0.274 and self.grid.clear(
                ahead
            ) < self.grid.clear((x, y)):
                a.route = []
                a.replans += 1
                v = 0.0
                # Rotate toward the first safe graph waypoint even when the policy
                # proposes a forward arc on a grazing approach.
                next_path = a.navigate((x, y))
                if next_path:
                    tx, ty = next_path[0]
                    angle = math.atan2(ty - y, tx - x) - theta
                    w = float(
                        np.clip(
                            4 * math.atan2(math.sin(angle), math.cos(angle)), -1.3, 1.3
                        )
                    )
                    a.route = next_path
        if self.vision and a.boost > 0 and a.brushing and not a.manual:
            v *= 0.72
        a.boost = max(0.0, a.boost - 0.1)
        return v, w

    def coordinate(self, cmd):
        a, b = self.units
        if any(u.offline and u.done for u in self.units):
            return
        gap = math.dist(a.pose[:2], b.pose[:2])
        self.min_sep = min(gap, self.min_sep)
        if gap > 0.93:
            return
        for unit, other in [(a, b), (b, a)]:
            v, w = cmd[unit.index]
            if abs(v) < 0.001:
                continue
            x, y, yaw = unit.pose
            ahead = math.dist(
                (x + 0.45 * v * math.cos(yaw), y + 0.45 * v * math.sin(yaw)),
                other.pose[:2],
            )
            if ahead >= gap or ahead > 0.61:
                continue
            cmd[unit.index] = (0.0, w)
            unit.delays += 1
            if not unit.manual and not unit.cooldown and unit.goal is not None:
                unit.replans += 1
                unit.route = []
                unit.cooldown = 30
                unit.router.circles = ([self.hazard] if self.hazard else []) + [
                    (*other.pose[:2], min(0.57, gap - 0.08))
                ]
                if (
                    not unit.service
                    and unit.spot is None
                    and len(unit.jobs) > 2
                    and math.dist(unit.goal, other.pose[:2]) < 0.75
                ):
                    unit.jobs.rotate(-1)
            unit.state = "YIELD"

    def step(self, mapping=True):
        if self.done:
            return
        if self.hazard and self.d.time >= self.expires:
            self.hazard = None
            self.replan()
        old = [a.pose for a in self.units]
        for a in self.units:
            if a.offline and a.done:
                continue
            if (mapping or self.explore or self.fog) and self.tick % 10 == 0:
                self.survey.integrate(a, self.angles, self.noise, self.rng)
            if (
                self.vision
                and not a.done
                and (
                    a.last_eye is None
                    or math.dist(a.pose[:2], a.last_eye[:2]) > 0.105
                    or abs(a.pose[2] - a.last_eye[2]) > 0.42
                )
            ):
                self.observe(a)
        cmd = [self.command(a) for a in self.units]
        if self.robots == 2:
            self.coordinate(cmd)
        # A serviced, recalled rover is taken off the cleaning floor. Keep
        # its chassis in the recessed maintenance bay, outside the ray plane.
        for a in self.units:
            if a.offline and a.done:
                self.d.qpos[a.index * 9 + 2] = -2.0
                self.d.qvel[a.index * 8 : a.index * 8 + 8] = 0.0
        self.d.ctrl[:] = [(v - y * w) / r for v, w in cmd for y, r in self.wheels]
        for _ in range(4):
            self.move_props(self.d.time)
            mj.mj_step(self.m, self.d, nstep=5)
            if self.d.ncon and np.any(
                np.all(self.m.geom_bodyid[self.d.contact.geom] != self.floor, axis=1)
            ):
                self.contacts += 1
                for a in self.units:
                    a.state = "CONTACT"
                self.d.ctrl[:] = 0
                break
        self.sensors()
        for a, (v, w), p in zip(self.units, cmd, old):
            a.angle = (a.angle + (0.98 if a.brushing and not a.done else 0)) % math.tau
            hit = (
                self.present
                & (np.square(self.dirt - a.pose[:2]).sum(axis=1) < 0.24**2)
                & a.brushing
            )
            self.present[hit] = False
            before = self.grid.cleaned
            a.spend(p, a.pose, 0.1, int(hit.sum()))
            a.wash += self.grid.cleaned - before
            a.history.append(
                (
                    round(self.d.time, 3),
                    *a.pose,
                    *a.vel,
                    v,
                    w,
                    *a.raw,
                    float(a.scan.min()),
                    self.grid.cleaned,
                    a.path,
                    a.battery,
                    a.bin,
                    a.stops,
                    a.seen,
                    int(self.present.sum()),
                    a.state,
                    a.mode,
                    a.index + 1,
                    self.planner,
                    a.wash,
                    a.replans,
                    a.delays,
                )
            )
        self.tick += 1
        self.sync()
        self.visuals()

    def visuals(self):
        self.brush_angle = self.units[0].angle
        self.decorate()
        for a in self.units:
            for i, k in enumerate(a.charges):
                self.m.geom_rgba[k, :3] = (
                    (0.09, 0.9, 0.61) if a.battery > 20 * i else (0.08, 0.14, 0.18)
                )
            for b, direction in a.spin:
                self.m.body_quat[b] = [
                    math.cos(a.angle / 2),
                    0,
                    0,
                    direction * math.sin(a.angle / 2),
                ]

    def save(self, path):
        from .snapshot import save

        save(self, path)

    @classmethod
    def load(cls, path):
        from .snapshot import load

        return load(cls, path)
