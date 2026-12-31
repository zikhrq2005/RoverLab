"""Educational 2-D occupancy-grid SLAM with a decaying transient layer.

The persistent layer represents walls and furniture. Recent laser returns are
first stored in a transient layer. A cell is promoted to the persistent layer
only after repeated observations over time; transient evidence decays when a
moving obstacle leaves. This reduces (but cannot mathematically eliminate)
map ghosts caused by moving objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SlamConfig:
    resolution: float = 0.05
    width_m: float = 15.0
    height_m: float = 15.0
    origin_x: float = -7.5
    origin_y: float = -7.5
    l_occ: float = 0.85
    l_free: float = -0.40
    l_min: float = -5.0
    l_max: float = 5.0
    max_range: float = 8.0
    min_range: float = 0.12
    laser_x_offset: float = 0.0
    # Dynamic occupancy evidence decays by this fraction per scan.
    dynamic_decay: float = 0.90
    # A hit must persist for this many scans before being considered static.
    static_hit_threshold: int = 35


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x = x0
    y = y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


class OccupancyGrid:
    def __init__(self, cfg: SlamConfig):
        self.cfg = cfg
        self.res = cfg.resolution
        self.origin = np.array([cfg.origin_x, cfg.origin_y], dtype=float)
        w = int(math.ceil(cfg.width_m / self.res))
        h = int(math.ceil(cfg.height_m / self.res))
        self.static_grid = np.zeros((h, w), dtype=np.float32)
        self.dynamic_grid = np.zeros((h, w), dtype=np.float32)
        self.hit_streak = np.zeros((h, w), dtype=np.uint16)
        self.miss_streak = np.zeros((h, w), dtype=np.uint8)

    @property
    def grid(self):
        """Combined log-odds view retained for compatibility with old callers."""
        return np.clip(
            self.static_grid + self.dynamic_grid, self.cfg.l_min, self.cfg.l_max
        )

    def world_to_map(self, x, y):
        return int(math.floor((x - self.origin[0]) / self.res)), int(
            math.floor((y - self.origin[1]) / self.res)
        )

    def map_to_world(self, col, row):
        return self.origin[0] + (col + 0.5) * self.res, self.origin[1] + (
            row + 0.5
        ) * self.res

    def inside(self, col, row):
        return (
            0 <= col < self.static_grid.shape[1]
            and 0 <= row < self.static_grid.shape[0]
        )

    def ensure_inside(self, x, y, margin=1.0):
        col, row = self.world_to_map(x, y)
        h, w = self.static_grid.shape
        pad = math.ceil(margin / self.res)
        pl = max(0, pad - col)
        pr = max(0, col + pad + 1 - w)
        pb = max(0, pad - row)
        pt = max(0, row + pad + 1 - h)
        if not (pl or pr or pb or pt):
            return
        nh, nw = h + pb + pt, w + pl + pr

        def grow(a):
            out = np.zeros((nh, nw), dtype=a.dtype)
            out[pb : pb + h, pl : pl + w] = a
            return out

        self.static_grid = grow(self.static_grid)
        self.dynamic_grid = grow(self.dynamic_grid)
        self.hit_streak = grow(self.hit_streak)
        self.miss_streak = grow(self.miss_streak)
        self.origin[0] -= pl * self.res
        self.origin[1] -= pb * self.res

    def decay_dynamic(self):
        self.dynamic_grid *= self.cfg.dynamic_decay
        self.dynamic_grid[np.abs(self.dynamic_grid) < 0.03] = 0.0

    def update_free(self, col, row):
        if not self.inside(col, row):
            return
        self.dynamic_grid[row, col] = max(
            -2.0, self.dynamic_grid[row, col] + self.cfg.l_free * 0.5
        )
        # Keep bounded free-space evidence after multiple clear observations.
        if self.static_grid[row, col] > 0:
            self.static_grid[row, col] = max(
                0.0, self.static_grid[row, col] + self.cfg.l_free * 0.25
            )
        elif self.miss_streak[row, col] >= 1:
            self.static_grid[row, col] = max(
                -0.9, self.static_grid[row, col] + self.cfg.l_free
            )
        self.hit_streak[row, col] = 0
        self.miss_streak[row, col] = min(255, int(self.miss_streak[row, col]) + 1)

    def update_hit(self, col, row):
        if not self.inside(col, row):
            return
        self.dynamic_grid[row, col] = min(
            3.0, self.dynamic_grid[row, col] + self.cfg.l_occ
        )
        if self.static_grid[row, col] < 0:
            self.static_grid[row, col] = 0.0
        self.miss_streak[row, col] = 0
        self.hit_streak[row, col] = min(65535, int(self.hit_streak[row, col]) + 1)
        if self.hit_streak[row, col] >= self.cfg.static_hit_threshold:
            self.static_grid[row, col] = min(
                self.cfg.l_max, self.static_grid[row, col] + self.cfg.l_occ * 0.35
            )

    def probability(self):
        total = np.clip(
            self.static_grid + self.dynamic_grid, self.cfg.l_min, self.cfg.l_max
        )
        return 1.0 / (1.0 + np.exp(-total))


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def copy(self):
        return Pose2D(self.x, self.y, self.theta)

    def as_array(self):
        return np.array([self.x, self.y, self.theta])


class CleaningRobotSLAM:
    def __init__(self, cfg: SlamConfig | None = None):
        self.cfg = cfg or SlamConfig()
        self.map = OccupancyGrid(self.cfg)
        self.pose = Pose2D()
        self.last_odom: Pose2D | None = None

    def predict(self, odom: Pose2D):
        if self.last_odom is None:
            self.pose = odom.copy()
            self.last_odom = odom.copy()
            return
        dx = odom.x - self.last_odom.x
        dy = odom.y - self.last_odom.y
        dt = wrap_angle(odom.theta - self.last_odom.theta)
        # Odometry deltas are expressed in odom, not in the rotating base.
        offset = self.pose.theta - self.last_odom.theta
        c = math.cos(offset)
        s = math.sin(offset)
        self.pose.x += c * dx - s * dy
        self.pose.y += s * dx + c * dy
        self.pose.theta = wrap_angle(self.pose.theta + dt)
        self.last_odom = odom.copy()

    def integrate_scan(
        self, ranges: np.ndarray, angles: np.ndarray, pose: Pose2D | None = None
    ):
        pose = pose or self.pose
        cfg = self.cfg
        sx = pose.x + cfg.laser_x_offset * math.cos(pose.theta)
        sy = pose.y + cfg.laser_x_offset * math.sin(pose.theta)
        # Grow before tracing rays. Changing the origin mid-scan shifts earlier cells.
        self.map.ensure_inside(sx, sy, margin=cfg.max_range + 1)
        free_cells = set()
        hit_cells = set()
        for distance, angle in zip(ranges, angles):
            distance = float(distance)
            if math.isnan(distance) or distance < cfg.min_range:
                continue
            # An infinite/no-return beam clears free space to max_range.
            hit = math.isfinite(distance) and distance < cfg.max_range * 0.995
            ray_range = min(
                distance if math.isfinite(distance) else cfg.max_range, cfg.max_range
            )
            ex = sx + ray_range * math.cos(pose.theta + float(angle))
            ey = sy + ray_range * math.sin(pose.theta + float(angle))

            c0, r0 = self.map.world_to_map(sx, sy)
            c1, r1 = self.map.world_to_map(ex, ey)
            cells = bresenham(c0, r0, c1, r1)
            free_cells.update(cells[:-1])
            if hit and cells:
                hit_cells.add((c1, r1))
        # Apply each cell at most once per scan. Otherwise a dense laser scan
        # could promote a dynamic object to the static map in a single frame.
        for col, row in free_cells - hit_cells:
            self.map.update_free(col, row)
        for col, row in hit_cells:
            self.map.update_hit(col, row)

    def update(self, odom: Pose2D, ranges: np.ndarray, angles: np.ndarray):
        self.predict(odom)
        self.map.decay_dynamic()

        self.integrate_scan(np.asarray(ranges), np.asarray(angles))

    def get_map_probability(self):
        return self.map.probability()

    def get_pose(self):
        return self.pose.copy()


def demo():
    cfg = SlamConfig(resolution=0.1, width_m=8, height_m=8, origin_x=-1, origin_y=-1)
    slam = CleaningRobotSLAM(cfg)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    ranges = np.full(len(angles), 3.0)
    slam.update(Pose2D(0.5, 0.5, 0.0), ranges, angles)
    print("Map shape:", slam.get_map_probability().shape, "Pose:", slam.get_pose())


if __name__ == "__main__":
    demo()
