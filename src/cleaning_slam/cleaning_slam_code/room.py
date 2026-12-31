"""Shared 9 m training room. All positions in metres, angles in radians."""

import math

import numpy as np

ACTIONS = np.array(
    [
        [0.60, 0.00],
        [0.60, 0.50],
        [0.60, -0.50],
        [0.00, 0.50],
        [0.00, -0.50],
        [-0.25, 0.00],
    ],
    dtype=np.float32,
)

MAX_RANGE = 5.0
MAX_V = 0.30
MAX_W = 1.0
DT = 0.20

OBSTACLES = np.array(
    [
        [-1.5, -1.0, 0.65],
        [1.2, 0.0, 0.70],
        [0.0, 2.0, 0.55],
        [2.5, -2.0, 0.55],
    ],
    dtype=np.float32,
)


class RoomEnv:
    def __init__(self, seed=0, max_steps=700, turn_cost=0.025):
        self.turn_cost = turn_cost
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.reset()

    def _sample_free_point(self):
        for _ in range(1000):
            x, y = self.rng.uniform(-4.0, 4.0, size=2)

            clear = True

            for ox, oy, radius in OBSTACLES:
                if math.hypot(x - ox, y - oy) < radius + 0.40:
                    clear = False
                    break

            if clear:
                return float(x), float(y)

        raise RuntimeError("Could not sample a free position")

    def reset(self):
        self.x, self.y = self._sample_free_point()

        for _ in range(1000):
            gx, gy = self._sample_free_point()

            if math.hypot(gx - self.x, gy - self.y) >= 4.0:
                break
        else:
            raise RuntimeError("Could not sample a sufficiently distant goal")

        self.goal = np.array([gx, gy], dtype=np.float32)
        self.yaw = float(self.rng.uniform(-math.pi, math.pi))

        self.obstacles = OBSTACLES.copy()

        self.v = 0.0
        self.w = 0.0
        self.steps = 0
        self.prev_dist = self.dist()

        return self.observation()

    def dist(self):
        return float(np.linalg.norm(self.goal - [self.x, self.y]))

    def ray(self, angle):
        dx = math.cos(angle)
        dy = math.sin(angle)
        best = MAX_RANGE

        for bx in (-4.5, 4.5):
            if abs(dx) > 1e-8:
                t = (bx - self.x) / dx
                yy = self.y + t * dy

                if t > 0 and -4.5 <= yy <= 4.5:
                    best = min(best, t)

        for by in (-4.5, 4.5):
            if abs(dy) > 1e-8:
                t = (by - self.y) / dy
                xx = self.x + t * dx

                if t > 0 and -4.5 <= xx <= 4.5:
                    best = min(best, t)

        for ox, oy, radius in self.obstacles:
            vx = self.x - ox
            vy = self.y - oy

            b = 2.0 * (vx * dx + vy * dy)
            c = vx * vx + vy * vy - radius * radius
            disc = b * b - 4.0 * c

            if disc >= 0:
                t = (-b - math.sqrt(disc)) / 2.0

                if t > 0:
                    best = min(best, t)

        return float(np.clip(best, 0.0, MAX_RANGE))

    def observation(self):
        angles = np.linspace(
            -math.pi,
            math.pi,
            24,
            endpoint=False,
        )

        scan = [self.ray(self.yaw + angle) / MAX_RANGE for angle in angles]

        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y

        heading = math.atan2(dy, dx) - self.yaw
        heading = math.atan2(
            math.sin(heading),
            math.cos(heading),
        )

        extra = [
            min(self.dist() / 8.0, 1.0),
            math.sin(heading),
            math.cos(heading),
            float(np.clip(self.v / MAX_V, -1.0, 1.0)),
            float(np.clip(self.w / MAX_W, -1.0, 1.0)),
        ]

        return np.asarray(
            scan + extra,
            dtype=np.float32,
        )

    def step(self, action):
        v = float(np.clip(action[0], -1.0, 1.0)) * MAX_V
        w = float(np.clip(action[1], -1.0, 1.0)) * MAX_W

        self.v = v
        self.w = w

        self.yaw = (self.yaw + w * DT + math.pi) % (2.0 * math.pi) - math.pi

        self.x += v * math.cos(self.yaw) * DT
        self.y += v * math.sin(self.yaw) * DT

        self.steps += 1

        distance = self.dist()

        front_angles = np.linspace(-0.35, 0.35, 7)

        near = min(self.ray(self.yaw + angle) for angle in front_angles)

        collision = max(abs(self.x), abs(self.y)) >= 4.5 - 0.22 or any(
            math.hypot(self.x - x, self.y - y) <= r + 0.22 for x, y, r in self.obstacles
        )
        success = not collision and distance < 0.35

        reward = 2.0 * (self.prev_dist - distance) - 0.015 - self.turn_cost * abs(w)

        if near < 0.45:
            reward -= 0.08

        if collision:
            reward -= 15.0

        if success:
            reward += 20.0

        self.prev_dist = distance

        terminated = bool(collision or success)
        truncated = bool(self.steps >= self.max_steps)

        return (
            self.observation(),
            float(reward),
            terminated,
            truncated,
            {
                "success": success,
                "collision": collision,
                "distance": distance,
            },
        )
