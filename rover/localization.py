"""Shared log-odds map with incremental odometry and local scan matching."""

from math import cos, sin

import numpy as np
from cleaning_slam_code.mission import wrap
from cleaning_slam_code.occupancy_slam import Pose2D

from .sweep import X, Y, xy


class Survey:
    def __init__(self, mapper):
        self.mapper = mapper
        self.seen = np.zeros_like(X, bool)
        self.updates = 0
        self.corrections = 0

    def integrate(self, a, angles, noisy, rng):
        now = np.array(a.pose)
        if a.estimate is None:
            a.estimate = now.copy()
        else:
            delta = now - a.previous
            delta[2] = wrap(delta[2])
            angle = a.estimate[2] - a.previous[2]
            c, s = cos(angle), sin(angle)
            delta[:2] = [delta[0] * c - delta[1] * s, delta[0] * s + delta[1] * c]
            if noisy:
                delta += rng.normal(0, [0.003, 0.003, 0.0015])
            a.estimate += delta
        a.previous = now
        pose = a.estimate
        m = self.mapper.map
        if noisy and self.updates > 4:
            # Correlate scan endpoints with previously occupied cells across 27 small pose perturbations.
            mask = (a.scan < 7.9) & (a.scan > 0.25)
            if mask.sum() > 8:
                offsets = np.mgrid[-1:2, -1:2, -1:2].reshape(3, -1).T * [
                    0.025,
                    0.025,
                    0.009,
                ]
                p = (pose + offsets).T[:, :, None]
                yaw = p[2] + angles[mask]
                x = p[0] + np.cos(yaw) * a.scan[mask]
                y = p[1] + np.sin(yaw) * a.scan[mask]
                u = np.clip(
                    ((x - m.origin[0]) / m.res).astype(int),
                    0,
                    m.static_grid.shape[1] - 1,
                )
                v = np.clip(
                    ((y - m.origin[1]) / m.res).astype(int),
                    0,
                    m.static_grid.shape[0] - 1,
                )
                score = np.clip(m.static_grid[v, u], 0, 1).sum(
                    1
                ) - 0.8 * np.count_nonzero(offsets, 1)
                if score.max() > score[13] + 0.9:
                    pose += offsets[score.argmax()]
                    self.corrections += 1
        pose[2] = wrap(pose[2])
        self.mapper.integrate_scan(a.scan, angles, Pose2D(*pose))
        self.updates += 1
        length = np.minimum(np.arange(0, 8.1, 0.085), a.scan[:, None])
        ix = np.rint(
            (pose[0] + np.cos(angles + pose[2])[:, None] * length) * 10 + 60
        ).astype(int)
        iy = np.rint(
            (pose[1] + np.sin(angles + pose[2])[:, None] * length) * 10 + 50
        ).astype(int)
        self.seen[iy.clip(0, 100), ix.clip(0, 120)] = True

    def frontier(self, a):
        # Prefer visible walkable cells that border a large unobserved patch.
        known = self.seen
        unknown = ~known & a.zone
        if unknown.sum() < 0.05 * a.zone.sum():
            return None
        rim = known & a.zone
        for p in a.visits:
            rim &= (X - p[0]) ** 2 + (Y - p[1]) ** 2 > 1.2**2
        gain = np.zeros_like(X)
        for i, j in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (5, 0),
            (-5, 0),
            (0, 5),
            (0, -5),
        ):
            gain += np.roll(unknown, (i, j), (0, 1))
        rim &= gain >= 2
        if not rim.any():
            return None
        score = gain - 0.28 * np.hypot(X - a.pose[0], Y - a.pose[1])
        score[~rim] = -1e6
        return xy(np.unravel_index(score.argmax(), score.shape))
