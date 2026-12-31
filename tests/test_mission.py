"""Mission and full 3D regression tests. No display or ROS required."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "cleaning_slam"
sys.path.insert(0, str(PKG))
from cleaning_slam_code.desktop import Simulation
from cleaning_slam_code.facility import DOCK, JOBS, START
from cleaning_slam_code.mission import Mission, Plan, observation

ANGLES = np.linspace(-np.pi, np.pi, 72, endpoint=False)


class MissionChecks(unittest.TestCase):
    def test_visible_segments(self):
        plan = Plan(PKG / "worlds/cleaning_room.sdf")
        for a, b in zip((START, *JOBS), (*JOBS, DOCK)):
            route = plan.route(a, b)
            self.assertTrue(route)
            np.testing.assert_allclose(route[-1], b)
            for p in route:
                self.assertTrue(plan.visible(a, p))
                a = p

    def test_reject_blocked_region(self):
        p = Plan(PKG / "worlds/cleaning_room.sdf")
        for bad in [(0, 6), (-1, 2), (1.9, 1), (-5.25, -3.9)]:
            self.assertFalse(p.route(START, bad))

    def test_observation(self):
        scan = np.ones(72) * 6
        scan[36] = 0.7
        obs = observation(scan, ANGLES, 0, 16, 0.15, -0.8)
        self.assertEqual(len(obs), 29)
        np.testing.assert_allclose(obs[24:], [1, 0, 1, 0.5, -0.8])
        self.assertAlmostEqual(obs[12], 0.14)

    def test_invalid_data_stops(self):
        s = Mission(PKG)
        for scan in [np.full(72, np.nan), np.full(72, -0.5), np.array([0.5])]:
            self.assertEqual(s.command((*START, 0), 0, 0, scan, ANGLES), (0, 0))
            self.assertEqual(s.state, "SENSOR HOLD")

    def test_unexpected_blockage(self):
        m = Mission(PKG)
        scan = np.ones(72) * 4
        scan[36] = 0.29
        cmd = m.command((*START, 0), 0, 0, scan, ANGLES)
        self.assertEqual(cmd[0], 0.0)
        self.assertEqual(m.state, "YIELD")
        self.assertGreater(m.command((*START, 0), 0, 0, scan + 1, ANGLES)[0], 0.0)

    def test_cleaning_requires_dwell(self):
        t = Mission(PKG)
        for _ in range(14):
            t.command((*JOBS[0], 0), 0, 0, np.ones(72), ANGLES)
        self.assertEqual(t.index, 0)
        t.command((*JOBS[0], 0), 0, 0, np.ones(72), ANGLES)
        self.assertEqual(t.index, 1)

    def test_rays_and_drivetrain(self):
        s = Simulation()
        self.assertAlmostEqual(s.scan[0], 1.4, places=5)
        self.assertEqual(s.m.nu, 2)
        q = s.d.qpos.copy()
        for _ in range(5):
            s.step()
        self.assertTrue(np.all(abs(s.d.qpos[-2:] - q[-2:]) > 0.2))
        self.assertGreater(s.pose[0], START[0])
        self.assertGreater(s.mapper.map.grid.max(), 0)

    def test_motion_toggle(self):
        s = Simulation(moving=False)
        xy = s.d.mocap_pos.copy()
        for _ in range(5):
            s.step(False)
        np.testing.assert_allclose(s.d.mocap_pos, xy)
        s.reset("ppo", True)
        for _ in range(5):
            s.step(False)
        self.assertGreater(np.linalg.norm(s.d.mocap_pos - xy), 0.01)

    def test_all_controllers_complete_moving_mission(self):
        s = Simulation()
        for mode in ("classic", "ppo", "ddqn"):
            with self.subTest(mode=mode):
                s.reset(mode)
                for _ in range(2401):
                    if s.mission.done:
                        break
                    s.step(False)
                self.assertEqual(s.mission.index, 4)
                self.assertEqual(s.mission.state, "DOCKED")
                self.assertEqual(s.contacts, 0)
                self.assertLess(np.linalg.norm(s.pose[:2] - np.array(DOCK)), 0.12)
                self.assertEqual(s.mission.learned > 0, mode != "classic")
                self.assertGreater(s.mission.length, 20)
