"""Regression tests for geometry, model parity, packaging and odometry."""

import ast
import importlib.util
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "cleaning_slam"
sys.path.insert(0, str(PKG))
from cleaning_slam_code.occupancy_slam import CleaningRobotSLAM, Pose2D
from cleaning_slam_code.pathfinding import inflate, line_of_sight, search
from cleaning_slam_code.policy import Policy
from cleaning_slam_code.room import RoomEnv


def model(kind):
    return Policy(kind, PKG / "models" / f"{kind}_robot.npz")


class NavigationTests(unittest.TestCase):
    def test_inputs(self):
        for seed in range(10):
            env = RoomEnv(seed)
            obs = env.observation()
            self.assertEqual(obs.shape, (29,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertAlmostEqual(obs[25] ** 2 + obs[26] ** 2, 1, places=5)
            self.assertGreaterEqual(env.dist(), 4)

    def test_reverse_collision(self):
        env = RoomEnv()
        env.x, env.y, env.yaw = -4.26, 0, 0
        _, _, done, _, info = env.step([-1, 0])
        self.assertTrue(done and info["collision"])

    def test_side_contact(self):
        env = RoomEnv()
        env.x, env.y, env.yaw = 1.2, 0.90, 0
        self.assertTrue(env.step([0, 0])[-1]["collision"])

    def test_turn_does_not_rotate_world_delta_twice(self):
        slam = CleaningRobotSLAM()
        slam.predict(Pose2D(0, 0, math.pi / 2))
        slam.predict(Pose2D(0, 1, math.pi / 2))
        np.testing.assert_allclose(slam.get_pose().as_array(), [0, 1, math.pi / 2])

    def test_hit_and_decay_when_map_grows(self):
        slam = CleaningRobotSLAM()
        slam.update(Pose2D(-12, 0, 0), np.array([2.0, 7.0]), np.array([0, math.pi]))
        grid = slam.map
        for x in [-10, -19]:
            c, r = grid.world_to_map(x, 0)
            self.assertGreater(grid.dynamic_grid[r, c], 0)
        before = grid.dynamic_grid[r, c]
        grid.decay_dynamic()
        self.assertLess(grid.dynamic_grid[r, c], before)

    def test_diagonal_corner(self):
        grid = np.array([[False, True], [True, False]])
        self.assertFalse(line_of_sight(grid, (0, 0), (1, 1)))
        self.assertEqual(search(grid, (0, 0), (1, 1), "theta")[0], [])

    def test_planners(self):
        blocked = np.zeros((7, 7), bool)
        blocked[0:5, 3] = True
        for name in ("astar", "theta"):
            path, _ = search(blocked, (1, 1), (1, 5), name)
            self.assertEqual((path[0], path[-1]), ((1, 1), (1, 5)))
            for a, b in zip(path, path[1:]):
                self.assertTrue(line_of_sight(blocked, a, b))

    def test_inflation(self):
        grid = np.zeros((11, 11), int)
        grid[5, 5] = -1
        padded = inflate(grid, 2)
        self.assertTrue(padded[5, 3] and padded[6, 6] and padded[10, 6])
        self.assertFalse(padded[3, 3])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            model("ppo")(np.full(29, np.nan))

    def test_assets_and_python_syntax(self):
        for folder, ext in [("urdf", "urdf"), ("worlds", "sdf"), ("", "xml")]:
            files = list((PKG / folder).glob(f"*.{ext}"))
            self.assertTrue(files)
            for file in files:
                ET.parse(file)
        for path in [
            PKG / "setup.py",
            *(PKG / "launch").glob("*.py"),
            *(PKG / "cleaning_slam_code").glob("*.py"),
        ]:
            ast.parse(path.read_text(encoding="utf8"))

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Optional PyTorch comparison"
    )
    def test_torch_numpy_parity(self):
        import torch
        from cleaning_slam_code.ddqn_main import QNet
        from cleaning_slam_code.ppo_main import ActorCritic

        inputs = np.array([RoomEnv(seed=i).observation() for i in range(64)])
        for kind, net in [("ppo", ActorCritic()), ("ddqn", QNet())]:
            with np.load(
                PKG / "models" / f"{kind}_robot.npz", allow_pickle=False
            ) as params:
                net.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
            with torch.no_grad():
                out = net(torch.from_numpy(inputs))
            if kind == "ppo":
                out = out[0]
            policy = model(kind)
            np.testing.assert_allclose(
                out.numpy(), np.array([policy.output(x) for x in inputs]), atol=2e-5
            )
