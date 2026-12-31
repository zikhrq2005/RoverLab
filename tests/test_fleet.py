"""V4 paired physics, mapping, handoff and planning checks."""

import csv
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.fleet import Fleet
from rover.planning import SAC, SOLVERS, Router
from rover.sweep import Grid
from rover.ui import Studio, export
from rover.worlds import preset


class Navigation(unittest.TestCase):
    def test_global_routes(self):
        grid = Grid("Home", preset("Home"))
        for name in SOLVERS:
            with self.subTest(name):
                router = Router(grid, name)
                p = (-3.0, 0.0)
                q = (3.0, 0.0)
                result = router.route(p, q)
                self.assertEqual(result[-1], q)
                self.assertGreater(len(result), 1)
                for x in result:
                    self.assertTrue(
                        router.visible(p, x) or np.linalg.norm(np.subtract(p, x)) < 0.15
                    )
                    p = x

    def test_incremental_repair(self):
        g = Grid("Custom lab", [])
        r = Router(g, "D* Lite")
        r.circles = [(0, 0, 0.6)]
        start = (-2.0, 0.0)
        goal = (2.0, 0.0)
        first = r.route(start, goal)
        solver = r.lite
        self.assertGreater(len(first), 1)
        r.circles.append((*first[0], 0.4))
        second = r.route((-1.9, 0.0), goal)
        self.assertIs(solver, r.lite)
        self.assertNotEqual(first, second)
        self.assertEqual(second[-1], goal)

    def test_sac(self):
        policy = SAC()
        self.assertEqual(policy.step, 30000)
        a = policy(np.ones(29, np.float32))
        self.assertEqual(a.shape, (2,))
        self.assertTrue((abs(a) <= 1).all())

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "optional PyTorch training dependency"
    )
    def test_sac_export(self):
        from tools.train_sac import net, torch

        model = net(29, 4)
        with np.load(ROOT / "rover/sac.npz", allow_pickle=False) as data:
            model.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in model.state_dict()}
            )
        inputs = np.random.default_rng(17).uniform(-1, 1, (40, 29)).astype(np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(inputs))[:, :2].tanh().numpy()
        agent = SAC()
        np.testing.assert_allclose([agent(x) for x in inputs], expected, atol=2e-6)

    def test_dynamic_window(self):
        s = Fleet(vision=False, mode="dwa")
        for _ in range(60):
            s.step(False)
        self.assertGreater(sum(u.path for u in s.units), 0.5)
        self.assertFalse(s.contacts)


class Team(unittest.TestCase):
    def test_shared_coverage_and_wheels(self):
        s = Fleet(vision=False)
        self.assertEqual(s.m.nu, 4)
        a, b = s.units
        np.testing.assert_array_equal(a.zone ^ b.zone, s.grid.safe)
        for _ in range(100):
            s.step(False)
        self.assertTrue(a.path > 0 and b.path > 0)
        self.assertEqual(s.grid.cleaned, a.wash + b.wash)
        self.assertEqual(a.history[-1][0], b.history[-1][0])
        self.assertNotEqual(a.pose, b.pose)

    def test_emergency_handoff(self):
        s = Fleet(vision=False)
        s.retire(1)
        a, b = s.units
        self.assertTrue(b.offline and b.service)
        self.assertTrue(np.array_equal(a.zone, s.grid.safe))
        with self.assertRaises(ValueError):
            s.retire(0)
        for _ in range(44):
            s.step(False)
        self.assertTrue(b.done)
        self.assertLess(s.d.qpos[11], 0.0)

    def test_temporary_closure(self):
        s = Fleet(vision=False)
        s.close_lane((0.0, -2.0), seconds=0.5)
        self.assertTrue(all(a.router.circles for a in s.units))
        for _ in range(10):
            s.step(False)
        self.assertIsNone(s.hazard)
        self.assertTrue(all(not a.router.circles and a.replans >= 2 for a in s.units))

    def test_reserve_charger(self):
        s = Fleet(vision=False)
        a, b = s.units
        for u in (a, b):
            u.pose = (*u.dock, 0.0)
            u.request("Battery")
            u.battery = 20
            s.command(u)
        self.assertEqual(a.state, "CHARGING")
        self.assertEqual(b.state, "QUEUE")
        self.assertEqual(b.battery, 20)

    def test_head_on_yield(self):
        s = Fleet(vision=False)
        a, b = s.units
        a.pose = (0.0, -2.0, 0.0)
        b.pose = (0.67, -2.0, np.pi)
        cmd = [(0.3, 0.0), (0.3, 0.0)]
        s.coordinate(cmd)
        self.assertEqual([p[0] for p in cmd], [0.0, 0.0])

    def test_snapshot(self):
        s = Fleet(vision=False, explore=True, noise=True, fog=True)
        for _ in range(55):
            s.step()
        self.assertTrue(s.survey.seen.any())
        self.assertTrue(all(u.visits for u in s.units))
        s.focus(1)
        s.close_lane((0.0, -2.0))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "fleet.json"
            s.save(f)
            z = Fleet.load(f)
            self.assertEqual(z.pilot.index, 1)
            for _ in range(20):
                s.step()
                z.step()
            self.assertEqual(z.tick, s.tick)
            for a, b in zip(z.units, s.units):
                np.testing.assert_allclose(a.pose, b.pose, atol=1e-5)
                np.testing.assert_allclose(a.estimate, b.estimate, atol=1e-5)
            np.testing.assert_array_equal(s.grid.heat, z.grid.heat)

    @unittest.skipUnless(os.environ.get("ROVER_RENDER"), "needs an OpenGL context")
    def test_lab(self):
        s = Fleet()
        app = Studio(s, True)
        try:
            app.action("step")
            for unit in s.units:
                self.assertEqual(unit.frame.shape, (72, 112, 3))
            for key in (
                "focus1",
                "camera",
                "camera",
                "camera",
                "camera",
                "lab",
                "plan/Theta*",
                "policy/ppo",
                "fog",
                "noise",
                "training",
            ):
                app.action(key)
                self.assertEqual(app.frame().size, (1296, 816))
            self.assertEqual(s.planner, "Theta*")
            self.assertTrue(s.fog and s.noise)
            self.assertEqual(app.panel, "training")
            self.assertTrue(all(a.mode == "ppo" for a in s.units))
            path = export(s)
            with path.open() as f:
                rows = list(csv.DictReader(f))
                self.assertEqual([r["robot"] for r in rows], ["1", "2"])
                self.assertNotIn(None, rows[0])
            path.unlink()
        finally:
            app.close()
