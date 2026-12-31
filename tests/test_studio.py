"""V3 physics and Studio checks. Set ROVER_RENDER=1 to include OpenGL."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.sim import StudioSim, detect
from rover.sweep import DOCK, START, Grid
from rover.ui import Studio
from rover.worlds import SCENES, Item, preset, valid


class StudioTests(unittest.TestCase):
    def test_all_plans(self):
        for name in SCENES:
            with self.subTest(name=name):
                items = preset(name)
                g = Grid(name, items)
                self.assertTrue(all(valid(it, name, items) for it in items))
                self.assertTrue(g.accessible(START) and g.accessible(DOCK))
                self.assertGreater(g.count, 4500)
                self.assertTrue(all(g.accessible(p) for p in g.lanes()))
                self.assertEqual(g.accessible((0, 0)), name == "Custom lab")

    def test_random(self):
        self.assertEqual(preset("Random", 31), preset("Random", 31))
        self.assertNotEqual(preset("Random", 31), preset("Random", 32))

    def test_editor_bounds(self):
        it = Item("Sofa", 2, 2)
        for x, y in [(-4.6, -3.9), (0, 0), (5.9, 4.9), (2, 2)]:
            self.assertFalse(valid(Item("Chair", x, y), "Home", [it]))
        with self.assertRaises(ValueError):
            StudioSim(items=[Item("Wall", *START)])

    def test_paint_once(self):
        g = Grid("Custom lab", [])
        self.assertGreater(g.brush(START), 0)
        self.assertEqual(g.brush(START), 0)
        self.assertEqual(g.cleaned, np.count_nonzero(g.heat))
        self.assertEqual(g.heat.max(), 2)

    def test_checkpoint(self):
        s = StudioSim(vision=False)
        for _ in range(87):
            s.step()
        with TemporaryDirectory() as d:
            path = Path(d) / "save.json"
            s.save(path)
            z = StudioSim.load(path)
            self.assertEqual(z.pilot.state, s.pilot.state)
            for _ in range(50):
                s.step()
                z.step()
            np.testing.assert_allclose(z.pose, s.pose, atol=1e-6)
            np.testing.assert_array_equal(z.grid.heat, s.grid.heat)
            np.testing.assert_allclose(z.mapper.map.grid, s.mapper.map.grid, atol=1e-6)
            self.assertEqual(len(z.history), len(s.history))
            path.write_text('{"schema":99}')
            with self.assertRaises(ValueError):
                StudioSim.load(path)

    def test_battery_bin_resume(self):
        for attr, value in [("battery", 11.0), ("bin", 100.0)]:
            s = StudioSim(vision=False)
            t = s.pilot
            setattr(t, attr, value)
            for _ in range(500):
                s.step(False)
                if t.stops:
                    break
            self.assertEqual(t.stops, 1)
            self.assertEqual(t.bin, 0)
            self.assertEqual(t.battery, 100)
            for _ in range(10):
                s.step(False)
            self.assertTrue(t.brushing)
            self.assertGreater(s.grid.cleaned, 0)

    def test_spot_and_manual(self):
        s = StudioSim(vision=False)
        t = s.pilot
        with self.assertRaises(ValueError):
            t.point((0, 0))
        t.manual = True
        s.keys.add("w")
        for _ in range(10):
            s.step()
        self.assertGreater(t.path, 0.04)
        t.point((-3.5, -3.3))
        for _ in range(120):
            s.step()
        self.assertFalse(t.manual)
        self.assertIsNone(t.spot)
        t.switch("ddqn")
        s.step()
        t.switch("classic")
        self.assertIsNone(t.net)

    def test_detection_roi(self):
        rgb = np.zeros((12, 12, 3), np.uint8)
        rgb[:, 3:6] = [125, 32, 11]
        rgb[:, 6:] = [200, 170, 125]
        self.assertEqual(detect(rgb).sum(), 24)

    @unittest.skipUnless(os.environ.get("ROVER_RENDER"), "needs an OpenGL context")
    def test_dashboard(self):
        a = Studio(StudioSim(), low=True)
        try:
            a.action("editor")
            a.frame()
            a.action("clear")
            a.action("add/Chair")
            a.press(335, 325)
            a.press(335, 325)
            a.motion(282, 275)
            a.release()
            self.assertEqual(len(a.items), 1)
            a.action("apply")
            self.assertEqual(len(a.s.items), 1)
            a.action("step")
            self.assertEqual(a.s.frame.shape, (72, 112, 3))
            for _ in range(5):
                a.action("camera")
                self.assertEqual(a.frame().size, (1296, 816))
            a.action("t")
            self.assertEqual(a.panel, "charts")
            self.assertEqual(a.frame().size, (1296, 816))
            a.action("escape")
            a.frame()
            a.press(1128, 337)
            self.assertIsNotNone(a.s.pilot.spot)
            a.action("scenes")
            a.frame()
            a.action("scene/Office")
            a.frame()
            a.action("proceed")
            self.assertEqual(a.s.scene, "Office")
        finally:
            a.close()
