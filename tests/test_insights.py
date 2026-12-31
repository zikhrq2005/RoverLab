"""Integration checks for measurement, reports, recorded missions and replay controls."""

import csv
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.fleet import Fleet
from rover.insights import Insights
from rover.metrics import (
    SAMPLES,
    bench,
    capture,
    history,
    read,
    record,
    replay_csv,
    write_csv,
)
from rover.reports import compare_report, report
from rover.ui import Studio


class Records(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = Fleet(vision=False)
        self.addCleanup(self.s.close)

    def drive(self, count):
        for _ in range(count):
            self.s.step(False)

    def test_empty(self):
        with self.assertRaises(ValueError):
            capture(self.s)

    def test_roundtrip(self):
        self.drive(50)
        f = record(self.s, folder=self.root)
        data = read(f)
        self.assertEqual(len(data["tracks"][0]), 26)
        self.assertEqual(data["tracks"][-1][-1][5], self.s.grid.cleaned)
        self.assertEqual(data["tracks"][0][-1][0], 5.0)
        self.assertEqual(
            data["info"]["distance_m"], round(sum(a.path for a in self.s.units), 2)
        )
        self.assertEqual(history(self.root), [(data["info"], f)])
        f.unlink()
        self.assertFalse(history(self.root))

    def test_reports(self):
        self.drive(13)
        data = capture(self.s)
        stats = [data["info"]]
        for f in (
            report(data, self.root / "one.pdf"),
            compare_report(stats, self.root / "two.pdf"),
        ):
            self.assertTrue(f.read_bytes().startswith(b"%PDF"))
        f = write_csv(self.root / "compare.csv", stats)
        with f.open() as fp:
            self.assertEqual(next(csv.DictReader(fp))["id"], stats[0]["id"])
        f = replay_csv(self.root / "mission.csv", data)
        with f.open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows[-1]["robot"], "2")

    def test_resumed_history(self):
        self.drive(10)
        self.s.save(self.root / "state.json")
        s = Fleet.load(self.root / "state.json")
        self.addCleanup(s.close)
        s.step()
        data = capture(s)
        self.assertEqual(data["tracks"][0][-1][0], 1.1)
        self.assertEqual(len(data["tracks"][0]), 6)

    def test_benchmark_stops(self):
        flag = threading.Event()

        def stop(i, key, f):
            if i == 1:
                flag.set()

        rows = bench(
            self.s.config(), self.s.items, "drive", stop, flag, self.root, limit=3
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "timeout")
        self.assertEqual(self.s.tick, 0)

    def test_demo_integrity(self):
        records = {info["id"]: p for info, p in history(SAMPLES)}
        self.assertEqual(len(records), 10)
        desk = Insights()
        for key in ("drive", "route"):
            desk.suite = key
            rows = desk.getrows()
            self.assertEqual(len(rows), 5)
            for row in rows:
                d = read(records[row["id"]])
                self.assertEqual(d["info"]["seconds"], row["seconds"])
                self.assertEqual(d["tracks"][1][-1][0], row["seconds"])
                self.assertEqual(d["info"]["contacts"], row["contacts"])
                self.assertEqual(
                    d["info"]["cleaned_cells"], sum(a[-1][12] for a in d["tracks"])
                )
                self.assertEqual(d["info"]["coverage_pct"], row["coverage_pct"])

    @unittest.skipUnless(os.getenv("ROVER_RENDER"), "OpenGL optional")
    def test_replay_keeps_live_world(self):
        app = Studio(self.s, True)
        self.addCleanup(app.close)
        self.drive(8)
        old = self.s.d.qpos.copy()
        app.dispatch("space")
        app.dispatch("i")
        self.assertTrue(app.running)
        for page in ["Live", "History", "Compare", "route-suite", "trial/1"]:
            app.dispatch(page)
            app.frame()
        self.assertFalse(app.running)
        app.press(648, 692)
        player = app.insights.player
        self.assertAlmostEqual(player.at, player.end / 2)
        app.dispatch("angle")
        app.frame()
        app.dispatch("escape")
        self.assertIsNone(app.insights.player)
        app.frame()
        self.assertTrue((old == self.s.d.qpos).all())
        self.assertEqual(self.s.tick, 8)
