"""Live telemetry, mission archive, reconstructed 3D playback and paired benchmarks."""

import csv
import math
import os
import threading
import time
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
from cleaning_slam_code.console3d import (
    EDGE,
    GOLD,
    GRAY,
    MINT,
    TEXT,
    Console,
    marker,
)
from PIL import Image

from .fleet import Fleet
from .metrics import (
    ROOT,
    SAMPLES,
    bench,
    capture,
    history,
    read,
    replay_csv,
    store_record,
    write_csv,
)
from .planning import LOCAL
from .reports import compare_report, new_path, report
from .worlds import Item

BLUE = "#78B8FF"
PANEL = "#111F31"
RED = "#FF897D"
TABS = ("Live", "History", "Compare", "Replay")


def label(row):
    return row["planner"] + " + " + LOCAL.get(row["drive"], row["drive"])


class Player:
    """Drive a separate visual scene with recorded poses. Never step the active fleet."""

    def __init__(self, data, low):
        self.data = data
        self.times = [r[0] for r in data["tracks"][0]]
        self.end = self.times[-1]
        self.at = 0.0
        self.play = False
        self.speed = 25 if self.end > 50 else 1
        cfg = data["config"].copy()
        cfg.update(vision=False, mode="classic")
        self.s = Fleet(items=[Item(**it) for it in data["items"]], **cfg)
        self.render = mj.Renderer(
            self.s.m, 338 if low else 546, 520 if low else 840, max_geom=2500
        )
        self.low = low
        self.view = 0
        self.offset = 0.0
        self.pitch = 0.0
        self.zoom = 1.0
        # Record when a brush first passed each spot, using the measured clear count.
        self.cleared = np.full(len(self.s.dirt), float("inf"))
        left = len(self.cleared)
        for pair in zip(*data["tracks"], strict=True):
            for r in pair:
                while r[10] < left:
                    idx = np.argmin(
                        np.where(
                            np.isfinite(self.cleared),
                            np.inf,
                            np.square(self.s.dirt - r[1:3]).sum(axis=1),
                        )
                    )
                    self.cleared[idx] = r[0]
                    left -= 1

    def close(self):
        self.render.close()
        self.s.close()

    def frame(self):
        s = self.s
        idx = max(0, bisect_right(self.times, self.at) - 1)
        s.d.time = self.times[idx]
        s.present[:] = self.cleared > s.d.time
        s.move_props(s.d.time)
        for a, rows in zip(s.units, self.data["tracks"]):
            r = rows[idx]
            x, y, yaw = r[1:4]
            n = a.index * 9
            a.pose = (x, y, yaw)
            a.angle = s.d.time * 9.8
            a.battery = r[7]
            s.d.qpos[n : n + 2] = x, y
            s.d.qpos[n + 3 : n + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        s.sync()
        s.visuals()
        mj.mj_forward(s.m, s.d)
        self.render.update_scene(
            s.d, camera=Console.camera(self), scene_option=s.rgb_opt
        )
        self.render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = not self.low
        for j, rows in enumerate(self.data["tracks"]):
            col = (0.1, 0.54, 1, 1) if j else (0.02, 0.69, 0.52, 1)
            path = rows[max(idx - 120, 0) : idx + 1]
            for a, b in zip(path, path[1:]):
                marker(
                    self.render.scene, (*a[1:3], 0.018), (*b[1:3], 0.018), 0.024, col
                )
        return Image.fromarray(self.render.render()).resize(
            (840, 546), Image.Resampling.BILINEAR
        ), idx


class Insights:
    def __init__(self):
        self.page = "Live"
        self.player = None
        self.index = []
        self.start = 0
        self.selected = 0
        self.suite = "drive"
        self.results = {}
        self.saved = None
        self.busy = False
        self.progress = None
        self.problem = ""
        self.cancel = threading.Event()
        self.lastpaint = 0
        self.fps = 0.0
        self.rate = 0.0
        self.wall = time.perf_counter()
        self.clock = 0.0
        self.frames = 0

    def close(self):
        if self.player:
            self.player.close()
            self.player = None

    def enter(self, u, page):
        if page != "Live":
            u.running = False
        if page != "Replay":
            self.close()
        self.page = page
        u.panel = "insights"
        u.drag = None
        if page == "History":
            self.index = history()
            self.start = self.selected = 0
        u.s.keys.clear()

    def archive(self, s):
        if not s.tick:
            raise ValueError("Start the mission first")
        key = (id(s), s.tick)
        if not self.saved or self.saved[:2] != key:
            data = capture(s)
            self.saved = (*key, store_record(data))
        return self.saved[-1]

    def finish(self, u):
        u.running = False
        try:
            self.archive(u.s)
            u.flash("Mission archived   /   Open Insights for replay and reports")
        except (ValueError, OSError) as ex:
            u.flash("Archive error  " + str(ex))

    def launch(self, u):
        if self.busy:
            return
        cfg = u.s.config()
        items = deepcopy(u.s.items)
        suite = self.suite
        self.cancel.clear()
        self.problem = ""
        self.busy = True
        self.progress = (0, "Preparing", 0.0)

        def update(i, key, f):
            self.progress = (i, key, f)

        def worker():
            try:
                rows = bench(cfg, items, suite, update, self.cancel)
                if rows:
                    path = new_path("Benchmark-" + suite, "csv")
                    write_csv(path, rows)
                    self.results[suite] = rows
                if self.cancel.is_set():
                    self.problem = "Stopped. Finished trials are available in History."
            except Exception as ex:
                self.problem = "Benchmark error  " + str(ex)[:80]
            finally:
                self.busy = False

        threading.Thread(target=worker, name="RoverLab benchmark", daemon=True).start()

    def getrows(self):
        if self.suite in self.results:
            return self.results[self.suite]
        with (ROOT / "docs" / (self.suite + "-results.csv")).open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ("seconds", "distance_m", "coverage_pct"):
                r[k] = float(r[k])
            r["contacts"] = int(r["contacts"])
        return rows

    def play_record(self, u, track):
        self.close()
        self.player = Player(read(track), u.low)
        self.enter(u, "Replay")
        self.player.play = True

    def action(self, u, k):
        s = u.s
        if u.panel != "insights":
            if not u.panel and k in ("charts", "t", "i"):
                self.enter(u, "Live")
                return True
            return False
        if k == "escape":
            self.close()
            u.panel = ""
        elif k in TABS:
            if k == "Replay" and self.player is None:
                if self.page == "History" and self.index:
                    self.play_record(u, self.index[self.selected][1])
                elif s.tick:
                    self.play_record(u, self.archive(s))
                elif history():
                    self.play_record(u, history()[0][1])
            else:
                self.enter(u, k)
        elif k == "folder":
            Path("runs").mkdir(exist_ok=True)
            if os.name == "nt":
                os.startfile(str(Path("runs").resolve()))
            else:
                u.flash(str(Path("runs").resolve()))
        elif k == "training":
            u.running = False
            u.panel = "training"
        elif k == "archive":
            self.archive(s)
            u.flash("Saved to mission history")
        elif k == "report":
            u.flash("Saved " + str(report(capture(s))))
        elif k == "raw":
            from .ui import export

            u.flash("Saved " + str(export(s)))
        elif k == "go" or (k == "space" and self.page == "Live"):
            if s.done:
                u.flash("Return to the 3D view and reset for another mission")
            else:
                u.running = not u.running
        elif k == "rate":
            rates = [1, 3, 10, 25, 60]
            u.rate = rates[(rates.index(u.rate) + 1) % len(rates)]
        elif k in ("next", "prev"):
            self.start = max(
                0,
                min(
                    8 * ((len(self.index) - 1) // 8),
                    self.start + (8 if k == "next" else -8),
                ),
            )
            self.selected = self.start
        elif k.startswith("row/"):
            self.selected = int(k[4:])
        elif k in ("record-pdf", "record-csv") and self.index:
            data = read(self.index[self.selected][1])
            path = (
                report(data)
                if k == "record-pdf"
                else replay_csv(new_path("Telemetry", "csv"), data)
            )
            u.flash("Saved " + str(path))
        elif k in ("drive-suite", "route-suite") and not self.busy:
            self.suite = k.split("-")[0]
            self.problem = ""
        elif k == "runbench":
            if self.busy:
                self.cancel.set()
            else:
                self.launch(u)
        elif k == "compared-pdf":
            u.flash("Saved " + str(compare_report(self.getrows())))
        elif k == "compared-csv":
            u.flash(
                "Saved " + str(write_csv(new_path("Compare", "csv"), self.getrows()))
            )
        elif k.startswith("trial/"):
            r = self.getrows()[int(k[6:])]
            path = next((p for info, p in history() if info["id"] == r["id"]), None)
            if path:
                self.play_record(u, path)
            else:
                u.flash("Replay file unavailable")
        elif self.player:
            p = self.player
            if k in ("space", "play"):
                if p.at >= p.end:
                    p.at = 0.0
                p.play = not p.play
            elif k == "rewind":
                p.at = 0.0
            elif k == "speed":
                values = [1, 5, 10, 25, 60]
                p.speed = values[(values.index(p.speed) + 1) % len(values)]
            elif k == "angle":
                p.view = 3 - p.view
        return True

    def seek(self, x, y):
        if self.player and 46 < x < 1250 and 669 < y < 714:
            self.player.at = self.player.end * min(1, max(0, (x - 54) / 1188))
            return True
        return False

    def draw(self, u):
        txt = u.text
        btn = u.btn
        txt(38, 43, "RoverLab", 24, TEXT, True)
        txt(179, 44, "INSIGHTS", 15, MINT, True)
        for j, k in enumerate(TABS):
            btn(344 + j * 139, 24, 130, k, k, self.page == k)
        btn(964, 24, 151, "folder", "Open runs")
        btn(1125, 24, 134, "escape", "Back   Esc")
        u.draw.line((36, 87, 1260, 87), EDGE)
        {
            "Live": self.live,
            "History": self.past,
            "Compare": self.compare,
            "Replay": self.playback,
        }[self.page](u)

    def live(self, u):
        s = u.s
        t = u.text
        b = u.btn
        t(
            40,
            126,
            f"{s.scene}    /    {s.robots} rover"
            + ("s" if s.robots > 1 else "")
            + "    /    "
            + s.planner
            + " + "
            + LOCAL[s.pilot.mode],
            20,
            TEXT,
            True,
        )
        t(
            1250,
            126,
            f"{self.fps:.0f} FPS    /    {self.rate:.1f}x actual    /    {s.d.time:,.1f} s simulated",
            15,
            GRAY,
            True,
            "rm",
        )
        for i, (title, value) in enumerate(
            [
                ("TEAM COVERAGE", f"{100 * s.grid.cleaned / s.grid.count:.1f}%"),
                ("TOTAL DISTANCE", f"{sum(a.path for a in s.units):.1f} m"),
                ("REPLANS", sum(a.replans for a in s.units)),
                ("CONTACTS", s.contacts),
            ]
        ):
            x = 39 + 308 * i
            u.box((x, 161, x + 295, 258), PANEL, 12, EDGE)
            t(x + 20, 186, title, 12, GRAY, True)
            t(
                x + 20,
                226,
                value,
                29,
                RED if i == 3 and value else MINT if i == 0 else TEXT,
                True,
            )
        for j, (name, col, scale, unit) in enumerate(
            [
                ("Share of floor cleaned", 22, s.grid.count, "%"),
                ("Battery", 13, 100, "%"),
                ("Bin fill", 14, 100, "%"),
                ("Drive speed", 4, 0.45, " m/s"),
            ]
        ):
            x = 40 + 617 * (j % 2)
            y = 278 + 212 * (j // 2)
            u.box((x, y, x + 601, y + 196), PANEL, 11, EDGE)
            t(x + 20, y + 28, name, 17, TEXT, True)
            for i in range(5):
                py = y + 55 + i * 28
                u.draw.line((x + 56, py, x + 576, py), EDGE)
                t(
                    x + 44,
                    py,
                    f"{100 - 25 * i}" if unit == "%" else f"{0.45 * (1 - i / 4):.2f}",
                    11,
                    GRAY,
                    False,
                    "rm",
                )
            for a, c in zip(s.units, [MINT, BLUE]):
                rows = a.history
                val = abs(rows[-1][col]) if rows else (100 if col == 13 else 0)
                value = f"{val * 100 / scale:.1f}%" if unit == "%" else f"{val:.2f} m/s"
                t(
                    x + 422 + 153 * a.index,
                    y + 28,
                    f"R0{a.index + 1}   {value}",
                    14,
                    c,
                    True,
                    "rm",
                )
                if len(rows) > 1:
                    step = max(1, len(rows) // 500)
                    idx = list(range(0, len(rows) - 1, step)) + [len(rows) - 1]
                    points = [
                        (
                            x + 56 + 520 * i / (len(rows) - 1),
                            y + 167 - 112 * min(1, abs(rows[i][col]) / scale),
                        )
                        for i in idx
                    ]
                    u.draw.line(points, c, 2)
            t(x + 56, y + 181, "0 s", 11, GRAY)
            t(x + 576, y + 181, f"{s.d.time:,.0f} s", 11, GRAY, False, "rm")
        for j, (k, title) in enumerate(
            [
                ("go", "Pause" if u.running else "Start"),
                ("rate", f"{u.rate}x speed"),
                ("archive", "Archive"),
                ("raw", "Full CSV"),
                ("report", "PDF report"),
                ("training", "SAC training"),
            ]
        ):
            b(40 + 205 * j, 737, 192, k, title, primary=j == 0, h=43)

    def past(self, u):
        t = u.text
        b = u.btn
        t(41, 135, "Mission history", 25, TEXT, True)
        t(1252, 136, "Local records and included benchmark runs", 15, GRAY, False, "rm")
        for x, title in zip(
            [66, 320, 512, 822, 963, 1117],
            ["RECORDED", "SCENE", "CONTROLLER", "CLEANED", "DURATION", "STATUS"],
        ):
            t(x, 199, title, 13, GRAY, True)
        for j, (m, file) in enumerate(self.index[self.start : self.start + 8]):
            i = j + self.start
            y = 223 + j * 59
            rect = (40, y, 1256, y + 51)
            u.buttons["row/" + str(i)] = rect
            u.box(
                rect,
                "#10383f" if i == self.selected else PANEL,
                8,
                MINT if i == self.selected else EDGE,
            )
            for x, val in zip(
                [66, 320, 512, 822, 963, 1117],
                [
                    (
                        ("Demo  /  " + m["recorded"][11:])
                        if file.parent == SAMPLES
                        else m["recorded"]
                    ),
                    m["scene"] + "  ·  " + str(m["robots"]) + "R",
                    label(m),
                    f"{m['coverage_pct']:.1f}%",
                    f"{m['seconds']:.1f} s",
                    m["state"].title(),
                ],
            ):
                t(
                    x,
                    y + 25,
                    val,
                    15,
                    MINT if x == 1117 and val == "Complete" else TEXT,
                    x == 512,
                )
        b(40, 731, 110, "prev", "Previous")
        b(162, 731, 87, "next", "Next")
        t(
            270,
            750,
            f"{self.start + 1}–{min(self.start + 8, len(self.index))} of {len(self.index)}",
            15,
            GRAY,
        )
        if self.index:
            b(733, 731, 169, "record-csv", "Replay CSV")
            b(913, 731, 153, "record-pdf", "PDF report")
            b(1078, 731, 177, "Replay", "Watch replay", primary=True)

    def compare(self, u):
        t = u.text
        b = u.btn
        rows = self.getrows()
        top = rows[0]
        t(40, 137, "Controlled trials", 25, TEXT, True)
        b(761, 117, 241, "drive-suite", "Compare controllers", self.suite == "drive")
        b(1013, 117, 244, "route-suite", "Compare planners", self.suite == "route")
        origin = "This session" if self.suite in self.results else "Bundled benchmark"
        t(
            42,
            188,
            f"{origin}    /    {top['scene']}    /    Seed {top['seed']}    /    {top['robots']} rovers    /    RGB and mapping off",
            16,
            GRAY,
        )
        for x, name in zip(
            [64, 350, 773, 931, 1074],
            ["CONTROLLER", "SIMULATION TIME", "DISTANCE", "COVERAGE", "CONTACTS"],
        ):
            t(x, 241, name, 12, GRAY, True)
        high = max(1, max(float(r["seconds"]) for r in rows))
        for j, r in enumerate(rows):
            y = 264 + 70 * j
            u.box((40, y, 1256, y + 61), PANEL, 8, EDGE)
            c = MINT if r["state"] == "complete" and not r["contacts"] else RED
            t(64, y + 30, label(r), 16, TEXT, True)
            u.box(
                (350, y + 26, 350 + max(2, 270 * float(r["seconds"]) / high), y + 35),
                c,
                4,
            )
            t(745, y + 31, f"{r['seconds']:,.1f} s", 15, c, True, "rm")
            t(773, y + 30, f"{r['distance_m']:.1f} m")
            t(
                931,
                y + 30,
                f"{r['coverage_pct']:.1f}%" if c == MINT else r["state"],
                15,
                c,
            )
            t(1104, y + 30, r["contacts"])
            b(1145, y + 11, 92, "trial/" + str(j), "Replay")
        if self.busy:
            i, key, f = self.progress
            t(
                43,
                660,
                f"Running {key}     /     {i} of 5 finished     /     {100 * f:.1f}% cleaned",
                18,
                MINT,
                True,
            )
        else:
            t(
                43,
                651,
                self.problem
                or f"New trials use your {u.s.scene} layout and {u.s.robots} rover(s). Each run starts from rest.",
                16,
                GOLD if self.problem else GRAY,
            )
            t(
                43,
                684,
                "The first trial can take several minutes. You can return to the 3D view while the tests run.",
                14,
                GRAY,
            )
        b(
            40,
            732,
            245,
            "runbench",
            "Stop benchmark" if self.busy else "Run 5 trials",
            primary=True,
            h=44,
        )
        b(862, 732, 190, "compared-csv", "Results CSV", h=44)
        b(1065, 732, 190, "compared-pdf", "Comparison PDF", h=44)

    def playback(self, u):
        p = self.player
        t = u.text
        b = u.btn
        img, i = p.frame()
        u.img.paste(img, (40, 109))
        m = p.data["info"]
        tr = p.data["tracks"]
        u.box((897, 109, 1255, 655), PANEL, 10, EDGE)
        t(921, 149, m["scene"], 24, TEXT, True)
        t(921, 188, label(m), 16, GRAY, True)
        t(921, 242, "TEAM COVERAGE", 13, GRAY, True)
        t(922, 285, f"{tr[-1][i][5] / m['available_cells'] * 100:.1f}%", 31, MINT, True)
        for j, rows in enumerate(tr):
            r = rows[i]
            y = 356 + 119 * j
            c = BLUE if j else MINT
            t(922, y, f"R0{j + 1}    /    " + r[11], 16, c, True)
            t(922, y + 33, f"{r[6]:.1f} m travelled    /    {r[7]:.0f}% power", 15)
            t(922, y + 65, f"{r[12]:,} cells     ·     {r[9]} services", 15, GRAY)
        t(922, 620, "Recorded poses   /   5 Hz", 14, GRAY)
        u.box((54, 688, 1242, 696), EDGE, 4)
        x = 54 + 1188 * min(1, p.at / max(0.01, p.end))
        u.box((54, 688, max(56, x), 696), MINT, 4)
        u.draw.ellipse((x - 8, 684, x + 8, 700), TEXT)
        b(40, 734, 135, "play", "Pause" if p.play else "Play", primary=True, h=42)
        b(187, 734, 116, "rewind", "Restart", h=42)
        b(315, 734, 132, "speed", f"{p.speed}x speed", h=42)
        b(459, 734, 165, "angle", "Overhead" if not p.view else "Facility", h=42)
        t(1243, 753, f"{p.at:,.1f}   /   {p.end:,.1f} s", 18, TEXT, True, "rm")
