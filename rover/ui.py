"""RoverLab Studio. All panels and the native window share one drawing surface."""

import csv
import sys
import time
from copy import deepcopy
from datetime import datetime
from math import cos, sin
from pathlib import Path
from random import Random

import mujoco as mj
import numpy as np
from cleaning_slam_code.console3d import (
    CARD,
    EDGE,
    GOLD,
    GRAY,
    INK,
    MINT,
    MODES,
    TEXT,
    VIEWS,
    Console,
    font,
    marker,
)
from PIL import Image, ImageDraw

from .fleet import Fleet
from .insights import Insights
from .planning import LOCAL, SOLVERS, Router
from .sweep import X, Y, rc
from .worlds import SCENES, SIZES, Item, corridors, preset, valid

W, H = 1296, 816
VIEWS = [*VIEWS, "Robot POV"]
RATES = (1, 3, 10, 25, 60)
AQUA = "#113C42"
BLUE = "#76B6FF"
PANEL = "#112033"
RED = "#FF897D"
CHECKPOINT = Path("runs/fleet.json")


def export(s):
    path = Path("runs") / (
        s.scene.replace(" ", "_")
        + "-"
        + s.pilot.mode
        + datetime.now().strftime("-%Y%m%d-%H%M%S-%f.csv")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(
            "time_s x_m y_m yaw_rad measured_v measured_w requested_v requested_w policy_v policy_w nearest_beam_m cleaned_cells path_m battery_pct bin_pct services positive_frames particles_left state controller".split()
            + (
                "robot planner own_cells replans yields".split()
                if isinstance(s, Fleet)
                else []
            )
        )
        if isinstance(s, Fleet):
            for pair in zip(*(a.history for a in s.units), strict=True):
                out.writerows(pair)
        else:
            out.writerows(s.history)
    return path


def paint(scene, s, lidar, view):
    t = s.pilot
    if view not in (2, 4):
        trail = t.trail[-181:]
        for a, b in zip(trail, trail[1:]):
            marker(scene, (*a, 0.013), (*b, 0.013), 0.021, (0.01, 0.63, 0.50, 1))
        points = [s.pose[:2], *t.route]
        for a, b in zip(points, points[1:]):
            marker(scene, (*a, 0.019), (*b, 0.019), 0.014, (0.12, 0.35, 0.86, 0.82))
        if t.route or t.spot:
            x, y = t.spot if t.spot else t.route[-1]
            for j in range(16):

                def at(k):
                    return (
                        x + 0.161 * cos(k * np.pi / 8),
                        y + 0.161 * sin(k * np.pi / 8),
                        0.022,
                    )

                marker(scene, at(j), at(j + 1), 0.019, (1, 0.54, 0.06, 0.99))
    if lidar:
        x, y, yaw = s.pose
        for a, d in zip(s.angles + yaw, s.scan):
            hit = (x + d * cos(a), y + d * sin(a), 0.18)
            marker(scene, (x, y, 0.18), hit, 0.004, (0.04, 0.81, 0.87, 0.36))
            if d < 7.99:
                marker(scene, hit, (*hit[:2], 0.195), 0.02, (1, 0.36, 0.06, 0.9))


class Studio(Console):
    def __init__(self, s, low=False):
        super().__init__(s, low)
        self.low = low
        self.insights = Insights()
        self.shadows = not low
        self.panel = ""
        self.layer = "Coverage"
        self.drag = None
        self.notice = ""
        self.until = 0
        self.pending = None
        self.replay = False
        self.closing = False

    def close(self):
        self.insights.close()
        self.s.close()
        self.render.close()

    def swap(self, s):
        self.close()
        self.insights.saved = None
        low = self.low
        self.render = mj.Renderer(
            s.m, 390 if low else 624, 600 if low else 960, max_geom=2500
        )
        self.closing = False
        self.s = s
        self.running = False
        self.panel = ""
        self.drag = None
        self.offset = self.pitch = 0
        self.zoom = 1.0

    def restart(self, **changes):
        cfg = self.s.config()
        if "scene" not in changes:
            cfg["items"] = self.s.items
        cfg.update(changes)
        self.swap(type(self.s)(**cfg))

    def flash(self, msg):
        self.notice = msg
        self.until = time.monotonic() + 3.5

    def text(self, x, y, label, size=15, col=TEXT, bold=False, anchor="lm"):
        self.draw.text(
            (x, y), str(label), font=font(size, bold), fill=col, anchor=anchor
        )

    def box(self, rect, color=CARD, r=8, edge=None):
        self.draw.rounded_rectangle(rect, r, fill=color, outline=edge)

    def btn(self, x, y, w, key, label, on=False, primary=False, h=36):
        rect = (x, y, x + w, y + h)
        self.buttons[key] = rect
        self.box(
            rect, MINT if primary else AQUA if on else CARD, 8, MINT if on else EDGE
        )
        self.text(
            x + w / 2,
            y + h / 2,
            label,
            14,
            INK if primary else MINT if on else TEXT,
            True,
            "mm",
        )

    def map(self):
        s = self.s
        t = s.pilot
        g = s.grid
        pixels = np.zeros((*g.safe.shape, 3), np.uint8)
        pixels[:] = [11, 22, 35]
        if self.layer == "Coverage":
            pixels[g.gap <= 0] = [62, 80, 101]
            pixels[g.safe] = [33, 65, 81]
            pixels[g.heat > 0] = [30, 156, 141]
            pixels[g.heat >= 11] = [70, 217, 177]
        else:
            m = s.mapper.map
            grid = m.grid
            iy = np.clip(((Y - m.origin[1]) / m.res).astype(int), 0, grid.shape[0] - 1)
            ix = np.clip(((X - m.origin[0]) / m.res).astype(int), 0, grid.shape[1] - 1)
            z = grid[iy, ix]
            pixels[z < -0.05] = [33, 65, 81]
            pixels[z > 0.09] = [147, 195, 226]
        if isinstance(s, Fleet):
            if self.layer == "Coverage" and s.robots == 2:
                b = s.units[1]
                pixels[b.zone & (g.heat == 0)] = [37, 56, 99]
                pixels[b.zone & (g.heat > 0)] = [66, 134, 207]
            if s.fog:
                pixels[~s.survey.seen] = [6, 13, 23]
        self.img.paste(
            Image.fromarray(pixels[::-1]).resize((266, 222), Image.Resampling.NEAREST),
            (995, 270),
        )

        def xy(p):
            return 1128 + 22 * p[0], 381 - 22 * p[1]

        if self.layer == "Occupancy" and len(t.trail) > 1:
            self.draw.line([xy(p) for p in t.trail], MINT, 2)
        if self.layer == "Coverage":
            for p in s.dirt[s.present]:
                if getattr(s, "fog", False) and not s.survey.seen[rc(p)]:
                    continue
                x, y = xy(p)
                self.draw.ellipse((x - 2, y - 2, x + 2, y + 2), GOLD)
        if isinstance(s, Fleet):
            for a in s.units:
                col = BLUE if a.index else MINT
                x, y = xy(a.dock)
                self.draw.rectangle((x - 4, y - 4, x + 4, y + 4), outline=col, width=2)
                if a is not t:
                    x, y = xy(a.pose)
                    self.draw.ellipse((x - 5, y - 5, x + 5, y + 5), col, TEXT)
                    if a.route and not s.fog:
                        self.draw.line([xy(a.pose), *[xy(p) for p in a.route]], col, 1)
                if a.estimate is not None and self.layer == "Occupancy":
                    x, y = xy(a.estimate)
                    self.draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=GOLD)
            if s.hazard:
                x, y = xy(s.hazard)
                self.draw.ellipse(
                    (x - 14, y - 14, x + 14, y + 14), outline=RED, width=3
                )
        if t.route and not getattr(s, "fog", False):
            self.draw.line([xy(s.pose), *[xy(p) for p in t.route]], BLUE, 2)
        if t.spot:
            x, y = xy(t.spot)
            self.draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=GOLD, width=2)
        x, y = xy(s.pose)
        a = s.pose[2]
        self.draw.ellipse((x - 5, y - 5, x + 5, y + 5), TEXT, INK)
        self.draw.line((x, y, x + 10 * cos(a), y - 10 * sin(a)), TEXT, 2)

    def fleet_bar(self):
        s = self.s
        btn = self.btn
        txt = self.text
        txt(212, 35, "FLEET   /   05", 14, MINT, True)
        btn(345, 15, 151, "scenes", s.scene + "   ")
        self.draw.polygon([(474, 31), (484, 31), (479, 37)], MINT)
        btn(505, 15, 119, "editor", "Edit layout")
        btn(634, 15, 93, "charts", "Insights")
        btn(741, 15, 120, "lab", "AI lab", True)
        txt(888, 34, "ROUTE", 12, GRAY, True)
        btn(943, 15, 115, "route", s.planner)
        txt(1081, 34, "DRIVE", 12, GRAY, True)
        btn(1132, 15, 145, "drive", LOCAL[s.pilot.mode])
        for a in s.units:
            x = 18 + a.index * 202
            col = BLUE if a.index else MINT
            rect = x, 86, x + 191, 155
            self.box(rect, INK, 9, col if a is s.pilot else EDGE)
            self.buttons["focus" + str(a.index)] = rect
            txt(x + 14, 106, "R0" + str(a.index + 1), 15, col, True)
            txt(
                x + 177,
                106,
                "RECALLED" if a.offline else "MANUAL" if a.manual else a.state,
                13,
                GOLD if a.service else TEXT,
                True,
                "rm",
            )
            txt(x + 14, 134, f"{a.battery:.0f}% power", 13, GRAY)
            txt(x + 176, 134, f"{a.wash:,} cells", 13, col, True, "rm")
        self.box((815, 131, 941, 165), INK)
        txt(878, 148, f"{s.d.time:,.1f} s", 14, TEXT, True, "mm")
        if s.pilot.service:
            self.box((18, 163, 209, 196), INK)
            txt(31, 180, "Dock  /  " + s.pilot.service, 14, GOLD, True)

    def overlay(self):
        s = self.s
        scene = self.render.scene
        if self.view in (2, 4):
            return

        def ring(p, r, color, z):
            for j in range(24):

                def pos(k):
                    return (
                        p[0] + r * cos(np.pi * k / 12),
                        p[1] + r * sin(np.pi * k / 12),
                        z,
                    )

                marker(scene, pos(j), pos(j + 1), 0.018, color)

        for a in s.units:
            col = (0.10, 0.55, 1.0, 1.0) if a.index else (0.01, 0.79, 0.54, 1.0)
            if a.offline and a.done:
                continue
            ring(a.pose, 0.282, col, 0.027)
            if a is not s.pilot:
                trail = a.trail[-130:]
                for p, q in zip(trail, trail[1:]):
                    marker(scene, (*p, 0.012), (*q, 0.012), 0.018, col)
        if s.hazard:
            ring(s.hazard, s.hazard[2], (1, 0.1, 0.06, 1), 0.038)

    def lab(self):
        s = self.s
        txt = self.text
        btn = self.btn
        for x, w in [(42, 746), (810, 445)]:
            self.box((x, 113, x + w, 738), PANEL, 14, EDGE)
        txt(72, 151, "Global route", 20, TEXT, True)
        txt(
            750,
            152,
            f"{sum(u.router.calls for u in s.units)} requests",
            14,
            GRAY,
            False,
            "rm",
        )
        for j, k in enumerate(SOLVERS):
            btn(72 + j * 137, 185, 127, "plan/" + k, k, s.planner == k)
        txt(72, 256, "Local controller", 20, TEXT, True)
        for j, (k, name) in enumerate(LOCAL.items()):
            btn(72 + j * 137, 290, 127, "policy/" + k, name, s.pilot.mode == k)
        txt(
            72,
            358,
            "Changes apply to the team. Each robot tracks its own route.",
            15,
            GRAY,
        )
        self.draw.line((72, 386, 751, 386), EDGE)
        txt(72, 421, "Survey & sensing", 20, TEXT, True)
        for j, (key, name, label) in enumerate(
            [
                (
                    "explore",
                    "Explore",
                    "Scout visible frontiers before continuing the sweep.",
                ),
                (
                    "noise",
                    "Sensor noise",
                    "Perturb range readings and odometry. Match scans.",
                ),
                (
                    "fog",
                    "Fog of war",
                    "Hide unobserved cells and dirt on the side map.",
                ),
            ]
        ):
            y = 464 + j * 56
            btn(72, y - 17, 156, key, name, getattr(s, key))
            txt(248, y, label, 15)
        seen = 100 * np.count_nonzero(s.survey.seen & s.grid.safe) / s.grid.count
        txt(
            72,
            640,
            f"{seen:.1f}% surveyed    /    {s.survey.updates:,} scans    /    {s.survey.corrections} pose corrections",
            15,
            MINT,
            True,
        )
        btn(72, 675, 197, "training", "Training history")
        btn(592, 675, 158, "escape", "Done", primary=True)
        txt(840, 151, "Fleet dispatch", 20, TEXT, True)
        btn(840, 185, 181, "one", "Single robot", s.robots == 1)
        btn(1032, 185, 192, "two", "Two robots", s.robots == 2)
        txt(840, 250, "Changing team size starts a new run.", 15, GOLD)
        for a in s.units:
            y = 285 + 138 * a.index
            self.box((840, y, 1224, y + 122), INK, 9)
            col = MINT if a.index == 0 else BLUE
            txt(
                856,
                y + 25,
                f"R0{a.index + 1}    /    " + ("OFFLINE" if a.offline else a.state),
                15,
                col,
                True,
            )
            txt(1207, y + 25, f"{a.path:.1f} m", 15, TEXT, True, "rm")
            txt(
                856,
                y + 57,
                f"{a.wash:,} cells     {a.stops} services     {a.replans} replans",
                15,
            )
            error = (
                0
                if a.estimate is None
                else np.linalg.norm(a.estimate[:2] - a.previous[:2])
            )
            txt(
                856,
                y + 91,
                f"Pose error {error * 100:.1f} cm     /     {a.delays} yields",
                14,
                GRAY,
            )
        txt(
            840,
            580,
            f"{s.reassigned} reassignments    /    {sum(a.router.fallbacks for a in s.units)} A* fallbacks",
            15,
            GRAY,
        )
        txt(840, 625, "Select a rover card in the main view.", 15, GRAY)
        if s.robots == 2:
            btn(
                840,
                671,
                384,
                "recall",
                f"Recall R0{s.pilot.index + 1} and reassign work",
            )

    def training(self):
        path = Path("runs/sac/training.csv")
        live = path.exists()
        if not live:
            path = Path(__file__).resolve().parents[1] / "docs/sac-training.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if not rows:
            self.text(70, 180, "Waiting for the first checkpoint")
            return
        self.text(
            64,
            126,
            ("Local log" if live else "Bundled training log")
            + "   /   Soft Actor-Critic    /    "
            + rows[-1]["step"]
            + " steps",
            18,
            MINT,
            True,
        )
        for i, (key, title, col) in enumerate(
            [
                ("mean_return", "Mean training return", MINT),
                ("success", "Training success (%)", BLUE),
                ("eval_goals", "Validation goals out of 16", MINT),
                ("eval_collisions", "Validation collisions out of 16", GOLD),
            ]
        ):
            x = 62 + 601 * (i % 2)
            y = 164 + 281 * (i // 2)
            self.box((x, y, x + 571, y + 260), PANEL, 11, EDGE)
            vals = [float(r[key]) * (100 if key == "success" else 1) for r in rows]
            lo = min(0, min(vals))
            hi = (
                max(1, max(vals))
                if key == "mean_return"
                else 100
                if key == "success"
                else 16
            )
            self.text(x + 22, y + 30, title, 17, TEXT, True)
            self.text(x + 541, y + 30, f"{vals[-1]:.1f}", 18, col, True, "rm")
            for j in range(5):
                h = y + 62 + j * 40
                self.draw.line((x + 65, h, x + 541, h), EDGE)
                self.text(
                    x + 51, h, f"{hi - (hi - lo) * j / 4:.1f}", 12, GRAY, False, "rm"
                )
            pts = [
                (
                    x + 65 + 476 * int(r["step"]) / int(rows[-1]["step"]),
                    y + 222 - 160 * (v - lo) / (hi - lo),
                )
                for r, v in zip(rows, vals)
            ]
            self.draw.line(pts, col, 3)
            for u, v in pts:
                self.draw.ellipse((u - 3, v - 3, u + 3, v + 3), col)
            self.text(x + 65, y + 242, "0", 12, GRAY)
            self.text(
                x + 541, y + 242, rows[-1]["step"] + " steps", 12, GRAY, False, "rm"
            )
        self.text(
            64,
            761,
            "Randomized waypoint task    /    Each point summarizes a training block or a fixed validation set.",
            16,
            GRAY,
        )

    def controls(self, k):
        s = self.s
        t = s.pilot
        if k == "escape":
            return False
        if k == "training" and self.panel in ("lab", "charts"):
            self.panel = "training"
            return True
        if self.panel == "recall" and k == "retire":
            s.retire(t.index)
            self.panel = ""
            self.flash("Remaining cells reassigned. Start to continue.")
            return True
        if self.panel == "lab":
            if k.startswith("plan/"):
                s.planner = k[5:]
                for a in s.units:
                    a.router = Router(s.grid, s.planner, s.seed)
                s.replan()
            elif k.startswith("policy/"):
                for a in s.units:
                    a.switch(k[7:])
            elif k in ("one", "two"):
                if s.robots != (1 if k == "one" else 2):
                    if s.history:
                        self.pending = k
                        self.panel = "confirm"
                    else:
                        self.replace(k)
            elif k == "recall":
                self.panel = "recall"
            elif k in ("explore", "fog", "noise"):
                setattr(s, k, not getattr(s, k))
            return True
        if self.panel:
            return False
        if k in ("lab", "drive", "route", "f"):
            self.running = False
            s.keys.clear()
            self.panel = "lab"
        elif k.startswith("focus") or k == "q":
            chosen = int(k[-1]) if k.startswith("focus") else (t.index + 1) % s.robots
            if s.units[chosen].offline:
                self.flash("This rover is in maintenance")
                return True
            if t.manual:
                t.manual = False
                t.route = []
            s.keys.clear()
            s.focus(chosen)
        elif k in ("1", "2", "3", "4", "5"):
            for a in s.units:
                a.switch(["ppo", "ddqn", "classic", "dwa", "sac"][int(k) - 1])
        elif k == "closearea":
            self.closing = not self.closing
        elif k == "fog":
            s.fog = not s.fog
        else:
            return False
        return True

    def dashboard(self):
        s = self.s
        t = s.pilot
        txt = self.text
        btn = self.btn
        self.box((960, 68, W, 748), PANEL, 0)
        self.draw.polygon(
            [(35, 12), (55, 23), (55, 45), (35, 56), (15, 45), (15, 23)], MINT
        )
        self.draw.polygon([(35, 20), (47, 45), (35, 39), (23, 45)], INK)
        txt(69, 34, "RoverLab", 24, TEXT, True)
        if isinstance(s, Fleet):
            self.fleet_bar()
        else:
            txt(212, 35, "STUDIO   /   03", 13, MINT, True)
            btn(365, 15, 169, "scenes", s.scene + "   ")
            self.draw.polygon([(510, 31), (520, 31), (515, 37)], MINT)
            btn(544, 15, 127, "editor", "Edit layout")
            btn(681, 15, 82, "charts", "Charts")
            txt(776, 34, "CONTROLLER", 12, GRAY, True)
            for n, (key, name) in enumerate(MODES.items()):
                btn(895 + n * 128, 15, 120, key, name, t.mode == key)
            self.box((18, 86, 263, 124), INK)
            state = "MANUAL" if t.manual and not t.done else t.state
            c = (
                RED
                if t.state in ("CONTACT", "STOPPED", "EMPTY")
                else GOLD
                if t.service
                else MINT
            )
            self.draw.ellipse((31, 100, 41, 110), c)
            txt(52, 105, state, 14, c, True)
            txt(248, 105, f"{s.d.time:,.1f} s", 14, TEXT, False, "rm")
            if t.service:
                self.box((18, 131, 227, 163), INK)
                txt(32, 147, "Dock  /  " + t.service, 14, GOLD, True)
        btn(815, 86, 126, "light", s.light + " light", s.light != "Day")
        txt(985, 102, "FLOOR COVERAGE", 13, GRAY, True)
        fraction = s.grid.cleaned / s.grid.count
        txt(1271, 101, f"{fraction * 100:.1f}%", 24, MINT, True, "rm")

        def meter(x, y, w, p, c):
            self.box((x, y, x + w, y + 7), EDGE, 4)
            if p > 0:
                self.box((x, y, x + max(3, w * p), y + 7), c, 4)

        meter(986, 125, 284, fraction, MINT)
        for x, key, p, col in [
            (986, "Battery", t.battery, MINT if t.battery > 30 else GOLD),
            (1138, "Bin", t.bin, GOLD if t.bin > 80 else BLUE),
        ]:
            txt(x, 165, key, 15)
            txt(x + 131, 165, f"{p:.0f}%", 15, col, True, "rm")
            meter(x, 185, 132, p / 100, col)
        for j, key in enumerate(["Coverage", "Occupancy"]):
            btn(984 + j * 147, 218, 139, key, key, self.layer == key, h=34)
        self.map()
        txt(
            1128,
            514,
            "Click floor to close for 22 s"
            if self.closing
            else "Click the map to set a target",
            14,
            RED if self.closing else GRAY,
            False,
            "mm",
        )
        self.draw.line((985, 537, 1270, 537), EDGE)
        if s.frame is not None:
            im = s.frame.copy()
            im[s.mask] = [255, 162, 41]
            self.img.paste(Image.fromarray(im), (985, 555))
        else:
            self.box((985, 555, 1097, 627), INK)
            txt(1041, 591, "RGB" if s.vision else "OFF", 14, GRAY, True, "mm")
        txt(1115, 566, "FLOOR CAMERA", 12, GRAY, True)
        txt(
            1115,
            591,
            "Deep clean" if s.boost else "Scanning" if s.vision else "Disabled",
            17,
            GOLD if s.boost else MINT,
            True,
        )
        txt(
            1115,
            617,
            f"{len(s.dirt) - sum(s.present)} / {len(s.dirt)} spots cleared",
            14,
        )
        for j, (k, v) in enumerate(
            [
                ("Path", f"{t.path:.1f} m"),
                ("Speed", f"{s.vel[0]:.2f} m/s"),
                ("Services", t.stops),
                ("Contacts", s.contacts),
            ]
        ):
            x = 985 + (j % 2) * 153
            y = 663 + (j // 2) * 44
            txt(x, y, k, 14, GRAY)
            txt(x + 132, y, v, 14, TEXT, True, "rm")
        if isinstance(s, Fleet):
            btn(
                18,
                637,
                140,
                "closearea",
                "Cancel closure" if self.closing else "Close lane",
                self.closing,
            )
            btn(168, 637, 112, "fog", "Fog of war", s.fog)
            if s.hazard:
                txt(
                    306,
                    655,
                    f"Reopening in {s.expires - s.d.time:.1f} s",
                    15,
                    RED,
                    True,
                )
            if s.done:
                self.box((651, 637, 940, 674), INK)
                txt(
                    794,
                    655,
                    "ALL DOCKED"
                    if all(a.state == "COMPLETE" for a in s.units)
                    else "MISSION HALTED",
                    15,
                    MINT,
                    True,
                    "mm",
                )
        txt(21, 720, VIEWS[self.view] + " camera", 15, TEXT, True)
        txt(
            217,
            720,
            "W / S   Drive       A / D   Steer       Space   Pause"
            if t.manual
            else "Mission highlights     /     Variable playback speed"
            if self.replay
            else "Drag to orbit      /      Scroll to zoom      /      Space to pause",
            14,
            GRAY,
        )
        txt(
            939,
            720,
            f"{s.grid.cleaned:,} / {s.grid.count:,} cells",
            14,
            MINT,
            True,
            "rm",
        )
        buttons = [
            (
                "space",
                ("New run" if isinstance(s, Fleet) else "Replay")
                if getattr(s, "done", t.done)
                else "Pause"
                if self.running
                else "Start",
                112,
            ),
            ("step", "Step", 70),
            ("reset", "Reset", 81),
            ("rate", f"{self.rate}x speed", 106),
            ("camera", "Camera  >", 116),
            ("lidar", "LiDAR", 86),
            ("manual", "Auto" if t.manual else "Manual", 105),
            ("settings", "Settings", 107),
            ("save", "Save", 79),
            ("load", "Load", 79),
            ("csv", "Export CSV", 124),
            ("help", "?", 49),
        ]
        x = 17
        for key, label, w in buttons:
            btn(
                x,
                763,
                w,
                key,
                label,
                key == "lidar" and self.lidar or key == "manual" and t.manual,
                key == "space",
                39,
            )
            x += w + 12

    def frame(self):
        self.img = Image.new("RGB", (W, H), INK)
        self.draw = ImageDraw.Draw(self.img)
        self.buttons = {}
        if self.panel == "insights":
            self.insights.draw(self)
        elif self.panel:
            self.dialog()
        else:
            camera = (
                getattr(self.s.pilot, "prefix", "") + "driver"
                if self.view == 4
                else self.camera()
            )
            self.render.update_scene(self.s.d, camera=camera, scene_option=self.opt)
            self.render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.shadows
            paint(self.render.scene, self.s, self.lidar, self.view)
            if isinstance(self.s, Fleet):
                self.overlay()
            rgb = Image.fromarray(self.render.render())
            self.img.paste(rgb.resize((960, 624), Image.Resampling.BILINEAR), (0, 68))
            self.dashboard()
        if self.notice and time.monotonic() < self.until:
            self.box((100, 632, 860, 678), INK, 10, MINT)
            self.text(480, 655, self.notice[:88], 15, MINT, True, "mm")
        return self.img

    def dialog(self):
        txt = self.text
        btn = self.btn
        s = self.s
        txt(41, 45, "RoverLab   /   Studio", 17, MINT, True)
        txt(
            278,
            45,
            {
                "editor": "Layout editor",
                "scenes": "Environments",
                "help": "Controls",
                "settings": "Preferences",
                "confirm": "New mission",
                "charts": "Mission charts",
                "lab": "Navigation & fleet",
                "training": "SAC training",
                "recall": "Emergency recall",
            }[self.panel],
            25,
            TEXT,
            True,
        )
        btn(1125, 26, 129, "escape", "Back   Esc")
        self.draw.line((42, 85, 1254, 85), EDGE)
        if self.panel == "lab":
            self.lab()
        elif self.panel == "training":
            self.training()
        elif self.panel == "recall":
            txt(
                648,
                300,
                "Recall rover " + str(s.pilot.index + 1) + " for service?",
                27,
                TEXT,
                True,
                "mm",
            )
            txt(
                648,
                361,
                "It will return to its berth. Its teammate will take over unfinished cells.",
                18,
                GRAY,
                False,
                "mm",
            )
            btn(415, 440, 200, "escape", "Cancel")
            btn(654, 440, 230, "retire", "Recall & reassign", primary=True)
        elif self.panel == "charts":
            if isinstance(s, Fleet):
                btn(886, 26, 210, "training", "Training history")
            self.charts()
        elif self.panel == "scenes":
            txt(
                45,
                121,
                "Choose a layout to start a new mission. Random generates a fresh layout each time.",
                17,
                GRAY,
            )
            for j, name in enumerate(SCENES):
                x = 44 + (j % 4) * 306
                y = 164 + 299 * (j // 4)
                rect = (x, y, x + 286, y + 277)
                self.box(rect, CARD, 12, MINT if s.scene == name else EDGE)
                self.buttons["scene/" + name] = rect
                self.plan(preset(name, self.seed), name, x + 143, y + 118, 20)
                txt(x + 24, y + 247, name, 18, TEXT, True)
                txt(x + 261, y + 247, "Open  >", 14, MINT, True, "rm")
            txt(974, 513, "12 x 10 m", 25, MINT, True)
            txt(974, 562, "Start with Custom lab", 17)
            txt(974, 591, "for an empty floor.", 17)
            txt(974, 648, "Next seed   /   " + str(self.seed), 15, GRAY)
        elif self.panel == "editor":
            self.plan(self.items, s.scene, 456, 428, 60, True)
            txt(870, 128, "FURNITURE", 14, GRAY, True)
            txt(1245, 128, f"{len(self.items)} / 48", 15, MINT, True, "rm")
            for j, k in enumerate(SIZES):
                btn(
                    867 + 193 * (j % 2),
                    154 + 46 * (j // 2),
                    184,
                    "add/" + k,
                    k,
                    self.tool == k,
                )
            btn(867, 492, 184, "select", "Select / move", not self.tool)
            btn(1060, 492, 184, "rotate", "Rotate  90°", bool(self.tool and self.rot))
            btn(867, 538, 184, "delete", "Remove")
            btn(1060, 538, 184, "undo", "Undo")
            btn(867, 584, 184, "scatter", "Scatter crates")
            btn(1060, 584, 184, "clear", "Clear all")
            txt(869, 668, "Applying starts a new mission.", 16, GOLD)
            btn(867, 704, 377, "apply", "Apply layout", primary=True, h=44)
            txt(
                98,
                105,
                "Click to place   /   Drag to move   /   R to rotate   /   Delete to remove",
                16,
                GRAY,
            )
            txt(
                98,
                765,
                "The dock and pedestrian lane are reserved. Objects snap to 10 cm.",
                15,
                GRAY,
            )
        elif self.panel == "settings":
            txt(
                130,
                154,
                "Robot  /  R0" + str(s.pilot.index + 1)
                if isinstance(s, Fleet)
                else "Robot",
                23,
                TEXT,
                True,
            )
            txt(720, 154, "Simulation", 23, TEXT, True)
            t = s.pilot
            for j, (k, v) in enumerate(
                [
                    ("Cruise speed", f"{t.speed:.2f} m/s"),
                    ("Battery size", f"{t.capacity}%"),
                    ("Bin size", f"{t.bin_size}%"),
                ]
            ):
                y = 223 + j * 83
                txt(130, y, k, 18)
                btn(351, y - 20, 54, "minus" + str(j), "-")
                txt(478, y, v, 18, MINT, True, "mm")
                btn(551, y - 20, 54, "plus" + str(j), "+")
            for j, (k, v, on) in enumerate(
                [
                    ("moving", "Pedestrian motion", s.moving),
                    ("shadow", "Shadows", self.shadows),
                    ("quality", "High resolution", not self.low),
                    ("vision", "RGB dirt detection", s.vision),
                ]
            ):
                y = 223 + j * 83
                txt(720, y, v, 18)
                btn(1022, y - 20, 124, k, "On" if on else "Off", on)
            txt(
                130,
                559,
                "Changes take effect immediately. Battery and bin percentages are preserved.",
                16,
                GRAY,
            )
            txt(
                130,
                596,
                "A reserved pedestrian lane stays closed even when motion is off. Custom lab has no pedestrian.",
                16,
                GRAY,
            )
            btn(130, 707, 204, "escape", "Done", primary=True)
        elif self.panel == "confirm":
            txt(648, 303, "Replace the current run?", 30, TEXT, True, "mm")
            txt(
                648,
                363,
                "Load will discard unsaved progress."
                if self.pending == "load"
                else "Save a checkpoint first if you want to keep the current mission.",
                19,
                GRAY,
                False,
                "mm",
            )
            btn(350, 444, 182, "escape", "Cancel")
            if self.pending != "load":
                btn(552, 444, 188, "keep", "Save & restart")
            btn(760, 444, 184, "proceed", "Replace", primary=True)
        else:
            lines = [
                ("Space   /   N", "Start or pause   /   Single step"),
                ("C   /   L", "Change camera   /   Toggle LiDAR rays"),
                ("Drag   /   Scroll", "Orbit or zoom the external camera"),
                (
                    "Tab   /   W A S D",
                    "Switch manual mode   /   Drive and turn while running",
                ),
                ("1   2   3   4   5", "PPO  /  DDQN  /  Geometric  /  DWA  /  SAC")
                if isinstance(s, Fleet)
                else ("1   /   2   /   3", "PPO, DDQN or A*"),
                (
                    "Click map",
                    "Visit that point, then resume the sweep. Start if paused.",
                ),
                (
                    "Coverage",
                    "Gold dots mark dirt. Bright teal and blue mark clean cells.",
                ),
                (
                    "Save   /   Load",
                    "One local checkpoint in runs/fleet.json. Load pauses the robot.",
                ),
                (
                    "Edit layout",
                    "Choose furniture, place it, then drag. Apply resets this mission.",
                ),
                (
                    "R   /   Esc   /   T",
                    "Reset mission   /   Close a panel   /   Insights",
                ),
            ]
            for j, (k, v) in enumerate(lines):
                y = 157 + j * 59
                txt(136, y, k, 18, MINT, True)
                txt(398, y, v, 17)
            txt(
                136,
                754,
                "F opens AI lab. Q selects a rover. Close lane reserves a spot on the map for 22 seconds."
                if isinstance(s, Fleet)
                else "Automatic service recharges the robot and empties its bin.",
                16,
                GRAY,
            )

    def charts(self):
        s = self.s
        rows = s.history
        if not rows:
            self.text(
                W / 2,
                H / 2,
                "Start the robot to record telemetry.",
                24,
                GRAY,
                True,
                "mm",
            )
            return
        end = rows[-1][0]
        self.text(
            59,
            127,
            f"{s.scene}    /    {end:,.1f} s    /    {s.pilot.path:.1f} m travelled",
            19,
            TEXT,
            True,
        )
        self.text(
            1231,
            127,
            f"{s.pilot.stops} dock services     {s.contacts} contacts",
            17,
            GRAY,
            False,
            "rm",
        )
        for j, (label, column, maximum, unit, color) in enumerate(
            [
                ("Cleaned area", 11, s.grid.count, "%", MINT),
                ("Battery", 13, 100, "%", BLUE),
                ("Bin fill", 14, 100, "%", GOLD),
                ("Forward speed", 4, 0.45, " m/s", MINT),
            ]
        ):
            x = 57 + (j % 2) * 605
            y = 172 + (j // 2) * 300
            self.box((x, y, x + 576, y + 271), PANEL, 12, EDGE)
            self.text(x + 22, y + 31, label, 18, TEXT, True)
            value = abs(rows[-1][column])
            if column == 11:
                value *= 100 / maximum
            self.text(x + 550, y + 31, f"{value:.2f}{unit}", 18, color, True, "rm")
            for i in range(5):
                v = y + 67 + 39 * i
                self.draw.line((x + 62, v, x + 548, v), EDGE)
                tick = (1 - i / 4) * (100 if unit == "%" else maximum)
                self.text(
                    x + 50,
                    v,
                    f"{tick:.0f}" if unit == "%" else f"{tick:.2f}",
                    12,
                    GRAY,
                    False,
                    "rm",
                )
            # Take a bounded sample so long missions stay responsive.
            idx = np.linspace(0, len(rows) - 1, min(1300, len(rows)), dtype=int)
            points = [
                (
                    x + 62 + 486 * rows[i][0] / end,
                    y + 223 - 156 * min(1, abs(rows[i][column]) / maximum),
                )
                for i in idx
            ]
            if len(points) == 1:
                points.insert(0, (x + 62, points[0][1]))
            self.draw.line(points, color, 3)
            self.text(x + 62, y + 245, "0 s", 13, GRAY)
            self.text(x + 548, y + 245, f"{end:.1f} s", 13, GRAY, False, "rm")
        self.text(
            59,
            785,
            "Speed is shown as a magnitude. Export CSV for signed speeds and every control step.",
            14,
            GRAY,
        )

    def plan(self, items, scene, x, y, scale, large=False):
        def rect(box):
            u, v, w, h = box
            return (
                x + (u - w) * scale,
                y - (v + h) * scale,
                x + (u + w) * scale,
                y - (v - h) * scale,
            )

        self.box(rect((0, 0, 6, 5)), PANEL, 3, EDGE)
        for i in range(-5, 6):
            self.draw.line(
                (x + i * scale, y - 5 * scale, x + i * scale, y + 5 * scale), EDGE
            )
        for j in range(-4, 5):
            self.draw.line(
                (x - 6 * scale, y + j * scale, x + 6 * scale, y + j * scale), EDGE
            )
        for b in corridors(scene):
            self.box(rect(b), "#514439", 4, GOLD)
            if large:
                self.text(x, y, "PEDESTRIAN", 12, GOLD, True, "mm")
        self.box(rect((-4.95, -3.65, 0.82, 0.87)), AQUA, 3, MINT)
        if large:
            self.text(x - scale * 4.95, y + scale * 3.65, "DOCK", 13, MINT, True, "mm")
        for i, item in enumerate(items):
            active = large and i == self.selected
            col = MINT if active else "#77AAC8"
            if active and not valid(item, scene, items):
                col = RED
            self.box(rect(item.box), col if active else "#2D5270", 4, col)
            if large and min(item.size[:2]) > 0.2:
                label = (
                    item.kind
                    if item.size[0] * scale > len(item.kind) * 7 + 4
                    else item.kind[:2]
                )
                self.text(
                    x + scale * item.x,
                    y - scale * item.y,
                    label,
                    12,
                    INK if active else TEXT,
                    True,
                    "mm",
                )

    def remember(self):
        self.undo.append(deepcopy(self.items))
        self.undo = self.undo[-25:]

    def place(self, x, y):
        u = round((x - 456) / 60, 1)
        v = round((428 - y) / 60, 1)
        if self.tool:
            it = Item(self.tool, u, v, self.rot)
            if valid(it, self.s.scene, self.items) and len(self.items) < 48:
                self.remember()
                self.items.append(it)
                self.selected = len(self.items) - 1
                self.tool = ""
            else:
                self.flash("Placement blocked or limit reached")
        else:
            self.selected = next(
                (i for i, a in enumerate(self.items) if a.contains(u, v, 0.03)), None
            )
            if self.selected is not None:
                a = self.items[self.selected]
                self.remember()
                self.drag = (u - a.x, v - a.y)

    def press(self, x, y):
        if self.panel == "insights" and self.insights.seek(x, y):
            return
        for k, (x1, y1, x2, y2) in self.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return self.action(k)
        if self.panel == "editor" and 96 < x < 816 and 128 < y < 728:
            self.place(x, y)
        if self.panel:
            return
        if 995 <= x <= 1261 and 270 <= y <= 492:
            if self.closing:
                try:
                    self.s.close_lane(((x - 1128) / 22, (381 - y) / 22))
                    self.closing = False
                    self.flash("Lane closed. Routes are being recalculated.")
                except ValueError as e:
                    self.flash(str(e))
                return
            if self.s.pilot.done:
                return self.flash("Reset before choosing a target")
            try:
                self.s.pilot.point(((x - 1128) / 22, (381 - y) / 22))
                self.flash(
                    "Target queued"
                    if self.running
                    else "Target queued. Press Start to drive."
                )
            except ValueError as e:
                self.flash(str(e))
        if 0 < x < 960 and 68 < y < 692:
            self.drag = (x, y)

    def motion(self, x, y):
        if self.panel == "insights" and self.insights.seek(x, y):
            return
        if not self.drag:
            return
        if self.panel == "editor":
            it = self.items[self.selected]
            it.x = round((x - 456) / 60 - self.drag[0], 1)
            it.y = round((428 - y) / 60 - self.drag[1], 1)
        elif not self.panel and self.view != 4:
            self.offset -= (x - self.drag[0]) * 0.4
            self.pitch = float(np.clip(self.pitch + (y - self.drag[1]) * 0.35, -75, 65))
            self.drag = (x, y)

    def release(self):
        if (
            self.drag
            and self.panel == "editor"
            and not valid(self.items[self.selected], self.s.scene, self.items)
        ):
            self.items = self.undo.pop()
            self.flash("Move reverted. Choose a free position.")
        self.drag = None

    def action(self, k):
        self.notice = ""
        try:
            self.dispatch(k)
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as e:
            self.flash(str(e))

    def dispatch(self, k):
        s = self.s
        t = s.pilot
        if isinstance(s, Fleet) and self.insights.action(self, k):
            return
        if isinstance(s, Fleet) and self.controls(k):
            return
        if k == "escape":
            self.closing = False
            self.panel = ""
            self.drag = None
            return
        if self.panel == "editor":
            if self.drag:
                self.release()
            if k.startswith("add/"):
                self.tool = k[4:]
                self.rot = False
                self.selected = None
            if k == "select":
                self.tool = ""
            if k == "undo" and self.undo:
                self.items = self.undo.pop()
                self.selected = None
            if k == "clear":
                self.remember()
                self.items = []
                self.selected = None
            if k == "scatter":
                self.remember()
                rng = Random(s.seed + len(self.items))
                limit = min(len(self.items) + 4, 48)
                for _ in range(180):
                    a = Item(
                        "Crate", rng.randint(-54, 54) / 10, rng.randint(-44, 44) / 10
                    )
                    if len(self.items) >= limit:
                        break
                    if valid(a, s.scene, self.items):
                        self.items.append(a)
            if k in ("rotate", "r"):
                if self.tool:
                    self.rot = not self.rot
                elif self.selected is not None:
                    self.remember()
                    a = self.items[self.selected]
                    a.rotate = not a.rotate
                    if not valid(a, s.scene, self.items):
                        self.items = self.undo.pop()
                        self.flash("Rotation blocked")
            if k == "delete" and self.selected is not None:
                self.remember()
                self.items.pop(self.selected)
                self.selected = None
            if k == "apply":
                self.restart(items=self.items)
            return
        if self.panel == "settings":
            if k in ("moving", "vision"):
                setattr(s, k, not getattr(s, k))
                if k == "vision":
                    for unit in getattr(s, "units", []):
                        unit.last_eye = None
                        unit.frame = None
                        unit.boost = 0
                    s.last_eye = None
                    s.frame = None
                    s.boost = 0
                    if not s.vision:
                        s.close()
            if k == "shadow":
                self.shadows = not self.shadows
            if k == "quality":
                self.low = not self.low
                self.swap(s)
                self.panel = "settings"
            if k.startswith(("plus", "minus")):
                name, amount, lo, hi = [
                    ("speed", 0.025, 0.15, 0.40),
                    ("capacity", 10, 60, 180),
                    ("bin_size", 10, 50, 180),
                ][int(k[-1])]
                setattr(
                    t,
                    name,
                    min(
                        hi,
                        max(
                            lo,
                            round(
                                getattr(t, name)
                                + amount * (1 if k.startswith("plus") else -1),
                                3,
                            ),
                        ),
                    ),
                )
            return
        if self.panel == "confirm":
            if k in ("keep", "proceed"):
                if k == "keep":
                    s.save(CHECKPOINT)
                self.panel = ""
                self.replace(self.pending)
            return
        if self.panel and not k.startswith("scene/"):
            return
        k = {
            "tab": "manual",
            "1": "ppo",
            "2": "ddqn",
            "3": "classic",
            "r": "reset",
            "n": "step",
            "c": "camera",
            "l": "lidar",
            "h": "help",
            "t": "charts",
        }.get(k, k)
        if k in ("reset", "load") or k.startswith("scene/"):
            if k == "load" and not CHECKPOINT.exists():
                return self.flash("No saved mission yet")
            self.running = False
            if s.history and not getattr(s, "done", t.done):
                self.pending = k
                self.panel = "confirm"
            else:
                self.replace(k)
        elif k in ("help", "editor", "scenes", "settings", "charts"):
            self.running = False
            self.panel = k
            s.keys.clear()
            if k == "editor":
                self.items = deepcopy(s.items)
                self.selected = None
                self.undo = []
                self.tool = ""
                self.rot = False
            if k == "scenes":
                self.seed = s.seed + 1
        elif k in MODES:
            t.switch(k)
        elif k == "space":
            if getattr(s, "done", t.done):
                self.restart()
            self.running = not self.running
        elif k == "step":
            self.running = False
            s.step()
            if isinstance(s, Fleet) and s.done:
                self.insights.finish(self)
        elif k == "rate":
            self.rate = RATES[(RATES.index(self.rate) + 1) % len(RATES)]
        elif k == "camera":
            self.view = (self.view + 1) % 5
            self.pitch = self.offset = 0
            self.zoom = 1
        elif k == "lidar":
            self.lidar = not self.lidar
        elif k in ("Coverage", "Occupancy"):
            self.layer = k
        elif k == "light":
            options = ["Day", "Night", "Cycle"]
            s.light = options[(options.index(s.light) + 1) % 3]
            s.decorate()
        elif k == "manual":
            if t.service or t.done:
                return self.flash(
                    "Manual drive is unavailable during docking or after a run"
                )
            t.manual = not t.manual
            t.route = []
            s.keys.clear()
            if t.manual:
                self.rate = 1
                self.flash(
                    "Press Start, then hold W A S D to drive. Auto resumes the route."
                )
        elif k == "csv":
            self.flash("Exported " + str(export(s)))
        elif k == "save":
            s.save(CHECKPOINT)
            self.flash("Saved to runs/fleet.json")

    def replace(self, k):
        if k in ("one", "two"):
            self.restart(robots=1 if k == "one" else 2)
        elif k == "load":
            self.swap(type(self.s).load(CHECKPOINT))
            self.flash("Saved mission restored")
        elif k == "reset":
            self.restart()
        else:
            self.restart(
                scene=k[6:], seed=self.seed if k == "scene/Random" else self.s.seed
            )


def window(s, low=False):
    import tkinter as tk

    from PIL import ImageTk

    root = tk.Tk()
    icon = Path(sys.executable).parent / "rover.ico"
    if sys.platform == "win32" and icon.is_file():
        root.iconbitmap(str(icon))
    root.title("RoverLab Fleet   /   Autonomous cleaning")
    factor = min(
        (root.winfo_screenwidth() - 45) / W, (root.winfo_screenheight() - 108) / H, 1.3
    )
    root.geometry(f"{int(W * factor)}x{int(H * factor)}")
    root.minsize(720, 445)
    screen = tk.Label(root, bg=INK, bd=0, highlightthickness=0)
    screen.pack(fill="both", expand=True)
    app = Studio(s, low)
    desk = app.insights
    dirty = True
    owed = 0.0
    last = time.perf_counter()
    scale = 1
    ox = oy = 0

    def refresh(e=None):
        nonlocal dirty
        dirty = True

    def key(e):
        k = e.keysym.lower()
        if k in ("w", "a", "s", "d") and not app.panel:
            app.s.keys.add(k)
        else:
            app.action(k)
            refresh()
        return "break"

    def pos(e):
        return ((e.x - ox) / scale, (e.y - oy) / scale)

    def zoom(e):
        if app.panel or app.view == 4:
            return
        app.zoom = float(
            np.clip(app.zoom * (0.89 if e.delta > 0 or e.num == 4 else 1.12), 0.32, 2)
        )
        refresh()

    def blur(e):
        app.s.keys.clear()
        if app.s.pilot.manual:
            app.running = False
            refresh()

    def tick():
        nonlocal dirty, owed, last, scale, ox, oy
        now = time.perf_counter()
        if app.panel == "insights":
            player = desk.player
            if player and player.play:
                player.at = min(
                    player.end, player.at + min(0.25, now - last) * player.speed
                )
                if player.at >= player.end:
                    player.play = False
                dirty = True
            if desk.page in ("Compare", "Live") and now - desk.lastpaint > 0.32:
                dirty = True
        if app.running:
            owed = min(5, owed + min(0.25, now - last) * app.rate)
            while owed >= 0.1 and time.perf_counter() - now < 0.065:
                app.s.step()
                owed -= 0.1
                dirty = True
                if getattr(app.s, "done", app.s.pilot.done):
                    app.running = False
                    if isinstance(app.s, Fleet):
                        desk.finish(app)
                    break
        else:
            owed = 0
        last = now
        if app.notice and time.monotonic() >= app.until:
            app.notice = ""
            dirty = True
        if now - desk.wall >= 1:
            desk.fps = desk.frames / (now - desk.wall)
            desk.rate = max(0.0, (app.s.d.time - desk.clock) / (now - desk.wall))
            desk.frames = 0
            desk.clock = app.s.d.time
            desk.wall = now
        interval = (
            0.064
            if app.panel == "insights" and desk.page == "Live"
            else (0.05 if low else 0.032)
        )
        if dirty and now - desk.lastpaint >= interval:
            desk.lastpaint = now
            desk.frames += 1
            w, h = screen.winfo_width(), screen.winfo_height()
            scale = max(0.01, min(w / W, h / H))
            size = int(W * scale), int(H * scale)
            ox = (w - size[0]) / 2
            oy = (h - size[1]) / 2
            image = app.frame()
            if image.size != size:
                image = image.resize(size, Image.Resampling.BILINEAR)
            screen.image = ImageTk.PhotoImage(image)
            screen.config(image=screen.image)
            dirty = False
        root.after(
            10 if dirty or app.running or (desk.player and desk.player.play) else 46,
            tick,
        )

    root.bind("<KeyPress>", key)
    root.bind("<KeyRelease>", lambda e: app.s.keys.discard(e.keysym.lower()))
    root.bind("<FocusOut>", blur)
    screen.bind("<Button-1>", lambda e: (app.press(*pos(e)), refresh()))
    screen.bind("<ButtonRelease-1>", lambda e: (app.release(), refresh()))
    screen.bind("<B1-Motion>", lambda e: (app.motion(*pos(e)), refresh()))
    screen.bind("<Configure>", refresh)
    for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        screen.bind(event, zoom)
    root.update_idletasks()
    try:
        tick()
        root.mainloop()
    finally:
        desk.cancel.set()
        app.close()
