"""Live mission console. Window and offscreen captures share the same renderer."""

import csv
import time
from datetime import datetime
from functools import lru_cache
from math import cos, degrees, radians, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .facility import JOBS

INK = "#0C1623"
CARD = "#152338"
EDGE = "#2A4056"
TEXT = "#F2F7FC"
GRAY = "#A2B6C9"
MINT = "#52E2C0"
GOLD = "#FFBC55"
MODES = {"ppo": "A* + PPO", "ddqn": "A* + DDQN", "classic": "A* only"}
VIEWS = ["Facility", "Follow", "Close-up", "Overhead"]
W, H = 1280, 768


@lru_cache(None)
def font(size, bold=False):
    for family in (
        ("segoeuib.ttf", "arialbd.ttf", "OpenSans-Bold.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "OpenSans-Regular.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def marker(scene, a, b, width, col):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(
        g, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(col, np.float32)
    )
    mj.mjv_connector(g, kind, width, np.array(a, float), np.array(b, float))
    g.emission = 0.25


def paint_scene(scene, sim, lidar, view):
    t = sim.mission
    for idx, (x, y) in enumerate(t.jobs[:-1]):
        if idx < t.index:
            continue
        # A small dirty patch sits inside a larger navigation indicator.
        for j in range(7):
            a = j * 2.4
            d = 0.007 * j
            marker(
                scene,
                (x + cos(a) * d, y + sin(a) * d, 0.009),
                (x + cos(a) * d, y + sin(a) * d, 0.01),
                0.013,
                (0.36, 0.17, 0.07, 1),
            )
        color = (1, 0.49, 0.025, 0.95) if idx == t.index else (0.11, 0.32, 0.65, 0.8)
        for j in range(24):
            if j % 6 == 0:
                continue

            def at(i):
                return (
                    x + 0.216 * cos(i * np.pi / 12),
                    y + 0.216 * sin(i * np.pi / 12),
                    0.018,
                )

            marker(scene, at(j), at(j + 1), 0.018, color)
        if idx == t.index:
            marker(scene, (x, y, 0.035), (x, y, 0.30), 0.014, (1, 0.55, 0.05, 0.8))
            marker(scene, (x, y, 0.30), (x, y, 0.31), 0.062, color)
    if view != 2:
        for a, b in zip(t.trail, t.trail[1:]):
            marker(scene, (*a, 0.015), (*b, 0.015), 0.023, (0.01, 0.59, 0.49, 1))
        pts = [sim.pose[:2], *t.route]
        for a, b in zip(pts, pts[1:]):
            count = max(1, int(np.linalg.norm(np.subtract(b, a)) / 0.22))
            for i in range(count):

                def along(j):
                    return (*list(a + np.subtract(b, a) * j / count), 0.02)

                marker(
                    scene, along(i), along(i + 0.53), 0.019, (0.08, 0.31, 0.68, 0.98)
                )
    if lidar:
        x, y, yaw = sim.pose
        for r, angle in zip(sim.scan, sim.angles):
            a = yaw + angle
            hit = (x + cos(a) * r, y + sin(a) * r, 0.18)
            marker(
                scene,
                (x + 0.065 * cos(a), y + 0.065 * sin(a), 0.18),
                hit,
                0.003,
                (0, 0.64, 0.75, 0.28),
            )
            if r < 7.99:
                marker(scene, hit, (*hit[:2], 0.19), 0.016, (1, 0.23, 0.04, 0.98))


def save_csv(sim, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / (
        sim.mission.mode + datetime.now().strftime("-%Y%m%d-%H%M%S-%f.csv")
    )
    with filename.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            "time_s x_m y_m yaw_rad measured_v measured_w requested_v requested_w policy_v policy_w nearest_beam_m cleaned state".split()
        )
        writer.writerows(sim.history)
    return filename


class Console:
    def __init__(self, sim, low=False):
        self.s = sim
        self.running = False
        self.rate = 1
        self.view = 0
        self.lidar = False
        self.buttons = {}
        self.offset = 0.0
        self.pitch = 0.0
        self.zoom = 1.0
        self.note = ""
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.render = mj.Renderer(
            sim.m, 390 if low else 624, 600 if low else 960, max_geom=2200
        )

    def close(self):
        self.render.close()

    def camera(self):
        cam = mj.MjvCamera()
        x, y, yaw = self.s.pose
        az, el, d = [
            (74, -57, 18.6),
            (degrees(yaw), -52, 4.0),
            (degrees(yaw) + 125, -31, 1.27),
            (90, -89.9, 14.8),
        ][self.view]
        if self.view in (1, 2):
            cam.lookat[:] = [x, y, 0.10]
        else:
            cam.lookat[:] = [0, -0.66, 0.1]
        cam.distance = d * self.zoom
        cam.azimuth = az + self.offset
        cam.elevation = float(np.clip(el + self.pitch, -89.95, -10))
        # Lift the camera when a wall is between the focus point and the viewer.
        if self.view in (1, 2):
            for _ in range(8):
                a = radians(cam.azimuth)
                e = radians(cam.elevation)
                direction = -np.array([cos(a) * cos(e), sin(a) * cos(e), sin(e)])
                gap = mj.mj_ray(
                    self.s.m,
                    self.s.d,
                    cam.lookat,
                    direction,
                    np.array([0, 0, 0, 1, 0, 0], np.uint8),
                    1,
                    -1,
                    np.zeros(1, np.int32),
                )
                if gap < 0 or gap > cam.distance:
                    break
                cam.elevation = max(-89.0, cam.elevation - 8)
        return cam

    def frame(self):
        self.render.update_scene(self.s.d, camera=self.camera(), scene_option=self.opt)
        paint_scene(self.render.scene, self.s, self.lidar, self.view)
        rgb = Image.fromarray(self.render.render())
        if rgb.size != (960, 624):
            rgb = rgb.resize((960, 624), Image.Resampling.BILINEAR)
        img = Image.new("RGB", (W, H), INK)
        img.paste(rgb, (0, 66))
        draw = ImageDraw.Draw(img)

        def txt(x, y, words, size=15, col=TEXT, bold=False, anchor="lm"):
            draw.text(
                (x, y), str(words), fill=col, font=font(size, bold), anchor=anchor
            )

        def box(rect, fill=EDGE, r=8, outline=None):
            draw.rounded_rectangle(rect, r, fill=fill, outline=outline)

        def button(x, y, width, key, label, on=False, primary=False):
            b = (x, y, x + width, y + 38)
            self.buttons[key] = b
            box(
                b,
                MINT if primary else "#123B41" if on else CARD,
                8,
                MINT if on else EDGE,
            )
            txt(
                x + width / 2,
                y + 18,
                label,
                14,
                INK if primary else MINT if on else TEXT,
                True,
                "mm",
            )

        draw.polygon(
            [(34, 12), (54, 23), (54, 44), (34, 55), (14, 44), (14, 23)], fill=MINT
        )
        draw.polygon([(34, 20), (45, 43), (34, 38), (23, 43)], fill=INK)
        txt(67, 32, "RoverLab", 24, TEXT, True)
        txt(208, 33, "Autonomous cleaning   /   3D", 16, GRAY)
        txt(805, 33, "CONTROLLER", 12, GRAY, True)
        s = self.s
        t = s.mission
        for i, kind in enumerate(MODES):
            button(918 + i * 115, 14, 106, str(i + 1), MODES[kind], kind == t.mode)
        box((18, 84, 196, 118), INK)
        color = GOLD if t.done and t.state != "DOCKED" else MINT
        draw.ellipse((31, 97, 40, 106), fill=color)
        txt(
            51,
            100,
            t.state if t.done or self.running or not s.history else "PAUSED",
            13,
            color,
            True,
        )
        txt(182, 100, f"{s.d.time:.1f} s", 13, TEXT, False, "rm")
        box((0, 652, 960, 690), INK, 0)
        txt(20, 670, VIEWS[self.view] + " camera", 14, TEXT, True)
        txt(
            207,
            670,
            self.note
            or "Drag to orbit     /     Scroll to zoom     /     Space to pause",
            13,
            GRAY,
        )
        txt(940, 670, "12 × 10 m     /     MuJoCo", 13, GRAY, False, "rm")
        box((960, 66, 1279, 690), CARD, 0)
        txt(984, 92, "CLEANING MISSION", 13, GRAY, True)
        txt(1255, 92, f"{t.index} / {len(JOBS)}", 16, MINT, True, "rm")
        for i in range(len(JOBS)):
            x = 984 + 69 * i
            box(
                (x, 115, x + 62, 121),
                MINT if i < t.index else GOLD if i == t.index else EDGE,
                3,
            )
        txt(
            984,
            149,
            "At dock"
            if t.state == "DOCKED"
            else "Return to dock"
            if t.index == len(JOBS)
            else ["Entry bay", "Storage aisle", "Lounge", "Workstation"][t.index],
            21,
            TEXT,
            True,
        )
        txt(984, 181, "OCCUPANCY MAP", 12, GRAY, True)
        self.map_image(img, draw)
        txt(984, 444, "TELEMETRY", 12, GRAY, True)
        for i, (k, val) in enumerate(
            [
                ("Path length", f"{t.length:.2f} m"),
                ("Forward speed", f"{s.vel[0]:.2f} m/s"),
                ("Turn rate", f"{s.vel[1]:.2f} rad/s"),
                ("Nearest return", f"{s.scan.min():.2f} m"),
                ("Policy blends", f"{t.learned}"),
                ("Contacts", s.contacts),
            ]
        ):
            y = 473 + i * 28
            txt(984, y, k, 14, GRAY)
            txt(1255, y, val, 15, TEXT, True, "rm")
        txt(984, 661, f"{len(s.scan)} rays    /    10 Hz control", 13, MINT)
        button(
            18,
            712,
            123,
            "space",
            "Replay"
            if t.done
            else "Pause"
            if self.running
            else "Start"
            if not s.history
            else "Resume",
            True,
            True,
        )
        button(151, 712, 88, "r", "Reset")
        button(249, 712, 89, "t", f"{self.rate}× speed")
        button(348, 712, 112, "l", "LiDAR", self.lidar)
        button(470, 712, 130, "c", "Camera  >")
        button(610, 712, 134, "m", "Movers " + ("on" if s.moving else "off"), s.moving)
        button(754, 712, 118, "n", "Step")
        button(1128, 712, 128, "e", "Export CSV")
        return img

    def map_image(self, img, draw):
        grid = self.s.mapper.map
        row, col = np.mgrid[0:224, 0:272]
        iy = ((5.6 - row * 0.05 - grid.origin[1]) / grid.res).astype(int)
        ix = ((col * 0.05 - 6.8 - grid.origin[0]) / grid.res).astype(int)
        evidence = grid.grid[iy, ix]
        pixels = np.zeros((*row.shape, 3), np.uint8)
        pixels[:] = [11, 23, 37]
        pixels[evidence < -0.05] = [30, 61, 77]
        pixels[evidence > 0.09] = [149, 202, 224]
        img.paste(Image.fromarray(pixels), (984, 198))

        def xy(p):
            return (1120 + 20 * p[0], 310 - 20 * p[1])

        path = self.s.mission.trail
        if len(path) > 1:
            draw.line([xy(p) for p in path], fill=MINT, width=2)
        task = self.s.mission
        if task.route:
            draw.line(
                [xy(self.s.pose), *[xy(p) for p in task.route]], fill="#638AC1", width=1
            )
        for idx, p in enumerate(task.jobs):
            x, y = xy(p)
            fill = (
                MINT if idx < task.index else GOLD if idx == task.index else "#809FC4"
            )
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=fill)
        x, y = xy(self.s.pose)
        yaw = self.s.pose[2]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=TEXT)
        draw.line((x, y, x + 9 * cos(yaw), y - 9 * sin(yaw)), fill=TEXT, width=2)

    def action(self, key):
        s = self.s
        t = s.mission
        self.note = ""
        if key == "space":
            if t.done:
                s.reset(t.mode, s.moving)
            self.running = not self.running
        elif key in ("r", "1", "2", "3", "m"):
            self.running = False
            mode = list(MODES)[int(key) - 1] if key.isdigit() else t.mode
            s.reset(mode, not s.moving if key == "m" else s.moving)
        elif key == "n":
            self.running = False
            s.step()
        elif key == "l":
            self.lidar = not self.lidar
        elif key == "c":
            self.view = (self.view + 1) % len(VIEWS)
            self.zoom = 1
            self.offset = self.pitch = 0
        elif key == "t":
            self.rate = {1: 2, 2: 5, 5: 10, 10: 1}[self.rate]
        elif key == "e":
            try:
                self.note = "Saved runs/" + save_csv(s, "runs").name
            except OSError as error:
                self.note = "Export failed: " + str(error)[:42]


def window(sim, low):
    import tkinter as tk

    from PIL import ImageTk

    root = tk.Tk()
    root.title("RoverLab   /   Autonomous cleaning")
    scale = min(
        (root.winfo_screenwidth() - 0.04 * W) / W,
        (root.winfo_screenheight() - 110) / H,
        1.25,
    )
    width, height = int(W * scale), int(H * scale)
    root.geometry(f"{width}x{height}")
    root.minsize(720, 432)
    screen = tk.Label(root, bg=INK, bd=0)
    screen.pack(fill="both", expand=True)
    app = Console(sim, low)
    last = time.perf_counter()
    owed = 0.0
    dirty = True
    drag = None

    def event(k):
        nonlocal dirty, owed
        app.action(k)
        dirty = True
        owed = 0.0

    def pos(e):
        return (e.x - screen.x0) / screen.scale, (e.y - screen.y0) / screen.scale

    def click(e):
        nonlocal drag
        x, y = pos(e)
        for key, (x1, y1, x2, y2) in app.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                event(key)
                return
        if 0 < x < 960 and 66 < y < 652:
            drag = x, y

    def motion(e):
        nonlocal drag, dirty
        if drag:
            x, y = pos(e)
            app.offset -= (x - drag[0]) * 0.4
            app.pitch = float(np.clip(app.pitch + (y - drag[1]) * 0.35, -75, 65))
            drag = (x, y)
            dirty = True

    def release(e):
        nonlocal drag
        drag = None

    def zoom(e):
        nonlocal dirty
        app.zoom = float(
            np.clip(app.zoom * (0.89 if e.delta > 0 or e.num == 4 else 1.12), 0.32, 2)
        )
        dirty = True

    def resize(e):
        nonlocal dirty
        dirty = True

    def tick():
        nonlocal dirty, last, owed
        now = time.perf_counter()
        if app.running:
            owed += min(0.25, now - last) * app.rate
            while owed >= 0.1 and app.running:
                sim.step()
                owed -= 0.1
                dirty = True
                if sim.mission.done:
                    app.running = False
        last = now
        if dirty:
            w, h = screen.winfo_width(), screen.winfo_height()
            scale = max(0.01, min(w / W, h / H))
            new = int(W * scale), int(H * scale)
            screen.scale = scale
            screen.x0 = (w - new[0]) / 2
            screen.y0 = (h - new[1]) / 2
            screen.image = ImageTk.PhotoImage(
                app.frame().resize(new, Image.Resampling.BILINEAR)
            )
            screen.config(image=screen.image)
            dirty = False
        root.after(12, tick)

    root.bind("<Key>", lambda e: event(e.keysym.lower()))
    root.bind("<Escape>", lambda e: root.destroy())
    screen.bind("<Button-1>", click)
    screen.bind("<ButtonRelease-1>", release)
    screen.bind("<B1-Motion>", motion)
    screen.bind("<Configure>", resize)
    for e in ["<MouseWheel>", "<Button-4>", "<Button-5>"]:
        screen.bind(e, zoom)
    root.update_idletasks()
    try:
        tick()
        root.mainloop()
    finally:
        app.close()
