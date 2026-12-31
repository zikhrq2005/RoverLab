"""Desktop physics, onboard RGB sensor and versioned, data-only checkpoints."""

import json
import math
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
from cleaning_slam_code.desktop import Simulation, source
from cleaning_slam_code.occupancy_slam import CleaningRobotSLAM, Pose2D

from .sweep import Autopilot, Grid, xy
from .worlds import SCENES, Item, build, lanes, preset, valid


def vec(*v):
    return " ".join(map(str, v))


def model(scene, items, dirt, second=None):
    xml, wheels, beams = source(build(scene, items))
    root = ET.fromstring(xml)
    base = root.find(".//body[@name='base_link']")
    # Optical axes are right and up, looking along local -Z.
    ET.SubElement(
        base,
        "camera",
        name="driver",
        pos=".185 0 .103",
        xyaxes="0 -1 0 .18 0 1",
        fovy="68",
    )
    ET.SubElement(
        base,
        "camera",
        name="scanner",
        pos=".182 0 .105",
        xyaxes="0 -1 0 .65 0 .76",
        fovy="65",
    )
    ET.SubElement(
        base,
        "light",
        name="lamp",
        pos=".175 0 .09",
        dir="1 0 -.28",
        cutoff="58",
        exponent="4",
        attenuation=".8 .1 .25",
        diffuse=".67 .69 .61",
        castshadow="false",
    )
    for e in list(base.findall("geom")):
        if e.get("type") == "box" and float(e.get("pos").split()[2]) < -0.05:
            base.remove(e)

    def accent(parent, xyz, dim, rgba, kind="box", **attrs):
        return ET.SubElement(
            parent,
            "geom",
            type=kind,
            group="2",
            size=dim,
            pos=xyz,
            rgba=rgba,
            contype="0",
            conaffinity="0",
            **attrs,
        )

    accent(base, ".201 0 .028", ".021 .046 .018", ".05 .1 .16 1")
    accent(
        base, ".222 0 .028", ".015 .006", ".08 .42 .73 1", "cylinder", euler="0 1.571 0"
    )
    for j in range(5):
        accent(
            base,
            vec(-0.113, (j - 2) * 0.012, 0.057),
            ".012 .004 .003",
            ".13 .91 .64 1",
            name=f"charge{j}",
        )
    for side in (-1, 1):
        b = ET.SubElement(
            base, "body", name=f"brush{side}", pos=vec(0.14, 0.148 * side, -0.069)
        )
        for k in range(5):
            a = k * math.tau / 5
            accent(
                b,
                vec(0.041 * math.cos(a), 0.041 * math.sin(a), 0),
                ".048 .008 .005",
                ".04 .19 .26 1",
                euler=vec(0, 0, a),
                name=f"bristle{side}_{k}",
            )
        accent(b, "0 0 0", ".025 .009", ".04 .64 .62 1", "cylinder")
    world = root.find("worldbody")
    for j, (x, y) in enumerate(dirt):
        for k in range(5):
            a = 2.4 * k
            accent(
                world,
                vec(x + 0.010 * k * math.cos(a), y + 0.010 * k * math.sin(a), 0.004),
                vec(0.026 - 0.002 * k, 0.003),
                ".50 .125 .045 1",
                "cylinder",
                name=f"dirt{j}_{k}",
            )
    if second is not None:
        from copy import deepcopy

        other = deepcopy(base)
        other.set("pos", vec(*second, base.get("pos").split()[-1]))
        for node in other.iter():
            if node.get("name"):
                node.set("name", "b_" + node.get("name"))
            if node.get("group") == "4":
                node.set("contype", "4")
                node.set("conaffinity", "3")
            if (
                node.get("group") == "2"
                and node.get("type") == "cylinder"
                and float(node.get("size").split()[0]) > 0.12
            ):
                node.set("rgba", ".16 .46 .96 1")
        for node in base.iter("geom"):
            if node.get("group") == "4":
                node.set("conaffinity", "5")
        # Floor and furniture contact both collision groups through affinity bit 1.
        world.append(other)
        motors = root.find("actuator")
        for motor in list(motors):
            duplicate = deepcopy(motor)
            duplicate.set("joint", "b_" + motor.get("joint"))
            motors.append(duplicate)
        accent(world, vec(*second, 0.003), ".29 .29 .002", ".10 .26 .5 1")
        for dy in (-0.11, 0, 0.11):
            accent(
                world,
                vec(second[0], second[1] + dy, 0.006),
                ".12 .027 .001",
                ".39 .85 1 1",
            )
    return (
        mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")),
        wheels,
        beams,
    )


def detect(rgb):
    """Segment rust-coloured particles in the near-floor ROI, independent of scene IDs."""
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    mask = (r > 20) & (r > 2.55 * g) & (g > 1.58 * b) & (r > 5 * b)
    mask[: len(mask) // 3] = False
    return mask


class StudioSim(Simulation):
    def __init__(
        self,
        scene="Home",
        seed=17,
        items=None,
        mode="ppo",
        moving=True,
        speed=0.32,
        capacity=100,
        bin_size=100,
        light="Day",
        vision=True,
        two=False,
    ):
        if (
            scene not in SCENES
            or mode not in ("classic", "ppo", "ddqn")
            or light not in ("Day", "Cycle", "Night")
        ):
            raise ValueError("Unknown selection")
        self.items = preset(scene, seed) if items is None else items
        if len(self.items) > 48 or not all(
            valid(i, scene, self.items) for i in self.items
        ):
            raise ValueError("Placement blocked or out of bounds")
        if not (
            0.15 <= speed <= 0.4 and 60 <= capacity <= 180 and 50 <= bin_size <= 180
        ):
            raise ValueError("Invalid settings")
        self.scene = scene
        self.seed = seed
        self.moving = moving
        self.light = light
        self.grid = Grid(scene, self.items)
        self.pilot = Autopilot(self.grid, mode, speed, capacity, bin_size)
        rng = np.random.default_rng(seed)
        selected = [point for point in self.grid.coords if point[0] % 4 == 2]
        self.dirt = np.array(
            [
                xy(selected[j])
                for j in rng.choice(len(selected), min(26, len(selected)), False)
            ]
        ).reshape(-1, 2)
        self.present = np.ones(len(self.dirt), bool)
        self.second = None
        if two:
            candidates = self.grid.coords[self.grid.gap[self.grid.safe] > 0.5]
            if len(candidates) == 0:
                raise ValueError("No space for a second berth")
            self.second = xy(
                candidates[np.square(candidates - (89, 106)).sum(axis=1).argmin()]
            )
            if math.dist(self.second, (-4.5, -3.9)) < 2:
                raise ValueError("Place berths farther apart")
        self.m, self.wheels, n = model(scene, self.items, self.dirt, self.second)
        self.d = mj.MjData(self.m)
        self.floor = self.m.body("floor").id
        self.angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        self.actors = lanes(scene)
        self.mapper = CleaningRobotSLAM()
        self.brush_angle = 0.0
        self.contacts = 0
        self.min_range = 8.0
        self.history = []
        self.keys = set()
        self.spin = [(self.m.body(f"brush{s}").id, s) for s in (-1, 1)]
        self.charges = [self.m.geom(f"charge{i}").id for i in range(5)]
        self.particles = np.array(
            [
                [self.m.geom(f"dirt{i}_{k}").id for k in range(5)]
                for i in range(len(self.dirt))
            ],
            dtype=int,
        ).reshape(-1, 5)
        self.eye = None
        self.frame = None
        self.mask = None
        self.vision = vision
        self.seen = 0
        self.boost = 0.0
        self.last_eye = None
        self.rgb_opt = mj.MjvOption()
        self.rgb_opt.geomgroup[3:] = 0
        self.move_props(0)
        self.decorate()
        mj.mj_forward(self.m, self.d)
        self.sense()

    def close(self):
        if self.eye is not None:
            self.eye.close()
            self.eye = None

    def config(self):
        t = self.pilot
        return dict(
            scene=self.scene,
            seed=self.seed,
            mode=t.mode,
            moving=self.moving,
            speed=t.speed,
            capacity=t.capacity,
            bin_size=t.bin_size,
            light=self.light,
            vision=self.vision,
        )

    def move_props(self, time):
        t = time if self.moving else 0.0
        for i, (x, y, r) in enumerate(self.actors):
            phase = t * 0.56 + i
            # Decelerate at each turn and rotate the torso before walking back.
            stride = (
                math.sin(t * 5.8) * min(1, abs(math.cos(phase)) * 2)
                if self.moving
                else 0
            )
            x += r * math.sin(phase)
            yaw = (1 - math.tanh(5 * math.cos(phase))) * math.pi / 2
            c = math.cos(yaw / 2)
            s = math.sin(yaw / 2)
            self.d.mocap_pos[i * 5] = [x, y, 0.015 * abs(stride)]
            self.d.mocap_quat[i * 5] = [c, 0, 0, s]
            for k in range(4):
                sign = 1 if k % 2 else -1
                offset = sign * (0.203 if k >= 2 else 0.083)
                a = stride * sign * (-0.20 if k >= 2 else 0.217)
                index = i * 5 + k + 1
                self.d.mocap_pos[index] = [
                    x - offset * math.sin(yaw),
                    y + offset * math.cos(yaw),
                    1.29 if k >= 2 else 0.787,
                ]
                self.d.mocap_quat[index] = [
                    c * math.cos(a),
                    -s * math.sin(a),
                    c * math.sin(a),
                    s * math.cos(a),
                ]

    def decorate(self):
        for b, s in self.spin:
            self.m.body_quat[b] = [
                math.cos(self.brush_angle / 2),
                0,
                0,
                s * math.sin(self.brush_angle / 2),
            ]
        for i, k in enumerate(self.charges):
            self.m.geom_rgba[k, :3] = (
                (0.09, 0.9, 0.61) if self.pilot.battery > 20 * i else (0.08, 0.14, 0.18)
            )
        self.m.geom_rgba[self.particles, 3] = self.present[:, None]
        day = {
            "Day": 1.0,
            "Night": 0.0,
            "Cycle": 0.5 + 0.5 * math.cos(self.d.time * math.tau / 160),
        }[self.light]
        self.m.vis.headlight.ambient[:] = np.array([0.15, 0.19, 0.26]) + day * np.array(
            [0.23, 0.2, 0.16]
        )
        self.m.vis.headlight.diffuse[:] = 0.08 + day * 0.16
        self.m.light_diffuse[0] = np.array([0.46, 0.44, 0.40]) * (0.10 + 0.90 * day)
        self.m.light_diffuse[1] = np.array([0.75, 0.78, 0.75]) * (1 - day)

    def read_camera(self):
        if self.eye is None:
            self.eye = mj.Renderer(self.m, 72, 112)
        self.eye.update_scene(self.d, camera="scanner", scene_option=self.rgb_opt)
        self.eye.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.frame = self.eye.render()
        self.mask = detect(self.frame)
        self.last_eye = self.pose
        if self.mask.sum() >= 6:
            self.seen += 1
            self.boost = 2.0

    def step(self, mapping=True):
        t = self.pilot
        if t.done:
            return
        old = self.pose
        if self.vision and (
            self.last_eye is None
            or math.dist(old[:2], self.last_eye[:2]) > 0.105
            or abs(old[2] - self.last_eye[2]) > 0.42
        ):
            self.read_camera()
        v, w = t.drive(old, self.vel, self.scan, self.angles, self.keys)
        if self.vision and self.boost > 0 and t.brushing and not t.manual:
            v *= 0.72
        self.boost = max(0.0, self.boost - 0.1)
        self.d.ctrl[:] = [(v - y * w) / r for y, r in self.wheels]
        self.brush_angle = (self.brush_angle + (0.98 if t.brushing else 0)) % math.tau
        self.decorate()
        for _ in range(4):
            self.move_props(self.d.time)
            mj.mj_step(self.m, self.d, nstep=5)
            if self.d.ncon:
                pairs = self.m.geom_bodyid[self.d.contact.geom]
                if np.any(np.all(pairs != self.floor, axis=1)):
                    self.contacts += 1
                    t.state = "CONTACT"
                    self.d.ctrl[:] = 0
                    break
        self.sense()
        hit = (
            self.present
            & (np.square(self.dirt - self.pose[:2]).sum(axis=1) < 0.24**2)
            & t.brushing
        )
        self.present[hit] = False
        t.spend(old, self.pose, 0.10, int(hit.sum()))
        if mapping and len(self.history) % 10 == 0:
            self.mapper.update(Pose2D(*self.pose), self.scan, self.angles)
        self.history.append(
            (
                round(self.d.time, 3),
                *self.pose,
                *self.vel,
                v,
                w,
                *t.raw,
                self.scan.min(),
                self.grid.cleaned,
                t.path,
                t.battery,
                t.bin,
                t.stops,
                self.seen,
                int(self.present.sum()),
                t.state,
                t.mode,
            )
        )

    def save(self, path):
        t = self.pilot
        g = self.mapper.map
        state = np.empty(mj.mj_stateSize(self.m, mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(self.m, self.d, state, mj.mjtState.mjSTATE_INTEGRATION)

        def plain(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, (tuple, deque)):
                return list(v)
            raise TypeError(str(type(v)))

        data = dict(
            schema=3,
            config=self.config(),
            items=[i.dump() for i in self.items],
            task={k: v for k, v in vars(t).items() if k not in ("net", "grid")},
            present=self.present,
            heat=self.grid.heat,
            physics=state,
            history=self.history,
            stats=[
                self.contacts,
                self.min_range,
                self.seen,
                self.boost,
                self.brush_angle,
                self.last_eye,
            ],
            sensors=[self.pose, self.vel, self.scan],
            localization=[
                vars(self.mapper.pose),
                None if self.mapper.last_odom is None else vars(self.mapper.last_odom),
            ],
            map={
                k: getattr(g, k)
                for k in (
                    "origin",
                    "static_grid",
                    "dynamic_grid",
                    "hit_streak",
                    "miss_streak",
                )
            },
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, default=plain, separators=(",", ":"), allow_nan=False),
            encoding="utf8",
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(data, dict) or data.get("schema") != 3:
            raise ValueError("Unsupported save")
        s = cls(items=[Item(**v) for v in data["items"]], **data["config"])
        t = s.pilot
        if set(data["task"]) != set(vars(t)) - {"net", "grid"}:
            raise ValueError("Incomplete task")
        for k, v in data["task"].items():
            if k in vars(t) and k not in ("net", "grid"):
                setattr(t, k, v)
        t.jobs = deque(t.jobs)
        s.present[:] = data["present"]
        s.grid.heat[:] = data["heat"]
        s.grid.cleaned = int(np.count_nonzero(s.grid.heat))
        s.history = data["history"]
        s.contacts, s.min_range, s.seen, s.boost, s.brush_angle, s.last_eye = data[
            "stats"
        ]
        g = s.mapper.map
        for k in ("origin", "static_grid", "dynamic_grid", "hit_streak", "miss_streak"):
            setattr(g, k, np.array(data["map"][k], dtype=getattr(g, k).dtype))
        physics = np.array(data["physics"], float)
        if (
            physics.size != mj.mj_stateSize(s.m, mj.mjtState.mjSTATE_INTEGRATION)
            or not np.isfinite(physics).all()
        ):
            raise ValueError("Invalid snapshot")
        mj.mj_setState(s.m, s.d, physics, mj.mjtState.mjSTATE_INTEGRATION)
        # mj_step exposes sensors from just before the final integrator substep.
        # Keep those observations for the first command after resuming.
        s.decorate()
        mj.mj_forward(s.m, s.d)
        position, velocity, scan = data["sensors"]
        s.pose = tuple(position)
        s.vel = tuple(velocity)
        s.scan = np.asarray(scan, float)
        loc, odom = data["localization"]
        s.mapper.pose = Pose2D(**loc)
        s.mapper.last_odom = None if odom is None else Pose2D(**odom)
        if (
            s.scan.shape != s.angles.shape
            or len(position) != 3
            or len(velocity) != 2
            or not np.isfinite((*position, *velocity, *scan)).all()
        ):
            raise ValueError("Invalid sensor data")
        if not 0 <= s.grid.cleaned <= s.grid.count or t.mode != data["config"]["mode"]:
            raise ValueError("Invalid mission")
        return s
