"""MuJoCo adapter for the project's SDF room and URDF differential drive."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .facility import MOVERS, START, models, numbers, tracks
from .mission import Mission
from .occupancy_slam import CleaningRobotSLAM, Pose2D

PACKAGE = Path(__file__).resolve().parents[1]
H = 0.005
N = 20


def vector(values):
    return " ".join(str(float(v)) for v in values)


def source(items=None):
    """Translate this package's box, cylinder and sphere primitives to MJCF."""
    root = ET.fromstring("""<mujoco model="RoverLab">
    <compiler angle="radian" inertiafromgeom="false" />
    <option timestep="0.005" integrator="implicitfast" cone="elliptic" gravity="0 0 -9.81" />
    <visual>
       <global offwidth="1600" offheight="1000" fovy="42"/>
       <quality shadowsize="2048" offsamples="2"/>
       <headlight ambient=".38 .39 .42" diffuse=".24 .24 .24" specular=".12 .12 .12"/>
       <map znear=".002" zfar="12" shadowscale="1.15"/>
    </visual>
    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".07 .14 .23" rgb2=".13 .22 .28" width="256" height="256"/>
    </asset>
    <worldbody>
       <light pos="0 -2 10" dir="-.22 .35 -1" directional="true" diffuse=".46 .44 .40" specular=".16 .16 .14" castshadow="true" />
    </worldbody>
    <actuator/>
    </mujoco>""")
    world = root.find("worldbody")
    for item in (
        models(PACKAGE / "worlds/cleaning_room.sdf") if items is None else items
    ):
        parent = ET.SubElement(
            world,
            "body",
            name=item.name,
            pos=vector(item.origin),
            mocap="true"
            if item.name in MOVERS or item.name.startswith("walker")
            else "false",
        )
        for shape, pos, size, yaw, rgba in item.parts:
            common = dict(
                type=shape, size=vector(size), pos=vector(pos), euler=f"0 0 {yaw}"
            )
            if rgba is None:
                ET.SubElement(
                    parent,
                    "geom",
                    **common,
                    group="3",
                    rgba=".2 .2 .2 1",
                    contype="1",
                    conaffinity="2",
                    condim="3",
                    friction="0.001 0.001 0.001",
                    solref=".012 1",
                )
            else:
                ET.SubElement(
                    parent,
                    "geom",
                    **common,
                    group="1",
                    rgba=rgba,
                    contype="0",
                    conaffinity="0",
                )
    urdf = ET.parse(PACKAGE / "urdf/cleaning_robot.urdf")
    materials = {
        m.get("name"): m.find("color").get("rgba") for m in urdf.findall("material")
    }

    def origin(e):
        if e.find("origin") is None:
            return np.zeros(3), np.zeros(3)
        return (
            numbers(e.find("origin").get("xyz", "0 0 0")),
            numbers(e.find("origin").get("rpy", "0 0 0")),
        )

    def get_joint(name):
        return urdf.find(f"joint[@name='{name}']")

    base_z = origin(get_joint("base_joint"))[0][2]
    chassis = ET.SubElement(
        world, "body", name="base_link", pos=vector([*START, base_z + 0.003])
    )
    ET.SubElement(chassis, "freejoint")
    wheel_info = []
    for name in [
        "base_link",
        "left_wheel",
        "right_wheel",
        "caster_wheel",
        "lidar_link",
    ]:
        node = urdf.find(f"link[@name='{name}']")
        wheel = name in ("left_wheel", "right_wheel")
        body = chassis
        offset = np.zeros(3)
        if name != "base_link":
            joint = urdf.find(f"joint/child[@link='{name}']/..")
            offset, rotation = origin(joint)
        if wheel:
            body = ET.SubElement(
                chassis, "body", name=name, pos=vector(offset), euler=vector(rotation)
            )
            offset = np.zeros(3)
            j = joint.get("name")
            ET.SubElement(
                body,
                "joint",
                type="hinge",
                axis=joint.find("axis").get("xyz"),
                name=j,
                damping=".002",
            )
            ET.SubElement(
                root.find("actuator"),
                "velocity",
                joint=j,
                kv=".15",
                forcerange="-.6 .6",
                ctrlrange="-9 9",
            )
            wheel_info.append(
                (
                    origin(joint)[0][1],
                    float(node.find("collision/geometry/cylinder").get("radius")),
                )
            )
        if wheel or name == "base_link":
            inertial = node.find("inertial")
            ET.SubElement(
                body,
                "inertial",
                pos=vector(origin(inertial)[0]),
                mass=inertial.find("mass").get("value"),
                diaginertia=vector(
                    [inertial.find("inertia").get(k) for k in ("ixx", "iyy", "izz")]
                ),
            )
        if name == "lidar_link":
            ET.SubElement(
                chassis,
                "site",
                name="lidar",
                pos=vector(offset),
                size=".001",
                rgba="0 0 0 0",
            )
        for e in node.findall("visual") + node.findall("collision"):
            pos, rot = origin(e)
            g = e.find("geometry")[0]
            if g.tag == "cylinder":
                size = [float(g.get("radius")), float(g.get("length")) / 2]
            elif g.tag == "sphere":
                size = [float(g.get("radius"))]
            elif g.tag == "box":
                size = numbers(g.get("size")) / 2
            else:
                raise ValueError(g.tag)
            common = dict(
                type=g.tag,
                size=vector(size),
                pos=vector(offset + pos),
                euler=vector(rot),
            )
            if e.tag == "visual":
                material = e.find("material")
                c = material.find("color")
                rgba = (
                    c.get("rgba") if c is not None else materials[material.get("name")]
                )
                ET.SubElement(
                    body,
                    "geom",
                    **common,
                    rgba=rgba,
                    group="2",
                    contype="0",
                    conaffinity="0",
                )
            else:
                ET.SubElement(
                    body,
                    "geom",
                    **common,
                    group="4",
                    rgba="0 0 0 0",
                    contype="2",
                    conaffinity="1",
                    condim="3",
                    friction="1.1 .005 .0001" if wheel else ".002 .001 .001",
                    solref=".012 1",
                )
    beams = int(urdf.findtext(".//sensor/lidar/scan/horizontal/samples"))
    return ET.tostring(root, encoding="unicode"), wheel_info, beams


class Simulation:
    def __init__(self, mode="ppo", moving=True):
        xml, self.wheels, beams = source()
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        self.angles = np.linspace(-math.pi, math.pi, beams, endpoint=False)
        self.movers = {name: self.m.body(name).mocapid[0] for name in MOVERS}
        self.floor = self.m.body("floor").id
        self.reset(mode, moving)

    def reset(self, mode="ppo", moving=True):
        mj.mj_resetData(self.m, self.d)
        self.moving = moving
        self.mission = Mission(PACKAGE, mode)
        self.speed = (0.0, 0.0)
        self.vel = (0.0, 0.0)
        self.mapper = CleaningRobotSLAM()
        self.contacts = 0
        self.history = []
        self.min_range = 8.0
        self.move_props()
        mj.mj_forward(self.m, self.d)
        self.sense()

    def move_props(self):
        for name, (x, y, yaw, z) in tracks(self.d.time if self.moving else 0.0).items():
            idx = self.movers[name]
            self.d.mocap_pos[idx] = [x, y, z]
            self.d.mocap_quat[idx] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def sense(self):
        data = self.d
        rot = data.body("base_link").xmat.reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        self.pose = (*data.body("base_link").xpos[:2], yaw)
        self.vel = (float(np.dot(data.qvel[:2], rot[:2, 0])), float(data.qvel[5]))
        n = len(self.angles)
        ids = np.empty(n, np.int32)
        ranges = np.zeros(n)
        directions = np.column_stack(
            [np.cos(yaw + self.angles), np.sin(yaw + self.angles), np.zeros(n)]
        )
        mj.mj_multiRay(
            self.m,
            data,
            data.site("lidar").xpos,
            directions.ravel(),
            np.array([0, 0, 0, 1, 0, 0], np.uint8),
            1,
            -1,
            ids,
            ranges,
            n,
            8.0,
        )
        self.scan = np.where(ranges < 0, 8, np.minimum(ranges, 8))
        self.min_range = min(self.min_range, float(self.scan.min()))

    def step(self, mapping=True):
        task = self.mission
        if task.done:
            return
        v, w = task.command(self.pose, *self.vel, self.scan, self.angles)
        self.speed = v, w
        self.d.ctrl[:] = [(v - y * w) / r for y, r in self.wheels]
        for _ in range(N):
            self.move_props()
            mj.mj_step(self.m, self.d)
            for pair in self.d.contact.geom:
                if self.floor not in self.m.geom_bodyid[pair]:
                    self.contacts += 1
                    task.state = "CONTACT"
                    self.d.ctrl[:] = 0
                    break
            if self.contacts:
                break
        self.sense()
        if mapping and len(self.history) % 3 == 0:
            self.mapper.update(Pose2D(*self.pose), self.scan, self.angles)
        if self.d.time > 240 and not task.done:
            task.state = "TIME LIMIT"
        self.history.append(
            (
                self.d.time,
                *self.pose,
                *self.vel,
                v,
                w,
                *task.raw,
                float(self.scan.min()),
                task.index,
                task.state,
            )
        )
