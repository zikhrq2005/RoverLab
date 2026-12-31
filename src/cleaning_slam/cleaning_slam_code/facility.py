"""World-frame geometry and trajectories shared by ROS and the desktop simulator."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from math import pi, sin

import numpy as np

START = (-4.50, -3.20)
DOCK = (-4.55, -3.9)
# Targets represent small dirty patches, in metres in the SDF frame.
JOBS = ((-2.6, -2.75), (-1.95, 2.4), (3.9, 1.6), (2.25, -3.5))
MOVERS = ("moving_person", "cleaning_cart", "moving_chair")


def tracks(t):
    return {
        "moving_person": (-2.67 + 0.64 * sin(0.55 * t), 0, pi / 2, 0.55),
        "cleaning_cart": (1.90, 1 + 0.75 * sin(0.38 * t), 0, 0.35),
        "moving_chair": (0.8 + 0.55 * sin(0.37 * t), -2.6, 0, 0.3),
    }


def numbers(value):
    return np.array([float(v) for v in value.split()])


def pose(element):
    p = numbers(element.findtext("pose", "0 0 0 0 0 0"))
    if np.any(p[3:] != 0):
        raise ValueError("This importer expects axis-aligned SDF links")
    return p[:3]


@dataclass
class Model:
    name: str
    origin: np.ndarray
    parts: list


def models(path):
    """Read the subset of SDF used by cleaning_room.sdf, including local offsets."""
    for model in ET.parse(path).findall("world/model"):
        parts = []
        for link in model.findall("link"):
            offset = pose(link)
            for child in link:
                if child.tag not in ("visual", "collision"):
                    continue
                q = numbers(child.findtext("pose", "0 0 0 0 0 0"))
                if np.any(q[3:5]):
                    raise ValueError("Unexpected roll or pitch")
                g = child.find("geometry")[0]
                if g.tag == "box":
                    size = numbers(g.findtext("size")) / 2
                elif g.tag == "cylinder":
                    size = [
                        float(g.findtext("radius")),
                        float(g.findtext("length")) / 2,
                    ]
                elif g.tag == "sphere":
                    size = [float(g.findtext("radius"))]
                else:
                    raise ValueError(g.tag)
                rgba = (
                    child.findtext("material/diffuse")
                    if child.tag == "visual"
                    else None
                )
                parts.append((g.tag, offset + q[:3], size, q[5], rgba))
        yield Model(model.get("name"), pose(model), parts)


def layout(path):
    """2-D keep-out rectangles from the actual collision geometry and mover extents."""
    for m in models(path):
        if m.name == "floor":
            continue
        for shape, p, size, yaw, rgba in m.parts:
            if rgba is not None:
                continue
            if yaw:
                raise ValueError("Cannot rasterize rotated collision")
            x, y, _ = m.origin + p
            a, b = size[:2] if shape == "box" else (size[0], size[0])
            if m.name == "moving_person":
                x = -2.67
                a += 0.64
            if m.name == "cleaning_cart":
                b += 0.75
            if m.name == "moving_chair":
                a += 0.55
            yield (x, y, a, b)
