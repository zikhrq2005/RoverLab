"""Editable floor plans. Dimensions are in metres, measured from room centre."""

from dataclasses import asdict, dataclass
from math import cos, sin
from random import Random

import numpy as np
from cleaning_slam_code.desktop import PACKAGE
from cleaning_slam_code.facility import Model, models

SCENES = (
    "Home",
    "Hospital",
    "Office",
    "Warehouse",
    "Supermarket",
    "Custom lab",
    "Random",
)
NAVY = "213751"
STEEL = "50677D"
MINT = "17B9AA"
BLUE = "2779B4"
WOOD = "C28D56"
PAPER = "F5F5EC"
GOLD = "EFAD45"
DARK = "132438"
RED = "E46B4D"
SIZES = {
    "Sofa": (2.05, 0.88, 0.85),
    "Bed": (1.45, 2.1, 0.75),
    "Ward bed": (1.1, 2.1, 0.83),
    "Table": (1.35, 0.78, 0.75),
    "Desk": (1.62, 0.76, 0.85),
    "Chair": (0.54, 0.56, 0.85),
    "Rack": (2.2, 0.76, 1.55),
    "Shelf": (0.82, 2.5, 1.18),
    "Plant": (0.46, 0.46, 0.87),
    "Case": (0.72, 0.66, 0.7),
    "Wall": (2.1, 0.16, 1.1),
    "Counter": (1.9, 0.8, 1.03),
    "Crate": (0.56, 0.56, 0.53),
    "Island": (1.5, 0.86, 0.86),
}


@dataclass
class Item:
    kind: str
    x: float
    y: float
    rotate: bool = False

    @property
    def size(self):
        w, d, h = SIZES[self.kind]
        return (d, w, h) if self.rotate else (w, d, h)

    @property
    def box(self):
        w, d, _ = self.size
        return self.x, self.y, w / 2, d / 2

    def contains(self, x, y, extra=0):
        a, b, w, h = self.box
        return abs(x - a) <= w + extra and abs(y - b) <= h + extra

    def dump(self):
        return asdict(self)


def overlaps(a, b, pad=0.04):
    return abs(a[0] - b[0]) < a[2] + b[2] + pad and abs(a[1] - b[1]) < a[3] + b[3] + pad


# People use a reserved crossing lane. Arms and legs are independently animated.
def lanes(scene):
    if scene == "Custom lab":
        return []
    return [(0.0, 0.0, 1.6)]


def corridors(scene):
    return [(x, y, r + 0.29, 0.29) for x, y, r in lanes(scene)]


def valid(item, scene, items):
    if item.kind not in SIZES or not np.isfinite([item.x, item.y]).all():
        return False
    x, y, w, d = item.box
    if abs(x) + w > 5.85 or abs(y) + d > 4.85:
        return False
    fixed = [(-4.95, -3.65, 0.82, 0.87), *corridors(scene)]
    return not any(
        overlaps(item.box, b) for b in fixed + [i.box for i in items if i is not item]
    )


def preset(scene, seed=17):
    rng = Random(seed)
    items = []

    def place(k, x, y, r=False):
        i = Item(k, x, y, r)
        if not valid(i, scene, items):
            raise ValueError(f"Invalid {i}")
        items.append(i)

    if scene == "Home":
        for args in [
            ("Bed", -4.28, 3.12),
            ("Plant", -2.96, 3.88),
            ("Wall", -2.3, 3.58, True),
            ("Wall", -4.7, 1.24),
            ("Desk", -4.37, -1.68),
            ("Chair", -4.37, -0.81),
            ("Plant", -5.38, -0.5),
            ("Sofa", 3.72, 3.65),
            ("Table", 3.68, 2.11),
            ("Plant", 5.18, 3.7),
            ("Wall", 2.12, 3.56, True),
            ("Counter", 4.66, -3.94),
            ("Island", 3.34, -2.23),
            ("Chair", 3.4, -1.4),
            ("Plant", 5.3, -2),
            ("Wall", 1.54, -3.67, True),
        ]:
            place(*args)
    elif scene == "Office":
        for x in [-4.44, -1.42, 1.44, 4.44]:
            for y in [-2.54, 2.54]:
                if x < -4 and y < 0:
                    continue
                place("Desk", x, y)
                place("Chair", x, y + 0.88)
        for x in [-3, 3]:
            place("Wall", x, 2.58, True)
        for x in [-5.32, 5.32]:
            place("Plant", x, 0)
        place("Sofa", -4.43, -1.98)
    elif scene == "Hospital":
        for x in [-4.65, -2.45, 2.45, 4.65]:
            place("Ward bed", x, 2.32)
            if x > -4:
                place("Ward bed", x, -2.88)
        for x in [-3.55, 3.55]:
            place("Wall", x, 2.32, True)
        place("Counter", 0, -2.7)
        place("Plant", -4.85, -1.34)
    elif scene == "Warehouse":
        for x in [-4.46, -1.53, 1.53, 4.46]:
            for y in [-2.05, 2.15]:
                if x < -4 and y < 0:
                    continue
                place("Rack", x, y, True)
        for x in (-4.65, -1.6, 3.9):
            place("Crate", x, 4.17)
        place("Case", -4.37, -1.65)
    elif scene == "Supermarket":
        for x in [-4.68, -2.35, 0, 2.35, 4.68]:
            place("Shelf", x, 1.87)
        for x in [-3.2, -0.2, 2.8]:
            place("Island", x, -1.72)
        for x in [0, 3.65]:
            place("Counter", x, -3.7)
    elif scene == "Random":
        for _ in range(200):
            item = Item(
                rng.choice(list(SIZES)),
                rng.randint(-50, 50) / 10,
                rng.randint(-40, 40) / 10,
                rng.choice([True, False]),
            )
            if valid(item, scene, items) and not any(
                overlaps(item.box, i.box, 0.90) for i in items
            ):
                items.append(item)
            if len(items) >= 13:
                break
    elif scene != "Custom lab":
        raise ValueError("Unknown scene")
    return items


def color(hexcode):
    return " ".join(str(int(hexcode[i : i + 2], 16) / 255) for i in (0, 2, 4)) + " 1"


def part(obj, xyz, size, tint, shape="box", angle=0):
    dims = np.array(size) / (2 if shape == "box" else 1)
    obj.parts.append(
        (shape, np.array(xyz), dims, angle, None if tint is None else color(tint))
    )


def furniture(i, n):
    obj = Model("item_" + str(n), np.array([i.x, i.y, 0]), [])
    w, d, h = SIZES[i.kind]
    k = i.kind
    part(obj, (0, 0, h / 2), i.size, None)

    def box(x, y, z, a, b, c, t):
        if i.rotate:
            x, y, a, b = -y, x, b, a
        part(obj, (x, y, z), (a, b, c), t)

    def post(x, y, z, r, height, c):
        if i.rotate:
            x, y = -y, x
        part(obj, (x, y, z), (r, height / 2), c, "cylinder")

    tone = [MINT, BLUE, GOLD, RED, STEEL][n % 5]
    if k in ("Crate", "Case"):
        box(0, 0, h / 2, w, d, h, WOOD if k == "Crate" else STEEL)
        for s in (-1, 1):
            box(
                s * w * 0.28,
                0,
                h / 2,
                0.043,
                d + 0.01,
                h + 0.012,
                NAVY if k == "Crate" else GOLD,
            )
        box(0, 0, h + 0.01, 0.19, 0.13, 0.012, PAPER)
    elif k == "Wall":
        box(0, 0, h / 2, w, d, h, "B0C4D0")
        box(0, 0, h - 0.13, w, d + 0.004, 0.058, MINT)
        box(0, 0, h, w + 0.01, d + 0.025, 0.052, NAVY)
        for s in (-1, 1):
            box(s * (w - 0.07) / 2, 0, h * 0.5, 0.08, d + 0.014, h, GOLD)
    elif k == "Plant":
        post(0, 0, 0.17, 0.19, 0.34, WOOD)
        post(0, 0, 0.33, 0.21, 0.066, PAPER)
        post(0, 0, 0.55, 0.032, 0.44, "305744")
        for j in range(6):
            part(
                obj,
                (0.10 * cos(j * 1.05), 0.1 * sin(j * 1.05), 0.56 + 0.048 * j),
                (0.144,),
                ["228367", "4AAB74", "2B674F"][j % 3],
                "sphere",
            )
    elif k in ("Bed", "Ward bed"):
        ward = k == "Ward bed"
        box(0, 0, 0.25, w, d, 0.36, STEEL if ward else WOOD)
        box(0, 0, 0.46, w - 0.04, d - 0.03, 0.21, PAPER)
        box(0, d * 0.47, 0.50, w, 0.13, 0.74, STEEL if ward else NAVY)
        box(0, -0.22, 0.585, w - 0.02, d * 0.58, 0.095, "56C3C4" if ward else "EE9961")
        box(0, 0.66, 0.615, 0.75 * w, 0.4, 0.15, "FFFEF3")
        if ward:
            for a, b in ((0.27, 0.066), (0.066, 0.27)):
                box(0, -0.2, 0.641, a, b, 0.015, PAPER)
            for s in (-1, 1):
                box(s * (w - 0.04) / 2, 0.12, 0.56, 0.035, 1.18, 0.24, STEEL)
        else:
            box(0, -0.69, 0.644, w, 0.18, 0.026, RED)
    elif k in ("Sofa", "Chair"):
        box(0, 0, 0.22, w, d, 0.35, NAVY)
        box(0, d * 0.40, 0.56, w, d * 0.2, 0.58, "215B74")
        count = 3 if k == "Sofa" else 1
        for a in range(count):
            box(
                w * ((a + 0.5) / count - 0.5),
                -0.08,
                0.45,
                w / count - 0.024,
                d * 0.79,
                0.156,
                MINT if k == "Sofa" else BLUE,
            )
        if count == 3:
            for s in (-1, 1):
                box(s * (w - 0.10) / 2, -0.04, 0.51, 0.103, d * 0.9, 0.27, "215B74")
    elif k in ("Rack", "Shelf"):
        for s in (-1, 1):
            for t in (-1, 1):
                box(
                    s * (w - 0.067) * 0.5,
                    t * (d - 0.067) * 0.5,
                    h / 2,
                    0.06,
                    0.06,
                    h,
                    NAVY,
                )
        for level in range(3):
            z = 0.12 + level * (h - 0.12) / 3
            box(0, 0, z, w, d, 0.066, GOLD if k == "Rack" else STEEL)
            for a in range(5):
                x, y = (a - 2) * w / 5, 0
                if k == "Shelf":
                    x, y = 0, (a - 2) * d / 5
                tint = (
                    [WOOD, WOOD, "AF7353", PAPER, MINT]
                    if k == "Rack"
                    else [BLUE, GOLD, RED, "97BD63", MINT]
                )
                box(
                    x,
                    y,
                    z + 0.18,
                    w * (0.169 if k == "Rack" else 0.83),
                    d * (0.77 if k == "Rack" else 0.173),
                    0.28,
                    tint[(a + n + level) % 5],
                )
                box(x, y, z + 0.325, 0.15, 0.085, 0.012, PAPER)
    else:
        if k == "Island":
            box(0, 0, h * 0.47, w, d, h * 0.93, STEEL)
            for j in range(3):
                box(
                    (j - 1) * 0.47,
                    0,
                    h - 0.02,
                    0.444,
                    d - 0.1,
                    0.13,
                    [MINT, WOOD, GOLD][j],
                )
                for a in range(2):
                    for b in range(3):
                        x, y = (j - 1) * 0.47 + (a - 0.5) * 0.19, (b - 1) * 0.21
                        if i.rotate:
                            x, y = -y, x
                        part(
                            obj,
                            (x, y, h + 0.061),
                            (0.092,),
                            ["78BE61", RED, "FFCA43"][j],
                            "sphere",
                        )
        else:
            box(0, 0, h - 0.09, w, d, 0.085, WOOD if k != "Counter" else PAPER)
            if k == "Counter":
                box(0, 0, h * 0.425, w - 0.08, d - 0.08, h * 0.85, "258E9C")
            else:
                for a in (-1, 1):
                    for b in (-1, 1):
                        box(
                            a * w * 0.43,
                            b * d * 0.38,
                            h * 0.44,
                            0.07,
                            0.07,
                            h * 0.88,
                            STEEL,
                        )
            if k in ("Desk", "Counter"):
                box(0, -0.16, h + 0.08, 0.067, 0.08, 0.33, STEEL)
                box(0, -0.16, h + 0.28, 0.67, 0.047, 0.4, NAVY)
                box(0, -0.13, h + 0.28, 0.61, 0.015, 0.34, BLUE)
                box(0, 0.104, h - 0.017, 0.47, 0.16, 0.04, NAVY)
                post(0.55, 0.1, h + 0.043, 0.061, 0.17, tone)
            else:
                box(0.14, 0.05, h - 0.015, 0.35, 0.27, 0.062, RED)
                box(0.1, 0.06, h + 0.03, 0.34, 0.26, 0.035, PAPER)
    return obj


def build(scene, items):
    base = {m.name: m for m in models(PACKAGE / "worlds/cleaning_room.sdf")}
    floor = base["floor"]
    # Keep the original tiles and docking bay, remove the fixed furniture markings.
    floor.parts = floor.parts[:22] + floor.parts[22:27] + floor.parts[-7:]
    floor.parts[1] = (
        *floor.parts[1][:-1],
        color(
            ["D3C5B1", "DEEFF0", "B9C9D7", "A4B4BD", "E4DCCB", "CAD5DF", "B6CAD2"][
                SCENES.index(scene)
            ]
        ),
    )
    if scene == "Home":
        for x, y, w, d, t in [
            (3.72, 2.5, 3.05, 2.35, "7E9CAA"),
            (-4.12, 2.95, 3.0, 2.9, "B78F77"),
        ]:
            part(floor, (x, y, 0.0015), (w, d, 0.002), t)
            for s in [-1, 1]:
                part(
                    floor,
                    (x, y + s * (d / 2 - 0.13), 0.003),
                    (w - 0.2, 0.036, 0.001),
                    PAPER,
                )
    if scene in ("Hospital", "Warehouse", "Supermarket"):
        for sign in (-1, 1):
            for j in range(14):
                part(
                    floor,
                    (-5.2 + 0.8 * j, 0.48 * sign, 0.002),
                    (0.49, 0.04, 0.002),
                    GOLD if scene == "Warehouse" else MINT,
                )
    for m in [floor, base["outer_walls"], base["cleaning_dock"]]:
        yield m
    for n, i in enumerate(items):
        yield furniture(i, n)
    for j, (x, y, r) in enumerate(lanes(scene)):
        human = Model(f"walker{j}", np.array([x, y, 0.0]), [])
        part(human, (0, 0, 0.72), (0.245, 0.72), None, "cylinder")
        part(
            human,
            (0, 0, 1.07),
            (0.18, 0.30),
            MINT if scene == "Hospital" else GOLD,
            "cylinder",
        )
        part(human, (0, 0, 0.98), (0.181, 0.042), PAPER, "cylinder")
        part(human, (0.02, 0, 1.51), (0.153,), "A56F51", "sphere")
        part(human, (0, 0, 1.606), (0.154, 0.052), NAVY, "cylinder")
        part(human, (0.10, 0, 1.568), (0.126, 0.012), NAVY, "cylinder")
        yield human
        for k in range(4):
            limb = Model(f"walker{j}_{k}", np.array([x, y, 0.0]), [])
            arm = k >= 2
            part(
                limb,
                (0, 0, -0.265 if arm else -0.37),
                (0.061 if arm else 0.074, 0.27 if arm else 0.37),
                ("3AA7A8" if scene == "Hospital" else "E69832") if arm else NAVY,
                "cylinder",
            )
            if arm:
                part(limb, (0, 0, -0.55), (0.067,), "A56F51", "sphere")
            else:
                part(limb, (0.041, 0, -0.745), (0.22, 0.125, 0.088), DARK)
            yield limb
