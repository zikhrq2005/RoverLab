"""Print-friendly mission and comparison sheets with no extra PDF dependencies."""

from datetime import datetime
from pathlib import Path

from cleaning_slam_code.console3d import font
from PIL import Image, ImageDraw

from .planning import LOCAL
from .worlds import Item

INK = "#102437"
MUTED = "#496477"
LINE = "#d6e3ed"
SEA = "#007d73"
BLUE = "#1467b7"


def new_path(prefix, ext):
    folder = Path("runs/reports")
    folder.mkdir(exist_ok=True, parents=True)
    return folder / (prefix + datetime.now().strftime("-%Y%m%d-%H%M%S-%f.") + ext)


def sheet(title, caption):
    page = Image.new("RGB", (1488, 2105), "white")
    d = ImageDraw.Draw(page)

    def text(x, y, s, size=28, color=INK, bold=False, anchor="lm"):
        d.text((x, y), str(s), font=font(size, bold), fill=color, anchor=anchor)

    d.rectangle((0, 0, 1488, 305), fill=INK)
    text(92, 73, "ROVERLAB    /    FLEET  05", 27, "#58edd0", True)
    text(92, 163, title, 60, "white", True)
    text(92, 245, caption, 27, "#c3d9e9")
    d.line((92, 1975, 1396, 1975), LINE, 2)
    text(92, 2026, "RoverLab    /    MuJoCo simulation", 24, MUTED)
    text(1396, 2026, datetime.now().strftime("%Y-%m-%d"), 24, MUTED, False, "rm")
    return page, d, text


def gridmap(d, data, x0, y0, scale):
    def at(x, y):
        return (x0 + (6 + x) * scale, y0 + (5 - y) * scale)

    d.rectangle((*at(-6, 5), *at(6, -5)), fill="#f1f6fa", outline=LINE, width=3)
    for i in range(-5, 6):
        d.line((at(i, -5), at(i, 5)), LINE, 1)
    for i in range(-4, 5):
        d.line((at(-6, i), at(6, i)), LINE, 1)
    for obj in data["items"]:
        x, y, w, h = Item(**obj).box
        d.rounded_rectangle((*at(x - w, y + h), *at(x + w, y - h)), 4, fill="#a3b7c6")
    for color, path in zip([SEA, BLUE], data["tracks"]):
        points = [at(*r[1:3]) for r in path]
        if len(points) > 1:
            d.line(points, color, 3)
        for x, y in (points[0], points[-1]):
            d.ellipse((x - 9, y - 9, x + 9, y + 9), color, "white", 2)


def report(data, path=None):
    m = data["info"]
    cfg = data["config"]
    page, d, t = sheet(
        m["scene"] + "   /   " + m["state"].title(),
        f"{m['recorded']}    /    Seed {m['seed']}    /    {m['robots']} rover(s)    /    {m['planner']} + {LOCAL.get(m['drive'], m['drive'])}",
    )
    for j, (label, v) in enumerate(
        [
            ("Coverage", f"{m['coverage_pct']:.1f}%"),
            ("Simulated time", f"{m['seconds']:,.1f} s"),
            ("Team distance", f"{m['distance_m']:.1f} m"),
            ("Contacts", m["contacts"]),
        ]
    ):
        x = 92 + j * 330
        d.rounded_rectangle((x, 365, x + 310, 534), 15, fill="#edf5fa")
        t(x + 24, 406, label, 24, MUTED, True)
        t(x + 24, 477, v, 41, SEA, True)
    t(92, 620, "Recorded paths", 36, INK, True)
    gridmap(d, data, 92, 691, 69)
    for j, (label, v) in enumerate(
        [
            ("Reachable cells", f"{m['cleaned_cells']:,} / {m['available_cells']:,}"),
            ("Spots removed", f"{m['spots_cleaned']} / {m['spots_total']}"),
            ("Dock services", m["services"]),
            ("Replans", m["replans"]),
            ("Yield steps", m["yields"]),
            ("Area / min", f"{m['area_m2_per_min']:.2f} m²"),
            ("Recalls", data["recalls"]),
            ("RGB sensor", "On" if cfg["vision"] else "Off"),
        ]
    ):
        y = 722 + j * 84
        t(972, y, label, 25, MUTED)
        t(1396, y, v, 25, INK, True, "rm")
        d.line((972, y + 40, 1396, y + 40), LINE, 2)
    t(92, 1480, "Robot breakdown", 36, INK, True)
    cols = [92, 358, 603, 895, 1152]
    for x, k in zip(
        cols, ["Robot", "Cleaned cells", "Distance", "Battery", "Services"]
    ):
        t(x, 1558, k, 26, MUTED, True)
    for j, tr in enumerate(data["tracks"]):
        r = tr[-1]
        y = 1640 + 80 * j
        for x, v in zip(
            cols, [f"R0{j + 1}", f"{r[12]:,}", f"{r[6]:.2f} m", f"{r[7]:.1f}%", r[9]]
        ):
            t(x, y, v, 31, [SEA, BLUE][j], True)
    t(
        92,
        1824,
        "Each 10 cm grid cell counts once. Coverage excludes walls, clearance margins and inaccessible space.",
        25,
        MUTED,
    )
    t(
        92,
        1870,
        "Times use the simulation clock. Team distance sums all robot paths. Paths are sampled at 5 Hz.",
        25,
        MUTED,
    )
    t(
        92,
        1916,
        "Drive and planner labels show Mixed when the controller changed during a run.",
        25,
        MUTED,
    )
    path = Path(path or new_path("Mission", "pdf"))
    page.save(path, resolution=180.0, quality=94)
    return path


def compare_report(rows, path=None):
    first = rows[0]
    page, d, t = sheet(
        "Algorithm comparison",
        f"{first['scene']}   /   {first['robots']} rover(s)   /   Seed {first['seed']}   /   {len(rows)} separate runs",
    )
    high = max(1, max(r["seconds"] for r in rows))
    t(92, 406, "Simulated time", 36, INK, True)
    for j, r in enumerate(rows):
        y = 506 + j * 113
        label = r["planner"] + " + " + LOCAL.get(r["drive"], r["drive"])
        t(92, y, label, 27, INK, True)
        d.rounded_rectangle(
            (466, y - 16, 466 + 710 * r["seconds"] / high, y + 16),
            12,
            fill=SEA if r["state"] == "complete" else "#bd683f",
        )
        t(1396, y, f"{r['seconds']:,.1f} s", 27, INK, True, "rm")
    t(92, 1150, "Trial details", 36, INK, True)
    cols = [92, 493, 705, 946, 1168]
    for x, k in zip(cols, ["Controller", "Coverage", "Distance", "Contacts", "Status"]):
        t(x, 1227, k, 26, MUTED, True)
    for j, r in enumerate(rows):
        y = 1320 + j * 84
        d.line((92, y - 42, 1396, y - 42), LINE, 2)
        for x, v in zip(
            cols,
            [
                r["planner"] + " + " + LOCAL.get(r["drive"], r["drive"]),
                f"{r['coverage_pct']:.1f}%",
                f"{r['distance_m']:.1f} m",
                r["contacts"],
                r["state"],
            ],
        ):
            t(x, y, v, 26, INK)
    t(
        92,
        1790,
        "Runs start from the same floor layout and seed. RGB and survey integration are disabled.",
        25,
        MUTED,
    )
    t(
        92,
        1840,
        "A short failed run is not a win. Compare time alongside coverage, contacts and final status.",
        25,
        MUTED,
    )
    t(
        92,
        1890,
        "One run per configuration describes this setup only. Repeat with multiple seeds before ranking.",
        25,
        MUTED,
    )
    path = Path(path or new_path("Comparison", "pdf"))
    page.save(path, resolution=180.0, quality=94)
    return path
