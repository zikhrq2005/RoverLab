"""Small, data-only mission records. The simulator never needs to load the whole archive."""

import csv
import gzip
import json
from datetime import datetime
from pathlib import Path

from .fleet import Fleet
from .planning import LOCAL, SOLVERS

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("runs/history")
SAMPLES = ROOT / "docs" / "samples"
FIELDS = "id recorded source scene seed robots planner drive state seconds coverage_pct cleaned_cells available_cells spots_cleaned spots_total contacts distance_m services replans yields power_used_pct points_per_meter area_m2_per_min".split()
SERIES = "seconds x_m y_m yaw_rad m_s cells distance_m battery_pct bin_pct services dirt_remaining state own_cells planner drive".split()


def summary(s, source="Studio"):
    if not s.tick:
        raise ValueError("Run the robot before recording a mission")
    now = datetime.now()
    key = s.scene.replace(" ", "-") + now.strftime("-%Y%m%d-%H%M%S-%f")
    length = sum(u.path for u in s.units)
    state = (
        "complete"
        if all(u.state == "COMPLETE" for u in s.units)
        else "halted"
        if s.done
        else "partial"
    )
    planners = {r[21] for u in s.units for r in u.history}
    drives = {r[19] for u in s.units for r in u.history}
    power = sum(
        max(0, 100 - u.history[0][13])
        + sum(max(0, a[13] - b[13]) for a, b in zip(u.history, u.history[1:]))
        for u in s.units
    )
    stats = [
        key,
        now.strftime("%Y-%m-%d %H:%M:%S"),
        source,
        s.scene,
        s.seed,
        s.robots,
        planners.pop() if len(planners) == 1 else "Mixed",
        drives.pop() if len(drives) == 1 else "Mixed",
        state,
        round(s.d.time, 3),
        round(100 * s.grid.cleaned / s.grid.count, 3),
        s.grid.cleaned,
        s.grid.count,
        int(len(s.present) - s.present.sum()),
        len(s.present),
        s.contacts,
        round(length, 2),
        sum(u.stops for u in s.units),
        sum(u.replans for u in s.units),
        sum(u.delays for u in s.units),
        round(power, 2),
        round(s.grid.cleaned / max(0.001, length), 2),
        round(0.6 * s.grid.cleaned / max(0.001, s.d.time), 3),
    ]
    return dict(zip(FIELDS, stats, strict=True))


def capture(s, source="Studio"):
    info = summary(s, source)
    # Replay the measured trajectory, including detours and operator inputs.
    # Store every other control tick, plus the exact final sample.
    indices = list(range(0, s.tick, 2))
    if indices[-1] != s.tick - 1:
        indices.append(s.tick - 1)
    tracks = []
    for a in s.units:
        rows = []
        for i in indices:
            r = a.history[i]
            rows.append(
                [
                    r[0],
                    *[round(float(x), 4) for x in r[1:5]],
                    r[11],
                    round(r[12], 3),
                    round(r[13], 2),
                    round(r[14], 2),
                    r[15],
                    r[17],
                    r[18],
                    r[22],
                    r[21],
                    r[19],
                ]
            )
        tracks.append(rows)
    return dict(
        schema=5,
        info=info,
        config=s.config(),
        items=[item.dump() for item in s.items],
        docks=[list(u.dock) for u in s.units],
        tracks=tracks,
        recalls=s.reassigned,
    )


def store_record(data, folder=None):
    folder = Path(folder or ARCHIVE)
    folder.mkdir(parents=True, exist_ok=True)
    key = data["info"]["id"]
    track = folder / (key + ".json.gz")
    temp = track.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=3) as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    temp.replace(track)
    summary_file = folder / (key + ".json")
    temp.write_text(json.dumps(data["info"], indent=2), encoding="utf8")
    temp.replace(summary_file)
    return track


def record(s, source="Studio", folder=None):
    return store_record(capture(s, source), folder)


def history(folder=None):
    index = []
    for root in [Path(folder)] if folder else [ARCHIVE, SAMPLES]:
        if not root.exists():
            continue
        for path in root.glob("*.json"):
            try:
                info = json.loads(path.read_text(encoding="utf8"))
                track = path.with_suffix(".json.gz")
                if (
                    isinstance(info, dict)
                    and all(k in info for k in FIELDS)
                    and track.is_file()
                ):
                    index.append((info, track))
            except (OSError, ValueError):
                continue
    return sorted(
        index,
        key=lambda v: (v[1].parent != SAMPLES, v[0]["recorded"], v[0]["id"]),
        reverse=True,
    )


def read(track):
    with gzip.open(track, "rt", encoding="utf8") as f:
        data = json.load(f)
    if (
        data["schema"] != 5
        or len(data["tracks"]) not in (1, 2)
        or not data["tracks"][0]
    ):
        raise ValueError("Invalid replay")
    return data


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, FIELDS, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return path


def replay_csv(path, data):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["robot", *SERIES])
        for pair in zip(*data["tracks"], strict=True):
            for i, row in enumerate(pair):
                out.writerow([i + 1, *row])
    return path


def bench(
    config, items, suite="drive", notify=None, cancel=None, folder=None, limit=42000
):
    """Separate cold start for each controller. No render contexts in the worker."""
    key = "mode" if suite == "drive" else "planner"
    options = LOCAL if key == "mode" else SOLVERS
    rows = []
    for i, value in enumerate(options):
        if cancel and cancel.is_set():
            return rows
        cfg = dict(config, vision=False, explore=False, noise=False, fog=False)
        cfg[key] = value
        s = Fleet(items=items, **cfg)
        try:
            for tick in range(limit):
                if s.done:
                    break
                if tick % 100 == 0:
                    if cancel and cancel.is_set():
                        return rows
                    if notify:
                        notify(i, value, s.grid.cleaned / s.grid.count)
                    if cancel and cancel.is_set():
                        return rows
                s.step(False)
            data = capture(s, "Benchmark")
            if not s.done:
                data["info"]["state"] = "timeout"
            store_record(data, folder)
            rows.append(data["info"])
        finally:
            s.close()
    if notify:
        notify(len(options), "Done", 1)
    return rows
