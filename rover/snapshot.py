"""Versioned fleet snapshots. No object deserialization or executable payloads."""

import json
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

from .worlds import Item

MAP = ("origin", "static_grid", "dynamic_grid", "hit_streak", "miss_streak")
SKIP = {
    "net",
    "grid",
    "router",
    "body",
    "site",
    "spin",
    "charges",
    "homecost",
    "frame",
    "mask",
    "prefix",
    "index",
    "dock",
}


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, deque):
        return list(x)
    raise TypeError(type(x).__name__)


def save(s, path):
    physics = np.empty(mj.mj_stateSize(s.m, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(s.m, s.d, physics, mj.mjtState.mjSTATE_INTEGRATION)
    agents = [
        dict(
            state={k: v for k, v in vars(a).items() if k not in SKIP},
            circles=a.router.circles,
            calls=a.router.calls,
            fallbacks=a.router.fallbacks,
        )
        for a in s.units
    ]
    data = dict(
        schema=4,
        config=s.config(),
        items=[i.dump() for i in s.items],
        agents=agents,
        focus=s.pilot.index,
        physics=physics,
        heat=s.grid.heat,
        present=s.present,
        random=s.rng.bit_generator.state,
        mission=[
            s.tick,
            s.contacts,
            s.min_range,
            s.min_sep,
            s.lock,
            s.hazard,
            s.expires,
            s.reassigned,
        ],
        survey=[s.survey.seen, s.survey.updates, s.survey.corrections],
        map={k: getattr(s.mapper.map, k) for k in MAP},
    )
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, default=plain, separators=(",", ":"), allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(p)


def load(cls, path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if data.get("schema") != 4:
        raise ValueError("Choose a Fleet V4 or V5 checkpoint")
    s = cls(**data["config"], items=[Item(**d) for d in data["items"]])
    state = np.asarray(data["physics"], float)
    if (
        state.shape != (mj.mj_stateSize(s.m, mj.mjtState.mjSTATE_INTEGRATION),)
        or not np.isfinite(state).all()
    ):
        raise ValueError("Invalid simulation state")
    mj.mj_setState(s.m, s.d, state, mj.mjtState.mjSTATE_INTEGRATION)
    s.grid.heat[:] = data["heat"]
    s.grid.cleaned = int(np.count_nonzero(s.grid.heat))
    s.present[:] = data["present"]
    s.rng.bit_generator.state = data["random"]
    (
        s.tick,
        s.contacts,
        s.min_range,
        s.min_sep,
        s.lock,
        s.hazard,
        s.expires,
        s.reassigned,
    ) = data["mission"]
    s.survey.seen[:], s.survey.updates, s.survey.corrections = data["survey"]
    m = s.mapper.map
    for k in MAP:
        setattr(m, k, np.array(data["map"][k], dtype=getattr(m, k).dtype))
    if (
        m.origin.shape != (2,)
        or m.static_grid.ndim != 2
        or any(getattr(m, k).shape != m.static_grid.shape for k in MAP[2:])
    ):
        raise ValueError("Invalid occupancy grid")
    for a, d in zip(s.units, data["agents"], strict=True):
        values = d["state"]
        if set(values) != set(vars(a)) - SKIP:
            raise ValueError("Invalid unit state")
        a.switch(values["mode"])
        for k, v in values.items():
            setattr(a, k, v)
        a.jobs = deque(a.jobs)
        a.zone = np.asarray(a.zone, bool)
        a.scan = np.asarray(a.scan, float)
        if (
            a.zone.shape != s.grid.safe.shape
            or a.scan.shape != s.angles.shape
            or len(a.history) != s.tick
        ):
            raise ValueError("Checkpoint mismatch")
        if a.estimate is not None:
            a.estimate = np.asarray(a.estimate, float)
            a.previous = np.asarray(a.previous, float)
        a.router.circles = d["circles"]
        a.router.calls = d["calls"]
        a.router.fallbacks = d["fallbacks"]
    s.focus(data["focus"])
    s.visuals()
    mj.mj_forward(s.m, s.d)
    return s
