"""NumPy inference for the original CPU checkpoints; no ROS or torch required."""

from pathlib import Path

import numpy as np

from .room import ACTIONS

LAYERS = {"ppo": ("body.0", "body.2", "mu"), "ddqn": ("net.0", "net.2", "net.4")}


class Policy:
    def __init__(self, kind, path):
        self.kind = kind
        dims = [29, 128, 128, 2 if kind == "ppo" else 6]
        self.layers = []
        with np.load(Path(path), allow_pickle=False) as params:
            for i, name in enumerate(LAYERS[kind]):
                w, b = (params[f"{name}.{key}"] for key in ("weight", "bias"))
                if w.shape != (dims[i + 1], dims[i]) or b.shape != (dims[i + 1],):
                    raise ValueError(f"Wrong shape for {name}")
                if not all(
                    a.dtype == np.float32 and np.isfinite(a).all() for a in (w, b)
                ):
                    raise ValueError("Expected finite float32 weights")
                self.layers.append((w, b))

    def output(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (29,) or not np.isfinite(x).all():
            raise ValueError("Expected 29 finite inputs")
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < 2:
                x = np.tanh(x) if self.kind == "ppo" else np.maximum(x, 0)
        return x

    def __call__(self, observation):
        raw = self.output(observation)
        return np.tanh(raw) if self.kind == "ppo" else ACTIONS[raw.argmax()]
