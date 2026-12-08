"""Construct rolling forecast tasks with complete observed outcomes."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    context: np.ndarray
    target: np.ndarray
    origin: np.ndarray


def make_windows(raw, filled, timestamps, start, stop, context, horizon, stride=1, cap=None):
    if cap is not None and cap < 1:
        raise ValueError("Origin cap must be positive")
    origins = []
    for origin in range(max(start, context), stop - horizon + 1, stride):
        history = filled[origin - context:origin]
        truth = raw[origin:origin + horizon, 0]
        if np.isfinite(history).all() and np.isfinite(truth).all():
            origins.append(origin)
    if not origins:
        raise ValueError(f"No valid windows in rows {start}:{stop}")
    if cap is not None and len(origins) > cap:
        selected = np.linspace(0, len(origins) - 1, cap, dtype=int)
        origins = [origins[i] for i in selected]
    origins = np.asarray(origins)
    assert (origins >= start).all() and (origins + horizon <= stop).all()
    return Windows(
        np.stack([filled[i - context:i] for i in origins]),
        np.stack([raw[i:i + horizon, 0] for i in origins]),
        timestamps[origins],
    )
