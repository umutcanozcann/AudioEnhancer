"""Where an instrument sits between the two speakers, and how to move it.

Position: -1 = left speaker only, 0 = both alike, +1 = right speaker only. It
is measured, not assumed: from the power of the left and the right channel of
the separated instrument.

Moving is an offset, -1..+1. The side one moves away from is handed over to
the other side bit by bit, so nothing of a stereo recording gets lost (a plain
balance control would just switch one side off). The sum is scaled so that no
channel can get louder than it was: the other instruments stay untouched and
nothing is pushed into the limiter. At offset 0 the audio is not changed.
"""

from __future__ import annotations

import math

import numpy as np


def matrix(offset: float) -> np.ndarray:
    """2x2 gains [output][input] for channels (left, right)."""
    d = max(-1.0, min(1.0, float(offset)))
    if d == 0.0:
        return np.eye(2, dtype=np.float32)
    s, c = math.sin(abs(d) * math.pi / 2), math.cos(abs(d) * math.pi / 2)
    g = 1.0 / (1.0 + s)
    c = 0.0 if abs(d) == 1.0 else c
    m = [[g, g * s], [0.0, c]] if d < 0 else [[c, 0.0], [g * s, g]]
    return np.array(m, dtype=np.float32)


def position(left: float, right: float) -> float:
    """From the power of the two channels."""
    if left <= 0.0 and right <= 0.0:
        return 0.0
    return 4.0 / math.pi * math.atan2(math.sqrt(max(right, 0.0)),
                                      math.sqrt(max(left, 0.0))) - 1.0


def moved_position(stats, offset: float) -> float:
    """Position after ``matrix(offset)``. ``stats``: (left power, right power,
    mean of left x right) of the instrument before it."""
    ll, rr, lr = stats
    (a, b), (c, d) = matrix(offset).tolist()
    return position(a * a * ll + b * b * rr + 2 * a * b * lr,
                    c * c * ll + d * d * rr + 2 * c * d * lr)


def offset_for(stats, target: float) -> float:
    """The offset that puts the instrument at ``target`` (as near as it goes)."""
    target = max(-1.0, min(1.0, float(target)))
    here = moved_position(stats, 0.0)
    if abs(target - here) < 1e-3:
        return 0.0
    lo, hi = (0.0, 1.0) if target > here else (-1.0, 0.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if moved_position(stats, mid) < target:
            lo = mid
        else:
            hi = mid
    d = 0.5 * (lo + hi)
    return -1.0 if d < -0.9999 else 1.0 if d > 0.9999 else d
