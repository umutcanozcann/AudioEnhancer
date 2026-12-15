"""Output safety limiter (soft-knee, brick-wall ceiling).

This is the last stage before the DAC. Its job is to guarantee the ceiling is
never exceeded after the exciter/compressor have added level, not to act as a
loudness maximiser (the multiband compressor already handles dynamics).

Implementation is a stateless soft-knee saturator: below ``threshold`` the
signal is untouched; above it, level is smoothly bent so the output asymptotes
to ``ceiling`` and can never overshoot. Being stateless it is trivially
real-time safe and introduces no latency. A true look-ahead limiter (zero
distortion on transients, at the cost of latency + per-sample recursion) is a
documented future upgrade; for a chain whose dynamics are already tamed
upstream, the soft knee is transparent in normal use.
"""

from __future__ import annotations

import numpy as np


class Limiter:
    def __init__(self, ceiling_db: float = -0.3, threshold_db: float = -3.0):
        self.ceiling = 10.0 ** (ceiling_db / 20.0)
        self.threshold = 10.0 ** (threshold_db / 20.0)
        self.enabled = True

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x
        c, t = self.ceiling, self.threshold
        span = max(c - t, 1e-6)
        mag = np.abs(x)
        over = mag > t
        if not over.any():
            return x
        out = x.copy()
        # Smoothly map [t, inf) -> [t, c) with a tanh knee; sign preserved.
        excess = (mag[over] - t) / span
        limited = t + span * np.tanh(excess)
        out[over] = np.sign(x[over]) * limited
        return out
