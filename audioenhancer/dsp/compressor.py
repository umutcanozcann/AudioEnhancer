"""Three-band compressor for taming badly-mastered / lossy sources.

Linkwitz-Riley crossovers (cascaded Butterworth via biquads) split the signal
into low / mid / high bands; each band gets an independent feed-forward
compressor. Bands are summed back. LR crossovers sum flat, so with unity gain
and no compression the output equals the input.

Detection uses a one-pole smoother (single time constant) rather than a
per-sample asymmetric attack/release loop: this keeps the whole stage
vectorised and allocation-light, which is what makes it real-time safe in
Python. It is a deliberate simplification over a mastering-grade compressor.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .biquad import SOSFilter, highpass, lowpass


def _lr4(fs, f0, kind, channels):
    # Linkwitz-Riley 4th order = two cascaded Butterworth 2nd-order sections.
    design = lowpass if kind == "low" else highpass
    return SOSFilter(np.vstack([design(fs, f0, 0.707),
                                design(fs, f0, 0.707)]), channels)


class _BandComp:
    def __init__(self, fs, channels, threshold_db, ratio, attack_ms, release_ms,
                 makeup_db=0.0):
        self.thr = 10.0 ** (threshold_db / 20.0)
        self.ratio = float(ratio)
        self.makeup = 10.0 ** (makeup_db / 20.0)
        # One-pole detector coefficient from the faster (attack) constant.
        tc = max(attack_ms, 1.0) / 1000.0
        self.a = float(np.exp(-1.0 / (tc * fs)))
        self._zi = np.zeros((1, channels), dtype=np.float64)  # detector state

    def process(self, x: np.ndarray) -> np.ndarray:
        # Smoothed envelope of |x| via one-pole IIR, per channel, with state.
        b = [1.0 - self.a]
        a = [1.0, -self.a]
        env, self._zi = lfilter(b, a, np.abs(x), axis=0, zi=self._zi)
        env = np.maximum(env, 1e-9)
        # Static feed-forward gain curve above threshold.
        over = env > self.thr
        gain = np.ones_like(env)
        # gain = (env/thr)^(1/ratio - 1) for samples over threshold
        gain[over] = (env[over] / self.thr) ** (1.0 / self.ratio - 1.0)
        return x * gain * self.makeup


class MultibandCompressor:
    def __init__(self, fs: int, channels: int,
                 low_x: float = 250.0, high_x: float = 4000.0):
        self._lp_low = _lr4(fs, low_x, "low", channels)
        self._hp_low = _lr4(fs, low_x, "high", channels)
        self._lp_mid = _lr4(fs, high_x, "low", channels)
        self._hp_mid = _lr4(fs, high_x, "high", channels)
        self.low = _BandComp(fs, channels, -24, 2.5, 20, 150, makeup_db=1.0)
        self.mid = _BandComp(fs, channels, -22, 2.0, 15, 120, makeup_db=0.5)
        self.high = _BandComp(fs, channels, -26, 2.5, 5, 80, makeup_db=1.0)
        self.enabled = True

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x
        low = self._lp_low.process(x)
        rest = self._hp_low.process(x)
        mid = self._lp_mid.process(rest)
        high = self._hp_mid.process(rest)
        return (self.low.process(low)
                + self.mid.process(mid)
                + self.high.process(high))
