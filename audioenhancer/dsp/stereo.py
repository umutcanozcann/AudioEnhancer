"""Stereo imager: mid/side width control with mono-bass protection.

width = 1.0 leaves the image untouched. >1 widens by boosting the side
component, <1 narrows. Low frequencies are kept mono (removed from the side
channel below ``mono_below`` Hz) so widening never smears the bass or causes
phase problems on the DALI Oberon 3.

Mono input is passed through unchanged.
"""

from __future__ import annotations

import numpy as np

from .biquad import SOSFilter, highpass


class StereoImager:
    def __init__(self, fs: int, width: float = 1.15, mono_below: float = 150.0):
        self.width = float(width)
        # High-pass applied to the SIDE signal -> bass stays mono. The side
        # signal is mono by construction (0.5*(L-R)), so this filter is built
        # for a single channel and fed shape (frames, 1) - do not change to 2.
        self._side_hp = SOSFilter(highpass(fs, mono_below, 0.707), channels=1)
        self.enabled = True

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled or x.shape[1] < 2:
            return x
        left = x[:, 0]
        right = x[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        # Keep only mid/high frequencies in the side channel, then widen.
        side_hf = self._side_hp.process(side[:, None])[:, 0]
        side = side_hf * self.width
        out = np.empty_like(x)
        out[:, 0] = mid + side
        out[:, 1] = mid - side
        if x.shape[1] > 2:
            out[:, 2:] = x[:, 2:]
        return out
