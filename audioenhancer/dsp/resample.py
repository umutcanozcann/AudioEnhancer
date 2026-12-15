"""Sample-rate conversion, built on the SoX resampler (``soxr``).

``soxr`` gives audiophile-grade polyphase SRC and, crucially, a *stateful*
streaming API (``ResampleStream``) whose block-by-block output is bit-identical
to processing the whole signal at once - so there are no glitches at block
boundaries and the real-time engine can feed it arbitrary block sizes.

* ``resample_whole`` - one-shot conversion for the offline file harness.
* ``StreamingResampler`` - continuous block conversion for the engine.

Quality is fixed at 'VHQ' (very high quality) - the whole point of the app is a
genuine 96 kHz stream, and the CPU cost is negligible next to the DSP/AI stages.
"""

from __future__ import annotations

import numpy as np
import soxr

QUALITY = "VHQ"


def resample_whole(x: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    if in_rate == out_rate:
        return np.ascontiguousarray(x, dtype=np.float32)
    y = soxr.resample(np.ascontiguousarray(x, dtype=np.float32),
                      in_rate, out_rate, quality=QUALITY)
    return np.ascontiguousarray(y, dtype=np.float32)


class StreamingResampler:
    """Continuous, glitch-free block resampler (SoX, stateful)."""

    def __init__(self, in_rate: int, out_rate: int, channels: int):
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.channels = channels
        self.passthrough = (in_rate == out_rate)
        if not self.passthrough:
            self._rs = soxr.ResampleStream(
                in_rate, out_rate, channels, dtype="float32", quality=QUALITY)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if self.passthrough:
            return x
        y = self._rs.resample_chunk(x, last=False)
        return np.ascontiguousarray(y, dtype=np.float32)

    def reset(self):
        if not self.passthrough:
            self._rs = soxr.ResampleStream(
                self.in_rate, self.out_rate, self.channels,
                dtype="float32", quality=QUALITY)
