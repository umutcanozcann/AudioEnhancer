"""DSP restoration backend - the one that works today, on CPU, in real time."""

from __future__ import annotations

import numpy as np

from ..dsp import Chain, Preset
from ..dsp.resample import StreamingResampler
from .base import EnhancerBackend


class DSPBackend(EnhancerBackend):
    name = "DSP Restore"

    def __init__(self, preset: Preset, in_rate: int, out_rate: int = 96000,
                 channels: int = 2):
        self.out_rate = out_rate
        self._preset, self._channels = preset, channels
        self._chain = Chain(preset, in_rate, out_rate, channels)
        # Dry path for the A/B button. Kept running at all times so its
        # resampler state never goes stale (DSP is ~22x real-time; the extra
        # conversion costs nothing).
        self._dry_rs = StreamingResampler(in_rate, out_rate, channels)

    def set_preset(self, preset: Preset) -> None:
        self._preset = preset
        self._chain.set_preset(preset)

    def set_in_rate(self, rate: int) -> bool:
        """The source now delivers at ``rate``: the chain is designed anew."""
        self._chain = Chain(self._preset, rate, self.out_rate, self._channels)
        self._dry_rs = StreamingResampler(rate, self.out_rate, self._channels)
        return True

    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        dry = self._dry_rs.process(block if ref is None else ref)
        return self._chain.process(block), dry
