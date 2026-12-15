"""The DSP restoration chain and its presets.

Signal flow (matches the advisor-reviewed order):

    input @ in_rate
      -> subsonic high-pass + pre-EQ / de-harsh   (native rate)
      -> resample to 96 kHz                        (StreamingResampler)
      -> harmonic exciter                          (non-linear, at 96 kHz)
      -> 3-band compressor
      -> stereo imager
      -> soft-knee limiter
      -> output gain
    output @ out_rate (default 96 kHz)

Resampling happens *before* the exciter so the harmonics it generates fold
above 24 kHz (inaudible) instead of aliasing into the audible band.

``Chain.process(block)`` takes ``[frames, channels]`` float32 at the input
rate and returns ``[frames', channels]`` float32 at the output rate. All stages
hold their own state between calls, so block size may vary and the stream stays
continuous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from . import biquad
from .biquad import SOSFilter
from .compressor import MultibandCompressor
from .exciter import HarmonicExciter
from .limiter import Limiter
from .resample import StreamingResampler
from .stereo import StereoImager


@dataclass
class Preset:
    name: str = "Music Restore"
    highpass_hz: float = 24.0
    # pre_eq entries: (kind, freq, gain_db, q); kind in {peaking, low_shelf, high_shelf}
    pre_eq: List[Tuple[str, float, float, float]] = field(default_factory=list)
    exciter_on: bool = True
    exciter_amount: float = 0.5
    exciter_drive: float = 3.0
    exciter_seed: Tuple[float, float] = (6000.0, 13000.0)
    exciter_cutoff: float = 14000.0
    multiband_on: bool = True
    # post-EQ (after restoration, at 96 kHz): gentle "air" high-shelf and
    # "warmth" low-shelf. 0 dB = off.
    air_db: float = 0.0
    air_hz: float = 11000.0
    warmth_db: float = 0.0
    warmth_hz: float = 110.0
    stereo_on: bool = True
    stereo_width: float = 1.15
    stereo_mono_below: float = 150.0
    limiter_ceiling_db: float = -0.3
    limiter_threshold_db: float = -3.0
    output_gain_db: float = 0.0


def default_presets() -> dict:
    return {
        "Music Restore": Preset(
            air_db=1.5, air_hz=11000.0, warmth_db=1.0, warmth_hz=100.0,
        ),
        "Hi-Fi": Preset(
            name="Hi-Fi",
            # Fills only the very top and leans on the air shelf for openness,
            # so it stays clean on already-decent sources.
            exciter_amount=0.4, exciter_drive=2.6,
            exciter_seed=(7000.0, 14000.0), exciter_cutoff=15000.0,
            air_db=2.0, air_hz=12000.0, warmth_db=1.0, warmth_hz=90.0,
            stereo_width=1.12,
        ),
        "YouTube Fix": Preset(
            name="YouTube Fix",
            pre_eq=[("peaking", 3200.0, -2.0, 1.2)],  # tame lossy harshness
            exciter_amount=0.7, exciter_drive=3.2, exciter_cutoff=13000.0,
            air_db=1.5, air_hz=11000.0, stereo_width=1.2,
        ),
        "Gentle": Preset(
            name="Gentle", exciter_amount=0.2, exciter_drive=1.6,
            multiband_on=False, air_db=1.0, stereo_width=1.08,
        ),
        "Transparent (bypass DSP)": Preset(
            name="Transparent (bypass DSP)", highpass_hz=10.0,
            exciter_on=False, multiband_on=False, stereo_on=False,
            limiter_threshold_db=-1.0,
        ),
    }


class Chain:
    def __init__(self, preset: Preset, in_rate: int, out_rate: int = 96000,
                 channels: int = 2):
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.channels = channels
        self._build(preset)

    def _build(self, preset: Preset):
        self.preset = preset
        fs_in, fs_out = self.in_rate, self.out_rate
        ch = self.channels

        # --- native-rate pre stage: subsonic HP + optional EQ, as one cascade
        sections = [biquad.highpass(fs_in, preset.highpass_hz, 0.707)]
        for kind, f, g, q in preset.pre_eq:
            if kind == "peaking":
                sections.append(biquad.peaking(fs_in, f, g, q))
            elif kind == "low_shelf":
                sections.append(biquad.low_shelf(fs_in, f, g, q))
            elif kind == "high_shelf":
                sections.append(biquad.high_shelf(fs_in, f, g, q))
        self._pre = SOSFilter(np.vstack(sections), ch)

        self._resampler = StreamingResampler(fs_in, fs_out, ch)

        self._exciter = HarmonicExciter(
            fs_out, ch, seed_low=preset.exciter_seed[0],
            seed_high=preset.exciter_seed[1], cutoff=preset.exciter_cutoff,
            amount=preset.exciter_amount if preset.exciter_on else 0.0,
            drive=preset.exciter_drive)

        self._mbc = MultibandCompressor(fs_out, ch)
        self._mbc.enabled = preset.multiband_on

        # Post-EQ: air (high-shelf) + warmth (low-shelf), applied after dynamics
        # so the compressor doesn't squash the openness back out.
        post = []
        if preset.warmth_db:
            post.append(biquad.low_shelf(fs_out, preset.warmth_hz,
                                         preset.warmth_db, 0.707))
        if preset.air_db:
            post.append(biquad.high_shelf(fs_out, preset.air_hz,
                                          preset.air_db, 0.707))
        self._post_eq = SOSFilter(np.vstack(post), ch) if post else None

        self._stereo = StereoImager(fs_out, preset.stereo_width,
                                    preset.stereo_mono_below)
        self._stereo.enabled = preset.stereo_on

        self._limiter = Limiter(preset.limiter_ceiling_db,
                                preset.limiter_threshold_db)
        self._out_gain = 10.0 ** (preset.output_gain_db / 20.0)

    def set_preset(self, preset: Preset):
        """Rebuild the chain for a new preset (call outside the audio callback)."""
        self._build(preset)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.shape[0] == 0:
            return np.zeros((0, self.channels), dtype=np.float32)
        y = self._pre.process(x)
        y = self._resampler.process(y)          # -> out_rate
        # The streaming resampler buffers latency, so early/short blocks can
        # come back empty; downstream stages need at least one frame.
        if y.shape[0] == 0:
            return np.zeros((0, self.channels), dtype=np.float32)
        y = self._exciter.process(y)
        y = self._mbc.process(y)
        if self._post_eq is not None:
            y = self._post_eq.process(y)
        y = self._stereo.process(y)
        if self._out_gain != 1.0:
            y = y * self._out_gain
        y = self._limiter.process(y)
        return np.ascontiguousarray(y.astype(np.float32, copy=False))
