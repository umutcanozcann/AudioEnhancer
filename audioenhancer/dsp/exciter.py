"""Band-limited harmonic exciter (psychoacoustic bandwidth extension).

Lossy codecs (128 kbps MP3, YouTube) low-pass the signal, killing everything
above roughly 15-16 kHz. We cannot recover the original content, but we can
synthesise *plausible* high harmonics from the band just below the cutoff, so
the ear perceives "air" and presence again.

Correct structure (this is what makes it sound like restoration instead of
distortion):

1. Band-pass the source to a seed band just under the codec cutoff
   (default 7-14 kHz) - harmonics are generated **only** from this band.
2. Pass the seed through a gentle asymmetric non-linearity to create harmonics.
3. High-pass the result above the cutoff so only *new* top-octave content is
   kept (we don't touch the frequencies the codec preserved).
4. Mix that back in at a modest level.

Because the enhancer runs this stage at 96 kHz, harmonics generated above
24 kHz alias back only above 24 kHz (inaudible) rather than folding into the
midrange - which is why resampling happens before this stage in the chain.
"""

from __future__ import annotations

import numpy as np

from .biquad import SOSFilter, bandpass, highpass, lowpass


class HarmonicExciter:
    def __init__(self, fs: int, channels: int,
                 seed_low: float = 6000.0, seed_high: float = 13000.0,
                 cutoff: float = 14000.0, amount: float = 0.5,
                 drive: float = 3.0, top: float = 20000.0,
                 even_mix: float = 1.0, odd_mix: float = 0.5):
        self.amount = float(amount)
        self.drive = float(drive)
        self.even_mix = float(even_mix)
        self.odd_mix = float(odd_mix)
        # Seed band-pass: two band-pass sections stacked for a steeper skirt,
        # centred on the geometric mean of the seed band.
        centre = float(np.sqrt(seed_low * seed_high))
        q = centre / max(seed_high - seed_low, 1.0)
        self._seed = SOSFilter(np.vstack([bandpass(fs, centre, q),
                                          bandpass(fs, centre, q)]), channels)
        # Keep only newly generated content in a musical "air" band: above the
        # codec cutoff and below `top` (~20 kHz). The low-pass removes harsh
        # ultrasonic by-products that read as fizz/hiss rather than air.
        top = min(top, fs * 0.49)
        self._post = SOSFilter(np.vstack([
            highpass(fs, cutoff, 0.707),
            highpass(fs, cutoff, 0.707),
            lowpass(fs, top, 0.707),
        ]), channels)

    def _generate(self, seed: np.ndarray) -> np.ndarray:
        # Frequency-doubling by squaring maps the seed band an octave up (a
        # 10 kHz component becomes 20 kHz), repopulating the octave the codec
        # removed; a soft-clip term adds odd harmonics for a smoother, less
        # "buzzy" character. The final tanh bounds the combined signal so loud
        # transients don't spike the generated top end. Everything scales with
        # program level, so quiet passages stay quiet.
        d = seed * self.drive
        sq = d * d                              # even harmonics (octave up)
        cl = np.tanh(d)                         # odd harmonics
        harm = self.even_mix * sq + self.odd_mix * cl
        # Gentle bounding only above unity keeps loud transients from spiking
        # the generated top end, without weakening normal-level excitation.
        return harm / (1.0 + 0.3 * np.abs(harm))

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.amount <= 0.0:
            return x
        seed = self._seed.process(x)
        harm = self._generate(seed)
        harm = self._post.process(harm)
        return x + self.amount * harm.astype(x.dtype, copy=False)
