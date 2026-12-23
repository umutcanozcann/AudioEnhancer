"""Treble correction for FlashSR's full-band output.

FlashSR's treble comes out well above the lossless original. The excess below
was measured against the lossless files of three songs (window 5.12 s, 8 steps,
mid channel). In a blind test on the same songs (22 Dec 2026, one listener) the
two corrected versions took first place every time; the uncorrected model never
reached the first two and was picked as worst twice.

The filter is a short linear-phase FIR. Its delay (``DELAY`` samples) is the
same for every setting, so switching never moves the audio in time.
"""

from __future__ import annotations

import numpy as np

RATE = 48000
TAPS = 513
DELAY = TAPS // 2

# Frequency (Hz) -> how far FlashSR sits above the lossless original (dB).
_EXCESS_HZ = (0, 5000, 7000, 9000, 11000, 13000, 14500, 15500, 16500, 17500,
              19000, 21000, 22000, 23000, 24000)
_EXCESS_DB = (0, 0.3, 1.3, 3.0, 4.9, 9.4, 13.0, 13.0, 15.7, 16.1,
              16.6, 17.9, 18.0, 54.0, 54.0)

MODES = ("full", "half", "trim16")


def correction_db(mode: str, freqs: np.ndarray) -> np.ndarray:
    """Gain (dB, <= 0) of a brightness mode at ``freqs``."""
    excess = np.interp(freqs, _EXCESS_HZ, _EXCESS_DB)
    if mode == "half":          # half of the excess, from 6-8 kHz up
        return -0.5 * excess * np.clip((freqs - 6000) / 2000, 0, 1)
    if mode == "trim16":        # untouched to 15 kHz, original level above 16.5
        return -excess * np.clip((freqs - 15000) / 1500, 0, 1)
    return np.zeros_like(excess)


def _kernel(mode: str) -> np.ndarray:
    if mode not in ("half", "trim16"):
        h = np.zeros(TAPS)
        h[DELAY] = 1.0
        return h
    n = 8192
    f = np.fft.rfftfreq(n, 1.0 / RATE)
    h = np.fft.irfft(10 ** (correction_db(mode, f) / 20), n)
    return np.roll(h, DELAY)[:TAPS] * np.hanning(TAPS + 2)[1:-1]


class BrightnessFilter:
    """Streaming mono FIR; the output is ``DELAY`` samples late."""

    def __init__(self, mode: str = "full"):
        self._hist = np.zeros(TAPS - 1, dtype=np.float64)
        self._h = _kernel(mode)
        self._next = None
        self.mode = mode

    def set_mode(self, mode: str) -> None:
        if mode in MODES and mode != self.mode:
            self.mode = mode
            self._next = _kernel(mode)      # picked up by the next block

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        from scipy.signal import oaconvolve
        buf = np.concatenate((self._hist, x))
        self._hist = buf[-(TAPS - 1):].copy()
        y = oaconvolve(buf, self._h, mode="valid")
        nxt, self._next = self._next, None
        if nxt is not None:                 # 20 ms crossfade, no click
            fade = np.ones(n)
            m = min(n, RATE // 50)
            fade[:m] = np.linspace(0.0, 1.0, m)
            y = y + fade * (oaconvolve(buf, nxt, mode="valid") - y)
            self._h = nxt
        return y.astype(np.float32)
