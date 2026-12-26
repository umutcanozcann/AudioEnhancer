"""Spectrum with one value per pixel, for a display that follows the music.

One FFT cannot do both: long enough for the bass it smears the attacks, short
enough for the attacks it turns the bass into steps. So three window lengths
are taken around the same moment and blended by frequency. All of them are
centred on the sound that is being heard, as far as the audio waiting in the
driver's buffer allows, so the long one does not lag behind the short one.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft

F_MIN, F_MAX = 20.0, 22000.0
FLOOR = -140.0


def sizes(rate: int) -> tuple:
    """Window lengths for bass, middle and treble: about 0.37, 0.09, 0.023 s."""
    k = 1 if rate <= 50000 else 2 if rate <= 100000 else 4
    return 16384 * k, 4096 * k, 1024 * k


class Analyzer:
    """``update`` with the newest audio, then read ``db`` [signals, points]."""

    def __init__(self, rate: int, points: int):
        self.rate, self.points = int(rate), int(points)
        self.freqs = np.geomspace(F_MIN, F_MAX, points)
        self.sizes = sizes(self.rate)
        self._plans = [self._plan(n) for n in self.sizes]
        lo = self._smooth(np.log2(self.freqs / 140.0) / 1.5)
        hi = self._smooth(np.log2(self.freqs / 1600.0) / 1.5)
        self._mix = np.stack((1 - lo, lo * (1 - hi), hi)).astype(np.float32)
        self._parts = [None, None, None]
        self._turn = 0
        self.db = None

    @staticmethod
    def _smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)

    def _plan(self, n):
        """Bins -> points: between the bins a cubic, above it the loudest bin."""
        w = np.hanning(n).astype(np.float32)
        step = self.rate / n
        x = self.freqs / step
        edge = np.geomspace(F_MIN, F_MAX, 2 * self.points + 1)[::2] if self.points > 1 else x
        edge = np.concatenate((edge, [F_MAX * F_MAX / edge[-2]]))[:self.points + 1] / step
        a = np.floor(edge[:-1]).astype(int)
        b = np.maximum(np.ceil(edge[1:]).astype(int), a + 1)
        top = n // 2
        i = np.clip(np.floor(x).astype(int), 1, top - 2)
        t = np.clip(x - i, 0, 1)
        cubic = np.stack((-.5 * t + t * t - .5 * t ** 3, 1 - 2.5 * t * t + 1.5 * t ** 3,
                          .5 * t + 2 * t * t - 1.5 * t ** 3, -.5 * t * t + .5 * t ** 3))
        wide = (b - a) > 2
        return (w, 2.0 / float(w.sum()), i, cubic.astype(np.float32), wide,
                np.clip(a[wide], 0, top), np.clip(b[wide], 1, top + 1), x > top)

    def _one(self, k, x):
        w, scale, i, cubic, wide, a, b, out = self._plans[k]
        p = np.abs(rfft(x * w, axis=1)) * scale
        p = p * p + 1e-14
        db = 10 * np.log10(p)
        y = (db[:, i - 1] * cubic[0] + db[:, i] * cubic[1]
             + db[:, i + 1] * cubic[2] + db[:, i + 2] * cubic[3])
        if len(a):
            q = np.concatenate((p, np.full((len(p), 1), 1e-14, dtype=p.dtype)), axis=1)
            cut = np.empty(2 * len(a), dtype=np.intp)
            cut[0::2], cut[1::2] = a, b
            y[:, wide] = 10 * np.log10(np.maximum.reduceat(q, cut, axis=1)[:, ::2])
        y[:, out] = FLOOR
        return y.astype(np.float32)

    def update(self, x: np.ndarray, ahead: int) -> np.ndarray:
        """x: float32 [signals, samples], the last ``ahead`` of which are not
        heard yet. The two long windows change slowly and take turns."""
        now = x.shape[1] - ahead
        todo = {2, self._turn % 2}
        self._turn += 1
        for k, n in enumerate(self.sizes):
            if k not in todo and self._parts[k] is not None:
                continue
            end = min(x.shape[1], now + n // 2)
            if end < n:
                part = np.zeros((x.shape[0], n), dtype=np.float32)
                part[:, n - end:] = x[:, :end]
            else:
                part = x[:, end - n:end]
            self._parts[k] = self._one(k, part)
        self.db = sum(p * m for p, m in zip(self._parts, self._mix))
        return self.db
