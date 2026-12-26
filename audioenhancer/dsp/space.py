"""Depth and height for the instruments on the stage.

Depth: what stands further back in a hall is not only quieter. The air takes
some of its treble and the hall answers it more than what stands in front. How
far back an instrument is follows from its level (0 dB and louder: in front,
nothing is done to it; -24 dB: at the back).

Height: two loudspeakers cannot play from above. The ear judges height by peaks
and dips the outer ear makes in the treble, so those are imitated, gently. It
colours the sound and works differently for every listener; it is off unless
chosen for an instrument.

Everything is linear, so instruments are not filtered one by one: each is sent
to four stereo buses (air, room, up, down) and the buses are processed once.
With nothing sent the audio is not touched at all, to the last bit.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import butter, sosfilt

BACK_DB = 24.0                      # this far down = at the back
ROOM_S = 1.5                        # length of the hall's answer
AIR, ROOM, UP, DOWN = range(4)


def distance(gain: float) -> float:
    """0 in front .. 1 at the back, from an instrument's gain."""
    if gain >= 1.0 or gain <= 0.0:
        return 0.0
    return min(1.0, -20.0 * float(np.log10(gain)) / BACK_DB) ** 0.8


def sends(gains, heights, depth: float) -> np.ndarray:
    """[bus, instrument] amounts."""
    far = np.array([distance(g) for g in gains], dtype=np.float32)
    h = np.asarray(heights, dtype=np.float32)
    return np.stack((far * min(1.0, 1.4 * depth), far * depth,
                     np.clip(h, 0, 1), np.clip(-h, 0, 1)))


def _peak(rate, f, db, q):
    a, w = 10 ** (db / 40), 2 * np.pi * min(f, 0.45 * rate) / rate
    al, c = np.sin(w) / (2 * q), np.cos(w)
    s = np.array([1 + al * a, -2 * c, 1 - al * a, 1 + al / a, -2 * c, 1 - al / a])
    return s / s[3]


def _high_shelf(rate, f, db):
    a, w = 10 ** (db / 40), 2 * np.pi * f / rate
    c, r = np.cos(w), np.sqrt(2 * a) * np.sin(w)
    s = np.array([a * ((a + 1) + (a - 1) * c + r), -2 * a * ((a - 1) + (a + 1) * c),
                  a * ((a + 1) + (a - 1) * c - r), (a + 1) - (a - 1) * c + r,
                  2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - r])
    return s / s[3]


def hall(rate: int) -> np.ndarray:
    """Impulse response [2, n] of an imagined hall: a few first reflections,
    then noise that dies away, the treble sooner than the middle."""
    rng = np.random.default_rng(1910)
    n = int(ROOM_S * rate)
    t = np.arange(n) / rate
    out = np.zeros((2, n))
    edges = [200.0, 500.0, 1200.0, 3000.0, 7000.0, 14000.0]
    rt60 = [1.5, 1.4, 1.2, 0.9, 0.55]
    for lo, hi, rt in zip(edges, edges[1:], rt60):
        noise = sosfilt(butter(2, [lo, hi], "bandpass", fs=rate, output="sos"),
                        rng.standard_normal((2, n)), axis=1)
        noise /= np.sqrt((noise ** 2).mean())
        out += noise * 10 ** (-3.0 * t / rt) * np.sqrt(1000.0 / (lo + hi))
    out *= np.clip(t / 0.03, 0, 1) ** 2             # the dense part builds up
    out /= np.sqrt((out ** 2).sum(axis=1, keepdims=True))
    first = np.zeros((2, n))
    for ms, g in ((4, .5), (9, .42), (15, .38), (22, .3), (31, .27), (43, .2)):
        for ch in (0, 1):                           # not alike left and right
            first[ch, int((ms + rng.uniform(-1.5, 1.5)) * rate / 1000)] += g * rng.choice((-1, 1))
    first = sosfilt(butter(1, [250.0, 5000.0], "bandpass", fs=rate, output="sos"), first, axis=1)
    out = 0.85 * out + 0.9 * first
    out *= np.clip((ROOM_S - t) / 0.1, 0, 1)        # no edge at the end
    return (out / np.sqrt((out ** 2).sum(axis=1).mean())).astype(np.float32)


class _Convolver:
    """Stereo convolution with a long response in pieces of ``size`` samples.
    The result comes one piece late: about 20 ms, as in a hall of some size."""

    def __init__(self, ir, size):
        self.n = size
        k = -(-ir.shape[1] // size)
        ir = np.pad(ir, ((0, 0), (0, k * size - ir.shape[1]))).reshape(2, k, size)
        self.h = rfft(ir, 2 * size, axis=2).astype(np.complex64)
        self.past = np.zeros_like(self.h)           # spectra of the last pieces
        self.at, self.k = 0, k
        self.fill = 0
        self.x = np.zeros((2, 2 * size), dtype=np.float32)
        self.y = np.zeros((2, size), dtype=np.float32)

    def process(self, x):
        """[n, 2] -> [n, 2]; any n."""
        out, i, m = np.empty_like(x), 0, self.n
        while i < len(x):
            c = min(len(x) - i, m - self.fill)
            a = self.fill
            out[i:i + c] = self.y[:, a:a + c].T
            self.x[:, m + a:m + a + c] = x[i:i + c].T
            self.fill, i = a + c, i + c
            if self.fill == m:
                self._piece()
        return out

    def _piece(self):
        m, k = self.n, self.k
        self.at = (self.at - 1) % k
        self.past[:, self.at] = rfft(self.x, axis=1)
        a = self.at                                 # newest first, in two runs
        s = np.einsum("ckf,ckf->cf", self.past[:, a:], self.h[:, :k - a])
        if a:
            s += np.einsum("ckf,ckf->cf", self.past[:, :a], self.h[:, k - a:])
        self.y = irfft(s, 2 * m, axis=1)[:, m:].astype(np.float32)
        self.x[:, :m] = self.x[:, m:]
        self.fill = 0


class Space:
    """Makes what the buses add to the mix."""

    def __init__(self, rate: int):
        rate = int(rate)
        size = 1024 if rate <= 50000 else 2048 if rate <= 100000 else 4096
        self.room = _Convolver(hall(rate), size)
        self.hold = int((ROOM_S + 0.1) * rate)      # keep going this long after the last send
        self.sos = {AIR: np.stack([_high_shelf(rate, 4500.0, -9.0)]),
                    UP: np.stack([_peak(rate, 8000.0, 5.0, 1.6), _peak(rate, 4000.0, -2.5, 1.4)]),
                    DOWN: np.stack([_peak(rate, 7000.0, -7.0, 1.8), _high_shelf(rate, 10000.0, -3.0)])}
        self.state = {b: np.zeros((len(s), 2, 2)) for b, s in self.sos.items()}
        self.busy = dict.fromkeys(self.sos, False)
        self.now = None                             # matrix in effect
        self.left = 0

    def process(self, parts: np.ndarray, want):
        """parts [n, stems, 2], want [buses, stems, out, in] or None -> what to
        add to the mix [n, 2], or None. A new ``want`` is faded in."""
        n, k, _ = parts.shape
        if want is not None and not want.any():
            want = None
        if n == 0 or (want is None and self.now is None and self.left <= 0):
            return None
        bus = np.zeros((n, 8), dtype=np.float32)
        if want is not None or self.now is not None:
            flat = parts.reshape(n, 2 * k)
            new = np.zeros((4, k, 2, 2), np.float32) if want is None else want
            old = np.zeros_like(new) if self.now is None else self.now
            m = lambda w: w.transpose(1, 3, 0, 2).reshape(2 * k, 8)     # noqa: E731
            if want is self.now or np.array_equal(new, old):
                bus = flat @ m(new)
            else:
                r = (np.arange(1, n + 1, dtype=np.float32) / n)[:, None]
                bus = flat @ m(old)
                bus += r * (flat @ m(new) - bus)
            self.now, self.left = want, self.hold
        else:
            self.left -= n
        out = np.zeros((n, 2), dtype=np.float32)
        for b, sos in self.sos.items():
            x = bus[:, 2 * b:2 * b + 2]
            if not x.any() and not self.busy[b]:
                continue                            # nobody uses it
            self.busy[b] = x.any()                  # one more block for its tail
            y, self.state[b] = sosfilt(sos, x, axis=0, zi=self.state[b])
            out += (y - x).astype(np.float32)
        out += self.room.process(bus[:, 2 * ROOM:2 * ROOM + 2])
        return out
