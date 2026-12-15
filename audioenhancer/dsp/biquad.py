"""RBJ biquad design + stateful cascaded (SOS) filtering.

Filters keep their delay state (``zi``) between calls so a stream can be
processed block-by-block with no discontinuity at block boundaries. This is
the property the real-time engine relies on: identical output whether the
audio arrives as one long array or as 512-frame callback blocks.

All designs return a single second-order section (SOS) row:
    [b0, b1, b2, 1, a1, a2]   (already normalised by a0)
so several can be stacked into an ``(n_sections, 6)`` array for a cascade.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt


# --------------------------------------------------------------------------- #
# RBJ Audio-EQ-Cookbook designs. Each returns a 1x6 SOS row.
# --------------------------------------------------------------------------- #
def _norm(b0, b1, b2, a0, a1, a2):
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def peaking(fs, f0, gain_db, q):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    return _norm(1 + alpha * A, -2 * cw, 1 - alpha * A,
                 1 + alpha / A, -2 * cw, 1 - alpha / A)


def low_shelf(fs, f0, gain_db, q=0.707):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    tsa = 2 * np.sqrt(A) * alpha
    return _norm(
        A * ((A + 1) - (A - 1) * cw + tsa),
        2 * A * ((A - 1) - (A + 1) * cw),
        A * ((A + 1) - (A - 1) * cw - tsa),
        (A + 1) + (A - 1) * cw + tsa,
        -2 * ((A - 1) + (A + 1) * cw),
        (A + 1) + (A - 1) * cw - tsa,
    )


def high_shelf(fs, f0, gain_db, q=0.707):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    tsa = 2 * np.sqrt(A) * alpha
    return _norm(
        A * ((A + 1) + (A - 1) * cw + tsa),
        -2 * A * ((A - 1) + (A + 1) * cw),
        A * ((A + 1) + (A - 1) * cw - tsa),
        (A + 1) - (A - 1) * cw + tsa,
        2 * ((A - 1) - (A + 1) * cw),
        (A + 1) - (A - 1) * cw - tsa,
    )


def highpass(fs, f0, q=0.707):
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    return _norm((1 + cw) / 2, -(1 + cw), (1 + cw) / 2,
                 1 + alpha, -2 * cw, 1 - alpha)


def lowpass(fs, f0, q=0.707):
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    return _norm((1 - cw) / 2, 1 - cw, (1 - cw) / 2,
                 1 + alpha, -2 * cw, 1 - alpha)


def bandpass(fs, f0, q):
    """Constant-skirt-gain (0 dB peak) band-pass."""
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    return _norm(alpha, 0.0, -alpha, 1 + alpha, -2 * cw, 1 - alpha)


# --------------------------------------------------------------------------- #
# Stateful cascade
# --------------------------------------------------------------------------- #
class SOSFilter:
    """A cascade of biquads with persistent state, for [frames, channels] input.

    ``sos`` is an (n_sections, 6) array (stack rows from the designers above).
    State is allocated once at construction; ``process`` does not allocate the
    state array, so it is safe to call from the audio callback.
    """

    def __init__(self, sos: np.ndarray, channels: int):
        self.sos = np.ascontiguousarray(sos, dtype=np.float64)
        n = self.sos.shape[0]
        # scipy expects zi shape (n_sections,) + x.shape with filtered axis -> 2
        # for x = (frames, channels) filtered along axis 0 -> (n_sections, 2, channels)
        self.zi = np.zeros((n, 2, channels), dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y

    def reset(self):
        self.zi[:] = 0.0
