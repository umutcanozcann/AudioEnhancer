"""Live spectrum comparison: what the backend actually adds.

Draws two curves on a log-frequency axis - the original (dry) and what is being
played (wet), both of the same moment - and shades the region where the output has more
energy than the input. That shaded area *is* the restoration: with FlashSR you
see it appear above the codec cutoff; with Apollo you see it spread across the
band instead; with the DSP chain you see the exciter's top-octave lift.

The engine hands over ~72 log-spaced band levels of the audio at the DAC, so the
picture follows the music even while a model is busy for seconds.
"""

from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .i18n import t

FMIN, FMAX = 30.0, 24000.0
DB_MIN, DB_MAX = -95.0, 0.0
PEAK_AT = -4.0      # auto-scale: the loudest recent band sits here
FPS = 60
RISE, FALL = 0.75, 0.22         # share of the way moved per frame
REF_FALL = 3.0 / FPS            # dB per frame: the scale follows slowly, so
                                # quiet and loud moments still look different
GRID_HZ = [100, 1000, 10000]


class SpectrumView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                           QtWidgets.QSizePolicy.Expanding)
        self._dry = None
        self._wet = None
        self._nb = 0
        self._ref = None

    def set_data(self, dry, wet):
        """dry/wet: dB arrays over log-spaced bands (same length), or None."""
        def smooth(prev, new):
            if new is None:
                return prev
            new = np.asarray(new, dtype=np.float32)
            if prev is None or prev.shape != new.shape:
                return new
            return prev + (new - prev) * np.where(new > prev, RISE, FALL)
        self._dry = smooth(self._dry, dry)
        self._wet = smooth(self._wet, wet)
        peak = max((float(np.max(v)) for v in (self._dry, self._wet)
                    if v is not None), default=None)
        if peak is not None:
            self._ref = (peak if self._ref is None
                         else max(peak, self._ref - REF_FALL, -60.0))
        if self._wet is not None:
            self._nb = len(self._wet)
        elif self._dry is not None:
            self._nb = len(self._dry)
        self.update()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _band_freqs(n):
        # geometric centres of the engine's bands (edges = geomspace(n+1))
        e = np.geomspace(FMIN, FMAX, n + 1)
        return np.sqrt(e[:-1] * e[1:])

    def _offset(self):
        """Shift both curves so the recent peak sits at PEAK_AT. The SAME offset goes
        to dry and wet, so the gap between them - the thing being looked at -
        is preserved exactly. Without this the loudest (bass) bands ran off the
        top of the range and looked like they were missing."""
        return 0.0 if self._ref is None else PEAK_AT - self._ref

    def _pts(self, vals, r, offset=0.0):
        n = len(vals)
        freqs = self._band_freqs(n)
        lx0, lx1 = np.log10(FMIN), np.log10(FMAX)
        xs = r.left() + (np.log10(freqs) - lx0) / (lx1 - lx0) * r.width()
        v = np.clip(np.asarray(vals, dtype=np.float64) + offset, DB_MIN, DB_MAX)
        ys = r.bottom() - (v - DB_MIN) / (DB_MAX - DB_MIN) * r.height()
        return xs, ys

    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(1, 1, -2, -2)
        p.fillRect(r, QtGui.QColor(12, 18, 32))

        # grid
        lx0, lx1 = np.log10(FMIN), np.log10(FMAX)
        p.setPen(QtGui.QPen(QtGui.QColor(36, 48, 73), 1))
        for hz in GRID_HZ:
            x = r.left() + (np.log10(hz) - lx0) / (lx1 - lx0) * r.width()
            p.drawLine(int(x), r.top(), int(x), r.bottom())
        for frac in (0.25, 0.5, 0.75):
            y = r.top() + frac * r.height()
            p.drawLine(r.left(), int(y), r.right(), int(y))
        p.setPen(QtGui.QColor(139, 148, 167))
        f = p.font(); f.setPointSize(7); p.setFont(f)
        for hz, lab in ((100, "100"), (1000, "1k"), (10000, "10k")):
            x = r.left() + (np.log10(hz) - lx0) / (lx1 - lx0) * r.width()
            p.drawText(int(x) + 2, r.bottom() - 2, lab)

        if self._dry is None and self._wet is None:
            p.setPen(QtGui.QColor(139, 148, 167))
            p.drawText(r, QtCore.Qt.AlignCenter, t("spec.empty"))
            p.end(); return

        off = self._offset()

        # shaded "added by the model" region (wet above dry)
        if self._dry is not None and self._wet is not None \
                and len(self._dry) == len(self._wet):
            xs, y_wet = self._pts(self._wet, r, off)
            _, y_dry = self._pts(self._dry, r, off)
            poly = QtGui.QPolygonF()
            for x, y in zip(xs, np.minimum(y_wet, y_dry)):
                poly.append(QtCore.QPointF(float(x), float(y)))
            for x, y in zip(xs[::-1], np.maximum(y_wet, y_dry)[::-1]):
                poly.append(QtCore.QPointF(float(x), float(y)))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(77, 163, 255, 70))
            p.drawPolygon(poly)

        def curve(vals, color, width):
            if vals is None:
                return
            xs, ys = self._pts(vals, r, off)
            path = QtGui.QPainterPath()
            path.moveTo(float(xs[0]), float(ys[0]))
            for x, y in zip(xs[1:], ys[1:]):
                path.lineTo(float(x), float(y))
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(color, width))
            p.drawPath(path)

        curve(self._dry, QtGui.QColor(139, 148, 167), 1.2)   # giriş
        curve(self._wet, QtGui.QColor(77, 163, 255), 1.8)    # çıkış

        # legend
        p.setPen(QtGui.QColor(139, 148, 167))
        right = QtCore.Qt.AlignRight | QtCore.Qt.AlignTop     # music slopes down there
        p.drawText(r.adjusted(0, 4, -6, 0), right, t("spec.dry"))
        p.setPen(QtGui.QColor(77, 163, 255))
        p.drawText(r.adjusted(0, 18, -6, 0), right, t("spec.wet"))
        p.end()
