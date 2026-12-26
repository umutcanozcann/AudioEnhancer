"""The live spectrum strip: one point per pixel, one frame per screen refresh.

Two curves on a logarithmic frequency axis, both of the very moment that is
being heard: the original (thin) and what is played (bright). Where the output
has more than the input, the area between them is filled: that is what the
restoration adds. The analysis is in ``dsp.analyzer``.

Every pixel is computed here instead of by QPainter: a column needs only the
heights of the two curves in it, and numpy does the whole strip in a fraction
of the time Qt needs for two anti-aliased paths of a thousand points.

The picture is lifted by 3 dB per octave around 1 kHz, as music falls by about
that much; the numbers under the mouse are the true levels.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..dsp.analyzer import F_MAX, F_MIN, FLOOR, Analyzer
from . import theme
from .i18n import t

RISE_S, FALL_S = 0.010, 0.140       # how fast the curves follow
RANGE_DB = 72.0
HEAD_DB = 5.0                       # room above the loudest recent point
TILT = 3.0
MARKS = ((20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"),
         (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k"))


def _rgb(colour):
    c = QtGui.QColor(colour)
    return np.array((c.blue(), c.green(), c.red()), dtype=np.float32)


_FILL, _ORIGINAL, _OUTPUT = _rgb("#ffd68c"), _rgb("#b9a07c"), _rgb("#f2b860")


class SpectrumView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 96)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(118)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self._an = None
        self._cur = None            # smoothed dB [2, points]: output, original
        self._ref = -20.0
        self._t = None
        self._mouse = None
        self._back = self._base = None
        self.frames = 0

    def _cols(self) -> int:
        return max(20, round(self.width() * self.devicePixelRatioF()))

    def refresh_ms(self) -> int:
        """Timer interval for one frame per refresh of the screen."""
        s = self.window().windowHandle()
        s = s.screen() if s is not None else QtWidgets.QApplication.primaryScreen()
        return max(2, int(1000.0 / max(30.0, s.refreshRate() if s else 60.0)))

    # ------------------------------------------------------------------ #
    def tick(self, engine):
        """Fetch what is heard now, analyse, repaint."""
        rate = engine.stats.out_rate_actual
        if not rate or self.width() < 20:
            return
        if self._an is None or self._an.rate != rate or self._an.points != self._cols():
            self._an = Analyzer(rate, self._cols())
            self._cur = None
        got = engine.heard(self._an.sizes[0])
        if got is None:
            return
        self.feed(*got)

    def feed(self, x, ahead):
        """x: [2, samples] of output and original."""
        new = self._an.update(x, ahead)
        now = time.perf_counter()
        dt = 0.0 if self._t is None else min(0.2, now - self._t)
        self._t = now
        if self._cur is None:
            self._cur = new.copy()
        else:
            up, down = 1 - np.exp(-dt / RISE_S), 1 - np.exp(-dt / FALL_S)
            d = new - self._cur
            self._cur += d * np.where(d > 0, up, down).astype(np.float32)
        peak = float((self._cur + self._lift()).max())
        self._ref = max(peak, self._ref - 4.0 * dt, -70.0)      # scale: 4 dB/s down
        self.update()

    def clear(self):
        self._cur = self._t = None
        self.update()

    def _lift(self):
        if getattr(self, "_lift_for", None) is not self._an:
            self._lift_for = self._an
            self._lift_db = (TILT * np.log2(self._an.freqs / 1000.0)).astype(np.float32)
        return self._lift_db

    # ------------------------------------------------------------------ #
    def _x(self, hz):
        return np.log(hz / F_MIN) / np.log(F_MAX / F_MIN) * (self.width() - 1)

    def _background(self):
        r = self.devicePixelRatioF()
        key = (self.width(), self.height(), r)
        if self._back is None or self._back[0] != key:
            pm = QtGui.QPixmap(int(self.width() * r), int(self.height() * r))
            pm.setDevicePixelRatio(r)
            pm.fill(QtGui.QColor(theme.BG))
            p = QtGui.QPainter(pm)
            f = p.font()
            f.setPixelSize(11)
            p.setFont(f)
            h = self.height() - 16
            for hz, lab in MARKS:
                x = int(self._x(hz))
                p.setPen(QtGui.QColor(theme.LINE))
                p.setOpacity(0.55)
                p.drawLine(x, 0, x, h)
                p.setOpacity(1.0)
                p.setPen(QtGui.QColor(theme.MUT))
                w = p.fontMetrics().horizontalAdvance(lab)
                p.drawText(min(max(0, x - w // 2), self.width() - w), self.height() - 3, lab)
            p.setPen(QtGui.QColor(theme.LINE))
            p.drawLine(0, h, self.width(), h)
            p.end()
            self._back = (key, pm)
        return self._back[1]

    def _strip(self):
        """The two curves over the background, as an image. The areas are plain
        colours looked up by class; only the few pixels a line touches are
        blended."""
        ratio = self.devicePixelRatioF()
        rows, cols = round((self.height() - 16) * ratio), self._an.points
        if self._base is None or self._base[0] != (rows, cols, ratio):
            grid = np.unique(np.clip([int(self._x(hz) * ratio) for hz, _l in MARKS],
                                     0, cols - 1))
            ground, mark = _rgb(theme.BG), _rgb(theme.LINE)
            mark = ground + (mark - ground) * 0.55
            lut = np.zeros((2, 3), dtype=np.uint32)
            for g, back in enumerate((ground, mark)):
                for k, a in enumerate((0.0, 0.17, 0.42)):   # empty, output, added
                    b, gr, r = (back + (_FILL - back) * a).astype(int).tolist()
                    lut[g, k] = 0xFF000000 | r << 16 | gr << 8 | b
            self._base = ((rows, cols, ratio), grid, lut,
                          np.arange(rows, dtype=np.int16)[:, None],
                          np.empty((rows, cols), dtype=np.uint32))
        _key, grid, lut, row, img = self._base
        y = (self._ref + HEAD_DB - self._cur - self._lift()) / RANGE_DB * rows
        out, org = np.clip(y, 1.0, rows - 1.0)
        a, b = np.rint(out).astype(np.int16), np.rint(org).astype(np.int16)
        kind = (row >= a).view(np.uint8) + ((row >= a) & (row < b)).view(np.uint8)
        np.take(lut[0], kind, out=img, mode="clip")
        img[:, grid] = lut[1][kind[:, grid]]
        px = img.view(np.uint8).reshape(rows, cols, 4)
        for y, width, alpha, colour in ((org, 1.0 * ratio, 0.6, _ORIGINAL),
                                        (out, 1.5 * ratio, 1.0, _OUTPUT)):
            # A line covers, in every column, the rise of the curve within it.
            mid = 0.5 * (y[1:] + y[:-1])
            l, r = np.concatenate((y[:1], mid)), np.concatenate((mid, y[-1:]))
            top = np.minimum(np.minimum(l, r), y) - width / 2
            end = np.maximum(np.maximum(l, r), y) + width / 2
            first = np.floor(top).astype(np.int64)
            n = np.ceil(end).astype(np.int64) - first
            x = np.repeat(np.arange(cols), n)
            start = np.concatenate(([0], np.cumsum(n)[:-1]))
            yy = np.arange(len(x)) - np.repeat(start - first, n)
            k = np.minimum(yy + 1, end[x]) - np.maximum(yy, top[x])
            ok = (yy >= 0) & (yy < rows)
            x, yy, k = x[ok], yy[ok], (np.clip(k[ok], 0, 1) * alpha)[:, None]
            old = px[yy, x, :3].astype(np.float32)
            px[yy, x, :3] = old + (colour - old) * k
        pic = QtGui.QImage(img.data, cols, rows, cols * 4, QtGui.QImage.Format_RGB32)
        pic.setDevicePixelRatio(ratio)
        return pic

    def paintEvent(self, ev):  # noqa: N802
        self.frames += 1
        p = QtGui.QPainter(self)
        p.drawPixmap(0, 0, self._background())
        if self._cur is None or self._an is None or self._an.points != self._cols():
            p.setPen(QtGui.QColor(theme.MUT))
            p.drawText(self.rect().adjusted(0, 0, 0, -16), QtCore.Qt.AlignCenter,
                       t("spec.empty"))
            p.end()
            return
        img = self._strip()
        p.drawImage(0, 0, img)
        h = self.height() - 16
        if self._mouse is not None and 0 <= self._mouse < self.width():
            m = self._mouse
            i = min(self._an.points - 1, round(m * self.devicePixelRatioF()))
            hz = self._an.freqs[i]
            lab = f"{hz:.0f} Hz" if hz < 1000 else f"{hz / 1000:.2f} kHz"
            lab = t("spec.at", hz=lab, out=max(FLOOR, float(self._cur[0, i])),
                    org=max(FLOOR, float(self._cur[1, i])))
            p.setPen(QtGui.QColor(theme.TEXT))
            p.drawLine(m, 0, m, int(h))
            w = p.fontMetrics().horizontalAdvance(lab) + 12
            left = m + 6 if m + 6 + w < self.width() else m - 6 - w
            p.fillRect(left, 2, w, 20, QtGui.QColor(theme.BG))
            p.drawText(left + 6, 16, lab)
        p.end()

    def mouseMoveEvent(self, ev):  # noqa: N802
        self._mouse = ev.x()
        self.update()

    def leaveEvent(self, ev):  # noqa: N802
        self._mouse = None
        self.update()
