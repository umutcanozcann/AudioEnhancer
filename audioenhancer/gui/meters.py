"""Lightweight peak-level meter widget (QPainter, no external deps)."""

from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets


class LevelMeter(QtWidgets.QWidget):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self._level = 0.0       # 0..1 linear peak
        self._smooth = 0.0
        self.setMinimumHeight(22)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                           QtWidgets.QSizePolicy.Fixed)

    def set_level(self, linear: float):
        linear = float(max(0.0, min(1.0, linear)))
        # fast attack, slow release for a readable meter
        self._smooth = linear if linear > self._smooth else self._smooth * 0.8
        self._level = linear
        self.update()

    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.fillRect(r, QtGui.QColor(46, 32, 21))
        # dBFS scale: map [-60, 0] dB to bar width
        db = 20 * np.log10(self._smooth + 1e-6)
        frac = max(0.0, min(1.0, (db + 60.0) / 60.0))
        w = int(r.width() * frac)
        grad = QtGui.QLinearGradient(r.left(), 0, r.right(), 0)
        grad.setColorAt(0.0, QtGui.QColor(176, 122, 58))
        grad.setColorAt(0.6, QtGui.QColor(233, 185, 106))
        grad.setColorAt(0.82, QtGui.QColor(255, 180, 84))
        grad.setColorAt(1.0, QtGui.QColor(255, 93, 108))
        p.fillRect(r.left(), r.top(), w, r.height(), QtGui.QBrush(grad))
        # Dark text on the bar, light text beside it: readable at any level.
        text = f"{self._label}  {db:5.1f} dBFS"
        for x0, x1, colour in ((r.left(), r.left() + w, "#1b120c"),
                               (r.left() + w, r.right() + 1, "#f4e3c4")):
            p.setClipRect(QtCore.QRect(x0, r.top(), x1 - x0, r.height() + 1))
            p.setPen(QtGui.QColor(colour))
            p.drawText(r.adjusted(6, 0, 0, 0), QtCore.Qt.AlignVCenter, text)
        p.end()
