"""A checkbox drawn as an on/off switch, so its state is visible at a glance."""

from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme

W, H, GAP = 36, 20, 10


class Toggle(QtWidgets.QCheckBox):
    def sizeHint(self):  # noqa: N802
        fm = self.fontMetrics()
        return QtCore.QSize(W + GAP + fm.horizontalAdvance(self.text()) + 4,
                            max(H, fm.height()) + 6)

    def minimumSizeHint(self):  # noqa: N802
        return QtCore.QSize(W + GAP + 60, self.sizeHint().height())

    def hitButton(self, pos):  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        on, live = self.isChecked(), self.isEnabled()
        p.setOpacity(1.0 if live else 0.45)
        r = QtCore.QRectF(1, (self.height() - H) / 2, W - 2, H)
        focus = self.hasFocus() and live
        p.setPen(QtGui.QPen(QtGui.QColor(theme.ACC if on or focus else theme.LINE), 1))
        p.setBrush(QtGui.QColor(theme.ACC if on else theme.PANEL2))
        p.drawRoundedRect(r, H / 2, H / 2)
        d = H - 8
        x = r.right() - d - 4 if on else r.left() + 4
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(theme.BG if on else theme.MUT))
        p.drawEllipse(QtCore.QRectF(x, r.top() + 4, d, d))
        p.setPen(QtGui.QColor(theme.TEXT))
        area = self.rect().adjusted(W + GAP, 0, 0, 0)
        p.drawText(area, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                   self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight,
                                                 area.width()))
        p.end()
