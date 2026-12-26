"""Live mixer: one channel strip per instrument heard in the music.

A strip appears when its instrument is heard, dims while it is not playing and
goes away after a minute of music without it (see ``presence``). Its settings are kept and
apply again when it comes back. A pause of the music removes nothing, and a
soloed instrument stays: it is the reason why the others are silent. The meter shows the instrument
before its fader, so a muted one can still be seen. The levels themselves
live in the main window (``set_level``, ``levels``), which also owns the four
faders of the INSTRUMENTS card; this window only shows and edits them.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..backends.mega_split import INSTRUMENTS
from .i18n import t
from .presence import Presence
from .theme import ACC, DIM, LINE, MUT, PANEL, PANEL2, TEXT

FIXED = ("vocals", "drums", "bass")
ORDER = FIXED + INSTRUMENTS + ("rest",)
STRIP_W = 84

QSS = f"""
#strip {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 3px; }}
#strip QLabel {{ background: transparent; }}
#stripName {{ font-size: 12px; font-weight: 600; }}
#stripName[present="false"] {{ color: {DIM}; }}
#stripValue {{ font-size: 11px; color: {MUT}; }}
QSlider:vertical {{ background: transparent; min-width: 22px; min-height: 0; }}
QSlider::groove:vertical {{ width: 4px; border-radius: 2px; background: {LINE}; }}
QSlider::add-page:vertical {{ background: {ACC}; border-radius: 2px; }}
QSlider::handle:vertical {{
    background: {TEXT}; height: 16px; margin: 0 -6px; border-radius: 8px;
}}
QSlider::handle:vertical:hover, QSlider::handle:vertical:focus {{ background: {ACC}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; border-radius: 5px; }}
QScrollBar::handle:horizontal {{ background: #5a4127; border-radius: 5px; min-width: 30px; }}
QScrollBar::handle:horizontal:hover {{ background: #8a6a40; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
#tiny {{
    padding: 2px 0; border-radius: 6px; font-size: 11px; font-weight: 700;
    min-width: 26px; max-width: 26px; background: {PANEL2};
}}
#tiny[kind="solo"]:checked {{ background: #e9b949; color: #1a1300; border-color: #e9b949; }}
#tiny[kind="mute"]:checked {{ background: #e5566a; color: #23040a; border-color: #e5566a; }}
"""


def label_of(name: str) -> str:
    return t(("stem." if name in FIXED + ("rest",) else "ins.") + name)


class VMeter(QtWidgets.QWidget):
    """Vertical level bar, -60..0 dB, fast up and slow down."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._db = -90.0
        self.setFixedWidth(10)
        self.setMinimumHeight(120)

    def set_level(self, linear: float):
        db = 20.0 * np.log10(max(float(linear), 1e-6))
        self._db = db if db > self._db else max(db, self._db - 2.5)
        self.update()

    def paintEvent(self, ev):  # noqa: N802
        p = QtGui.QPainter(self)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.fillRect(r, QtGui.QColor(46, 32, 21))
        frac = max(0.0, min(1.0, (self._db + 60.0) / 60.0))
        h = int(r.height() * frac)
        grad = QtGui.QLinearGradient(0, r.bottom(), 0, r.top())
        grad.setColorAt(0.0, QtGui.QColor(176, 122, 58))
        grad.setColorAt(0.7, QtGui.QColor(233, 185, 106))
        grad.setColorAt(1.0, QtGui.QColor(255, 180, 84))
        p.fillRect(r.left(), r.bottom() - h + 1, r.width() + 1, h, QtGui.QBrush(grad))
        p.end()


class Strip(QtWidgets.QFrame):
    def __init__(self, name: str, lo: int, hi: int, owner):
        super().__init__()
        self.name, self._owner, self._lo = name, owner, lo
        self.setObjectName("strip")
        self.setFixedWidth(STRIP_W)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 8, 6, 8)
        v.setSpacing(6)
        self.lbl = QtWidgets.QLabel()
        self.lbl.setObjectName("stripName")
        self.lbl.setAlignment(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop)
        self.lbl.setWordWrap(True)
        self.lbl.setFixedHeight(34)
        v.addWidget(self.lbl)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.meter = VMeter()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Vertical)
        self.slider.setRange(lo, hi)
        self.slider.setPageStep(4)
        self.slider.setAccessibleName(name)
        row.addStretch(1)
        row.addWidget(self.meter)
        row.addWidget(self.slider)
        row.addStretch(1)
        v.addLayout(row, 1)
        self.val = QtWidgets.QLabel()
        self.val.setObjectName("stripValue")
        self.val.setAlignment(QtCore.Qt.AlignHCenter)
        v.addWidget(self.val)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self.solo = self._tiny("S", "solo")
        self.mute = self._tiny("M", "mute")
        row.addWidget(self.solo)
        row.addWidget(self.mute)
        v.addLayout(row)
        self.slider.valueChanged.connect(self._moved)
        self.solo.toggled.connect(lambda on: owner.main.set_flag("solo", name, on))
        self.mute.toggled.connect(lambda on: owner.main.set_flag("mute", name, on))
        self.set_present(False)
        self.retranslate()

    def _tiny(self, text, kind):
        b = QtWidgets.QPushButton(text)
        b.setObjectName("tiny")
        b.setProperty("kind", kind)
        b.setCheckable(True)
        b.setFocusPolicy(QtCore.Qt.TabFocus)
        return b

    def _moved(self, value):
        self._show(value)
        self._owner.main.set_level(self.name, value)

    def _show(self, value):
        db = value / 2.0
        self.val.setText(t("stem.off") if value <= self._lo
                         else f"{db:+.1f} dB" if db else "0 dB")

    def set_value(self, value: int):
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self._show(value)

    def set_flags(self, solo: bool, mute: bool):
        for b, on in ((self.solo, solo), (self.mute, mute)):
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)

    def set_present(self, on: bool):
        if self.lbl.property("present") != ("true" if on else "false"):
            self.lbl.setProperty("present", "true" if on else "false")
            self.lbl.style().unpolish(self.lbl)
            self.lbl.style().polish(self.lbl)
        if not on:
            self.meter.set_level(0.0)

    def retranslate(self):
        self.lbl.setText(label_of(self.name))
        self.solo.setToolTip(t("mix.solo"))
        self.mute.setToolTip(t("mix.mute"))
        self.slider.setToolTip(t("tip.stems"))
        self._show(self.slider.value())


class MixerWindow(QtWidgets.QDialog):
    """``main`` gives: engine, levels() -> {name: half dB}, flags(kind) -> set,
    set_level(name, value), set_flag(kind, name, on), reset_levels()."""

    def __init__(self, main, lo: int, hi: int):
        super().__init__(main)
        self.main, self._range = main, (lo, hi)
        self.setModal(False)
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setStyleSheet(QSS)
        self._strips = {}
        self._who = Presence(stay=("rest",))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        self.hint.setObjectName("fieldLabel")
        lay.addWidget(self.hint)
        self._box = QtWidgets.QWidget()
        self._row = QtWidgets.QHBoxLayout(self._box)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(8)
        self._row.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self._box)
        lay.addWidget(scroll, 1)
        foot = QtWidgets.QHBoxLayout()
        self.btn_reset = QtWidgets.QPushButton()
        self.btn_reset.clicked.connect(main.reset_levels)
        foot.addStretch(1)
        foot.addWidget(self.btn_reset)
        lay.addLayout(foot)
        for name in FIXED + ("rest",):
            self._strip(name)
        for name, v in self.main.levels().items():
            if v:
                self._strip(name)
        self.sync()
        self.retranslate()
        self.resize(760, 420)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.tick)

    # ------------------------------------------------------------------ #
    def _strip(self, name: str):
        s = self._strips.get(name)
        if s is None and name in ORDER:
            s = self._strips[name] = Strip(name, *self._range, self)
            self._who.add(name)
            at = sum(ORDER.index(n) < ORDER.index(name) for n in self._strips if n != name)
            self._row.insertWidget(at, s)
            s.set_value(self.main.levels().get(name, 0))
            s.set_flags(name in self.main.flags("solo"), name in self.main.flags("mute"))
        return s

    def sync(self):
        """Take levels and flags from the main window (they changed there)."""
        levels = self.main.levels()
        solo, mute = self.main.flags("solo"), self.main.flags("mute")
        for name in solo:
            self._strip(name)
        for name, s in self._strips.items():
            s.set_value(levels.get(name, 0))
            s.set_flags(name in solo, name in mute)

    def tick(self):
        heard = self.main.engine.meters()
        heard = {("rest" if n == "other" else n): v for n, v in heard.items()}
        for name in self._who.update(heard, time.monotonic(), self.main.flags("solo")):
            s = self._strips.pop(name, None)
            if s is not None:
                self._row.removeWidget(s)
                s.hide()
                s.deleteLater()
        for name in list(self._who.quiet):
            self._strip(name)
        for name, s in self._strips.items():
            s.set_present(self._who.sounding(name))
            s.meter.set_level(heard.get(name, 0.0))

    def retranslate(self):
        self.setWindowTitle(t("mix.title"))
        self.hint.setText(t("mix.hint"))
        self.btn_reset.setText(t("stem.reset"))
        for s in self._strips.values():
            s.retranslate()

    def showEvent(self, ev):  # noqa: N802
        self._timer.start(40)
        super().showEvent(ev)

    def hideEvent(self, ev):  # noqa: N802
        self._timer.stop()
        super().hideEvent(ev)
