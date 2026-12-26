"""The stage: every instrument stands where the music puts it.

Seen from above. The listener sits at the bottom, the loudspeakers left and
right. The distance of an instrument is its level (the arcs are marked in dB),
its direction is its place between the speakers, measured from the separated
audio. Drag it closer and it gets louder, drag it aside and it moves to that
speaker. A click mutes, a double click puts it back, a right click has more.

With the guess on (dsp/depth.py) whoever stands at the front of the recording is
drawn nearer than its level alone would put it, whoever stands at the back further
away. That is only the picture: the level stays what it was.

Instruments that stand at the same place step aside a little so that all can be
read; a small dot then marks the true place.
"""

from __future__ import annotations

import math
import random
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from ..dsp import pan
from . import icons, theme
from .i18n import t
from .mixer import ORDER, label_of
from .presence import Presence

W, H = 960.0, 500.0                 # the drawing's own units
X, Y = 480.0, 436.0                 # the listener
ARCS = ((6.0, 125.0), (0.0, 222.0), (-12.0, 318.0), (-24.0, 402.0))     # dB, radius
FLOOR_R = 424.0
FIG_W, FIG_H, FIG_Y = 92.0, 52.0, 26.0
SIDE = 0.42 * math.pi               # angle of a position fully left or right
HEIGHTS = ((1.0, "high"), (0.5, "bit_high"), (0.0, "ear"), (-0.5, "bit_low"), (-1.0, "low"))
LEAN = 52.0                         # front / back in the recording: this much nearer / further
NEAR, APART = 52.0, 58.0            # discs closer than this in depth keep this distance


def radius_of(db: float) -> float:
    for (d0, r0), (d1, r1) in zip(ARCS, ARCS[1:]):
        if db >= d1:
            return r0 + (min(db, d0) - d0) / (d1 - d0) * (r1 - r0)
    return ARCS[-1][1]


def db_of(radius: float) -> float:
    if radius <= ARCS[0][1]:
        return ARCS[0][0]
    for (d0, r0), (d1, r1) in zip(ARCS, ARCS[1:]):
        if radius <= r1:
            return d0 + (radius - r0) / (r1 - r0) * (d1 - d0)
    return ARCS[-1][0]


def leaned(radius: float, lean: float) -> float:
    """Where a disc is drawn; at the outer edge (off) nobody leans."""
    return radius + lean * min(1.0, (ARCS[-1][1] - radius) / 110.0)


def upright(drawn: float, lean: float) -> float:
    """The way back: the radius that stands for the level."""
    lo, hi = ARCS[0][1], ARCS[-1][1]
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if leaned(mid, lean) < drawn else (lo, mid)
    return (lo + hi) / 2


class _Disc:
    __slots__ = ("name", "angle", "want", "radius", "level", "place", "x", "y", "fade",
                 "aside", "base", "lean")

    def __init__(self, name):
        self.name, self.angle, self.want = name, None, 1.5 * math.pi
        self.radius, self.level, self.place, self.fade = None, 0.0, 0.0, 0.0
        self.x = self.y = 0.0
        self.aside = 0.0            # how far it steps aside, as an angle
        self.base = None            # radius of its level alone
        self.lean = 0.0             # nearer (-) or further, by the recording


class StageView(QtWidgets.QWidget):
    """``main`` gives: engine, levels(), flags(kind), set_level(name, half dB),
    set_flag(kind, name, on), pans() and set_pan(name, place), heights()
    and set_height(name, h), rest_name()."""

    def __init__(self, main, lo: int, hi: int):
        super().__init__(main)
        self.main, self._lo, self._hi = main, lo, hi
        self.setMinimumSize(620, 330)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self.setAccessibleName("stage")
        self._discs = {}
        self._who = Presence()
        self._t = None
        self._back = None
        self._pix = {}
        self._drag = self._hover = None
        self._press = self._grip = None
        self._sides = {}
        self._depths = {}           # how far back in the recording, where known
        self._speak = [0.0, 0.0]
        self.message = ""
        self.progress = None        # (share or None, what, when) while it starts
        self._click = QtCore.QTimer(self)
        self._click.setSingleShot(True)
        self._click.timeout.connect(self._clicked)
        self.frames = 0

    def clear(self):
        """The music was stopped: an empty stage."""
        self._discs.clear()
        self._who.quiet.clear()
        self._drag = self._hover = self._press = self._grip = None
        self._speak = [0.0, 0.0]
        self.update()

    # ---- the drawing's units <-> pixels ----
    def _scale(self):
        s = min(self.width() / W, self.height() / H)
        return s, (self.width() - W * s) / 2, (self.height() - H * s) / 2

    def _to_stage(self, pos):
        s, dx, dy = self._scale()
        return (pos.x() - dx) / s, (pos.y() - dy) / s

    # ------------------------------------------------------------------ #
    def tick(self):
        """Take levels and places from the engine and move on by one frame."""
        now = time.perf_counter()
        dt = 0.0 if self._t is None else min(0.1, now - self._t)
        self._t = now
        rest = self.main.rest_name()
        heard = {(rest if n == "other" else n): v
                 for n, v in self.main.engine.meters().items()}
        self._sides = {(rest if n == "other" else n): v
                       for n, v in self.main.engine.sides().items()}
        self._depths = self.main.engine.depths()
        keep = set(self.main.flags("solo")) | {self._drag}
        for name in self._who.update(heard, now, keep):
            self._discs.pop(name, None)
            if self._drag == name:
                self._drag = None
        for name in self._who.quiet:
            if name in ORDER or name == "other":
                self._discs.setdefault(name, _Disc(name))
        up, down = 1 - math.exp(-dt / 0.015), 1 - math.exp(-dt / 0.22)
        for d in self._discs.values():
            v = heard.get(d.name, 0.0)
            v = max(0.0, min(1.0, (20 * math.log10(v + 1e-9) + 50) / 42)) if v else 0.0
            d.level += (v - d.level) * (up if v > d.level else down)
            live = 1.0 if self._who.sounding(d.name) else 0.0
            d.fade += (live - d.fade) * (1 - math.exp(-dt / 0.25))
        self._follow()
        self._place(dt)
        self.update()

    def _follow(self):
        """The dragged instrument goes where the mouse is."""
        if self._grip is not None and self._drag in self._discs:
            grip, self._grip = self._grip, None
            self._move(self._discs[self._drag], *grip)

    def _place(self, dt):
        levels, pans = self.main.levels(), self.main.pans()
        ease, slow = 1 - math.exp(-dt / 0.12), 1 - math.exp(-dt / 0.7)
        for d in self._discs.values():
            db = levels.get(d.name, 0) / 2.0
            r = radius_of(db)
            if self._drag == d.name:
                d.aside = 0.0
            else:
                d.base = r if d.base is None else d.base + (r - d.base) * ease
                z = self._depths.get(d.name)
                d.lean += ((0.0 if z is None else (1 - z) * LEAN) - d.lean) * slow
                d.radius = leaned(d.base, d.lean)
                st = self._sides.get(d.name)
                if d.name in pans:              # put there by hand: it stays there
                    d.place = pans[d.name]
                elif st is not None and st[0] + st[1] > 1e-9:
                    d.place = pan.position(st[0], st[1])
            d.want = 1.5 * math.pi + d.place * SIDE
        rank = {n: i for i, n in enumerate(ORDER)}
        # The way everyone stepped aside is kept from frame to frame, so a few
        # rounds are enough and nobody jumps.
        settle = 60 if any(d.angle is None for d in self._discs.values()) else 5
        q = [[d, d.want + 0.985 * d.aside] for d in sorted(self._discs.values(),
                                         key=lambda d: rank.get(d.name, 99))]
        for _ in range(settle):
            for i, a in enumerate(q):
                for b in q[i + 1:]:
                    if abs(a[0].radius - b[0].radius) > NEAR:
                        continue
                    need = APART / ((a[0].radius + b[0].radius) / 2)
                    gap = b[1] - a[1] or 1e-3
                    if abs(gap) < need:
                        m = (need - abs(gap)) / 2 * (1 if gap > 0 else -1)
                        # Only those nobody has placed step aside.
                        fa = a[0].name == self._drag or a[0].name in pans
                        fb = b[0].name == self._drag or b[0].name in pans
                        if not fa:
                            a[1] -= 2 * m if fb else m
                        if not fb:
                            b[1] += 2 * m if fa else m
        for d, a in q:
            if d.name in pans:
                a = d.want
            a = max(1.05 * math.pi, min(1.95 * math.pi, a))
            d.aside = a - d.want
            d.angle = a if d.angle is None or d.name == self._drag else (
                d.angle + (a - d.angle) * ease)
            d.x = X + d.radius * math.cos(d.angle)
            d.y = Y + d.radius * math.sin(d.angle)
        sp = [0.0, 0.0]
        for d in self._discs.values():
            if self._silent(d.name):
                continue
            g = 10 ** (levels.get(d.name, 0) / 40.0) * d.level
            sp[0] += g * (1 - d.place) / 2
            sp[1] += g * (1 + d.place) / 2
        self._speak = [min(1.0, v / 2.5) for v in sp]

    def _silent(self, name) -> bool:
        solo = self.main.flags("solo")
        return (name in self.main.flags("mute") or bool(solo) and name not in solo
                or self.main.levels().get(name, 0) <= self._lo)

    # ------------------------------------------------------------------ #
    def _background(self):
        ratio = self.devicePixelRatioF()
        key = (self.width(), self.height(), ratio, t("stage.left"))
        if self._back is not None and self._back[0] == key:
            return self._back[1]
        self._pix = {}
        s, dx, dy = self._scale()
        pm = QtGui.QPixmap(max(1, int(self.width() * ratio)), max(1, int(self.height() * ratio)))
        pm.setDevicePixelRatio(ratio)
        pm.fill(QtGui.QColor(theme.BG))
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.translate(dx, dy)
        p.scale(s, s)
        # the wooden floor
        floor = QtGui.QPainterPath()
        floor.moveTo(X - FLOOR_R, Y + 6)
        floor.lineTo(X - FLOOR_R, Y)
        floor.arcTo(QtCore.QRectF(X - FLOOR_R, Y - FLOOR_R, 2 * FLOOR_R, 2 * FLOOR_R), 180, -180)
        floor.lineTo(X + FLOOR_R, Y + 6)
        floor.closeSubpath()
        p.save()
        p.setClipPath(floor)
        p.fillRect(QtCore.QRectF(0, 0, W, H), QtGui.QColor("#7a4c28"))
        rnd = random.Random(7)
        for _ in range(360):
            c = QtGui.QColor("#3a1d0a")
            c.setAlphaF(0.05 + rnd.random() * 0.16)
            p.setPen(QtGui.QPen(c, 0.5 + rnd.random() * 2))
            y, h = rnd.random() * (H + 20) - 10, rnd.random() * 7
            path = QtGui.QPainterPath(QtCore.QPointF(0, y))
            path.cubicTo(300, y + 2 * h, 620, y - 2 * h, W, y + h)
            p.drawPath(path)
        light = QtGui.QRadialGradient(X, Y - 130, 440)
        light.setColorAt(0.0, QtGui.QColor(255, 223, 158, 78))
        light.setColorAt(0.6, QtGui.QColor(0, 0, 0, 0))
        light.setColorAt(1.0, QtGui.QColor(0, 0, 0, 185))
        p.fillRect(QtCore.QRectF(0, 0, W, H), light)
        p.restore()
        p.setBrush(QtCore.Qt.NoBrush)
        f = QtGui.QFont(theme.FONT_UI)
        f.setPixelSize(13)
        p.setFont(f)
        for db, r in ARCS:
            pen = QtGui.QPen(QtGui.QColor(233, 185, 106, 120 if db == 0 else 75), 1.4)
            if db:
                pen.setDashPattern([4, 5])
            p.setPen(pen)
            p.drawArc(QtCore.QRectF(X - r, Y - r, 2 * r, 2 * r), 0, 180 * 16)
            p.setPen(QtGui.QColor(theme.MUT))
            lab = t("stem.off") if db == -24 else "0 dB" if db == 0 else f"{db:+.0f}".replace("-", "−")
            p.drawText(QtCore.QRectF(X - r - 40, Y + 8, 80, 18), QtCore.Qt.AlignCenter, lab)
        # the listener
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(theme.TEXT))
        p.drawEllipse(QtCore.QPointF(X, Y - 4), 9, 9)
        p.drawRect(QtCore.QRectF(X - 15, Y + 7, 30, 6))
        p.end()
        self._back = (key, pm)
        return pm

    def _figure(self, name, dim):
        """Disc, drawing and name in one picture; its centre is the disc's."""
        s, ratio = self._scale()[0], self.devicePixelRatioF()
        key = (name, dim)
        if key not in self._pix:
            k = s * ratio
            pm = QtGui.QPixmap(int(FIG_W * k), int(FIG_H * k))
            pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.scale(pm.width() / FIG_W, pm.height() / FIG_H)
            c = QtCore.QPointF(FIG_W / 2, FIG_Y)
            p.setBrush(QtGui.QColor(43, 23, 10, 150))
            p.setPen(QtGui.QPen(QtGui.QColor(233, 185, 106, 70), 1.2))
            p.drawEllipse(c, 24, 24)
            ic = icons.pixmap(name, 32 * s, theme.TEXT if not dim else theme.MUT, ratio)
            p.drawPixmap(QtCore.QRectF(c.x() - 16, c.y() - 16, 32, 32), ic,
                         QtCore.QRectF(ic.rect()))
            p.end()
            self._pix[key] = pm
            # The name is a picture of its own: it goes over the neighbours.
            pm = QtGui.QPixmap(int(FIG_W * k), int(38 * k))
            pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm)
            p.scale(pm.width() / FIG_W, pm.height() / 38.0)
            f = QtGui.QFont(theme.FONT_TITLE)
            f.setPixelSize(13)
            f.setWeight(QtGui.QFont.DemiBold)
            p.setFont(f)
            box = QtCore.QRectF(8, 0, FIG_W - 16, 38)
            how = QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap
            p.setPen(QtGui.QColor(20, 10, 4, 190))
            p.drawText(box.translated(0.8, 1.0), how, label_of(name))
            p.setPen(QtGui.QColor(theme.TEXT))
            p.drawText(box, how, label_of(name))
            p.end()
            self._pix[key + ("name",)] = pm
        return self._pix[key]

    def _glow(self):
        if "glow" not in self._pix:
            pm = QtGui.QPixmap(128, 128)
            pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm)
            g = QtGui.QRadialGradient(64, 64, 64)
            g.setColorAt(0.0, QtGui.QColor(255, 226, 170, 120))
            g.setColorAt(1.0, QtGui.QColor(255, 226, 170, 0))
            p.fillRect(0, 0, 128, 128, g)
            p.end()
            self._pix["glow"] = pm
        return self._pix["glow"]

    def paintEvent(self, ev):  # noqa: N802
        self.frames += 1
        p = QtGui.QPainter(self)
        p.drawPixmap(0, 0, self._background())
        s, dx, dy = self._scale()
        p.translate(dx, dy)
        p.scale(s, s)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        self._paint_speakers(p)
        name_font = QtGui.QFont(theme.FONT_UI)
        name_font.setPixelSize(13)
        self._tag_font = name_font
        p.setFont(name_font)
        if self.progress is not None:
            self._paint_progress(p, *self.progress)
            p.end()
            return
        if self.message or not self._discs:
            p.setPen(QtGui.QColor(theme.TEXT))
            f = QtGui.QFont(theme.FONT_TITLE)
            f.setPixelSize(19)
            p.setFont(f)
            p.drawText(QtCore.QRectF(X - 270, 150, 540, 190),
                       QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       self.message or t("stage.empty"))
            p.end()
            return
        near = self._drag or self._hover
        order = sorted(self._discs.values(), key=lambda d: (d.name == near, d.y))
        for d in order:
            self._paint_disc(p, d)
        for d in order:
            off = self._silent(d.name)
            p.setOpacity(0.5 if off else 0.6 + 0.4 * d.fade)
            pm = self._pix[d.name, off, "name"]
            p.drawPixmap(QtCore.QRectF(d.x - FIG_W / 2, d.y + 26, FIG_W, 38), pm,
                         QtCore.QRectF(pm.rect()))
        for d in order:                         # after all discs: none may cover it
            if d.name in self._depths and not self._silent(d.name):
                self._paint_stand(p, d, self._depths[d.name])
        if near in self._discs:
            self._paint_tag(p, self._discs[near])
        p.end()

    def _paint_progress(self, p, share, what, when):
        f = QtGui.QFont(theme.FONT_TITLE)
        f.setPixelSize(19)
        p.setFont(f)
        p.setPen(QtGui.QColor(theme.TEXT))
        p.drawText(QtCore.QRectF(X - 270, 214, 540, 28), QtCore.Qt.AlignCenter, what)
        bar = QtCore.QRectF(X - 170, 254, 340, 10)
        p.setPen(QtGui.QPen(QtGui.QColor(theme.ACC), 1.2))
        p.setBrush(QtGui.QColor(27, 18, 12, 200))
        p.drawRect(bar)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#f2b860"))
        if share is None:           # not known yet: a light that wanders
            x = (time.perf_counter() * 0.45) % 1.0
            x = bar.width() * 0.8 * (1 - abs(2 * x - 1))
            p.drawRect(QtCore.QRectF(bar.x() + x, bar.y(), bar.width() * 0.2, bar.height()))
        else:
            p.drawRect(QtCore.QRectF(bar.x(), bar.y(), bar.width() * share, bar.height()))
            when = f"%{share * 100:.0f}   {when}" if t("decimal") == "," else \
                f"{share * 100:.0f}%   {when}"
        f = QtGui.QFont(theme.FONT_UI)
        f.setPixelSize(14)
        p.setFont(f)
        p.setPen(QtGui.QColor(theme.TEXT))
        p.drawText(QtCore.QRectF(X - 270, 272, 540, 24), QtCore.Qt.AlignCenter, when)

    def _paint_speakers(self, p):
        p.setBrush(QtCore.Qt.NoBrush)
        for side, lab in ((0, "stage.left"), (1, "stage.right")):
            x = X + (-1, 1)[side] * 446
            p.setPen(QtGui.QPen(QtGui.QColor(theme.MUT), 1.4))
            p.setBrush(QtGui.QColor(theme.PANEL))
            p.drawRect(QtCore.QRectF(x - 13, Y - 34, 26, 40))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawEllipse(QtCore.QPointF(x, Y - 26), 3.2, 3.2)
            r = 5.0 + 4.0 * self._speak[side]
            c = QtGui.QColor("#f2b860")
            c.setAlphaF(0.15 + 0.85 * self._speak[side])
            p.setBrush(c)
            p.drawEllipse(QtCore.QPointF(x, Y - 9), r, r)
            p.setPen(QtGui.QColor(theme.MUT))
            p.drawText(QtCore.QRectF(x - 34, Y + 8, 68, 18), QtCore.Qt.AlignCenter, t(lab))

    def _paint_disc(self, p, d):
        off = self._silent(d.name)
        p.setOpacity(0.42 if off else 0.55 + 0.45 * d.fade)
        lv = 0.0 if off else d.level
        if lv > 0.02:
            r = 34 + 40 * lv
            p.save()
            p.setOpacity(p.opacity() * min(1.0, 0.35 + lv))
            p.drawPixmap(QtCore.QRectF(d.x - r, d.y - r, 2 * r, 2 * r), self._glow(),
                         QtCore.QRectF(0, 0, 128, 128))
            p.restore()
        fig = self._figure(d.name, off)
        p.drawPixmap(QtCore.QRectF(d.x - FIG_W / 2, d.y - FIG_Y, FIG_W, FIG_H), fig,
                     QtCore.QRectF(fig.rect()))
        p.setBrush(QtCore.Qt.NoBrush)
        if lv > 0.01:
            p.setPen(QtGui.QPen(QtGui.QColor("#f2b860"), 3.0))
            p.drawArc(QtCore.QRectF(d.x - 24, d.y - 24, 48, 48), 90 * 16, int(-lv * 360 * 16))
        if d.name in self.main.flags("mute"):
            p.setPen(QtGui.QPen(QtGui.QColor("#ff8a6b"), 2.6))
            p.drawLine(QtCore.QPointF(d.x - 16, d.y + 16), QtCore.QPointF(d.x + 16, d.y - 16))
        if d.name in self.main.flags("solo"):
            p.setPen(QtGui.QPen(QtGui.QColor(theme.TEXT), 1.6))
            p.drawEllipse(QtCore.QPointF(d.x, d.y), 28, 28)
        h = self.main.heights().get(d.name, 0.0)
        if h:                       # one or two arrow heads: how far up or down
            up = 1 if h > 0 else -1
            p.setPen(QtGui.QPen(QtGui.QColor(theme.TEXT), 2.0))
            for i in range(2 if abs(h) > 0.75 else 1):
                y = d.y - 17 + 5 * i
                p.drawPolyline(QtGui.QPolygonF([
                    QtCore.QPointF(d.x + 21, y + 2 * up), QtCore.QPointF(d.x + 26, y - 2 * up),
                    QtCore.QPointF(d.x + 31, y + 2 * up)]))
        if abs(d.angle - d.want) * d.radius > 12 and not off:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor("#f2b860"))
            p.drawEllipse(QtCore.QPointF(X + d.radius * math.cos(d.want),
                                         Y + d.radius * math.sin(d.want)), 2.6, 2.6)
        p.setOpacity(1.0)

    def _paint_stand(self, p, d, z):
        """Front (light) or back (dark) in the recording, as a word on the disc."""
        f = QtGui.QFont(theme.FONT_UI)
        f.setPixelSize(12)
        f.setWeight(QtGui.QFont.DemiBold)
        p.setFont(f)
        p.setOpacity(0.7 + 0.3 * d.fade)
        text = t(f"stage.stand.{z}")
        w = p.fontMetrics().horizontalAdvance(text) + 14
        box = QtCore.QRectF(d.x - w / 2, d.y - 42, w, 18)
        front = z == 2
        p.setPen(QtGui.QPen(QtGui.QColor(theme.ACC), 1.2))
        p.setBrush(QtGui.QColor(theme.ACC if front else theme.BG))
        p.drawRoundedRect(box, 3, 3)
        p.setPen(QtGui.QColor(theme.BG if front else theme.TEXT))
        p.drawText(box, QtCore.Qt.AlignCenter, text)

    def _paint_tag(self, p, d):
        """Level and place in numbers, for the one under the mouse."""
        p.setOpacity(1.0)
        p.setFont(self._tag_font)
        v = self.main.levels().get(d.name, 0)
        left = round(50 * (1 - d.place))
        a = (t("stage.muted") if d.name in self.main.flags("mute")
             else t("stem.off") if v <= self._lo else f"{v / 2:+.1f} dB".replace("-", "−").replace(".", t("decimal"))
             if v else "0 dB")
        b = t("stage.sides", left=left, right=100 - left)
        rows = [a, b]
        if d.name in self._depths:
            rows.append(t(f"stage.rec.{self._depths[d.name]}"))
        fm = p.fontMetrics()
        w = max(map(fm.horizontalAdvance, rows)) + 18
        h = 6 + 18 * len(rows)
        top = d.y - 46 - h if d.y > 50 + h else d.y + 62
        tag = QtCore.QRectF(max(4.0, min(W - w - 4, d.x - w / 2)), top, w, h)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(theme.TEXT))
        p.drawRect(tag)
        p.setPen(QtGui.QColor(theme.BG))
        for i, row in enumerate(rows):
            p.drawText(QtCore.QRectF(tag.x(), tag.y() + 3 + 18 * i, w, 18),
                       QtCore.Qt.AlignCenter, row)

    # ------------------------------------------------------------------ #
    def _at(self, pos):
        x, y = self._to_stage(pos)
        best = min(self._discs.values(), default=None,
                   key=lambda d: math.hypot(d.x - x, d.y - y))
        return best if best and math.hypot(best.x - x, best.y - y) < 34 else None

    def mousePressEvent(self, ev):  # noqa: N802
        d = self._at(ev.pos())
        if d is None or self.message:
            return
        if ev.button() == QtCore.Qt.LeftButton:
            self._press = (d.name, ev.pos(), False)

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._press is not None:
            name, start, _ = self._press
            if self._drag is None and (ev.pos() - start).manhattanLength() > 4:
                self._drag = name
                self._press = (name, start, True)
                self.setCursor(QtCore.Qt.ClosedHandCursor)
            # A gaming mouse reports 1000 times a second. Only where it is now
            # counts: ``tick`` applies it once per frame.
            self._grip = self._to_stage(ev.pos())
            return
        d = self._at(ev.pos())
        self._hover = d.name if d else None
        self.setCursor(QtCore.Qt.OpenHandCursor if d else QtCore.Qt.ArrowCursor)

    def _move(self, d, x, y):
        dx, dy = x - X, min(-6.0, y - Y)
        d.base = upright(math.hypot(dx, dy), d.lean)
        d.radius = leaned(d.base, d.lean)
        a = math.atan2(dy, dx) + 2 * math.pi
        d.place = max(-1.0, min(1.0, (a - 1.5 * math.pi) / SIDE))
        v = max(self._lo, min(self._hi, round(2 * db_of(d.base))))
        self.main.set_level(d.name, v)
        self.main.set_pan(d.name, d.place)

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if ev.button() != QtCore.Qt.LeftButton or self._press is None:
            return
        name, _pos, moved = self._press
        self._follow()
        self._press = self._drag = self._grip = None
        self.setCursor(QtCore.Qt.OpenHandCursor)
        if not moved:           # a second click may follow: then it is no mute
            self._pending = name
            self._click.start(QtWidgets.QApplication.doubleClickInterval() // 2 + 60)

    def _clicked(self):
        name = getattr(self, "_pending", None)
        if name in self._discs:
            self.main.set_flag("mute", name, name not in self.main.flags("mute"))

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        self._click.stop()
        self._press = None
        d = self._at(ev.pos())
        if d is not None and ev.button() == QtCore.Qt.LeftButton:
            self.put_back(d.name)

    def put_back(self, name):
        self.main.set_level(name, 0)
        self.main.set_pan(name, None)
        self.main.set_height(name, 0.0)
        for kind in ("mute", "solo"):
            if name in self.main.flags(kind):
                self.main.set_flag(kind, name, False)

    def leaveEvent(self, ev):  # noqa: N802
        self._hover = None

    def contextMenuEvent(self, ev):  # noqa: N802
        d = self._at(ev.pos())
        menu = QtWidgets.QMenu(self)
        if d is not None:
            for kind in ("solo", "mute"):
                on = d.name in self.main.flags(kind)
                a = menu.addAction(t("stage." + kind))
                a.setCheckable(True)
                a.setChecked(on)
                a.triggered.connect(lambda _c, k=kind, n=d.name, o=on:
                                    self.main.set_flag(k, n, not o))
            sub = menu.addMenu(t("stage.height"))
            here = self.main.heights().get(d.name, 0.0)
            for h, key in HEIGHTS:
                a = sub.addAction(t("stage.h." + key))
                a.setCheckable(True)
                a.setChecked(h == here)
                a.triggered.connect(lambda _c, v=h, n=d.name: self.main.set_height(n, v))
            menu.addAction(t("stage.back")).triggered.connect(
                lambda _c, n=d.name: self.put_back(n))
            menu.addSeparator()
        menu.addAction(t("stage.back_all")).triggered.connect(self.main.reset_levels)
        menu.exec_(ev.globalPos())
