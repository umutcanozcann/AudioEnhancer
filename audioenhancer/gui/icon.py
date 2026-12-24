"""The AudioEnhancer icon, drawn once and used everywhere.

An "A" whose crossbar is a sound wave. ``python -m audioenhancer.gui.icon FILE``
writes the multi-size app.ico from the same drawing (needs Pillow).
"""

from __future__ import annotations

from PyQt5 import QtCore, QtGui

P = QtCore.QPointF
# state -> (start and end of the gradient along the letter, wave)
COLOURS = {
    "on": ("#35e0ff", "#8b5cff", "#ffffff"),
    "bypass": ("#ffc453", "#ff7a3c", "#ffffff"),
    "off": ("#8d99b3", "#5b6785", "#c9d1e0"),
}


def draw(size: int, state: str = "on") -> QtGui.QImage:
    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size / 256.0, size / 256.0)         # drawn on a 256 grid
    c0, c1, wave = (QtGui.QColor(c) for c in COLOURS[state])
    small = size < 40                           # fewer, bolder shapes

    # tile
    tile = QtCore.QRectF(4, 4, 248, 248)
    g = QtGui.QLinearGradient(0, 0, 0, 256)
    g.setColorAt(0, QtGui.QColor("#1b2747"))
    g.setColorAt(1, QtGui.QColor("#090d1a"))
    p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 34), 3))
    p.setBrush(g)
    p.drawRoundedRect(tile, 58, 58)

    # light behind the letter
    if state != "off" and not small:
        glow = QtGui.QRadialGradient(128, 150, 118)
        a, b = QtGui.QColor(c1), QtGui.QColor(c1)
        a.setAlpha(105)
        b.setAlpha(0)
        glow.setColorAt(0, a)
        glow.setColorAt(1, b)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(glow)
        p.drawRoundedRect(tile, 58, 58)

    if small:                                   # fill more of the tile
        p.translate(128, 132)
        p.scale(1.14, 1.14)
        p.translate(-128, -132)

    # the letter
    g = QtGui.QLinearGradient(50, 40, 206, 216)
    g.setColorAt(0, c0)
    g.setColorAt(1, c1)
    a = QtGui.QPainterPath(P(56, 204))
    a.lineTo(P(128, 54))
    a.lineTo(P(200, 204))
    p.setBrush(QtCore.Qt.NoBrush)
    p.setPen(QtGui.QPen(QtGui.QBrush(g), 36 if small else 27, QtCore.Qt.SolidLine,
                        QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
    p.drawPath(a)

    # its crossbar: a sound wave
    bars = (((128, 40),) if size < 20 else ((112, 26), (144, 42)) if small
            else ((104, 24), (120, 52), (136, 34), (152, 20)))
    p.setPen(QtGui.QPen(wave, 24 if size < 20 else 17 if small else 9,
                        QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
    for x, h in bars:
        p.drawLine(P(x, 172 - h / 2), P(x, 172 + h / 2))
    p.end()
    return img


def pixmap(size: int, state: str = "on") -> QtGui.QPixmap:
    return QtGui.QPixmap.fromImage(draw(size, state))


def icon(state: str) -> QtGui.QIcon:
    ic = QtGui.QIcon()
    for s in (16, 20, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(pixmap(s, state))
    return ic


def write_ico(path: str) -> None:
    from PIL import Image
    frames = []
    for s in (256, 128, 64, 48, 32, 24, 16):
        im = draw(s).convertToFormat(QtGui.QImage.Format_RGBA8888)
        bits = im.constBits()
        bits.setsize(im.byteCount())
        frames.append(Image.frombytes("RGBA", (s, s), bytes(bits)))
    frames[0].save(path, sizes=[f.size for f in frames], append_images=frames[1:])


if __name__ == "__main__":
    import sys
    write_ico(sys.argv[1])
