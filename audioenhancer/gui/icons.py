"""Line drawings of the instruments (24 x 24 grid), drawn for this app."""

from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtSvg

_P = {
    "mic": "M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0zM5 11a7 7 0 0 0 14 0M12 18v4M8 22h8",
    "drum": "M3 9c0-4.500 18-4.500 18 0s-18 4.500-18 0v8c0 4.500 18 4.500 18 0V9M2 2l8 6M22 2l-8 6",
    "bass": "M21 2l-8 9M19 1l4 4M13 11c-3-3-6 0-6 2-4 0-6 4-4 7 3 3 8 1 8-3 2 0 5-3 2-6zM6 17l2 2",
    "eguitar": "M22 2l-9 9M20 1l3 3M13 11l-1-4-3 4c-5 1-7 5-6 8 1 4 7 4 9 0l1-3 4-2zM7 15l3 3",
    "aguitar": "M22 2l-8 8M20 1l3 3M14 10c-2-2-5-1-6 2-5 0-7 5-4 8s8 1 8-4c3-1 4-4 2-6z"
               "M9.500 15a1.500 1.500 0 1 1-3 0a1.500 1.500 0 1 1 3 0",
    "piano": "M3 21V5c0-3 7-3 8 1 1 5 10 3 10 9v6zM3 16h18M7 16v5M11 16v5M15 16v5",
    "keys": "M1 7h22v11H1zM5 12v6M9 12v6M13 12v6M17 12v6M4 9.500h5",
    "organ": "M4 13V6M8 13V3M12 13V1M16 13V3M20 13V6M2 13h20v8H2zM6 17v4M10 17v4M14 17v4M18 17v4",
    "accordion": "M3 5h4v14H3zM17 5h4v14h-4zM7 6l2.500 1L12 6l2.500 1L17 6M7 18l2.500-1 2.500 1 "
                 "2.500-1 2.500 1M9.500 7v10M12 6v12M14.500 7v10",
    "violin": "M12 1v9M10 3h4M12 10c-3-1-5 1-4 4-3 3-2 8 4 8s7-5 4-8c1-3-1-5-4-4zM10 17h4M21 5L16 21",
    "cello": "M12 1v7M10 3h4M12 8c-4-1-6 2-5 5-3 3-2 8 5 8s8-5 5-8c1-3-1-6-5-5zM10 15h4M12 21v3",
    "trumpet": "M1 9v4M1 11h15l6-5v11l-6-4M6 11v5h7v-5M7 11V7M9.500 11V7M12 11V7",
    "horn": "M2 7h9a6 6 0 1 1-6 6c0-3 3-4 5-3M17 14l5 6-9 2z",
    "sax": "M4 2h4l3 12c0 7 7 7 8 1l3-3M12 9l2-1M13 12l2-1M22 9v6",
    "flute": "M2 20L20 2l2 2L4 22zM8 14l2 2M11 11l2 2M14 8l2 2",
    "reed": "M11 1h2v15h-2zM11 16l-3 6h8l-3-6M9 5h6M9 8h6M9 11h6",
    "harmonica": "M2 8h20v8H2zM2 12h20M6 12v4M10 12v4M14 12v4M18 12v4",
    "harp": "M5 22L5 4c4-4 7 3 15 0L7 22zM8 5v13M11 5v9M14 5.500v5",
    "banjo": "M22 2l-9 9M20 1l3 3M14 16a6 6 0 1 1-12 0a6 6 0 1 1 12 0M6 14l4 4",
    "congas": "M3 4h7l-1 17H4zM13 6h8l-1 15h-6zM3 7h7M13 9h8",
    "tambourine": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 1.500v3M12 19.500v3M1.500 12h3M19.500 12h3",
    "triangle": "M8 20H3L12 4l8 14M21 8l-6 5",
    "timpani": "M2 8h20c0 7-4 11-10 11S2 15 2 8zM7 18l-2 5M17 18l2 5",
    "bells": "M12 3c-5 0-5 6-6 11l-2 3h16l-2-3c-1-5-1-11-6-11zM10 20a2 2 0 0 0 4 0",
    "bars": "M2 6h20M4 6v13M8 6v11M12 6v9M16 6v7M20 6v5",
    "rest": "M9 19a3 2.500 0 1 1-6 0a3 2.500 0 1 1 6 0M21 17a3 2.500 0 1 1-6 0a3 2.500 0 1 1 6 0M9 19V5l12-2v14M9 9l12-2",
}
_OF = {
    "vocals": "mic", "drums": "drum", "bass": "bass", "electric-guitar": "eguitar",
    "guitar": "aguitar", "acoustic-guitar": "aguitar", "piano": "piano", "organ": "organ",
    "synth": "keys", "harpsichord": "piano", "accordion": "accordion", "violin": "violin",
    "viola": "violin", "bowed_strings": "violin", "cello": "cello", "double-bass": "cello",
    "trumpet": "trumpet", "trombone": "trumpet", "brass": "trumpet", "french-horn": "horn",
    "tuba": "horn", "saxophone": "sax", "flute": "flute", "clarinet": "reed", "oboe": "reed",
    "bassoon": "reed", "woodwind": "flute", "harmonica": "harmonica", "harp": "harp",
    "banjo": "banjo", "mandolin": "banjo", "ukulele": "aguitar", "dobro": "aguitar",
    "sitar": "banjo", "congas": "congas", "tambourine": "tambourine", "triangle": "triangle",
    "timpani": "timpani", "bells": "bells", "glockenspiel": "bars", "marimba": "bars",
    "wind-chimes": "bars", "percussion": "congas",
}


def pixmap(name: str, size: float, colour: str, ratio: float) -> QtGui.QPixmap:
    path = _P[_OF.get(name, "rest")]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-1 -1 26 26"><path d="{path}" '
           f'fill="none" stroke="{colour}" stroke-width="1.4" stroke-linecap="round" '
           'stroke-linejoin="round"/></svg>')
    px = max(8, round(size * ratio))
    pm = QtGui.QPixmap(px, px)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode())).render(p)
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm
