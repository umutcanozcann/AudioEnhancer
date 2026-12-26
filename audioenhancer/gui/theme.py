"""The look of a concert hall: dark wood, warm light, thin brass lines.

Applied at the QApplication level so combos, menus and tooltips inherit it.
"""

from __future__ import annotations

import os

# ---- palette (shared with meters.py / spectrum.py) ----
BG        = "#1b120c"
PANEL     = "#241810"
PANEL2    = "#2e2015"
LINE      = "#5a4127"
TEXT      = "#f4e3c4"
MUT       = "#b9a07c"
DIM       = "#7d6a50"
ACC       = "#e9b96a"
FONT_TITLE, FONT_UI = "Sitka Text", "Segoe UI"
_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")

QSS = f"""
* {{
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
    color: {TEXT};
}}
QWidget {{
    background: {BG};
}}
QMainWindow, QDialog {{
    background: {BG};
}}

/* ---------- header ---------- */
#header {{
    background: {BG};
}}
#headerTitle {{
    font-size: 18px; font-weight: 650; color: {TEXT};
}}
#headerTitle b, #headerTitle Accent {{
    color: {ACC};
}}
#headerSub {{
    font-size: 12px; color: {MUT};
}}
#statusPill {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 12.5px;
    color: {MUT};
}}
#statusDot {{
    background: {ACC};
    border-radius: 3px;
    min-width: 8px; max-width: 8px;
    min-height: 8px; max-height: 8px;
}}

/* ---------- cards ---------- */
QGroupBox {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 3px;
    margin-top: 12px;
    padding: 14px 14px 12px 14px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 6px;
    color: {MUT};
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}}
#card {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 3px;
}}
#cardTitle {{
    color: {TEXT};
    font-family: "{FONT_TITLE}", Georgia, serif;
    font-size: 17px;
}}

/* ---------- labels / fields ---------- */
QLabel {{
    background: transparent;
    color: {MUT};
}}
#fieldLabel {{
    color: {MUT};
    font-size: 12.5px;
    font-weight: 550;
}}
#hint {{
    color: {DIM};
    font-size: 11.5px;
}}

/* ---------- inputs ---------- */
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background: {PANEL2};
    border: 1px solid {LINE};
    border-radius: 3px;
    padding: 8px 12px;
    min-height: 18px;       /* never squeezed below one line of text */
    selection-background-color: {ACC};
    selection-color: #1b120c;
}}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {{
    border-color: #8a6a40;
}}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {{
    border-color: {ACC};
}}
QComboBox::drop-down {{
    border: 0;
    width: 26px;
}}
QComboBox::down-arrow {{ image: url("{_DIR}/arrow-down.png"); width: 14px; height: 14px; margin-right: 8px; }}
QComboBox QAbstractItemView {{
    background: {PANEL2};
    border: 1px solid {LINE};
    border-radius: 3px;
    selection-background-color: #5a4127;
    selection-color: {TEXT};
    outline: 0;
    padding: 4px;
}}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button {{
    background: {PANEL};
    border: 1px solid {LINE};
    width: 18px;
}}
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{ image: url("{_DIR}/arrow-up.png"); width: 10px; height: 10px; }}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{ image: url("{_DIR}/arrow-down.png"); width: 10px; height: 10px; }}

/* ---------- sliders ---------- */
QSlider {{ background: transparent; min-height: 22px; }}
QSlider::groove:horizontal {{
    height: 4px; border-radius: 2px; background: {LINE};
}}
QSlider::sub-page:horizontal {{ background: {ACC}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {TEXT}; width: 16px; margin: -6px 0; border-radius: 3px;
}}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {ACC}; }}

/* ---------- buttons ---------- */
QPushButton {{
    background: {PANEL2};
    border: 1px solid {LINE};
    border-radius: 3px;
    padding: 9px 16px;
    color: {TEXT};
}}
QPushButton:hover {{
    border-color: #8a6a40;
    background: #3a2a1b;
}}
QPushButton:pressed {{
    background: #2e2015;
}}
QPushButton:disabled {{
    color: {DIM};
    border-color: #3a2a1b;
}}
#btnPrimary {{
    background: {TEXT}; color: {BG}; border: 1px solid {TEXT}; font-weight: 600;
}}
#btnPrimary:hover {{ background: #fff2d8; }}
#btnPrimary:focus {{ border-color: {ACC}; }}
#btnOriginal:checked {{ background: {ACC}; color: {BG}; border-color: {ACC}; font-weight: 600; }}
#pageTitle {{ font-family: "{FONT_TITLE}", Georgia, serif; font-size: 25px; color: {TEXT}; }}
#foot {{ font-size: 12.5px; color: {MUT}; }}
#btnBypass {{
    background: {PANEL2};
    border: 1px solid {LINE};
}}
#btnBypassOn {{
    background: #a8620f;
    color: #fff;
    font-weight: bold;
    border: 1px solid #a8620f;
}}

/* ---------- status box ---------- */
#statusBox {{
    background: #160e08;
    border: 1px solid {LINE};
    border-radius: 3px;
    padding: 8px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 12.5px;
}}

/* ---------- scrollbar / tooltip ---------- */
QScrollBar:vertical {{
    background: {BG};
    width: 10px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background: #5a4127;
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #8a6a40;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
}}
QMenu {{ background: {PANEL2}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 7px 26px 7px 24px; }}
QMenu::item:selected {{ background: {LINE}; }}
QToolTip {{
    background: {PANEL2};
    color: {TEXT};
    border: 1px solid {LINE};
    border-radius: 3px;
    padding: 6px 10px;
}}
"""
