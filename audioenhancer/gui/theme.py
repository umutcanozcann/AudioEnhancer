"""Blue 'hi-fi' dark theme for AudioEnhancer (QSS + paint colours).

Applied at the QApplication level so combos, menus, tooltips and spinboxes all
inherit the look. Colours mirror the approved design mockup:
  bg #0a0e16 · panel #111725 · panel2 #161d2e · line #243049
  text #e8ecf3 · muted #8b94a7 · accent #4da3ff (blue)
"""

from __future__ import annotations

# ---- palette (shared with meters.py / spectrum.py) ----
BG        = "#0a0e16"
PANEL     = "#111725"
PANEL2    = "#161d2e"
LINE      = "#243049"
TEXT      = "#e8ecf3"
MUT       = "#8b94a7"
DIM       = "#5b6478"
ACC       = "#4da3ff"
ACC_RGB   = (77, 163, 255)
ACC_SOFT  = (77, 163, 255, 60)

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
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #0f1522, stop:1 #0b101b);
}}

/* ---------- header ---------- */
#header {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255,255,255,0.035), stop:1 rgba(255,255,255,0));
    border-bottom: 1px solid {LINE};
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
    border-radius: 8px;
    min-width: 8px; max-width: 8px;
    min-height: 8px; max-height: 8px;
}}

/* ---------- cards ---------- */
QGroupBox {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 14px;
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
    border-radius: 14px;
}}
#cardTitle {{
    color: {MUT};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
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
    border-radius: 10px;
    padding: 8px 12px;
    selection-background-color: {ACC};
    selection-color: #04101f;
}}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {{
    border-color: #33405a;
}}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {{
    border-color: {ACC};
}}
QComboBox::drop-down {{
    border: 0;
    width: 26px;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {MUT};
    margin-right: 10px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL2};
    border: 1px solid {LINE};
    border-radius: 10px;
    selection-background-color: #1d3a5f;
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
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {MUT};
    width: 0; height: 0;
}}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {MUT};
    width: 0; height: 0;
}}

/* ---------- buttons ---------- */
QPushButton {{
    background: {PANEL2};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 9px 16px;
    color: {TEXT};
}}
QPushButton:hover {{
    border-color: #33405a;
    background: #1b2230;
}}
QPushButton:pressed {{
    background: #161d2e;
}}
QPushButton:disabled {{
    color: {DIM};
    border-color: #1c2436;
}}
#btnPrimary {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #4da3ff, stop:1 #2f7fe0);
    color: #04101f;
    font-weight: 650;
    border: 1px solid #4da3ff;
    border-radius: 10px;
}}
#btnPrimary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #5cadff, stop:1 #3a8ae8);
}}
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

/* ---------- checkboxes (used as toggles) ---------- */
QCheckBox {{
    spacing: 10px;
    color: {TEXT};
}}
QCheckBox::indicator {{
    width: 40px;
    height: 22px;
    border-radius: 11px;
    background: #2a3550;
    border: 1px solid {LINE};
}}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #4da3ff, stop:1 #2f7fe0);
    border-color: #4da3ff;
}}
QCheckBox::indicator::handle {{
    width: 16px;
    height: 16px;
    border-radius: 8px;
    background: #8b94a7;
    margin: 2px;
}}
QCheckBox::indicator:checked::handle {{
    background: #04101f;
    margin-left: 20px;
}}
QCheckBox:disabled {{
    color: {DIM};
}}

/* ---------- status box ---------- */
#statusBox {{
    background: #0d1320;
    border: 1px solid {LINE};
    border-radius: 10px;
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
    background: #2a3550;
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #33405a;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
}}
QToolTip {{
    background: {PANEL2};
    color: {TEXT};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 6px 10px;
}}
"""
