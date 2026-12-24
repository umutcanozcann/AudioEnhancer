"""Main window + system tray for the real-time audio enhancer."""

from __future__ import annotations

import threading

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .. import __version__, audio_devices as devs, updates
from ..backends import AIBackend, ApolloBackend, DSPBackend, OrchestraBackend
from ..backends import orchestra_install
from ..backends.apollo_model import is_installed as apollo_installed
try:  # De-limiter needs the AI stack (torch); absent in the DSP-only build
    from ..backends.delimiter_backend import DeLimiterStage
    from ..backends.delimiter_model import is_installed as delimiter_installed
except ImportError:
    DeLimiterStage = None
    def delimiter_installed(*_a, **_k):
        return False
from ..config import Config
from ..dsp import default_presets
from ..engine import Engine, probe_output_rate
from ..toast import notify
from . import icon
from .i18n import t, set_lang, get_lang
from .meters import LevelMeter
from .spectrum import FPS, SpectrumView
from .toggle import Toggle


# Buffer profiles: (out_latency_s, prefill_ms, proc_block). "safe" trades
# latency for far fewer dropouts.
BUFFER_PROFILES = {
    "low":    (0.03, 60, 512),
    "normal": (0.08, 150, 1024),
    "safe":   (0.20, 400, 2048),
}
# Orchestra faders, in half dB; the lowest position switches the instrument off.
STEMS = ("vocals", "drums", "bass", "other")
STEM_MIN, STEM_MAX = -48, 12
# Combo item sources: (i18n key, data). Display labels are translated on the
# fly, so the UI can switch language live without losing the selected value.
AI_QUALITY_ITEMS = [
    ("aiq.standard", "standard"),
    ("aiq.high", "high"),
    ("aiq.max", "max"),
    ("aiq.native", "native"),
    ("aiq.native4", "native4"),
    ("aiq.native8", "native8"),
]
# (key, data) -> (mode, hf_cutoff). How much of the model's output is used.
AI_MODE_ITEMS = [
    ("aim.top15", "top15"),
    ("aim.top12", "top12"),
    ("aim.top10", "top10"),
    ("aim.full", "full"),
]
AI_MODES = {
    "top15": ("topband", 15000.0),
    "top12": ("topband", 12000.0),
    "top10": ("topband", 10000.0),
    "full":  ("full", 15000.0),
}
# Treble of the whole-model mode (dsp/tone.py).
AI_BRIGHT_ITEMS = [
    ("aib.half", "half"),
    ("aib.trim16", "trim16"),
    ("aib.full", "full"),
]
APOLLO_PROFILE_ITEMS = [
    ("apl.fast", "fast"),
    ("apl.balanced", "balanced"),
    ("apl.best", "best"),
]
APOLLO_VARIANT_ITEMS = [
    ("apv.finetuned", "finetuned"),
    ("apv.original", "original"),
]
OUT_RATE_ITEMS = [("rate.96", 96000), ("rate.192", 192000)]
BUFFER_ITEMS = [
    ("buf.low", "low"),
    ("buf.norm", "normal"),
    ("buf.safe", "safe"),
]


class MainWindow(QtWidgets.QMainWindow):
    _update_found = QtCore.pyqtSignal(str, str)   # emitted from the check thread

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.engine = Engine()
        self._run_rate = cfg.out_rate   # rate the DAC really runs at
        self.presets = default_presets()
        self._sources: list[devs.Device] = []
        self._outputs: list[devs.Device] = []
        self._allow_close = False

        set_lang(getattr(cfg, "language", "tr") or "tr")
        self.setWindowTitle(t("win.title"))
        self._icons = {k: icon.icon(k) for k in icon.COLOURS}
        self.setWindowIcon(self._icons["on"])
        # Widgets fire change signals while they are being filled. Saving then
        # would overwrite the stored settings with half-restored defaults.
        self._restoring = True
        self._build_ui()
        self._refresh_devices()
        self._restore_selection()
        self._update_preset_enabled()
        self._update_output_enabled()
        self._restoring = False

        self._spec_timer = QtCore.QTimer(self)
        self._spec_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._spec_timer.timeout.connect(self._tick_spectrum)
        self._spec_timer.start(1000 // FPS)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)  # ~25 Hz UI refresh

        self._build_tray()
        self._update_found.connect(self._show_update)
        if cfg.check_updates:
            QtCore.QTimer.singleShot(1500, lambda: updates.check_async(
                __version__, cfg.skip_version, self._update_found.emit))
        if cfg.autostart:
            QtCore.QTimer.singleShot(300, self._start)

    # ------------------------------------------------------------------ #
    def _build_ui(self):
        self._tl = []   # (widget, key) -> setText on retranslate
        self._tt = []   # (widget, key) -> setToolTip on retranslate
        self._labels = {}       # widget -> its field label
        self._combo_items = []  # (combo, items) -> rebuild on retranslate

        w = QtWidgets.QWidget()
        self.setCentralWidget(w)
        outer = QtWidgets.QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---------------- header ----------------
        header = QtWidgets.QWidget()
        header.setObjectName("header")
        hlay = QtWidgets.QHBoxLayout(header)
        hlay.setContentsMargins(20, 14, 20, 14)
        hlay.setSpacing(14)

        logo = QtWidgets.QLabel()
        ratio = self.devicePixelRatioF()
        pm = icon.pixmap(round(46 * ratio))
        pm.setDevicePixelRatio(ratio)
        logo.setPixmap(pm)
        logo.setFixedSize(46, 46)
        hlay.addWidget(logo)

        tbox = QtWidgets.QVBoxLayout()
        tbox.setSpacing(1)
        title = QtWidgets.QLabel("Audio<b>Enhancer</b>")
        title.setObjectName("headerTitle")
        title.setTextFormat(QtCore.Qt.RichText)
        sub = QtWidgets.QLabel(t("app.subtitle"))
        sub.setObjectName("headerSub")
        self._tl.append((sub, "app.subtitle"))
        tbox.addWidget(title)
        tbox.addWidget(sub)
        hlay.addLayout(tbox)
        hlay.addStretch(1)

        # language selector (items are language names - never translated)
        self.cbo_lang = QtWidgets.QComboBox()
        self.cbo_lang.addItem("T\u00fcrk\u00e7e", "tr")
        self.cbo_lang.addItem("English", "en")
        self.cbo_lang.setCurrentIndex(0 if get_lang() == "tr" else 1)
        self.cbo_lang.setFixedWidth(96)
        self.cbo_lang.setToolTip("Dil / Language")
        hlay.addWidget(self.cbo_lang)

        self.lbl_run = QtWidgets.QLabel(t("run.stopped"))
        self.lbl_run.setObjectName("statusPill")
        hlay.addWidget(self.lbl_run)

        self.btn_toggle = QtWidgets.QPushButton(t("btn.start"))
        self.btn_toggle.setObjectName("btnPrimary")
        self.btn_toggle.setMinimumHeight(40)
        self.btn_toggle.setMinimumWidth(118)
        self.btn_toggle.setCursor(QtCore.Qt.PointingHandCursor)
        hlay.addWidget(self.btn_toggle)

        self.btn_bypass = QtWidgets.QPushButton(t("btn.bypass.off"))
        self.btn_bypass.setMinimumHeight(40)
        self.btn_bypass.setCheckable(True)
        self._tt.append((self.btn_bypass, "tip.bypass"))
        self.btn_bypass.setToolTip(t("tip.bypass"))
        self._style_bypass(False)
        hlay.addWidget(self.btn_bypass)

        outer.addWidget(header)

        # ---------------- body (two columns) ----------------
        body = QtWidgets.QWidget()
        blay = QtWidgets.QHBoxLayout(body)
        blay.setContentsMargins(18, 16, 18, 14)
        blay.setSpacing(16)
        left = QtWidgets.QVBoxLayout(); left.setSpacing(14)
        right = QtWidgets.QVBoxLayout(); right.setSpacing(14)

        def card(title_key):
            f = QtWidgets.QFrame()
            f.setObjectName("card")
            v = QtWidgets.QVBoxLayout(f)
            v.setContentsMargins(14, 12, 14, 14)
            v.setSpacing(10)
            tl = QtWidgets.QLabel(t(title_key))
            tl.setObjectName("cardTitle")
            self._tl.append((tl, title_key))
            v.addWidget(tl)
            return f, v

        def field(v, label_key, widget):
            if label_key:
                lb = QtWidgets.QLabel(t(label_key))
                lb.setObjectName("fieldLabel")
                self._tl.append((lb, label_key))
                v.addWidget(lb)
                self._labels[widget] = lb
            v.addWidget(widget)

        def pair(v, *fields):
            """Two fields side by side."""
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(12)
            for label_key, widget in fields:
                col = QtWidgets.QVBoxLayout()
                col.setSpacing(10)
                field(col, label_key, widget)
                row.addLayout(col, 1)
            v.addLayout(row)

        # ----- widgets -----
        self.cbo_source = QtWidgets.QComboBox()
        self.cbo_output = QtWidgets.QComboBox()
        self.cbo_backend = QtWidgets.QComboBox()
        self.cbo_preset = QtWidgets.QComboBox()
        self.cbo_preset.addItems(list(self.presets.keys()))
        self.chk_excl = Toggle(t("chk.exclusive"))
        self.chk_excl.setChecked(True)
        self._tl.append((self.chk_excl, "chk.exclusive"))

        self.cbo_ai_quality = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_ai_quality, AI_QUALITY_ITEMS)
        self.cbo_ai_mode = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_ai_mode, AI_MODE_ITEMS)
        self._tt.append((self.cbo_ai_mode, "tip.ai_mode"))
        self.cbo_ai_mode.setToolTip(t("tip.ai_mode"))

        self.cbo_ai_bright = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_ai_bright, AI_BRIGHT_ITEMS)
        self._tt.append((self.cbo_ai_bright, "tip.ai_bright"))
        self.cbo_ai_bright.setToolTip(t("tip.ai_bright"))

        self.spin_ai_gain = QtWidgets.QDoubleSpinBox()
        self.spin_ai_gain.setRange(0.0, 2.0)
        self.spin_ai_gain.setSingleStep(0.1)
        self.spin_ai_gain.setValue(1.0)
        self._tt.append((self.spin_ai_gain, "tip.ai_gain"))
        self.spin_ai_gain.setToolTip(t("tip.ai_gain"))

        self.cbo_apollo = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_apollo, APOLLO_PROFILE_ITEMS)
        self.cbo_apollo.setCurrentIndex(1)  # balanced
        self._tt.append((self.cbo_apollo, "tip.apollo"))
        self.cbo_apollo.setToolTip(t("tip.apollo"))

        self.cbo_apollo_model = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_apollo_model, APOLLO_VARIANT_ITEMS)
        self._apply_apollo_model_state()
        self._tt.append((self.cbo_apollo_model, "tip.apollo_model"))
        self.cbo_apollo_model.setToolTip(t("tip.apollo_model"))

        self.chk_polish = Toggle(t("chk.polish"))
        self.chk_polish.setChecked(True)
        self._tl.append((self.chk_polish, "chk.polish"))

        self.chk_forward = Toggle(t("chk.forward"))
        self.chk_forward.setToolTip(t("tip.forward"))
        self._tl.append((self.chk_forward, "chk.forward"))
        self._tt.append((self.chk_forward, "tip.forward"))
        if not apollo_installed(variant="original"):
            self.chk_forward.setEnabled(False)

        self.chk_delim = Toggle(
            t("chk.delim") if delimiter_installed() else t("chk.delim.nomodel"))
        self.chk_delim.setToolTip(t("tip.delim"))
        self._tt.append((self.chk_delim, "tip.delim"))
        if not delimiter_installed():
            self.chk_delim.setEnabled(False)

        self.cbo_buffer = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_buffer, BUFFER_ITEMS)
        self.cbo_buffer.setCurrentIndex(1)  # normal

        self.cbo_rate = QtWidgets.QComboBox()
        self._fill_combo(self.cbo_rate, OUT_RATE_ITEMS)

        btn_refresh = QtWidgets.QPushButton(t("btn.refresh"))
        self._tl.append((btn_refresh, "btn.refresh"))
        btn_refresh.clicked.connect(self._refresh_devices)
        src_row = QtWidgets.QHBoxLayout()
        src_row.setSpacing(8)
        src_row.addWidget(self.cbo_source, 1)
        src_row.addWidget(btn_refresh)

        self.meter_in = LevelMeter("IN ")
        self.meter_out = LevelMeter("OUT")
        self.spectrum = SpectrumView()

        self.lbl_status = QtWidgets.QLabel(t("st.stopped"))
        self.lbl_status.setObjectName("statusBox")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setMinimumHeight(62)
        self.lbl_status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lbl_status.setStyleSheet(self._status_style("#cfd6dd"))

        # ----- routing card -----
        f, v = card("card.routing")
        field(v, "f.source", self._wrap(src_row))
        field(v, "f.output", self.cbo_output)
        pair(v, ("f.out_rate", self.cbo_rate), ("f.buffer", self.cbo_buffer))
        v.addWidget(self.chk_excl)
        left.addWidget(f)

        # ----- processing card -----
        f, v = card("card.processing")
        field(v, "f.backend", self.cbo_backend)
        pair(v, ("f.preset", self.cbo_preset), ("f.ai_effect", self.spin_ai_gain))
        v.addWidget(self.chk_forward)
        v.addWidget(self.chk_polish)
        v.addWidget(self.chk_delim)
        left.addWidget(f)
        left.addStretch(1)

        # ----- levels card -----
        f, v = card("card.levels")
        v.addWidget(self.meter_in)
        v.addWidget(self.meter_out)
        right.addWidget(f)

        # ----- AI / advanced card -----
        f, v = card("card.ai")
        field(v, "f.ai_quality", self.cbo_ai_quality)
        field(v, "f.ai_mode", self.cbo_ai_mode)
        field(v, "f.ai_bright", self.cbo_ai_bright)
        field(v, "f.apollo_profile", self.cbo_apollo)
        field(v, "f.apollo_model", self.cbo_apollo_model)
        right.addWidget(f)
        self.card_ai = f

        # ----- instruments card (Orchestra) -----
        f, v = card("card.stems")
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self._faders = {}
        for row, name in enumerate(STEMS):
            lb = QtWidgets.QLabel(t("stem." + name))
            lb.setObjectName("fieldLabel")
            self._tl.append((lb, "stem." + name))
            sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sl.setRange(STEM_MIN, STEM_MAX)
            sl.setPageStep(4)
            sl.setAccessibleName(name)
            sl.setToolTip(t("tip.stems"))
            self._tt.append((sl, "tip.stems"))
            val = QtWidgets.QLabel()
            val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            val.setFixedWidth(62)
            grid.addWidget(lb, row, 0)
            grid.addWidget(sl, row, 1)
            grid.addWidget(val, row, 2)
            self._faders[name] = (sl, val)
            sl.valueChanged.connect(self._on_fader)
        v.addLayout(grid)
        self.btn_stem_reset = QtWidgets.QPushButton(t("stem.reset"))
        self._tl.append((self.btn_stem_reset, "stem.reset"))
        self.btn_stem_reset.clicked.connect(self._reset_faders)
        v.addWidget(self.btn_stem_reset, 0, QtCore.Qt.AlignRight)
        self._fader_save = QtCore.QTimer(self)      # one write per drag
        self._fader_save.setSingleShot(True)
        self._fader_save.setInterval(400)
        self._fader_save.timeout.connect(self._save_cfg)
        right.addWidget(f)
        self.card_stems = f

        right.addWidget(self.lbl_status)
        right.addStretch(1)

        blay.addLayout(left, 5)
        blay.addLayout(right, 4)
        # On a small screen the body scrolls; its fields are never squeezed.
        self._body = body
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self._scroll = scroll
        outer.addWidget(scroll, 3)

        # ----- spectrum: full width, always in view -----
        f, v = card("card.spectrum")
        v.addWidget(self.spectrum)
        foot = QtWidgets.QVBoxLayout()
        foot.setContentsMargins(18, 0, 18, 18)
        foot.addWidget(f)
        outer.addLayout(foot, 1)

        # ---------------- signals ----------------
        self.cbo_preset.currentTextChanged.connect(self._on_preset_changed)
        self.cbo_backend.currentIndexChanged.connect(self._on_backend_changed)
        self.cbo_buffer.currentIndexChanged.connect(self._on_buffer_changed)
        self.cbo_rate.currentIndexChanged.connect(self._on_buffer_changed)
        self.cbo_ai_quality.currentIndexChanged.connect(self._on_ai_setting_changed)
        self.chk_polish.stateChanged.connect(self._on_ai_setting_changed)
        self.chk_forward.stateChanged.connect(self._on_ai_setting_changed)
        self.chk_delim.stateChanged.connect(self._on_delim_changed)
        self.cbo_apollo.currentIndexChanged.connect(self._on_ai_setting_changed)
        self.cbo_apollo_model.currentIndexChanged.connect(self._on_ai_setting_changed)
        self.cbo_ai_mode.currentIndexChanged.connect(self._on_ai_shaping_changed)
        self.cbo_ai_bright.currentIndexChanged.connect(self._on_ai_shaping_changed)
        self.spin_ai_gain.valueChanged.connect(self._on_ai_shaping_changed)
        self.btn_toggle.clicked.connect(self._toggle)
        self.btn_bypass.toggled.connect(self._on_bypass)
        self.cbo_lang.currentIndexChanged.connect(self._on_language_changed)
        self.chk_excl.stateChanged.connect(self._on_setting_changed)
        self.cbo_source.currentIndexChanged.connect(self._on_setting_changed)
        self.cbo_output.currentIndexChanged.connect(self._on_setting_changed)
        QtWidgets.QShortcut(QtGui.QKeySequence("B"), self,
                            activated=self.btn_bypass.toggle)
        self.setWindowTitle(t("win.title"))
        self._fit_window(1035, 930)

    # ------------------------------------------------------------------ #
    # i18n helpers
    def _fit_window(self, w: int, h: int):
        self._scroll.setMinimumWidth(self._body.minimumSizeHint().width() + 12)
        room = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(w, room.width() - 20), min(h, room.height() - 50))

    def _fill_combo(self, combo, items):
        """Rebuild a combo from (key, data) items, preserving the selection."""
        cur = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for key, data in items:
            combo.addItem(t(key), data)
        combo.blockSignals(False)
        if cur is not None:
            i = combo.findData(cur)
            if i >= 0:
                combo.setCurrentIndex(i)
        for idx, (c, _it) in enumerate(self._combo_items):
            if c is combo:
                self._combo_items[idx] = (combo, items)
                break
        else:
            self._combo_items.append((combo, items))

    def _apply_apollo_model_state(self):
        """Disable the fine-tuned variant when its model is not installed."""
        if not apollo_installed(variant="finetuned"):
            fi = self.cbo_apollo_model.findData("finetuned")
            if fi >= 0:
                self.cbo_apollo_model.model().item(fi).setEnabled(False)
            if self.cbo_apollo_model.currentData() == "finetuned":
                oi = self.cbo_apollo_model.findData("original")
                if oi >= 0:
                    self.cbo_apollo_model.setCurrentIndex(oi)

    def _on_language_changed(self, _i):
        lang = self.cbo_lang.currentData() or "tr"
        if lang == get_lang():
            return
        set_lang(lang)
        self.cfg.language = lang
        self._retranslate()
        self._save_cfg()

    def _on_fader(self, *_a):
        """Instrument levels are mixed at the DAC, so they are heard at once."""
        gains = {}
        for name, (sl, val) in self._faders.items():
            off = sl.value() == STEM_MIN
            db = sl.value() / 2.0
            gains[name] = 0.0 if off else 10.0 ** (db / 20.0)
            val.setText(t("stem.off") if off else f"{db:+.1f} dB" if db else "0 dB")
        self.engine.set_levels(gains)
        self._fader_save.start()

    def _reset_faders(self):
        for sl, _val in self._faders.values():
            sl.setValue(0)

    def _on_setting_changed(self, *_a):
        """Any on-screen setting persists immediately (survives restart)."""
        self._update_output_enabled()
        self._save_cfg()

    def _update_output_enabled(self):
        """Exclusive/shared is a WASAPI choice; ASIO is always direct."""
        out = self._dev_by_id(self._outputs, self.cbo_output.currentData())
        self.chk_excl.setEnabled(out is None or out.api != "ASIO")

    def _retranslate(self):
        """Re-apply every translatable string for the current language."""
        self.setWindowTitle(t("win.title"))
        for wd, key in self._tl:
            wd.setText(t(key))
        for wd, key in self._tt:
            wd.setToolTip(t(key))
        if hasattr(self, "_faders"):
            self._on_fader()
        # de-limiter checkbox has a distinct 'model missing' label
        if hasattr(self, "chk_delim"):
            self.chk_delim.setText(
                t("chk.delim") if delimiter_installed() else t("chk.delim.nomodel"))
        # rebuild translatable combos (selection preserved, signals blocked)
        for combo, items in self._combo_items:
            self._fill_combo(combo, items)
        self._apply_apollo_model_state()
        # run-state pill + buttons follow the current language
        if hasattr(self, "btn_toggle"):
            self.btn_toggle.setText(
                t("btn.stop") if self.engine.is_running() else t("btn.start"))
        if hasattr(self, "btn_bypass"):
            self.btn_bypass.setText(
                t("btn.bypass.on") if self.btn_bypass.isChecked()
                else t("btn.bypass.off"))
        self._set_run_state(self.engine.is_running(),
                            getattr(self, "btn_bypass", None) is not None
                            and self.btn_bypass.isChecked())
        # tray menu
        if hasattr(self, "act_toggle"):
            self.act_toggle.setText(t("tray.toggle"))
        if hasattr(self, "act_show"):
            self.act_show.setText(t("tray.show"))
        if hasattr(self, "act_quit"):
            self.act_quit.setText(t("tray.quit"))
        # spectrum re-paints with the new legend on its next update
        if hasattr(self, "spectrum"):
            self.spectrum.update()

    def _set_run_state(self, running: bool, bypass: bool = False):
        if hasattr(self, "tray"):
            self.tray.setIcon(self._icons["off" if not running else
                                          "bypass" if bypass else "on"])
        if not hasattr(self, "lbl_run"):
            return
        if not running:
            self.lbl_run.setText(t("run.stopped"))
            self.lbl_run.setStyleSheet("")
        elif bypass:
            self.lbl_run.setText(t("run.bypass"))
            self.lbl_run.setStyleSheet("color:#ffb35c;")
        else:
            self.lbl_run.setText(t("run.running"))
            self.lbl_run.setStyleSheet("color:#4da3ff;")

    def showEvent(self, ev):
        super().showEvent(ev)
        if getattr(self, "_dark_tb_done", False):
            return
        self._dark_tb_done = True
        try:  # dark native title bar to match the theme (Win10 20H1+ / Win11)
            import ctypes
            from ctypes import byref, c_uint, sizeof
            hwnd = int(self.winId())
            dwm = ctypes.windll.dwmapi
            for attr in (20, 19):
                val = c_uint(1)  # 4-byte BOOL/DWORD as the API expects
                if dwm.DwmSetWindowAttribute(hwnd, attr, byref(val), sizeof(val)) == 0:
                    break
        except Exception:
            pass

    @staticmethod
    def _status_style(color: str) -> str:
        """Full stylesheet for the status box. _tick() used to set only
        'color:...', which wiped the background/border/font every frame and
        left the text unreadable - always set the whole sheet."""
        return (f"color:{color}; background:#0d1320; border:1px solid #243049;"
                "border-radius:10px; padding:8px; font-size:12.5px;"
                "font-family:'Consolas','Courier New',monospace;")

    @staticmethod
    def _wrap(layout):
        c = QtWidgets.QWidget()
        c.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return c

    # ------------------------------------------------------------------ #
    def _refresh_devices(self):
        # PortAudio caches devices at init; re-enumerate so a driver installed
        # after startup (e.g. VB-CABLE) shows up. Only safe while stopped.
        if not self.engine.is_running():
            devs.refresh()
        self._sources = devs.all_sources()
        self._outputs = devs.list_outputs()
        prev_src = self.cbo_source.currentData()
        prev_out = self.cbo_output.currentData()
        self.cbo_source.blockSignals(True)
        self.cbo_output.blockSignals(True)
        self.cbo_source.clear()
        for d in self._sources:
            if d.is_vbcable:
                tag = "  [VB-CABLE]"
            elif d.kind == "loopback":
                tag = "  [loopback]"
            else:
                tag = f"  [{d.api}]"
            self.cbo_source.addItem(f"{d.name}{tag}", d.id)
        self.cbo_output.clear()
        for d in self._outputs:
            tag = "ASIO" if d.api == "ASIO" else "WASAPI"
            self.cbo_output.addItem(f"{d.name}  [{tag}]", d.id)
        # keep the user's selection across a refresh (signals stay blocked so
        # this does not trigger a save); fall back to the first device
        self._select_by_data(self.cbo_source, prev_src)
        if self.cbo_source.currentData() is None and self._sources:
            self.cbo_source.setCurrentIndex(0)
        self._select_by_data(self.cbo_output, prev_out)
        if self.cbo_output.currentData() is None and self._outputs:
            self.cbo_output.setCurrentIndex(0)
        self.cbo_source.blockSignals(False)
        self.cbo_output.blockSignals(False)
        self._update_output_enabled()
        self._populate_backends()

    def _populate_backends(self):
        self.cbo_backend.blockSignals(True)
        prev = self.cbo_backend.currentData()
        self.cbo_backend.clear()
        # DSP always available
        self.cbo_backend.addItem(DSPBackend.name, "dsp")
        # AI: cheap file-existence probe only (lazy=True never loads the
        # multi-GB model, so refreshing the device list stays instant).
        probe = AIBackend(in_rate=48000, lazy=True)
        installed = probe.can_install()
        idx = self.cbo_backend.count()
        label = (AIBackend.name if installed
                 else f"{AIBackend.name} {t('be.model_missing')}")
        self.cbo_backend.addItem(label, "ai")
        model = self.cbo_backend.model()
        model.item(idx).setEnabled(installed)
        tip = (t("tip.be_ai") if installed else probe.unavailable_reason)
        self.cbo_backend.setItemData(idx, tip, QtCore.Qt.ToolTipRole)

        # Orchestra: Demucs splits the instruments, FlashSR restores each one.
        orc = OrchestraBackend(in_rate=48000, lazy=True)
        orc_ok = orc.can_install()
        oidx = self.cbo_backend.count()
        # Needs FlashSR; its own files are offered for download on first start.
        self.cbo_backend.addItem(
            OrchestraBackend.name if orc_ok else f"{OrchestraBackend.name} "
            + t("be.on_first_start" if installed else "be.model_missing"), "orchestra")
        model.item(oidx).setEnabled(installed)
        self.cbo_backend.setItemData(
            oidx, t("tip.be_orchestra") if installed else orc.unavailable_reason,
            QtCore.Qt.ToolTipRole)

        # Apollo: music-repair model - tiny, fast, natively stereo.
        ap = ApolloBackend(in_rate=48000, lazy=True)
        ap_ok = ap.can_install()
        aidx = self.cbo_backend.count()
        self.cbo_backend.addItem(
            ApolloBackend.name if ap_ok
            else f"{ApolloBackend.name} {t('be.model_missing')}", "apollo")
        model.item(aidx).setEnabled(ap_ok)
        self.cbo_backend.setItemData(
            aidx,
            (t("tip.be_apollo") if ap_ok else ap.unavailable_reason),
            QtCore.Qt.ToolTipRole)

        want = prev or self.cfg.backend
        j = self.cbo_backend.findData(want)
        self.cbo_backend.setCurrentIndex(j if (j >= 0 and model.item(j).isEnabled()) else 0)
        self.cbo_backend.blockSignals(False)

    def _restore_selection(self):
        # Resolve both before touching a combo: each selection saves the config.
        src_id = devs.resolve_id(self._sources, self.cfg.source_id)
        out_id = devs.resolve_id(self._outputs, self.cfg.output_id)
        exclusive = self.cfg.exclusive
        ri = self.cbo_rate.findData(self.cfg.out_rate)
        if ri >= 0:
            self.cbo_rate.blockSignals(True)
            self.cbo_rate.setCurrentIndex(ri)
            self.cbo_rate.blockSignals(False)
        self._select_by_data(self.cbo_source, src_id)
        self._select_by_data(self.cbo_output, out_id)
        i = self.cbo_preset.findText(self.cfg.preset)
        if i >= 0:
            self.cbo_preset.setCurrentIndex(i)
        self.chk_excl.setChecked(exclusive)
        qi = self.cbo_ai_quality.findData(self.cfg.ai_quality)
        if qi >= 0:
            self.cbo_ai_quality.setCurrentIndex(qi)
        self.chk_polish.setChecked(self.cfg.ai_polish)
        self.chk_forward.setChecked(self.cfg.orchestra_forward
                                    and self.chk_forward.isEnabled())
        for name, (sl, _val) in self._faders.items():
            try:
                sl.setValue(round(2 * float(self.cfg.stem_levels.get(name, 0.0))))
            except (AttributeError, TypeError, ValueError, OverflowError):
                sl.setValue(0)
        self._on_fader()
        self.chk_delim.blockSignals(True)
        self.chk_delim.setChecked(bool(self.cfg.delimiter) and self.chk_delim.isEnabled())
        self.chk_delim.blockSignals(False)
        mi =self.cbo_ai_mode.findData(self.cfg.ai_mode_key)
        if mi >= 0:
            self.cbo_ai_mode.setCurrentIndex(mi)
        self._select_by_data(self.cbo_ai_bright, self.cfg.ai_brightness)
        self.spin_ai_gain.setValue(self.cfg.ai_gain)
        api = self.cbo_apollo.findData(self.cfg.apollo_profile)
        if api >= 0:
            self.cbo_apollo.setCurrentIndex(api)
        avi = self.cbo_apollo_model.findData(self.cfg.apollo_variant)
        if avi >= 0 and self.cbo_apollo_model.model().item(avi).isEnabled():
            self.cbo_apollo_model.setCurrentIndex(avi)
        bi = self.cbo_buffer.findData(self.cfg.buffer_mode)
        if bi >= 0:
            self.cbo_buffer.setCurrentIndex(bi)
        # default source: prefer VB-CABLE if present and nothing saved
        if not self.cfg.source_id:
            vb = devs.find_vbcable_source()
            if vb:
                self._select_by_data(self.cbo_source, vb.id)

    @staticmethod
    def _select_by_data(combo, data):
        if not data:
            return
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    def _dev_by_id(self, lst, dev_id):
        for d in lst:
            if d.id == dev_id:
                return d
        return None

    # ------------------------------------------------------------------ #
    def _build_backend(self, source):
        inner = self._build_inner(source)
        if DeLimiterStage is None or not (self.chk_delim.isChecked()
                                          and self.chk_delim.isEnabled()):
            return inner
        if not inner.is_available():
            return inner
        self._set_status(t("st.loading_delim"))
        QtWidgets.QApplication.processEvents()
        return DeLimiterStage(inner, in_rate=source.default_samplerate,
                              channels=self.cfg.channels)

    def _build_inner(self, source):
        preset =self.presets[self.cbo_preset.currentText()]
        mode, cutoff = AI_MODES.get(self.cbo_ai_mode.currentData() or "top15",
                                    AI_MODES["top15"])
        if self.cbo_backend.currentData() == "orchestra":
            self._set_status(t("st.loading_orchestra"))
            QtWidgets.QApplication.processEvents()
            return OrchestraBackend(in_rate=source.default_samplerate,
                                    out_rate=self._run_rate,
                                    channels=self.cfg.channels,
                                    blend=min(1.0, self.spin_ai_gain.value()),
                                    polish=self.chk_polish.isChecked(),
                                    pace=0.9,
                                    forward=self.chk_forward.isChecked())
        if self.cbo_backend.currentData() == "apollo":
            self._set_status(t("st.loading_apollo"))
            QtWidgets.QApplication.processEvents()
            return ApolloBackend(in_rate=source.default_samplerate,
                                 out_rate=self._run_rate,
                                 channels=self.cfg.channels,
                                 profile=self.cbo_apollo.currentData() or "balanced",
                                 variant=self.cbo_apollo_model.currentData() or "original",
                                 blend=min(1.0, self.spin_ai_gain.value()),
                                 polish=self.chk_polish.isChecked(),
                                 pace=0.6)
        if self.cbo_backend.currentData() == "ai":
            # Loading the model takes ~15 s; tell the user instead of freezing
            # silently.
            self._set_status(t("st.loading_ai"))
            QtWidgets.QApplication.processEvents()
            return AIBackend(in_rate=source.default_samplerate,
                             out_rate=self._run_rate,
                             channels=self.cfg.channels,
                             quality=self.cbo_ai_quality.currentData() or "standard",
                             mode=mode, hf_cutoff=cutoff,
                             hf_gain=self.spin_ai_gain.value(),
                             polish=self.chk_polish.isChecked(),
                             brightness=self.cbo_ai_bright.currentData() or "half",
                             pace=0.6)
        return DSPBackend(preset, source.default_samplerate,
                          self._run_rate, self.cfg.channels)

    def _toggle(self):
        if self.engine.is_running():
            self._stop()
        else:
            self._start()

    def _start(self):
        source = self._dev_by_id(self._sources, self.cbo_source.currentData())
        output = self._dev_by_id(self._outputs, self.cbo_output.currentData())
        if source is None or output is None:
            self._set_status(t("st.pick_device"))
            return
        # Capturing the same endpoint you play to is a feedback loop. Compare on
        # the base device name (loopback endpoints are named "<device> [Loopback]").
        def _base(n):
            return n.split(" [Loopback]")[0].strip().lower()
        if _base(source.name) == _base(output.name):
            self._set_status(t("st.same_device"))
            return
        if (self.cbo_backend.currentData() == "orchestra"
                and not OrchestraBackend(in_rate=48000, lazy=True).can_install()
                and not self._install_orchestra()):
            return
        # Ask the DAC what it really runs at before building the backend: the
        # whole chain has to produce audio at that rate.
        self._set_status(t("st.probe"))
        QtWidgets.QApplication.processEvents()
        try:
            self._run_rate = probe_output_rate(
                output, self.cfg.out_rate, self.cfg.channels,
                self.chk_excl.isChecked())
        except Exception as e:
            self._set_status(t("st.failed", err=e))
            return
        backend = self._build_backend(source)
        if not backend.is_available():
            self._set_status(backend.unavailable_reason)
            return
        lat, prefill, proc_block = BUFFER_PROFILES.get(
            self.cbo_buffer.currentData(), BUFFER_PROFILES["normal"])
        # A windowed AI backend emits nothing for ~one hop and then delivers a
        # whole hop at once. The buffers must outlast that gap or the output
        # ring underruns once per hop. Scale them off the model's window.
        ring_seconds = 2.0
        if backend.latency_ms > 0:
            prefill = max(prefill, int(backend.latency_ms * 1.75))
            lat = max(lat, 0.30)
            # hop = 0.75 * window; the ring must hold the prefill plus a couple
            # of bursts, otherwise a big window overflows it and drops audio.
            lat_s = backend.latency_ms / 1000.0
            ring_seconds = prefill / 1000.0 + 1.5 * lat_s + 1.0
        self.engine.set_bypass(self.btn_bypass.isChecked())
        try:
            self.engine.start(source, output, backend,
                              out_rate=self._run_rate,
                              exclusive=self.chk_excl.isChecked(),
                              channels=self.cfg.channels,
                              proc_block=proc_block,
                              out_latency=lat, prefill_ms=prefill,
                              ring_seconds=ring_seconds)
        except Exception as e:
            self._set_status(t("st.failed", err=e))
            return
        self.engine.stats.extra["backend_latency_ms"] = backend.latency_ms
        self.btn_toggle.setText(t("btn.stop"))
        self._set_run_state(True, self.btn_bypass.isChecked())
        self._save_cfg()
        notify("AudioEnhancer", t("notify.started"))

    def _install_orchestra(self) -> bool:
        """Licence notice, then the download the user agreed to."""
        try:
            import torch
            has_gpu = torch.cuda.is_available()
        except ImportError:
            has_gpu = False
        if not has_gpu:
            self._set_status(t("orc.no_gpu"))
            return False
        size = round(orchestra_install.TOTAL_BYTES / 1e6)
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(OrchestraBackend.name)
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(t("orc.notice", mb=size, url=orchestra_install.LICENSE_URL))
        yes = box.addButton(t("orc.accept"), QtWidgets.QMessageBox.AcceptRole)
        no = box.addButton(t("orc.cancel"), QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(no)
        box.setEscapeButton(no)
        box.exec_()
        if box.clickedButton() is not yes:
            self._set_status(t("orc.declined"))
            return False

        dlg = QtWidgets.QProgressDialog(t("orc.downloading"), t("orc.cancel"),
                                        0, 1000, self)
        dlg.setWindowTitle(OrchestraBackend.name)
        dlg.setWindowModality(QtCore.Qt.ApplicationModal)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumDuration(0)
        state = {"permille": 0, "error": None}

        def work():
            try:
                orchestra_install.install(
                    progress=lambda d, n: state.update(permille=d * 1000 // n),
                    cancelled=dlg_cancelled.is_set)
            except Exception as e:  # noqa: BLE001
                state["error"] = e

        dlg_cancelled = threading.Event()
        dlg.canceled.connect(dlg_cancelled.set)
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        while worker.is_alive():
            if not dlg_cancelled.is_set():
                dlg.setValue(state["permille"])
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
            worker.join(0.03)
        dlg.close()
        self._populate_backends()
        if state["error"] is not None:
            cancelled = isinstance(state["error"], orchestra_install.Cancelled)
            self._set_status(t("orc.declined") if cancelled
                             else t("orc.failed", err=state["error"]))
            return False
        return True

    def _stop(self):
        self.engine.stop()
        self.btn_toggle.setText(t("btn.start"))
        self._set_run_state(False)

    def _style_bypass(self, on: bool):
        self.btn_bypass.setStyleSheet(
            "QPushButton{background:#a8620f;color:#fff;font-weight:bold;"
            "border-radius:4px;}" if on else "")
        self.btn_bypass.setText(t("btn.bypass.on") if on else t("btn.bypass.off"))

    def _on_bypass(self, on: bool):
        self._style_bypass(on)
        self._set_run_state(self.engine.is_running(), on)
        self.engine.set_bypass(on)

    def _on_preset_changed(self, _name):
        if self.engine.is_running():
            source = self._dev_by_id(self._sources, self.cbo_source.currentData())
            if source:
                self.engine.set_backend(self._build_backend(source))
        self._save_cfg()

    def _on_backend_changed(self, _i):
        if self.engine.is_running():
            self._stop()  # backend switch = clean restart
        self._update_preset_enabled()
        self._save_cfg()

    def _on_ai_shaping_changed(self, *_a):
        """Mode / cutoff / gain are wrapper-side: apply live, no model reload."""
        mode, cutoff = AI_MODES.get(self.cbo_ai_mode.currentData() or "top15",
                                    AI_MODES["top15"])
        be = getattr(self.engine, "_backend", None)
        be = getattr(be, "inner", be)        # unwrap the De-limiter stage
        if self.engine.is_running() and isinstance(be, AIBackend):
            be.set_shaping(mode=mode, hf_cutoff=cutoff,
                           hf_gain=self.spin_ai_gain.value(),
                           brightness=self.cbo_ai_bright.currentData() or "half")
        elif self.engine.is_running() and isinstance(be, ApolloBackend):
            be.set_shaping(blend=min(1.0, self.spin_ai_gain.value()))
        self._update_bright_enabled()
        self._save_cfg()

    def _update_bright_enabled(self):
        self.cbo_ai_bright.setEnabled(
            self.cbo_backend.currentData() == "ai"
            and self.cbo_ai_mode.currentData() == "full")

    def _on_ai_setting_changed(self, *_a):
        # Quality changes the model window/steps -> needs a reload+restart.
        # Model window/steps (FlashSR) or Apollo model/profile -> reload+restart.
        if self.engine.is_running() and self.cbo_backend.currentData() in ("ai", "apollo", "orchestra"):
            self._set_status(t("st.applying_ai"))
            QtWidgets.QApplication.processEvents()
            self._stop()
            self._start()
        self._save_cfg()

    def _on_delim_changed(self, *_a):
        # The stage wraps the backend, so switching it means a clean restart.
        if self.engine.is_running():
            self._set_status(t("st.applying_delim"))
            QtWidgets.QApplication.processEvents()
            self._stop()
            self._start()
        self._save_cfg()

    def _update_preset_enabled(self):
        """Presets only affect the DSP chain; the AI backend ignores them."""
        which = self.cbo_backend.currentData()
        is_ai = which == "ai"
        is_ap = which == "apollo"
        self.cbo_ai_quality.setEnabled(is_ai)
        self.cbo_ai_mode.setEnabled(is_ai)
        self._update_bright_enabled()
        # Show only what the chosen engine uses.
        for combo, show in ((self.cbo_ai_quality, is_ai), (self.cbo_ai_mode, is_ai),
                            (self.cbo_ai_bright, is_ai), (self.cbo_apollo, is_ap),
                            (self.cbo_apollo_model, is_ap)):
            combo.setVisible(show)
            self._labels[combo].setVisible(show)
        self.card_ai.setVisible(is_ai or is_ap)
        self.chk_forward.setVisible(which == "orchestra")
        self.card_stems.setVisible(which == "orchestra")
        self.cbo_apollo.setEnabled(is_ap)
        self.cbo_apollo_model.setEnabled(is_ap)
        is_mix = is_ap or which == "orchestra"      # AI effect = dry/wet
        self.spin_ai_gain.setEnabled(is_ai or is_mix)
        self.spin_ai_gain.setToolTip(
            t("tip.gain_apollo") if is_mix else t("tip.gain_topband"))
        self.chk_polish.setEnabled(is_ai or is_mix)
        self.cbo_preset.setEnabled(not (is_ai or is_mix))
        self.cbo_preset.setToolTip(
            t("tip.preset_dsp_only") if is_ai else "")

    def _on_buffer_changed(self, _i):
        # Buffer size and output rate only change on (re)start.
        self.cfg.out_rate = self.cbo_rate.currentData() or 96000
        if self.engine.is_running():
            if self.cbo_backend.currentData() == "ai":
                # Explain the freeze *before* the blocking model reload.
                self._set_status(t("st.restart_buffer"))
                QtWidgets.QApplication.processEvents()
            self._stop()
            self._start()
        self._save_cfg()

    # ------------------------------------------------------------------ #
    def _tick_spectrum(self):
        if self.engine.is_running() and self.isVisible() and not self.isMinimized():
            self.spectrum.set_data(*self.engine.spectrum())

    def _tick(self):
        s = self.engine.stats
        self.meter_in.set_level(s.input_peak)
        self.meter_out.set_level(s.output_peak)
        if self.engine.is_running():
            rate_ok = s.out_rate_actual == s.out_rate_req
            rate = f"{s.out_rate_actual} Hz" + ("" if rate_ok else " " + t("st.rate_req", req=s.out_rate_req))
            mode = ("ASIO" if s.extra.get("api") == "ASIO"
                    else "exclusive" if s.exclusive else "shared")
            lat = s.extra.get("out_latency_s")
            lat_txt = f" / out {int(lat * 1000)} ms" if lat else ""
            blat = s.extra.get("backend_latency_ms") or 0.0
            if blat:
                lat_txt += f" / AI {int(blat)} ms"
            head = (t("st.bypass_head") if self.btn_bypass.isChecked()
                    else t("st.running"))
            txt = (f"{head}{s.in_rate} Hz -> {rate} / {mode}{lat_txt}\n"
                   f"{s.source_name}  ->  [{s.backend_name}]  ->  {s.output_name}\n"
                   f"{t('st.dropouts', under=s.underruns, over=s.overruns, din=s.drv_in, dout=s.drv_out,
                               late=s.late, ms=s.cb_max_ms)}")
            be = getattr(self.engine, "_backend", None)
            if (DeLimiterStage is not None and isinstance(be, DeLimiterStage)
                    and be.stats["hops"]):
                d = be.stats
                txt += ("\n" + t("st.delim_line", dev=be._dev.upper(), ms=d['ms_per_hop'],
                                   gain=d['gain_mean'], match=d['match_db']))
            hz = s.extra.get("dac_hz")
            if s.out_rate_req != self.cfg.out_rate:
                rate_ok = False
                txt += "\n" + t("st.clock_locked", req=self.cfg.out_rate,
                                got=s.out_rate_req)
            elif hz and abs(hz / s.out_rate_req - 1.0) > 0.03:
                rate_ok = False
                txt += "\n" + t("st.clock_moved", hz=hz)
            if s.error:
                txt += f"\n! {s.error}"
            color = ("#ffb35c" if self.btn_bypass.isChecked()
                     else ("#7fe3c0" if rate_ok else "#ffd479"))
            self.lbl_status.setStyleSheet(self._status_style(color))
            self.lbl_status.setText(txt)
        elif s.error:
            self.lbl_status.setStyleSheet(self._status_style("#ff9b9b"))
            self.lbl_status.setText(s.error)

    def _show_update(self, version: str, page: str):
        """Non-blocking notice, so playback and the window keep working."""
        dlg = QtWidgets.QDialog(self)
        dlg.setModal(False)
        dlg.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        dlg.setWindowTitle(t("upd.title"))
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(16)
        lay.addWidget(QtWidgets.QLabel(t("upd.text", new=version, cur=__version__)))
        row = QtWidgets.QHBoxLayout()

        def open_page():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(page))

        def skip():
            self.cfg.skip_version = version
            self._save_cfg()

        for key, action in (("upd.open", open_page), ("upd.skip", skip),
                            ("upd.later", None)):
            b = QtWidgets.QPushButton(t(key))
            if action:
                b.clicked.connect(action)
            b.clicked.connect(dlg.close)
            row.addWidget(b)
        lay.addLayout(row)
        self._update_box = dlg          # keep a reference while it is open
        dlg.show()
        if self.isHidden():
            notify(t("upd.title"), t("upd.text", new=version, cur=__version__))

    def _set_status(self, msg):
        self.lbl_status.setStyleSheet(self._status_style("#ffd479"))
        self.lbl_status.setText(msg)

    def _save_cfg(self):
        if self._restoring:
            return
        self.cfg.source_id = self.cbo_source.currentData() or ""
        self.cfg.output_id = self.cbo_output.currentData() or ""
        self.cfg.preset = self.cbo_preset.currentText()
        self.cfg.out_rate = self.cbo_rate.currentData() or 96000
        self.cfg.backend = self.cbo_backend.currentData() or "dsp"
        self.cfg.exclusive = self.chk_excl.isChecked()
        self.cfg.buffer_mode = self.cbo_buffer.currentData() or "normal"
        self.cfg.ai_quality = self.cbo_ai_quality.currentData() or "standard"
        self.cfg.ai_polish = self.chk_polish.isChecked()
        self.cfg.delimiter = self.chk_delim.isChecked()
        self.cfg.stem_levels = {n: sl.value() / 2.0
                                for n, (sl, _v) in self._faders.items()}
        self.cfg.orchestra_forward = self.chk_forward.isChecked()
        self.cfg.ai_mode_key = self.cbo_ai_mode.currentData() or "top15"
        self.cfg.ai_gain = self.spin_ai_gain.value()
        self.cfg.ai_brightness = self.cbo_ai_bright.currentData() or "half"
        self.cfg.apollo_profile = self.cbo_apollo.currentData() or "balanced"
        self.cfg.apollo_variant = self.cbo_apollo_model.currentData() or "original"
        self.cfg.ai_mode, self.cfg.ai_hf_cutoff = AI_MODES.get(
            self.cfg.ai_mode_key, AI_MODES["top15"])
        self.cfg.save()

    # ------------------------------------------------------------------ #
    def _build_tray(self):
        self.tray = QtWidgets.QSystemTrayIcon(self._icons["off"], self)
        self.tray.setToolTip("AudioEnhancer")
        menu = QtWidgets.QMenu()
        self.act_toggle = menu.addAction(t("tray.toggle"))
        self.act_toggle.triggered.connect(self._toggle)
        self.act_show = menu.addAction(t("tray.show"))
        self.act_show.triggered.connect(self._show_normal)
        menu.addSeparator()
        self.act_quit = menu.addAction(t("tray.quit"))
        self.act_quit.triggered.connect(self._quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()

    def _tray_activated(self, reason):
        if reason == QtWidgets.QSystemTrayIcon.Trigger:
            self._show_normal()

    def _show_normal(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, ev):  # noqa: N802
        # Close to tray; quit only via the tray menu.
        if self._allow_close:
            self._save_cfg()
            self.engine.stop()
            ev.accept()
            return
        self._save_cfg()
        ev.ignore()
        self.hide()
        self.tray.showMessage("AudioEnhancer",
                              t("tray.running"),
                              QtWidgets.QSystemTrayIcon.Information, 2000)

    def _quit(self):
        self._allow_close = True
        self._save_cfg()
        self.engine.stop()
        QtWidgets.QApplication.instance().quit()
