"""Application bootstrap (Qt event loop)."""

from __future__ import annotations

import sys


def main() -> int:
    from PyQt5 import QtWidgets, QtCore
    from .config import Config
    from .gui import MainWindow
    from .gui import theme

    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("AudioEnhancer")
    app.setQuitOnLastWindowClosed(False)  # keep running in tray
    app.setStyleSheet(theme.QSS)

    cfg = Config.load()
    win = MainWindow(cfg)
    if not cfg.start_minimized:
        win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
