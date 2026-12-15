"""AudioEnhancer launcher (console-free).

Double-clicking a .pyw runs under pythonw (no console). If this is ever started
with python.exe (e.g. from a terminal or a .py association), relaunch under
pythonw so no black console window appears, per the Windows-desktop recipe.
"""

import os
import subprocess
import sys

if sys.platform == "win32":
    _exe = sys.executable.lower()
    if _exe.endswith("python.exe"):
        _pyw = _exe.replace("python.exe", "pythonw.exe")
        if os.path.isfile(_pyw):
            subprocess.Popen([_pyw, os.path.abspath(__file__)] + sys.argv[1:],
                             creationflags=0x08000000)  # CREATE_NO_WINDOW
            sys.exit(0)

    # Under pythonw there may be no usable console, and when the app is
    # launched from a terminal its stdout/stderr can be a pipe nobody drains -
    # a library that prints a lot (the AI model's progress bars) would then
    # block forever on write and hang the audio thread. Point both at devnull.
    _null = open(os.devnull, "w")
    if sys.stdout is None or not sys.stdout.isatty():
        sys.stdout = _null
    if sys.stderr is None or not sys.stderr.isatty():
        sys.stderr = _null

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audioenhancer.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
