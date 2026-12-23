"""Download the Orchestra mode's splitter (Demucs) into models/orchestra.

    python tools/download_orchestra.py

~337 MB from PyPI and Meta's server. FlashSR (tools/download_model.py) is
needed as well. Safe to re-run: verified files are kept.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audioenhancer.backends import orchestra_install as oi  # noqa: E402

NOTICE = f"""The Demucs code is MIT-licensed, but its pretrained weights are not.
Their author says they are "provided only for scientific purposes", and the
training data (MUSDB18-HQ) is non-commercial. Do not use them commercially.
  {oi.LICENSE_URL}
"""


def main() -> int:
    print(NOTICE)
    if input("Download them for non-commercial use? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing downloaded.")
        return 1
    last = -1

    def progress(done, total):
        nonlocal last
        pct = done * 100 // total
        if pct // 10 != last // 10:
            last = pct
            print(f"  {pct}%  ({done >> 20} / {total >> 20} MB)", flush=True)

    oi.install(progress=progress)
    print("OK - Orchestra files present and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
