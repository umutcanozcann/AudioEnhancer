"""Fetch the model of the live mixer, straight from its author's release.

One file, 1.37 GB: the MVSep Mega 53 checkpoint by Roman Solovyev (ZFTurbo),
which he released under the MIT licence (confirmed for the weights in
github.com/ZFTurbo/Music-Source-Separation-Training/issues/245, where he also
says he does not hold the copyright to all of the audio it was trained on).
AudioEnhancer neither bundles nor hosts it; it is downloaded only when the
user turns the live mixer on and agrees.

The file is pinned by SHA-256 and loaded with ``weights_only=True``, so
nothing but tensors is ever read from it.
"""

from __future__ import annotations

import os

from .mega_split import CHECKPOINT, default_model_dir
from .orchestra_install import Cancelled, _fetch

INFO_URL = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21"
LICENSE_URL = "https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245"
URL = ("https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"
       "v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt")
SHA256 = "c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f"
TOTAL_BYTES = 1368919887

__all__ = ["Cancelled", "INFO_URL", "LICENSE_URL", "TOTAL_BYTES", "install"]


def install(model_dir: str | None = None, progress=None, cancelled=None) -> None:
    """Download and verify the checkpoint. ``progress(done, total)`` in bytes."""
    root = model_dir or default_model_dir()
    os.makedirs(root, exist_ok=True)
    done = 0

    def step(n):
        nonlocal done
        done += n
        if cancelled is not None and cancelled():
            raise Cancelled()
        if progress is not None:
            progress(min(done, TOTAL_BYTES), TOTAL_BYTES)

    _fetch(URL, os.path.join(root, CHECKPOINT), SHA256, step)
