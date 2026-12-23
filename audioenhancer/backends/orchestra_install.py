"""Fetch what Orchestra mode needs, straight from the official sources.

Nothing here is bundled with or hosted by AudioEnhancer. The Demucs CODE is
MIT, the pretrained WEIGHTS are not: their author states they are "not covered
by the MIT license, and are provided only for scientific purposes"
(github.com/facebookresearch/demucs/issues/327). So the setup never downloads
them by itself; callers must show that notice and get a yes first.

Every file is pinned by SHA-256. The checkpoints are pickles, which can run
code when loaded, so an unverified file must never reach ``torch.load``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile

from .orchestra_model import SOURCES, default_model_dir

LICENSE_URL = "https://github.com/facebookresearch/demucs/issues/327"
_PYPI = "https://files.pythonhosted.org/packages/"
_META = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
# package -> (url, sha256, bytes)
WHEELS = {
    "demucs": (_PYPI + "68/93/6f338f3f5c53522406dc32cd3b8a59abde20ac80d33604aa9dc8c82450e5/"
               "demucs-4.1.0-py3-none-any.whl",
               "4916a804702033ce934a6cdfa7e38dde03f7a7a6e85f41d0120eefe9e2966758", 100567),
    "julius": (_PYPI + "86/43/efdb0bcb07c47826fa55857cec0deb743f74cd83b6ba5ec9e413505a72e6/"
               "julius-0.2.8-py3-none-any.whl",
               "6891235cbc355e629d839f87489bff8ca46e57a0e7cc35abb909c7a2aa538c25", 21819),
}
WEIGHT_BYTES = 84141271
WEIGHT_SHA = {
    "f7e0c4bc-ba3fe64a": "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066",
    "d12395a8-e57c48e6": "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6",
    "92cfc3b6-ef3bcb9c": "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2",
    "04573f0d-f3cf25b2": "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
}
TOTAL_BYTES = 4 * WEIGHT_BYTES + sum(w[2] for w in WHEELS.values())


class Cancelled(Exception):
    pass


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(1 << 20):
            h.update(buf)
    return h.hexdigest()


def _fetch(url: str, dest: str, sha: str, step) -> None:
    """Download to a temporary name; only a verified file gets the real one."""
    part = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "AudioEnhancer-Setup"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(part, "wb") as f:
            while buf := r.read(1 << 18):
                f.write(buf)
                step(len(buf))
        if _sha256(part) != sha:
            raise OSError(f"{os.path.basename(dest)}: checksum mismatch, file discarded")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


def install(model_dir: str | None = None, progress=None, cancelled=None) -> None:
    """Download and verify everything missing. ``progress(done, total)`` in bytes."""
    root = model_dir or default_model_dir()
    weights = os.path.join(root, "weights")
    os.makedirs(weights, exist_ok=True)
    done = 0

    def step(n):
        nonlocal done
        done += n
        if cancelled is not None and cancelled():
            raise Cancelled()
        if progress is not None:
            progress(done, TOTAL_BYTES)

    for name in SOURCES.values():
        dest = os.path.join(weights, name + ".th")
        if os.path.isfile(dest) and _sha256(dest) == WEIGHT_SHA[name]:
            step(WEIGHT_BYTES)
        else:
            _fetch(f"{_META}{name}.th", dest, WEIGHT_SHA[name], step)

    for pkg, (url, sha, size) in WHEELS.items():
        if (os.path.isdir(os.path.join(root, pkg))
                and os.path.isfile(os.path.join(root, f"LICENSE_{pkg}.txt"))):
            step(size)
            continue
        whl = os.path.join(root, pkg + ".whl")
        tmp = os.path.join(root, "_unpack")
        _fetch(url, whl, sha, step)
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(whl) as z:
                z.extractall(tmp)
            info = next(d for d in os.listdir(tmp) if d.endswith(".dist-info"))
            shutil.copyfile(os.path.join(tmp, info, "licenses", "LICENSE"),
                            os.path.join(root, f"LICENSE_{pkg}.txt"))
            dst = os.path.join(root, pkg)
            shutil.rmtree(dst, ignore_errors=True)
            os.replace(os.path.join(tmp, pkg), dst)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            os.remove(whl)
