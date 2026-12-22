"""Start-up check for a newer release on GitHub or on hopetech.tr.

Two plain GET requests, in a background thread; nothing about the user or the
PC is sent. Any failure (offline, blocked, malformed reply) is silent: the check
must never get in the way of the audio app. Only the version number is taken
from the replies. The pages offered to the user are the constants below, so a
tampered reply cannot send anyone to another address.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.request

GITHUB_API = "https://api.github.com/repos/umutcanozcann/AudioEnhancer/releases/latest"
GITHUB_PAGE = "https://github.com/umutcanozcann/AudioEnhancer/releases/latest"
SITE_FEED = "https://hopetech.tr/software/audio-enhancer/version.json"
SITE_PAGE = "https://hopetech.tr/software/audio-enhancer/"

# (feed, json key, page shown to the user)
SOURCES = ((GITHUB_API, "tag_name", GITHUB_PAGE), (SITE_FEED, "version", SITE_PAGE))


def parse(version) -> tuple | None:
    """'v1.2.0' -> (1, 2, 0). None for anything else, pre-releases included."""
    m = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?", str(version).strip())
    return tuple(int(x or 0) for x in m.groups()) if m else None


def _fetch(url: str, key: str, timeout: float) -> tuple | None:
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "AudioEnhancer", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return parse(json.loads(r.read(1_000_000).decode("utf-8-sig"))[key])
    except Exception:
        return None


def find_update(current: str, skip: str = "", timeout: float = 6.0):
    """Return (version, page) of the newest release above ``current``, or None.

    Either source alone is enough. On a tie GitHub wins, being listed first.
    """
    best = None
    for url, key, page in SOURCES:
        v = _fetch(url, key, timeout)
        if v and (best is None or v > best[0]):
            best = (v, page)
    if best is None or best[0] <= (parse(current) or (0, 0, 0)):
        return None
    if best[0] == parse(skip):
        return None
    return ".".join(map(str, best[0])), best[1]


def check_async(current: str, skip: str, callback) -> None:
    """Run ``find_update`` in a daemon thread; ``callback(version, page)`` is
    called from that thread, only when there is an update."""
    def run():
        found = find_update(current, skip)
        if found:
            callback(*found)
    threading.Thread(target=run, daemon=True, name="update-check").start()
