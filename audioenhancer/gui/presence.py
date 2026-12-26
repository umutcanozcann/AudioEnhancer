"""Which instruments are on show: those heard in the last minute of music."""

from __future__ import annotations

GONE_S = 60.0           # seconds of music without the instrument
DIM_S = 2.0
CONTENT = 1e-3          # -60 dBFS: below this there is nothing to hear


class Presence:
    """An instrument appears when it is heard, counts as quiet after DIM_S and
    is gone after GONE_S seconds of music without it. A pause of the music
    removes nothing, and a soloed instrument stays: it is the reason why the
    others are silent."""

    def __init__(self, stay=()):
        self.stay = set(stay)
        self.quiet = {}             # name -> seconds of music since it was heard
        self._last = None

    def add(self, name):
        self.quiet.setdefault(name, DIM_S)

    def update(self, heard: dict, now: float, solo=()) -> list:
        """heard: {name: level}. Returns the names that are gone since."""
        step = 0.0 if self._last is None else min(1.0, now - self._last)
        self._last = now
        music = any(v > CONTENT for v in heard.values())
        for name, v in heard.items():
            if v > CONTENT:
                self.quiet[name] = 0.0
        gone = []
        for name in list(self.quiet):
            if music and heard.get(name, 0.0) <= CONTENT:
                self.quiet[name] += step
            if self.quiet[name] >= GONE_S and name not in self.stay and name not in solo:
                del self.quiet[name]
                gone.append(name)
        return gone

    def sounding(self, name) -> bool:
        return self.quiet.get(name, GONE_S) < DIM_S
