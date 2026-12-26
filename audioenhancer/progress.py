"""Tells how far a slow start has come and when it will be over.

The code that loads calls ``step("name")``. The window that waits installs a
``Progress`` with the duration of every step in the last start of the same
kind; from these come the share done and the time left. Without them (the very
first start) only the step is known, and no time is made up.
"""

from __future__ import annotations

import time

_active = None


def step(name: str) -> None:
    """Called by the loading code, from any thread."""
    if _active is not None:
        _active.enter(name)


class Progress:
    def __init__(self, known: dict | None = None):
        self.known = {str(k): float(v) for k, v in (known or {}).items()
                      if isinstance(v, (int, float)) and v >= 0}
        self.took = {}
        self.name = None
        self._since = self._start = time.perf_counter()

    def __enter__(self):
        global _active
        _active = self
        return self

    def __exit__(self, *_a):
        global _active
        self.enter(None)
        if _active is self:
            _active = None

    def enter(self, name):
        now = time.perf_counter()
        if self.name is not None:
            self.took[self.name] = self.took.get(self.name, 0.0) + now - self._since
        self.name, self._since = name, now

    def state(self):
        """(step, share done 0..1 or None, seconds left or None)."""
        if not self.known:
            return self.name, None, None
        name, now = self.name, time.perf_counter() - self._since
        total = done = 0.0
        for k, v in self.known.items():
            total += max(v, self.took.get(k, 0.0))
            if k in self.took:
                done += max(v, self.took[k])
            elif k == name:
                done += min(now, 0.97 * v)
        for k, v in self.took.items():
            if k not in self.known:
                total, done = total + v, done + v
        if total <= 0:
            return name, None, None
        return name, min(0.99, done / total), max(0.0, total - done)
