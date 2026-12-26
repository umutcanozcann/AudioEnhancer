"""Spread a long GPU inference over time, without touching the network.

A long burst at 100 % GPU makes the DAC crackle in step with it. One timed run
records when each leaf module finishes. Later runs wait for the GPU about every
SLICE_S of work and sleep to follow an even schedule. A GPU that is late simply
gets no sleep, so pacing never costs throughput beyond the synchronisation.
"""

from __future__ import annotations

import time


class LeafPacer:
    # Target GPU burst between two pauses. Every pause waits for the GPU and
    # costs ~2 ms of it: at 12 ms a window of 3.5 s of work took 4.2 s.
    SLICE_S = 0.040

    def __init__(self, torch, *models):
        self._sync = torch.cuda.synchronize
        self._t0 = None             # start of the current run, None = off
        self._span = 0.0            # seconds to spread it over
        self._calls = 0             # leaf-module calls since _t0
        self._profile = None
        self._marks = {}            # call index -> share of the work done
        self.work_s = 0.0           # duration of one unpaced run
        for model in models:
            for m in model.modules():
                if next(m.children(), None) is None:
                    m.register_forward_hook(self._after_leaf)

    def measure(self, fn) -> None:
        """Time ``fn`` (one full inference); the second run has warm caches."""
        for _ in range(2):
            self._profile, self._t0 = [], time.perf_counter()
            try:
                fn()
                self._sync()
                total = time.perf_counter() - self._t0
            finally:
                profile, self._profile, self._t0 = self._profile, None, None
        self.work_s, last, self._marks = total, 0.0, {}
        for i, t in enumerate(profile, 1):
            if t - last >= self.SLICE_S:
                self._marks[i] = t / total
                last = t

    def run(self, fn, span_s: float):
        self._t0, self._span, self._calls = time.perf_counter(), span_s, 0
        try:
            return fn()
        finally:
            self._t0 = None

    def _after_leaf(self, *_a):
        if self._t0 is None:
            return
        if self._profile is not None:
            self._sync()
            self._profile.append(time.perf_counter() - self._t0)
            return
        self._calls += 1
        share = self._marks.get(self._calls)
        if share is None:
            return
        self._sync()
        delay = self._t0 + share * self._span - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
