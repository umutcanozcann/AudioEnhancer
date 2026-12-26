"""A small thread-safe ring buffer for float32 audio blocks.

One producer, one consumer. The audio callbacks (producer on capture, consumer
on output) only ever memcpy into/out of a pre-allocated array - no per-call
allocation - so they stay real-time friendly. A short lock guards the read/write
indices; under CPython the GIL already serialises these, and the critical
section is just a couple of index updates.
"""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity_frames: int, channels: int):
        self.capacity = int(capacity_frames)
        self.channels = channels
        self._buf = np.zeros((self.capacity, channels), dtype=np.float32)
        self._w = 0
        self._r = 0
        self._count = 0
        self._lock = threading.Lock()

    def available(self) -> int:
        with self._lock:
            return self._count

    def free(self) -> int:
        with self._lock:
            return self.capacity - self._count

    def write(self, x: np.ndarray) -> int:
        """Write frames; drops the oldest data on overflow. Returns frames written."""
        n = x.shape[0]
        if n == 0:
            return 0
        with self._lock:
            if n > self.capacity:
                x = x[-self.capacity:]
                n = self.capacity
            # advance read pointer if we would overrun (drop oldest)
            overrun = self._count + n - self.capacity
            if overrun > 0:
                self._r = (self._r + overrun) % self.capacity
                self._count -= overrun
            end = self._w + n
            if end <= self.capacity:
                self._buf[self._w:end] = x
            else:
                first = self.capacity - self._w
                self._buf[self._w:] = x[:first]
                self._buf[:end - self.capacity] = x[first:]
            self._w = end % self.capacity
            self._count += n
            return n

    def read(self, n: int, out: np.ndarray | None = None):
        """Read n frames. Returns array of shape (n, ch); zero-pads on underrun.

        Second return value is the number of *real* frames returned (< n on
        underrun), so the caller can count dropouts.
        """
        if out is None:
            out = np.zeros((n, self.channels), dtype=np.float32)
        with self._lock:
            avail = min(n, self._count)
            end = self._r + avail
            if end <= self.capacity:
                out[:avail] = self._buf[self._r:end]
            else:
                first = self.capacity - self._r
                out[:first] = self._buf[self._r:]
                out[first:avail] = self._buf[:end - self.capacity]
            self._r = end % self.capacity
            self._count -= avail
            if avail < n:
                out[avail:] = 0.0
            return out, avail

    def latest(self, n: int, ago: int = 0) -> np.ndarray:
        """Copy of ``n`` frames that ended ``ago`` frames before the newest one
        written. Consumes nothing; short when not enough was written yet."""
        with self._lock:
            ago = min(max(ago, 0), self._count)
            n = min(n, self._count - ago)
            # Two block copies: the audio callback waits for this lock.
            a = (self._w - ago - n) % self.capacity
            if a + n <= self.capacity:
                return self._buf[a:a + n].copy()
            return np.concatenate((self._buf[a:], self._buf[:a + n - self.capacity]))

    def clear(self):
        with self._lock:
            self._w = self._r = self._count = 0
            self._buf[:] = 0.0
