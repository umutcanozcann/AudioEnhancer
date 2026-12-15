"""Backend interface: a swappable audio enhancement engine.

A backend turns a block of captured audio at ``in_rate`` into a block at
``out_rate`` (96 kHz). The engine owns capture/playback and calls
``process`` from a dedicated worker thread (never the audio driver callback),
so a backend may allocate and use the GPU.

Contract (so a streaming AI model drops in mechanically):
  * ``process(block)`` : block is float32 ``[frames, channels]`` at ``in_rate``;
    returns float32 ``[frames', channels]`` at ``out_rate``. ``frames'`` need
    not equal ``frames`` (rate conversion) and may be 0 while the backend fills
    its look-ahead. Output must be continuous across successive calls (hold
    internal state between calls).
  * ``latency_ms`` : algorithmic look-ahead the backend adds, for display.
  * ``is_available()`` / ``unavailable_reason`` : lets the UI grey out a backend
    (e.g. an AI backend with no checkpoint) instead of failing at start.
"""

from __future__ import annotations

import numpy as np


class EnhancerBackend:
    name: str = "base"
    out_rate: int = 96000
    bypass: bool = False

    def set_bypass(self, on: bool) -> None:
        """A/B switch. Backends keep their wet path running while bypassed so
        the dry signal stays sample-aligned and the toggle is instant in both
        directions - otherwise the A/B would jump in time by the model's
        latency and take a whole buffer to be heard."""
        self.bypass = bool(on)

    def is_available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    @property
    def latency_ms(self) -> float:
        return 0.0

    def set_preset(self, preset) -> None:
        pass

    def process(self, block: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass
