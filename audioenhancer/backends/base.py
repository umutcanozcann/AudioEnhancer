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
    backlog: float = 0.0        # seconds of input that wait; set by the engine
    stems: tuple = ()           # names of the parts ``render_stems`` returns
    clear: tuple = ()           # after them: what full clarity adds to these parts

    def set_bypass(self, on: bool) -> None:
        """What ``process`` returns. Live playback does not use this: the engine
        buffers both signals of ``render`` and switches at the DAC."""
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

    def set_in_rate(self, rate: int) -> bool:
        """Switch to a new input rate while running; False if it cannot."""
        return False

    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        """Like ``process``, but returns ``(wet, dry)``: the enhanced signal and
        the original, equally long and sample-aligned, both at ``out_rate``.

        ``ref`` is the original to use for ``dry`` when ``block`` was already
        altered by a stage in front (same length). Pass it always or never.
        """
        raise NotImplementedError

    def render_stems(self, block: np.ndarray, ref: np.ndarray | None = None):
        """``(mix, dry, stems)`` for a backend that lists ``stems``: ``mix`` as
        ``wet`` but before the safety limiter, ``stems`` as two channels per
        name. The engine mixes them at the DAC, so a level change is instant."""
        raise NotImplementedError

    def process(self, block: np.ndarray) -> np.ndarray:
        wet, dry = self.render(block)
        return dry if self.bypass else wet

    def close(self) -> None:
        pass
