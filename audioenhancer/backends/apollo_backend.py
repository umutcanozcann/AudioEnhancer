"""Apollo music-restoration backend.

    input @ in_rate (stereo)
      -> soxr resample to 44.1 kHz (the model's rate)
      -> Apollo restoration (native stereo, padded overlap-add streaming)
      -> blend with the untouched original (dry/wet)
      -> soxr resample to 96 kHz -> optional DSP polish -> safety limiter

Unlike the FlashSR backend, there is no "top band only" trick here. FlashSR
invents the octave a codec removed, so taking only its top band and leaving the
original alone is the safe choice. Apollo is a *repair* model trained on
codec-damaged music: its output is meant to replace the signal, so the default
is to use it in full, with a dry/wet blend if you want to pull back.

Apollo is natively stereo, so the mid/side workaround the mono FlashSR needed
is unnecessary - the stereo image comes straight from the model.
"""

from __future__ import annotations

import numpy as np

from ..dsp import biquad
from ..dsp.biquad import SOSFilter
from ..dsp.limiter import Limiter
from ..dsp.resample import StreamingResampler
from ..dsp.stereo import StereoImager
from .apollo_model import (APOLLO_PROFILES, MODEL_RATE, VARIANTS, default_model_dir,
                           is_installed)
from .base import EnhancerBackend


class ApolloBackend(EnhancerBackend):
    name = "AI Music Restore (Apollo)"

    def __init__(self, in_rate: int, out_rate: int = 96000, channels: int = 2,
                 model_dir: str | None = None, device: str = "cuda",
                 profile: str = "balanced", blend: float = 1.0,
                 variant: str = "original",
                 polish: bool = True, lazy: bool = False, pace: float = 0.0):
        self.out_rate = out_rate
        self.in_rate = in_rate
        self.channels = channels
        self.blend = float(blend)
        self.pace = pace            # see ApolloStreamer: spreads the GPU load
        self.profile = profile if profile in APOLLO_PROFILES else "balanced"
        self.variant = variant if variant in VARIANTS else "original"
        if self.variant == "finetuned":
            self.name = "AI Music Restore (Apollo · ince ayarlı)"
        self.model_dir = model_dir or default_model_dir()
        self._reason = ""
        self._model = None

        self._pre = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post = StreamingResampler(MODEL_RATE, out_rate, channels)
        self._pre_ref = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post_dry = StreamingResampler(MODEL_RATE, out_rate, channels)
        self._lim = Limiter(ceiling_db=-0.3, threshold_db=-3.0)
        self._dry = np.zeros((0, channels), dtype=np.float32)   # model input
        self._ref = np.zeros((0, channels), dtype=np.float32)   # true original

        self.polish = bool(polish)
        if self.polish:
            self._polish_eq = SOSFilter(np.vstack([
                biquad.low_shelf(out_rate, 90.0, 1.0, 0.707),
                biquad.high_shelf(out_rate, 12000.0, 2.0, 0.707),
            ]), channels)
            self._imager = StereoImager(out_rate, 1.12, 150.0)
        else:
            self._polish_eq = None
            self._imager = None

        if not is_installed(self.model_dir, self.variant):
            self._reason = (
                "Apollo not installed. Expected pytorch_model.bin and look2hear/ "
                f"under {self.model_dir}. See docs/AI_BACKEND.md.")
            return
        if lazy:
            return
        self._load(device)

    def _load(self, device: str = "cuda"):
        try:
            from .apollo_model import ApolloStreamer
            self._model = ApolloStreamer(self.model_dir, device=device,
                                         profile=self.profile,
                                         channels=self.channels,
                                         variant=self.variant,
                                         pace=self.pace)
            self._reason = ""
        except Exception as e:
            self._model = None
            self._reason = f"Apollo load failed: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ #
    def is_available(self) -> bool:
        return self._model is not None

    def can_install(self) -> bool:
        return is_installed(self.model_dir)

    @property
    def unavailable_reason(self) -> str:
        return self._reason

    def set_in_rate(self, rate: int) -> bool:
        """The source now delivers at ``rate`` (the virtual sound card follows
        the player). Only the input converters are rebuilt."""
        self.in_rate = int(rate)
        model_rate = self._pre.out_rate         # a subclass may use another one
        self._pre = StreamingResampler(self.in_rate, model_rate, self.channels)
        self._pre_ref = StreamingResampler(self.in_rate, model_rate, self.channels)
        return True

    @property
    def latency_ms(self) -> float:
        return self._model.lookahead_ms if self._model else 0.0

    def set_shaping(self, blend: float | None = None, **_kw) -> None:
        """Dry/wet is wrapper-side, so it applies live with no model reload."""
        if blend is not None:
            self.blend = float(max(0.0, min(1.0, blend)))

    # ------------------------------------------------------------------ #
    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        empty = (np.zeros((0, self.channels), dtype=np.float32),) * 2
        if self._model is None or block.shape[0] == 0:
            return empty

        x = self._pre.process(block)                    # -> model rate
        o = x if ref is None else self._pre_ref.process(ref)
        if x.shape[0] == 0:
            return empty

        self._dry = np.concatenate((self._dry, x), axis=0)
        self._ref = np.concatenate((self._ref, o), axis=0)
        wet = self._model.infer(x)
        n = wet.shape[0]
        if n == 0:
            return empty

        dry = self._dry[:n]
        self._dry = self._dry[n:]
        orig = self._post_dry.process(self._ref[:n])
        self._ref = self._ref[n:]

        if self.blend >= 1.0:
            out = wet
        else:
            out = (1.0 - self.blend) * dry + self.blend * wet

        out = self._post.process(np.ascontiguousarray(out, dtype=np.float32))
        if out.shape[0] == 0:
            return empty
        if self._polish_eq is not None:
            out = self._polish_eq.process(out)
            out = self._imager.process(out)
        return self._lim.process(out), self._lim.process(orig)

    def close(self) -> None:
        try:
            if self._model is not None:
                self._model.close()
        except Exception:
            pass
        self._model = None
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
