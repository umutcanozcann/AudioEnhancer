"""De-limiter pre-stage: restores dynamics squashed by mastering limiters.

    input @ in_rate -> soxr 44.1 kHz -> De-limiter (streaming) -> soxr in_rate
          -> any inner backend (DSP / FlashSR / Apollo) -> 96 kHz

The stage wraps a backend instead of being built into one, so it works with
every backend and the existing backends stay untouched. Offline measurements
showed the order relative to Apollo makes no difference.

Streaming
---------
The model predicts a sample-wise gain from a 163840-sample (3.7 s) window. Each
hop of H samples is taken from the centre-right of that window:

    [ left context L | hop H | lookahead R ]   L = 114688, H = 32768, R = 16384

The receptive field of the convolutions is only ~0.1 s, but the network uses
global layer norm. Normalisation statistics therefore come from the whole
window, so the window is kept close to the length the model was trained and
validated on. Left context adds no latency; only H + R does (1.11 s).

Level and A/B
-------------
By design the output is quieter than the input (about -6 dB on loud masters):
the restored transients need headroom. An extra fixed -3 dB pad keeps them
below the soft-knee safety limiter that sits at the end of every backend (it
starts bending at -3 dBFS and would squash the peaks again).

Bypass (the B key) must not simply play the louder original, or the A/B would be
judged on loudness. The original handed on for bypass is therefore scaled by the
measured level difference (a slow RMS ratio between wet and dry). The two paths
then reach the ear at matched average loudness.
"""

from __future__ import annotations

import time

import numpy as np

from ..dsp.resample import StreamingResampler
from .base import EnhancerBackend
from .delimiter_model import MODEL_RATE, default_model_dir, is_installed

L_CTX, HOP, R_CTX = 114688, 32768, 16384
WIN = L_CTX + HOP + R_CTX
HEADROOM_DB = -3.0
MATCH_TAU_S = 6.0            # time constant of the A/B level match


class DeLimiterStage(EnhancerBackend):
    def __init__(self, inner: EnhancerBackend, in_rate: int, channels: int = 2,
                 device: str = "auto", model_dir: str | None = None):
        self.inner = inner
        self.in_rate = int(in_rate)
        self.channels = channels
        self.out_rate = inner.out_rate
        self.name = f"{inner.name} + De-limiter"
        self.model_dir = model_dir or default_model_dir()
        self._reason = ""
        self._model = None
        self._torch = None
        self._dev = "cpu"

        self._pre = StreamingResampler(self.in_rate, MODEL_RATE, channels)
        # Wet and original side by side, so they stay sample-aligned.
        self._post = StreamingResampler(MODEL_RATE, self.in_rate, 2 * channels)
        # Zero left context so the first hop has a full-size window.
        self._x = np.zeros((L_CTX, channels), dtype=np.float32)
        self._pos = L_CTX
        self._hr = 10.0 ** (HEADROOM_DB / 20.0)
        a = HOP / (MATCH_TAU_S * MODEL_RATE)
        self._alpha = min(1.0, a)
        self._e_in = 0.0
        self._e_out = 0.0
        self._match = self._hr * 0.5          # until measured
        self.stats = {"hops": 0, "ms_per_hop": 0.0, "match_db": 0.0, "gain_mean": 0.0}

        if not is_installed(self.model_dir):
            self._reason = f"De-limiter modeli yok: {self.model_dir} (all.pth + all.json)"
            return
        self._load(device)

    def _load(self, device: str):
        try:
            import torch
            from .delimiter_model import load_delimiter
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._dev = device
            self._model = load_delimiter(self.model_dir, device)
            self._torch = torch
            with torch.inference_mode():          # warm-up: first CUDA call is slow
                self._model(torch.zeros(1, self.channels, WIN, device=device))
            self._reason = ""
        except Exception as e:
            self._model = None
            self._reason = f"De-limiter yüklenemedi: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ #
    def is_available(self) -> bool:
        return self._model is not None and self.inner.is_available()

    @property
    def unavailable_reason(self) -> str:
        return self._reason or self.inner.unavailable_reason

    @property
    def own_latency_ms(self) -> float:
        return 1000.0 * (HOP + R_CTX) / MODEL_RATE

    @property
    def latency_ms(self) -> float:
        return self.inner.latency_ms + self.own_latency_ms

    def set_preset(self, preset) -> None:
        self.inner.set_preset(preset)

    def set_shaping(self, *a, **kw):
        if hasattr(self.inner, "set_shaping"):
            return self.inner.set_shaping(*a, **kw)

    # ------------------------------------------------------------------ #
    def _gain(self, win: np.ndarray) -> np.ndarray:
        t = self._torch
        xt = t.from_numpy(np.ascontiguousarray(win.T))[None].to(self._dev)
        with t.inference_mode():
            g, _ = self._model(xt)
        return g[0, 0].float().cpu().numpy()

    def process_44k(self, x: np.ndarray) -> np.ndarray:
        """Core: 44.1 kHz in -> 44.1 kHz out, delayed by HOP + R_CTX at most.
        Returns the wet channels followed by the level-matched original ones."""
        if x.shape[0]:
            self._x = np.concatenate((self._x, x), axis=0)
        outs = []
        while self._x.shape[0] - self._pos >= HOP + R_CTX:
            p = self._pos
            seg = self._x[p:p + HOP]
            t0 = time.perf_counter()
            g = self._gain(self._x[p - L_CTX:p - L_CTX + WIN])[L_CTX:L_CTX + HOP]
            dt = (time.perf_counter() - t0) * 1000.0
            wet = seg * (g[:, None] * self._hr)

            e_in = float(np.mean(seg * seg))
            e_out = float(np.mean(wet * wet))
            if e_in > 1e-9:                      # ignore silence for the match
                if self._e_in == 0.0:
                    self._e_in, self._e_out = e_in, e_out
                else:
                    a = self._alpha
                    self._e_in += a * (e_in - self._e_in)
                    self._e_out += a * (e_out - self._e_out)
            prev = self._match
            if self._e_in > 0.0:
                self._match = float(np.clip(np.sqrt(self._e_out / self._e_in), 0.05, 1.0))

            ramp = np.linspace(prev, self._match, HOP, dtype=np.float32)[:, None]
            outs.append(np.hstack((wet, seg * ramp)).astype(np.float32))

            s = self.stats
            s["hops"] += 1
            s["ms_per_hop"] = dt if s["hops"] == 1 else 0.9 * s["ms_per_hop"] + 0.1 * dt
            s["match_db"] = 20.0 * np.log10(self._match)
            s["gain_mean"] = float(g.mean())

            self._pos += HOP
            drop = self._pos - L_CTX
            if drop > 0:
                self._x = self._x[drop:]
                self._pos -= drop
        if not outs:
            return np.zeros((0, 2 * self.channels), dtype=np.float32)
        return np.concatenate(outs, axis=0)

    @property
    def stems(self) -> tuple:
        return self.inner.stems

    @property
    def clear(self) -> tuple:
        return self.inner.clear

    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        return self.inner.render(*self._stage(block))

    def set_in_rate(self, rate: int) -> bool:
        if not self.inner.set_in_rate(rate):
            return False
        self.in_rate = int(rate)
        self._pre = StreamingResampler(self.in_rate, MODEL_RATE, self.channels)
        self._post = StreamingResampler(MODEL_RATE, self.in_rate, 2 * self.channels)
        return True

    @property
    def slots(self) -> int:
        return getattr(self.inner, "slots", 0)

    @property
    def slot_events(self):
        return getattr(self.inner, "slot_events", ())

    def render_stems(self, block: np.ndarray, ref: np.ndarray | None = None):
        self.inner.backlog = self.backlog
        return self.inner.render_stems(*self._stage(block))

    def _stage(self, block: np.ndarray):
        """The inner backend's input and its level-matched original."""
        empty = (np.zeros((0, self.channels), dtype=np.float32),) * 2
        if self._model is None or block.shape[0] == 0:
            return empty
        x = self._pre.process(block)
        y = self.process_44k(x)
        if y.shape[0] == 0:
            return empty
        z = self._post.process(y)
        if z.shape[0] == 0:
            return empty
        c = self.channels
        return np.ascontiguousarray(z[:, :c]), np.ascontiguousarray(z[:, c:])

    def close(self) -> None:
        try:
            self.inner.close()
        except Exception:
            pass
        self._model = None
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
