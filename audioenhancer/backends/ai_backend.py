"""AI super-resolution backend, powered by FlashSR (one-step, LAION/KAIST).

Signal flow per block:

    input @ in_rate (stereo)
      -> soxr resample to 48 kHz (the model's rate)
      -> mid/side split
      -> FlashSR on MID only (overlap-add streaming)
      -> high-pass the model output and add ONLY that top band back onto the
         untouched original mid
      -> recombine L/R with the original side
      -> soxr resample to 96 kHz -> safety limiter

Two deliberate design choices:

* **Mid only.** These models are mono. Running L and R through independently
  would double the cost *and* invent different high frequencies per channel,
  smearing the stereo image. Processing the mid keeps the image coherent; the
  side channel passes through unchanged, so the original stereo field below the
  codec cutoff is preserved exactly.
* **Top band only.** FlashSR is generative and rewrites the whole band. Adding
  only its content above ``hf_cutoff`` onto the original means the audible band
  you already have is never altered - the model only fills in what the codec
  removed (where the original has essentially no energy anyway).

The original mid/side are buffered and consumed in lockstep with the streamer's
output, so everything stays sample-aligned despite the model's latency.
"""

from __future__ import annotations

import numpy as np

from ..dsp import biquad
from ..dsp.biquad import SOSFilter, highpass
from ..dsp.limiter import Limiter
from ..dsp.resample import StreamingResampler
from ..dsp.stereo import StereoImager
from ..dsp.tone import DELAY as TONE_DELAY
from ..dsp.tone import BrightnessFilter
from .base import EnhancerBackend
from .flashsr_model import MIN_WINDOW, MODEL_RATE, default_model_dir, is_installed

# Quality presets: (window, num_steps). Measured RTF / latency on an RTX 3090:
#   standard: 0.64 s window, 1 step  -> 2.33x real-time, 640 ms  (safest)
#   high    : 0.64 s window, 2 steps -> 1.61x real-time, 640 ms  (more top end)
#   max     : 1.28 s window, 2 steps -> 2.24x real-time, 1280 ms (most context)
# 4 steps measured 1.04x real-time - too tight for glitch-free playback.
# Latency-tolerant tiers use the model's NATIVE 5.12 s training window, where
# it behaves as designed and there is huge throughput headroom (measured on a
# 3090 over 20 s of music): 1 step 5.77x, 4 steps 4.51x, 8 steps 3.02x.
NATIVE_WINDOW = 245760      # 5.12 s - FlashSR's training window
AI_QUALITY = {
    "standard": (MIN_WINDOW, 1),          # 0.64 s, 2.33x - lowest latency
    "high":     (MIN_WINDOW, 2),          # 0.64 s, 1.61x
    "max":      (MIN_WINDOW * 2, 2),      # 1.28 s, 2.24x
    "native":   (NATIVE_WINDOW, 1),       # 5.12 s, 5.77x - native window
    "native4":  (NATIVE_WINDOW, 4),       # 5.12 s, 4.51x
    "native8":  (NATIVE_WINDOW, 8),       # 5.12 s, 3.02x - most compute
}


class AIBackend(EnhancerBackend):
    name = "AI Super-Resolution (FlashSR)"

    def __init__(self, in_rate: int, out_rate: int = 96000, channels: int = 2,
                 model_dir: str | None = None, device: str = "cuda",
                 quality: str = "standard", hf_cutoff: float = 15000.0,
                 hf_gain: float = 1.0, mode: str = "topband",
                 polish: bool = True, lazy: bool = False,
                 brightness: str = "half", pace: float = 0.0):
        self.out_rate = out_rate
        self.in_rate = in_rate
        self.channels = channels
        self.hf_gain = float(hf_gain)
        self.mode = mode if mode in ("topband", "full") else "topband"
        self.hf_cutoff = float(hf_cutoff)
        self._lvl = None          # smoothed level-match gain for "full" mode
        # Treble correction of the whole-model mode; "topband" is not touched.
        self._tone = BrightnessFilter(
            brightness if self.mode == "full" else "full")
        self.brightness = brightness
        self.pace = float(pace)
        self.quality = quality if quality in AI_QUALITY else "standard"
        self._window, self._num_steps = AI_QUALITY[self.quality]
        self.model_dir = model_dir or default_model_dir()
        self._reason = ""
        self._model = None

        self._pre = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post = StreamingResampler(MODEL_RATE, out_rate, channels)
        self._pre_ref = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post_dry = StreamingResampler(MODEL_RATE, out_rate, channels)
        # Steep-ish high-pass so we only take the reconstructed top octave.
        self._hp = self._make_hp(self.hf_cutoff)
        self._lim = Limiter(ceiling_db=-0.3, threshold_db=-3.0)
        # Optional DSP polish on top of the AI reconstruction: the same gentle
        # "air" + "warmth" shelves and stereo widening as the Hi-Fi DSP preset.
        # The model restores the missing band; this shapes the result.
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
        # The tone filter is TONE_DELAY late, so the originals are held back too.
        self._mid_buf = np.zeros(TONE_DELAY, dtype=np.float32)
        self._side_buf = np.zeros(TONE_DELAY, dtype=np.float32)
        self._ref = np.zeros((TONE_DELAY, channels), dtype=np.float32)

        if not is_installed(self.model_dir):
            self._reason = (
                "FlashSR model not installed. Expected weights in "
                f"{self.model_dir}\\weights (student_ldm.pth, sr_vocoder.pth, "
                "vae.pth). See docs/AI_BACKEND.md.")
            return
        if lazy:
            return
        self._load(device)

    def _load(self, device: str = "cuda"):
        """Load the model. A genuine failure surfaces the real error rather
        than being indistinguishable from 'not installed'."""
        try:
            from .flashsr_model import FlashSRStreamer
            self._model = FlashSRStreamer(self.model_dir, device=device,
                                          window=self._window,
                                          num_steps=self._num_steps,
                                          pace=self.pace)
            self._reason = ""
        except Exception as e:
            self._model = None
            self._reason = f"FlashSR load failed: {type(e).__name__}: {e}"

    @staticmethod
    def _make_hp(cutoff: float) -> SOSFilter:
        return SOSFilter(np.vstack([highpass(MODEL_RATE, cutoff, 0.707)] * 3),
                         channels=1)

    def set_shaping(self, mode: str | None = None,
                    hf_cutoff: float | None = None,
                    hf_gain: float | None = None,
                    brightness: str | None = None) -> None:
        """Change how much of the model's output is used. These are wrapper-side
        settings, so they apply live - no model reload."""
        if hf_gain is not None:
            self.hf_gain = float(hf_gain)
        if mode is not None and mode in ("topband", "full"):
            if mode != self.mode:
                self._lvl = None
            self.mode = mode
        if brightness is not None:
            self.brightness = brightness
        self._tone.set_mode(self.brightness if self.mode == "full" else "full")
        if hf_cutoff is not None and abs(hf_cutoff - self.hf_cutoff) > 1.0:
            self.hf_cutoff = float(hf_cutoff)
            self._hp = self._make_hp(self.hf_cutoff)

    # ------------------------------------------------------------------ #
    def is_available(self) -> bool:
        return self._model is not None

    def can_install(self) -> bool:
        """Weights are present even if not loaded yet (for the UI)."""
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

    # ------------------------------------------------------------------ #
    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        empty = (np.zeros((0, self.channels), dtype=np.float32),) * 2
        if self._model is None or block.shape[0] == 0:
            return empty

        x = self._pre.process(block)                 # -> 48 kHz
        o = x if ref is None else self._pre_ref.process(ref)
        if x.shape[0] == 0:
            return empty

        if x.shape[1] >= 2:
            mid = 0.5 * (x[:, 0] + x[:, 1])
            side = 0.5 * (x[:, 0] - x[:, 1])
        else:
            mid = x[:, 0]
            side = np.zeros_like(mid)

        self._mid_buf = np.concatenate((self._mid_buf, mid))
        self._side_buf = np.concatenate((self._side_buf, side))
        self._ref = np.concatenate((self._ref, o))

        enhanced = self._model.infer(mid)             # 0 or more samples
        n = enhanced.shape[0]
        if n == 0:
            return empty
        enhanced = self._tone.process(enhanced)

        orig_mid = self._mid_buf[:n]
        orig_side = self._side_buf[:n]
        self._mid_buf = self._mid_buf[n:]
        self._side_buf = self._side_buf[n:]
        orig = self._post_dry.process(self._ref[:n])
        self._ref = self._ref[n:]

        if self.mode == "full":
            # Use the model's whole reconstruction, not just its top band.
            # It is generative, so its absolute level drifts from the source;
            # level-match to the original mid (smoothed, to avoid pumping)
            # before blending, otherwise the limiter would do the matching.
            r_o = float(np.sqrt(np.mean(orig_mid ** 2)) + 1e-9)
            r_e = float(np.sqrt(np.mean(enhanced ** 2)) + 1e-9)
            g = r_o / r_e
            self._lvl = g if self._lvl is None else 0.85 * self._lvl + 0.15 * g
            blend = min(max(self.hf_gain, 0.0), 1.0)
            out_mid = (1.0 - blend) * orig_mid + blend * (enhanced * self._lvl)
        else:
            # Keep only the reconstructed top band and add it to the original.
            hf = self._hp.process(enhanced[:, None].astype(np.float32))[:, 0]
            out_mid = orig_mid + self.hf_gain * hf

        out = np.empty((n, self.channels), dtype=np.float32)
        if self.channels >= 2:
            out[:, 0] = out_mid + orig_side
            out[:, 1] = out_mid - orig_side
            if self.channels > 2:
                out[:, 2:] = 0.0
        else:
            out[:, 0] = out_mid

        out = self._post.process(out)                 # -> 96 kHz
        if out.shape[0] == 0:
            return empty
        if self._polish_eq is not None:
            out = self._polish_eq.process(out)
            out = self._imager.process(out)
        return self._lim.process(out), self._lim.process(orig)

    def close(self) -> None:
        """Release the model AND hand the VRAM back.

        Dropping the reference frees it inside PyTorch, but the memory stays in
        PyTorch's caching allocator - nvidia-smi still shows ~4 GB held by this
        process, so nothing else on the machine can use it. empty_cache()
        actually returns it to the driver.
        """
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
