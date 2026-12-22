"""Apollo streaming wrapper (music restoration, Li & Luo - Tsinghua/Tencent).

Apollo is a *music repair* model, not a bandwidth extender: it is trained on
MP3-codec-degraded music (MUSDB18-HQ + MoisesDB, random bitrates) inside a GAN
framework, and restores codec damage across the whole band. That is a different
job from FlashSR, which only invents the missing top octave.

Practical advantages over FlashSR, all measured on this machine:

    parameters      16.5 M      (vs ~3.1 GB of weights)
    VRAM            0.07 GB     (vs 4.2 GB)
    load time       0.9 s       (vs 15-30 s)
    stereo          native      (vs mono-only, needing a mid/side workaround)
    min chunk       none        (vs a hard 0.64 s floor)

Single-call throughput at 44.1 kHz stereo (RTX 3090):

    0.25 s -> 204 ms  1.23x        2.0 s -> 438 ms   4.57x
    0.50 s -> 218 ms  2.29x        4.0 s -> 765 ms   5.23x
    1.00 s -> 282 ms  3.55x        6.0 s -> 1094 ms  5.48x

Two things the wrapper must respect:

* **44.1 kHz only.** The model hard-codes its STFT framing to 44100; the
  backend resamples into and out of it.
* **Edges are wrong.** Apollo's own inference pads every chunk with real
  surrounding audio and throws that padding away, "because model output is
  wrong near the edges of its input". This wrapper does the same: it infers on
  ``pad + chunk + pad`` and keeps only the centre, then crossfades successive
  centres for a seamless stream.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time

import numpy as np

MODEL_RATE = 44100

# (chunk, pad, crossfade) in seconds -> latency ~= pad + chunk
APOLLO_PROFILES = {
    "fast":     (1.0, 0.25, 0.125),
    "balanced": (2.0, 0.50, 0.250),
    "best":     (4.0, 1.00, 0.500),
}


def default_model_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "models", "apollo")


# Weights per variant. "finetuned" is AudioEnhancer's own fine-tune
# (2026-10-21): round 1 on MUSDB18-HQ through Opus/AAC/Vorbis/MP3 at random
# bitrates, round 2 adding DSD classical recordings. Held-out LSD (lower is
# better): pop 0.826 -> 0.640, classical 1.032 -> 0.750; SI-SNR 12.2 -> 20.1 dB.
VARIANTS = {"original": "pytorch_model.bin", "finetuned": "apollo_ince_ayar.bin"}


def is_installed(model_dir: str | None = None, variant: str = "original") -> bool:
    d = model_dir or default_model_dir()
    return (os.path.isfile(os.path.join(d, VARIANTS.get(variant, VARIANTS["original"])))
            and os.path.isdir(os.path.join(d, "look2hear")))


class ApolloStreamer:
    """Continuous 44.1 kHz stereo music restoration via padded overlap-add."""

    model_rate = MODEL_RATE

    def __init__(self, model_dir: str | None = None, device: str = "cuda",
                 profile: str = "balanced", channels: int = 2,
                 variant: str = "original", pace: float = 0.0):
        self._null = open(os.devnull, "w")
        self.model_dir = model_dir or default_model_dir()
        self.variant = variant if variant in VARIANTS else "original"
        if not is_installed(self.model_dir, self.variant):
            raise FileNotFoundError(
                f"Apollo not installed under {self.model_dir}")
        self.channels = channels
        self.profile = profile if profile in APOLLO_PROFILES else "balanced"
        c, p, x = APOLLO_PROFILES[self.profile]
        self.chunk = int(MODEL_RATE * c)
        self.pad = int(MODEL_RATE * p)
        self.xfade = int(MODEL_RATE * x)
        self.hop = self.chunk - self.xfade
        self.win = self.pad + self.chunk + self.pad
        self.lookahead_ms = 1000.0 * (self.pad + self.chunk) / MODEL_RATE

        import torch
        self._torch = torch
        if self.model_dir not in sys.path:
            sys.path.insert(0, self.model_dir)

        _orig = torch.load

        def _load(*a, **k):
            k.setdefault("weights_only", False)
            return _orig(*a, **k)

        torch.load = _load
        try:
            # The model prints its band layout at construction; keep that (and
            # anything else) away from a possibly-blocking stream.
            with contextlib.redirect_stdout(self._null), \
                    contextlib.redirect_stderr(self._null):
                import look2hear.models
                self.device = torch.device(
                    device if torch.cuda.is_available() else "cpu")
                self.model = look2hear.models.BaseModel.from_pretrain(
                    os.path.join(self.model_dir, VARIANTS[self.variant]),
                    sr=MODEL_RATE, win=20, feature_dim=256, layer=6,
                ).to(self.device).eval()
        finally:
            torch.load = _orig

        torch.backends.cudnn.benchmark = True

        t = np.linspace(0.0, np.pi / 2, self.xfade, dtype=np.float32)
        self._fade_in = np.sin(t) ** 2
        self._fade_out = np.cos(t) ** 2

        # Prepend `pad` of silence so the first valid centre starts at sample 0.
        self._in = np.zeros((self.pad, channels), dtype=np.float32)
        self._acc = np.zeros((0, channels), dtype=np.float32)
        self._first = True

        # Live playback: spread each inference over this fraction of the hop.
        self.pace = float(max(0.0, min(0.8, pace)))
        self._t0 = None
        self._slice = 0
        if self.pace > 0.0:
            self._install_pacing()

        try:
            self._infer(np.zeros((self.win, channels), dtype=np.float32))
        except Exception:
            pass
        self.reset()

    # ------------------------------------------------------------------ #
    SLICES = 4                      # batch slices per sub-network

    def _install_pacing(self):
        """Replace one long GPU burst per hop by many short ones.

        The "best" profile keeps the GPU at 100 % for ~0.65 s every 3.5 s, and
        users hear crackle from the DAC in step with that. Every sub-network
        treats its batch entries independently, so running it in slices gives
        the same result; between slices the worker sleeps to follow an even
        schedule. A slow GPU simply gets no sleep, so pacing never costs
        throughput beyond the per-slice synchronisation.
        """
        torch = self._torch
        nets = [m for block in self.model.net
                for m in (block.band_net, block.seq_net)]
        self._n_slices = len(nets) * self.SLICES

        def paced(orig):
            def forward(x):
                outs = []
                for part in torch.chunk(x, self.SLICES, dim=0):
                    y = orig(part)
                    outs.append(y[0] if isinstance(y, tuple) else y)
                    is_tuple = isinstance(y, tuple)
                    self._wait_for_schedule()
                out = torch.cat(outs, dim=0)
                return (out, None) if is_tuple else out
            return forward

        for m in nets:
            m.forward = paced(m.forward)

    def _wait_for_schedule(self):
        if self._t0 is None:
            return
        if self.device.type == "cuda":
            self._torch.cuda.synchronize()
        self._slice += 1
        due = (self._t0 + self._slice / self._n_slices
               * self.pace * self.hop / MODEL_RATE)
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    def _infer(self, seg: np.ndarray) -> np.ndarray:
        """seg: [win, ch] -> [win, ch] (model works in [B, ch, T])."""
        torch = self._torch
        with contextlib.redirect_stdout(self._null), \
                contextlib.redirect_stderr(self._null), \
                torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(seg.T, dtype=np.float32))
            t = t.unsqueeze(0).to(self.device)
            out = self.model(t)
            return out[0].float().cpu().numpy().T

    def infer(self, x: np.ndarray) -> np.ndarray:
        """Feed [n, ch] @44.1 kHz; return finalised [m, ch] (m may be 0)."""
        if x.size:
            self._in = np.concatenate(
                (self._in, np.asarray(x, dtype=np.float32)), axis=0)
        emitted = []
        while self._in.shape[0] >= self.win:
            seg = self._in[:self.win]
            if self.pace > 0.0:
                self._t0, self._slice = time.perf_counter(), 0
            out = self._infer(seg)
            self._t0 = None
            centre = out[self.pad:self.pad + self.chunk]      # valid region

            w = np.ones((self.chunk, 1), dtype=np.float32)
            if not self._first:
                w[:self.xfade, 0] = self._fade_in
            w[self.chunk - self.xfade:, 0] = self._fade_out

            if self._acc.shape[0] < self.chunk:
                self._acc = np.pad(
                    self._acc,
                    ((0, self.chunk - self._acc.shape[0]), (0, 0)))
            self._acc[:self.chunk] += centre * w

            emitted.append(self._acc[:self.hop].copy())
            self._acc = self._acc[self.hop:]
            self._in = self._in[self.hop:]
            self._first = False

        if not emitted:
            return np.zeros((0, self.channels), dtype=np.float32)
        return np.concatenate(emitted, axis=0).astype(np.float32)

    def reset(self):
        self._in = np.zeros((self.pad, self.channels), dtype=np.float32)
        self._acc = np.zeros((0, self.channels), dtype=np.float32)
        self._first = True

    def close(self):
        self.model = None
        try:
            self._null.close()
        except Exception:
            pass
