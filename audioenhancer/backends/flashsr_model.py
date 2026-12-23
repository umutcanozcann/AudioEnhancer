"""FlashSR streaming wrapper (one-step audio super-resolution, LAION/KAIST).

FlashSR is a *fixed-window* model: the U-Net accepts 48 kHz mono segments whose
length is a multiple of the mel/latent framing, with a measured minimum of
30720 samples (0.64 s) - shorter inputs break the U-Net's downsampling path.
It is therefore not naturally causal or stateful, so this wrapper turns it into
a continuous stream with overlap-add and a complementary (sin^2/cos^2)
crossfade, which is what the engine's ``StreamingSRModel`` contract requires.

Measured on an RTX 3090 (one step, `lowpass_input=False`), single call:

    window 30720 (0.64 s) -> 188 ms   3.4x real-time   <- default
    window 61440 (1.28 s) -> 234 ms   5.5x real-time
    window 122880 (2.56 s)-> 359 ms   7.1x real-time

Streaming end-to-end through this wrapper at the default window measures
**2.81x real-time** in steady state over 20 s of music.

Algorithmic latency is roughly one window plus inference, i.e. ~0.85 s at the
default - fine for music, too much for video lip-sync. The engine surfaces this.
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

# The model prints a tqdm progress bar on every inference. In a GUI app that
# is at best noise and at worst fatal: if stderr is a pipe nobody drains, the
# buffer fills and write() blocks forever, hanging the audio worker thread with
# no exception. Disable the bars and redirect any stray output to devnull.
os.environ.setdefault("TQDM_DISABLE", "1")

MODEL_RATE = 48000
MIN_WINDOW = 30720          # measured minimum the U-Net accepts (0.64 s)


def default_model_dir() -> str:
    # <project>/models/flashsr
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "models", "flashsr")


def is_installed(model_dir: str | None = None) -> bool:
    d = model_dir or default_model_dir()
    return all(os.path.isfile(os.path.join(d, "weights", w)) for w in
               ("student_ldm.pth", "sr_vocoder.pth", "vae.pth"))


@contextlib.contextmanager
def _no_random_init(torch):
    """Skip the random initialisation of new layers. All of their weights are
    overwritten by the checkpoints (strict loading); drawing them first took
    about half of the load time."""
    init = torch.nn.init
    names = ("kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
             "xavier_normal_", "uniform_", "normal_", "trunc_normal_")
    saved = {n: getattr(init, n) for n in names}
    try:
        for n in names:
            setattr(init, n, lambda tensor, *a, **k: tensor)
        yield
    finally:
        for n, f in saved.items():
            setattr(init, n, f)


class FlashSRStreamer:
    """Continuous 48 kHz mono super-resolution via overlap-add windowing."""

    model_rate = MODEL_RATE

    def __init__(self, model_dir: str | None = None, device: str = "cuda",
                 window: int = MIN_WINDOW, overlap: int | None = None,
                 num_steps: int = 1, pace: float = 0.0,
                 warmup: bool = True):
        self._null = open(os.devnull, "w")
        self.model_dir = model_dir or default_model_dir()
        if not is_installed(self.model_dir):
            raise FileNotFoundError(
                f"FlashSR weights not found under {self.model_dir}/weights")
        self.window = max(int(window), MIN_WINDOW)
        self.num_steps = max(1, int(num_steps))
        self.overlap = int(overlap if overlap is not None else self.window // 4)
        self.hop = self.window - self.overlap
        self.chunk_frames = self.hop
        self.lookahead_ms = 1000.0 * self.window / MODEL_RATE

        import torch
        self._torch = torch

        # The repo ships its own package tree; make it importable.
        if self.model_dir not in sys.path:
            sys.path.insert(0, self.model_dir)

        # torch >= 2.6 defaults torch.load(weights_only=True); these
        # checkpoints are full pickles and need the old behaviour.
        _orig = torch.load

        def _load(*a, **k):
            k.setdefault("weights_only", False)
            if not torch.cuda.is_available():
                k.setdefault("map_location", "cpu")   # saved from a GPU
            return _orig(*a, **k)

        torch.load = _load
        try:
            cwd = os.getcwd()
            os.chdir(self.model_dir)   # repo resolves some paths relatively
            try:
                with contextlib.redirect_stdout(self._null), \
                        contextlib.redirect_stderr(self._null), \
                        _no_random_init(torch):
                    from FlashSR.FlashSR import FlashSR
                    w = os.path.join(self.model_dir, "weights")
                    self.device = torch.device(
                        device if torch.cuda.is_available() else "cpu")
                    self.model = FlashSR(
                        student_ldm_ckpt_path=os.path.join(w, "student_ldm.pth"),
                        sr_vocoder_ckpt_path=os.path.join(w, "sr_vocoder.pth"),
                        autoencoder_ckpt_path=os.path.join(w, "vae.pth"),
                    ).to(self.device).eval()
            finally:
                os.chdir(cwd)
        finally:
            torch.load = _orig

        # Fixed input shape every call -> autotuned kernels pay off.
        # (fp16 is not usable here: the checkpoint mixes float32 tensors
        # internally and half() raises a dtype mismatch in the VAE/scheduler.)
        torch.backends.cudnn.benchmark = True

        # complementary crossfade ramps (sin^2 + cos^2 = 1)
        t = np.linspace(0.0, np.pi / 2, self.overlap, dtype=np.float32)
        self._fade_in = np.sin(t) ** 2
        self._fade_out = np.cos(t) ** 2

        self._in = np.zeros(0, dtype=np.float32)      # pending input
        self._acc = np.zeros(0, dtype=np.float32)     # overlap-add accumulator
        self._first = True

        # Warm up now, while the caller is still showing "loading". The first
        # inference pays cuDNN autotuning + lazy CUDA init; without this the
        # cost lands on the first seconds of playback and causes dropouts.
        # Live playback: spread each inference over this fraction of the hop.
        self.pace = float(max(0.0, min(0.8, pace)))
        self._pacer = None
        try:
            for _ in range(2 if warmup else 0):
                self._infer(np.zeros(self.window, dtype=np.float32))
            if self.pace > 0.0 and self.device.type == "cuda":
                from .pacing import LeafPacer
                pacer = LeafPacer(torch, self.model, self.model.vae.autoencoder)
                pacer.measure(lambda: self._infer(
                    np.zeros(self.window, dtype=np.float32)))
                self._pacer = pacer
        except Exception:
            pass
        self.reset()

    # ------------------------------------------------------------------ #
    def _infer(self, seg: np.ndarray) -> np.ndarray:
        torch = self._torch
        # Never let library output reach a possibly-blocking stream from the
        # audio worker thread (see the note at the top of this module).
        with contextlib.redirect_stdout(self._null), \
                contextlib.redirect_stderr(self._null), \
                torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
            t = t.unsqueeze(0).to(self.device)
            out = self.model(t, num_steps=self.num_steps, lowpass_input=False)
            return out[0, :seg.shape[0]].float().cpu().numpy()

    def infer(self, mono: np.ndarray) -> np.ndarray:
        """Feed mono 48 kHz samples; return however many output samples are
        finalised (may be 0 while the first window fills)."""
        if mono.size:
            self._in = np.concatenate((self._in, np.asarray(mono, dtype=np.float32)))
        emitted = []
        while self._in.shape[0] >= self.window:
            seg = self._in[:self.window]
            if self._pacer is not None:
                enh = self._pacer.run(lambda: self._infer(seg),
                                      self.pace * self.hop / MODEL_RATE)
            else:
                enh = self._infer(seg)
            if enh.shape[0] < self.window:
                enh = np.pad(enh, (0, self.window - enh.shape[0]))
            w = np.ones(self.window, dtype=np.float32)
            if not self._first:
                w[:self.overlap] = self._fade_in
            w[self.window - self.overlap:] = self._fade_out

            if self._acc.shape[0] < self.window:
                self._acc = np.pad(self._acc, (0, self.window - self._acc.shape[0]))
            self._acc[:self.window] += enh * w

            # samples [0, hop) are now complete
            emitted.append(self._acc[:self.hop].copy())
            self._acc = self._acc[self.hop:]
            self._in = self._in[self.hop:]
            self._first = False

        if not emitted:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(emitted).astype(np.float32)

    def close(self):
        """Drop the GPU model and close the devnull handle."""
        self.model = None
        try:
            self._null.close()
        except Exception:
            pass

    def reset(self):
        self._in = np.zeros(0, dtype=np.float32)
        self._acc = np.zeros(0, dtype=np.float32)
        self._first = True
