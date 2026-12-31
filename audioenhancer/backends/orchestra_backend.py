"""Orchestra backend: instrument-by-instrument restoration (Demucs + FlashSR).

    input @ in_rate (stereo) -> soxr 48 kHz -> OrchestraStreamer
          -> dry/wet blend -> soxr out_rate -> optional polish -> safety limiter

Everything around the model is the same as for Apollo, so it is inherited.
"""

from __future__ import annotations

import numpy as np

from . import mega_split
from .apollo_backend import ApolloBackend
from .orchestra_model import MODEL_RATE, SOURCES, default_model_dir, is_installed
from ..dsp.resample import StreamingResampler
from ..dsp.stereo import StereoImager


SLOTS = 10      # instruments that can be told apart at the same time


class OrchestraBackend(ApolloBackend):
    name = "AI Orchestra (Demucs + FlashSR)"
    stems = tuple(SOURCES)
    clear = tuple(SOURCES)

    def __init__(self, in_rate: int, out_rate: int = 96000, channels: int = 2,
                 model_dir: str | None = None, device: str = "cuda",
                 num_steps: int = 8, blend: float = 1.0,
                 polish: bool = False, lazy: bool = False, pace: float = 0.0,
                 forward: bool = False, split: bool = False,
                 dehiss: bool = True):
        super().__init__(in_rate, out_rate, channels, blend=blend,
                         polish=polish, lazy=True)
        self.pace = pace            # see LeafPacer: spreads the GPU load
        self.num_steps = num_steps
        self.dehiss = bool(dehiss)      # take the model's hiss out of the gaps
        self.forward = bool(forward)    # instruments up front, Apollo on the mids
        # Live instrument finder: 'other' is divided over slots that change
        # instrument with the music; slot_events says when (see render_stems).
        self.split = bool(split) and mega_split.is_installed()
        self.slots = SLOTS if self.split else 0
        self.stems = tuple(SOURCES) + tuple(f"slot{i}" for i in range(self.slots))
        self.slot_events = []
        self.model_dir = model_dir or default_model_dir()
        self._pre = StreamingResampler(in_rate, MODEL_RATE, channels)
        # The mix, then every instrument, then what clarity adds to the sources.
        n = 2 + 2 * len(self.stems) + 2 * len(self.clear)
        self._post = StreamingResampler(MODEL_RATE, out_rate, n)
        if self.polish:
            # The polish is linear, so filtering each part keeps their sum.
            self._polish_eq = type(self._polish_eq)(self._polish_eq.sos, n)
            self._imager = [StereoImager(out_rate, 1.12, 150.0) for _ in range(n // 2)]
        self._pre_ref = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post_dry = StreamingResampler(MODEL_RATE, out_rate, channels)
        self._reason = ""
        if not is_installed(self.model_dir):
            self._reason = (f"Orchestra not installed. Expected demucs/, julius/ and "
                            f"weights/ under {self.model_dir}, plus FlashSR.")
        elif channels != 2:
            self._reason = "Orchestra needs a stereo source."
        elif not lazy:
            self._load(device)

    def _load(self, device: str = "cuda"):
        try:
            from .orchestra_model import OrchestraStreamer
            self._model = OrchestraStreamer(self.model_dir, device=device,
                                            num_steps=self.num_steps,
                                            pace=self.pace,
                                            forward=self.forward,
                                            split=self.split, slots=self.slots,
                                            dehiss=self.dehiss)
            self._reason = ""
        except Exception as e:
            self._model = None
            self._reason = f"Orchestra load failed: {type(e).__name__}: {e}"

    def render_stems(self, block: np.ndarray, ref: np.ndarray | None = None):
        n = 2 + 2 * len(self.stems) + 2 * len(self.clear)
        empty = tuple(np.zeros((0, k), dtype=np.float32) for k in (2, 2, n - 2))
        self.slot_events = []
        if self._model is None or block.shape[0] == 0:
            return empty
        x = self._pre.process(block)
        o = x if ref is None else self._pre_ref.process(ref)
        if x.shape[0] == 0:
            return empty
        self._dry = np.concatenate((self._dry, x))
        self._ref = np.concatenate((self._ref, o))
        parts = self._model.infer_stems(x, self.backlog)
        m = parts.shape[0]
        if m == 0:
            return empty
        mix = parts[:, :2 * len(self.stems)].reshape(m, -1, 2).sum(axis=1)
        if self.blend < 1.0:
            mix = (1.0 - self.blend) * self._dry[:m] + self.blend * mix
        orig = self._post_dry.process(self._ref[:m])
        self._dry, self._ref = self._dry[m:], self._ref[m:]

        y = self._post.process(np.hstack((mix, parts)))
        # [(frame in this result, name of the instrument in every slot)]
        self.slot_events = [(off * self.out_rate // MODEL_RATE, names)
                            for off, names in self._model.events]
        if self._polish_eq is not None and y.shape[0]:
            y = self._polish_eq.process(y)
            y = np.hstack([im.process(y[:, 2 * i:2 * i + 2])
                           for i, im in enumerate(self._imager)]).astype(np.float32)
        return y[:, :2], self._lim.process(orig), y[:, 2:]

    def render(self, block: np.ndarray, ref: np.ndarray | None = None):
        mix, dry, _ = self.render_stems(block, ref)
        return self._lim.process(mix), dry

    def can_install(self) -> bool:
        return is_installed(self.model_dir)
