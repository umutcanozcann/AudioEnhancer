"""Orchestra backend: instrument-by-instrument restoration (Demucs + FlashSR).

    input @ in_rate (stereo) -> soxr 48 kHz -> OrchestraStreamer
          -> dry/wet blend -> soxr out_rate -> optional polish -> safety limiter

Everything around the model is the same as for Apollo, so it is inherited.
"""

from __future__ import annotations

from .apollo_backend import ApolloBackend
from .orchestra_model import MODEL_RATE, default_model_dir, is_installed
from ..dsp.resample import StreamingResampler


class OrchestraBackend(ApolloBackend):
    name = "AI Orchestra (Demucs + FlashSR)"

    def __init__(self, in_rate: int, out_rate: int = 96000, channels: int = 2,
                 model_dir: str | None = None, device: str = "cuda",
                 num_steps: int = 8, blend: float = 1.0,
                 polish: bool = False, lazy: bool = False, pace: float = 0.0):
        super().__init__(in_rate, out_rate, channels, blend=blend,
                         polish=polish, lazy=True)
        self.pace = pace            # see LeafPacer: spreads the GPU load
        self.num_steps = num_steps
        self.model_dir = model_dir or default_model_dir()
        self._pre = StreamingResampler(in_rate, MODEL_RATE, channels)
        self._post = StreamingResampler(MODEL_RATE, out_rate, channels)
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
                                            pace=self.pace)
            self._reason = ""
        except Exception as e:
            self._model = None
            self._reason = f"Orchestra load failed: {type(e).__name__}: {e}"

    def can_install(self) -> bool:
        return is_installed(self.model_dir)
