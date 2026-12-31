"""Orchestra mode: split the music into instruments, restore each with FlashSR.

    48 kHz stereo window (5.12 s, plus 2.7 s of past audio for the splitter)
      -> Demucs htdemucs_ft: drums / bass / other / vocals (44.1 kHz stereo)
      -> FlashSR on the mid AND side of drums, other and vocals, as one batch
      -> level-match every part to its source -> sum, with the bass untouched

FlashSR is a mono model that hears a full mix as one source. Given single
instruments it has an easier job, and the side channel gets restored as well.
In a blind test (22 Dec 2026, three songs from 320k Vorbis, one listener) this
came 1st, 2nd and 1st; plain full-band FlashSR never reached the first two.

The bass part skips the model: it has practically no treble to restore, and
its two channels would cost a quarter of the GPU time.

Speed: the vocoder took over half of the time, mostly in its anti-aliased
activations. ``_FastAct`` is the same arithmetic in half precision (measured
-57 dB or lower against the original output).

``forward=True`` brings the instruments to the front: Apollo restores the whole
mix first, which also reworks the mids, and drums and other are lifted by
FORWARD_DB. In a second blind test (24 Dec 2026, same songs and listener) this
came 2nd, 2nd and 1st, plain Orchestra 1st, unplaced and 2nd: a matter of taste,
so it is an option. The mids move away from the lossless recording.

``split=True`` adds the live instrument finder (see ``mega_split``): the restored
'other' is divided into the instruments heard in it, one per slot, and 'other'
keeps what is left. The sum of all parts stays the same sound.

After the parts come four more stereo pairs: what ``clarity`` would add to
drums, bass, other (its instruments included) and vocals. They are not in the sum.
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

from . import mega_split
from .. import progress
from .clarity import Clarity
from .dehiss import Dehiss
from .flashsr_model import MODEL_RATE, FlashSRStreamer, _no_random_init
from .flashsr_model import is_installed as flashsr_installed
from .pacing import LeafPacer

WINDOW = 245760                     # 5.12 s, FlashSR's training window
OVERLAP = 30720                     # 0.64 s crossfade
HOP = WINDOW - OVERLAP              # 4.48 s
SEP_RATE = 44100
SEP_LEN = 343980                    # Demucs' training length, 7.8 s
CONTEXT = SEP_LEN * 160 // 147 - WINDOW     # past audio given to Demucs only
# One specialist per source, in the models' source order.
SOURCES = {"drums": "f7e0c4bc-ba3fe64a", "bass": "d12395a8-e57c48e6",
           "other": "92cfc3b6-ef3bcb9c", "vocals": "04573f0d-f3cf25b2"}
RESTORED = ("drums", "other", "vocals")
SILENCE = 1e-4                      # RMS below this is passed through
FRONT_PAD = 48000                   # real audio around Apollo's window, 1 s
FORWARD_DB = 2.5                    # lift of drums and other
FORWARD_TRIM_DB = -2.0              # keeps the loudness of plain Orchestra


def default_model_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "models", "orchestra")


def is_installed(model_dir: str | None = None) -> bool:
    d = model_dir or default_model_dir()
    return (flashsr_installed()
            and os.path.isdir(os.path.join(d, "demucs"))
            and all(os.path.isfile(os.path.join(d, "weights", f + ".th"))
                    for f in SOURCES.values()))


def _fast_vocoder(torch, vocoder):
    """FlashSR's vocoder converted in place: half precision, lean activations."""
    F = torch.nn.functional
    half = torch.float16

    @torch.jit.script
    def snake(x, alpha, inv_beta):
        s = torch.sin(x * alpha)
        return x + inv_beta * s * s

    class _FastAct(torch.nn.Module):
        def __init__(self, act1d):
            super().__init__()
            a, b = act1d.act.alpha.detach(), act1d.act.beta.detach()
            if act1d.act.alpha_logscale:
                a, b = a.exp(), b.exp()
            up, down = act1d.upsample, act1d.downsample.lowpass
            self.up = (up.pad, up.pad_left, up.pad_right)
            self.down = (down.pad_left, down.pad_right)
            self.register_buffer("alpha", a[None, :, None].to(half))
            self.register_buffer("inv_beta", (1 / (b + 1e-9))[None, :, None].to(half))
            self.register_buffer("f_up", (up.filter * up.ratio).to(half))
            self.register_buffer("f_down", down.filter.to(half))

        def forward(self, x):
            c = x.shape[1]
            pad, left, right = self.up
            x = F.conv_transpose1d(F.pad(x, (pad, pad), mode="replicate"),
                                   self.f_up.expand(c, -1, -1), stride=2, groups=c)
            x = snake(x[..., left:-right], self.alpha, self.inv_beta)
            return F.conv1d(F.pad(x, self.down, mode="replicate"),
                            self.f_down.expand(c, -1, -1), stride=2, groups=c)

    def replace(module):
        for name, child in list(module.named_children()):
            if type(child).__name__ == "Activation1d":
                setattr(module, name, _FastAct(child))
            else:
                replace(child)

    v = vocoder
    v.remove_weight_norm()
    replace(v)
    v = v.to(half).eval()
    forward = v.forward
    v.forward = lambda mel, wav: {
        "pred_hr_audio": forward(mel.to(half), wav.to(half))["pred_hr_audio"].float()}
    return v


class OrchestraStreamer:
    """Continuous 48 kHz stereo restoration, instrument by instrument."""

    model_rate = MODEL_RATE

    def __init__(self, model_dir: str | None = None, device: str = "cuda",
                 num_steps: int = 8, pace: float = 0.0, forward: bool = False,
                 split: bool = False, slots: int = 10, dehiss: bool = True):
        self.model_dir = model_dir or default_model_dir()
        if not is_installed(self.model_dir):
            raise FileNotFoundError(f"Orchestra not installed under {self.model_dir}")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("needs an NVIDIA GPU")
        self._torch = torch
        self.device = torch.device(device)
        self._pad = FRONT_PAD if forward else 0
        self._front = None
        self.lookahead_ms = 1000.0 * (WINDOW + self._pad) / MODEL_RATE
        self.pace = float(max(0.0, min(0.95, pace)))
        self._null = open(os.devnull, "w")
        progress.step("flashsr")
        self._flash = FlashSRStreamer(device=device, window=WINDOW,
                                      num_steps=num_steps, warmup=False)
        if forward:
            from .apollo_model import ApolloStreamer
            progress.step("apollo")
            self._front = ApolloStreamer(device=device, profile="best",
                                         variant="original")
        # Autotuning cost ~30 s at load here and gained nothing in speed.
        torch.backends.cudnn.benchmark = False
        self.num_steps = self._flash.num_steps
        self.hurry = 0              # see infer_stems
        self.hurried = 0            # windows that were done in a hurry
        net = self._flash.model
        with self._quiet():
            net.sr_vocoder = _fast_vocoder(torch, net.sr_vocoder)
        for name in ("encode_to_z", "z_to_mel"):
            setattr(net.vae, name, self._autocast(getattr(net.vae, name)))
        progress.step("demucs")
        self._split = self._load_demucs()
        self._clean = Dehiss(torch, self.device) if dehiss else None
        self._mega = None
        self.slots = 0
        if split:
            progress.step("mixer")
            with self._quiet():
                self._mega = mega_split.MegaSplitter(device=device, slots=slots)
            self.slots = self._mega.slots
        self._clear = Clarity(torch, self.device, SOURCES)
        self.parts = 2 * (len(SOURCES) + self.slots)    # channels that make the mix
        self.channels = self.parts + 2 * len(SOURCES)
        self.events = []            # [(sample offset in the last result, slot names)]

        t = np.linspace(0.0, np.pi / 2, OVERLAP, dtype=np.float32)[:, None]
        self._fade_in, self._fade_out = np.sin(t) ** 2, np.cos(t) ** 2
        self._pacer = None
        noise = np.random.default_rng(0).normal(
            0, 0.05, (self._need, 2)).astype(np.float32)
        self.reset()
        progress.step("warm")
        self._window(noise)
        if self.pace > 0.0:
            nets = [net, net.vae.autoencoder, *self._split]
            if self._front is not None:
                nets.append(self._front.model)
            if self._mega is not None:
                nets.append(self._mega.net)
            self._pacer = LeafPacer(torch, *nets)
            self._pacer.measure(lambda: self._window(noise))
        self.reset()

    # ------------------------------------------------------------------ #
    @contextlib.contextmanager
    def _quiet(self):
        """Library output must never reach a possibly-blocking stream."""
        with contextlib.redirect_stdout(self._null), \
                contextlib.redirect_stderr(self._null):
            yield

    def _autocast(self, fn):
        torch = self._torch

        def wrapped(*a, **k):
            with torch.autocast("cuda", torch.float16):
                r = fn(*a, **k)
            if isinstance(r, dict):
                return {n: v.float() if torch.is_tensor(v) else v
                        for n, v in r.items()}
            return r.float()
        return wrapped

    def _load_demucs(self):
        if self.model_dir not in sys.path:
            sys.path.append(self.model_dir)
        torch, nets = self._torch, []
        for i, (name, file) in enumerate(SOURCES.items()):
            # Meta's own checkpoints are pickles that name the model class.
            ck = torch.load(os.path.join(self.model_dir, "weights", file + ".th"),
                            map_location="cpu", weights_only=False)
            with _no_random_init(torch):
                net = ck["klass"](*ck["args"], **ck["kwargs"])
            net.load_state_dict({k: v.float() if v.is_floating_point() else v
                                 for k, v in ck["state"].items()})
            if net.sources[i] != name:
                raise RuntimeError("unexpected Demucs source order")
            nets.append(net.to(self.device).eval())
        return nets

    def _separate(self, x: np.ndarray) -> dict:
        """[CONTEXT + WINDOW, 2] @48k -> {source: [WINDOW, 2]}; sums to the input."""
        import soxr
        torch = self._torch
        y = soxr.resample(x, MODEL_RATE, SEP_RATE)[:SEP_LEN]
        y = np.pad(y, ((SEP_LEN - len(y), 0), (0, 0)))
        t = torch.from_numpy(np.ascontiguousarray(y.T, dtype=np.float32)).to(self.device)
        mono = t.mean(0)
        mean, std = mono.mean(), mono.std() + 1e-8
        q = ((t - mean) / std)[None]
        out = {}
        for i, name in enumerate(SOURCES):
            if name == "other":
                continue                # the remainder below, so nothing is lost
            stem = self._split[i](q)[0, i]
            z = soxr.resample((stem * std).float().cpu().numpy().T, SEP_RATE, MODEL_RATE)
            out[name] = np.pad(z, ((max(0, len(x) - len(z)), 0), (0, 0)))[-WINDOW:]
        out["other"] = x[-WINDOW:] - sum(out[n] for n in SOURCES if n != "other")
        return out

    @property
    def _need(self) -> int:
        """Input samples one window takes, past and future audio included."""
        return CONTEXT + WINDOW + self._pad

    def _window(self, x: np.ndarray) -> np.ndarray:
        y = self._window_clean(x)
        torch = self._torch
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(y.T)).to(self.device)
            t = t.reshape(-1, 2, t.shape[-1])
            four = t[:len(SOURCES)].clone()
            four[list(SOURCES).index("other")] += t[len(SOURCES):].sum(0)
            d = self._clear.delta(four).reshape(-1, t.shape[-1]).T.cpu().numpy()
        if not np.isfinite(d).all():
            self._clear.reset()
            d = np.zeros_like(d)
        return np.hstack((y, d)).astype(np.float32)

    def _window_clean(self, x: np.ndarray) -> np.ndarray:
        y = self._window_raw(x)
        if self._clean is None:
            return y
        # Hiss of the model in the gaps: judged on the mix, taken from every
        # part alike, so the parts still sum to the mix.
        torch = self._torch
        with torch.inference_mode():
            src = torch.from_numpy(np.ascontiguousarray(
                x[CONTEXT:CONTEXT + WINDOW].T, dtype=np.float32)).to(self.device)
            t = torch.from_numpy(np.ascontiguousarray(y.T)).to(self.device)
            mix = t.reshape(-1, 2, t.shape[-1]).sum(0)
            z = self._clean.apply(t, self._clean.gain(src, mix)).T.cpu().numpy()
        return np.ascontiguousarray(z) if np.isfinite(z).all() else y

    def _window_raw(self, x: np.ndarray) -> np.ndarray:
        """[_need, 2] of input -> the restored [WINDOW, channels] after CONTEXT."""
        if self._front is None:
            return self._restore(x)
        import soxr
        # Apollo sees real audio on both sides of the window. Demucs' context
        # is taken from Apollo's earlier output, as if it were one stream.
        seg = x[CONTEXT - self._pad:]
        y = self._front._infer(soxr.resample(seg, MODEL_RATE, SEP_RATE))
        y = soxr.resample(y, SEP_RATE, MODEL_RATE)[self._pad:self._pad + WINDOW]
        if len(y) != WINDOW or not np.isfinite(y).all():
            y = x[CONTEXT:CONTEXT + WINDOW]
        fixed = np.concatenate((self._past, y)).astype(np.float32)
        self._past = fixed[HOP:HOP + CONTEXT]
        return self._restore(fixed) * 10 ** (FORWARD_TRIM_DB / 20)

    def _restore(self, x: np.ndarray) -> np.ndarray:
        """-> [WINDOW, channels]: two per source, in the order of SOURCES, then
        two per instrument slot."""
        torch = self._torch
        with self._quiet(), torch.inference_mode():
            parts = self._separate(x)
            if self._front is not None:
                for name in ("drums", "other"):
                    parts[name] = parts[name] * 10 ** (FORWARD_DB / 20)
            ms = []
            for name in RESTORED:
                p = parts[name]
                ms += [0.5 * (p[:, 0] + p[:, 1]), 0.5 * (p[:, 0] - p[:, 1])]
            src = np.stack(ms).astype(np.float32)
            # Channels without sound (the side of a mono part, a part that rests)
            # would come back untouched anyway: they do not cost GPU time.
            busy = np.flatnonzero(np.sqrt(np.mean(src ** 2, axis=1)) >= SILENCE)
            out = src.copy()
            if self.hurry >= 2:         # only the three strongest
                busy = np.sort(busy[np.argsort(-np.mean(src[busy] ** 2, axis=1))[:3]])
            if len(busy):
                t = torch.from_numpy(src[busy]).to(self.device)
                y = self._flash.model(t, num_steps=max(1, self.num_steps >> self.hurry), lowpass_input=False)
                out[busy] = y[:, :WINDOW].float().cpu().numpy()
        # The model is generative and its level drifts: match every channel to
        # its source, smoothed over windows. Near-silent parts pass untouched.
        r_src = np.sqrt(np.mean(src ** 2, axis=1))
        g = r_src / (np.sqrt(np.mean(out ** 2, axis=1)) + 1e-9)
        for i in range(len(src)):
            if r_src[i] < SILENCE or not np.isfinite(out[i]).all():
                out[i] = src[i]
                continue
            self._gain[i] = (g[i] if self._gain[i] is None
                             else 0.85 * self._gain[i] + 0.15 * g[i])
            out[i] *= self._gain[i]
        for i, name in enumerate(RESTORED):
            mid, side = out[2 * i], out[2 * i + 1]
            parts[name] = np.stack([mid + side, mid - side], axis=1)
        stems = [parts[name] for name in SOURCES]
        if self._mega is None:
            return np.hstack(stems).astype(np.float32)
        other = parts["other"].astype(np.float32)
        past = np.concatenate((self._other, other))
        self._other = past[HOP:HOP + CONTEXT]
        mix_rms = float(np.sqrt(np.mean(sum(stems) ** 2)))
        with self._quiet():
            found, self._names = self._mega.split(past, WINDOW, mix_rms)
        stems[list(SOURCES).index("other")] = other - found.reshape(WINDOW, -1, 2).sum(axis=1)
        return np.hstack(stems + [found]).astype(np.float32)

    # ------------------------------------------------------------------ #
    def infer(self, x: np.ndarray) -> np.ndarray:
        """Feed [n, 2] @48 kHz; return finalised [m, 2] (m may be 0)."""
        y = self.infer_stems(x)
        return y[:, :self.parts].reshape(len(y), -1, 2).sum(axis=1)

    def infer_stems(self, x: np.ndarray, backlog: float = 0.0) -> np.ndarray:
        """Like ``infer``, but [m, channels]: two per source, two per slot,
        then two per source for clarity (see the top).
        ``events`` then says where in the result the slots changed instrument.

        ``backlog`` is the seconds of input waiting. When other programs take the
        graphics card (a video, a game) a window can take longer than it lasts.
        A late window gets no pauses and fewer steps, a very late one also leaves
        its weakest channels as they were recorded: hardly audible for a moment,
        and far better than a gap. In time again means full quality again."""
        self.events = []
        if x.size:
            self._in = np.concatenate((self._in, np.asarray(x, dtype=np.float32)))
        emitted = []
        while self._in.shape[0] >= self._need:
            seg = self._in[:self._need]
            late = backlog + (self._in.shape[0] - self._need) / MODEL_RATE
            self.hurry = 2 if late > 1.6 else 1 if late > 0.5 else 0
            self.hurried += self.hurry > 0
            if self._pacer is not None and not self.hurry:
                y = self._pacer.run(lambda: self._window(seg),
                                    self.pace * HOP / MODEL_RATE)
            else:
                y = self._window(seg)
            if not self._first:
                y[:OVERLAP] = y[:OVERLAP] * self._fade_in + self._tail
            self._tail = y[HOP:] * self._fade_out
            if self._mega is not None and self._names != self._sent:
                self.events.append((len(emitted) * HOP, self._names))
                self._sent = self._names
            emitted.append(y[:HOP])
            self._in = self._in[HOP:]
            self._first = False
        if not emitted:
            return np.zeros((0, self.channels), dtype=np.float32)
        return np.concatenate(emitted)

    def reset(self):
        self._in = np.zeros((CONTEXT, 2), dtype=np.float32)
        self._past = np.zeros((CONTEXT, 2), dtype=np.float32)   # Apollo's output
        self._tail = np.zeros((OVERLAP, self.channels), dtype=np.float32)
        self._other = np.zeros((CONTEXT, 2), dtype=np.float32)  # restored 'other'
        self._names = ("",) * self.slots
        self._sent = None
        if self._mega is not None:
            self._mega.reset()
        self._gain = [None] * (2 * len(RESTORED))
        self._clear.reset()
        self._first = True
        if self._clean is not None:
            self._clean.floors = []

    def close(self):
        self._split = []
        self._pacer = None
        try:
            if self._front is not None:
                self._front.close()
            if self._mega is not None:
                self._mega.close()
            self._flash.close()
            self._null.close()
        except Exception:
            pass
