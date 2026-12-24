"""Live instrument finder: splits the 'other' part of Orchestra into instruments.

    restored 'other' (2.7 s of past + the 5.12 s window, 48 kHz stereo)
      -> MVSep Mega 53 (BS-RoFormer, 44.1 kHz): one mask per instrument
      -> the instruments heard in this window, each in a slot of its own

The model is by Roman Solovyev (ZFTurbo), code and weights under the MIT
licence (github.com/ZFTurbo/Music-Source-Separation-Training, release v1.0.21;
the weights' licence is confirmed in issue 245 there). The network's code is
in ``mega53_net``; the weights are downloaded on request (``mega_install``).

Its 53 outputs overlap: 'strings' is the plucked family and repeats 'guitar',
'keys' holds the pianos, 'wind' holds brass and woodwind. Only outputs that do
not contain one another are used here, so the slots can be subtracted from
'other' and what is left stays a clean remainder. Families (guitar, bowed
strings, brass, woodwind, percussion) are shown as one instrument when the
model hears the family but cannot tell its members apart.

The network body runs once per window. The 41 mask heads are small per-band
MLPs; evaluated one by one they cost ~19 ms each in call overhead, stacked
they cost a few ms together. So every instrument is measured in every window
and the loudest ones get the slots.
"""

from __future__ import annotations

import os

import numpy as np

MODEL_RATE = 48000
CHECKPOINT = "mega53.ckpt"
CHECKPOINT_BYTES = 1368919887
SEP_RATE = 44100
N_FFT, HOP = 2048, 512
MARGIN = 147 * 28                   # 44.1 kHz samples computed before the window
SILENCE = 1e-4

# family -> members. A family is one head of the model, and so is each member.
FAMILIES = {
    "guitar": ("electric-guitar", "acoustic-guitar"),
    "bowed_strings": ("violin", "viola", "cello", "double-bass"),
    "brass": ("trumpet", "trombone", "french-horn", "tuba"),
    "woodwind": ("flute", "clarinet", "oboe", "bassoon", "saxophone"),
    "percussion": ("congas", "tambourine", "triangle", "timpani", "bells",
                   "glockenspiel", "marimba", "wind-chimes"),
}
SINGLES = ("organ", "harpsichord", "accordion", "synth", "harmonica", "harp",
           "banjo", "mandolin", "ukulele", "dobro", "sitar")
# The model mixes these two up (their outputs correlate at 0.76 on real
# music), so they share one slot and the stronger one fills it.
PIANOS = ("piano", "digital-piano")
# Every name a slot can carry, in the order the mixer lists them.
INSTRUMENTS = ("electric-guitar", "acoustic-guitar", "guitar", "piano", "organ",
               "synth", "harpsichord", "accordion",
               "violin", "viola", "cello", "double-bass", "bowed_strings",
               "trumpet", "trombone", "french-horn", "tuba", "brass",
               "saxophone", "flute", "clarinet", "oboe", "bassoon", "woodwind",
               "harmonica", "harp", "banjo", "mandolin", "ukulele", "dobro",
               "sitar", "congas", "tambourine", "triangle", "timpani", "bells",
               "glockenspiel", "marimba", "wind-chimes", "percussion")

ON_DB, OFF_DB = -27.0, -37.0        # level against the whole mix
HOLD = 2                            # windows an instrument stays after fading
FAMILY_UP, FAMILY_DOWN = 2.5, 1.6   # family energy / sum of its members


def default_model_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "models", "mega53")


def is_installed(model_dir: str | None = None) -> bool:
    path = os.path.join(model_dir or default_model_dir(), CHECKPOINT)
    try:        # a broken download never gets this name, but a cut copy might
        return os.path.getsize(path) == CHECKPOINT_BYTES
    except OSError:
        return False


class MegaSplitter:
    """``split`` turns one window of 'other' into instrument slots."""

    def __init__(self, model_dir: str | None = None, device: str = "cuda",
                 slots: int = 10):
        self.model_dir = model_dir or default_model_dir()
        if not is_installed(self.model_dir):
            raise FileNotFoundError(f"Mega 53 not installed under {self.model_dir}")
        import torch
        import torchaudio
        self._torch = torch
        self.device = torch.device(device)
        self.slots = int(slots)
        from .mega53_net import config
        from .mega53_net.bs_roformer import BSRoformer

        names = list(config.INSTRUMENTS)
        net = BSRoformer(**config.MODEL)
        # A plain tensor file: weights_only refuses anything that could run code.
        state = torch.load(os.path.join(self.model_dir, CHECKPOINT),
                           map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        net.eval()

        self._heads = (tuple(FAMILIES) + tuple(m for ms in FAMILIES.values() for m in ms)
                       + SINGLES + PIANOS)
        self._index = {n: i for i, n in enumerate(self._heads)}
        self._bands = tuple(net.band_split.dim_inputs)
        # Stack the heads band by band; 9 of every 10 parameters of the
        # checkpoint are heads, and the 12 unused ones never reach the GPU.
        half, dev = torch.float16, self.device
        est = [net.mask_estimators[names.index(n)] for n in self._heads]
        self._w = []
        for b in range(len(self._bands)):
            l1 = [e.to_freqs[b][0][0] for e in est]
            l2 = [e.to_freqs[b][0][2] for e in est]
            self._w.append((
                torch.cat([m.weight for m in l1]).to(dev, half),
                torch.cat([m.bias for m in l1]).to(dev, half),
                torch.stack([m.weight for m in l2]).to(dev, half),
                torch.stack([m.bias for m in l2]).to(dev, half)))
        net.mask_estimators = torch.nn.ModuleList()
        self.net = net.to(dev)
        self._win = torch.hann_window(N_FFT, device=dev)
        self._down = torchaudio.transforms.Resample(
            MODEL_RATE, SEP_RATE, lowpass_filter_width=32).to(dev)
        self._up = torchaudio.transforms.Resample(
            SEP_RATE, MODEL_RATE, lowpass_filter_width=32).to(dev)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        self._ema = {}              # head -> smoothed level against the mix
        self._as_family = {f: False for f in FAMILIES}
        self._quiet = {}            # active name -> windows below OFF_DB
        self._slot = {}             # active name -> slot
        self.names = ("",) * self.slots
        self.levels = {}            # name -> dB against the mix, last window

    def close(self):
        self.net = None
        self._w = []

    # ------------------------------------------------------------------ #
    def _masks(self, h):
        """[t, bands, dim] features -> complex masks [heads, 2, freqs, t]."""
        torch = self._torch
        t, n = h.shape[0], len(self._heads)
        h = h.to(torch.float16)
        outs = []
        for b, (w1, b1, w2, b2) in enumerate(self._w):
            a = torch.tanh(torch.nn.functional.linear(h[:, b], w1, b1)).view(t, n, -1)
            o = torch.baddbmm(b2[:, None], a.transpose(0, 1), w2.transpose(1, 2))
            k = o.shape[-1] // 2
            outs.append(o[..., :k] * torch.sigmoid(o[..., k:]))     # GLU
        m = torch.cat(outs, dim=-1).float()                         # heads t (f s c)
        m = m.view(n, t, -1, 2, 2).permute(0, 3, 2, 1, 4).contiguous()
        return torch.view_as_complex(m)

    def _choose(self, rel: dict) -> list:
        """Level of every head against the mix -> [(name, head)] to give slots."""
        for n, v in rel.items():
            self._ema[n] = v if n not in self._ema else 0.5 * self._ema[n] + 0.5 * v
        lvl = {n: max(rel[n], self._ema[n]) for n in rel}
        units = [(n, n) for n in SINGLES]
        units.append(("piano", max(PIANOS, key=lambda n: self._ema[n])))
        for fam, members in FAMILIES.items():
            ratio = lvl[fam] / (sum(lvl[m] for m in members) + 1e-12)
            if ratio > FAMILY_UP:
                self._as_family[fam] = True
            elif ratio < FAMILY_DOWN:
                self._as_family[fam] = False
            units += [(fam, fam)] if self._as_family[fam] else [(m, m) for m in members]
        on, off = 10 ** (ON_DB / 10), 10 ** (OFF_DB / 10)
        head = dict(units)
        level = {name: (max(lvl[p] for p in PIANOS) if name == "piano" else lvl[h])
                 for name, h in units}
        self.levels = {n: float(10 * np.log10(v + 1e-12)) for n, v in level.items()}
        for name in list(self._slot):
            if name not in head:                    # family <-> members switch
                del self._slot[name]
                self._quiet.pop(name, None)
                continue
            self._quiet[name] = 0 if level[name] >= off else self._quiet.get(name, 0) + 1
            if self._quiet[name] > HOLD:
                del self._slot[name], self._quiet[name]
        free = [s for s in range(self.slots) if s not in self._slot.values()]
        for name in sorted((n for n in level if n not in self._slot and level[n] >= on),
                           key=lambda n: -level[n]):
            if not free:
                break
            self._slot[name] = free.pop(0)
            self._quiet[name] = 0
        names = [""] * self.slots
        for name, s in self._slot.items():
            names[s] = name
        self.names = tuple(names)
        return [(name, head[name]) for name in self._slot]

    def split(self, x: np.ndarray, window: int, mix_rms: float):
        """x: [n, 2] of 'other' at 48 kHz, the window last. -> ([window, 2 * slots],
        names): the instruments found, one per slot ('' = empty), part of ``x``."""
        torch = self._torch
        out = np.zeros((window, 2 * self.slots), dtype=np.float32)
        rms = float(np.sqrt(np.mean(x[-window:] ** 2)))
        if rms < SILENCE or mix_rms < SILENCE or not np.isfinite(x).all():
            return out, self.names
        with torch.inference_mode():
            q = self._down(torch.from_numpy(np.ascontiguousarray(x.T)).to(self.device))
            seg = window * SEP_RATE // MODEL_RATE + MARGIN      # computed samples
            first = max(0, (q.shape[-1] - seg) // HOP - 1)      # first frame needed
            spec = torch.stft(q, N_FFT, HOP, N_FFT, self._win, return_complex=True)
            r = torch.view_as_real(spec)                        # s f t c
            h = r.permute(2, 1, 0, 3).reshape(1, r.shape[2], -1)
            with torch.autocast("cuda", torch.float16):
                h = self.net.band_split(h)
                for time_tf, freq_tf in self.net.layers:
                    b, t, f, d = h.shape
                    h = time_tf(h.transpose(1, 2).reshape(b * f, t, d))
                    h = h.reshape(b, f, t, d).transpose(1, 2)
                    h = freq_tf(h.reshape(b * t, f, d)).reshape(b, t, f, d)
                h = self.net.final_norm(h)
            part = spec[:, :, first:]                           # 2 f t'
            masks = self._masks(h[0, first:])                   # heads 2 f t'
            power = part.real ** 2 + part.imag ** 2
            power[:, 0] = 0                                     # DC is dropped below
            e = ((masks.real ** 2 + masks.imag ** 2) * power).sum((1, 2, 3))
            e = (e / (power.sum() + 1e-20)).cpu().numpy() * (rms / mix_rms) ** 2
            chosen = self._choose({n: float(e[i]) for i, n in enumerate(self._heads)})
            if not chosen:
                return out, self.names
            ids = torch.tensor([self._index[hd] for _n, hd in chosen], device=self.device)
            y = part[None] * masks[ids]                         # k 2 f t'
            y = y.reshape(-1, y.shape[2], y.shape[3])
            y[:, 0] = 0
            y = torch.istft(y, N_FFT, HOP, N_FFT, self._win,
                            length=q.shape[-1] - first * HOP)[:, -seg:]
            y = self._up(y)[:, -window:].reshape(len(chosen), 2, -1)
            y = y.permute(2, 0, 1).cpu().numpy()                # window k 2
        if not np.isfinite(y).all():
            return out, self.names
        for k, (name, _hd) in enumerate(chosen):
            s = self._slot[name]
            out[:, 2 * s:2 * s + 2] = y[:, k]
        return out, self.names
