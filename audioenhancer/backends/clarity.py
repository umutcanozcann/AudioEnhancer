"""Clarity: what the separated instruments need to stand apart from each other.

Several things blur a recording: notes and rooms that ring on under the next
note, and instruments that cover each other in the same band. With the parts at
hand they can be told apart, which no equaliser on the mix can do:

* ``tail``: once a note falls below its own peak, it is let go faster. A new
  onset starts afresh, so quiet notes after loud ones are not taken for tails.
* ``room``: what reaches both channels without being alike in them is the hall,
  not the instrument. It is turned down, never narrowed.
* ``attack``: the first moment of a note stands out a little more.
* ``unmask``: where one part leads a band, the parts it covers anyway step back.

Afterwards every band gets its long-term level back: the tonal balance and the
loudness stay as they were.

``delta`` returns the difference this makes at full strength, part by part. The
engine adds as much of it as the listener asks for, so the setting is heard at
once. About 40 % sounds like a run with gentle settings, 70 % like medium ones
(measured on three songs: within -26 to -31 dB).

It only turns up what is in the recording and invents nothing. With reverb added
to three songs on purpose, gentle settings came slightly closer to the dry
original and full strength did not: that much is a matter of taste.
"""

from __future__ import annotations

import math

RATE = 48000
N_FFT, HOP = 2048, 512
RELEASE_DB = 12.0           # per second: how long a peak is remembered
HOLD_DB = 3.0               # below the peak before anything happens
ONSET_DB = 4.0              # rise within 4 frames that counts as a new note
SLOPE, MOST = 2.0, 24.0     # tail: dB taken per dB fallen, and its limit
SHARP = 0.9                 # unmask
BACK_DB = (-4.0, 6.0)       # limits of the level given back
TAIL = {"drums": 1.0, "bass": 0.6}          # others 0.8
ROOM = {"vocals": 10.0, "bass": 0.0}        # dB, others 7
ATTACK = {"drums": 4.5, "bass": 2.25, "vocals": 1.8}    # dB, others 3.15


class Clarity:
    def __init__(self, torch, device, names):
        self.torch, self.device, self.names = torch, device, tuple(names)
        self.win = torch.hann_window(N_FFT, device=device)
        f = torch.arange(N_FFT // 2 + 1, device=device) * RATE / N_FFT
        lo = torch.log2(torch.clamp(f, min=20.0))
        c = torch.arange(math.log2(60), math.log2(20000), 1 / 3, device=device)
        w = torch.clamp(1 - (lo[None] - c[:, None]).abs() * 3, min=0.0)
        w[0] = torch.where(lo < c[0], torch.ones_like(lo), w[0])
        w[-1] = torch.where(lo > c[-1], torch.ones_like(lo), w[-1])
        self.back = (w / w.sum(0).clamp(min=1e-6)).T        # bands -> bins
        self.norm = w / w.sum(1, keepdim=True).clamp(min=1e-6)

        def per(table, rest):
            return torch.tensor([table.get(n, rest) for n in self.names],
                                device=device)[:, None, None]
        self.k_tail, self.k_room, self.k_attack = per(TAIL, 0.8), per(ROOM, 7.0), per(ATTACK, 3.15)
        self.reset()

    def reset(self):
        self.up = None                  # level given back per band, smoothed

    def _mean(self, x, bins, frames):
        """Mean over [bins, frames] around every point of [k, bins, frames]."""
        return self.torch.nn.functional.avg_pool2d(
            x[:, None], (bins, frames), 1, (bins // 2, frames // 2),
            count_include_pad=False)[:, 0]

    def _tail(self, p):
        torch = self.torch
        e = 10 * torch.log10(self._mean(p, 3, 3) + 1e-12)
        past = torch.nn.functional.pad(e, (4, 0), mode="replicate").unfold(-1, 5, 1).amin(-1)
        # The peak since the last onset, forgotten at RELEASE_DB. Lifting every
        # note by 1000 dB more than the one before makes one running maximum of it.
        n = e.shape[-1]
        lift = (torch.arange(n, device=e.device, dtype=torch.float64) * RELEASE_DB * HOP / RATE
                + 1000.0 * torch.cumsum((e - past > ONSET_DB).double(), -1))
        peak = (torch.cummax(e.double() + lift, -1).values - lift).float()
        below = (peak - e - HOLD_DB).clamp(min=0.0)
        return self._mean(-MOST * torch.tanh(SLOPE * self.k_tail * below / MOST), 3, 3)

    def _room(self, z):
        torch = self.torch
        a, b = z[:, 0], z[:, 1]
        ll = self._mean(a.real ** 2 + a.imag ** 2, 5, 9)
        rr = self._mean(b.real ** 2 + b.imag ** 2, 5, 9)
        x = a * b.conj()
        alike = (self._mean(x.real, 5, 9) ** 2 + self._mean(x.imag, 5, 9) ** 2) / (ll * rr + 1e-14)
        # A part in one speaker only has nothing to be alike with: no hall.
        lone = 1 - torch.minimum(ll, rr) / (torch.maximum(ll, rr) + 1e-14)
        return -self.k_room * (1 - torch.maximum(alike, lone).clamp(0, 1)) ** 1.5

    def _attack(self, p):
        torch = self.torch
        e = 10 * torch.log10(self.norm @ p + 1e-10)
        past = torch.nn.functional.pad(e, (12, 0), mode="replicate").unfold(-1, 13, 1)[..., :-1].mean(-1)
        return self.back @ (self.k_attack * torch.tanh((e - past - 2.0).clamp(min=0.0) / 6.0))

    def delta(self, parts):
        """parts: [k, 2, n], one per name -> what full clarity adds to each."""
        torch = self.torch
        k, _, n = parts.shape
        z = torch.stft(parts.reshape(2 * k, n), N_FFT, HOP, window=self.win, return_complex=True)
        z = z.reshape(k, 2, *z.shape[1:])
        p = (z.real ** 2 + z.imag ** 2).sum(1)              # [k, bins, frames]
        g = self._tail(p) + self._room(z) + self._attack(p)
        b = torch.nn.functional.avg_pool1d(
            self.norm @ (p * 10 ** (g / 10)), 5, 1, 2, count_include_pad=False)
        share = b / (b.sum(0, keepdim=True) + 1e-12)
        g = g + (self.back @ (10 * SHARP * torch.log10(share + 1e-3))).clamp(min=-MOST)
        y = z * 10 ** (g / 20)[:, None]

        def level(s):
            s = s.sum(0)
            return self.norm @ (s.real ** 2 + s.imag ** 2).sum(0).mean(1)
        up = (10 * torch.log10((level(z) + 1e-9) / (level(y) + 1e-9))).clamp(*BACK_DB)
        self.up = up if self.up is None else 0.7 * self.up + 0.3 * up
        y = y * 10 ** ((self.back @ self.up) / 20)[:, None] - z
        return torch.istft(y.reshape(2 * k, *y.shape[2:]), N_FFT, HOP,
                           window=self.win, length=n).reshape(k, 2, n)
