"""Takes out the hiss the generative model adds between the notes.

FlashSR fills the treble with something noise-like, also where nothing plays:
measured on three songs (24 Dec 2026), the floor between the notes at 12-23 kHz
was 4-20 dB above the lossless recording. The input tells what belongs there:
its level in every band and moment. So this compares the restored sound with
the input, band by band, and only ever turns the restored sound down:

* while a band is loud, the treble the model added stays as it is;
* the further the input falls towards its floor, the less may be added, until
  in the gaps the restored sound is as quiet as the input;
* where the input has no treble at all (above the codec's cutoff), the rhythm
  of the highest band that has some is used;
* where the input is digitally silent, the output is silent.

Recordings bring hiss of their own: tape, microphones, noise-shaped dither. It
stands still while the music moves, so its level is learned for every bin from
the quieter moments, and what does not rise above it is turned down by up to
``NOISE_CUT`` dB. Steady tones stand out from their neighbours and are kept; a
"floor" that is too loud to be hiss is taken for music and left alone.

Nothing below ``F_LOW`` (``NOISE_LOW`` for the recording's hiss) is touched, digital silence excepted. The gain is
computed for the whole mix and applied to every instrument alike, so their sum
is exactly the cleaned mix. It looks at whole windows, so it opens before an
attack, not after it.
"""

from __future__ import annotations

import math

RATE = 48000
N_FFT, HOP = 1024, 256              # 21 ms windows, a gain every 5.3 ms
F_LOW, F_FULL = 3000.0, 5000.0      # fades in between these
RANGE_DB = (-7.0, -22.0)            # input below its loud level: all / nothing added
EMPTY_DB = -112.0                   # a band this quiet carries nothing
MAX_CUT = 48.0
NOISE_LOW, NOISE_FULL = 1500.0, 3000.0
NOISE_CUT = 26.0
NOISE_DB = (-60.0, -50.0)           # hiss this loud (total, dBFS): removed / left alone
STILL_DB = (2.0, 4.0)               # how much hiss / music moves in quiet moments
SNR_DB = (3.0, 8.0)                 # above the floor: still hiss / music
SILENT = 2e-5                       # -94 dBFS: digital silence


class Dehiss:
    def __init__(self, torch, device):
        self.torch, self.device = torch, device
        self.win = torch.hann_window(N_FFT, device=device)
        f = torch.arange(N_FFT // 2 + 1, device=device) * RATE / N_FFT
        edges = [2500.0]
        while edges[-1] < 24000:
            edges.append(edges[-1] * 2 ** 0.25)         # quarter octaves
        self.centres = [math.sqrt(a * b) for a, b in zip(edges, edges[1:])]
        w = []                                          # triangular bands
        logf = torch.log2(torch.clamp(f, min=1.0))
        for c in self.centres:
            w.append(torch.clamp(1 - (logf - math.log2(c)).abs() * 4, min=0.0))
        self.w = torch.stack(w)
        self.w[-1] = torch.where(f >= self.centres[-1], torch.ones_like(f), self.w[-1])
        self.back = self.w / self.w.sum(0).clamp(min=1e-6)      # band gains -> bins
        self.fade = ((f - F_LOW) / (F_FULL - F_LOW)).clamp(0, 1)
        self.nfade = ((f - NOISE_LOW) / (NOISE_FULL - NOISE_LOW)).clamp(0, 1)
        self.high = f >= 2000.0
        self.floors = []                                # of the last two windows
        self.noise_db = None                            # what was found, for display
        self.norm = self.w / self.w.sum(1, keepdim=True)

    def _stft(self, x):
        return self.torch.stft(x, N_FFT, HOP, window=self.win, return_complex=True)

    def _bands(self, spec):
        """Band levels in dB [bands, frames], both channels together."""
        p = (spec.real ** 2 + spec.imag ** 2).sum(0) / N_FFT ** 2
        return 10 * self.torch.log10(self.norm @ p + 1e-16)

    def _smooth(self, p, bins, frames):
        """Mean over [bins, frames] around every point."""
        return self.torch.nn.functional.avg_pool2d(
            p[None, None], (bins, frames), 1, (bins // 2, frames // 2),
            count_include_pad=False)[0, 0]

    def noise_gain(self, spec):
        """spec: the source -> gain in dB [bins, frames] against its own hiss."""
        torch = self.torch
        p = (spec.real ** 2 + spec.imag ** 2).sum(0)
        live = p.sum(0) > 1e-7                          # not digital silence
        if int(live.sum()) < 100:
            return torch.zeros_like(p)
        # The 10 % quietest moments; 1.35 makes up for looking at low values.
        low, mid = torch.quantile(self._smooth(p[:, live], 3, 9),
                                  torch.tensor([0.1, 0.4], device=p.device), dim=1)
        # Hiss stands still: its quiet and its middling moments are alike.
        moves = 10 * torch.log10((mid + 1e-15) / (low + 1e-15))
        moves = self._smooth(moves[:, None], 25, 1)[:, 0]
        still = ((STILL_DB[1] - moves) / (STILL_DB[1] - STILL_DB[0])).clamp(0, 1)
        floor = low * 1.35
        # Hiss is smooth over frequency. What sticks out is a tone: not hiss.
        near = torch.nn.functional.pad(floor[None, None], (12, 12), mode="reflect")[0, 0]
        floor = torch.minimum(floor, near.unfold(0, 25, 1).median(dim=1).values * 1.4)
        self.floors = self.floors[-1:] + [(floor, still)]
        floor = torch.stack([a for a, _ in self.floors]).amin(0)
        # Once found it stays found while the music gets busy, as long as it fits.
        still = torch.stack([b for _, b in self.floors]).amax(0)
        total = 2 * (floor * still)[self.high].sum() / (N_FFT * (self.win ** 2).sum())
        self.noise_db = float(10 * torch.log10(total + 1e-16))
        lo, hi = NOISE_DB
        depth = NOISE_CUT * min(1.0, max(0.0, (hi - self.noise_db) / (hi - lo)))
        if not depth:
            return torch.zeros_like(p)
        snr = 10 * torch.log10(self._smooth(p, 3, 5) / (floor[:, None] + 1e-12) + 1e-9)
        x = ((snr - SNR_DB[0]) / (SNR_DB[1] - SNR_DB[0])).clamp(0, 1)
        # Opens a little early and wide, so attacks and overtones stay whole.
        x = torch.nn.functional.max_pool2d(x[None, None], (3, 5), 1, (1, 2))[0, 0]
        x = self._smooth(x, 3, 5)
        x = x * x * (3 - 2 * x)
        return -depth * (1 - x) * (self.nfade * still)[:, None]

    def gain(self, src, out):
        """src, out: [2, n] of the same moment -> linear gain [bins, frames]."""
        torch = self.torch
        pool = torch.nn.functional.max_pool1d
        spec = self._stft(src)
        s, o = self._bands(spec), self._bands(self._stft(out))
        # Loud parts reach a little to both sides: attacks and tails stay whole.
        s_env = pool(s[None], 7, 1, 3)[0]
        o_env = torch.nn.functional.avg_pool1d(o[None], 5, 1, 2, count_include_pad=False)[0]
        s_loud = torch.quantile(s, 0.9, dim=1, keepdim=True)
        o_loud = torch.quantile(o, 0.9, dim=1, keepdim=True)
        rel = s_env - s_loud
        good = 0
        for b in range(len(self.centres)):              # bands without input
            if float(s_loud[b]) > EMPTY_DB and (b == 0 or float(s_loud[b]) > float(s_loud[good]) - 30):
                good = b
            else:
                rel[b] = rel[good]
        hi, lo = RANGE_DB
        x = ((rel - lo) / (hi - lo)).clamp(0, 1)
        x = x * x * (3 - 2 * x)
        added = (o_loud - s_loud).clamp(min=0.0)
        empty = torch.tensor([float(s_loud[b]) <= EMPTY_DB or b > good
                              for b in range(len(self.centres))], device=self.device)
        added = torch.where(empty[:, None], torch.full_like(added, 8.0), added)
        base = torch.where(empty[:, None], o_loud - 8.0 + rel, s_env)
        cut = (base + added * x + 1.0 - o_env).clamp(-MAX_CUT, 0.0)
        # Smooth in time without delaying the opening.
        cut = pool(cut[None], 3, 1, 1)[0]
        k = torch.tensor([1., 2., 3., 2., 1.], device=self.device)
        k = (k / k.sum())[None, None].expand(cut.shape[0], 1, -1)
        cut = torch.nn.functional.conv1d(
            torch.nn.functional.pad(cut[None], (2, 2), mode="replicate"), k,
            groups=cut.shape[0])[0]
        g_db = (self.back.T @ cut) * self.fade[:, None]
        g = 10 ** ((g_db + self.noise_gain(spec)) / 20)
        # Digital silence stays digital silence, at every frequency.
        peak = pool(src.abs().amax(0)[None, None], N_FFT, HOP, N_FFT // 2)[0, 0]
        quiet = peak < SILENT
        n = min(quiet.shape[0], g.shape[1])
        g[:, :n] = torch.where(quiet[None, :n], torch.zeros_like(g[:, :n]), g[:, :n])
        return g

    def apply(self, x, g):
        """x: [channels, n]; the same gain for all of them."""
        return self.torch.istft(self._stft(x) * g[None], N_FFT, HOP, window=self.win,
                                length=x.shape[-1])
