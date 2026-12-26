"""How far back an instrument stands in the recording itself.

A recording does not say it, but it can be heard: what stands far away comes with
more of the room. ``measure`` looks at 20 s of one separated instrument: how the
sound falls after an attack, how far the gaps between notes fill up, and whether
left and right still agree in the tail as they do in the attack (a wide recording
disagrees in both, a room only in the tail). ``Trees`` turns that into a clarity
in dB (sound of the first 50 ms against all that follows). The trees were learnt
from dry recordings placed in measured halls (tools/derinlik; the sources are named
in THIRD-PARTY-LICENSES.md).

It only looks: nothing here changes the sound.
"""

from __future__ import annotations

import collections
import os
import threading

import numpy as np
from scipy.signal import stft

# A guess, and shown only when asked for: in the trials with the app's own separators
# (tools/derinlik/OLCUT.md) front/back was right 87 times in 100, but it had an
# answer for only a third of the pairs.

FS, N, H = 16000, 512, 128
EDGES = [250, 500, 1000, 2000, 4000, 7000]
LAGS = [2, 4, 8, 12, 19, 25, 38, 50, 75]            # frames of 8 ms after an attack
Q = [5, 10, 25, 50, 75, 90]
NAMES = []


def measure(x):
    out, names = [], []
    def put(n, v): names.append(n); out.append(float(v))
    x = np.asarray(x, np.float32)
    f, _, Z = stft(x.T, FS, nperseg=N, noverlap=N - H, boundary=None, padded=False)
    L, R = Z
    P = np.abs(L) ** 2 + np.abs(R) ** 2
    C = 2 * L * R.conj()
    cuts = [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(EDGES, EDGES[1:])]
    tot = 10 * np.log10(P[(f >= 250) & (f < 7000)].sum(0) + 1e-13)
    top = np.percentile(tot, 95)
    for b, idx in enumerate(cuts):
        p = P[idx].sum(0); e = 10 * np.log10(p + 1e-13)
        t95 = np.percentile(e, 95); on = e > t95 - 60
        put(f"rel{b}", t95 - top)
        good = on.sum() > 100 and t95 > top - 45
        if not good:
            for n in ([f"dyn{b}_{q}" for q in Q] + [f"fall{b}_{q}" for q in Q] + [f"lag{b}_{k}" for k in LAGS]
                      + [f"mod{b}_{k}" for k in range(5)] + [f"coh{b}_{k}" for k in "alwd"] + [f"n{b}", f"flat{b}", f"stick{b}"]):
                put(n, np.nan)
            continue
        ee = np.maximum(e, t95 - 60)
        for q in Q: put(f"dyn{b}_{q}", np.percentile(ee, q) - t95)
        # free falls: a smoothed envelope that keeps going down for 80 ms
        s = np.convolve(ee, np.ones(3) / 3, "same"); d = np.diff(s); fall = []; i = 0
        while i < len(d):
            j = i
            while j < len(d) and d[j] < 0: j += 1
            if j - i >= 10 and s[i] > t95 - 25: fall.append((s[i] - s[j]) / ((j - i) * H / FS))
            i = j + 1
        for q in Q: put(f"fall{b}_{q}", np.log(np.percentile(fall, q)) if len(fall) >= 5 else np.nan)
        # after attacks: level against the peak
        rise = s[4:] - s[:-4]; pk = []
        for i in np.flatnonzero((rise > 5) & (rise >= np.roll(rise, 1)) & (rise > np.roll(rise, -1))):
            m = i + 2 + int(np.argmax(e[i + 2:i + 10])) if i + 10 < len(e) else None
            if m and e[m] > t95 - 22 and m + LAGS[-1] < len(e) and (not pk or m - pk[-1] > 6): pk.append(m)
        nxt = np.array(pk[1:] + [10 ** 9]) if pk else np.zeros(0)
        for k in LAGS:
            v = [e[m + k] - e[m] for m, n in zip(pk, nxt) if n - m > k + 3]    # before the next attack
            put(f"lag{b}_{k}", np.median(v) if len(v) >= 4 else np.nan)
        # how lively the envelope is, by speed
        a = np.sqrt(p); a = a / (a.mean() + 1e-12); S = np.abs(np.fft.rfft((a - a.mean()) * np.hanning(len(a)))) ** 2
        w = np.fft.rfftfreq(len(a), H / FS)
        for k, (u, v) in enumerate(((.5, 2), (2, 5), (5, 10), (10, 20), (20, 45))):
            put(f"mod{b}_{k}", np.log10(S[(w >= u) & (w < v)].sum() / len(a) ** 2 * 100 + 1e-6))
        # agreement of left and right at attacks, in the tails, overall
        def coh(t):
            if len(t) < 12: return np.nan
            c = C[np.ix_(idx, t)].sum(1); q = P[np.ix_(idx, t)].sum(1)
            # frames weighted alike, otherwise the loud ones decide everything
            g = 1 / (p[t] + 1e-13)
            c = (C[np.ix_(idx, t)] * g).sum(1); l = (np.abs(L[np.ix_(idx, t)]) ** 2 * g).sum(1); r = (np.abs(R[np.ix_(idx, t)]) ** 2 * g).sum(1)
            return float(np.average(np.abs(c) / 2 / np.sqrt(l * r + 1e-20), weights=q))
        att = np.array(sorted({m + k for m in pk for k in (-1, 0, 1)}), int)
        late = np.array([t for t in range(1, len(e) - 1) if on[t] and d[t - 1] < 0 and e[t] < t95 - 12 and s[t] < s[max(0, t - 12)] - 3], int)
        ca, cl, cw = coh(att), coh(late), coh(np.flatnonzero(on))
        for n, v in zip("alwd", (ca, cl, cw, cl - ca)): put(f"coh{b}_{n}", v)
        put(f"n{b}", len(pk) / (len(e) * H / FS))
        Pi = P[np.ix_(idx, np.flatnonzero(e > t95 - 20))] + 1e-13
        put(f"flat{b}", np.mean(np.log(Pi).mean(0) - np.log(Pi.mean(0))))
        # does each single frequency linger? (a room keeps old notes under new ones)
        lp = 10 * np.log10(P[idx] + 1e-13); lp = np.maximum(lp, lp.max() - 60)
        put(f"stick{b}", np.mean(np.percentile(lp, 95, 1) - np.percentile(lp, 20, 1)))
    if not NAMES: NAMES.extend(names)
    return np.array(out, np.float32)



class Trees:
    """Regression trees kept as plain arrays (depth_trees.npz)."""

    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "depth_trees.npz")
        with np.load(path, allow_pickle=False) as z:
            self.feature, self.limit, self.left, self.right, self.value = (
                z[k] for k in ("feature", "limit", "left", "right", "value"))

    def __call__(self, x) -> float:
        """Clarity in dB: the higher, the nearer."""
        x = np.where(np.isfinite(x), x, -999.0).astype(np.float64)
        rows = np.arange(len(self.feature))
        at = np.zeros(len(rows), dtype=np.int64)
        while True:                             # all trees go down one step at a time
            f = self.feature[rows, at]
            if (f < 0).all():
                break
            go = np.where(x[f] <= self.limit[rows, at], self.left[rows, at], self.right[rows, at])
            at = np.where(f < 0, at, go)
        return float(self.value[rows, at].sum())


APART = 1.5     # dB off the middle of the song's instruments to count as front or back


def stand(score: dict, was: dict) -> dict:
    """{name: clarity} -> {name: 0 back, 2 front}, against each other: whoever is
    called front and whoever is called back are 2 * APART apart. For those in between
    nothing is said: in the trials (tools/derinlik/OLCUT.md) "middle" was often wrong.
    One instrument alone has no place."""
    if len(score) < 2:
        return {}
    mid = float(np.median(list(score.values())))
    out = {}
    for name, v in score.items():
        z = was.get(name, 1)                    # who stands there leaves less easily
        z = (2 if v - mid > APART - (0.5 if z == 2 else 0.0) else
                     0 if mid - v > APART - (0.5 if z == 0 else 0.0) else 1)
        if z != 1:
            out[name] = z
    return out


# For these nothing is said: a voice was not among the trials, a bass has too little
# sound where the room is heard, and the remainder is a mixture.
UNTRIED = {"vocals", "bass", "double-bass", "other", ""}


class Watch:
    """Listens along in the model program, on a thread of its own."""

    HOLD_S = 20.0

    def __init__(self, rate: int, fixed):
        self.rate, self.fixed = int(rate), list(fixed)
        self.trees = Trees()
        self.kept = {}                          # name -> last 20 s at 16 kHz
        self.fresh = collections.Counter()      # name -> samples since it was judged
        self.score = {}                         # name -> clarity, smoothed
        self.result = {}                        # name -> 0 back, 2 front, or absent
        self.todo = collections.deque(maxlen=6)
        self.more = threading.Event()
        self.closed = False
        threading.Thread(target=self._run, daemon=True, name="depth").start()

    def feed(self, stems, names):
        """stems [n, 2 * stems] of one window; names of the slots after ``fixed``."""
        if len(stems):
            self.todo.append((stems, list(names)))
            self.more.set()

    def close(self):
        self.closed = True
        self.more.set()

    def _run(self):
        while not self.closed:
            self.more.wait()
            self.more.clear()
            while self.todo and not self.closed:
                try:
                    self._take(*self.todo.popleft())
                except Exception:  # noqa: BLE001 - a guess must never stop the music
                    import traceback
                    traceback.print_exc()

    def _take(self, stems, names):
        import soxr
        names = self.fixed + names
        for i, name in enumerate(names):
            if name in UNTRIED:
                continue
            x = stems[:, 2 * i:2 * i + 2]
            if float(np.sqrt(np.mean(x[::7] ** 2))) < 1e-3:
                continue                        # rests: the last answer stays
            y = soxr.resample(x, self.rate, FS, quality="MQ").astype(np.float32)
            old = self.kept.get(name)
            y = y if old is None else np.concatenate((old, y))
            self.kept[name] = y[-int(self.HOLD_S * FS):]
            self.fresh[name] += len(stems) * FS // self.rate
        due = [n for n in self.kept if n in names and self.fresh[n] >= 2 * FS
               and len(self.kept[n]) >= 12 * FS]
        # The longest waiting first, three a window: that is little work at a time.
        for name in sorted(due, key=lambda n: -self.fresh[n])[:3]:
            self.fresh[name] = 0
            v, old = self.trees(measure(self.kept[name])), self.score.get(name)
            self.score[name] = v if old is None else 0.6 * old + 0.4 * v
        for name in [n for n in self.kept if n not in names]:
            self.fresh[name] -= len(stems) * FS // self.rate
            if self.fresh[name] < -120 * FS:    # gone for two minutes
                for d in (self.kept, self.fresh, self.score):
                    d.pop(name, None)
        self.result = stand({n: v for n, v in self.score.items() if n in names}, self.result)
