"""Anlik (on-the-fly) egitim ornegi ureticisi - en kaliteli tarif.

Her ornek:
  * %50 gercek mastering'li karisim (mixture.wav) - gercek yayinlar boyle;
    %50 ayni sarkinin 1-4 kanalinin (bass/drums/other/vocals) rastgele
    kazanclarla yeniden karisimi - Apollo'nun orijinal tarifindeki cesitlilik.
  * Rastgele codec ailesi ve SUREKLI rastgele bitrate:
      Opus 48-192k (%35, YouTube) · AAC-LC 80-256k (%30) ·
      Vorbis q1-q7 (%25, Spotify) · MP3 96-192k (%10, radyo)
  * 3 s hedef + iki yanda 0.5 s dolgu kodlanir, hizalanir, ortadaki 3 s
    alinir: codec'in akis basi/sonu etkileri ornege girmez.
  * Temiz ve bozuk ikisi de 20 Hz HP (Opus infrasonik reddi).
  * Hizalama korelasyonu < 0.9 olan ornek atilir ve sayilir.

Dogrulama icin degil: dogrulama sabit, onceden hazirlanmis ciftlerle yapilir.
"""
from __future__ import annotations

import os
import queue
import random
import threading

import numpy as np
import soundfile as sf

import degrade as D

SR = D.SR
STEMS = ("bass", "drums", "other", "vocals")
VAL_TRACKS = 10       # prepare_data.py ile ayni: test bolumunun ilk 10 sarkisi


def track_lists(musdb_root: str):
    train, val = [], []
    for split in ("train", "test"):
        root = os.path.join(musdb_root, split)
        names = sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)))
        for i, n in enumerate(names):
            (val if (split == "test" and i < VAL_TRACKS) else train).append(os.path.join(root, n))
    return train, val


def random_codec(rng: random.Random):
    fam = rng.choices(["opus", "aac", "vorbis", "mp3"], weights=[35, 30, 25, 10])[0]
    if fam == "opus":
        k = rng.randint(48, 192)
        return f"opus{k}", ["-c:a", "libopus", "-b:a", f"{k}k", "-vbr", "on"], "ogg"
    if fam == "aac":
        k = rng.randint(80, 256)
        return f"aac{k}", ["-c:a", "aac", "-b:a", f"{k}k"], "adts"
    if fam == "vorbis":
        q = rng.randint(1, 7)
        return f"vorbis_q{q}", ["-c:a", "libvorbis", "-q:a", str(q)], "ogg"
    k = rng.choice([96, 112, 128, 160, 192])
    return f"mp3_{k}", ["-c:a", "libmp3lame", "-b:a", f"{k}k"], "mp3"


class StreamData:
    def __init__(self, tracks: list[str], seg_s: float = 3.0, pad_s: float = 0.5,
                 p_mixture: float = 0.5):
        self.tracks = tracks
        self.seg = int(seg_s * SR)
        self.pad = int(pad_s * SR)
        self.p_mix = p_mixture
        self.frames = {t: sf.info(os.path.join(t, "mixture.wav")).frames for t in tracks}
        self.rejected = 0
        self.made = 0

    def _read(self, path, start, n):
        x, _ = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
        return x

    def sample(self, rng: random.Random):
        win = self.seg + 2 * self.pad
        for _ in range(30):
            t = rng.choice(self.tracks)
            if self.frames[t] <= win:
                continue
            s = rng.randrange(0, self.frames[t] - win)
            if rng.random() < self.p_mix:
                x = self._read(os.path.join(t, "mixture.wav"), s, win)
            else:
                k = rng.randint(1, 4)
                chosen = rng.sample(STEMS, k)
                x = None
                for st in chosen:
                    y = self._read(os.path.join(t, st + ".wav"), s, win)
                    y = y * 10 ** (rng.uniform(-6, 6) / 20)
                    x = y if x is None else x[:len(y)] + y[:len(x)]
            if x is None or len(x) < win:
                continue
            x = D.highpass20(x)
            centre = x[self.pad:self.pad + self.seg]
            if 20 * np.log10(np.sqrt(np.mean(centre ** 2)) + 1e-9) < -45:
                continue
            # gercekci yayin seviyesi: tepe -9..-0.5 dBFS
            peak = np.abs(x).max() + 1e-9
            x = (x / peak * 10 ** (rng.uniform(-9, -0.5) / 20)).astype(np.float32)
            name, enc, fmt = random_codec(rng)
            try:
                y = D.encode_decode_raw(x, enc, fmt)
            except Exception:
                self.rejected += 1
                continue
            y, lag, _ = D.align(x, y, max_lag=4096)
            y = D.highpass20(y)
            cl = x[self.pad:self.pad + self.seg]
            dg = y[self.pad:self.pad + self.seg]
            c = float(np.corrcoef(cl.mean(1), dg.mean(1))[0, 1])
            if not np.isfinite(c) or c < 0.9:
                self.rejected += 1
                continue
            m = max(np.abs(cl).max(), np.abs(dg).max())
            if m > 1:
                cl, dg = cl / m, dg / m
            self.made += 1
            return cl.T.copy(), dg.T.copy(), name                     # [2, T]
        raise RuntimeError("30 denemede ornek uretilemedi")


def start_producers(ds: StreamData, n_threads: int, seed: int, depth: int = 24):
    q: queue.Queue = queue.Queue(maxsize=depth)

    def run(i):
        rng = random.Random(seed * 1000 + i)
        while True:
            q.put(ds.sample(rng))
    for i in range(n_threads):
        threading.Thread(target=run, args=(i,), daemon=True).start()
    return q
