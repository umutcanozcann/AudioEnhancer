"""2. tur veri ureticisi: MUSDB (1. turla birebir ayni tarif) + DSD klasik.

stream_data.py'ye DOKUNMAZ; onun StreamData sinifini iki kez kullanir:
  * MUSDB: 1. turdaki gibi %50 gercek karisim / %50 kanal yeniden karisimi
  * DSD (data/dsd44k/train): yalniz tam karisim (bu kayitlarin kanal ayrimi yok)

Her ornekte --p-extra olasilikla DSD'den, kalaninda MUSDB'den cekilir. MUSDB'nin
kalmasi 2. turun pop/rock basarisini unutmamasi icin (tekrar ile korunma).
Sessiz klasik pasajlar 30 denemede ornek veremezse ornek MUSDB'den alinir; bu
sayilir ama uretici is parcacigi olmez (aksi halde kuyruk bosalip egitim durur).
"""
from __future__ import annotations

import os
import random

import stream_data as S


def dsd_tracks(root: str, split: str = "train") -> list[str]:
    d = os.path.join(root, split)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, n) for n in os.listdir(d)
                  if os.path.isfile(os.path.join(d, n, "mixture.wav")))


class MixedData:
    def __init__(self, musdb_tracks: list[str], extra_tracks: list[str],
                 seg_s: float = 3.0, p_extra: float = 0.25):
        self.musdb = S.StreamData(musdb_tracks, seg_s=seg_s)
        self.extra = (S.StreamData(extra_tracks, seg_s=seg_s, p_mixture=1.0)
                      if extra_tracks else None)
        self.p_extra = p_extra if extra_tracks else 0.0
        self.extra_made = 0
        self.extra_fallback = 0

    @property
    def made(self) -> int:
        return self.musdb.made + (self.extra.made if self.extra else 0)

    @property
    def rejected(self) -> int:
        return self.musdb.rejected + (self.extra.rejected if self.extra else 0)

    def sample(self, rng: random.Random):
        if self.extra is not None and rng.random() < self.p_extra:
            try:
                r = self.extra.sample(rng)
                self.extra_made += 1
                return r
            except RuntimeError:
                self.extra_fallback += 1
        return self.musdb.sample(rng)


start_producers = S.start_producers
