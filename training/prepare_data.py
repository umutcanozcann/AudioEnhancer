"""MUSDB18-HQ -> egitim ciftleri (temiz + 10 codec profiliyle bozulmus, hizali).

    python training/prepare_data.py --musdb data/musdb18hq --out data/pairs [--workers 4]

Cikti:
    data/pairs/clean/<sarki>.flac             20 Hz HP, 16-bit
    data/pairs/<codec>/<sarki>.flac           ayni uzunluk, ornek-dogru hizali
    data/pairs/manifest.json                  sarki listesi, bolum (train/val), gecikmeler, korelasyonlar
Ilerleme: "HAZIRLIK islenen/toplam (%) ... kalan ~X dk" (olculen hizdan).
Kaldigi yerden devam eder (var olan dosyalar atlanir). Hizalama korelasyonu
0.95'in altinda kalan cift elenir ve manifest'e "elendi" olarak yazilir.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degrade as D  # noqa: E402

VAL_TRACKS = 10          # test bolumunden ayrilan, egitimde hic gorulmeyen sarki sayisi
MIN_CORR = 0.95


def process_track(track_dir: str, name: str, out: str) -> dict:
    x, sr = sf.read(os.path.join(track_dir, "mixture.wav"), dtype="float32", always_2d=True)
    if sr != D.SR:
        raise ValueError(f"{name}: {sr} Hz (44100 bekleniyordu)")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = D.highpass20(x[:, :2])
    rec = {"name": name, "frames": int(len(x)), "codecs": {}}
    cpath = os.path.join(out, "clean", name + ".flac")
    if not os.path.exists(cpath):
        sf.write(cpath, np.clip(x, -1, 1), D.SR, subtype="PCM_16")
    for codec in D.CODECS:
        p = os.path.join(out, codec, name + ".flac")
        if os.path.exists(p):
            rec["codecs"][codec] = {"ok": True, "onceden": True}
            continue
        y, lag, _ = D.degrade(x, codec)
        y = D.highpass20(y)
        m = min(len(x), D.SR * 30)
        corr = float(np.corrcoef(x[:m].mean(1), y[:m].mean(1))[0, 1])
        ok = corr >= MIN_CORR
        rec["codecs"][codec] = {"lag": int(lag), "corr": round(corr, 5), "ok": ok}
        if ok:
            sf.write(p, np.clip(y, -1, 1), D.SR, subtype="PCM_16")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--musdb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-val", action="store_true",
                    help="yalniz dogrulama sarkilarini hazirla (anlik egitim modu icin)")
    a = ap.parse_args()

    jobs = []
    for split in ("train", "test"):
        root = os.path.join(a.musdb, split)
        names = sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)))
        for i, n in enumerate(names):
            part = "val" if (split == "test" and i < VAL_TRACKS) else "train"
            if a.only_val and part != "val":
                continue
            jobs.append((os.path.join(root, n), n, part))
    os.makedirs(os.path.join(a.out, "clean"), exist_ok=True)
    for c in D.CODECS:
        os.makedirs(os.path.join(a.out, c), exist_ok=True)

    total = len(jobs)
    print(f"BASLADI sarki={total} codec={len(D.CODECS)} isci={a.workers} "
          f"(val={sum(1 for j in jobs if j[2]=='val')})", flush=True)
    manifest = {"sr": D.SR, "codecs": list(D.CODECS), "tracks": []}
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_track, d, n, a.out): part for d, n, part in jobs}
        for f in as_completed(futs):
            try:
                rec = f.result()
                rec["split"] = futs[f]
                manifest["tracks"].append(rec)
                bad = [c for c, v in rec["codecs"].items() if not v.get("ok")]
                if bad:
                    print(f"ELENDI {rec['name']}: {bad}", flush=True)
            except Exception as e:
                print(f"HATA {e}", flush=True)
            done += 1
            el = time.monotonic() - t0
            eta = el / done * (total - done)
            print(f"HAZIRLIK {done}/{total} (%{100*done/total:.0f}) "
                  f"gecen {el/60:.1f} dk kalan ~{eta/60:.0f} dk", flush=True)
    manifest["tracks"].sort(key=lambda r: r["name"])
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("BITTI", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
