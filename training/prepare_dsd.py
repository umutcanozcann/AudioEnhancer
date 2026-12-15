"""DSD (DSF) kayitlari -> 2. tur egitim/dogrulama verisi.

    python training/prepare_dsd.py [--workers 3]

Ne yapar:
  * Her DSF ffmpeg'in DSD cozucusuyla kendi hizinda cozulur ve soxr 28-bit
    hassasiyetle DOGRUDAN 44.1 kHz'e indirilir (arada kayipli adim yok).
    176.4 kHz'de egitim yapilmaz: Apollo'nun agirliklari 44.1 kHz'e kilitli
    (bant yapisi ornekleme hizindan turetiliyor) ve olcumde 22 kHz ustu
    enerjinin ~%0.001 oldugu, 60-88 kHz'de DSD gurultu sekillendirmesinin
    yukseldigi goruldu - o bantta ogrenilecek muzik yok.
  * Tepe -1 dBFS'e normalize edilir (DSD kayitlari ~-14 dBFS tepeyle geliyor;
    stream_data'nin -45 dBFS sessizlik esigi MUSDB'deki gibi davransin).
  * Cikti: data/dsd44k/<train|val>/<ad>/mixture.wav  (float32, stream_data
    duzeniyle ayni).
  * Dogrulama parcalari icin data/val_pairs_klasik: prepare_data.process_track
    ile 10 sabit codec cifti + manifest.json (finetune ValPairs bicimi).

Ayrim (sizinti olmasin): dogrulama = egitimde hicbir bicimde gorulmeyen
kayitlar. Konusma kaydi ve Vivaldi "Kis - Largo"nun iki DSD64 kopyasi
cikarilir (albumdeki DSD256 hali egitimde kalir).

Ilerleme: "DSD islenen/toplam (%) ... kalan ~X dk" (olculen hizdan).
Var olan ciktilar atlanir (kaldigi yerden devam).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import degrade as D            # noqa: E402  (salt okunur kullanim)
import prepare_data as P       # noqa: E402  (salt okunur kullanim)

SOURCES = [os.path.expanduser(r"~\Downloads"), os.environ.get("AE_DSD_DIR", "")]
EXCLUDE = ["Spoken-Introduction",                       # konusma, muzik degil
           "07_Vivaldi_The-Four-Seasons-Winter-II",     # albumdeki 11'in DSD64 kopyasi
           "07. Vivaldi_The Four Seasons - Winter II"]  # ayni, starter pack
VAL = ["02_Shostakovich", "03_Barrios", "Marche du soldat"]
PEAK_DBFS = -1.0


def safe_name(path: str) -> str:
    n = os.path.splitext(os.path.basename(path))[0]
    n = re.sub(r"[^A-Za-z0-9]+", "_", n).strip("_")
    return n[:80]


def collect():
    files = []
    for root in SOURCES:
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith((".dsf", ".dff")):
                    p = os.path.join(dp, f)
                    if any(x in p for x in EXCLUDE):
                        continue
                    split = "val" if any(v in p for v in VAL) else "train"
                    files.append((p, split, safe_name(p)))
    return sorted(files, key=lambda t: (t[1], t[2]))


def convert(src: str, split: str, name: str, out_root: str) -> dict:
    tdir = os.path.join(out_root, split, name)
    dst = os.path.join(tdir, "mixture.wav")
    if os.path.exists(dst):
        info = sf.info(dst)
        return {"name": name, "split": split, "src": src, "frames": info.frames, "onceden": True}
    os.makedirs(tdir, exist_ok=True)
    ff = D.find_ffmpeg()
    fd, tmp = tempfile.mkstemp(suffix=".wav", dir=tdir)
    os.close(fd)
    try:
        cmd = [ff, "-hide_banner", "-v", "error", "-y", "-i", src,
               "-af", f"aresample={D.SR}:resampler=soxr:precision=28",
               "-ac", "2", "-c:a", "pcm_f32le", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg: {r.stderr.strip()[:300]}")
        x, sr = sf.read(tmp, dtype="float32", always_2d=True)
        if sr != D.SR:
            raise RuntimeError(f"{sr} Hz cikti (44100 bekleniyordu)")
        peak_in = float(np.abs(x).max())
        if peak_in <= 0:
            raise RuntimeError("sessiz dosya")
        x = (x / peak_in * 10 ** (PEAK_DBFS / 20)).astype(np.float32)
        sf.write(dst + ".tmp.wav", x, D.SR, subtype="FLOAT")
        os.replace(dst + ".tmp.wav", dst)
        return {"name": name, "split": split, "src": src, "frames": int(len(x)),
                "peak_in_dbfs": round(20 * np.log10(peak_in), 2),
                "sure_dk": round(len(x) / D.SR / 60, 2)}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "dsd44k"))
    ap.add_argument("--val-out", default=os.path.join(ROOT, "data", "val_pairs_klasik"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    files = collect()
    total = len(files)
    nv = sum(1 for f in files if f[1] == "val")
    print(f"BASLADI dsd_dosyasi={total} (egitim={total-nv}, dogrulama={nv}) isci={a.workers}",
          flush=True)
    for p, s, n in files:
        print(f"  [{s:5}] {n}", flush=True)

    recs, t0, done = [], time.monotonic(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(convert, p, s, n, a.out): n for p, s, n in files}
        for f in as_completed(futs):
            try:
                recs.append(f.result())
            except Exception as e:
                print(f"HATA {futs[f]}: {e}", flush=True)
            done += 1
            el = time.monotonic() - t0
            print(f"DSD {done}/{total} (%{100*done/total:.0f}) gecen {el/60:.1f} dk "
                  f"kalan ~{el/done*(total-done)/60:.0f} dk", flush=True)

    # --- klasik dogrulama ciftleri (10 sabit codec) ---
    vals = sorted((r for r in recs if r["split"] == "val"), key=lambda r: r["name"])
    os.makedirs(os.path.join(a.val_out, "clean"), exist_ok=True)
    for c in D.CODECS:
        os.makedirs(os.path.join(a.val_out, c), exist_ok=True)
    manifest = {"sr": D.SR, "codecs": list(D.CODECS), "tracks": []}
    for i, r in enumerate(vals, 1):
        rec = P.process_track(os.path.join(a.out, "val", r["name"]), r["name"], a.val_out)
        rec["split"] = "val"
        bad = [c for c, v in rec["codecs"].items() if not v.get("ok")]
        manifest["tracks"].append(rec)
        print(f"DOGRULAMA_CIFTI {i}/{len(vals)} {r['name']} "
              f"{'elenen codec: ' + str(bad) if bad else 'tum codecler tamam'}", flush=True)
    json.dump(manifest, open(os.path.join(a.val_out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    json.dump(sorted(recs, key=lambda r: (r["split"], r["name"])),
              open(os.path.join(a.out, "kaynaklar.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tr = [r for r in recs if r["split"] == "train"]
    tr_min = sum(r["frames"] for r in tr) / D.SR / 60
    va_min = sum(r["frames"] for r in vals) / D.SR / 60
    print(f"BITTI egitim={len(tr)} parca {tr_min:.1f} dk | dogrulama={len(vals)} parca "
          f"{va_min:.1f} dk -> {a.out} , {a.val_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
