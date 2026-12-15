"""Paralel, kaldigi yerden devam eden HTTP Range indirici.

    python tools/download_dataset.py URL HEDEF_DOSYA [--conns 6] [--chunk-mb 64] [--md5 HASH]

* Dosya bastan tam boyutta ayrilir; her parca kendi ofsetine yazilir (sonda
  birlestirme yok).
* Biten parcalar HEDEF.state.json'a yazilir; yeniden calistirinca yalniz
  eksik parcalar indirilir.
* 10 sn'de bir ilerleme satiri: "ILERLEME islenen/toplam GB (%) hiz kalan".
* Bitince boyut ve (verildiyse) md5 dogrulanir: "BITTI ..." ya da "HATA ...".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

UA = {"User-Agent": "AudioEnhancer-dataset-fetch/1.0"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("dest")
    ap.add_argument("--conns", type=int, default=6)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--md5", default="")
    a = ap.parse_args()

    head = requests.head(a.url, allow_redirects=True, headers=UA, timeout=30)
    total = int(head.headers["Content-Length"])
    chunk = a.chunk_mb * 1024 * 1024
    n = (total + chunk - 1) // chunk
    state_path = a.dest + ".state.json"
    done = set()
    if os.path.exists(state_path) and os.path.exists(a.dest):
        done = set(json.load(open(state_path))["done"])
    if not os.path.exists(a.dest) or os.path.getsize(a.dest) != total:
        with open(a.dest, "wb") as f:
            f.truncate(total)
        done = set()

    lock = threading.Lock()
    got = {"bytes": sum(min(chunk, total - i * chunk) for i in done)}
    t0, b0 = time.monotonic(), got["bytes"]
    print(f"BASLADI toplam={total/1e9:.2f} GB parca={n} hazir={len(done)} "
          f"baglanti={a.conns}", flush=True)

    def fetch(i: int):
        start = i * chunk
        end = min(total, start + chunk) - 1
        for attempt in range(8):
            try:
                written = 0
                with requests.get(a.url, headers={**UA, "Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=60) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    with open(a.dest, "r+b") as f:
                        f.seek(start)
                        for buf in r.iter_content(1024 * 1024):
                            f.write(buf)
                            written += len(buf)
                            with lock:
                                got["bytes"] += len(buf)
                if written != end - start + 1:
                    raise RuntimeError(f"eksik parca {written}/{end-start+1}")
                with lock:
                    done.add(i)
                    json.dump({"done": sorted(done)}, open(state_path, "w"))
                return
            except Exception as e:
                with lock:
                    got["bytes"] -= written
                print(f"YENIDEN parca {i} deneme {attempt+1}: {e}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"parca {i} indirilemedi")

    stop = threading.Event()

    def report():
        while not stop.wait(10):
            with lock:
                b = got["bytes"]
            el = time.monotonic() - t0
            spd = (b - b0) / el if el > 0 else 0
            eta = (total - b) / spd if spd > 0 else float("inf")
            print(f"ILERLEME {b/1e9:.2f}/{total/1e9:.2f} GB (%{100*b/total:.1f}) "
                  f"hiz {spd/1e6:.1f} MB/s kalan ~{eta/60:.0f} dk", flush=True)

    threading.Thread(target=report, daemon=True).start()
    todo = [i for i in range(n) if i not in done]
    with ThreadPoolExecutor(a.conns) as ex:
        list(ex.map(fetch, todo))
    stop.set()

    size = os.path.getsize(a.dest)
    if size != total or len(done) != n:
        print(f"HATA boyut {size} != {total} ya da parca eksik ({len(done)}/{n})", flush=True)
        return 1
    if a.md5:
        print("MD5 hesaplaniyor...", flush=True)
        h = hashlib.md5()
        with open(a.dest, "rb") as f:
            for buf in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(buf)
        if h.hexdigest() != a.md5.lower().replace("md5:", ""):
            print(f"HATA md5 {h.hexdigest()} != {a.md5}", flush=True)
            return 1
        print(f"MD5 OK {h.hexdigest()}", flush=True)
    os.remove(state_path)
    el = time.monotonic() - t0
    print(f"BITTI {total/1e9:.2f} GB, {el/60:.1f} dk, ort {(total-b0)/el/1e6:.1f} MB/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
