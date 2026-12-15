"""1. tur bitince 2. turu baslatan zincir (zamanlanmis gorevden pythonw ile).

    pythonw training/tur2_zincir.py            # gercek calisma (gorev bunu calistirir)
    python  training/tur2_zincir.py --dry-run  # yalniz tespit + GPU hesabi, bekleme/baslatma yok

Akis (her adim runs/apollo_ft_r2/zincir.log'a zaman damgasiyla yazilir):
  1. 1. tur surecini bekler (komut satirinda training\\finetune.py; finetune_r2
     haric). --start-wait dk icinde gorunmezse (hic baslamadi ya da cok cabuk
     bitti) bunu gunluge yazip devam eder; 2. tur o durumda 1. tur ciktisi
     varsa ondan, yoksa orijinal Apollo'dan baslar (finetune_r2 kendisi secer).
  2. 1. tur calistikca bekler; 15 dk'da bir 1. turun son EGITIM satirini yazar.
  3. 1. tur bitince nasil bittigini (BITTI / hata) gunluge yazar.
  4. GPU'yu olcer: bos VRAM - 1 GB pay >= --need-gb olana kadar en fazla
     --gpu-wait dk bekler. AudioEnhancer acik ve GPU tutuyorsa ona dokunmaz;
     2. tura yalniz bos kalan kadar VRAM tavani verir (Windows'ta tasan VRAM
     RAM'e kayip OOM vermeyebildigi icin). Yer acilmazsa 2. turu baslatmaz.
  5. 2. turu ikinci_tur_baslat.cmd ile ayni argumanlarla calistirir ve bitmesini bekler.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PYW = os.path.join(sys.exec_prefix, "pythonw.exe")
R1_LOG = os.path.join(ROOT, "runs", "apollo_ft", "egitim.log")
R2_DIR = os.path.join(ROOT, "runs", "apollo_ft_r2")
LOG = os.path.join(R2_DIR, "zincir.log")
R1_PAT = re.compile(r"training[\\/]+finetune\.py", re.I)


def log(msg: str, dry: bool):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    if dry:
        print(line, flush=True)
        return
    os.makedirs(R2_DIR, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def round1_pids() -> list[int]:
    pids = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except (psutil.Error, TypeError):
            continue
        if R1_PAT.search(cl) and "finetune_r2" not in cl and "tur2_zincir" not in cl:
            pids.append(p.info["pid"])
    return pids


def last_line(path: str, prefix: tuple[str, ...]) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [l.rstrip() for l in f if l.startswith(prefix)]
        return lines[-1][:220] if lines else "(yok)"
    except OSError:
        return "(gunluk yok)"


def gpu_free_gb() -> tuple[float, float, float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, creationflags=0x08000000).stdout.strip().splitlines()[0]
    total, used = (float(v) for v in out.split(","))
    return total / 1024, used / 1024, (total - used) / 1024 - 1.0


def round2_cmd(vram_gb: float) -> list[str]:
    return [PYW, os.path.join(HERE, "finetune_r2.py"),
            "--musdb", os.path.join(ROOT, "data", "musdb18hq"),
            "--dsd", os.path.join(ROOT, "data", "dsd44k"),
            "--val-pairs", os.path.join(ROOT, "data", "val_pairs"),
            "--val-pairs2", os.path.join(ROOT, "data", "val_pairs_klasik"),
            "--init-dir", os.path.join(ROOT, "runs", "apollo_ft"),
            "--out", R2_DIR, "--max-hours", "8", "--vram-gb", f"{vram_gb:.1f}",
            "--log", os.path.join(R2_DIR, "egitim.log")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--start-wait", type=float, default=30, help="1. turun gorunmesi icin dk")
    ap.add_argument("--gpu-wait", type=float, default=120, help="GPU'nun bosalmasi icin dk")
    ap.add_argument("--need-gb", type=float, default=16.0, help="2. tur icin gereken bos VRAM")
    a = ap.parse_args()
    dry = a.dry_run

    log("ZINCIR basladi - 1. tur bekleniyor", dry)
    t0 = time.monotonic()
    seen = bool(round1_pids())
    while not seen and not dry and time.monotonic() - t0 < a.start_wait * 60:
        time.sleep(30)
        seen = bool(round1_pids())
    log(f"1. tur sureci {'GORULDU pid=' + str(round1_pids()) if seen else 'GORULMEDI'} "
        f"({(time.monotonic()-t0)/60:.1f} dk)", dry)

    last_beat = time.monotonic()
    while seen and not dry and round1_pids():
        time.sleep(60)
        if time.monotonic() - last_beat > 900:
            log(f"1. tur suruyor: {last_line(R1_LOG, ('EGITIM', 'DOGRULAMA'))}", dry)
            last_beat = time.monotonic()
    log(f"1. tur bitti/yok. Son durum: {last_line(R1_LOG, ('BITTI', 'Traceback', 'BEKCI', 'EGITIM'))}", dry)
    log(f"1. tur cikti: best_model.bin "
        f"{'VAR' if os.path.exists(os.path.join(ROOT, 'runs', 'apollo_ft', 'best_model.bin')) else 'YOK'}"
        f" -> 2. tur {'ondan' if os.path.exists(os.path.join(ROOT, 'runs', 'apollo_ft', 'best_model.bin')) else 'orijinal Apollodan'} baslayacak", dry)

    if not dry:
        time.sleep(30)                      # surucunun bellegi birakmasi icin
    t1 = time.monotonic()
    while True:
        total, used, free = gpu_free_gb()
        if free >= a.need_gb or dry or time.monotonic() - t1 > a.gpu_wait * 60:
            break
        log(f"GPU dolu: kullanilan {used:.1f}/{total:.1f} GB, bos(paysiz) {free:.1f} GB < "
            f"{a.need_gb} GB - bekleniyor", dry)
        time.sleep(60)
    vram = min(23.0, free)
    log(f"GPU: kullanilan {used:.1f}/{total:.1f} GB -> 2. tur VRAM tavani {vram:.1f} GB", dry)
    if free < a.need_gb:
        log(f"IPTAL: {a.gpu_wait:.0f} dk icinde {a.need_gb} GB bos VRAM olmadi, 2. tur BASLATILMADI", dry)
        return 2

    cmd = round2_cmd(vram)
    if dry:
        log("KURU CALISMA - baslatilacak komut:\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd), dry)
        return 0
    log("2. tur BASLATILIYOR", dry)
    rc = subprocess.run(cmd, cwd=ROOT, creationflags=0x08000000).returncode
    log(f"2. tur bitti, cikis kodu={rc}. Son durum: "
        f"{last_line(os.path.join(R2_DIR, 'egitim.log'), ('BITTI', 'Traceback', 'BEKCI'))}", dry)
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as e:
        log(f"ZINCIR HATASI: {type(e).__name__}: {e}", "--dry-run" in sys.argv)
        raise
