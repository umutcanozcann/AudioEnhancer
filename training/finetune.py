"""Apollo ince ayar - EN KALITELI tarif (tek RTX 3090, sinirli, gece calisir).

    python training/finetune.py --musdb data/musdb18hq --val-pairs data/val_pairs \\
        --out runs/apollo_ft [--max-hours 8] [--resume] [--quick] [--log runs/apollo_ft/egitim.log]

Tarif (her secim olcume dayaniyor, bkz. memory/audioenhancer-project.md):
  * 3 s parca (Apollo'nun orijinal tarifi), G'de gradient checkpointing:
    3 s checkpoint'siz 23 GB'a sigmiyordu; checkpoint'li batch 2 = 15.3 GB,
    2.11 s/mikro-adim.
  * batch 2 x gradyan biriktirme 4 = efektif batch 8 (orijinal: 8 GPU x 1).
  * Anlik veri (stream_data.py): %50 gercek karisim / %50 kanal yeniden
    karisimi, surekli rastgele bitrate Opus/AAC/Vorbis/MP3.
  * Taze diskriminator: ilk --warmup optimizer adiminda yalniz D egitilir.
  * G icin kosinus ogrenme hizi (lr-g -> lr-g-min), D sabit.
  * EMA agirliklar (--ema): dogrulama ve disa aktarim EMA ile yapilir.
  * Dogrulama: egitimde hic gorulmeyen 10 sarki x 10 codec, sabit klipler.
    Adim 0 = orijinal Apollo. Codec tabani (hic isleme yok) de raporlanir.
  * Erken durdurma (--patience) + saat siniri (--max-hours).

Kaynak sinirlari (kullanici kurali): VRAM tavani 23 GB (asilirsa OOM, RAM'e
tasmaz), surec RSS'i 6 GB'i gecerse kendini kapatir. Calisirken sistemin
uykuya gecmesi engellenir (SetThreadExecutionState), bitince birakilir.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import sys
import threading
import time
import types

import numpy as np
import psutil
import soundfile as sf
import torch
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
APOLLO_DIR = os.path.join(ROOT, "models", "apollo")
sys.path.insert(0, HERE)
SR = 44100
VRAM_LIMIT_GB = 23.0
RAM_LIMIT_GB = 6.0


# --------------------------------------------------------------------------- #
def guards():
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(VRAM_LIMIT_GB * 1e9 / total, 0.99), 0)
    proc = psutil.Process(os.getpid())

    def watch():
        while True:
            rss = proc.memory_info().rss / 1e9
            if rss > RAM_LIMIT_GB:
                print(f"BEKCI: RAM {rss:.1f} GB > {RAM_LIMIT_GB} GB -> kapatiliyor", flush=True)
                os._exit(3)
            time.sleep(1.0)
    threading.Thread(target=watch, daemon=True).start()
    return proc


def keep_awake(on: bool):
    """Egitim surerken sistem uykusunu engelle (ekran kapanabilir)."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def load_modules():
    if APOLLO_DIR not in sys.path:
        sys.path.insert(0, APOLLO_DIR)
    _orig = torch.load
    torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})
    try:
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            import look2hear.models as M
            from look2hear.discriminators.frequencydis import MultiFrequencyDiscriminator
            from look2hear.losses.gan_losses import MultiFrequencyDisLoss, MultiFrequencyGenLoss
            G = M.BaseModel.from_pretrain(os.path.join(APOLLO_DIR, "pytorch_model.bin"),
                                          sr=SR, win=20, feature_dim=256, layer=6)
    finally:
        torch.load = _orig
    D = MultiFrequencyDiscriminator(nch=2, window=[32, 64, 128, 256, 512, 1024, 2048])
    return G, D, MultiFrequencyGenLoss(eps=1e-8), MultiFrequencyDisLoss(eps=1e-8)


def enable_checkpointing(G):
    """G.net'in BSNet bloklarini egitimde checkpoint ile calistirir. Modul yapisi
    ve state_dict anahtarlari DEGISMEZ (forward ornek uzerinde degistirilir),
    bu yuzden disa aktarilan agirliklar uygulamaya oldugu gibi yuklenir."""
    seq = G.net

    def fwd(self, x):
        for m in self:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(m, x, use_reentrant=False)
            else:
                x = m(x)
        return x
    seq.forward = types.MethodType(fwd, seq)


# --------------------------------------------------------------------------- #
class ValPairs:
    def __init__(self, pairs_dir: str):
        m = json.load(open(os.path.join(pairs_dir, "manifest.json"), encoding="utf-8"))
        self.dir = pairs_dir
        self.items = [(t["name"], c, t["frames"]) for t in m["tracks"] if t["split"] == "val"
                      for c, v in t["codecs"].items() if v.get("ok")]
        if not self.items:
            raise RuntimeError("dogrulama cifti yok")

    def read(self, name, codec, start, n):
        cl, _ = sf.read(os.path.join(self.dir, "clean", name + ".flac"), start=start,
                        frames=n, dtype="float32", always_2d=True)
        dg, _ = sf.read(os.path.join(self.dir, codec, name + ".flac"), start=start,
                        frames=n, dtype="float32", always_2d=True)
        k = min(len(cl), len(dg))
        return cl[:k], dg[:k]


def make_val_set(ds: ValPairs, n_per: int = 3, seconds: float = 4.0, seed: int = 1234):
    rng = random.Random(seed)
    clips, n, by = [], int(seconds * SR), {}
    for name, codec, frames in ds.items:
        by.setdefault(codec, []).append((name, frames))
    for codec, lst in sorted(by.items()):
        for name, frames in rng.sample(lst, min(n_per, len(lst))):
            for _ in range(10):
                s = rng.randrange(0, max(1, frames - n))
                cl, dg = ds.read(name, codec, s, n)
                if len(cl) == n and 20 * np.log10(np.sqrt(np.mean(cl ** 2)) + 1e-9) > -40:
                    clips.append((codec, cl.T.copy(), dg.T.copy()))
                    break
    return clips


def lsd(est, ref) -> float:
    def spec(x):
        x = x.mean(0)
        fr = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512] * np.hanning(2048)
        return np.log10(np.abs(np.fft.rfft(fr, axis=-1)) ** 2 + 1e-10)
    a, b = spec(est), spec(ref)
    k = min(len(a), len(b))
    return float(np.mean(np.sqrt(np.mean((a[:k] - b[:k]) ** 2, axis=-1))))


def sisnr(est, ref) -> float:
    e, r = est.mean(0) - est.mean(), ref.mean(0) - ref.mean()
    k = min(len(e), len(r)); e, r = e[:k], r[:k]
    s = np.dot(e, r) / (np.dot(r, r) + 1e-9) * r
    return float(10 * np.log10(np.sum(s ** 2) / (np.sum((e - s) ** 2) + 1e-9) + 1e-9))


@torch.inference_mode()
def validate(G, clips, device):
    G.eval()
    rows = {}
    for codec, cl, dg in clips:
        out = G(torch.from_numpy(dg)[None].to(device))[0].float().cpu().numpy()
        r = rows.setdefault(codec, {"lsd_in": [], "lsd_out": [], "snr_in": [], "snr_out": []})
        r["lsd_in"].append(lsd(dg, cl)); r["lsd_out"].append(lsd(out, cl))
        r["snr_in"].append(sisnr(dg, cl)); r["snr_out"].append(sisnr(out, cl))
    agg = {c: {k: float(np.mean(v)) for k, v in r.items()} for c, r in rows.items()}
    mean_lsd = float(np.mean([v["lsd_out"] for v in agg.values()]))
    mean_snr = float(np.mean([v["snr_out"] for v in agg.values()]))
    agg["_girdi"] = {"lsd": float(np.mean([v["lsd_in"] for v in agg.values()])),
                     "snr": float(np.mean([v["snr_in"] for v in agg.values()]))}
    return mean_lsd, mean_snr, agg


def export(G, path, note=""):
    tmp = path + ".tmp"
    torch.save({"model_name": "Apollo", "state_dict": G.state_dict(),
                "model_args": {"sr": SR, "win": 20, "feature_dim": 256, "layer": 6},
                "infos": {"finetune": "AudioEnhancer: Opus/AAC/Vorbis/MP3 + stem remix",
                          "note": note}}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def ema_update(G_ema, G, decay):
    for pe, p in zip(G_ema.parameters(), G.parameters()):
        pe.lerp_(p, 1.0 - decay)
    for be, b in zip(G_ema.buffers(), G.buffers()):
        be.copy_(b)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--musdb", required=True)
    ap.add_argument("--val-pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seg", type=float, default=3.0)
    ap.add_argument("--opt-steps", type=int, default=3400,
                    help="planlanan optimizer adimi (kosinus icin); 8 sa / 8.44 s")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--warmup", type=int, default=125, help="yalniz D egitilen optimizer adimi")
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-g-min", type=float, default=1e-5)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="kisa deneme: 12 optimizer adimi, warmup 4, dogrulama 6'da bir")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    if a.quick:
        a.opt_steps, a.warmup, a.val_every = 12, 4, 6
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        f = open(a.log, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f

    os.makedirs(a.out, exist_ok=True)
    keep_awake(True)
    proc = guards()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    t_start = time.monotonic()

    G, D, lg, ld = load_modules()
    G, D = G.to(dev), D.to(dev)
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    enable_checkpointing(G)
    G.train(); D.train()
    og = torch.optim.AdamW(G.parameters(), lr=a.lr_g, weight_decay=0.01)
    od = torch.optim.AdamW(D.parameters(), lr=a.lr_d, weight_decay=0.01, betas=(0.5, 0.99))

    import stream_data as S
    train_tracks, _ = S.track_lists(a.musdb)
    data = S.StreamData(train_tracks, seg_s=a.seg)
    clips = make_val_set(ValPairs(a.val_pairs))

    step, best, bad = 0, math.inf, 0
    ck = os.path.join(a.out, "last.pt")
    hist_path = os.path.join(a.out, "history.json")
    history = []
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        G.load_state_dict(s["G"]); D.load_state_dict(s["D"]); G_ema.load_state_dict(s["G_ema"])
        og.load_state_dict(s["og"]); od.load_state_dict(s["od"])
        step, best, bad = s["step"], s["best"], s["bad"]
        history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
        print(f"DEVAM optimizer_adim={step} en_iyi_lsd={best:.4f}", flush=True)
    print(f"BASLADI {time.strftime('%Y-%m-%d %H:%M:%S')} egitim_sarkisi={len(train_tracks)} "
          f"dogrulama_klibi={len(clips)} batch={a.batch}x{a.accum} parca={a.seg}s "
          f"opt_adim={a.opt_steps} warmup={a.warmup} max_saat={a.max_hours}", flush=True)

    if not history:
        l0, s0, agg0 = validate(G_ema, clips, dev)
        best = l0
        history.append({"step": 0, "lsd": l0, "sisnr": s0, "codecs": agg0})
        json.dump(history, open(hist_path, "w"), indent=1)
        export(G_ema, os.path.join(a.out, "best_model.bin"), "adim 0 = orijinal Apollo")
        g = agg0["_girdi"]
        print(f"DOGRULAMA adim=0 (ORIJINAL APOLLO) lsd={l0:.4f} sisnr={s0:.2f} dB | "
              f"TABAN (codec ciktisi) lsd={g['lsd']:.4f} sisnr={g['snr']:.2f} dB", flush=True)
        for c, v in sorted((k, v) for k, v in agg0.items() if not k.startswith("_")):
            print(f"   {c:10} girdi lsd={v['lsd_in']:.3f} -> apollo {v['lsd_out']:.3f}  "
                  f"| sisnr {v['snr_in']:.2f} -> {v['snr_out']:.2f}", flush=True)

    q = S.start_producers(data, n_threads=a.threads, seed=1000 + step)
    t0, s0_step = time.monotonic(), step
    acc_g = acc_d = 0.0
    n_acc = 0
    stop_reason = "planlanan adim tamamlandi"
    while step < a.opt_steps:
        if (time.monotonic() - t_start) / 3600 > a.max_hours:
            stop_reason = f"saat siniri ({a.max_hours} sa)"
            break
        gen_on = step >= a.warmup
        # kosinus LR (warmup sonrasi)
        if gen_on:
            prog = min(1.0, (step - a.warmup) / max(1, a.opt_steps - a.warmup))
            for pg in og.param_groups:
                pg["lr"] = a.lr_g_min + 0.5 * (a.lr_g - a.lr_g_min) * (1 + math.cos(math.pi * prog))

        batches = []
        for _ in range(a.accum):
            items = [q.get() for _ in range(a.batch)]
            ori = torch.from_numpy(np.stack([i[0] for i in items])).to(dev, non_blocking=True)
            cod = torch.from_numpy(np.stack([i[1] for i in items])).to(dev, non_blocking=True)
            batches.append((ori, cod))

        # --- D: biriktirerek ---
        od.zero_grad(set_to_none=True)
        for ori, cod in batches:
            with torch.no_grad():
                o = G(cod)
            e, _ = D(o, sample_rate=SR)
            t, _ = D(ori, sample_rate=SR)
            loss_d = ld(t, e) / a.accum
            loss_d.backward()
            acc_d += float(loss_d) * a.accum
        torch.nn.utils.clip_grad_norm_(D.parameters(), 5)
        od.step()

        # --- G: biriktirerek (warmup sonrasi) ---
        if gen_on:
            og.zero_grad(set_to_none=True)
            for ori, cod in batches:
                out = G(cod)
                e, ef = D(out, sample_rate=SR)
                _, tf = D(ori, sample_rate=SR)
                loss_g = lg(e, ef, tf, out, ori) / a.accum
                loss_g.backward()
                acc_g += float(loss_g) * a.accum
            torch.nn.utils.clip_grad_norm_(G.parameters(), 5)
            og.step()
            n_done = step - a.warmup
            ema_update(G_ema, G, min(a.ema, (1 + n_done) / (10 + n_done)))
        n_acc += a.accum
        step += 1

        if step % 10 == 0 or step == a.opt_steps:
            el = time.monotonic() - t0
            rate = el / max(1, step - s0_step)
            eta = rate * (a.opt_steps - step)
            left_h = a.max_hours - (time.monotonic() - t_start) / 3600
            print(f"EGITIM {step}/{a.opt_steps} (%{100*step/a.opt_steps:.1f}) "
                  f"{'G+D' if gen_on else 'yalniz D'} loss_g={acc_g/max(1,n_acc):.4f} "
                  f"loss_d={acc_d/max(1,n_acc):.4f} lr_g={og.param_groups[0]['lr']:.2e} "
                  f"{rate:.1f} s/adim kalan ~{min(eta/60, left_h*60):.0f} dk "
                  f"VRAM {torch.cuda.max_memory_reserved()/1e9:.1f} GB RAM {proc.memory_info().rss/1e9:.1f} GB "
                  f"uretilen={data.made} elenen={data.rejected}", flush=True)
            acc_g = acc_d = 0.0
            n_acc = 0

        if step % a.val_every == 0 or step == a.opt_steps:
            l, s, agg = validate(G_ema, clips, dev)
            history.append({"step": step, "lsd": l, "sisnr": s, "codecs": agg})
            json.dump(history, open(hist_path, "w"), indent=1)
            improved = l < best - 1e-4
            if improved:
                best, bad = l, 0
                export(G_ema, os.path.join(a.out, "best_model.bin"), f"EMA, adim {step}")
            elif gen_on:
                bad += 1
            print(f"DOGRULAMA adim={step} lsd={l:.4f} sisnr={s:.2f} dB "
                  f"(orijinal Apollo {history[0]['lsd']:.4f}, codec tabani {agg['_girdi']['lsd']:.4f}) "
                  f"en_iyi={best:.4f} {'YENI EN IYI' if improved else f'iyilesmedi {bad}/{a.patience}'}",
                  flush=True)
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                        "og": og.state_dict(), "od": od.state_dict(),
                        "step": step, "best": best, "bad": bad}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if bad >= a.patience:
                stop_reason = "erken durdurma (dogrulama iyilesmeyi birakti)"
                break

    export(G_ema, os.path.join(a.out, "last_ema_model.bin"), f"son EMA, adim {step}")
    keep_awake(False)
    print(f"BITTI {time.strftime('%Y-%m-%d %H:%M:%S')} sebep={stop_reason} adim={step} "
          f"en_iyi_lsd={best:.4f} orijinal={history[0]['lsd']:.4f} "
          f"codec_tabani={history[0]['codecs']['_girdi']['lsd']:.4f} "
          f"sure={(time.monotonic()-t_start)/3600:.2f} sa -> {os.path.join(a.out, 'best_model.bin')}",
          flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        keep_awake(False)
        raise
