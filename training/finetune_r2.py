"""Apollo ince ayar - 2. TUR: 1. turun modelinden devam + DSD klasik veri.

    python training/finetune_r2.py --musdb data/musdb18hq --dsd data/dsd44k \\
        --val-pairs data/val_pairs --val-pairs2 data/val_pairs_klasik \\
        --init-dir runs/apollo_ft --out runs/apollo_ft_r2 [--quick] [--log ...]

finetune.py'ye DOKUNMAZ (bu gece calisacak 1. tur onu kullaniyor); yardimci
fonksiyonlarini salt okunur ice aktarir, egitim dongusu burada.

1. turdan farklari:
  * Baslangic: --init-dir/best_model.bin (1. turun en iyi EMA modeli). Yoksa
    orijinal Apollo. D, --init-dir/last.pt varsa oradan yuklenir ve warmup
    kisalir (--warmup-loaded); yoksa taze D + tam warmup.
  * Veri: stream_data_r2.MixedData - MUSDB (1. turla ayni) + %--p-extra DSD.
  * Daha dusuk ogrenme hizi (devam egitimi): 5e-5 -> 5e-6.
  * Iki dogrulama seti: pop (MUSDB, 1. turla ayni klipler) + klasik
    (egitimde hic gorulmeyen 3 DSD kaydi). Secim olcutu ikisinin ortalamasi;
    AMA pop LSD'si baslangictan --pop-tolerance'tan fazla kotulesen adim en
    iyi sayilmaz (klasik icin pop'u feda etmez).
Kaynak sinirlari finetune.guards() ile ayni: VRAM 23 GB, RSS 6 GB.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finetune as F            # noqa: E402  (salt okunur: yardimci fonksiyonlar)
import stream_data as S         # noqa: E402
import stream_data_r2 as S2     # noqa: E402

SR = F.SR


def both_val(G, clips_pop, clips_kl, dev):
    lp, sp, ap = F.validate(G, clips_pop, dev)
    lk, sk, ak = F.validate(G, clips_kl, dev)
    return {"lsd": (lp + lk) / 2, "lsd_pop": lp, "lsd_klasik": lk,
            "sisnr_pop": sp, "sisnr_klasik": sk, "codecs_pop": ap, "codecs_klasik": ak}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--musdb", required=True)
    ap.add_argument("--dsd", required=True)
    ap.add_argument("--p-extra", type=float, default=0.25)
    ap.add_argument("--val-pairs", required=True)
    ap.add_argument("--val-pairs2", required=True)
    ap.add_argument("--init-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seg", type=float, default=3.0)
    ap.add_argument("--opt-steps", type=int, default=3400)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--warmup", type=int, default=125, help="taze D ile yalniz-D adimi")
    ap.add_argument("--warmup-loaded", type=int, default=40, help="1. turun D'si yuklendiyse")
    ap.add_argument("--lr-g", type=float, default=5e-5)
    ap.add_argument("--lr-g-min", type=float, default=5e-6)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--pop-tolerance", type=float, default=0.01,
                    help="pop LSD'si baslangictan bu kadardan fazla kotulesirse en iyi sayilmaz")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="kisa deneme: 12 optimizer adimi, warmup 4, dogrulama 6'da bir")
    ap.add_argument("--log", default="")
    ap.add_argument("--vram-gb", type=float, default=F.VRAM_LIMIT_GB,
                    help="VRAM tavani (GB); finetune.py'deki varsayilanla ayni")
    a = ap.parse_args()
    if a.quick:
        a.opt_steps, a.warmup, a.warmup_loaded, a.val_every = 12, 4, 4, 6
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        f = open(a.log, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f

    os.makedirs(a.out, exist_ok=True)
    F.keep_awake(True)
    F.VRAM_LIMIT_GB = a.vram_gb          # yalniz bu surecte; finetune.py dosyasi degismez
    proc = F.guards()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    t_start = time.monotonic()

    G, D, lg, ld = F.load_modules()            # orijinal Apollo + taze D
    start_label = "orijinal Apollo"
    init_best = os.path.join(a.init_dir, "best_model.bin") if a.init_dir else ""
    init_last = os.path.join(a.init_dir, "last.pt") if a.init_dir else ""
    if init_best and os.path.exists(init_best):
        s = torch.load(init_best, map_location="cpu", weights_only=False)
        G.load_state_dict(s["state_dict"])
        start_label = f"1. tur en iyi model ({s.get('infos', {}).get('note', '?')})"
    warmup = a.warmup
    d_label = "taze D"
    if init_last and os.path.exists(init_last):
        s = torch.load(init_last, map_location="cpu", weights_only=False)
        if "D" in s:
            D.load_state_dict(s["D"])
            warmup = a.warmup_loaded
            d_label = f"1. turun D'si (adim {s.get('step', '?')})"
    G, D = G.to(dev), D.to(dev)
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    F.enable_checkpointing(G)
    G.train(); D.train()
    og = torch.optim.AdamW(G.parameters(), lr=a.lr_g, weight_decay=0.01)
    od = torch.optim.AdamW(D.parameters(), lr=a.lr_d, weight_decay=0.01, betas=(0.5, 0.99))

    train_tracks, _ = S.track_lists(a.musdb)
    extra = S2.dsd_tracks(a.dsd, "train")
    data = S2.MixedData(train_tracks, extra, seg_s=a.seg, p_extra=a.p_extra)
    clips_pop = F.make_val_set(F.ValPairs(a.val_pairs))
    clips_kl = F.make_val_set(F.ValPairs(a.val_pairs2))

    step, best, bad = 0, math.inf, 0
    ck = os.path.join(a.out, "last.pt")
    hist_path = os.path.join(a.out, "history.json")
    history = []
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        G.load_state_dict(s["G"]); D.load_state_dict(s["D"]); G_ema.load_state_dict(s["G_ema"])
        og.load_state_dict(s["og"]); od.load_state_dict(s["od"])
        step, best, bad, warmup = s["step"], s["best"], s["bad"], s.get("warmup", warmup)
        history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
        print(f"DEVAM optimizer_adim={step} en_iyi={best:.4f}", flush=True)
    print(f"BASLADI {time.strftime('%Y-%m-%d %H:%M:%S')} 2.TUR baslangic={start_label} | {d_label} "
          f"| musdb={len(train_tracks)} dsd={len(extra)} p_dsd={data.p_extra:.2f} "
          f"| dogrulama pop={len(clips_pop)} klasik={len(clips_kl)} klip "
          f"| batch={a.batch}x{a.accum} parca={a.seg}s opt_adim={a.opt_steps} warmup={warmup} "
          f"lr_g={a.lr_g:.0e}->{a.lr_g_min:.0e} max_saat={a.max_hours}", flush=True)

    if not history:
        v0 = both_val(G_ema, clips_pop, clips_kl, dev)
        best = v0["lsd"]
        history.append({"step": 0, **v0})
        json.dump(history, open(hist_path, "w"), indent=1)
        F.export(G_ema, os.path.join(a.out, "best_model.bin"), f"2. tur adim 0 = {start_label}")
        print(f"DOGRULAMA adim=0 (BASLANGIC: {start_label}) birlesik={v0['lsd']:.4f} | "
              f"pop={v0['lsd_pop']:.4f} (codec tabani {v0['codecs_pop']['_girdi']['lsd']:.4f}) | "
              f"klasik={v0['lsd_klasik']:.4f} (codec tabani {v0['codecs_klasik']['_girdi']['lsd']:.4f})",
              flush=True)
    pop0 = history[0]["lsd_pop"]

    q = S2.start_producers(data, n_threads=a.threads, seed=2000 + step)
    t0, s0_step = time.monotonic(), step
    acc_g = acc_d = 0.0
    n_acc = 0
    stop_reason = "planlanan adim tamamlandi"
    while step < a.opt_steps:
        if (time.monotonic() - t_start) / 3600 > a.max_hours:
            stop_reason = f"saat siniri ({a.max_hours} sa)"
            break
        gen_on = step >= warmup
        if gen_on:
            prog = min(1.0, (step - warmup) / max(1, a.opt_steps - warmup))
            for pg in og.param_groups:
                pg["lr"] = a.lr_g_min + 0.5 * (a.lr_g - a.lr_g_min) * (1 + math.cos(math.pi * prog))

        batches = []
        for _ in range(a.accum):
            items = [q.get() for _ in range(a.batch)]
            ori = torch.from_numpy(np.stack([i[0] for i in items])).to(dev, non_blocking=True)
            cod = torch.from_numpy(np.stack([i[1] for i in items])).to(dev, non_blocking=True)
            batches.append((ori, cod))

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
            n_done = step - warmup
            F.ema_update(G_ema, G, min(a.ema, (1 + n_done) / (10 + n_done)))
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
                  f"uretilen={data.made} (dsd {data.extra_made}, dsd->musdb {data.extra_fallback}) "
                  f"elenen={data.rejected}", flush=True)
            acc_g = acc_d = 0.0
            n_acc = 0

        if step % a.val_every == 0 or step == a.opt_steps:
            v = both_val(G_ema, clips_pop, clips_kl, dev)
            history.append({"step": step, **v})
            json.dump(history, open(hist_path, "w"), indent=1)
            pop_ok = v["lsd_pop"] <= pop0 + a.pop_tolerance
            improved = v["lsd"] < best - 1e-4 and pop_ok
            if improved:
                best, bad = v["lsd"], 0
                F.export(G_ema, os.path.join(a.out, "best_model.bin"), f"2. tur EMA, adim {step}")
            elif gen_on:
                bad += 1
            h0 = history[0]
            print(f"DOGRULAMA adim={step} birlesik={v['lsd']:.4f} | pop={v['lsd_pop']:.4f} "
                  f"(baslangic {h0['lsd_pop']:.4f}) | klasik={v['lsd_klasik']:.4f} "
                  f"(baslangic {h0['lsd_klasik']:.4f}) en_iyi={best:.4f} "
                  f"{'YENI EN IYI' if improved else ('POP GERILEDI - secilmedi' if not pop_ok else f'iyilesmedi {bad}/{a.patience}')}",
                  flush=True)
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                        "og": og.state_dict(), "od": od.state_dict(),
                        "step": step, "best": best, "bad": bad, "warmup": warmup}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if bad >= a.patience:
                stop_reason = "erken durdurma (dogrulama iyilesmeyi birakti)"
                break

    F.export(G_ema, os.path.join(a.out, "last_ema_model.bin"), f"2. tur son EMA, adim {step}")
    F.keep_awake(False)
    h0 = history[0]
    print(f"BITTI {time.strftime('%Y-%m-%d %H:%M:%S')} sebep={stop_reason} adim={step} "
          f"en_iyi_birlesik={best:.4f} baslangic_birlesik={h0['lsd']:.4f} "
          f"(pop {h0['lsd_pop']:.4f}, klasik {h0['lsd_klasik']:.4f}) "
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
        F.keep_awake(False)
        raise
