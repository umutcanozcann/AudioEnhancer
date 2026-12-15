"""Offline file processor + DSP self-test.

Usage:
    # process a real file to 24-bit / 96 kHz
    python tools/offline_process.py in.wav out.wav --preset "YouTube Fix"

    # run the no-device self-test (synthetic lossy signal)
    python tools/offline_process.py --selftest

The self-test needs no audio hardware: it builds a music-like signal, low-passes
it to 15 kHz to emulate a lossy codec, runs it through the chain block-by-block,
and checks that (a) the stream stays finite and continuous, (b) the exciter
restores energy above the codec cutoff, and (c) the limiter respects its ceiling.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audioenhancer.dsp import Chain, default_presets  # noqa: E402
from audioenhancer.dsp.resample import resample_whole  # noqa: E402


def _band_energy(x, fs, lo, hi):
    """Fraction of total energy in [lo, hi] Hz (mono mixdown)."""
    m = x.mean(axis=1) if x.ndim > 1 else x
    X = np.fft.rfft(m * np.hanning(len(m)))
    f = np.fft.rfftfreq(len(m), 1.0 / fs)
    p = np.abs(X) ** 2
    band = p[(f >= lo) & (f < hi)].sum()
    total = p.sum() + 1e-20
    return band / total


def _make_lossy_signal(fs=44100, seconds=4.0, cutoff=15000.0):
    n = int(fs * seconds)
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    # A few harmonic tones + broadband noise = something with real HF content.
    sig = np.zeros(n)
    for f0 in (220, 440, 880, 1760, 3520):
        sig += (1.0 / (1 + f0 / 500)) * np.sin(2 * np.pi * f0 * t)
    sig += 0.3 * rng.standard_normal(n)
    sig /= np.max(np.abs(sig)) + 1e-9
    stereo = np.stack([sig, np.roll(sig, 5)], axis=1).astype(np.float32)
    # Emulate a codec's hard band-limit with an FFT brick-wall: everything above
    # `cutoff` is removed, so any energy there afterwards is reconstruction.
    X = np.fft.rfft(stereo, axis=0)
    f = np.fft.rfftfreq(stereo.shape[0], 1.0 / fs)
    X[f >= cutoff] = 0.0
    lossy = np.fft.irfft(X, n=stereo.shape[0], axis=0).astype(np.float32)
    return lossy


def process_array(x, in_rate, preset, out_rate=96000, block=1024):
    if isinstance(preset, str):
        preset = default_presets()[preset]
    chain = Chain(preset, in_rate, out_rate, channels=x.shape[1])
    out = []
    for i in range(0, len(x), block):
        out.append(chain.process(x[i:i + block]))
    return np.concatenate(out, axis=0)


def selftest():
    fs_in, cutoff = 44100, 15000.0
    lossy = _make_lossy_signal(fs_in, cutoff=cutoff)
    print(f"input: {lossy.shape} @ {fs_in} Hz, peak={np.max(np.abs(lossy)):.3f}")

    out = process_array(lossy, fs_in, "YouTube Fix", out_rate=96000, block=1024)
    print(f"output: {out.shape} @ 96000 Hz, peak={np.max(np.abs(out)):.3f}")

    ok = True

    # 1. finite + correct length ratio (~96000/44100)
    ratio = len(out) / len(lossy)
    finite = np.isfinite(out).all()
    print(f"[1] finite={finite}  length ratio={ratio:.4f} (expect ~2.1769)")
    ok &= finite and abs(ratio - 96000 / 44100) < 0.01

    # 2. exciter restores HF energy above the codec cutoff.
    #    Isolate its effect: identical chain with the exciter ON vs OFF, so the
    #    ratio reflects the exciter alone, not resampling/compression.
    from dataclasses import replace
    # Isolate the exciter: air-shelf OFF in both (it would lift the band on its
    # own), and measure the exciter's target band (above the cutoff, within the
    # ~20 kHz band-limit).
    base = replace(default_presets()["YouTube Fix"], air_db=0.0)
    p_on = base
    p_off = replace(base, exciter_on=False)
    out_on = process_array(lossy, fs_in, p_on, out_rate=96000, block=1024)
    out_off = process_array(lossy, fs_in, p_off, out_rate=96000, block=1024)
    e_off = _band_energy(out_off, 96000, 15500, 20000)
    e_on = _band_energy(out_on, 96000, 15500, 20000)
    print(f"[2] HF energy 15.5-20kHz: exciter_off={e_off:.3e}  on={e_on:.3e}  "
          f"gain={e_on / (e_off + 1e-20):.1f}x")
    ok &= e_on > e_off * 2  # exciter at least doubles the target-band energy

    # 3. limiter ceiling (-0.3 dBFS ~= 0.966) respected.
    ceil = 10 ** (-0.3 / 20)
    peak = np.max(np.abs(out))
    print(f"[3] output peak={peak:.4f} <= ceiling={ceil:.4f}: {peak <= ceil + 1e-3}")
    ok &= peak <= ceil + 1e-3

    # 4. block-size invariance: processing at block=256 vs 4096 should match.
    a = process_array(lossy, fs_in, "YouTube Fix", block=256)
    b = process_array(lossy, fs_in, "YouTube Fix", block=4096)
    n = min(len(a), len(b))
    diff = np.max(np.abs(a[:n] - b[:n]))
    print(f"[4] block-size invariance max diff={diff:.2e} (expect ~0)")
    ok &= diff < 1e-4

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", help="input WAV/FLAC")
    ap.add_argument("output", nargs="?", help="output WAV (24-bit/96k)")
    ap.add_argument("--preset", default="Music Restore",
                    choices=list(default_presets().keys()))
    ap.add_argument("--rate", type=int, default=96000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ai", action="store_true",
                    help="use the FlashSR AI super-resolution backend "
                         "instead of the DSP chain")
    args = ap.parse_args()

    if args.selftest or not args.input:
        return selftest()

    import soundfile as sf
    x, fs = sf.read(args.input, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)

    if args.ai:
        import time
        from audioenhancer.backends.ai_backend import AIBackend
        print("loading FlashSR...")
        be = AIBackend(in_rate=fs, out_rate=args.rate, channels=x.shape[1])
        if not be.is_available():
            print("AI backend unavailable:", be.unavailable_reason)
            return 1
        print(f"model latency {be.latency_ms:.0f} ms; processing...")
        t0 = time.monotonic()
        chunks = []
        for i in range(0, len(x), 4800):
            o = be.process(x[i:i + 4800])
            if o.shape[0]:
                chunks.append(o)
        out = np.concatenate(chunks) if chunks else np.zeros((0, x.shape[1]), np.float32)
        dt = time.monotonic() - t0
        print(f"  {len(x)/fs:.1f}s audio in {dt:.1f}s "
              f"({(len(x)/fs)/max(dt,1e-9):.2f}x real-time)")
    else:
        out = process_array(x, fs, args.preset, out_rate=args.rate)
    sf.write(args.output, out, args.rate, subtype="PCM_24")
    print(f"wrote {args.output}: {out.shape} @ {args.rate} Hz / 24-bit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
