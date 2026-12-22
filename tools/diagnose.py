"""Headless diagnostic: run the real engine and print internal state.

    python tools/diagnose.py --ai          # test the AI backend
    python tools/diagnose.py               # test the DSP backend
    python tools/diagnose.py --ai --seconds 25

Uses the devices saved in your config (falls back to VB-CABLE -> default out).
Play audio while it runs. It prints, twice a second:

    t     in_peak out_peak  inring outring  under over  error

Diagnosis guide:
  in_peak > 0 but outring stays 0  -> backend produced nothing (see error)
  outring grows but out_peak == 0  -> output stream isn't consuming
  under climbing                   -> buffers too small for the backend
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audioenhancer import audio_devices as devs          # noqa: E402
from audioenhancer.config import Config                  # noqa: E402
from audioenhancer.dsp import default_presets            # noqa: E402
from audioenhancer.engine import Engine                  # noqa: E402


def pick(lst, dev_id):
    dev_id = devs.resolve_id(lst, dev_id)
    for d in lst:
        if d.id == dev_id:
            return d
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", action="store_true")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--no-exclusive", action="store_true")
    args = ap.parse_args()

    cfg = Config.load()
    devs.refresh()
    sources, outputs = devs.all_sources(), devs.list_outputs()

    src = pick(sources, cfg.source_id) or devs.find_vbcable_source()
    out = pick(outputs, cfg.output_id) or devs.default_output()
    if src is None or out is None:
        print("Could not resolve devices.")
        print("sources:", [(d.id, d.name) for d in sources])
        print("outputs:", [(d.id, d.name) for d in outputs])
        return 1

    print(f"SOURCE : {src.id}  {src.name}  ({src.api}, {src.default_samplerate} Hz, "
          f"{src.channels}ch)")
    print(f"OUTPUT : {out.id}  {out.name}  ({out.api})")
    exclusive = cfg.exclusive and not args.no_exclusive
    print(f"MODE   : exclusive={exclusive}  out_rate={cfg.out_rate}")

    if args.ai:
        from audioenhancer.backends.ai_backend import AIBackend
        print("loading AI model...")
        t0 = time.monotonic()
        backend = AIBackend(in_rate=src.default_samplerate,
                            out_rate=cfg.out_rate, channels=cfg.channels)
        print(f"  loaded in {time.monotonic()-t0:.1f}s  "
              f"available={backend.is_available()}")
        if not backend.is_available():
            print("  REASON:", backend.unavailable_reason)
            return 1
        prefill = max(400, int(backend.latency_ms * 2))
        latency, proc_block = 0.30, 2048
    else:
        from audioenhancer.backends import DSPBackend
        backend = DSPBackend(default_presets()[cfg.preset],
                             src.default_samplerate, cfg.out_rate, cfg.channels)
        prefill, latency, proc_block = 400, 0.20, 2048

    print(f"BACKEND: {backend.name}  latency={backend.latency_ms:.0f}ms  "
          f"prefill={prefill}ms  out_latency={latency}s  proc_block={proc_block}")

    eng = Engine()
    try:
        eng.start(src, out, backend, out_rate=cfg.out_rate, exclusive=exclusive,
                  channels=cfg.channels, proc_block=proc_block,
                  out_latency=latency, prefill_ms=prefill)
    except Exception as e:
        print(f"START FAILED: {type(e).__name__}: {e}")
        return 1

    s = eng.stats
    print(f"negotiated out rate: {s.out_rate_actual} Hz  "
          f"(requested {s.out_rate_req})  stream latency="
          f"{s.extra.get('out_latency_s')}s")
    print("\n   t  in_peak out_peak   inring  outring  under  over  error")
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < args.seconds:
            time.sleep(0.5)
            print(f"{time.monotonic()-t0:5.1f} "
                  f"{s.input_peak:8.4f} {s.output_peak:8.4f} "
                  f"{eng._in_ring.available():8d} {eng._out_ring.available():8d} "
                  f"{s.underruns:6d} {s.overruns:5d}  {s.error[:60]}")
    except KeyboardInterrupt:
        pass
    finally:
        eng.stop()
    print("\nstopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
