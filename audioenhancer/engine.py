"""Real-time audio engine: capture -> enhance -> exclusive 96 kHz playback.

Design (matches the advisor's real-time-safety guidance):

* The audio driver callbacks only move data - capture writes raw input into a
  ring buffer, playback reads processed audio out of another ring. No DSP, no
  allocation, no logging in the callbacks.
* A dedicated *worker thread* pulls from the input ring, runs the backend
  (DSP or AI), and pushes to the output ring. Heavy work and allocation live
  here, safely off the driver thread.
* The output ring holds the enhanced signal AND the aligned original. Bypass
  picks one in the output callback, so it is heard at once no matter how many
  seconds a windowed AI model needs buffered. The spectrum is taken from what
  that callback handed to the DAC, for the same reason.
* A backend that keeps the instruments apart (Orchestra) adds them to the ring,
  so their levels are also applied in the output callback, just before the
  safety limiter.
* Capture and the DAC run on independent clocks. The rings absorb jitter; slow
  clock drift is bounded by the ring capacity (oldest data is dropped on
  overflow, silence is emitted on underrun) and both are counted for the UI. A
  future async-SRC drift lock is the clean fix; for music playback the bounded-
  latency behaviour here is fine.

Output is opened WASAPI **exclusive** so the 96 kHz stream is not silently
resampled by the Windows mixer, or through the DAC's ASIO driver, which skips
the Windows audio stack altogether. The negotiated rate only says what was asked
for, so the true DAC clock is measured from the callbacks (``dac_hz``).
"""

from __future__ import annotations

import collections
import functools
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd

from .audio_devices import Device
from .backends.base import EnhancerBackend
from .dsp.limiter import Limiter
from .ringbuffer import RingBuffer


@dataclass
class EngineStats:
    running: bool = False
    in_rate: int = 0
    out_rate_req: int = 0
    out_rate_actual: int = 0
    exclusive: bool = False
    input_peak: float = 0.0
    output_peak: float = 0.0
    underruns: int = 0
    overruns: int = 0
    drv_in: int = 0              # driver reported lost capture data
    late: int = 0                # output callbacks slower than one buffer
    cb_max_ms: float = 0.0       # longest output callback
    drv_out: int = 0             # driver reported a late output buffer
    source_name: str = ""
    output_name: str = ""
    backend_name: str = ""
    error: str = ""
    extra: dict = field(default_factory=dict)


BYPASS_FADE_S = 0.02            # crossfade, so switching never clicks
SPEC_BANDS = 72
SPEC_FMIN, SPEC_FMAX = 30.0, 24000.0
_SPEC_EDGES = np.geomspace(SPEC_FMIN, SPEC_FMAX, SPEC_BANDS + 1)


def _spec_size(fs: int) -> int:
    """About 43 ms of audio: short enough to follow the beat."""
    return 4096 if fs <= 100000 else 8192


@functools.lru_cache(maxsize=8)
def _spec_plan(n: int, fs: int):
    w = np.hanning(n)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    a = np.searchsorted(f, _SPEC_EDGES[:-1])
    b = np.maximum(np.searchsorted(f, _SPEC_EDGES[1:]), a + 1)
    ok = b <= f.size                    # bands above Nyquist stay at the floor
    return w, 1.0 / float(np.sum(w)) ** 2, a[ok], b[ok], int(ok.sum())


def _spectrum(x: np.ndarray, fs: int) -> np.ndarray | None:
    """Fold one FFT into log-spaced bands (dB); cheap enough for 60 a second."""
    n = _spec_size(fs)
    if x.shape[0] < n:
        return None
    w, norm, a, b, k = _spec_plan(n, fs)
    p = np.abs(np.fft.rfft(x[-n:].mean(axis=1) * w)) ** 2 * norm
    c = np.concatenate(([0.0], np.cumsum(p)))
    out = np.full(SPEC_BANDS, -120.0, dtype=np.float32)
    out[:k] = 10.0 * np.log10(np.maximum((c[b] - c[a]) / (b - a), 0.0) + 1e-12)
    return out


_STD_RATES = (44100, 48000, 88200, 96000, 176400, 192000, 352800, 384000)


def _open_output(output: Device, rate: int, channels: int, exclusive: bool,
                 latency: float, callback):
    """Open a WASAPI or ASIO output stream."""
    asio = output.api == "ASIO"
    extra = None if asio else sd.WasapiSettings(exclusive=exclusive)
    for attempt in (0, 1):
        try:
            return sd.OutputStream(
                device=output.index, channels=channels, samplerate=rate,
                dtype="float32", blocksize=0, latency=latency,
                extra_settings=extra, callback=callback)
        except sd.PortAudioError:
            # Some ASIO drivers refuse the first open right after a rate change.
            if not asio or attempt:
                raise
            time.sleep(0.5)


def probe_output_rate(output: Device, rate: int, channels: int = 2,
                      exclusive: bool = True, seconds: float = 0.9) -> int:
    """Rate the DAC really runs at when asked for ``rate``.

    PortAudio reports the rate it asked for, not the one the hardware clock
    delivers. A DAC/driver that is stuck in the 44.1 kHz family accepts 96 kHz
    and then plays at 88.2: slow, flat in pitch, with the output ring
    overflowing. Play silence, time the callbacks, and return the standard rate
    they match (``rate`` itself when it is right or the result is unclear).
    """
    ticks = []

    def cb(outdata, frames, t, status):  # noqa: ARG001
        outdata[:] = 0
        ticks.append((time.perf_counter(), frames))

    st = _open_output(output, rate, channels, exclusive, 0.08, cb)
    try:
        st.start()
        time.sleep(seconds + 0.25)
    finally:
        st.close()
    k = [x for x in ticks if x[0] > ticks[0][0] + 0.25] if ticks else []
    if len(k) < 8:
        return rate
    t = np.array([x[0] for x in k])
    n = np.cumsum([x[1] for x in k])
    hz = float(np.polyfit(t - t[0], n, 1)[0])
    if abs(hz / rate - 1.0) < 0.03:
        return rate
    best = min(_STD_RATES, key=lambda r: abs(hz / r - 1.0))
    return best if abs(hz / best - 1.0) < 0.03 else rate


class Engine:
    def __init__(self):
        self.stats = EngineStats()
        self._running = False
        self._sd_in = None
        self._sd_out = None
        self._paw = None
        self._paw_stream = None
        self._worker = None
        self._wake = threading.Event()
        self._in_ring = None
        self._out_ring = None
        self._backend: EnhancerBackend | None = None
        self._channels = 2
        self._proc_block = 1024
        self._bypass = False
        self._levels = {}           # instrument -> gain
        self._default = 1.0         # gain of an instrument that is not in there
        self._levels_ver = 0
        self._stems = ()
        self._slots = 0             # how many of the last stems change instrument
        self._events = collections.deque()   # (output frame, slot names)
        self._written = 0           # frames handed to the output ring
        self._meter = None          # (names, level of each stem right now)
        self._played_at = 0.0       # when the newest of it was handed over
        self._played = None         # last second sent to the DAC: [out | original]

    # ------------------------------------------------------------------ #
    def is_running(self) -> bool:
        return self._running

    def set_bypass(self, on: bool):
        """Play the original instead; takes effect in the next output callback."""
        self._bypass = bool(on)

    def set_levels(self, gains: dict, default: float = 1.0):
        """Gain of each instrument (0 = silent), heard in the next callback;
        ``default`` is for instruments not named. A raised instrument lowers the
        others instead of pushing the sum into the safety limiter, so the
        balance changes but nothing distorts."""
        self._levels, self._default = dict(gains), float(default)
        self._levels_ver += 1

    def _gains(self, names) -> np.ndarray:
        """Gain of every stem, for the instruments that are in them now."""
        lv, d = self._levels, self._default
        g = np.array([lv.get(n, d) if n else 1.0 for n in names], dtype=np.float32)
        # The loudest setting decides, present or not: the overall level must
        # not jump when a raised instrument starts or stops playing.
        return g / max(1.0, d, *lv.values()) if g.size else g

    def meters(self) -> dict:
        """{instrument: level before its fader} of what is being played now."""
        m = self._meter
        if not self._running or m is None:
            return {}
        return {n: float(v) for n, v in zip(*m) if n}

    def spectrum(self):
        """(original, output) band levels in dB of the music heard right now,
        or (None, None). Called by the UI, never by an audio thread."""
        played, rate = self._played, self.stats.out_rate_actual
        if not self._running or played is None or not rate:
            return None, None
        # The newest samples still sit in the driver's buffer. Counting from the
        # time they were handed over also moves the picture on between callbacks.
        ago = (self.stats.extra.get("out_latency_s", 0.0)
               - (time.perf_counter() - self._played_at))
        x = played.latest(_spec_size(rate), int(max(0.0, ago) * rate))
        c = self._channels
        return _spectrum(x[:, c:], rate), _spectrum(x[:, :c], rate)

    def set_backend(self, backend: EnhancerBackend):
        """Hot-swap the backend (e.g. on preset change). The worker reads
        ``self._backend`` fresh each iteration, and attribute assignment is
        atomic, so swapping in a fully-built backend is race-free."""
        self._backend = backend
        self.stats.backend_name = backend.name

    def start(self, source: Device, output: Device, backend: EnhancerBackend,
              out_rate: int = 96000, exclusive: bool = True,
              channels: int = 2, proc_block: int = 1024,
              out_latency: float = 0.08, prefill_ms: int = 150,
              ring_seconds: float = 2.0):
        if self._running:
            self.stop()
        self._channels = channels
        self._proc_block = proc_block
        self._backend = backend
        in_rate = source.default_samplerate

        # The rings must outlast the backend's emission pattern. A windowed AI
        # backend stays silent for a whole hop and then delivers that hop in one
        # burst; if the ring is smaller than the burst, most of it is dropped and
        # playback gaps every hop. The caller sizes this from the model window.
        ring_s = max(2.0, float(ring_seconds))
        self._in_ring = RingBuffer(int(max(in_rate, 48000) * ring_s), channels)
        self._stems = tuple(backend.stems)
        self._slots = int(getattr(backend, "slots", 0))
        self._events.clear()
        self._written = 0
        self._meter = None
        self._out_ring = RingBuffer(int(out_rate * ring_s),
                                    (2 + len(self._stems)) * channels)
        self._played = RingBuffer(int(out_rate * 1.5), 2 * channels)

        self.stats = EngineStats(
            in_rate=in_rate, out_rate_req=out_rate, exclusive=exclusive,
            source_name=source.name, output_name=output.name,
            backend_name=backend.name)
        self.stats.extra["ring_s"] = round(ring_s, 2)
        self.stats.extra["api"] = "ASIO" if output.api == "ASIO" else "WASAPI"

        try:
            self._start_capture(source, in_rate, channels)
            self._running = True
            self._worker = threading.Thread(target=self._work, daemon=True,
                                            name="enhancer-dsp")
            self._worker.start()
            self._start_output(output, out_rate, channels, exclusive,
                               out_latency, prefill_ms)
            self.stats.running = True
        except Exception as e:
            self.stats.error = f"{type(e).__name__}: {e}"
            self._running = False
            self.stop()
            raise
        return self.stats

    # ------------------------------------------------------------------ #
    def _start_capture(self, source: Device, in_rate: int, channels: int):
        if source.backend == "sd":
            def cb(indata, frames, t, status):  # noqa: ARG001
                if status and status.input_overflow:
                    self.stats.drv_in += 1
                x = indata[:, :channels] if indata.shape[1] >= channels else indata
                self._in_ring.write(np.ascontiguousarray(x, dtype=np.float32))
                self.stats.input_peak = float(np.max(np.abs(x))) if frames else 0.0
                self._wake.set()
            self._sd_in = sd.InputStream(
                device=source.index, channels=channels, samplerate=in_rate,
                dtype="float32", blocksize=0, latency="low", callback=cb)
            self._sd_in.start()
        elif source.backend == "paw":
            import pyaudiowpatch as pyaudio
            self._paw = pyaudio.PyAudio()

            def paw_cb(in_data, frame_count, time_info, status):  # noqa: ARG001
                try:
                    x = np.frombuffer(in_data, dtype=np.float32)
                    if x.size:
                        # Endpoint may deliver a different channel count than we
                        # asked; reshape by the real width, then clamp.
                        w = x.size // frame_count if frame_count else channels
                        w = max(w, 1)
                        x = x.reshape(-1, w)[:, :channels]
                        if x.shape[1] < channels:  # mono -> duplicate
                            x = np.repeat(x, channels, axis=1)[:, :channels]
                        self._in_ring.write(np.ascontiguousarray(x, dtype=np.float32))
                        self.stats.input_peak = float(np.max(np.abs(x)))
                        self._wake.set()
                except Exception as e:
                    self.stats.error = f"loopback capture: {type(e).__name__}: {e}"
                return (None, pyaudio.paContinue)

            self._paw_stream = self._paw.open(
                format=pyaudio.paFloat32, channels=channels, rate=in_rate,
                input=True, input_device_index=source.index,
                frames_per_buffer=1024, stream_callback=paw_cb)
            self._paw_stream.start_stream()
        else:
            raise ValueError(f"unknown capture backend {source.backend}")

    def _start_output(self, output: Device, out_rate: int, channels: int,
                      exclusive: bool, out_latency: float, prefill_ms: int):
        self._clk = None
        mix = 1.0 if self._bypass else 0.0          # 1 = original
        step = 1.0 / (BYPASS_FADE_S * out_rate)
        stems = len(self._stems)
        fixed = stems - self._slots
        names = list(self._stems[:fixed]) + [""] * self._slots
        ver = self._levels_ver
        want = self._gains(names)
        level = want.copy()                         # gain in effect right now
        pos = 0                                     # frames taken from the ring
        limiter = Limiter(ceiling_db=-0.3, threshold_db=-3.0)

        def out_cb(outdata, frames, t, status):
            # Drivers do not always report a missed deadline, so time it here.
            t0 = time.perf_counter()
            _fill(outdata, frames, t, status)
            ms = (time.perf_counter() - t0) * 1000.0
            self.stats.cb_max_ms = max(self.stats.cb_max_ms, ms)
            if ms > 800.0 * frames / out_rate:
                self.stats.late += 1

        def _fill(outdata, frames, t, status):  # noqa: ARG001
            nonlocal mix, level, want, ver, pos
            if status and (status.output_underflow or status.output_overflow):
                self.stats.drv_out += 1
            data, got = self._out_ring.read(frames)
            if stems:
                events, moved = self._events, False
                while events and events[0][0] <= pos:
                    names[fixed:] = events.popleft()[1]
                    moved = True
                pos += got
                if moved or ver != self._levels_ver:
                    ver = self._levels_ver
                    want = self._gains(names)
                parts = data[:, 2 * channels:].reshape(frames, stems, channels)
                if frames:
                    self._meter = (tuple(names), np.sqrt(
                        np.einsum("nkc,nkc->k", parts, parts) / (frames * channels)))
                if not (np.array_equal(level, want) and (want == 1.0).all()):
                    ramp = np.arange(1, frames + 1, dtype=np.float32)[:, None] * step
                    g = level + np.clip(want - level, -ramp, ramp)
                    level = g[-1].copy() if frames else level
                    data[:, :channels] += np.einsum("nk,nkc->nc", g - 1.0, parts)
                data[:, :channels] = limiter.process(data[:, :channels])
                data = data[:, :2 * channels]
            goal = 1.0 if self._bypass else 0.0
            if mix == goal:
                outdata[:] = data[:, channels:] if goal else data[:, :channels]
            else:
                ramp = np.arange(1, frames + 1, dtype=np.float32) * step
                g = (np.minimum(mix + ramp, 1.0) if goal > mix
                     else np.maximum(mix - ramp, 0.0))
                mix = float(g[-1]) if frames else mix
                g = g[:, None]
                outdata[:] = (1.0 - g) * data[:, :channels] + g * data[:, channels:]
            data[:, :channels] = outdata
            self._played.write(data)
            self._played_at = time.perf_counter()
            if got < frames:
                self.stats.underruns += 1
            # True DAC clock, from callback timing (10 s windows).
            now = time.perf_counter()
            if self._clk is None:
                self._clk = [now, 0]
            else:
                self._clk[1] += frames
                el = now - self._clk[0]
                if el >= 10.0:
                    self.stats.extra["dac_hz"] = self._clk[1] / el
                    self.stats.extra["block"] = frames
                    self._clk = [now, 0]
            if frames:
                self.stats.output_peak = float(np.max(np.abs(outdata)))

        self._sd_out = _open_output(output, out_rate, channels, exclusive,
                                    out_latency, out_cb)

        # Prefill the output ring before the DAC starts pulling, so the first
        # callbacks don't underrun (a common source of startup "skipping").
        target = int(out_rate * prefill_ms / 1000.0)
        # Give the pipeline enough time to actually reach the target; a big
        # AI window needs more than the old flat 2 s or it starts half-empty.
        deadline = time.time() + max(2.0, prefill_ms / 1000.0 * 2.0)
        while (self._running and self._out_ring.available() < target
               and time.time() < deadline):
            time.sleep(0.005)

        self._sd_out.start()
        self.stats.out_rate_actual = int(self._sd_out.samplerate)
        self.stats.extra["out_latency_s"] = round(
            float(self._sd_out.latency), 4)

    # ------------------------------------------------------------------ #
    def _work(self):
        pb = self._proc_block
        while self._running:
            if self._in_ring.available() < pb:
                self._wake.wait(timeout=0.1)
                self._wake.clear()
                continue
            data, _ = self._in_ring.read(pb)
            try:
                be = self._backend
                out = np.hstack(be.render_stems(data) if self._stems
                                else be.render(data))
            except Exception as e:
                self.stats.error = f"backend: {type(e).__name__}: {e}"
                out = np.zeros((0, self._out_ring.channels), dtype=np.float32)
            if out.shape[0]:
                for off, slot_names in getattr(be, "slot_events", ()):
                    self._events.append((self._written + off, slot_names))
                self._written += out.shape[0]
                before = self._out_ring.free()
                # In pieces: a long copy would hold the lock the DAC callback needs.
                for i in range(0, out.shape[0], 8192):
                    self._out_ring.write(out[i:i + 8192])
                if out.shape[0] > before:
                    self.stats.overruns += 1

    # ------------------------------------------------------------------ #
    def stop(self):
        self._running = False
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
        for s in (self._sd_in, self._sd_out):
            try:
                if s is not None:
                    s.stop(); s.close()
            except Exception:
                pass
        self._sd_in = self._sd_out = None
        try:
            if self._paw_stream is not None:
                self._paw_stream.stop_stream(); self._paw_stream.close()
        except Exception:
            pass
        try:
            if self._paw is not None:
                self._paw.terminate()
        except Exception:
            pass
        self._paw = self._paw_stream = None
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass
            # Drop our reference too, so the backend (and its GPU model) can
            # actually be collected rather than lingering until the next start.
            self._backend = None
        self.stats.running = False
