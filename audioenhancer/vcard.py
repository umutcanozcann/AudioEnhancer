"""HopeTech Virtual Sound Card: a playback device that needs no VB-CABLE.

A USB sound card that exists only in this process is served over USB/IP on the
loopback interface. The signed ``usbip-win2`` driver attaches it and Windows'
own USB audio driver shows it as "Speakers (HopeTech Virtual Sound Card)".
What a player sends to it arrives here as 24-bit PCM.

    player -> Windows audio -> usbaudio.sys -> usbip-win2 -> TCP 127.0.0.1 -> here

No driver of ours is involved: usbip-win2 (github.com/vadimgrn/usbip-win2,
BSD-2-Clause, Microsoft-signed) must be installed, and its ``usbip.exe`` is
used to attach the card.

The card is the clock master, the way an asynchronous USB DAC is: next to the
audio endpoint it has a feedback endpoint on which it tells Windows how many
samples it wants per millisecond. That number follows the DAC (``clock``) by
a few parts per million, so the audio arrives at exactly the rate it is
played and the two clocks cannot drift apart; with a cable driver that is only
bounded by dropping samples. Nothing is resampled and no packet is delayed:
Windows just puts one sample more or less into a packet now and then.
While nothing plays, silence is delivered at the same rate.

Bit-perfect, measured on 24 Dec 2026 with random 16-bit data at full scale:

* The card offers 44.1, 48, 88.2 and 96 kHz and takes whichever Windows or
  the player selects (``on_rate`` tells the engine); nothing is resampled
  here. Its samples are 24-bit integers and reach the engine as float32,
  which holds every 24-bit value exactly.
  A player in exclusive mode picks the rate of its file. In shared mode
  Windows mixes every app at ONE rate, the device's format in the Windows
  sound settings, and converts whatever differs before the card sees it: for
  bit-perfect shared playback that format must be the rate of the music
  (``shared_rate`` / ``set_shared_rate``).
* The card tells Windows that it has a volume control of its own with a single
  position (0 dB): the Windows volume slider cannot scale the samples.
* Windows' shared-mode mixer has a limiter that changes everything louder than
  about -0.15 dBFS, on any device. To stay out of its reach the card keeps the
  volume of every app that plays to it at exactly 0.5 (``_guard``) and doubles
  what arrives. Halving and doubling are exact for 16-bit audio (and for
  23 of 24 bits), so what the player sent comes out bit for bit.
* A player in WASAPI exclusive mode bypasses that mixer; then nothing is halved
  and nothing is doubled. The two are told apart by Windows' own level meter
  of the device, which stays at zero during exclusive playback.

What can still change the samples lies in the player: its own volume control
and loudness normalisation. When a stream stops, Windows fades its last ~11 ms
out; the first second of an app that plays to the card for the very first time
is not exact either (its volume is still gliding to 0.5; Windows remembers it
afterwards); and any other sound sent to the card is mixed in by Windows.
"""

from __future__ import annotations

import collections
import ctypes
import os
import socket
import struct
import subprocess
import threading
import time

import numpy as np

NAME = "HopeTech Virtual Sound Card"
MAKER = "HopeTech"
BUSID = b"1-1"
VID, PID = 0x1209, 0x0001           # pid.codes test id: fine here, not for a release
RATES = (44100, 48000, 88200, 96000)   # all offered; the host picks
TICK_MS = 10                        # silence is delivered in pieces of this size
# Players whose catalogue is CD-rate audio. In shared mode Windows gives no way
# to ask a player for the rate of its music, so this list decides (and the
# user can override it); in exclusive mode the player sets the rate itself.
PLAYERS_44K = ("spotify.exe", "applemusic.exe", "itunes.exe", "tidal.exe", "deezer.exe",
               "qobuz.exe", "amazon music.exe", "foobar2000.exe", "musicbee.exe",
               "aimp.exe", "winamp.exe", "roon.exe")
HOLD_S = 0.4                        # audio waits this long for the guard's verdict
TRIM_MAX = 2e-3                     # the clock follows the DAC within 2000 ppm
FB_REFRESH = 3                      # feedback is read every 2**3 ms
_NO_WINDOW = 0x08000000


def _ustr(text: str) -> bytes:
    d = text.encode("utf-16-le")
    return bytes((len(d) + 2, 3)) + d


def find_usbip() -> str | None:
    """Path of usbip-win2's ``usbip.exe``, or None.

    Only where it was put on purpose: the card is an experiment and still has a
    test id (``VID``, ``PID``), so releases neither contain it nor offer the card.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spots = [os.environ.get("AUDIOENHANCER_USBIP", ""),
             os.path.join(root, "vendor", "usbip-win2", "usbip.exe")]
    for p in spots:
        if p and os.path.isfile(p):
            return p
    return None


def driver_installed() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Services\usbip2_ude"):
            return True
    except OSError:
        return False


def available() -> bool:
    return os.name == "nt" and find_usbip() is not None and driver_installed()


class VirtualCard:
    """``on_audio(float32 [n, 2])`` gets the audio, from the card's own thread.
    ``clock()`` returns the seconds of audio the DAC has played, or None."""

    def __init__(self, rate: int = 44100, on_audio=None, clock=None,
                 sample: str = "pcm24", on_rate=None):
        if rate not in RATES:
            raise ValueError(f"the virtual card runs at {RATES}, not {rate}")
        self.rate = rate                    # what the host uses now; it may change
        self._want_rate = rate              # ... as of the newest request on the wire
        # Shared mode: 0 = pick the device format by the app that plays
        # (PLAYERS_44K -> 44.1 kHz, anything else -> 48 kHz), or a fixed rate.
        self.shared_policy = 0
        # While it is plugged in the card is Windows' default output, so players
        # that follow the default need no setting; the old default comes back
        # when it is unplugged.
        self.make_default = True
        self.restore_default = True
        self._relock = False
        self.idle = False               # nobody listens: look after the apps less often
        self.on_audio = on_audio or (lambda x: None)
        self.on_rate = on_rate or (lambda r: None)   # called before audio at a new rate
        self.clock = clock
        # "float32" is kept for other systems: Windows' USB audio driver loads
        # such a card but offers no playback device for it (tried 24 Dec 2026).
        if sample not in ("float32", "pcm24"):
            raise ValueError("sample is 'float32' or 'pcm24'")
        self.sample = sample
        self.frame_bytes = 8 if sample == "float32" else 6      # stereo
        self._maxpkt = (max(RATES) // 1000 + 1) * self.frame_bytes
        serial = f"HTVSCM{'F' if sample == 'float32' else 'P'}1"
        self._strings = {0: bytes.fromhex("04030904"), 1: _ustr(MAKER),
                         2: _ustr(NAME), 3: _ustr(serial)}
        self._device = struct.pack("<BBHBBBBHHHBBBB", 18, 1, 0x0110, 0, 0, 0, 64,
                                   VID, PID, 0x0100, 1, 2, 3, 1)
        self._config = self._make_config()
        self._cfg = self._alt = 0
        self._srv = self._conn = None
        self._alive = False
        self._imported = threading.Event()
        self._queue = []                                # (seq, reply, pcm, packets)
        self._fb = []                                   # feedback requests: (seq, header, descs, n)
        self._cv = threading.Condition()
        self._send = threading.Lock()
        self._threads = []
        self.trim = 0.0                                 # >0: the card asks for more samples
        self._peak = 0.0                                # loudest sample since the guard looked
        self._modes = [(0.0, "plain")]                  # (from when, how the audio arrives)
        self._held_from = float("inf")                  # since when every app is at 0.5
        self.stats = {"packets": 0, "short": 0, "resets": 0, "silence_ms": 0,
                      "frames": 0, "trim_ppm": 0.0, "error_ms": 0.0, "playing": False,
                      "exact": "starting", "undoubled": 0, "rate": rate}

    # ---- descriptors ----
    def _make_config(self) -> bytes:
        # USB stream (1) -> feature unit (3): mute + volume, fixed -> speaker (2)
        ac = (bytes((9, 0x24, 1)) + struct.pack("<HH", 0x0100, 40) + bytes((1, 1))
              + bytes((12, 0x24, 2, 1)) + struct.pack("<H", 0x0101) + bytes((0, 2))
              + struct.pack("<H", 0x0003) + bytes((0, 0))
              + bytes((10, 0x24, 6, 3, 1, 1, 0x03, 0, 0, 0))
              + bytes((9, 0x24, 3, 2)) + struct.pack("<H", 0x0301) + bytes((0, 3, 0)))
        width, bits, tag = (4, 32, 3) if self.sample == "float32" else (3, 24, 1)
        fmt = bytes((8 + 3 * len(RATES), 0x24, 2, 1, 2, width, bits, len(RATES))) + b"".join(
            r.to_bytes(3, "little") for r in RATES)
        body = (bytes((9, 4, 0, 0, 0, 1, 1, 0, 0)) + ac            # AudioControl
                + bytes((9, 4, 1, 0, 0, 1, 2, 0, 0))               # stream, idle
                + bytes((9, 4, 1, 1, 2, 1, 2, 0, 0))               # stream, running
                + bytes((7, 0x24, 1, 1, 1)) + struct.pack("<H", tag) + fmt
                + bytes((9, 5, 0x01, 0x05)) + struct.pack("<H", self._maxpkt)
                + bytes((1, 0, 0x81))                              # asynchronous, 1 ms
                + bytes((7, 0x25, 1, 0x01, 0, 0, 0))               # rate is selectable
                + bytes((9, 5, 0x81, 0x01)) + struct.pack("<H", 3)
                + bytes((1, FB_REFRESH, 0)))                       # feedback
        return (bytes((9, 2)) + struct.pack("<H", 9 + len(body))
                + bytes((2, 1, 0, 0x80, 50)) + body)

    def _record(self) -> bytes:
        return struct.pack("!256s32sIIIHHHBBBBBB", b"/hopetech/virtual-sound-card",
                           BUSID, 1, 1, 2, VID, PID, 0x0100, 0, 0, 0, 1, 1, 2)

    # ---- life cycle ----
    def start(self, timeout: float = 15.0) -> None:
        exe = find_usbip()
        if exe is None or not driver_installed():
            raise RuntimeError("usbip-win2 is not installed (driver and usbip.exe)")
        ctypes.windll.winmm.timeBeginPeriod(1)
        # Windows makes a newly plugged card its default output. Remember what
        # was the default, to give it back when the card is unplugged.
        self._default_before = _default_output()
        self._srv = socket.socket()
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        port = self._srv.getsockname()[1]
        self._alive = True
        t = threading.Thread(target=self._accept, daemon=True, name="vcard-usb")
        t.start()
        self._threads.append(t)
        try:
            r = subprocess.run([exe, "--tcp-port", str(port), "attach", "-r", "127.0.0.1",
                                "-b", BUSID.decode(), "--once", "--terse"],
                               capture_output=True,
                               text=True, timeout=timeout, creationflags=_NO_WINDOW)
        except Exception as e:
            self.stop()
            raise RuntimeError(f"usbip attach failed: {e}") from e
        if r.returncode != 0 or not self._imported.wait(timeout):
            self.stop()
            raise RuntimeError("usbip attach failed: "
                               + (r.stderr or r.stdout or "no answer").strip()[:200])
        digits = "".join(c for c in r.stdout if c.isdigit())
        self._port = int(digits) if digits else None       # hub port, to unplug at once

    def stop(self) -> None:
        """Closing the connection unplugs the card from Windows."""
        self._alive = False
        with self._cv:
            self._cv.notify_all()
        exe, port = find_usbip(), getattr(self, "_port", None)
        if exe and port and self._conn is not None:
            try:        # without this Windows keeps the card for a few seconds
                subprocess.run([exe, "detach", "-p", str(port)], capture_output=True,
                               timeout=5, creationflags=_NO_WINDOW)
            except Exception:
                pass
            self._port = None
        for s in (self._conn, self._srv):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads = []
        self._conn = self._srv = None
        if self.restore_default:
            _restore_default(getattr(self, "_default_before", None))
        self._default_before = None
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass

    def relock(self) -> None:
        """Another clock is behind ``clock`` now: start following it afresh."""
        self._relock = True

    # ---- USB/IP ----
    def _accept(self):
        while self._alive:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                head = conn.recv(8, socket.MSG_WAITALL)
                if len(head) < 8:
                    conn.close()
                    continue
                version, code, _status = struct.unpack("!HHI", head)
                if code == 0x8005:                              # list
                    conn.sendall(struct.pack("!HHII", version, 5, 0, 1) + self._record()
                                 + bytes((1, 1, 0, 0, 1, 2, 0, 0)))
                    conn.close()
                elif code == 0x8003 and self._conn is None:     # import
                    busid = conn.recv(32, socket.MSG_WAITALL).split(b"\0", 1)[0]
                    if busid != BUSID:
                        conn.sendall(struct.pack("!HHI", version, 3, 1))
                        conn.close()
                        continue
                    conn.sendall(struct.pack("!HHI", version, 3, 0) + self._record())
                    self._conn = conn
                    for fn, name in ((self._pace, "vcard-clock"), (self._guard, "vcard-guard")):
                        p = threading.Thread(target=fn, daemon=True, name=name)
                        p.start()
                        self._threads.append(p)
                    self._imported.set()
                    self._serve(conn)
                    return                                      # unplugged: card is done
                else:
                    conn.close()
            except OSError:
                pass

    def _reply(self, data: bytes) -> bool:
        try:
            with self._send:
                self._conn.sendall(data)
            return True
        except (OSError, AttributeError):
            return False

    def _control(self, setup: bytes, data: bytes, length: int):
        bm, req, value, index, limit = struct.unpack("<BBHHH", setup)
        out, status = b"", -32                                  # stall what is unknown
        if bm == 0x80 and req == 6:
            kind, n = value >> 8, value & 255
            out = (self._device if kind == 1 else self._config if kind == 2
                   else self._strings.get(n) if kind == 3 else None)
            status = 0 if out is not None else -32
            out = out or b""
        elif bm == 0x00 and req == 9:
            self._cfg, status = value, 0
        elif bm == 0x80 and req == 8:
            out, status = bytes((self._cfg,)), 0
        elif bm == 0x00 and req == 5:
            status = 0
        elif bm in (0x80, 0x81, 0x82) and req == 0:
            out, status = b"\0\0", 0
        elif bm == 0x01 and req == 11:                          # SET_INTERFACE
            if index == 1:
                self._alt = value
                self.stats["playing"] = bool(value)
            status = 0
        elif bm == 0x81 and req == 10:
            out, status = bytes((self._alt if index == 1 else 0,)), 0
        elif bm == 0x02 and req == 1:                           # CLEAR_FEATURE(halt)
            status = 0
        elif bm == 0x22 and req == 0x01 and value == 0x0100:    # the host sets the rate
            new = int.from_bytes(data[:3], "little") if len(data) >= 3 else 0
            if new in RATES:
                self._want_rate, status = new, 0
        elif bm == 0xA2 and req == 0x81 and value == 0x0100:
            out, status = self._want_rate.to_bytes(3, "little"), 0
        elif bm == 0xA1 and index >> 8 == 3:                    # feature unit, read
            if value >> 8 == 1 and req == 0x81:                 # mute: never
                out, status = b"\0", 0
            elif value >> 8 == 2 and req in (0x81, 0x82, 0x83, 0x84):
                # volume: current = lowest = highest = 0 dB, in steps of 1/256 dB
                out, status = struct.pack("<h", 1 if req == 0x84 else 0), 0
        elif bm == 0x21 and index >> 8 == 3 and req == 0x01:    # ... and write: no effect
            self.stats["volume_writes"] = self.stats.get("volume_writes", 0) + 1
            status = 0
        return (out[:min(limit, length)] if bm & 0x80 else b""), status

    def _serve(self, conn):
        buf = conn.makefile("rb", buffering=1 << 16)
        try:
            while self._alive:
                h = buf.read(48)
                if len(h) < 48:
                    break
                cmd, seq, devid, direction, ep = struct.unpack("!5I", h[:20])
                if cmd == 2:                                    # UNLINK
                    target = struct.unpack("!I", h[20:24])[0]
                    with self._cv:
                        n = len(self._queue) + len(self._fb)
                        self._queue = [q for q in self._queue if q[0] != target]
                        self._fb = [q for q in self._fb if q[0] != target]
                        hit = n != len(self._queue) + len(self._fb)
                    self._reply(struct.pack("!5Ii24x", 4, seq, devid, direction, ep,
                                            -104 if hit else 0))
                    continue
                _flags, length, frame, npkt, _interval = struct.unpack("!Iiiii", h[20:40])
                if length < 0 or length > 1 << 20 or npkt > 1024:
                    break
                iso = npkt not in (0, -1)
                payload = buf.read(length) if not direction and length else b""
                descs = buf.read(16 * npkt) if iso else b""
                if ep == 0:
                    out, status = self._control(h[40:48], payload, length)
                    self._reply(struct.pack("!5Iiiiii8x", 3, seq, devid, direction, ep,
                                            status, len(out), 0, 0, 0) + out)
                elif ep == 1 and not direction and iso:
                    pcm, ret = bytearray(), bytearray()
                    for i in range(npkt):
                        off, ln, _a, _s = struct.unpack_from("!IIII", descs, 16 * i)
                        pcm += payload[off:off + ln]
                        ret += struct.pack("!IIII", off, ln, ln, 0)
                    reply = struct.pack("!5Iiiiii8x", 3, seq, devid, direction, ep,
                                        0, length, frame, npkt, 0) + bytes(ret)
                    with self._cv:
                        self._queue.append((seq, reply, bytes(pcm), npkt,
                                            self._want_rate))
                        self._cv.notify()
                elif ep == 1 and direction and iso:             # feedback request
                    with self._cv:
                        self._fb.append((seq, h[:20], descs, npkt))
                else:
                    self._reply(struct.pack("!5Iiiiii8x", 3, seq, devid, direction, ep,
                                            -32, 0, 0, 0, 0))
        except (OSError, ValueError):
            pass
        finally:
            self._alive = False
            with self._cv:
                self._cv.notify_all()

    # ---- keeping Windows' limiter out of the way ----
    def _halved(self, t: float) -> bool:
        """Did the audio that arrived at ``t`` pass Windows' mixer at volume 0.5?"""
        if t < self._held_from:
            return False
        mode = "plain"
        for since, m in self._modes:
            if since <= t:
                mode = m
        return mode == "shared"

    def _guard(self):
        """Runs as long as the card is plugged in; an app that vanishes in the
        middle of a look at its session must not end it."""
        while self._alive:
            self._guard_run()
            if self.stats["exact"] == "limited":        # pycaw is missing
                return
            time.sleep(0.5)

    def _guard_run(self):
        """Hold every app that plays to the card at volume 0.5, and note from when
        to when the audio is halved (shared mode) or not (exclusive mode)."""
        st = self.stats
        try:
            import comtypes
            from pycaw.pycaw import (AudioUtilities, IAudioMeterInformation,
                                     IAudioSessionManager2, ISimpleAudioVolume)
        except Exception:
            st["exact"] = "limited"         # exact only below -0.2 dBFS
            return
        comtypes.CoInitialize()
        try:
            dev = None
            while self._alive and dev is None:
                try:
                    dev = next((d for d in AudioUtilities.GetAllDevices()
                                if d.FriendlyName and NAME in d.FriendlyName
                                and d.state.name == "Active"), None)
                except Exception:
                    dev = None
                if dev is None:
                    time.sleep(0.3)
            if dev is None:
                return
            raw = dev._dev
            if self.make_default:
                self.make_default = False
                _set_default(dev.id)
            mgr = raw.Activate(IAudioSessionManager2._iid_, 23, None).QueryInterface(
                IAudioSessionManager2)
            meter = raw.Activate(IAudioMeterInformation._iid_, 23, None).QueryInterface(
                IAudioMeterInformation)
            from pycaw.pycaw import IAudioSessionControl2
            import psutil
            mode, unseen, first = "shared", 0, 0.0
            want, agree, checked = 0, 0, 0.0
            st["shared_rate"] = shared_rate(dev.id)
            last = time.perf_counter()
            self._modes = [(0.0, mode)]
            while self._alive:
                now = time.perf_counter()
                sessions = mgr.GetSessionEnumerator()
                loose = False
                playing = []
                for i in range(sessions.GetCount()):
                    ses = sessions.GetSession(i)
                    if ses.GetState() == 1:             # active
                        try:
                            pid = ses.QueryInterface(IAudioSessionControl2).GetProcessId()
                            playing.append(psutil.Process(pid).name().lower() if pid else "")
                        except Exception:
                            playing.append("")
                    vol = ses.QueryInterface(ISimpleAudioVolume)
                    if abs(vol.GetMasterVolume() - 0.5) > 1e-6:
                        loose = True
                        vol.SetMasterVolume(0.5, None)
                if loose:
                    # Windows glides to the new volume for most of a second (seen:
                    # ~0.7 s). Until then the audio is passed on as it comes.
                    self._held_from = time.perf_counter() + 1.0
                elif self._held_from == float("inf"):
                    self._held_from = 0.0
                heard, self._peak = self._peak, 0.0
                bypassed = False                        # exclusive audio right now?
                if meter.GetPeakValue() > 0.0:          # the mixer is playing: shared
                    unseen = 0
                    if mode != "shared":
                        mode = "shared"
                        self._modes = self._modes[-7:] + [(last, mode)]
                elif heard > 1e-4:                      # audio the mixer does not show
                    bypassed = True
                    if unseen == 0:
                        first = last
                    unseen += 1
                    if unseen >= 2 and mode != "exclusive":
                        mode = "exclusive"
                        self._modes = self._modes[-7:] + [(first - 0.05, mode)]
                st["exact"] = "settling" if loose else mode
                # Shared mode: the device format must be the rate of the music,
                # or Windows converts it. Change it only on a steady verdict.
                target = self.shared_policy if self.shared_policy in RATES else (
                    0 if not playing else
                    44100 if any(p in PLAYERS_44K for p in playing) else 48000)
                agree = agree + 1 if target and target == want else 0
                want = target
                if now - checked > 2.0:
                    checked, st["shared_rate"] = now, shared_rate(dev.id)
                if (target and agree >= 5 and not bypassed
                        and st["shared_rate"] not in (None, target)):
                    if set_shared_rate(target):
                        st["shared_rate"] = target
                        self._held_from = time.perf_counter() + 1.0
                    agree = 0
                last = now
                for _ in range(10 if self.idle else 1):
                    time.sleep(0.1)
                    if not self.idle or not self._alive:
                        break
        except Exception as e:
            self._held_from = float("inf")
            st["exact"] = f"limited ({type(e).__name__})"
        finally:
            comtypes.CoUninitialize()

    # ---- the clock ----
    def _feedback(self, now: float):
        """Answer the feedback requests that are due: samples per ms, 10.14."""
        while True:
            with self._cv:
                if not self._fb or self._fb_due > now:
                    return
                seq, head, descs, npkt = self._fb.pop(0)
            value = int(round(self._want_rate / 1000.0 * (1.0 + self.trim) * 16384))
            data = value.to_bytes(3, "little") * npkt
            ret = bytearray()
            for i in range(npkt):
                off, ln, _a, _s = struct.unpack_from("!IIII", descs, 16 * i)
                ret += struct.pack("!IIII", off, ln, 3, 0)
            self._reply(struct.pack("!I", 3) + head[4:]
                        + struct.pack("!iiiii8x", 0, len(data), 0, npkt, 0)
                        + data + bytes(ret))
            self._fb_due = max(self._fb_due, now - 0.05) + npkt * (1 << FB_REFRESH) / 1000.0

    def _emit(self, t_in: float, y):
        """Pass one piece on, doubled if Windows had halved it."""
        if len(y) and self._halved(t_in):
            if float(np.abs(y).max()) > 0.5:            # cannot be halved audio
                self.stats["undoubled"] += 1
            else:
                y *= 2.0                                # exact: only the exponent changes
        try:
            self.on_audio(y)
        except Exception:
            pass

    def _pace(self):
        """Hand out one request, or one piece of silence, per step of the clock."""
        st = self.stats
        next_t = time.perf_counter()
        self._fb_due = next_t
        base = None                     # (card seconds - DAC seconds) when locked
        err = 0.0
        last_ctl = next_t
        owed = 0.0                      # silence: fraction of a sample carried over
        held = collections.deque()      # (when it arrived, audio)
        secs = 0.0                      # seconds of audio taken, whatever the rate
        while self._alive:
            wait = next_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.1:           # the PC stalled: do not race to catch up
                st["resets"] += 1
                next_t = time.perf_counter()
            self._feedback(time.perf_counter())
            with self._cv:
                job = self._queue.pop(0) if self._queue else None
            if job is not None:
                _seq, reply, pcm, npkt, job_rate = job
                if not self._reply(reply):
                    return
                if job_rate != self.rate:       # the host changed the rate
                    while held:                 # what waited belongs to the old one
                        self._emit(*held.popleft())
                    self.rate = job_rate
                    st["rate"] = job_rate
                    try:
                        self.on_rate(job_rate)
                    except Exception:
                        pass
                n = len(pcm) // self.frame_bytes
                if self.sample == "float32":
                    # The very numbers of the Windows mixer, untouched.
                    x = np.frombuffer(pcm, dtype="<f4", count=n * 2).reshape(-1, 2).copy()
                else:
                    a = np.frombuffer(pcm, dtype=np.uint8, count=n * 6).reshape(-1, 3)
                    v = (a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8)
                         | (a[:, 2].astype(np.int32) << 16))
                    # 24-bit integers fit a float32 exactly: nothing is rounded.
                    x = (((v ^ 0x800000) - 0x800000) / 8388608.0).astype(np.float32)
                    x = x.reshape(-1, 2)
                st["packets"] += npkt
                st["short"] += int(n < npkt * (self.rate // 1000 - 1))
                secs += n / self.rate
                step = npkt
                self._peak = max(self._peak, float(np.abs(x).max()) if n else 0.0)
            else:
                # Nobody listens and nothing plays: wake up less often.
                step = TICK_MS * (5 if self.idle and not self._alt else 1)
                owed += self.rate * step / 1000.0 * (1.0 + self.trim)
                n = int(owed)
                owed -= n
                x = np.zeros((n, 2), dtype=np.float32)
                st["silence_ms"] += step
                secs += n / self.rate
            st["frames"] += len(x)
            # The guard needs a moment to see how this audio arrived (halved by
            # Windows or not), so it waits here until the verdict covers it.
            now = time.perf_counter()
            held.append((now, x))
            while held and held[0][0] <= now - HOLD_S:
                self._emit(*held.popleft())
            next_t += step / 1000.0
            # Once a second: follow the DAC. Positive error = the card is ahead.
            now = time.perf_counter()
            if self.clock is not None and now - last_ctl >= 1.0:
                last_ctl = now
                dac = self.clock()
                if self._relock:
                    self._relock, base = False, None
                if dac is None:
                    base = None
                else:
                    ahead = secs - (next_t - now) - dac
                    if base is None:
                        base, err = ahead, 0.0
                    err += 0.08 * ((ahead - base) - err)
                    self.trim = max(-TRIM_MAX, min(TRIM_MAX, -0.03 * err))
                    st["error_ms"] = 1000.0 * err
                    st["trim_ppm"] = 1e6 * self.trim


# ---------------------------------------------------------------------------
# The rate Windows' shared-mode mixer runs the card at
# ---------------------------------------------------------------------------
def _endpoint_id():
    from pycaw.pycaw import AudioUtilities
    for d in AudioUtilities.GetAllDevices():
        if d.FriendlyName and NAME in d.FriendlyName and d.state.name == "Active":
            return d.id
    return None


def _policy():
    import comtypes
    from pycaw.api.policyconfig import IPolicyConfigVista
    return comtypes.CoCreateInstance(
        comtypes.GUID("{294935CE-F637-4E7C-A41B-AB255460B862}"), IPolicyConfigVista,
        comtypes.CLSCTX_ALL)


def shared_rate(dev_id=None):
    """The rate of the card's format in the Windows sound settings, or None.
    Shared-mode audio at any other rate is converted by Windows."""
    try:
        dev = dev_id or _endpoint_id()    # looking it up is slow
        if dev is None:
            return None
        p = _policy().GetDeviceFormat(dev, False)
        rate = ctypes.cast(p, ctypes.POINTER(ctypes.c_uint32 * 2)).contents[1]
        ctypes.windll.ole32.CoTaskMemFree(ctypes.c_void_p(p))
        return int(rate)
    except Exception:
        return None


def set_shared_rate(rate: int) -> bool:
    """Set that format to 24 bit stereo at ``rate``. Players that are running
    lose the device for a moment, as when it is changed in the sound settings."""
    if rate not in RATES:
        return False
    try:
        dev = _endpoint_id()
        if dev is None:
            return False
        # WAVEFORMATEXTENSIBLE: PCM, 2 channels, 24 bit in 3 bytes, front left+right
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 2, rate, rate * 6, 6, 24, 22, 24, 3) + bytes.fromhex(
            "0100000000001000800000aa00389b71")
        buf = ctypes.create_string_buffer(fmt)
        _policy().SetDeviceFormat(dev, ctypes.addressof(buf), ctypes.addressof(buf))
        return shared_rate() == rate
    except Exception:
        return False


def _default_output():
    """Id of Windows' default playback device, or None."""
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities
        comtypes.CoInitialize()
        dev = AudioUtilities.GetSpeakers()
        return getattr(dev, "id", None) or dev.GetId()
    except Exception:
        return None


def _set_default(dev_id) -> None:
    import comtypes
    from pycaw.api.policyconfig import IPolicyConfig
    pc = comtypes.CoCreateInstance(
        comtypes.GUID("{870af99c-171d-4f9e-af0d-e63df40c2bc9}"), IPolicyConfig,
        comtypes.CLSCTX_ALL)
    for role in (0, 1, 2):
        pc.SetDefaultEndpoint(dev_id, role)


def _restore_default(dev_id) -> None:
    """Make ``dev_id`` the default output again, if it is still there and the
    default has moved elsewhere (Windows picks any device when one is removed)."""
    if not dev_id:
        return
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities
        comtypes.CoInitialize()
        for _ in range(20):                 # wait until the card is really gone
            if _endpoint_id() is None:
                break
            time.sleep(0.15)
        if _default_output() == dev_id:
            return
        if not any(d.id == dev_id and d.state.name == "Active"
                   for d in AudioUtilities.GetAllDevices()):
            return
        _set_default(dev_id)
    except Exception:
        pass
