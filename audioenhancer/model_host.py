"""Runs a heavy AI backend in a program of its own.

The window draws 300 frames a second, the DAC callback must be on time, and
the model launches thousands of GPU kernels per second. All of that is Python,
and one Python program does one thing at a time: with many instruments on the
stage the model got slower than the music and the buffers ran over (measured on
24 Dec 2026: windows of 4.7 s for 4.48 s of audio, 3.8 s when it runs alone).

``RemoteBackend`` looks like the backend it stands for. Its ``render_stems``
hands the input over and returns what is finished; the work happens in
``python -m audioenhancer.model_host <pipe>``. Closing it ends that program,
which also gives all of its GPU memory back at once.
"""

from __future__ import annotations

import collections
import faulthandler
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from multiprocessing.connection import Client, Listener

import numpy as np

from . import progress
from .backends.base import EnhancerBackend

MAX_WAIT = 16.0             # seconds of input that may pile up before some is dropped
PIECE = 8192                # frames per message: short copies, short pauses
_NO_WINDOW = 0x08000000
LOG = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"),
                   "AudioEnhancer", "model.log")     # why it ended, if it did


class RemoteBackend(EnhancerBackend):
    def __init__(self, spec: dict, cancelled=lambda: False):
        """spec: {"orchestra": kwargs, "delimiter": kwargs or None}. Loading
        stops at once when ``cancelled()`` becomes true."""
        self._cancelled = cancelled
        self._reason = ""
        self._conn = self._proc = None
        self._out = collections.deque()
        self._error = None
        self.hurried = 0            # windows done with less care to catch up
        self.took = 0.0             # seconds the last window took
        self.waiting = 0.0          # seconds of input the model has not started on
        self._lock = threading.Lock()
        self.depths = {}            # instrument -> 0 back, 2 front, in the recording
        self._watching = False
        self.slot_events = []
        self.ended = ""             # set when the program is gone for good
        self._pipe = r"\\.\pipe\audioenhancer-model-" + uuid.uuid4().hex
        try:
            info = self._launch(spec)
        except Exception as e:
            info = {"reason": f"{type(e).__name__}: {e}"}
        for k in ("name", "stems", "clear", "slots", "out_rate"):
            setattr(self, k, info.get(k, getattr(EnhancerBackend, k, 0)))
        self._latency = info.get("latency_ms", 0.0)
        self._reason = info.get("reason", "")
        self.work_s = info.get("work_s", 0.0)
        if self._reason:
            self.close()
            return
        self._channels = 4 + 2 * len(self.stems) + 2 * len(self.clear)
        threading.Thread(target=self._read, daemon=True, name="model-read").start()

    def _launch(self, spec) -> dict:
        exe = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        key = os.urandom(24)
        with Listener(self._pipe, "AF_PIPE", authkey=key) as listener:
            self._proc = subprocess.Popen(
                [exe if os.path.isfile(exe) else sys.executable,
                 *(["-s"] if sys.flags.no_user_site else []), "-m",
                 "audioenhancer.model_host", self._pipe],
                cwd=root, creationflags=_NO_WINDOW, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env={**os.environ, "AUDIOENHANCER_NO_ASIO": "1"})
            self._proc.stdin.write(key.hex().encode() + b"\n")
            self._proc.stdin.flush()
            got = {}

            def accept():
                try:
                    got["conn"] = listener.accept()
                except Exception as e:  # noqa: BLE001
                    got["error"] = e
            t = threading.Thread(target=accept, daemon=True)
            t.start()
            while t.is_alive():
                t.join(0.1)
                if self._cancelled():
                    raise RuntimeError("cancelled")
                if self._proc.poll() is not None:
                    raise RuntimeError("the model program ended while starting")
        if "conn" not in got:
            raise RuntimeError(str(got.get("error")))
        self._conn = got["conn"]
        self._conn.send(("build", spec))
        while True:
            while not self._conn.poll(0.1):
                if self._cancelled():
                    raise RuntimeError("cancelled")
            kind, data = self._conn.recv()
            if kind == "step":
                progress.step(data)
            elif kind == "ready":
                return data

    def _read(self):
        try:
            while True:
                kind, data = self._conn.recv()
                if kind == "out":
                    events, self.waiting, self.took, self.hurried, *more = data
                    self.depths = more[0] if more and self._watching else {}
                    raw = self._conn.recv_bytes()
                    self._out.append((np.frombuffer(raw, dtype=np.float32)
                                      .reshape(-1, self._channels), events))
                elif kind == "error":
                    self._error = data
        except (EOFError, OSError, AttributeError, TypeError):
            proc = self._proc
            if self._conn is not None and proc is not None:
                try:
                    code = proc.wait(2)
                except subprocess.TimeoutExpired:
                    code = "still running"
                self.ended = f"the model program ended (code {code}), see {LOG}"

    # ---- what the engine calls ----
    def is_available(self) -> bool:
        return not self._reason

    @property
    def unavailable_reason(self) -> str:
        return self._reason

    @property
    def latency_ms(self) -> float:
        return self._latency

    def _send(self, *msg):
        conn = self._conn
        if conn is None:
            raise RuntimeError("the model program is closed")
        with self._lock:
            conn.send(msg[:2])
            if len(msg) > 2:
                conn.send_bytes(msg[2])

    def set_in_rate(self, rate: int) -> bool:
        self._send("rate", int(rate))
        return True

    def set_shaping(self, blend: float) -> None:
        self._send("blend", float(blend))

    def watch_depth(self, on: bool) -> None:
        """Judge how far back the instruments stand in the recording, or not."""
        if on != self._watching:
            self._send("depth", bool(on))
            self._watching = on
            self.depths = {}

    def render_stems(self, block: np.ndarray, ref: np.ndarray | None = None):
        if self.ended:
            raise RuntimeError(self.ended)
        if self._error:
            text, self._error = self._error, None
            raise RuntimeError(text)
        if len(block):
            self._send("in", None, np.ascontiguousarray(block, dtype=np.float32).tobytes())
        self.slot_events, parts, n = [], [], 0
        while self._out:
            y, events = self._out.popleft()
            self.slot_events += [(n + off, names) for off, names in events]
            parts.append(y)
            n += len(y)
        y = (np.concatenate(parts) if parts
             else np.zeros((0, self._channels), dtype=np.float32))
        return y[:, :2], y[:, 2:4], y[:, 4:]

    def close(self) -> None:
        conn, self._conn = self._conn, None
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        self._out.clear()


# ---------------------------------------------------------------------------
# The other side
# ---------------------------------------------------------------------------
class _Steps:
    def __init__(self, conn):
        self.conn = conn

    def enter(self, name):
        if name is not None:
            self.conn.send(("step", name))


def _build(spec):
    from .backends import OrchestraBackend
    be = OrchestraBackend(**spec["orchestra"])
    if spec.get("delimiter") and be.is_available():
        from .backends.delimiter_backend import DeLimiterStage
        progress.step("delimiter")
        be = DeLimiterStage(be, **spec["delimiter"])
    return be


def _full_speed():
    """Windows 11 runs programs without a window on slow cores at low clocks
    ("efficiency mode"). The kernels are launched from here: ask not to."""
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG),
                    ("state", wintypes.ULONG)]
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                            ctypes.c_void_p, wintypes.DWORD]
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        me, st = k.GetCurrentProcess(), State(1, 1 | 4, 0)  # speed, timer: never throttle
        k.SetProcessInformation(me, 4, ctypes.byref(st), ctypes.sizeof(st))
        k.SetPriorityClass(me, 0x00008000)                  # above normal
        # The same for the graphics card's queue: the desktop and other programs
        # draw on it too, and the music cannot wait for them. 4 high, 3 above normal.
        gdi = ctypes.WinDLL("gdi32")
        gdi.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.c_int]
        for level in (4, 3):
            st = gdi.D3DKMTSetProcessSchedulingPriorityClass(me, level) & 0xFFFFFFFF
            print(f"gpu priority {level}: {st:#x}", file=sys.stderr)
            if st == 0:
                break
        ctypes.WinDLL("winmm").timeBeginPeriod(1)           # sleeps of 1 ms, not 15
    except (OSError, AttributeError):
        pass


def _work_s(be) -> float:
    model = getattr(getattr(be, "inner", be), "_model", None)
    return getattr(getattr(model, "_pacer", None), "work_s", 0.0)


def _watch(info):
    """Judges how far back the instruments stand in the recording."""
    try:
        from .dsp.depth import Watch
        k = info["slots"]
        return Watch(info["out_rate"], info["stems"][:len(info["stems"]) - k])
    except Exception:  # noqa: BLE001 - the music does not depend on it
        traceback.print_exc()
        return None


def main() -> int:
    key = bytes.fromhex(sys.stdin.buffer.readline().strip().decode())
    conn = Client(sys.argv[1], "AF_PIPE", authkey=key)
    sys.stdout = open(os.devnull, "w")
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        sys.stderr = open(LOG, "w", encoding="utf-8", buffering=1)
        faulthandler.enable(sys.stderr)
    except OSError:
        sys.stderr = sys.stdout
    _full_speed()
    kind, spec = conn.recv()
    progress._active = _Steps(conn)
    try:
        be = _build(spec)
        info = {"name": be.name, "stems": tuple(be.stems),
                "clear": tuple(be.clear), "slots": int(getattr(be, "slots", 0)),
                "out_rate": spec["orchestra"]["out_rate"], "latency_ms": be.latency_ms,
                "work_s": _work_s(be),
                "reason": "" if be.is_available() else be.unavailable_reason or "not available"}
    except Exception as e:  # noqa: BLE001
        be, info = None, {"reason": f"{type(e).__name__}: {e}"}
    progress._active = None
    conn.send(("ready", info))
    if info["reason"]:
        return 1

    model = getattr(getattr(be, "inner", be), "_model", None)
    todo, more = collections.deque(), threading.Event()
    rate = spec["orchestra"]["in_rate"]
    watch = None                        # only while the app asks for it
    names = [""] * info["slots"]        # who is in the slots now

    def waiting():
        return sum(len(d) for k, d in list(todo) if k == "in") / rate

    def read():
        try:
            while True:
                kind, data = conn.recv()
                if kind == "in":
                    data = np.frombuffer(conn.recv_bytes(), dtype=np.float32).reshape(-1, 2)
                todo.append((kind, data))
                more.set()
        except (EOFError, OSError):
            os._exit(0)                 # the app is gone
    threading.Thread(target=read, daemon=True).start()

    while True:
        more.wait()
        more.clear()
        while todo:
            kind, data = todo.popleft()
            try:
                if kind == "rate":
                    be.set_in_rate(data)
                    rate = data
                    continue
                if kind == "blend":
                    getattr(be, "inner", be).set_shaping(blend=data)
                    continue
                if kind == "depth":
                    if watch is not None:
                        watch.close()
                    watch = _watch(info) if data else None
                    continue
                blocks = [data]         # everything that waits, up to a new rate
                while todo and todo[0][0] == "in":
                    blocks.append(todo.popleft()[1])
                if sum(map(len, blocks)) > MAX_WAIT * rate:
                    # The PC cannot keep up: better one gap than an ever longer delay.
                    while len(blocks) > 1 and sum(map(len, blocks)) > 0.4 * MAX_WAIT * rate:
                        blocks.pop(0)
                    conn.send(("error", "the graphics card cannot keep up"))
                be.backlog = waiting()
                t0 = time.perf_counter()
                y = np.hstack(be.render_stems(np.concatenate(blocks)))
                took = time.perf_counter() - t0
                events = list(getattr(be, "slot_events", ()))
                if events:
                    names = list(events[-1][1])
                for i in range(0, len(y), PIECE):
                    part = np.ascontiguousarray(y[i:i + PIECE], dtype=np.float32)
                    conn.send(("out", ([(off - i, names) for off, names in events
                                        if i <= off < i + PIECE], waiting(), took,
                                       getattr(model, "hurried", 0))
                               + ((watch.result,) if watch else ())))
                    conn.send_bytes(part.tobytes())
                if watch is not None and not getattr(model, "hurry", 0):
                    watch.feed(y[:, 4:4 + 2 * len(info["stems"])], names)
            except (OSError, EOFError):
                return 0
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                conn.send(("error", f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    raise SystemExit(main())
