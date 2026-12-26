"""Keeps the HopeTech Virtual Sound Card plugged in, whether the app runs or not.

``python -m audioenhancer.vcard_host`` is a small program without a window. It
is started when the user logs on (``--install``) and serves the card (see
``vcard``) for the whole session. While AudioEnhancer runs, it connects here
(``RemoteCard``) and gets the card's audio; the card then follows the DAC's
clock and is Windows' default output. While the app does not run, the card
stays in the device list, whatever is played to it is dropped, and the default
output is the device the user had before, so that nothing falls silent.

The two talk over a named pipe of this user. Messages are a letter and data:

    to the app     R rate (u32) | A audio (float32 stereo) | S stats (json)
    from the app   H hello | C DAC seconds, at time (2 doubles) | P rate policy (u32)
                   Q quit (from ``--quit``)

Times are ``time.perf_counter()``, which on Windows is the same clock in every
process. Audio is passed on as the very float32 values the card produced.
"""

from __future__ import annotations

import getpass
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener

import numpy as np

from . import vcard

PIPE = r"\\.\pipe\hopetech-virtual-sound-card-" + "".join(
    c if c.isalnum() else "_" for c in getpass.getuser())
TASK = "HopeTech Virtual Sound Card"
_NO_WINDOW = 0x08000000


# ---------------------------------------------------------------------------
# The program that holds the card
# ---------------------------------------------------------------------------
class _App:
    """One connected AudioEnhancer. Sending never blocks the card's clock."""

    def __init__(self, conn):
        self.conn = conn
        self.out = queue.Queue(maxsize=400)         # ~4 s; an app that hangs loses audio
        self.clock = None                           # (DAC seconds, when)
        threading.Thread(target=self._send, daemon=True, name="host-send").start()

    def put(self, data: bytes):
        try:
            self.out.put_nowait(data)
        except queue.Full:
            pass

    def _send(self):
        try:
            while True:
                data = self.out.get()
                if data is None:
                    return
                self.conn.send_bytes(data)
        except (OSError, ValueError):
            pass


class Host:
    def __init__(self):
        self.listener = Listener(PIPE, "AF_PIPE")   # fails if a host is running already
        self.card = None
        self.app = None
        self.policy = 0
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.before = self._load()                  # the user's own default output

    # ---- the default output ----
    @staticmethod
    def _state_path() -> str:
        from .config import CONFIG_PATH
        return os.path.join(os.path.dirname(CONFIG_PATH), "vcard.json")

    def _load(self):
        try:
            with open(self._state_path(), encoding="utf-8") as f:
                return json.load(f).get("default_before")
        except Exception:
            return None

    def _note_default(self):
        """Remember the default output, unless it is the card itself."""
        now, card = vcard._default_output(), vcard._endpoint_id()
        if now and now != card and now != self.before:
            self.before = now
            try:
                with open(self._state_path(), "w", encoding="utf-8") as f:
                    json.dump({"default_before": now}, f)
            except OSError:
                pass

    def _give_back(self):
        """If the card is the default output, make it the user's device again."""
        card = vcard._endpoint_id()
        if card and self.before and vcard._default_output() == card:
            try:
                vcard._set_default(self.before)
            except Exception:
                pass

    # ---- the card ----
    def _audio(self, x):
        app = self.app
        if app is not None and len(x):
            app.put(b"A" + x.astype(np.float32, copy=False).tobytes())

    def _rate(self, rate):
        app = self.app
        if app is not None:
            app.put(b"R" + struct.pack("<I", rate))

    def _clock(self):
        app = self.app
        c = app.clock if app is not None else None
        if c is None:
            return None
        age = time.perf_counter() - c[1]
        return c[0] + age if age < 2.0 else None

    def _plug_in(self):
        self._note_default()
        card = vcard.VirtualCard(on_audio=self._audio, on_rate=self._rate, clock=self._clock)
        card.make_default = card.restore_default = False
        card.shared_policy = self.policy
        card.idle = self.app is None
        card.start()
        self.card = card
        for _ in range(40):                         # until Windows offers it
            if vcard._endpoint_id() is not None or self.quit.is_set():
                break
            time.sleep(0.25)
        if self.app is not None:
            vcard._set_default(vcard._endpoint_id())
            self._rate(card.rate)
            return
        # Windows makes a new device the default, sometimes a moment later.
        for _ in range(8):
            self._give_back()
            time.sleep(0.25)
            if self.app is not None:
                return

    # ---- the app ----
    def _serve(self, conn):
        app = None
        try:
            while not self.quit.is_set():
                m = conn.recv_bytes()
                kind, data = m[:1], m[1:]
                if kind == b"Q":
                    self.quit.set()
                elif kind == b"H":
                    app = _App(conn)
                    with self.lock:
                        self.app = app
                        card = self.card
                        if card is not None:
                            card.idle = False
                            self._rate(card.rate)
                            card.relock()
                        self._note_default()
                        dev = vcard._endpoint_id()
                        if dev:
                            vcard._set_default(dev)
                elif kind == b"C" and app is not None:
                    app.clock = struct.unpack("<dd", data)
                elif kind == b"P":
                    self.policy = struct.unpack("<I", data)[0]
                    if self.card is not None:
                        self.card.shared_policy = self.policy
        except (EOFError, OSError, struct.error):
            pass
        finally:
            if app is not None:
                app.put(None)
                time.sleep(1.0)                     # the app may only be restarting
                with self.lock:
                    if self.app is app:
                        self.app = None
                        if self.card is not None:
                            self.card.idle = True
                        self._give_back()
            try:
                conn.close()
            except OSError:
                pass

    def _accept(self):
        import comtypes
        comtypes.CoInitialize()

        def serve(conn):
            comtypes.CoInitialize()
            self._serve(conn)
        while not self.quit.is_set():
            try:
                conn = self.listener.accept()
            except OSError:
                time.sleep(0.2)
                continue
            threading.Thread(target=serve, args=(conn,), daemon=True, name="host-app").start()

    def run(self):
        import comtypes
        comtypes.CoInitialize()
        threading.Thread(target=self._accept, daemon=True, name="host-accept").start()
        pause = 1.0
        while not self.quit.is_set():
            card = self.card
            if card is None or not card._alive:     # not plugged yet, or pulled out
                if card is not None:
                    self.card = None
                    card.stop()
                try:
                    self._plug_in()
                    pause = 1.0
                except Exception as e:              # e.g. Windows is still starting
                    self.error = f"{type(e).__name__}: {e}"
                    self.quit.wait(pause)
                    pause = min(30.0, pause * 2)
                    continue
            app = self.app
            if app is not None and self.card is not None:
                app.put(b"S" + json.dumps(self.card.stats).encode())
            self.quit.wait(0.25)
        if self.card is not None:
            self._give_back()
            self.card.stop()


# ---------------------------------------------------------------------------
# What the app uses: looks like a ``vcard.VirtualCard``
# ---------------------------------------------------------------------------
def _connect():
    try:
        return Client(PIPE, "AF_PIPE")
    except OSError:
        return None


def launch() -> None:
    """Start the program that holds the card; harmless when it is running."""
    exe = sys.executable
    pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.Popen([pyw if os.path.isfile(pyw) else exe, "-m", "audioenhancer.vcard_host"],
                     cwd=root, creationflags=_NO_WINDOW | 0x00000200,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


class RemoteCard:
    """The card as held by the host program. ``stop`` leaves it plugged in."""

    def __init__(self, rate: int = 44100, on_audio=None, clock=None, on_rate=None):
        self.rate = rate
        self.on_audio = on_audio or (lambda x: None)
        self.on_rate = on_rate or (lambda r: None)
        self.clock = clock
        self.stats = {"rate": rate, "exact": "starting", "playing": False,
                      "trim_ppm": 0.0, "error_ms": 0.0}
        self._policy = 0
        self._conn = None
        self._alive = False
        self._send_lock = threading.Lock()
        self._threads = []

    @property
    def shared_policy(self) -> int:
        return self._policy

    @shared_policy.setter
    def shared_policy(self, rate: int):
        self._policy = int(rate)
        self._send(b"P" + struct.pack("<I", self._policy))

    def _send(self, data: bytes):
        conn = self._conn
        if conn is not None:
            try:
                with self._send_lock:
                    conn.send_bytes(data)
            except (OSError, ValueError):
                pass

    def _join(self, timeout: float) -> bool:
        """Connect to the host, starting it if there is none."""
        end, launched = time.time() + timeout, False
        while time.time() < end:
            conn = _connect()
            if conn is not None:
                self._conn = conn
                self._send(b"P" + struct.pack("<I", self._policy))
                self._send(b"H")
                return True
            if not launched:
                launch()
                launched = True
            time.sleep(0.2)
        return False

    def start(self, timeout: float = 15.0) -> None:
        if not vcard.available():
            raise RuntimeError("usbip-win2 is not installed (driver and usbip.exe)")
        if not self._join(timeout):
            raise RuntimeError("the virtual sound card program does not answer")
        self._alive = True
        for fn, name in ((self._read, "vcard-read"), (self._tell_clock, "vcard-tell")):
            t = threading.Thread(target=fn, daemon=True, name=name)
            t.start()
            self._threads.append(t)

    def _tell_clock(self):
        while self._alive:
            s = self.clock() if self.clock is not None else None
            if s is not None:
                self._send(b"C" + struct.pack("<dd", s, time.perf_counter()))
            time.sleep(0.1)

    def _read(self):
        try:
            self._read_all()
        finally:                    # closed here: never while a read is pending
            conn, self._conn = self._conn, None
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def _read_all(self):
        while self._alive:
            try:
                m = self._conn.recv_bytes()
                kind = m[:1]
                if kind == b"A":
                    self.on_audio(np.frombuffer(m, dtype=np.float32, offset=1).reshape(-1, 2)
                                  if len(m) % 4 == 1 else np.zeros((0, 2), np.float32))
                elif kind == b"R":
                    self.rate = struct.unpack("<I", m[1:])[0]
                    self.on_rate(self.rate)
                elif kind == b"S":
                    self.stats.update(json.loads(m[1:]))
            except (EOFError, OSError):
                if self._alive:                     # the host went away: get it back
                    self.stats["exact"] = "starting"
                    while self._alive and not self._join(5.0):
                        pass

    def stop(self) -> None:
        self._alive = False                         # the host writes 4 times a second
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads = []


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _powershell(script: str) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-Command", script], capture_output=True, text=True,
                       creationflags=_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:400])
    return r.stdout.strip()


def install_autostart() -> None:
    """A scheduled task of this user: at logon, no window, no time limit."""
    exe = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def q(s):
        return "'" + s.replace("'", "''") + "'"
    _powershell(
        "$ErrorActionPreference='Stop';"
        "$u=[Security.Principal.WindowsIdentity]::GetCurrent().Name;"
        f"$a=New-ScheduledTaskAction -Execute {q(exe)} "
        f"-Argument '-m audioenhancer.vcard_host' -WorkingDirectory {q(root)};"
        "$t=New-ScheduledTaskTrigger -AtLogOn -User $u;"
        "$p=New-ScheduledTaskPrincipal -UserId $u -LogonType Interactive -RunLevel Limited;"
        "$s=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
        "-ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 "
        "-RestartInterval (New-TimeSpan -Minutes 1) -Priority 4;"
        f"Register-ScheduledTask -TaskName {q(TASK)} -Action $a -Trigger $t -Principal $p "
        "-Settings $s -Force | Out-Null")


def remove_autostart() -> None:
    _powershell(f"Unregister-ScheduledTask -TaskName '{TASK}' -Confirm:$false")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--install" in argv:
        install_autostart()
        return 0
    if "--uninstall" in argv:
        remove_autostart()
        return 0
    if "--quit" in argv:
        conn = _connect()
        if conn is not None:
            conn.send_bytes(b"Q")
            time.sleep(0.5)
        return 0
    try:
        host = Host()
    except OSError:
        return 0                                    # one is running already
    host.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
