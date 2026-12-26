"""Audio device discovery across the two backends we use.

* Output + normal capture devices come from ``sounddevice`` (PortAudio/WASAPI),
  which is what the engine opens for playback (exclusive) and for capturing a
  normal input such as the VB-CABLE Output.
* Loopback capture endpoints come from ``pyaudiowpatch`` (PortAudio's WASAPI
  loopback), since this sounddevice/PortAudio build has no loopback support.

* ASIO outputs are listed too when the ASIO-enabled PortAudio DLL is loaded
  (see ``audioenhancer/__init__.py``).

Every device gets a string id ``"<backend>:<host api>|<name>"``. PortAudio
indices are deliberately not used: they shift when a driver is added and when
the ASIO DLL is loaded. ``resolve_id`` maps ids saved by older versions
(``"sd:9"``, ``"paw:12"``) to the new form.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import sounddevice as sd


@dataclass
class Device:
    id: str                 # "sd:<api>|<name>" or "paw:<api>|<name>"
    name: str
    kind: str               # "output" | "input" | "loopback"
    backend: str            # "sd" | "paw" | "vcard"
    index: int
    channels: int
    default_samplerate: int
    api: str = ""           # host API name
    is_vbcable: bool = False


def _make_ids(devices: List[Device]) -> List[Device]:
    """Name-based ids; identical names get #2, #3... in enumeration order."""
    seen: dict = {}
    for d in devices:
        base = f"{d.backend}:{d.api}|{d.name}"
        seen[base] = seen.get(base, 0) + 1
        d.id = base if seen[base] == 1 else f"{base}#{seen[base]}"
    return devices


def resolve_id(devices: List[Device], saved: str) -> str:
    """Return the current id for a saved one ("" if the device is gone)."""
    if any(d.id == saved for d in devices):
        return saved
    backend, _, idx = (saved or "").partition(":")
    if not idx.isdigit():
        return ""
    idx = int(idx)
    if backend == "sd":
        # Old ids were indices of the DLL without ASIO. ASIO devices sit in the
        # middle of the list and push everything after them up.
        asio = [i for i, d in enumerate(sd.query_devices())
                if sd.query_hostapis(d["hostapi"])["name"] == "ASIO"]
        if asio and idx >= asio[0]:
            idx += len(asio)
    for d in devices:
        if d.backend == backend and d.index == idx:
            return d.id
    return ""


def refresh():
    """Force PortAudio to re-enumerate (it caches the device list at init, so a
    driver installed after startup - e.g. VB-CABLE - is invisible until this).
    Only safe when no sounddevice stream is open."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


# Host APIs we offer as capture sources. WASAPI first (lowest latency); WDM-KS
# is included because on some machines the real inputs (line-in, Stereo Mix,
# and sometimes VB-CABLE) live there, not on WASAPI.
VIRTUAL = "HopeTech Virtual Sound Card"     # vcard.NAME, always plugged in
_CAPTURE_APIS = ("Windows WASAPI", "Windows WDM-KS")


def _looks_like_cable(name: str) -> bool:
    n = name.lower()
    return "cable" in n or "vb-audio" in n or "voicemeeter" in n


def list_outputs() -> List[Device]:
    """WASAPI render endpoints (the DAC etc.), then ASIO drivers if any."""
    apis = sd.query_hostapis()
    wanted = {i for i, a in enumerate(apis)
              if a["name"] in ("Windows WASAPI", "ASIO")}
    out = []
    for i, d in enumerate(sd.query_devices()):
        if (d["hostapi"] in wanted and d["max_output_channels"] >= 2
                and VIRTUAL not in d["name"]):      # our own source: a feedback loop
            out.append(Device(f"sd:{i}", d["name"], "output", "sd", i,
                              d["max_output_channels"],
                              int(d["default_samplerate"]),
                              apis[d["hostapi"]]["name"],
                              _looks_like_cable(d["name"])))
    out.sort(key=lambda x: x.api == "ASIO")     # WASAPI first
    return _make_ids(out)


def list_capture() -> List[Device]:
    """Normal capture endpoints (VB-CABLE Output, line-in, Stereo Mix, ...)
    across the host APIs in ``_CAPTURE_APIS``."""
    apis = sd.query_hostapis()
    wanted = {i for i, a in enumerate(apis) if a["name"] in _CAPTURE_APIS}
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] in wanted and d["max_input_channels"] > 0:
            out.append(Device(f"sd:{i}", d["name"], "input", "sd", i,
                              d["max_input_channels"],
                              int(d["default_samplerate"]),
                              apis[d["hostapi"]]["name"],
                              _looks_like_cable(d["name"])))
    return _make_ids(out)


def list_loopback() -> List[Device]:
    """Loopback capture of render endpoints, via pyaudiowpatch (optional)."""
    out = []
    try:
        import pyaudiowpatch as pyaudio
    except Exception:
        return out
    p = pyaudio.PyAudio()
    try:
        for lb in p.get_loopback_device_info_generator():
            if VIRTUAL in lb["name"]:       # offered directly, see list_virtual
                continue
            out.append(Device(
                f"paw:{lb['index']}", lb["name"], "loopback", "paw",
                int(lb["index"]), int(lb["maxInputChannels"]),
                int(lb["defaultSampleRate"]), "WASAPI loopback",
                _looks_like_cable(lb["name"])))
    except Exception:
        pass
    finally:
        p.terminate()
    return _make_ids(out)


def list_virtual(rate: int = 44100) -> List[Device]:
    """The built-in virtual sound card, when usbip-win2 is installed. It is not
    a capture endpoint: the engine plugs it in when it starts (see vcard.py)."""
    try:
        from . import vcard
        if not vcard.available():
            return []
        # Only a first guess: the card reports the real rate when audio starts.
        rate = rate if rate in vcard.RATES else vcard.RATES[0]
        return [Device(f"vcard:{vcard.NAME}", vcard.NAME, "virtual", "vcard", -1, 2,
                       rate, "USB/IP")]
    except Exception:
        return []


def all_sources(virtual_rate: int = 44100) -> List[Device]:
    """Everything the engine can capture from: the virtual card, normal inputs
    and loopbacks."""
    return list_virtual(virtual_rate) + list_capture() + list_loopback()


def default_output() -> Device | None:
    outs = list_outputs()
    if not outs:
        return None
    dflt = sd.default.device[1]
    for d in outs:
        if d.index == dflt:
            return d
    return outs[0]


def find_vbcable_source() -> Device | None:
    for d in all_sources():
        if d.is_vbcable:
            return d
    return None
