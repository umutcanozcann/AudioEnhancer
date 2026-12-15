"""Audio device discovery across the two backends we use.

* Output + normal capture devices come from ``sounddevice`` (PortAudio/WASAPI),
  which is what the engine opens for playback (exclusive) and for capturing a
  normal input such as the VB-CABLE Output.
* Loopback capture endpoints come from ``pyaudiowpatch`` (PortAudio's WASAPI
  loopback), since this sounddevice/PortAudio build has no loopback support.

Every device gets a string id ``"<backend>:<index>"`` (e.g. ``"sd:9"``,
``"paw:12"``) so the two index spaces never collide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import sounddevice as sd


@dataclass
class Device:
    id: str                 # "sd:<i>" or "paw:<i>"
    name: str
    kind: str               # "output" | "input" | "loopback"
    backend: str            # "sd" | "paw"
    index: int
    channels: int
    default_samplerate: int
    api: str = ""           # host API name
    is_vbcable: bool = False


def refresh():
    """Force PortAudio to re-enumerate (it caches the device list at init, so a
    driver installed after startup - e.g. VB-CABLE - is invisible until this).
    Only safe when no sounddevice stream is open."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def _wasapi_index() -> int:
    for i, a in enumerate(sd.query_hostapis()):
        if a["name"] == "Windows WASAPI":
            return i
    return -1


# Host APIs we offer as capture sources. WASAPI first (lowest latency); WDM-KS
# is included because on some machines the real inputs (line-in, Stereo Mix,
# and sometimes VB-CABLE) live there, not on WASAPI.
_CAPTURE_APIS = ("Windows WASAPI", "Windows WDM-KS")


def _looks_like_cable(name: str) -> bool:
    n = name.lower()
    return "cable" in n or "vb-audio" in n or "voicemeeter" in n


def list_outputs() -> List[Device]:
    """WASAPI render endpoints (the DAC etc.)."""
    wa = _wasapi_index()
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == wa and d["max_output_channels"] > 0:
            out.append(Device(f"sd:{i}", d["name"], "output", "sd", i,
                              d["max_output_channels"],
                              int(d["default_samplerate"]),
                              apis[d["hostapi"]]["name"],
                              _looks_like_cable(d["name"])))
    return out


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
    return out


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
            out.append(Device(
                f"paw:{lb['index']}", lb["name"], "loopback", "paw",
                int(lb["index"]), int(lb["maxInputChannels"]),
                int(lb["defaultSampleRate"]), "WASAPI loopback",
                _looks_like_cable(lb["name"])))
    except Exception:
        pass
    finally:
        p.terminate()
    return out


def all_sources() -> List[Device]:
    """Everything the engine can capture from: normal inputs + loopbacks."""
    return list_capture() + list_loopback()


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
