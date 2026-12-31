"""Persistent settings (JSON in %APPDATA%\\AudioEnhancer)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field


def _config_dir() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "AudioEnhancer")
    os.makedirs(d, exist_ok=True)
    return d


CONFIG_PATH = os.path.join(_config_dir(), "config.json")


@dataclass
class Config:
    source_id: str = ""          # "sd:<i>" / "paw:<i>"
    output_id: str = ""          # "sd:<i>"
    preset: str = "Music Restore"
    backend: str = "DSP Restore"
    out_rate: int = 96000
    exclusive: bool = True
    channels: int = 2
    proc_block: int = 1024
    buffer_mode: str = "normal"   # low | normal | safe
    ai_quality: str = "standard"  # standard | high | max
    ai_mode_key: str = "top15"    # UI key: top15 | top12 | top10 | full
    ai_mode: str = "topband"      # topband | full
    ai_hf_cutoff: float = 15000.0
    ai_gain: float = 1.0
    ai_brightness: str = "half"   # half | trim16 | full (FULL AI mode only)
    apollo_profile: str = "balanced"   # fast | balanced | best
    apollo_variant: str = "finetuned"  # finetuned | original
    ai_polish: bool = True        # gentle air/warmth/width on top of the AI
    orchestra_forward: bool = False   # Orchestra: Apollo on the mids, instruments lifted
    stem_levels: dict = field(default_factory=dict)   # Orchestra: {instrument: dB}
    stem_places: dict = field(default_factory=dict)     # Orchestra: {instrument: place, -1 left .. +1 right}
    stem_heights: dict = field(default_factory=dict)    # Orchestra: {instrument: -1 below .. +1 above}
    stage_depth: str = "light"        # Orchestra: off | light | strong, see dsp/space.py
    stage_guess: bool = False         # Orchestra: mark who stands front or back in the recording
    clarity: int = 40                 # Orchestra: instruments apart from each other, 0..100 %
    dehiss: bool = True               # Orchestra: no model hiss between the notes
    orchestra_split: bool = True      # Orchestra: live mixer, if its model is there
    delimiter: bool = False       # De-limiter pre-stage (restore squashed dynamics)
    vcard_rate: int = 0           # virtual sound card, shared mode: 0 = by the app that plays, or a rate
    check_updates: bool = True    # look for a newer release at start-up
    skip_version: str = ""        # release the user chose not to be told about
    skip_models: dict = field(default_factory=dict)   # model changes dismissed: {name: id}
    load_times: dict = field(default_factory=dict)    # {settings: {step: seconds}} of the last start
    autostart: bool = False      # start processing as soon as the app opens
    start_minimized: bool = False
    language: str = "en"         # "tr" | "en" — UI language (default EN)

    @classmethod
    def load(cls) -> "Config":
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            known = {k: v for k, v in data.items() if k in cls.__annotations__}
            return cls(**known)
        except Exception:
            return cls()

    def save(self) -> None:
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=2)
        except Exception:
            pass
