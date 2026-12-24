"""Start-up check for a newer release, and for changed AI models at their source.

Plain GET requests, in a background thread; nothing about the user or the
PC is sent. Any failure (offline, blocked, malformed reply) is silent: the check
must never get in the way of the audio app. Only the version number and the
"what's new" text are taken from the replies; the text is shown as plain text,
never as links or markup. The pages offered to the user are the constants
below, so a tampered reply cannot send anyone to another address.

The model check only tells; it never downloads. A changed model has not been
tried with this app, its licence may differ, and checkpoints can run code when
loaded, so a new one belongs in a new AudioEnhancer release.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.request
from typing import NamedTuple

GITHUB_API = "https://api.github.com/repos/umutcanozcann/AudioEnhancer/releases/latest"
GITHUB_PAGE = "https://github.com/umutcanozcann/AudioEnhancer/releases/latest"
SITE_FEED = "https://hopetech.tr/software/audio-enhancer/version.json"
SITE_PAGE = "https://hopetech.tr/software/audio-enhancer/"

# (feed, json key, page shown to the user)
SOURCES = ((GITHUB_API, "tag_name", GITHUB_PAGE), (SITE_FEED, "version", SITE_PAGE))


def parse(version) -> tuple | None:
    """'v1.2.0' -> (1, 2, 0). None for anything else, pre-releases included."""
    m = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?", str(version).strip())
    return tuple(int(x or 0) for x in m.groups()) if m else None


def _get_json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={
        "User-Agent": "AudioEnhancer", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read(1_000_000).decode("utf-8-sig"))


NOTES_MAX = 1500


def _plain(text) -> str:
    """Release notes as short plain text: no markup, images or links."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", str(text))
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*`]|^#+ *", "", text, flags=re.M)
    text = re.sub(r"^(\s*)- ", "\\1• ", text, flags=re.M)
    text = re.sub(r"[^\S\n]+\n|\n{3,}", lambda m: "\n\n" if m.group().count("\n") > 1 else "\n",
                  text).strip()
    return text if len(text) <= NOTES_MAX else text[:NOTES_MAX].rsplit("\n", 1)[0] + "\n…"


def _notes(data: dict, lang: str) -> str:
    """What is new, from either feed. The site may give it per language:
    {"notes": {"tr": "...", "en": "..."}}; GitHub gives the release text, of
    which the part under "What's new" is taken."""
    try:
        own = data.get("notes")
        if isinstance(own, dict):
            own = own.get(lang) or own.get("en")
        if isinstance(own, str) and own.strip():
            return _plain(own)
        body = data.get("body")
        if isinstance(body, str):
            m = re.search(r"^## *What's new *$(.*?)(?=^## |\Z)", body, re.M | re.S | re.I)
            return _plain(m.group(1) if m else body)
    except Exception:
        pass
    return ""


def _fetch(url: str, key: str, timeout: float, lang: str = "en"):
    """(version tuple, notes) or None."""
    try:
        data = _get_json(url, timeout)
        v = parse(data[key])
        return (v, _notes(data, lang)) if v else None
    except Exception:
        return None


def find_update(current: str, skip: str = "", timeout: float = 6.0, lang: str = "en"):
    """Return (version, page, notes) of the newest release above ``current``,
    or None. ``notes`` says what is new, "" when no feed told.

    Either source alone is enough. On a tie GitHub's page wins, being listed
    first; the notes are the site's when it has them in the user's language.
    """
    best, notes = None, {}
    for url, key, page in SOURCES:
        got = _fetch(url, key, timeout, lang)
        if got:
            notes.setdefault(got[0], []).append(got[1])
            if best is None or got[0] > best[0]:
                best = (got[0], page)
    if best is None or best[0] <= (parse(current) or (0, 0, 0)):
        return None
    if best[0] == parse(skip):
        return None
    told = [n for n in reversed(notes[best[0]]) if n]
    return ".".join(map(str, best[0])), best[1], told[0] if told else ""


def check_async(current: str, skip: str, callback, lang: str = "en") -> None:
    """Run ``find_update`` in a daemon thread; ``callback(version, page, notes)``
    is called from that thread, only when there is an update."""
    def run():
        found = find_update(current, skip, lang=lang)
        if found:
            callback(*found)
    threading.Thread(target=run, daemon=True, name="update-check").start()


# ---------------------------------------------------------------------------
# AI models
# ---------------------------------------------------------------------------
class Model(NamedTuple):
    name: str
    local: str       # a file under models/ that is there when it is installed
    feed: str        # Hugging Face or GitHub file listing
    page: str        # shown to the user
    pinned: dict     # file -> id of the version this release was tested with
    known: tuple = ()   # other model files already there then
    match: str = ""     # release feeds: only files with this in their name


# Ids are SHA-256 on Hugging Face and git blob ids on GitHub. They belong to the
# files themselves: a README edit in the same repository is not an update.
MODELS = (
    Model("FlashSR", "flashsr/weights/student_ldm.pth",
          "https://huggingface.co/api/models/laion/"
          "FlashSR_One-step_Versatile_Audio_Super-resolution/tree/main/weights",
          "https://huggingface.co/laion/FlashSR_One-step_Versatile_Audio_Super-resolution",
          {"student_ldm.pth": "f5c373b8748327d69b923c3f2de802a2f5b07f3ede01a1c528a4e5f92ce34ff3",
           "sr_vocoder.pth": "3c3f030afc1cbf5d6c555cb5b895fdf61806e1237da19318f3d6a846943c0af3",
           "vae.pth": "7dbbea1f52832625a899344bfa91d48e7fd9499db95cf0b8e6d1ee065c3f4e09"}),
    Model("Apollo", "apollo/pytorch_model.bin",
          "https://huggingface.co/api/models/JusperLee/Apollo/tree/main",
          "https://huggingface.co/JusperLee/Apollo",
          {"pytorch_model.bin":
           "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76"}),
    Model("De-limiter", "delimiter/all.pth",
          "https://api.github.com/repos/jeonchangbin49/De-limiter/contents/weight",
          "https://github.com/jeonchangbin49/De-limiter",
          {"all.pth": "8f7daf0f3184bf0e66782bd27cd4b188a51e3777"}),
    # Demucs lists its pretrained models in small yaml files that name the weights.
    Model("Demucs", "orchestra/weights/f7e0c4bc-ba3fe64a.th",
          "https://api.github.com/repos/adefossez/demucs/contents/demucs/remote",
          "https://github.com/adefossez/demucs",
          {"htdemucs_ft.yaml": "ba5c69c272770f5e5db3dd5fcda75b94ba523250"},
          ("hdemucs_mmi.yaml", "htdemucs.yaml", "htdemucs_6s.yaml", "mdx.yaml",
           "mdx_extra.yaml", "mdx_extra_q.yaml", "mdx_q.yaml", "repro_mdx_a.yaml",
           "repro_mdx_a_hybrid_only.yaml", "repro_mdx_a_time_only.yaml")),
    # The live mixer; a new version would be a new file in a later release.
    Model("MVSep Mega 53", "mega53/mega53.ckpt",
          "https://api.github.com/repos/ZFTurbo/Music-Source-Separation-Training/"
          "releases?per_page=30",
          "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases",
          {"mvsep_mega_model_bs_roformer_53_stems_v1.ckpt":
           "sha256:c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f"},
          ("mvsep_mega_model_bs_roformer_53_stems.yaml",), match="mega"),
)
MODEL_FILES = (".bin", ".pth", ".pt", ".th", ".ckpt", ".safetensors", ".yaml")
MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _model_change(m: Model, timeout: float) -> str | None:
    """Id of what is at the source now, if it is not what was tested.

    None when nothing changed and also when that cannot be told (offline, an
    error reply, a file that was moved): only a certain change is reported.
    """
    try:
        now = {}
        files = _get_json(m.feed, timeout)
        if files and "assets" in files[0]:      # GitHub releases: their files
            files = [dict(a, path=a["name"], sha=a["digest"])
                     for r in files for a in r["assets"] if m.match in a["name"]]
        for f in files:
            name = f["path"].rsplit("/", 1)[-1]
            if name in m.pinned or (name.endswith(MODEL_FILES) and name not in m.known):
                now[name] = str((f.get("lfs") or {}).get("oid") or f.get("sha") or f["oid"])
    except Exception:
        return None
    if not m.pinned.keys() <= now.keys() or now == m.pinned:
        return None
    return hashlib.sha256(json.dumps(now, sort_keys=True).encode()).hexdigest()[:16]


def find_model_updates(skip: dict, timeout: float = 6.0, root: str = MODELS_DIR) -> list:
    """[(name, page, id)] of the installed models that changed at their source,
    without the ones whose id the user dismissed (``skip``: {name: id})."""
    found = []
    for m in MODELS:
        if os.path.isfile(os.path.join(root, *m.local.split("/"))):
            new = _model_change(m, timeout)
            if new and skip.get(m.name) != new:
                found.append((m.name, m.page, new))
    return found


def check_models_async(skip: dict, callback) -> None:
    """Like ``check_async``; ``callback(list)`` only when a model changed."""
    skip = dict(skip) if isinstance(skip, dict) else {}

    def run():
        found = find_model_updates(skip)
        if found:
            callback(found)
    threading.Thread(target=run, daemon=True, name="model-check").start()
