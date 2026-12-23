"""
AudioEnhancer — Portable AI Setup (bootstrap)
=============================================
Self-installs EVERYTHING from PUBLIC sources only. We host nothing; the user's
own PC downloads each piece from where it officially lives.

Public sources used
-------------------
  Python 3.12 (embeddable)        python.org
  torch + torchaudio (CUDA 12.4)  PyTorch wheel index
  numpy/scipy/soxr/sounddevice/PyAudioWPatch/soundfile/PyQt5/huggingface_hub   PyPI
  FlashSR weights                 HuggingFace  laion/FlashSR_One-step_...
  De-limiter weights              GitHub       jeonchangbin49/De-limiter/weight
  Apollo weights                  HuggingFace  JusperLee/Apollo
  Apollo look2hear + config       GitHub       JusperLee/Apollo

Run
---
  python setup_portable.py [--install-dir DIR] [--ai-only] [--skip-torch]

The same file is compiled to a small bootstrap .exe (PyInstaller, no torch);
when frozen it extracts the bundled app code, otherwise it copies it from the
project tree next to this script.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# ----------------------------------------------------------------------------
# Configuration — every URL below is a PUBLIC source. Nothing is ours.
# ----------------------------------------------------------------------------
PY_VERSION = "3.12.8"
PY_EMBED_URL = (
    f"https://www.python.org/ftp/python/{PY_VERSION}/"
    f"python-{PY_VERSION}-embed-amd64.zip"
)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
TORCH_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH_PKGS = ["torch==2.6.0", "torchaudio==2.6.0", "torchvision==0.21.0"]
BASE_PKGS = [
    "numpy", "scipy", "soxr", "sounddevice>=0.5.6", "PyAudioWPatch",
    # PyQt5 5.15.12 crashes as soon as QApplication is created (seen 2026-12-23).
    "soundfile", "PyQt5==5.15.11", "PyQt5-Qt5==5.15.2", "huggingface_hub",
    # needed by the model code (FlashSR, Apollo)
    "safetensors", "librosa", "einops", "matplotlib", "PyYAML", "omegaconf", "tqdm",
    "transformers<5", "timm",
]

FLASHSR_REPO = "laion/FlashSR_One-step_Versatile_Audio_Super-resolution"
FLASHSR_WEIGHTS = ("student_ldm.pth", "sr_vocoder.pth", "vae.pth")
APOLLO_REPO = "JusperLee/Apollo"
DELIM_RAW = "https://raw.githubusercontent.com/jeonchangbin49/De-limiter/main/weight/"
DELIM_FILES = ["all.pth", "all.json"]
APOLLO_CODE_ZIP = "https://github.com/JusperLee/Apollo/archive/refs/heads/main.zip"

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "installer" else HERE


def project_icon() -> Path | None:
    """app.ico from the bundle (frozen) or the project tree."""
    meipass = getattr(sys, "_MEIPASS", None)
    for base in ([Path(meipass)] if meipass else []) + [PROJECT_ROOT]:
        ico = base / "app.ico"
        if ico.is_file():
            return ico
    return None


def log(msg: str) -> None:
    print(f"[setup] {msg}", flush=True)


class SetupError(RuntimeError):
    """A step failed; the message says which one."""


def run(cmd: list[str], **kw) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.call([str(c) for c in cmd], **kw)


def must_run(what: str, cmd: list[str]) -> None:
    """Run a step that the installation cannot do without."""
    rc = run(cmd)
    if rc != 0:
        raise SetupError(f"{what} failed (exit code {rc}); the lines above say why")


def download(url: str, dest: Path, chunk=1 << 16) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"download -> {dest.name}  ({url})")
    req = urllib.request.Request(url, headers={"User-Agent": "AudioEnhancer-Setup"})
    # Write under a temporary name, so a cut-off download is never taken for the file.
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(req) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                pct = done * 100 // total
                if pct % 10 == 0 and pct != getattr(download, "_last", -10):
                    download._last = pct
                    log(f"  {pct}%  ({done//1_048_576} MB)")
    if total and done != total:
        part.unlink(missing_ok=True)
        raise SetupError(f"download of {dest.name} was cut off ({done} of {total} bytes)")
    os.replace(part, dest)


# ----------------------------------------------------------------------------
# 1) Python runtime (embeddable) + pip
# ----------------------------------------------------------------------------
def enable_packages(pydir: Path) -> None:
    """Make the embeddable Python see site-packages (pip) and the app folder.

    Its ``._pth`` file ships with the line ``#import site`` commented out. While
    that file exists, Python also ignores the current directory, so the install
    folder (``..``) has to be listed for ``-m audioenhancer.app`` to work.
    """
    pth = next(pydir.glob("python*._pth"), None)
    if pth is None:
        raise SetupError(f"no ._pth file in {pydir}")
    old = pth.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in old.splitlines()]
    lines = [ln for ln in lines if ln not in ("import site", "#import site", "# import site", "..")]
    new = "\n".join(lines + ["..", "import site"]) + "\n"
    if new != old:
        pth.write_text(new, encoding="utf-8")
        log("enabled site-packages and the app folder in ._pth")


def provision_python(install: Path) -> Path:
    pydir = install / "python"
    pyexe = pydir / "python.exe"
    if pyexe.exists():
        log("python already provisioned")
    else:
        zip_path = install / "_python_embed.zip"
        download(PY_EMBED_URL, zip_path)
        pydir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(pydir)
        zip_path.unlink(missing_ok=True)

    # On every run: this also repairs folders made by the 1.0.0 installer.
    enable_packages(pydir)
    if run([pyexe, "-s", "-m", "pip", "--version"]) != 0:
        getpip = install / "_get_pip.py"
        download(GET_PIP_URL, getpip)
        must_run("installing pip", [pyexe, "-s", getpip, "--no-warn-script-location"])
        getpip.unlink(missing_ok=True)
    return pyexe


def pip_install(pyexe: Path, pkgs: list[str], index: str | None = None) -> None:
    # -s: packages in the user's own site-packages must not count as installed
    cmd = [pyexe, "-s", "-m", "pip", "install", "--no-warn-script-location"]
    if index:
        cmd += ["--index-url", index]
    cmd += pkgs
    # A multi-GB download can arrive damaged. pip checks its SHA-256 and refuses it;
    # downloading again is the cure, and the check stays in force every time.
    for attempt in range(1, 4):
        if run(cmd) == 0:
            return
        log(f"package installation failed (attempt {attempt} of 3)")
    raise SetupError("installing Python packages failed; the lines above say why")


# ----------------------------------------------------------------------------
# 2) Models — all from public hosts
# ----------------------------------------------------------------------------
def _hf_snapshot(pyexe: Path, repo: str, dest: Path) -> None:
    """Use the provisioned python's huggingface_hub to mirror a repo."""
    code = (
        "from huggingface_hub import snapshot_download;"
        f"snapshot_download({repo!r}, local_dir={str(dest)!r}, max_workers=4)"
    )
    must_run(f"downloading {repo}", [pyexe, "-s", "-c", code])


def download_models(pyexe: Path, install: Path) -> None:
    models = install / "models"

    # FlashSR (HuggingFace)
    weights = models / "flashsr" / "weights"
    if not all((weights / w).is_file() for w in FLASHSR_WEIGHTS):
        log("FlashSR from HuggingFace ...")
        _hf_snapshot(pyexe, FLASHSR_REPO, models / "flashsr")

    # De-limiter (GitHub raw)
    delim = models / "delimiter"
    if not all((delim / fn).is_file() for fn in DELIM_FILES):
        log("De-limiter from GitHub ...")
        delim.mkdir(parents=True, exist_ok=True)
        for fn in DELIM_FILES:
            download(DELIM_RAW + fn, delim / fn)

    # Apollo: weights (HF) + look2hear code/config (GitHub)
    apollo = models / "apollo"
    if not (apollo / "pytorch_model.bin").exists():
        log("Apollo weights from HuggingFace ...")
        apollo.mkdir(parents=True, exist_ok=True)
        download(
            f"https://huggingface.co/{APOLLO_REPO}/resolve/main/pytorch_model.bin",
            apollo / "pytorch_model.bin",
        )
    if not (apollo / "look2hear").exists():
        log("Apollo look2hear code from GitHub ...")
        zpath = install / "_apollo_code.zip"
        download(APOLLO_CODE_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            root = z.namelist()[0].split("/")[0]  # Apollo-main/
            # look2hear package
            for name in z.namelist():
                if name.startswith(f"{root}/look2hear/"):
                    z.extract(name, install / "_apollo_tmp")
            # a yaml config, if present
            for name in z.namelist():
                if name.startswith(f"{root}/configs/") and name.endswith((".yml", ".yaml")):
                    z.extract(name, install / "_apollo_tmp")
        zpath.unlink(missing_ok=True)
        src_l2h = install / "_apollo_tmp" / root / "look2hear"
        if not src_l2h.exists():
            raise SetupError("the Apollo download has no look2hear folder")
        shutil.copytree(src_l2h, apollo / "look2hear", dirs_exist_ok=True)
        # copy the first configs/*.yml as apollo.yaml if app expects it
        cfg_dir = install / "_apollo_tmp" / root / "configs"
        if cfg_dir.exists() and not (apollo / "apollo.yaml").exists():
            first = next(cfg_dir.glob("*.y*ml"), None)
            if first:
                shutil.copy2(first, apollo / "apollo.yaml")
        shutil.rmtree(install / "_apollo_tmp", ignore_errors=True)


# ----------------------------------------------------------------------------
# 3) App code + launcher
# ----------------------------------------------------------------------------
def _desktop() -> Path:
    return Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"


def _make_shortcut(lnk: Path, target: str, arguments: str, workdir: str,
                   icon: str | None) -> None:
    icon_part = f"$s.IconLocation='{icon}';" if icon else ""
    ps = (
        "$ErrorActionPreference='Stop';"
        "$ws=New-Object -ComObject WScript.Shell;"
        f"$s=$ws.CreateShortcut('{lnk}');"
        f"$s.TargetPath='{target}';"
        f"$s.Arguments='{arguments}';"
        f"$s.WorkingDirectory='{workdir}';"
        f"{icon_part}"
        "$s.Save();"
    )
    try:
        lnk.parent.mkdir(parents=True, exist_ok=True)
        subprocess.call(["powershell", "-NoProfile", "-Command", ps])
    except Exception as e:  # noqa: BLE001
        log(f"shortcut failed: {e}")


def app_source() -> Path:
    """Bundled app code when frozen, else the project tree.

    PyInstaller places the *contents* of the audioenhancer package under
    ``app_src/`` (i.e. ``app_src/__init__.py``), so we detect the package by
    its ``__init__.py`` rather than by a fixed sub-folder name.
    """
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates += [Path(meipass) / "app_src",
                       Path(meipass) / "app_src" / "audioenhancer",
                       Path(meipass) / "audioenhancer"]
    candidates.append(PROJECT_ROOT / "audioenhancer")
    for c in candidates:
        if (c / "__init__.py").is_file():
            return c
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[-1]


def setup_app(install: Path) -> None:
    src = app_source()
    dst = install / "audioenhancer"
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        log("app code installed")
    else:
        raise SetupError(f"app source not found at {src}")

    # Icon for shortcuts.
    ico = project_icon()
    if ico:
        shutil.copy2(ico, install / "app.ico")

    # Launcher: console-less GUI via pythonw (embedded python ships pythonw.exe).
    pyw = "pythonw.exe" if (install / "python" / "pythonw.exe").exists() else "python.exe"
    bat = install / "AudioEnhancer.bat"
    bat.write_text(
        '@echo off\r\n'
        # %~dp0 = this file's folder; cmd would misread a path with non-ASCII letters
        'cd /d "%~dp0"\r\n'
        f'start "" "%~dp0python\\{pyw}" -s -m audioenhancer.app\r\n',
        encoding="ascii", newline="",
    )
    log("launcher created: AudioEnhancer.bat")

    # Desktop + Start Menu shortcuts.
    icon_arg = f'"{install / "app.ico"}"' if (install / "app.ico").exists() else None
    _make_shortcut(_desktop() / "AudioEnhancer.lnk", str(bat), "", str(install), icon_arg)
    start_dir = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs"
    if start_dir.exists():
        _make_shortcut(start_dir / "AudioEnhancer.lnk", str(bat), "", str(install), icon_arg)
    log("shortcuts created (Desktop + Start Menu)")


def check_install(pyexe: Path) -> None:
    """Import what the app and the AI engines need, from the finished install."""
    code = ("import os; os.environ['AUDIOENHANCER_NO_ASIO'] = '1'; import torch, torchaudio, torchvision, transformers, timm, librosa, omegaconf, einops, "
            "soxr, scipy, soundfile, sounddevice, pyaudiowpatch, PyQt5.QtWidgets, audioenhancer.app, audioenhancer.gui.main_window; "
            "PyQt5.QtWidgets.QApplication(['check'])")
    must_run("checking the installation", [pyexe, "-s", "-c", code])


# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="AudioEnhancer portable AI setup")
    ap.add_argument("--install-dir", default=None,
                    help="where to install (default %%LOCALAPPDATA%%\\AudioEnhancer)")
    ap.add_argument("--skip-torch", action="store_true",
                    help="do not download torch (offline / already present)")
    ap.add_argument("--selftest", action="store_true",
                    help="print the download plan + verify app source; download nothing")
    args = ap.parse_args()

    install = Path(args.install_dir or
                    (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AudioEnhancer"))
    install.mkdir(parents=True, exist_ok=True)
    log(f"install dir: {install}")

    if args.selftest:
        log("SELFTEST — no downloads will happen")
        log(f"  python runtime : {PY_EMBED_URL}")
        log(f"  torch/torchaudio: {TORCH_PKGS}  @ {TORCH_INDEX}")
        log(f"  base deps      : {', '.join(BASE_PKGS)}")
        log(f"  FlashSR        : HuggingFace {FLASHSR_REPO}")
        log(f"  De-limiter     : GitHub {DELIM_RAW}")
        log(f"  Apollo         : HF {APOLLO_REPO} (weights) + GitHub (look2hear/config)")
        src = app_source()
        log(f"  app source     : {src}  (exists={src.is_dir()})")
        return 0

    pyexe = provision_python(install)

    if not args.skip_torch:
        log("installing torch (CUDA 12.4) + dependencies — this is the big download")
        pip_install(pyexe, TORCH_PKGS, index=TORCH_INDEX)
        pip_install(pyexe, BASE_PKGS)

    download_models(pyexe, install)
    setup_app(install)
    if not args.skip_torch:
        check_install(pyexe)

    log("DONE. Launch with AudioEnhancer.bat (or a shortcut to it).")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except (SetupError, OSError, zipfile.BadZipFile) as e:
        log(f"FAILED: {e}")
        log("Nothing is lost: run the setup again and it continues where it stopped.")
        rc = 1
        if sys.stdin and sys.stdin.isatty():
            try:
                input("Press Enter to close this window. ")
            except EOFError:
                pass
    raise SystemExit(rc)