"""Download the FlashSR model (code + weights) into models/flashsr.

    python tools/download_model.py

~3.1 GB. Safe to re-run: already-present files are skipped by the HF cache.
"""

from __future__ import annotations

import os
import sys

REPO_ID = "laion/FlashSR_One-step_Versatile_Audio_Super-resolution"


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dest = os.path.join(root, "models", "flashsr")
    os.makedirs(dest, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Missing dependency. Install it with:\n  pip install huggingface_hub")
        return 1

    print(f"Downloading {REPO_ID}\n  -> {dest}\n(~3.1 GB, this takes a while)")
    snapshot_download(repo_id=REPO_ID, local_dir=dest, max_workers=4)

    weights = [os.path.join(dest, "weights", w) for w in
               ("student_ldm.pth", "sr_vocoder.pth", "vae.pth")]
    missing = [w for w in weights if not os.path.isfile(w)]
    if missing:
        print("ERROR: missing weights:", missing)
        return 1
    total = sum(os.path.getsize(w) for w in weights)
    print(f"OK - weights present ({total/1e9:.2f} GB).")
    print("The AI backend will now appear enabled in the app.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
