"""PyInstaller entry point for the AudioEnhancer GUI (DSP-only build)."""
from audioenhancer.app import main

if __name__ == "__main__":
    raise SystemExit(main())