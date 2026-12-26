"""The measuring itself is in the app: audioenhancer/dsp/depth.py"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
import numpy as np
from audioenhancer.dsp.depth import FS, NAMES, measure  # noqa: F401


def c50(ir, fs):
    """Clarity in 300-6000 Hz: what comes in the first 50 ms against what comes later. ir [2, n]"""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(3, [300, min(6000, .45 * fs)], "bandpass", fs=fs, output="sos"), ir, axis=1)
    e = (y ** 2).sum(0); i = int(np.argmax(e > .1 * e.max()))
    k = i + int(.05 * fs)
    return 10 * np.log10(e[max(0, i - 16):k].sum() / (e[k:].sum() + 1e-12 * e.sum()))
