"""Gercek yayin codec'leriyle bozma (ffmpeg) + ornek-dogru hizalama.

Apollo yalniz MP3 ile egitildi. Kullanicinin kaynaklari ise Opus (YouTube),
Vorbis (Spotify), AAC-LC (YouTube/Spotify/radyo) ve MP3 (radyo). Bu modul
temiz 44.1 kHz stereo sesi bu codec'lerden gecirip geri acar ve codec'in
ekledigi gecikmeyi (Opus pre-skip, AAC priming, MP3 encoder delay) capraz
korelasyonla bulup kaldirir. Hizasiz bir cift egitimi bozar; bu yuzden her
cikti hizalama kalitesiyle birlikte dondurulur.

    python training/degrade.py --selftest
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

SR = 44100

# Gercek yayin ayarlarina yakin profiller. "kesim" alani yalniz bilgi icindir;
# gercek bant kesimi selftest ile olculur.
CODECS = {
    "opus64":   (["-c:a", "libopus", "-b:a", "64k", "-vbr", "on"], "ogg"),
    "opus96":   (["-c:a", "libopus", "-b:a", "96k", "-vbr", "on"], "ogg"),
    "opus128":  (["-c:a", "libopus", "-b:a", "128k", "-vbr", "on"], "ogg"),
    "opus160":  (["-c:a", "libopus", "-b:a", "160k", "-vbr", "on"], "ogg"),
    "vorbis96": (["-c:a", "libvorbis", "-q:a", "2"], "ogg"),
    "vorbis160": (["-c:a", "libvorbis", "-q:a", "5"], "ogg"),
    "aac96":    (["-c:a", "aac", "-b:a", "96k"], "adts"),
    "aac128":   (["-c:a", "aac", "-b:a", "128k"], "adts"),
    "aac256":   (["-c:a", "aac", "-b:a", "256k"], "adts"),
    "mp3_128":  (["-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
}


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    base = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    if os.path.isdir(base):
        for root, _dirs, files in os.walk(base):
            if "ffmpeg.exe" in files and "full_build" in root:
                return os.path.join(root, "ffmpeg.exe")
    raise FileNotFoundError("ffmpeg bulunamadi")


FFMPEG = None


def _ff():
    global FFMPEG
    if FFMPEG is None:
        FFMPEG = find_ffmpeg()
    return FFMPEG


def _run(args, data: bytes) -> bytes:
    p = subprocess.run([_ff(), "-hide_banner", "-loglevel", "error", *args],
                       input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace")[-400:])
    return p.stdout


def encode_decode(x: np.ndarray, codec: str) -> np.ndarray:
    """x: float32 [T, 2] @44.1k -> kodlanmis+acilmis float32 [T', 2] @44.1k (hizasiz)."""
    enc_args, fmt = CODECS[codec]
    return encode_decode_raw(x, enc_args, fmt)


def encode_decode_raw(x: np.ndarray, enc_args: list, fmt: str) -> np.ndarray:
    """Serbest ffmpeg kodlayici argumanlariyla kodla + geri ac (hizasiz)."""
    raw = np.ascontiguousarray(x, dtype="<f4").tobytes()
    pcm = ["-f", "f32le", "-ar", str(SR), "-ac", "2"]
    coded = _run([*pcm, "-i", "pipe:0", *enc_args, "-f", fmt, "pipe:1"], raw)
    demux = {"adts": "aac"}.get(fmt, fmt)       # ADTS: muxer "adts", demuxer "aac"
    dec = _run(["-f", demux, "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "2",
                "pipe:1"], coded)
    return np.frombuffer(dec, dtype="<f4").reshape(-1, 2).copy()


def align(ref: np.ndarray, y: np.ndarray, max_lag: int = 8192):
    """y'yi ref'e hizalar. Doner: (hizali y [len(ref),2], gecikme, korelasyon)."""
    a = ref.mean(1)
    b = y.mean(1)
    n = min(len(a), len(b), SR * 20)            # ilk 20 sn yeter
    a0, b0 = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b0, nfft) * np.conj(np.fft.rfft(a0, nfft)), nfft)
    lags = np.concatenate((c[:max_lag + 1], c[-max_lag:]))
    idx = int(np.argmax(lags))
    lag = idx if idx <= max_lag else idx - len(lags)
    if lag >= 0:
        z = y[lag:]
    else:
        z = np.concatenate((np.zeros((-lag, 2), y.dtype), y))
    if len(z) < len(ref):
        z = np.concatenate((z, np.zeros((len(ref) - len(z), 2), y.dtype)))
    z = z[:len(ref)]
    m = min(len(ref), SR * 20)
    corr = float(np.corrcoef(ref[:m].mean(1), z[:m].mean(1))[0, 1])
    return z, lag, corr


def degrade(x: np.ndarray, codec: str):
    """Temiz [T,2] -> (hizali bozuk [T,2], gecikme, korelasyon)."""
    return align(x, encode_decode(x, codec))


def highpass20(y: np.ndarray) -> np.ndarray:
    """Egitim ciftlerinin IKISINE de uygulanir. Opus giriste infrasonik/DC
    reddi yapar; bunu kaldirmazsak model duyulmayan 20 Hz alti kaymayi
    'geri getirmeyi' ogrenmeye calisir (olculdu: sentetik sinyalde 30 Hz alti
    enerji %81.7 -> %13.6)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 20.0 / (SR / 2), btype="high", output="sos")
    return sosfiltfilt(sos, y, axis=0).astype(np.float32)


def cutoff_hz(y: np.ndarray, floor_db: float = -60.0) -> float:
    """Spektrumun tepeye gore floor_db altina kalici dustugu frekans."""
    m = y.mean(1)
    n = 1 << 15
    hop = n // 2
    acc = None
    for s in range(0, len(m) - n, hop):
        X = np.abs(np.fft.rfft(m[s:s + n] * np.hanning(n))) ** 2
        acc = X if acc is None else acc + X
    db = 10 * np.log10(acc / acc.max() + 1e-20)
    f = np.fft.rfftfreq(n, 1 / SR)
    above = np.where(db > floor_db)[0]
    return float(f[above[-1]]) if len(above) else 0.0


def _selftest():
    rng = np.random.default_rng(0)
    t = np.arange(SR * 8) / SR
    # tam bant: pembeye yakin gurultu + tonlar + darbeler (hizalama icin keskin)
    noise = rng.standard_normal((len(t), 2))
    noise = np.cumsum(noise, axis=0) * 0.002 + noise * 0.05
    noise = highpass20(noise - noise.mean(0))   # infrasonik yok: korelasyon anlamli olsun
    tones = sum(np.sin(2 * np.pi * f0 * t) / (1 + i) for i, f0 in
                enumerate((220, 1300, 5200, 11000, 17500)))
    x = noise * 0.3 + tones[:, None] * 0.08
    x[::SR // 4] += 0.5
    x = (x / np.max(np.abs(x)) * 0.8).astype(np.float32)
    print(f"ffmpeg: {_ff()}")
    print(f"giris kesim ~{cutoff_hz(x):.0f} Hz\n")
    print(f"{'codec':10} {'gecikme':>8} {'korelasyon':>11} {'bant kesimi':>12}")
    ok = True
    for name in CODECS:
        y, lag, _ = degrade(x, name)
        corr = float(np.corrcoef(highpass20(x).mean(1), highpass20(y).mean(1))[0, 1])
        cut = cutoff_hz(y)
        # Genis bantli gurultude yanlis hizalama korelasyonu ~0'a dusurur; 0.9 ustu
        # hizali demektir (dusuk bitrate gurultuyu dogal olarak biraz bozar).
        flag = "" if corr > 0.9 else "  <- HIZALAMA HATASI"
        ok &= corr > 0.9
        print(f"{name:10} {lag:8d} {corr:11.4f} {cut:10.0f} Hz{flag}")
    print("\nSELFTEST:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
