"""Songs with known depths: dry instruments, each with its own amount of a real or
simulated room, mixed, and taken apart again the way a separator does (imperfectly)."""
import glob, os, re, numpy as np, soundfile as sf, soxr, yaml
from scipy.signal import oaconvolve, stft, istft, butter, sosfilt
from olc import FS, c50
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/derinlik/").replace("\\", "/")
S = 20                                              # seconds per example
KIND = {"Guitar": "guitar", "Piano": "keys", "Bass": "bass", "Drums": "drums", "Chromatic Percussion": "mallet",
        "Organ": "organ", "Brass": "brass", "Pipe": "wood", "Reed": "wood", "Synth Lead": "synth", "Strings": "bowed",
        "Strings (continued)": "bowed", "Percussive": "drums", "Ethnic": "guitar"}
KINDS = ["drums", "bass", "guitar", "keys", "organ", "bowed", "brass", "wood", "mallet", "synth"]
WET = re.compile("ensemble|choir|pad|ambi|stadium|stage|cold_cave|section|session_strings", re.I)   # not dry by themselves


def songs():
    out = {}
    for p in sorted(glob.glob(D + "4603870/ac/babyslakh_16k/Track*")):
        m = yaml.safe_load(open(p + "/metadata.yaml")); v = []
        for k, s in m["stems"].items():
            f = f"{p}/stems/{k}.wav"
            if s["inst_class"] in KIND and not WET.search(str(s["plugin_name"])) and os.path.exists(f):
                v.append((KIND[s["inst_class"]], f))
        if len({a for a, _ in v}) >= 3: out["sl" + p[-2:]] = v
    W = {"fl": "wood", "ob": "wood", "eh": "wood", "cl": "wood", "bcl": "wood", "as": "wood", "bs": "wood",
         "tp": "brass", "fh": "brass", "fho": "brass", "bar": "brass", "tb": "brass", "tba": "brass"}
    for i, p in enumerate(sorted(glob.glob(D + "20849469/ac/*/*/tracks"))):
        out[f"ch{i:02d}"] = [(W[re.sub(r"\d+_|\.wav", "", os.path.basename(f))], f) for f in sorted(glob.glob(p + "/*.wav"))
                             if re.sub(r"\d+_|\.wav", "", os.path.basename(f)) in W]
    q = D + "24696828/SlowDancing"
    out["pop"] = [("drums", q + "Drums.wav"), ("bass", q + "Bass.wav"), ("guitar", q + "Gtr1.wav"), ("guitar", q + "Gtr2.wav"), ("guitar", q + "Gtr3.wav")]
    return out


def _rs(x, r): return x if r == FS else soxr.resample(x, r, FS)


def rooms():
    """family -> list of [2, n] responses at 16 kHz"""
    R = {"konzert": [], "kucuk": [], "arvedi": [], "tiyatro": []}
    A = D + "4116247/ac/SetA_SingleSources/Data/"
    def add(k, x, r):
        y = _rs(x.astype(np.float32), r).T; y = y[:, :4 * FS]; y = y / np.sqrt((y ** 2).sum(1).mean()); R[k].append(y)
    for p in sorted(glob.glob(D + "4116247/ac/SetC*/Data/DummyHead/*.wav"))[::7]: x, r = sf.read(p); add("konzert", x, r)
    for p in sorted(glob.glob(A + "KonzertHaus/OpenArray/**/*.wav", recursive=True)): x, r = sf.read(p); add("konzert", x[:, [0, 1]], r)
    for k, n in (("kucuk", "Brahmssaal"), ("tiyatro", "SommerTheater")):
        for p in sorted(glob.glob(A + n + "/DummyHead/*.wav")): x, r = sf.read(p); add(k, x, r)
        for p in sorted(glob.glob(A + n + "/OpenArray/**/*.wav", recursive=True)): x, r = sf.read(p); add(k, x[:, [0, 1]], r)
    V = D + "20098848/ac/arvedi_auditorium_dataset/rirs/rir-S%d-A%d.wav"
    for s in range(5):
        for row in range(1, 6):
            for c in range(1, 14, 3):
                a, b = V % (s, 100 * row + c), V % (s, 100 * row + c + 2)        # two microphones apart
                if os.path.exists(a) and os.path.exists(b):
                    x, r = sf.read(a); y, _ = sf.read(b); n = min(len(x), len(y)); add("arvedi", np.stack([x[:n, 0], y[:n, 0]], 1), r)
    R["yapay"] = [fake(np.random.default_rng(i)) for i in range(150)]
    return R


def fake(g):
    """A made-up room or plate: direct, a few reflections, a tail; everything drawn by lot."""
    rt = np.exp(g.uniform(np.log(.25), np.log(3.5))); n = int(min(4, rt * 1.2) * FS); t = np.arange(n) / FS; y = np.zeros((2, n))
    slope = g.uniform(.3, 1.0); together = g.uniform(0, .6)
    for lo, hi in ((100, 400), (400, 1000), (1000, 2500), (2500, 7500)):
        w = g.standard_normal((2, n)); w[1] = together * w[0] + np.sqrt(1 - together ** 2) * w[1]
        k = rt * (min(1, 700 / lo) ** (slope * .5)); y += sosfilt(butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), w, axis=1) * 10 ** (-3 * t / k) * (hi - lo) ** -.5 * g.uniform(.6, 1.6)
    pre = int(g.uniform(0, .06) * FS); y = np.pad(y, ((0, 0), (pre, 0)))[:, :n]; y /= np.sqrt((y ** 2).sum(1).mean())
    for _ in range(g.integers(0, 12)):
        for c in (0, 1): y[c, min(n - 1, int(g.uniform(.002, .07) * FS))] += g.normal(0, .12)
    y[:, 0] += g.uniform(0, 1.2)
    return (y / np.sqrt((y ** 2).sum(1).mean())).astype(np.float32)


def place(x, ir, target, g):
    """mono dry [n] -> stereo with clarity close to ``target``; returns (audio, true C50)."""
    a = g.uniform(.15, .85) * np.pi / 2; pan = np.array([np.cos(a), np.sin(a)]) * np.sqrt(2)
    if g.random() < .3: ir = ir * pan[:, None] ** g.uniform(0, 1)
    d = np.zeros_like(ir); at = int(np.argmax(np.abs(ir).sum(0) > .3 * np.abs(ir).sum(0).max())); d[:, at] = pan
    lo, hi = -40., 40.
    if c50(ir, FS) < target:                        # more of the close microphone until it fits
        for _ in range(12):
            m = (lo + hi) / 2
            if c50(ir + 10 ** (m / 20) * d, FS) < target: lo = m
            else: hi = m
        ir = ir + 10 ** (hi / 20) * d
    y = np.stack([oaconvolve(x, h)[at:at + len(x)] for h in ir], 1)
    if g.random() < .35:                            # wide without any room: doubled, one side late or chorused
        k = int(g.uniform(.006, .028) * FS); u = g.uniform(.5, 1); z = y.copy(); c = g.integers(0, 2)
        n = np.arange(len(y)); w = np.interp(n - k - g.uniform(0, 12) * np.sin(2 * np.pi * g.uniform(.2, 1.2) * n / FS), n, y[:, c]); z[:, c] = (1 - u) * y[:, c] + u * w; y = z
    return y.astype(np.float32), c50(ir, FS)


def split(parts, g):
    """[k, n, 2] -> the same parts as a separator returns them: masks that are not quite right."""
    F = np.stack([stft(p.T, FS, nperseg=1024, noverlap=768)[2] for p in parts]).astype(np.complex64)
    e = g.uniform(3, 7); P = (np.abs(F) ** 2).mean(1)                       # one mask for both sides
    blur = np.exp(g.standard_normal(P[:, ::8, ::6].shape) * e / 8.7 * 2).repeat(8, 1).repeat(6, 2)[:, :P.shape[1], :P.shape[2]]
    M = P * blur; M = M ** g.uniform(.6, 1.1); M /= M.sum(0) + 1e-20
    X = F.sum(0)
    return np.stack([istft(m[None] * X, FS, nperseg=1024, noverlap=768)[1].T[:parts.shape[1]] for m in M]).astype(np.float32)


def load(f, start):
    i = sf.info(f); r = i.samplerate; a = int(start * r)
    x, _ = sf.read(f, start=a, frames=S * r, dtype="float32", always_2d=True)
    x = _rs(x.mean(1), r); return np.pad(x, (0, max(0, S * FS - len(x))))[:S * FS]


def make(song, irs, g):
    """-> list of (kind, stereo part, true C50) before separation"""
    n = min(sf.info(f).frames / sf.info(f).samplerate for _, f in song[1])
    start = g.uniform(0, max(0, n - S)); order = g.permutation(len(song[1])); out = []; lots = []
    if song[0].startswith("ch"):                    # one player for each voice
        seen, o = set(), []
        for i in order:
            v = os.path.basename(song[1][i][1])[:2]
            if v not in seen: seen.add(v); o.append(i)
        order = o
    for i in order:
        kind, f = song[1][i]; x = load(f, start)
        if np.sqrt((x ** 2).mean()) < 1e-3 or len(out) >= 6: continue
        y, c = place(x, irs[g.integers(len(irs))], g.uniform(-2, 28), g)
        y *= .05 * 10 ** (g.normal(0, 4) / 20) / np.sqrt((y ** 2).mean()); out.append((kind, y, c))
    return out
