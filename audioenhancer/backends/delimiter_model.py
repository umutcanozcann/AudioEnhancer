"""De-limiter (Jeon & Lee, 2023) - minimal pure-PyTorch model.

Source: https://github.com/jeonchangbin49/De-limiter (MIT, (c) 2023 jeonchangbin49).
Built on Conv-TasNet parts from asteroid / asteroid-filterbanks (MIT).
Only the pieces needed for inference with the released ``all.pth`` checkpoint are
reproduced here, so the app does not need the asteroid package. The module and
parameter names match the original exactly; the checkpoint loads with
``strict=True``. A test confirms this code gives the same output as the original.

What the model does: a Conv-TasNet looks at the stereo mix and predicts one
sample-wise gain curve g(t) in (0, 1) (sigmoid), shared by both channels. The
output is ``x * g``: the gain pulls the body of the limited signal down and leaves
the transients near their original level, which restores the dynamics a brickwall
limiter removed. No new spectral content is generated, and the phase and stereo
image are unchanged.

Note on gLN: the network uses *global* layer norm, which takes its statistics over
the whole input window. Results therefore depend slightly on the window length.
The streamer uses about 3.7 s windows, close to the 4 s the model was trained on.
"""

from __future__ import annotations

import json
import os

import torch
from torch import nn
import torch.nn.functional as F

MODEL_RATE = 44100


def default_model_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "models", "delimiter"))


def is_installed(model_dir: str | None = None) -> bool:
    d = model_dir or default_model_dir()
    return os.path.isfile(os.path.join(d, "all.pth")) and os.path.isfile(os.path.join(d, "all.json"))


# --------------------------------------------------------------------------- #
class _FreeFB(nn.Module):
    def __init__(self, n_filters: int, kernel_size: int):
        super().__init__()
        self._filters = nn.Parameter(torch.zeros(n_filters, 1, kernel_size))


class _Encoder(nn.Module):
    def __init__(self, n_filters, kernel_size, stride):
        super().__init__()
        self.filterbank = _FreeFB(n_filters, kernel_size)
        self.stride = stride

    def forward(self, wav):                      # (b, c, t) -> (b, c, f, frames)
        b, c, t = wav.shape
        y = F.conv1d(wav.reshape(-1, 1, t), self.filterbank._filters, stride=self.stride)
        return y.view(b, c, *y.shape[-2:])


class _Decoder(nn.Module):
    def __init__(self, n_filters, kernel_size, stride):
        super().__init__()
        self.filterbank = _FreeFB(n_filters, kernel_size)
        self.stride = stride

    def forward(self, spec):                     # (b, f, frames) -> (b, 1, t')
        return F.conv_transpose1d(spec, self.filterbank._filters, stride=self.stride)


class _GlobLN(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(ch))
        self.beta = nn.Parameter(torch.zeros(ch))

    def forward(self, x, eps: float = 1e-8):
        dims = list(range(1, x.ndim))
        mean = x.mean(dim=dims, keepdim=True)
        var = torch.var(x, dim=dims, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + eps)
        return (self.gamma * x.transpose(1, -1) + self.beta).transpose(1, -1)


class _Conv1DBlock(nn.Module):
    def __init__(self, in_chan, hid_chan, skip_chan, kernel_size, padding, dilation):
        super().__init__()
        self.shared_block = nn.Sequential(
            nn.Conv1d(in_chan, hid_chan, 1),
            nn.PReLU(),
            _GlobLN(hid_chan),
            nn.Conv1d(hid_chan, hid_chan, kernel_size, padding=padding,
                      dilation=dilation, groups=hid_chan),
            nn.PReLU(),
            _GlobLN(hid_chan),
        )
        self.res_conv = nn.Conv1d(hid_chan, in_chan, 1)
        self.skip_conv = nn.Conv1d(hid_chan, skip_chan, 1)

    def forward(self, x):
        s = self.shared_block(x)
        return self.res_conv(s), self.skip_conv(s)


class _TDConvNet(nn.Module):
    def __init__(self, in_chan, out_chan, n_blocks, n_repeats, bn_chan, hid_chan,
                 skip_chan, kernel_size=3):
        super().__init__()
        self.out_chan = out_chan
        self.bottleneck = nn.Sequential(_GlobLN(in_chan), nn.Conv1d(in_chan, bn_chan, 1))
        self.TCN = nn.ModuleList()
        for _ in range(n_repeats):
            for x in range(n_blocks):
                self.TCN.append(_Conv1DBlock(bn_chan, hid_chan, skip_chan, kernel_size,
                                             padding=(kernel_size - 1) * 2 ** x // 2,
                                             dilation=2 ** x))
        self.mask_net = nn.Sequential(nn.PReLU(), nn.Conv1d(skip_chan, out_chan, 1))

    def forward(self, w):                        # (b, in_chan, frames) -> (b, out_chan, frames)
        out = self.bottleneck(w)
        skip = 0.0
        for layer in self.TCN:
            res, s = layer(out)
            skip = skip + s
            out = out + res
        return torch.relu(self.mask_net(skip))   # mask_act = relu, n_src = 1


class DeLimiter(nn.Module):
    """Conv-TasNet 'mask on output' variant: returns (gain [b,1,t], output [b,c,t])."""

    def __init__(self, n_filters=512, kernel_size=128, stride=64, n_blocks=5, n_repeats=2,
                 bn_chan=128, hid_chan=512, skip_chan=128, channels=2):
        super().__init__()
        self.encoder = _Encoder(n_filters, kernel_size, stride)
        self.masker = _TDConvNet(n_filters * channels, n_filters, n_blocks, n_repeats,
                                 bn_chan, hid_chan, skip_chan)
        self.decoder = _Decoder(n_filters, kernel_size, stride)

    def forward(self, wav):                      # wav (b, 2, t)
        tf = torch.relu(self.encoder(wav))       # encoder_activation = relu
        tf = tf.reshape(tf.shape[0], -1, tf.shape[-1])   # b (c f) t
        mask = self.masker(tf)                   # (b, f, frames)
        g = self.decoder(mask)                   # (b, 1, t')
        g = F.pad(g, [0, wav.shape[-1] - g.shape[-1]])
        g = torch.sigmoid(g)
        return g, wav * g


def load_delimiter(model_dir: str | None = None, device: str = "cpu") -> DeLimiter:
    d = model_dir or default_model_dir()
    with open(os.path.join(d, "all.json"), encoding="utf-8") as fh:
        p = json.load(fh)["args"]["conv_tasnet_params"]
    m = DeLimiter(n_filters=p["n_filters"], kernel_size=p["kernel_size"], stride=p["stride"],
                  n_blocks=p["n_blocks"], n_repeats=p["n_repeats"], bn_chan=p["bn_chan"],
                  hid_chan=p["hid_chan"], skip_chan=p["skip_chan"])
    sd = torch.load(os.path.join(d, "all.pth"), map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()
