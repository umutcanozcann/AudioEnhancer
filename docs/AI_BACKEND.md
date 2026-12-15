# AI Super-Resolution backend — FlashSR (implemented)

The AI backend is **live**. It uses **FlashSR** (Im & Nam, KAIST; weights
published by LAION) — a *one-step distilled* version of AudioSR, which is what
makes real-time operation possible: one forward pass instead of a diffusion
model's many denoising steps.

Model: `laion/FlashSR_One-step_Versatile_Audio_Super-resolution`
Paper: https://arxiv.org/abs/2501.10807

## Install

```bash
pip install -r requirements.txt
python tools/download_model.py      # ~3.1 GB -> models/flashsr
```

Once the three weight files exist under `models/flashsr/weights/`, the
**AI Super-Resolution (FlashSR)** row in the app becomes selectable.

## Measured performance (RTX 3090, this machine)

Single model call, one step, `lowpass_input=False`:

| window | duration | wall time | real-time factor |
|---|---|---|---|
| 30720 | 0.64 s | 188 ms | 3.4× |
| 61440 | 1.28 s | 234 ms | 5.5× |
| 122880 | 2.56 s | 359 ms | 7.1× |
| 15360 | 0.32 s | ✗ U-Net downsampling fails |

End-to-end through the streaming backend at the default 0.64 s window:
**2.8–2.9× real-time**, VRAM ~4 GB, model load ~15 s.

Reconstruction, measured on band-limited music: energy in 16–23 kHz rises from
**3.9e-09 (nothing) to 8.7e-03** — the model genuinely synthesises the octave
the codec removed, rather than merely shelving up what is already there.

## Quality settings

Exposed in the app as **AI kalite** (plus a **DSP cilası** checkbox). Measured
on 12 s of music, RTX 3090:

| setting | window | steps | latency | RTF | generated HF (16–23 kHz) |
|---|---|---|---|---|---|
| **Standart** | 0.64 s | 1 | 640 ms | 2.33× | 1.10e-02 |
| **Yüksek** | 0.64 s | 2 | 640 ms | 1.61× | 1.91e-02 |
| **Maksimum** | 1.28 s | 2 | 1280 ms | 2.24× | 7.9e-03 |
| (rejected) | 0.64 s | 4 | 640 ms | **1.04×** | 4.20e-02 |

`num_steps=4` generates the most top end but leaves no real-time headroom
(1.04×) and, on a model distilled for one step, extra steps tend toward
artifacts rather than detail — so it is not offered.

**More HF energy is not automatically better.** These numbers say how much
content is synthesised, not how musical it is; pick by ear.

**DSP cilası** (on by default) applies the same gentle air/warmth shelves and
stereo widening as the Hi-Fi DSP preset *after* the AI reconstruction — the
model restores the missing band, the DSP shapes it.

## Latency — the one real trade-off

FlashSR is a **fixed-window** model with a measured minimum window of 30720
samples (0.64 s); shorter inputs break the U-Net's downsampling path. It is
therefore not naturally causal, so `FlashSRStreamer` turns it into a continuous
stream with overlap-add and a complementary sin²/cos² crossfade.

Algorithmic latency ≈ one window + inference ≈ **~0.7–0.9 s** (the app shows the
exact figure). That is:

* **fine for music listening**, and
* **wrong for video** — a ~0.8 s audio delay breaks lip-sync on YouTube.

So the DSP backend remains the default; AI is a selectable mode.

## Design decisions

**Mid-only inference.** The model is mono. Running L and R independently would
double the cost *and* generate different high frequencies per channel, smearing
the stereo image. The backend processes the **mid** signal; **side** passes
through untouched, so the original stereo field is preserved exactly and cost is
halved.

**Top band only.** FlashSR is generative and rewrites the whole band. The
backend high-passes the model output (default 15 kHz) and adds **only that** to
the untouched original mid. The audible band you already have is never altered —
the model only fills in what the codec removed, where the original has
essentially no energy anyway. This is much safer than swapping in a fully
generated signal.

**Alignment.** The original mid/side are buffered and consumed in lockstep with
the streamer's emitted sample count, so everything stays sample-aligned despite
the model's latency.

**Warmup at load.** The first inference pays cuDNN autotuning and lazy CUDA
init. Without warmup, streaming starts at ~1.06× real-time and drops out; the
streamer therefore runs two dummy inferences during load (while the UI shows
"loading"), after which it runs at ~2.9× from the first block.

## Known limits

* **fp16 is not usable** with this checkpoint: it mixes float32 tensors
  internally and `.half()` raises a dtype mismatch in the VAE/scheduler. fp32 is
  fast enough, so this is left alone.
* `torch.load` — torch ≥ 2.6 defaults to `weights_only=True`; these checkpoints
  are full pickles, so the loader patches it back for the load only.
* The model is trained on general audio (AudioSet-style), not music
  specifically. It works well on music, but a music-finetuned checkpoint would
  be the next quality step — it would drop straight into `FlashSRStreamer`.

## Swapping in a different model

`FlashSRStreamer` satisfies the `StreamingSRModel` shape the backend expects:

```python
model_rate: int          # 48000
chunk_frames: int        # hop
lookahead_ms: float
def infer(self, mono: np.ndarray) -> np.ndarray:
    """Feed mono @ model_rate; returns finalised output samples (may be 0)."""
```

Any model honouring that contract can replace it in `AIBackend._load`.
