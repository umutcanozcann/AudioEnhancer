<div align="center">

# 🎚️ AudioEnhancer

### Real-time AI / DSP audio restoration for Windows

**Rebuild the high frequencies that lossy codecs destroy — and deliver a genuine 24-bit / 96&nbsp;kHz (or 192&nbsp;kHz) stream to your DAC over ASIO or WASAPI exclusive.**

[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D6?logo=windows&logoColor=white)](https://hopetech.tr/software/audio-enhancer/)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](#-installation)
[![GUI](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](#-usage)
[![AI](https://img.shields.io/badge/AI-Orchestra%20·%20FlashSR%20·%20Apollo%20·%20De--Limiter-8A2BE2)](#-restoration-engines)
[![Output](https://img.shields.io/badge/output-ASIO%20·%20WASAPI%20exclusive-FF8C00)](#-asio-output--the-real-dac-clock)
[![Website](https://img.shields.io/badge/web-hopetech.tr-4da3ff)](https://hopetech.tr/software/audio-enhancer/)

<img src="docs/img/stage-front-back.webp" alt="The stage: every instrument stands where the music puts it" width="820">

**English** · [Türkçe](#-türkçe-özet)

</div>

---

## ✨ What is this?

Lossy encoders — 128–192&nbsp;kbps MP3, YouTube, browser audio, low-bitrate streams — low-pass the
signal and bake in artifacts. The original high-frequency content is **gone**. AudioEnhancer is a
local, real-time tool that captures whatever Windows is playing, **re-synthesises plausible high
frequency content**, rebalances the sound, and hands your DAC a clean **24-bit / 96&nbsp;kHz**
stream (192&nbsp;kHz is also available) over **ASIO** or WASAPI **exclusive** (no hidden mixer resampling).

It is a **fix for lossy sources**. It cannot recover data that was never there — but it can make
band-limited, harsh, over-compressed material sound dramatically closer to hi-fi. Already-lossless
Hi-Res (Qobuz over ASIO, etc.) should be left bit-perfect and untouched — see
[Qobuz / ASIO](#qobuz--asio--leave-it-bit-perfect) below.

> **Built around a real chain:** source → capture → restore → 96&nbsp;kHz ASIO / exclusive → USB DAC → amp → bookshelf speakers.
> The same ideas apply to any DAC/amp/speaker setup.

---

## 🚀 Highlights

- **Clarity (new in 3.2):** a slider that sets the separated instruments apart from each other: less covering, shorter tails, clearer attacks. Heard at once while the music plays, 0 to 100&nbsp;%.
- **The stage (new in 3.1):** every instrument heard stands on a stage seen from above, where the music puts it between the speakers. Drag it closer and it gets louder, drag it aside and it moves to that speaker.
- **Front / back guess (new in 3.1, optional):** estimates from the reverb who stands at the front or the back of the recording and draws them there.
- **Less hiss (new in 3.1):** in Orchestra mode the hiss the model adds between the notes and steady hiss of the recording itself are turned down.
- **Live mixer (new in 3.0):** every instrument heard in the music gets its own strip while it plays — level meter, fader, solo and mute — for up to 40 instruments, from electric guitar and piano to violin, trumpet and saxophone.
- **Orchestra mode (new in 2.0):** splits the music into instruments and restores drums, vocals and the rest separately, in stereo — live.
- **Live instrument faders (new in 2.0.1):** vocals, drums, bass and everything else, each with its own level in Orchestra mode, heard at once while the music plays.
- **Instant A/B:** BYPASS switches between the original and the restored sound immediately, whatever the model's latency.
- **Four restoration engines** — psychoacoustic **DSP**, neural **FlashSR** super-resolution, **Orchestra** (Demucs + FlashSR) and **Apollo** music restoration — plus an optional **De-Limiter** stage.
- **ASIO output:** play straight to your DAC through its own ASIO driver, or use WASAPI **exclusive**. Both bypass the Windows mixer.
- **True 96&nbsp;kHz or 192&nbsp;kHz output** via high-quality SRC (`soxr`), with the DAC's real clock measured before start.
- **Real-time & low-latency** — driver callbacks only move memory; all DSP runs on a worker thread.
- **Live metering** — spectrum analyzer and level meters so you can see exactly what is happening.
- **Dark "hi-fi" theme** and a **bilingual UI** (English / Türkçe), switchable on the fly.
- **Lives in the system tray** — closing the window keeps processing; your settings persist between runs.
- **Tiny 8.5&nbsp;MB installer** that fetches the Python runtime, PyTorch (CUDA) and the AI models **from their official public sources** on first run — nothing huge is pre-bundled.
- **Runs DSP-only without a GPU** — the app starts and the DSP backend works even if torch/models are absent; AI rows simply grey out.

---

## 🧠 Restoration engines

Pick a backend from the **Backend** combo. Each engine targets a different kind of damage.

### 1 · DSP Restore *(default)*
Psychoacoustic reconstruction in the frequency domain — no neural net, essentially **0&nbsp;ms** added latency.
Works on everything (including video, where latency matters) and on any machine.

- **Harmonic exciter (bandwidth extension):** regenerates the ~14–22&nbsp;kHz octave the codec removed by frequency-doubling the band just below the cutoff.
- **3-band compressor:** evens out badly-mastered / lossy material.
- **Stereo imager:** gentle widening with mono-bass protection.
- **Soft-knee limiter:** guarantees the output ceiling.

### 2 · AI Super-Resolution (FlashSR)
A neural net *synthesises* the missing octave instead of guessing from what is left. Model:
**FlashSR** (Im & Nam, KAIST; weights published by LAION) — a *one-step distilled* AudioSR, which is what
makes real-time operation possible.

- Genuinely reconstructs 16–23&nbsp;kHz content that is **not in the source at all**.
- Runs locally on the GPU at **~2.9× real-time** (RTX 3090), ~640&nbsp;ms model latency.
- The ~0.8&nbsp;s delay is **fine for music** but breaks video lip-sync — which is why DSP stays the default.
- **Mid-only inference + top-band-only blending:** the model processes the mid signal and only the restored
  high band (>15&nbsp;kHz) is added back; the audible band you already have is never altered, and the original
  stereo field is preserved exactly.

Measured reconstruction on band-limited music: energy in 16–23&nbsp;kHz rises from **3.9e-09 (nothing) to 8.7e-03** —
the model truly fills in the removed octave. Full details in [docs/AI_BACKEND.md](docs/AI_BACKEND.md).

**Brightness (FULL AI mode):** FlashSR makes the treble louder than the lossless recording. *Balanced* (default) halves
the excess, *Bright* trims only above 16&nbsp;kHz, *Brightest* leaves the model's output as it is.

### 3 · AI Orchestra (Demucs + FlashSR) — *new in 2.0*
FlashSR hears a full mix as one mono source. Orchestra mode gives it single instruments instead:

```
stereo ─▶ Demucs htdemucs_ft ─┬─ drums  (mid + side) ─▶ FlashSR ─┐
                              ├─ vocals (mid + side) ─▶ FlashSR ─┼─▶ level match ─▶ sum ─▶ DAC
                              ├─ other  (mid + side) ─▶ FlashSR ─┤
                              └─ bass ───────── untouched ───────┘
```

- **Needs a strong NVIDIA GPU:** about **1.5× real time** and 8–9&nbsp;GB VRAM on an RTX 3090, the only card it was
  measured on. Loading takes about 20&nbsp;s, and the music starts roughly 10–15&nbsp;s after that. For music only, not for video.
- In a small blind test (three songs from 320&nbsp;kbps Vorbis, one listener) it came first twice and second once.
- **Instrument faders:** vocals, drums, bass and other, from off to +6&nbsp;dB. They are mixed at the DAC, so a change is
  heard at once. Raising one instrument lowers the others, so nothing distorts.
- **Instruments up front** *(optional, off by default)*: Apollo first reworks the whole band including the mids, then drums
  and other instruments are lifted by 2.5&nbsp;dB. In a blind test with one listener and three songs it narrowly beat plain
  Orchestra (2nd, 2nd, 1st). It moves further from the original, so it is a matter of taste. It also takes 3.7–4.0&nbsp;s of
  work per 4.48&nbsp;s of music on an RTX 3090, which leaves little room for anything else on the GPU.
- **Live mixer** *(new in 3.0, optional)*: the "other" part is searched for single instruments with the
  **MVSep Mega 53** model. Each instrument that is heard appears as a strip in the mixer window, with a live level meter,
  a fader (off to +6&nbsp;dB), solo and mute; it dims while it is not playing. 40 instruments are known, up to 10 are
  separated at the same time, and what is left stays in "Rest". With all faders centred the sound is the same as without
  the mixer.

  <img src="docs/img/live-mixer-wide.png" alt="Live mixer with the instruments of a song" width="820">

  - The finder is not perfect: an instrument that is not there can show up now and then, and a soloed instrument can carry
    traces of others.
  - It adds about 0.3–0.4&nbsp;s of GPU work per 4.48&nbsp;s of music: 3.7&nbsp;s in total on an RTX 3090, and 4.1&nbsp;s together with
    "Instruments up front", which leaves very little room. About 9.5&nbsp;GB of VRAM. If the sound crackles, switch one of
    the two off.
  - Its model (1.37&nbsp;GB, **MIT**) is not part of the installation either: the app asks before downloading it from
    its author's GitHub release, the first time the mixer is used.
- **Clarity** *(new in 3.2)*: a slider at the top of the window, 0–100&nbsp;% (40&nbsp;% to begin with). It is not an equaliser: it
  works on the separated drums, bass, vocals and other instruments. Where two of them share a band the weaker one steps
  back, the tails of notes and the sound of the hall are turned down, and attacks stand out. The tonal balance and the
  loudness stay nearly the same.
  - The slider is mixed at the DAC, so it is heard at once. At 0&nbsp;% it does not touch the audio. It takes about 7&nbsp;ms of GPU
    time per 4.48&nbsp;s of music.
  - It brings out what is in the recording and invents nothing. With reverb added to three songs on purpose, a gentle
    setting came slightly closer to the dry original and full strength did not. So it is a matter of taste, song by song;
    high values can make recordings with much reverb sound dry.
- **The stage** *(new in 3.1)*: the main page. Distance is the level (arcs marked in dB), direction is the place between the
  speakers, measured from the separated audio. Click mutes, double click puts back, right click has solo and height.

  <img src="docs/img/stage-front-back-2.webp" alt="Stage with front and back labels" width="820">

  - **Stage depth:** an instrument you move back does not only get quieter, it also sounds further away (softer treble,
    more hall). On the 0&nbsp;dB line and in front of it nothing changes. Off / Light (default) / Strong.
  - **Height** (right click): imitates the cues by which the ear judges height. It colours the sound and works differently
    for every listener.
  - **Guess front / back in the recording** *(off by default)*: labels instruments FRONT or BACK and draws them nearer or
    further. It is a guess and never changes the sound. In our trials with the app's own separators (93 mixes of 60&nbsp;s from 31
    songs) its front/back calls were right 87&nbsp;% of the time, but it had an answer for only a third of the pairs. It says
    nothing about vocals and bass.
- **Hiss:** treble the model adds between the notes is turned down, and steady hiss of the recording is lowered by up to
  26&nbsp;dB. *Hear the original* still plays the recording as it is.
- **Its files are not part of the installation.** On first start the app shows the license terms and, if you accept,
  downloads ~337&nbsp;MB from PyPI and Meta's server. The Demucs **code** is MIT; the **weights** are provided by their
  author *only for scientific purposes* — **do not use them commercially**
  (see [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md)).

### 4 · Apollo (music restoration)
A music-restoration backend with selectable **profiles** and **variants** (the **Apollo** combo). It targets
artifacts from low-bitrate lossy codecs. Weights and code come from the official public repositories
(see [Model credits](#-model-credits--licenses)); if the model is not installed, the option is unavailable.

### 5 · De-Limiter *(optional stage)*
Detects and reduces **over-limiting** ("brickwalling"), recovering dynamics in over-compressed masters.
It needs the AI stack (torch), so it is only available when the AI components are installed — otherwise it is
silently skipped.

---

## 🎛️ DSP chain & metering

The DSP path, in order:

```
pre-EQ (native rate) ─▶ soxr SRC → 96 kHz ─▶ exciter ─▶ 3-band comp ─▶ stereo ─▶ limiter
```

Resampling happens **before** the exciter so generated harmonics fold above 24&nbsp;kHz (inaudible) rather
than aliasing into the audible band. The UI shows a **live spectrum** of what the DAC is playing and **peak/RMS level meters**, plus the
negotiated output rate, drop/underrun counters, and the exact AI latency when a neural backend is active.

---

## 🖥️ Screenshots

**English interface** (settings page)

<img src="docs/img/main-window-en.png" alt="AudioEnhancer — English UI" width="760">

**Türkçe arayüz** (dil combo'sundan anında geçiş)

<img src="docs/img/main-window-tr.png" alt="AudioEnhancer — Turkish UI" width="760">

**The stage** (Orchestra mode) with an ensemble, and with a piano

<img src="docs/img/stage-ensemble.png" alt="Stage with organ, bass, guitars, vocals and accordion" width="760">

<img src="docs/img/stage-piano.png" alt="Stage while a piano plays" width="760">

**Live mixer** (Orchestra mode): the strips follow the music

<img src="docs/img/live-mixer.png" alt="Live mixer: vocals, drums, bass, guitars, piano, synth, violin" width="820">

<img src="docs/img/live-mixer-piano.png" alt="Live mixer while a piano plays" width="640">

---

## 📦 Installation

### Option A — Windows installer (recommended)

Download the small bootstrap installer from the project page and run it:

> 🔗 **https://hopetech.tr/software/audio-enhancer/**
> `AudioEnhancer_Setup_3.2.0.exe` — **~8.5&nbsp;MB**

The installer is a tiny bootstrap. On first run it **downloads everything it needs from the official public
sources** — the embedded Python runtime (python.org), PyTorch + torchaudio (CUDA build, PyTorch index), and the
AI model weights (HuggingFace / GitHub) — then installs into your user profile
(`%LOCALAPPDATA%\AudioEnhancer`, **no admin rights required**) and creates Desktop + Start-Menu shortcuts.

- Nothing large is pre-bundled or mirrored; each component comes from its upstream source.
- An **NVIDIA GPU (CUDA)** gives the best results for the AI engines; the DSP backend runs on CPU.
- The installer is **not code-signed** — Windows SmartScreen may warn on first run (*More info → Run anyway*).

### Option B — From source

```bash
git clone https://github.com/umutcanozcann/AudioEnhancer.git
cd AudioEnhancer
pip install -r requirements.txt        # numpy scipy soxr sounddevice PyAudioWPatch soundfile PyQt5
python run_enhancer.pyw
```

For the **AI engines** you additionally need a CUDA build of `torch` + `torchaudio`, `librosa`, and the model
weights:

```bash
python tools/download_model.py         # ~3.1 GB → models/flashsr
python tools/download_orchestra.py     # optional, ~337 MB → models/orchestra (shows the weight terms first)
```

Once the weights exist, the AI rows become selectable. **Without them the app still runs** on the DSP backend.

---

## 🎧 Audio routing (Windows)

The enhancer captures from a **Source**, processes, and plays to an **Output** (your DAC). Source and Output
must be **different devices** (or you get a feedback loop). Two clean ways to feed it every app's sound:

### A — VB-CABLE *(recommended, cleanest)*
1. Install **VB-CABLE** (VB-Audio Virtual Cable — free).
2. **Restart AudioEnhancer** after installing (PortAudio caches the device list at startup).
3. Windows *Sound → Playback*: set **CABLE Input** as the **Default Device**.
4. In AudioEnhancer: **Source = CABLE Output**, **Output = your USB DAC**.

Now every app plays into the cable, the enhancer captures it, and only the processed 96&nbsp;kHz stream reaches
the DAC. No feedback, no double audio.

### B — Loopback of a silent device *(no extra driver)*
1. Windows *Sound*: set the **default device to your onboard audio** with **nothing plugged into its jacks**
   (effectively silent).
2. In AudioEnhancer: **Source = "Speakers (Realtek) [loopback]"**, **Output = your USB DAC**.

Apps play to the silent device, the enhancer loopback-captures that stream, processes it, and sends the result
to your DAC. Different devices ⇒ no feedback.

> ⚠️ Do **not** set Source and Output to the same device.

---

## 🔌 ASIO output & the real DAC clock

If an ASIO driver is installed, its devices appear in the **Output** list tagged `[ASIO]`. ASIO skips the Windows
audio stack; sound-wise it is equivalent to WASAPI exclusive (both deliver the samples unchanged). Set
`AUDIOENHANCER_NO_ASIO=1` to keep ASIO drivers from being loaded.

ASIO is used for output only. ASIO is a trademark and software of Steinberg Media Technologies GmbH.

Before starting, the app plays ~1 s of silence and times the DAC. A DAC that accepts 96 kHz but really runs at
88.2 kHz would play slow and flat, so the output is then produced at the measured rate and the status box says so.

## 🔔 Update check

At start-up the app asks GitHub and hopetech.tr for the latest version number and shows a notice if a newer one
exists, together with what is new in it. It also asks Hugging Face and GitHub whether the files of the AI models you have installed (FlashSR, Apollo,
De-limiter, Demucs, MVSep Mega 53) changed since this release was tested, and tells you if so; the models themselves are left as they are. No personal data is sent and
nothing is downloaded automatically. To turn both off, set `"check_updates": false`
in `%APPDATA%\AudioEnhancer\config.json`.

## 🔌 WASAPI exclusive & the output rate

No ASIO driver? **WASAPI exclusive** also bypasses the Windows mixer and delivers an unresampled 24/96 stream.
The status line shows the rate the stream really runs at, so you can confirm you are getting 96&nbsp;kHz. (Shared mode is locked to the endpoint mix rate — which is why exclusive is used.)

### Qobuz / ASIO — leave it bit-perfect
Qobuz streams **lossless** FLAC and, via **ASIO**, sends it bit-perfect straight to your DAC, bypassing the
entire Windows audio engine. Two consequences:

- WASAPI loopback / VB-CABLE **cannot capture an ASIO stream** — it never touches the mixer, so the enhancer
  does not see Qobuz-over-ASIO by design.
- Qobuz is already Hi-Fi. Running restoration on lossless audio invents nothing useful and breaks bit-perfect
  playback.

**Recommendation:** keep Qobuz on its ASIO path, untouched. Use the enhancer for the lossy sources (YouTube,
browser, low-bitrate) that actually benefit.

---

## 🎚️ Presets

| Preset | For | Notes |
|---|---|---|
| **Music Restore** | general lossy music | balanced exciter + 3-band + gentle width |
| **YouTube Fix** | harsh / low-bitrate | stronger exciter, tames 3&nbsp;kHz harshness |
| **Gentle** | already-decent sources | light touch, no multiband |
| **Transparent (bypass DSP)** | A/B reference | subsonic filter + safety limiter only |

AI quality (for the neural engines) is exposed as **AI kalite / AI quality** plus a **DSP cilası / DSP polish**
checkbox that applies the gentle air/warmth shelves and stereo widening *after* the AI reconstruction.

---

## 🛠️ Usage

- **Language:** the combo at the top switches the whole UI between **English** and **Türkçe** instantly; the
  choice is saved.
- **Tray:** the app keeps running in the system tray when you close the window. Use the tray menu to restore or quit.
- **Persistence:** input/output device, backend, preset, quality and language are remembered across runs.
- **Devices:** pick any **Source** and **Output**; use *Refresh* to re-enumerate (a full restart is safest after
  installing a new driver).

---

## 🏗️ Architecture

```
Source (VB-CABLE Output / loopback)                    Output (DAC)
        │ capture callback                                   ▲ output callback
        ▼ (memcpy only)                                      │ (bypass, faders)
   ┌─────────┐        ┌──────────────────────────┐     ┌─────────┐
   │ in ring │──────▶ │  worker thread: backend   │────▶│ out ring│
   └─────────┘        │  DSP chain / AI model     │     └─────────┘
                      └──────────────────────────┘
```

- **All DSP and AI work runs on a worker thread.** The driver callbacks move data; the output callback also applies bypass and the instrument levels.
- Capture and DAC run on independent clocks; the **ring buffers** absorb jitter and bound drift (rare drop/underrun, counted in the UI).
- Measured DSP cost: ~0.5&nbsp;ms per 512-frame block ⇒ **~22× real-time on CPU**.
- FlashSR streaming uses overlap-add with a sin²/cos² crossfade to turn a fixed-window model into a continuous stream, with warmup-at-load so the first block already runs at full speed.

---

## ✅ Verification status

What is verified in software (this build):

- **DSP chain correctness** — self-test passes: exact block-size invariance, ~5.5× top-octave reconstruction from the exciter, limiter ceiling respected.
- **Engine threading / ring-buffer** — headless simulation passes (continuous 96&nbsp;kHz output, tone preserved, no under/overruns).
- **WASAPI exclusive 96&nbsp;kHz negotiates OK** on a USB DAC; shared mode confirmed locked to the endpoint mix rate.
- **GUI / tray** construct and enumerate devices correctly.
- **AI backend (FlashSR):** loads and runs on an RTX 3090; end-to-end streaming at **2.9× real-time**, ~640&nbsp;ms model latency, output peak within the limiter ceiling; reconstruction measured on band-limited music (16–23&nbsp;kHz energy 3.9e-09 → 8.7e-03).

*Not exercised here:* the live end-to-end real-time path (opening a live capture + exclusive DAC stream simultaneously) — starting exclusive output seizes the DAC and would interrupt active playback. That final confirmation is a live run on your machine.

---

## 📁 Project layout

```
audioenhancer/
  app.py              # entry point
  config.py           # persisted settings (device, backend, language, ...)
  engine.py           # worker thread + ring-buffer orchestration
  model_host.py       # Orchestra's models in a program of their own
  vcard.py            # experiment, not offered in releases: a virtual sound card over USB/IP
  ringbuffer.py       # lock-free audio ring buffers
  audio_devices.py    # device enumeration / loopback
  dsp/                # exciter, compressor, limiter, stereo, SRC, stage (pan, space), front/back guess (depth), analyzer
  backends/           # dsp_backend, ai_backend (FlashSR), orchestra_backend, apollo_backend, delimiter_backend,
                      # dehiss + clarity (on the separated instruments),
                      # mega_split (live mixer) + mega53_net (its network, MIT, third-party)
  gui/                # main_window, stage, mixer, theme (dark hi-fi QSS), i18n, meters, spectrum, toggle, icon
installer/
  setup_portable.py   # the bootstrap installer source (downloads runtime + models)
tools/
  download_model.py   # fetch FlashSR weights (~3.1 GB)
  download_orchestra.py  # fetch the Orchestra files (Demucs) after accepting their terms
  offline_process.py  # batch/offline processing + DSP self-test
  derinlik/           # how the front/back guess was trained and tried (notes in Turkish)
docs/
  AI_BACKEND.md       # FlashSR deep-dive (latency, quality, design decisions)
  img/                # screenshots used in this README
models/               # downloaded weights (NOT committed — see .gitignore)
```

---

## 📄 License

AudioEnhancer is licensed under the **GNU Affero General Public License v3.0 only** (AGPL-3.0-only); see [LICENSE](LICENSE). Anyone who distributes a modified version, or offers it to users over a network, must publish the complete source of that version under the same license. The third-party components and models below keep their own licenses.

---

## 🧾 Third-party licenses & model credits

AudioEnhancer itself is provided by **HopeTech**. It depends on open-source Python packages and on third-party AI
models. The models are **not bundled** — they are downloaded from their official public sources and
remain under their own licenses. The full component-by-component list is in
**[THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md)**.

| Component | Source | License |
|---|---|---|
| **FlashSR** (audio super-resolution) | [jakeoneijk/FlashSR_Inference](https://github.com/jakeoneijk/FlashSR_Inference) + [weights](https://huggingface.co/jakeoneijk/FlashSR_weights) · [paper](https://arxiv.org/abs/2501.10807) (KAIST) | ⚠️ **No explicit upstream license** (LAION redistribution's inference script is Apache-2.0) — verify with the authors |
| **Apollo** (music restoration) | [JusperLee/Apollo](https://github.com/JusperLee/Apollo) | **CC BY-SA 4.0** |
| **De-Limiter** | [jeonchangbin49/De-limiter](https://github.com/jeonchangbin49/De-limiter) | **MIT** |
| **Demucs** (Orchestra mode; downloaded only after you accept) | [adefossez/demucs](https://github.com/adefossez/demucs) | Code **MIT** · ⚠️ weights **not MIT**: "only for scientific purposes", later "not clear"; no commercial use |
| **PyTorch / torchaudio** | [pytorch](https://github.com/pytorch/pytorch) (CUDA build) | BSD-3-Clause |
| **PyQt5 / Qt** (GUI) | [Riverbank](https://www.riverbankcomputing.com/software/pyqt/) | GPL-3.0 / LGPL-3.0 (source is public) |
| **NumPy · SciPy · psutil** | upstream | BSD-3-Clause |
| **soxr · soundfile · PortAudio · libsndfile · libsoxr** | upstream | MIT / BSD / LGPL (dynamically linked) |
| **librosa** | upstream | ISC |
| **huggingface_hub · requests · PyAudioWPatch** | upstream | Apache-2.0 |
| **PyInstaller** (build) | upstream | GPL-2.0 + bootloader exception |

Please consult each upstream repository for the exact terms of the weights and code you download.

---

## 🔗 Links

- 🌐 **Website / download:** https://hopetech.tr/software/audio-enhancer/
- 📚 **FlashSR deep-dive:** [docs/AI_BACKEND.md](docs/AI_BACKEND.md)
- 🐛 **Issues / discussion:** GitHub Issues on this repository

---

## 🇹🇷 Türkçe Özet

**AudioEnhancer**, Windows'ta çalan sesi **gerçek zamanlı** olarak toparlayan, yerel bir uygulamadır. Kayıplı
kaynaklar (YouTube, düşük bitrate MP3, tarayıcı sesi) tarafından yok edilen üst oktavı ya re-synthesize eder
(FlashSR / Apollo) ya da psikoakustik DSP ile yeniden kurar; ardından DAC'inize **ASIO** ya da
WASAPI **exclusive** üzerinden **24-bit / 96&nbsp;kHz** (isterseniz 192&nbsp;kHz) çıkış verir.

- **Orkestra modu (2.0 ile yeni):** müziği enstrümanlara ayırır; davul, vokal ve diğerlerini ayrı ayrı, stereo onarır. Güçlü bir NVIDIA kart ister (RTX 3090'da ~1,5x gerçek zaman, 8–9&nbsp;GB VRAM). Dosyaları ilk başlatmada, lisans koşullarını kabul ederseniz indirilir; Demucs ağırlıkları yalnız bilimsel amaçla sunulur, ticari kullanmayın.
- **Netlik (3.2 ile yeni):** ayrılmış enstrümanları birbirinden ayıran kaydırıcı: birbirini örteni geri çeker, nota kuyruklarını ve salon sesini kısar, vuruşları belirginleştirir. Ekolayzer değildir; ton dengesi neredeyse aynı kalır. Çalarken hemen duyulur, %0'da sese dokunmaz. Şarkıya göre bir zevk ayarıdır; yüksek değerler yankılı kayıtları kurutabilir.
- **Sahne (3.1 ile yeni):** duyulan her enstrüman, müzikteki yerinde sahneye çıkar. Yaklaştırınca sesi açılır, yana çekince o hoparlöre kayar. İsteğe bağlı **önde / arkada tahmini** enstrümanın kayıttaki uzaklığını yankısından tahmin eder: önde/arkada dedikleri denemelerimizde %87 doğruydu, ama çiftlerin yalnız üçte biri için bir şey söyleyebildi; vokal ve basta susar, sesi değiştirmez.
- **Hışırtı (3.1 ile yeni):** Orkestra modunda modelin notaların arasına eklediği hışırtı da kaydın kendi sabit hışırtısı da kısılır.
- **Canlı mikser (3.0 ile yeni):** Orkestra modunda müzikte duyulan her enstrüman (elektro gitar, piyano, keman, trompet, saksafon… 40 enstrüman, aynı anda en çok 10) kendi şeridiyle belirir: canlı seviye göstergesi, kaydırıcı, solo ve sustur. Modeli (1,37&nbsp;GB, MIT) ilk kullanımda, onayınızla indirilir. Ekran kartını biraz daha yorar; kusursuz değildir, arada olmayan bir enstrüman görünebilir.
- **Enstrüman kaydırıcıları (2.0.1 ile yeni):** Orkestra modunda vokal, davul, bas ve diğerlerinin seviyesi çalarken ayrı ayrı değişir ve hemen duyulur. İsteğe bağlı **Enstrümanlar önde** seçeneği orta sesleri de Apollo'ya işletir ve enstrümanları öne alır; ekran kartını daha çok yorar.
- **Dört motor:** DSP Restore (varsayılan, ~0&nbsp;ms), FlashSR (yapay zeka süper çözünürlük), Orkestra (Demucs + FlashSR), Apollo (müzik onarımı) + isteğe bağlı De-Limiter.
- **ASIO çıkışı:** DAC'inizin kendi ASIO sürücüsüyle doğrudan çalar; ASIO sürücüsü yoksa WASAPI exclusive kullanılır. İkisi de Windows karıştırıcısını atlar.
- **Arayüz:** koyu "hi-fi" tema, **Türkçe/İngilizce** (anında geçiş), sistem tepsisinde çalışır, ayarlar kalıcı.
- **Kurulum:** ~8.5&nbsp;MB'lık küçük kurulumcu, ilk çalıştırmada Python + PyTorch (CUDA) + modelleri **resmî public kaynaklardan** indirir; admin gerektirmez.
- **GPU şart değil:** torch/modeller yoksa uygulama DSP modunda çalışmaya devam eder.

Kayıpsız Hi-Res (Qobuz/ASIO) için bu uygulamaya gerek yok — onları bit-perfect bırakın; AudioEnhancer asıl
**Kayıplı kaynaklar** içindir.

---

<div align="center">

**HopeTech** · [hopetech.tr](https://hopetech.tr) · info@hopetech.tr

*Made for lossy sources that deserve to sound better.*

</div>