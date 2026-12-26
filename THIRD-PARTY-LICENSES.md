# Third-Party Licenses & Notices

AudioEnhancer is provided by **HopeTech**. It depends on open-source Python packages and on third-party AI
models. The AI models are **not bundled or redistributed** by this project — they are downloaded on first run
(Demucs: only when the user agrees to it in the app) from their official public sources and remain under their own terms.

This file lists every component, its license, and its source.

---

## 1 · Python packages (runtime)

| Package | Version (audited) | License | Source |
|---|---|---|---|
| [NumPy](https://github.com/numpy/numpy) | 2.x | BSD-3-Clause | github.com/numpy/numpy |
| [SciPy](https://github.com/scipy/scipy) | 1.x | BSD-3-Clause | github.com/scipy/scipy |
| [soxr (python-soxr)](https://github.com/dofuuz/python-soxr) | 1.x | MIT (wrapper) | github.com/dofuuz/python-soxr |
| ↳ bundles **libsoxr** | — | **LGPL-2.1-or-later** | sourceforge.net/projects/soxr |
| ↳ bundles **PFFFT** | — | BSD-like | bitbucket.org/jpommier/pffft |
| ↳ bundles **nanobind** | — | BSD-3-Clause | github.com/wjakob/nanobind |
| [sounddevice](https://github.com/mgeier/python-sounddevice) | 0.5.x | MIT | github.com/mgeier/python-sounddevice |
| ↳ links **PortAudio** | — | MIT-style | portaudio.com |
| ↳ the ASIO-enabled PortAudio DLL includes the **Steinberg ASIO SDK** | — | GPL-3.0 *or* Steinberg proprietary | steinberg.net/developers |
| [PyAudioWPatch](https://github.com/liftoff/PyAudioWPatch) | 0.2.x | Apache-2.0 | — |
| [soundfile](https://github.com/bastibe/python-soundfile) | 0.12+ | BSD-3-Clause | github.com/bastibe/python-soundfile |
| ↳ links/bundles **libsndfile** | — | **LGPL-2.1** | github.com/libsndfile/libsndfile |
| [PyQt5](https://www.riverbankcomputing.com/software/pyqt/) | 5.15.x | **GPL-3.0-or-later** *or* Riverbank commercial | riverbankcomputing.com |
| ↳ **Qt** libraries | 5.15.x | **LGPL-3.0** | qt.io |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.6.x | BSD-3-Clause | github.com/pytorch/pytorch |
| [torchaudio](https://github.com/pytorch/audio) | 2.6.x | BSD-3-Clause | github.com/pytorch/audio |
| [librosa](https://github.com/librosa/librosa) | 0.10+ / 1.x | ISC | github.com/librosa/librosa |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | 0.20+ | Apache-2.0 | github.com/huggingface/huggingface_hub |
| [torchvision](https://github.com/pytorch/vision) | 0.21 | BSD-3-Clause | github.com/pytorch/vision |
| [transformers](https://github.com/huggingface/transformers) | 4.x | Apache-2.0 | github.com/huggingface/transformers |
| [timm](https://github.com/huggingface/pytorch-image-models) | 1.x | Apache-2.0 | github.com/huggingface/pytorch-image-models |
| [safetensors](https://github.com/huggingface/safetensors) | 0.x | Apache-2.0 | github.com/huggingface/safetensors |
| [einops](https://github.com/arogozhnikov/einops) | 0.8.x | MIT | github.com/arogozhnikov/einops |
| [matplotlib](https://github.com/matplotlib/matplotlib) | 3.x | PSF-style (matplotlib license) | github.com/matplotlib/matplotlib |
| [PyYAML](https://github.com/yaml/pyyaml) | 6.x | MIT | github.com/yaml/pyyaml |
| [OmegaConf](https://github.com/omry/omegaconf) | 2.3.x | BSD-3-Clause | github.com/omry/omegaconf |
| [tqdm](https://github.com/tqdm/tqdm) | 4.x | MPL-2.0 AND MIT | github.com/tqdm/tqdm |
| [psutil](https://github.com/giampaolo/psutil) | 7.x | BSD-3-Clause | github.com/giampaolo/psutil |
| [requests](https://github.com/psf/requests) | 2.x | Apache-2.0 | github.com/psf/requests |

---

## 1b · Third-party source code inside this repository

| Files | From | License |
|---|---|---|
| `audioenhancer/backends/mega53_net/attend.py`, `bs_roformer.py` | [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (`models/bs_roformer/`), the network of the MVSep Mega 53 model. Changed: imports, so it loads as a package, and the `beartype` decorator replaced by a no-op. | **MIT**, © 2024 Roman Solovyev (ZFTurbo); text in `mega53_net/LICENSE` |
| `audioenhancer/backends/mega53_net/rotary.py` | [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch) 0.8.9, unchanged | **MIT**, © 2021 Phil Wang; text in `mega53_net/LICENSE-rotary-embedding-torch` |
| `audioenhancer/backends/mega53_net/config.py` | Values of `mvsep_mega_model_bs_roformer_53_stems.yaml` from release v1.0.21 of the first repository | **MIT**, as above |

These files keep their MIT license inside this AGPL-3.0 project.

---

## 2 · AI models (downloaded on first run — NOT bundled)

| Model | Used for | Source | License |
|---|---|---|---|
| **FlashSR** | Audio super-resolution (high-bandwidth restoration) | Code: [jakeoneijk/FlashSR_Inference](https://github.com/jakeoneijk/FlashSR_Inference) · Weights: [jakeoneijk/FlashSR_weights](https://huggingface.co/jakeoneijk/FlashSR_weights) · Redistributed via [laion/FlashSR_One-step…](https://huggingface.co/laion/FlashSR_One-step_Versatile_Audio_Super-resolution) · Paper: [arXiv:2501.10807](https://arxiv.org/abs/2501.10807) (Im & Nam, KAIST, ICASSP 2025) | ⚠️ **No explicit license.** The upstream repo and weights carry **no LICENSE file / license tag**. The LAION *redistribution's* inference script (`enhance.py`) is **Apache-2.0**, but the model weights + original model code (`FlashSR/`, `TorchJaekwon/`) are unlicensed as published. **Confirm terms with the authors before any redistribution.** |
| **Apollo** | Music restoration (lossy-codec repair); also the optional "Instruments up front" step of Orchestra mode | [JusperLee/Apollo](https://github.com/JusperLee/Apollo) · [HF JusperLee/Apollo](https://huggingface.co/JusperLee/Apollo) | **CC BY-SA 4.0** (attribution + share-alike) |
| **De-Limiter** | De-limiting / dynamics recovery | [jeonchangbin49/De-limiter](https://github.com/jeonchangbin49/De-limiter) | **MIT** |
| **Demucs** `htdemucs_ft` — *code* (package `demucs` 4.1.0) | Orchestra mode: splitting the music into instruments | [adefossez/demucs](https://github.com/adefossez/demucs) · [PyPI](https://pypi.org/project/demucs/) | **MIT**, © Meta Platforms, Inc. and affiliates |
| **Demucs** `htdemucs_ft` — *pretrained weights* | same | `dl.fbaipublicfiles.com/demucs` (Meta) | ⚠️ **Not MIT; no license granted.** The author: "not covered by the MIT license, and are provided only for scientific purposes" ([issue 327](https://github.com/facebookresearch/demucs/issues/327#issuecomment-1134828611)); since October 2026 his [README](https://github.com/adefossez/demucs#license) calls the license of the weights "not clear" and says he cannot grant one. Trained on [MUSDB18-HQ](https://zenodo.org/records/3338373) (non-commercial) and 800 further songs. **Do not use commercially.** |
| **julius** 0.2.8 (used by Demucs) | Orchestra mode | [adefossez/julius](https://github.com/adefossez/julius) · [PyPI](https://pypi.org/project/julius/) | **MIT** |
| **MVSep Mega 53** (BS-RoFormer, 53 instruments) — *pretrained weights* | Orchestra mode, optional live mixer: finding the single instruments | [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training), release [v1.0.21](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) | **MIT**, © Roman Solovyev (ZFTurbo). The author confirmed MIT for these weights in [issue 245](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245); he adds that he does not hold the copyright to all of the audio the model was trained on and gives no guarantee about it. **Not bundled and not hosted here:** the app downloads the file (1.37 GB, pinned by SHA-256) from the author's GitHub release only after asking. |

---

## 3 · Build tooling

| Tool | License | Note |
|---|---|---|
| [PyInstaller](https://github.com/pyinstaller/pyinstaller) | GPL-2.0-or-later **with the PyInstaller bootloader exception** | The exception explicitly permits bundling the bootloader with non-GPL applications. |

---

## 4 · Compliance notes (copyleft components)

- **PyQt5 (GPL-3.0) / Qt (LGPL-3.0):** AudioEnhancer's **source code is publicly available** in this repository.
  PyQt5 is used under the GNU GPL v3. The LGPL components (Qt, libsndfile, libsoxr, PortAudio) are **dynamically
  linked** (standard pip wheels), so users may replace/relink them and may reverse-engineer those libraries for the
  purpose of debugging such modifications, as required by the LGPL.
- **Apollo (CC BY-SA 4.0):** used as-is (downloaded, not modified or redistributed by this project). If adapted,
  derivatives must be shared under CC BY-SA 4.0.
- **Steinberg ASIO:** the ASIO SDK is used under its GPL-3.0 option, which is compatible with this project's
  AGPL-3.0. The DLL comes from the official `sounddevice` wheel; this project does not ship it. *ASIO is a trademark
  and software of Steinberg Media Technologies GmbH.*
- **Fine-tuned Apollo weights:** the "fine-tuned" option in the app refers to locally trained weights. They are **not
  distributed**: they derive from CC BY-SA 4.0 weights and were trained on data whose terms do not allow release here.
- **FlashSR:** see the caveat above — **no explicit upstream license**. Treated as download-by-user only; this
  project does not redistribute the weights or model code.
- **Demucs:** the setup does **not** download it. When Orchestra mode is started for the first time, the app shows the
  weight terms above and downloads only after the user accepts. Code and weights then come directly from PyPI and Meta's
  server, are checked against pinned SHA-256 values, and the license files of `demucs` and `julius` are stored next to
  them. This project neither hosts nor redistributes the weights.
- **Permissive packages** (MIT / BSD / Apache / ISC): attribution retained above; full license texts are available
  in each upstream repository.

## Data behind `dsp/depth_trees.npz` (CC BY 4.0, recordings not included)

Regression trees learnt from measurements on these recordings, which were changed (placed in rooms, mixed, separated):

- BabySlakh / Slakh2100, E. Manilow et al., https://zenodo.org/records/4603870
- ChoraleBricks, https://zenodo.org/records/20849469
- Anechoic Pop-Rock Recordings, University of Surrey, https://zenodo.org/records/24696828
- Open Database of Spatial Room Impulse Responses at Detmold University of Music, S. V. Amengual Gari et al., https://zenodo.org/records/4116247
- Arvedi Auditorium room impulse responses, https://zenodo.org/records/20098848

---

*Audit date: 2026-12-26. v3.1.0 adds no new package or model. Versions reflect the environment used to build/verify it; licenses are stable across
minor versions unless noted upstream.*