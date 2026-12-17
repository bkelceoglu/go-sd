# GO-SD

**A fast, lightweight local WebUI for Stable Diffusion & SDXL — powered by Go + Python.**

No Gradio overhead, no heavy startup, and **0 MB VRAM used until you actually load a model**.

---

## New Features

- **Multi-Style Reference Blending (1–4 Images):** Upload multiple style artworks with independent blend weights and switch between **Balanced Blend** (norm-preserving CLIP embedding blend, minimal latency) and **Multi-Token Fusion** (`MultiIPAdapterImageProjection`).
- **Multi-Subject / Pet / Object Extraction & Regional Composition (1–5 Images):** Independent dropdown for up to 5 human faces (YuNet/Haar crop), pets, fruits, or objects (CPU `onnxruntime` / offline OpenCV GrabCut background isolation with 0 MB GPU VRAM), composed into one scene via dynamic 2/3-slot IP-Adapter conditioning and soft feathered `IPAdapterMaskProcessor` regional masks. Automatic `up.block_0[1]` damping lets subjects render cleanly in the active Style Reference aesthetic.
- **Live GPU/RAM Cost Estimator & Pre-Generation Confirmation Modal:** Real-time readout of estimated extra memory, render time multiplier, and active IP-Adapter slots driven by [`config/settings.json`](config/settings.json) (`GET /api/reference-config`), with a pre-render confirmation dialog when thresholds are exceeded.
- **Style-from-Image Generator (`✨ Generate Style`):** Analyze any uploaded Style Reference image locally via zero-shot CLIP (`openai/clip-vit-base-patch32`) against [`config/style_taxonomy.json`](config/style_taxonomy.json) to generate a reusable positive/negative style preset, edit it in a preview modal, and save it to `styles/50_user_styles.json` with instant hot-reload.
- **Civitai Model & LoRA Browser:** Dedicated **Civitai** tab inside Model Manager to search, filter (`Checkpoint` / `LoRA`, Base Model, Sort, NSFW toggle), and download `.safetensors` checkpoints (`models/Stable-diffusion/`) and LoRAs (`models/Lora/`) with live SSE progress and browser-side API key header authentication (never stored or logged server-side).
- **Grouped Accordion Style Picker:** Style presets in `styles/` are automatically grouped by filename category into collapsible, color-coded accordions for faster navigation.
- **Two-Tab Generator & Top-Toolbar Generate Action:** Left panel organized into **✨ Prompt & Style** and **🎛️ Parameters** tabs, with the primary **Generate / Load Model** button positioned at the far right of the center toolbar for one-click access from any tab.
- **PyTorch Inference Stability Fix:** Switched SDXL inference & prompt encoding from `torch.inference_mode()` to `torch.no_grad()` to prevent PEFT/LoRA `requires_grad` errors across repeated generations.

---

## Features & Architecture

- **Instant Startup & 100% VRAM Reclamation:** The Go server boots in milliseconds (`<10 MB` RAM) in standby mode; clicking **Unload** shuts down the Python worker completely to reclaim 100% of GPU memory.
- **Multi-Backend Inference:**
  - **Intel Arc GPUs (`xpu`)** via PyTorch XPU (`bfloat16` UNet/VAE with `float32`-stabilized conditioning)
  - **Intel OpenVINO GenAI** for native XMX / IR acceleration
  - **NVIDIA GPUs (`cuda`)** and **CPU**
- **SDXL Long-Prompt & Weight Encoding:** Supports arbitrary-length prompts (`>77` tokens via 75-token CLIP-L + CLIP-G chunking), A1111/SD.Next attention weighting (`(term:1.3)`, `(term)`, `[term]`), and `BREAK` boundaries.
- **Sampler / Scheduler Selection:** Switch per job between `Euler a`, `DPM++ 2M Karras`, `DPM++ 2M SDE Karras`, `Euler`, and `UniPC`.
- **2nd-Pass Hires.fix:** Optional LANCZOS upscale (`1.1x–2.0x`) + SDXL Img2Img refine pass sharing active model weights in VRAM.
- **LoRA Adapters (`Auto` & Manual):** Discovers `.safetensors` LoRAs in `models/Lora/`, supports **Auto (Smart Match)** via `models/Lora/catalog.json` (plus filename-keyword fallback) and manual weight scaling (`0.10–1.50`), with in-memory adapter caching.
- **ADetailer Region Refine (Optional):** Lazy-loaded NudeNet object detection + feathered SDXL inpaint refinement pass (`Faces + Anatomy`, `Faces Only`, or `Anatomy Only`).
- **Multi-Slot IP-Adapter Plus:** Independent **Style Reference (1–4)** and **Subject / Pet / Object Reference (1–5)** accordions supporting multi-style blending, automatic CPU face/object extraction, soft regional attention masks, and automatic temporary file staging and cleanup.
- **Extensible Presets:** Hot-reloaded style presets (`styles/`) and negative prompt presets (`negatives/`) with Append / Replace UI controls.
- **Built-in Model Manager & Gallery:** Search **HuggingFace Hub and Civitai** to download Checkpoints, LoRAs (`models/Lora/`), or OpenVINO IR packages directly from the UI; browse date-organized outputs, lightbox viewer, and ZIP/CSV export bundles.

---

## Requirements

- **Go 1.27+** (when building from source)
- **Python 3.11+** with dependencies defined in [`pyproject.toml`](pyproject.toml) (`torch`, `diffusers`, `transformers`, `accelerate`, `peft`, `nudenet`, or `openvino-genai`)
- At least one Stable Diffusion / SDXL model (`.safetensors` in `models/Stable-diffusion/` or OpenVINO IR directory in `models/OpenVINO/`)

---

## Quick Start

### 1. Get GO-SD & Setup Worker Environment
Clone the repository, create the isolated `.venv` Python worker environment for your hardware, and build the binary:

```bash
git clone https://github.com/bkelceoglu/go-sd.git
cd go-sd

# Choose ONE setup target matching your hardware:
make setup-xpu       # Intel Arc GPU (PyTorch XPU + OpenVINO GenAI)
make setup-cuda      # NVIDIA GPU (CUDA)
make setup-openvino  # Lightweight OpenVINO GenAI only (no PyTorch)
make setup-cpu       # CPU-only

make build
```

*(Tip: Install [`uv`](https://docs.astral.sh/uv/) for faster `.venv` creation; `make setup-*` automatically falls back to `python3 -m venv` + `pip` if `uv` is not installed.)*

### 2. Add Models & Optional LoRAs
- Place SDXL checkpoints (`.safetensors`) in `models/Stable-diffusion/` (or OpenVINO IR folders in `models/OpenVINO/`).
- Place SDXL LoRAs (`.safetensors`) in [`models/Lora/`](models/Lora/README.md).
- *(Alternatively, skip manual downloads and use the built-in **HuggingFace Hub** or **Civitai** tabs inside Model Manager to download Checkpoints, LoRAs, or OpenVINO packages.)*

### 3. Run
```bash
# Intel Arc GPU (default)
./bin/go-sd -port 8080 -device xpu

# NVIDIA GPU
./bin/go-sd -port 8080 -device cuda

# CPU
./bin/go-sd -port 8080 -device cpu
```
Then open **http://localhost:8080** in your browser and click **Load Model**.

---

## Options, Configuration & Directories

Runtime settings, limits, HuggingFace Hub options, and export templates live in [`config/settings.json`](config/settings.json):

- [`styles/`](styles/README.md) — Hot-reloaded positive/negative style presets (`.json` / `.ini`; custom saved styles live locally in `styles/50_user_styles.json`, gitignored)
- [`config/style_taxonomy.json`](config/style_taxonomy.json) — Editable CLIP zero-shot taxonomy used by the Style-from-Image analyzer
- [`negatives/`](negatives/README.md) — Modular negative prompt presets (`.json` / `.ini`)
- [`models/Lora/`](models/Lora/README.md) — LoRA weights and auto-match catalog (`models/Lora/catalog.json`, auto-updated for Hub downloads without overwriting curated rules)

| Flag | Default | Description |
|---|---|---|
| `-config` | `config/settings.json` | Studio JSON configuration file |
| `-port` | `8080` *(from config)* | Web UI listening port override |
| `-device` | `xpu` *(from config)* | Compute device override (`xpu`, `cuda`, `cpu`) |
| `-python` | `.venv/bin/python` | Python executable inside virtual environment |
| `-model` | *(auto-detect)* | Optional default checkpoint path |
| `-styles` | `styles` *(from config)* | Custom style presets directory override |
| `-version` | `false` | Show version and exit |

---

## How It Works

```text
Browser (Web UI) ──HTTP/SSE──▶ Go Server (cmd + studio) ──stdin/stdout JSON──▶ Python Worker (engine/worker.py)
```

Go handles the web UI, preset/LoRA resolution, HuggingFace & Civitai downloads, reference staging/cleanup, gallery, and ZIP exports; Python runs only when a model is actively loaded for inference or local CLIP style analysis.

---

## Disclaimer & Responsible Use

GO-SD is an open-source, **100% local** software tool provided strictly **"AS IS"** without warranty of any kind. The developer does **not** host, distribute, or curate third-party AI checkpoints/LoRAs, does not operate any remote inference servers, and has no access to or visibility into user prompts, reference images, or generated outputs.

- **Reference Photos, Portraits & Human Faces:** Before uploading or conditioning generation on any photograph, portrait, face, likeness, or third-party artwork (including via Style or Subject/Face IP-Adapter inputs), **you are solely responsible** for obtaining all legally required rights, permissions, licenses, and explicit consent from all depicted individuals and rights holders.
- **No Developer Liability:** **The author and contributors bear zero legal, financial, ethical, or civil/criminal responsibility or liability** for any content generated, modified, exported, or distributed using this software, nor for any misuse — including non-consensual imagery (deepfakes or intimate imagery), defamation, privacy violations, copyright/trademark/publicity-right infringement, or unlawful material.
- **Compliance & Model Licenses:** You are solely responsible for ensuring that your inputs, outputs, and downloaded third-party checkpoints, LoRAs, and detectors comply with all applicable local/national laws and each model's own license terms.

---

## License

[MIT](LICENSE)
