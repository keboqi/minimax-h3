# Prism Studio

A creative workspace for video, images, music, and audio production, with a
standalone Gradio interface and deployment toolkit for RTX PRO 6000, L4, L40S, A100 80 GB, H100, H200, B200, and B300 GPUs.
Prism Studio brings multiple generation engines together with shared media
and jobs. It provisions ComfyUI, the required models, and acceleration
tools for local and Modal deployments.

Formerly the MiniMax H3 launcher. Existing launch commands, configuration keys,
storage paths, and APIs remain compatible.

## Creative workspace

`bash run_h3.sh` and `python gradio_app.py` launch the workspace. Local and
Modal launches use the same UI.

One top bar holds the navigation, so the centre of the window stays for the
work: the Create tasks, in two groups (Video, Image and Song; then Remake, Storyboard, Soundstage and
Dubbing), then
Media, Jobs and System, with backend and job status
at the right. Picking a task opens it from any tab; when a task has multiple
studio engines, its engine switcher sits in the right corner of the top bar. On narrow windows the bar stacks into scrolling rows.

The studio layout separates composition, output settings, and preview into
clearly marked sections, with a shared teal palette in light and dark mode.
The H3 composer keeps inputs and the prompt beside results and generation
actions. Recipes and output essentials stay visible; every other setting sits
below in **Fine-tune**, one named tab per group (Model & sampling; Size, seed &
canvas; Prompt writer; Speed & attention; Memory & decoding; Upscale & finish;
Input upscaling). Generate actions sit directly under the result, and
Ctrl/⌘+Enter generates with the visible engine.
Mobile section links jump to compose, generate, preview, and settings.
Create supports H3,
LTX 2.5, Qwen Image 2.1, FLUX 3, MOSS-Image, Fibo 2.0, MiniMax Music 3, YuE2,
[Soundstage](docs/features/soundstage.md), the audio production workspace powered by Drama 3, and
[Dubbing](docs/features/dubbing.md), which transcribes, translates (or keeps the language and fixes or rewrites lines) and re-voices a video
with each speaker's cloned voice, with every line editable before dubbing. Prompt suggestions require
acceptance. Media includes indexed search, shared tags/favorites, lineage,
image comparison, synchronized video playback, and downloads from video URLs.
**Image** defaults to **Qwen Image 2.1**, and **Song** defaults to **MiniMax Music 3**.
Both tasks remember explicit engine choices.

Song is one studio of three columns, side by side on a wide screen and stacked
on a phone: **Brief**, **Draft**, and **Record** with the session's takes. The
draft stays in view while you listen.

**Brief.** With MiniMax Music 3, start with a plain-language idea or a starter
example. Three optional choices replace music jargon: **Who sings** (Auto,
female, male, duet, group, or Instrumental), **Lyric language**, and **Made for**
(full song, short hook or jingle, or background music), plus the length limit
with 30-second, 1-, 2-, or 3-minute buttons. **Write the song** then makes the
producer's decisions: it sizes a song form to the length limit (a hook for 30
seconds, verse and chorus for a minute, a bridge and final chorus for three
minutes), passes a lyric-line budget per section, and writes a caption with
tempo, energy map, section-by-section arrangement, and ending, plus singable
original lyrics. Conventions follow the genre named in the idea: rap gets a
hook-first form with dense one-bar verse lines, dance gets builds and drops,
ballads and folk grow through restraint, and ambient cues evolve around a motif.
**Write & generate a take** is the one-click alternative: it applies the
writer's draft without review (Undo still restores the previous draft) and
starts a take through the normal Generate button and queue; a writer failure
stops before any GPU job. To use your own lyrics, type them straight into the
draft. The writing service and optional visual inspiration sit in collapsed
panels in the brief.

**Draft.** A live **song check** above the lyrics shows the section timeline and
estimated length, and flags drafts that would be cut off, missing tags or a
chorus, overlong lines, and lyrics in an instrumental. The writer's suggestion
appears below it for review, with Undo after acceptance. Existing lyrics are
kept exactly unless **Polish my lyrics** is selected. Buttons under the lyrics
add a section tag or repeat the last chorus.

**Record.** Generate needs a music description; with lyrics alone, Write drafts one.
After each take, the status reports its length and warns when it ran to the
limit (likely cut off) or ended far earlier than planned. Advanced generation
controls stay collapsed. **Your takes** lists every take from the browser session
with its length and seed. Pick any two as A and B to play them back to back; the
panel names what changed between their drafts (description, lyrics, length,
voice, seed, and so on). **Back to take A's draft** restores the draft that
produced a take, and **Use take A's seed** keeps its seed for the next take.
Takes are kept for the session only; every file also stays in **Media**.
**What should change?** takes a listener's words, or one-click quick fixes such
as *Stronger chorus* or *The voice gets lost*; **Revise the draft** sends them to
the writer, which makes the smallest musical change while keeping everything
else, and brings the draft into view to review it.

Song with YuE2 uses the same studio and choices. Its writer turns the
idea into a short comma-separated style tag line, which YuE2 reads best, in
the order YuE2's authors use: the sung language first and the BPM last. Its
draft has **Lyrics** and **Score** tabs. After a take that
planned or used a score, the **Score** tab shows it; **Reuse this score for the
next take** keeps the melody while the style or sound changes; **Reuse take A's
score** in **Your takes** does the same for any earlier take. While a reused
score is in use, the song check compares the lyrics with the words that take
sang: it flags a changed line count and any line that gained or lost more than
one syllable, since the melody has notes for the old words. Scores are saved
beside the song as `<song>.score.abc` and deleted with it. The **Score** tab
also holds the composition mode (plan melody + chords, plan melody only, or no
score); the brief offers 1-, 2-, 3-, or 5-minute duration presets. YuE2
needs both a style and lyrics, so Generate waits for both; an instrumental gets
section tags that follow the planned form.

Jobs capture requests before the GPU queue, retain seeds for failed-variant
retries, and support separate H3 finishing retries. SQLite stores technical job
history across restarts. A signed browser cookie and recovery key preserve
ownership. Request content stays temporary and is never saved. Recovery observes recorded backend
work and never automatically resubmits an ambiguous request.

See the [workspace operating guide](docs/workspace.md) for retention,
backup/restore and comparison limits. Automated tests run on CPU with synthetic
backends; GPU inference and deployment are validated separately.

## What is included

- Unified H3 video, image, and audio result formats across text,
  first/last-frame, and reference-media conditioning
- H3 Image defaults to **MiniMax H3 Image (Official)**: a dedicated image checkpoint,
  six Euler/PDD steps at CFG 1, native 16 MP presets, and editing with up to sixteen
  ordered images. The INT8 model, FP16 image VAE and optional local Qwen3.5 9B prompt
  expander download on first use; it reuses the H3 INT8 text encoder. Disable local
  expansion when supplying a complete English description. Local expansion and remote
  **Suggest a prompt** use separate generation/editing recipes adapted from MiniMax's
  official image prompt-writing skill. Results save automatically.
- **Pruna P-H3-Image** remains selectable under H3 image backend: its eight-step
  LoRA reuses the selected Video FL2VA base and supports up to eight images.
- Audio results decode the native H3 stereo soundtrack without creating a video
- One Image workspace for Qwen Image 2.1, FLUX 3, MiniMax H3, MOSS-Image, Fibo 2.0,
  Ming-Image 0.2 Design, Nemotron-Labs-Image 30B, Ideogram 4.6 Dev, GPT Image, Nano Banana,
  and MAI-Image, with a shared prompt, ordered editing references, results, and independent model settings
- Official H3 Image has independent image settings; Pruna reuses the Video → MiniMax H3 model profile
- MOSS-Image supports text-to-image generation only, with Fast, Balanced and Quality
  presets and optional Spectrum acceleration
- Fibo 2.0 Dev generation/editing and Edit Turbo, with ordered reference images
- Ideogram 4.6 Dev 9.3B open-weight precision image editing and typography with local
  Magic Prompt (Qwen3-VL 8B LoRA) and Snapback pixel preservation
- A dedicated LTX-2.5 text/image-to-video tab with synchronized audio
- A dedicated MiniMax Music 3 tab for caption-and-lyrics song generation
- A dedicated YuE2 tab for score-planned or direct lyrics-to-song generation
- Soundstage for script writing and direction, voice casting, sound effects,
  music, reusable takes, and mixing
- Dubbing: local (OmniVAD + Qwen3-ASR + ForcedAligner + Hy-MT) or Gemini
  transcription and translation, vocal separation, a line editor, and Drama 3
  voice-cloned dubbing muxed back into the video with subtitle tracks
- Media downloads from video URLs with yt-dlp, including saved per-site cookies
- All ten official LTX-2.5 ComfyUI workflows for two-stage generation,
  audio-to-video, text-to-audio, video editing, reference sheets, motion tracks,
  in/outpainting, and pose/depth/canny control
- LTX-2.5 image-to-video uses a visual start-image input plus optional custom
  middle/end keyframes
- Live queue position, workflow stage, node count, overall work, and sampling schedule
- Switchable video/image/audio gallery with thumbnails and lazy previews
- Speed and quality NVFP4 profiles plus the official Original BF16 profile
- Selectable Qwen3.5 9B BF16 and INT8 ConvRot encoders with the [MiniMax H3 v2 projection and LoRA](https://huggingface.co/Alissonerdx/Qwen3.5-9B-Minimax-H3), alongside the official Qwen3-VL 32B NVFP4/AWQ, INT8 ConvRot, and BF16 text encoders
- Optional model offload at every H3 stage boundary, automatically required for the 32B BF16 encoder
- Default-on reuse of unchanged prompt and image/audio/video conditioning through
  content-addressed ComfyUI input staging
- Optional [face refine](docs/features/h3.md#face-refine) pass for small faces in wide shots
- Per-video SeedVR2 or LTX-2.5 IC-LoRA 2x upscale, LTX-2.5 decompression/deblur, and frame interpolation
- Selectable SeedVR2 target-frame preprocessing for start/end frames and reference
  images, with downloadable results and no forced downscaling
- Optional generation-stage MiniMax H3 latent 2x upscale, with Balanced BF16,
  Fast FP16, and Quality FP32 model choices
  - Selectable LightX2V Turbo Fusion v1.0 4-step/8-step Full (default for Singularity/Fast and Balanced/Quality), Larry v4-600 EMA, official LightX2V 4-step/8-step, Pika H3 Flex 6-step, and experimental DMAD 4-step Turbo LoRAs,
  including dedicated LightX2V Ref2V adapters for 4 and 8 steps
- Audio-safe SLA block-sparse attention by default, with selectable SageAttention 2,
  Comfy Kitchen comparison, experimental Veda learned sparse attention, and optional
  H3-native zero-copy Sol v0.6.2 sparse attention
- Bit-exact fused H3 modulation projections for LightX2V Turbo
- Two-way feed-forward chunking for ConvRot quality checkpoints
- Optional official INT8 ConvRot video VAE, lazy-downloaded on first use
- Select **CrispVAE INT8** under **Video decoder** for extra fine detail.
  The [combined H3 encoder and CrispVAE decoder](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE)
  downloads on first use (2.23 GiB) and expands to BF16 in memory. Existing
  installs need to rerun `setup_h3.py` and restart ComfyUI or rebuild the Modal image.
- Optional LynnReal Light INT8 video VAE, lazy-downloaded on first use
- Independent Original / LightVAE Lite video encoding and optional LightVAE Lite
  or LightVAE Lite INT8 ConvRot decoding, lazy-downloaded on first use
- H.264 video output with NVENC hardware encoding and automatic CPU libx264 fallback
- Optional 500K single-frame image decoder, lazy-downloaded only when selected;
  visual conditioning retains the official FP16 path when TensorRT decoding is selected
- Hardware-aware ComfyUI memory mode selection
- One-click model unloading and VRAM cache release from the UI
- Default-on **CodecOPSD** reference token pruning for MiniMax H3 Ref2VA visual references and Ref2VA Storyboard scenes (rank-128 reference-row LoRA, lazy-downloaded on first use, with BF16 VLM token pruning)
- **MiniMax H3 Accelerator** (`Balanced` default, `Max Speed`, `Reference Cache Only`) combining Residual Forecast with mixed-precision Reference Cache, active across 8-step Turbo, >15 s sequential context windows, and Stage 1 of native latent upscale (plus Stage 2 at ≥3 refine steps)
- Spectrum v0.2.30, FirstBlockCache, and native ComfyUI EasyCache alternatives
- Matching local and Modal deployment paths
- Version-aware, resumable Hugging Face model provisioning

## Feature guides

- [MiniMax H3](docs/features/h3.md): models and presets, LightVAE, Veda, FL2VA voice
  references, Semantic Bridge, attention and Turbo, prompt writers, result formats,
  latent upscale and input image upscale
- [Other engines](docs/features/engines.md): LTX 2.5, MiniMax Music 3, Qwen Image 2.1,
  MOSS-Image, Fibo 2.0 and YuE2
- [Media and finishing](docs/features/media.md): the library, comparison, SeedVR2, LTX
  upscaling, restoration, SDR to HDR and interpolation
- [Remake](docs/features/remake.md) for editing existing footage with Viggle Remake
- [Storyboard](docs/features/storyboard.md) for long videos made of H3 scenes
- [Soundstage](docs/features/soundstage.md) and [Dubbing](docs/features/dubbing.md)
- [Workspace operating guide](docs/workspace.md): storage, ownership, jobs and backups

## Requirements

- Linux or WSL2 with Bash
- Python 3.12
- An RTX PRO 6000, L4, L40S, A100 80 GB, H100, H200, B200, or B300, with a compatible CUDA 13 driver (580.65.06+ on Linux)
- Git, FFmpeg, and enough disk space for ComfyUI and the model set
- An NVIDIA driver/GPU for generation; NVENC is optional for faster video encoding
- Hugging Face access to every configured model repository

The Terminal and Colab launchers detect the GPU before setup and model downloads.
On Modal, set `H3_MODAL_GPU` at deploy time to `L4`, `L40S`, `H100`, `H200`, `B200`, `B300`, or
`A100-80GB`. The default is `RTX-PRO-6000`.

| GPU | FLUX 3 and profile-specific text encoder | Stage offload | Attention choices | Drama 3 default |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 | NVFP4 | Off | Sage 2, Kitchen, SLA, Veda, Sol-Attn, Auto | FP8 |
| L4 (24 GB) | INT8 ConvRot | On | PyTorch, SLA, Auto | ComfyUI W4A8 (experts in RAM) |
| L40S (48 GB) | INT8 ConvRot | On | PyTorch, SLA, Auto | INT4 |
| A100 80 GB | INT8 ConvRot | On | PyTorch, SLA, Auto | INT4, eager prefill |
| H100 | INT8 ConvRot | On | PyTorch, SLA, Auto | FP8 |
| H200 | INT8 ConvRot | Off | PyTorch, SLA, Auto | FP8 |
| B200 | NVFP4 | Off | PyTorch, SLA, Auto | FP8 |
| B300 | NVFP4 | Off | PyTorch, SLA, Auto | FP8 |

The Studio starts with the INT8 ConvRot text encoder on RTX PRO 6000, L4, L40S, A100, H100, H200, and B200; on B300 it automatically defaults to non-INT8 (BF16 / FP16 / NVFP4) models across H3, ReCaVSR, SeedVR2, LTX-2.5, Music 3, YuE 2, MOSS-Image, and Qwen Image 2.1.
The pinned SageAttention wheel targets the RTX PRO 6000's SM120 architecture.
L4 and L40S retain hardware NVENC probing for H.264 output and default Podcast to Haru-4B (plus AmphionLive 4B on L4).
B200 and B300 support NVFP4 and use PyTorch for dense attention. Nemotron NVFP4 is
available on Linux with any Blackwell profile. Video encoding falls back to
CPU libx264 when NVENC is unavailable.

The installer pins the ABI-sensitive stack to Torch 2.11.0 + CUDA 13.0,
NumPy 1.26.4, and SciPy 1.15.3, and installs the CUDA 13 TensorRT Python
builder/runtime used by the optional TensorRT VAE. The pinned ComfyUI stack
supplies Comfy Kitchen attention through its matching `comfy-kitchen` dependency. SageAttention
2.2.0 remains installed from the pinned prebuilt wheel for UI comparisons.

## Run locally

Local and Modal provisioning and the UI test environment pin Gradio 6.31.0.
Existing local installs refresh an older Gradio on the next `run_h3.sh` startup;
Spectrum also refreshes from its shared source pin. Modal deployments require a
rebuild/redeploy to pick up these dependency changes.

```bash
git clone <repository-url>
cd minimax-h3
bash run_h3.sh
```

The launcher reuses an active Python 3.12 environment. If the host Python is
marked externally managed (as on Ubuntu) or uses another version, the launcher
provisions Python 3.12 at `h3/.venv` and reuses it on later launches. On Linux
it can bootstrap a missing `uv` into `h3/.bootstrap` without system pip.
Setup, ComfyUI, and Gradio all use the selected interpreter. Run
`setup_h3.py` directly from a writable Python 3.12 environment.

Video saving opens an actual encoder session before choosing NVENC. GPUs without
NVENC, including [H100/H200](https://docs.nvidia.com/dynamo/v1.4.0/multimodal/video-decode-gpu-requirements),
automatically use CPU `libx264` for H.264 MP4 output;
generation stays on the GPU. Audio, frame rate, frame count, and metadata are
preserved. The quality value maps to NVENC CQ or software CRF, with `fast` as
the default software preset (override via `H3_LIBX264_PRESET`). 48 fps interpolation also checks whether its encoder can
actually run, rather than relying on FFmpeg's codec list.

The first run creates `h3/` and installs ComfyUI and dependencies. By default,
`run_h3.sh` does not pre-download models at startup; models download on first
use. To pre-download default model groups in the background from the start
alongside setup (via `h3_prepare.py` in a small uv environment with only
`huggingface_hub`, while the environments and checkpoints in `drama3` and `haru` prepare
once setup is done), pass `--prepare` or set `H3_PREPARE_MODELS`. Gradio starts
beside ComfyUI and opens before ComfyUI's API is up; a job started that early
waits for it. Startup never waits for background downloads, and a failed
download only logs a warning:

```bash
bash run_h3.sh                                     # download models on first use (the default)
bash run_h3.sh --prepare h3                        # pre-download MiniMax H3 defaults
bash run_h3.sh --prepare h3,drama3,qwen_image,haru # also Drama 3, Qwen Image 2.1, and Haru Podcast
bash run_h3.sh --no-prepare                        # explicitly disable background preparation
```

`h3` is the MiniMax H3 tab's default Video workflow, `drama3` the SGLang-Omni
environment and checkpoint plus the default ASR (Qwen VoiceDesign and Stable Audio 3
are small and download on first use), `qwen_image` the Qwen Image 2.1 tab's
default preset, and `haru` the Podcast tab's vLLM-Omni (`haru_vllm`) environment
and Haru checkpoint (`H3_PODCAST_HARU_MODEL`, default `nvfp4`). Other checkpoints,
encoders, VAEs and LoRAs download on first use; see the
[H3 guide](docs/features/h3.md) for the model set and presets. Later runs refresh
only stale files; lazy checkpoints remain local and are fetched again if missing
or incomplete. Modal endpoints do not use this; their images and volume carry
their own models.

On Debian/Ubuntu standalone hosts, `run_h3.sh` also installs the `ffmpeg` system
package through `apt-get` (using `sudo` when needed) if `ffmpeg` or `ffprobe` is
missing.

On Linux x86-64 with AVX2, the launcher also uses Smear from `PATH` or
installs the checksum-pinned v0.1.0 release under `h3/.bootstrap`. Other
launchers use `smear` and `smear-probe` when available on `PATH`. Set
`H3_SMEAR=0` before launching to skip installation and use FFmpeg exclusively.
Keep FFmpeg and ffprobe installed for unsupported operations and retries.

Smear handles selected JSON metadata queries and eligible single-clip
Storyboard MP4 copies. In Remake, **Full audio (.m4a)** copies the entire
first audio track without re-encoding. The codec must be compatible with M4A.
**Extract audio** still converts the selected window to mono WAV.

The UI listens on `http://127.0.0.1:7860` by default. Local and Modal launches
use ComfyUI Dynamic VRAM on every GPU size, allowing stage-offload workflows to
move models to system RAM. Without an offload barrier, ComfyUI smart memory can
still retain the compact NVFP4/INT8 stack in VRAM. Do not launch with
`--gpu-only` when using the 51.5 GB BF16 text encoder: under that mode ComfyUI
sets each model's offload device to CUDA, so an unload request cannot release
its VRAM residency. CUDA allocation and the Comfy model compiler stay enabled
globally. Only a standard latent-refinement pass whose video latent exceeds one
and a half million spatiotemporal positions bypasses the compiler; this isolates an AIMDO
malloc-graph incompatibility with SLA's high-resolution Triton specialization
without slowing ordinary generation or tiled refinement.

The `/generate_video` endpoint requires a prompt and uses the MiniMax H3
defaults. It returns a public HTTP download URL and generation status.
The `/generate_video_advanced` endpoint exposes every generation control.
See `/gradio_api/openapi.json` on the running app for the request schema.
The LTX tab is also available as `/generate_ltx25_video` and shares the same
single-job ComfyUI queue. Qwen Image 2.1 is available as
`/generate_qwen_image21` and uses that queue as well.

`run_h3.sh` binds Gradio to `0.0.0.0`, so use host firewall rules or a trusted
network when the machine is reachable by other devices.

The standalone launcher (`run_h3.sh`) starts both a Cloudflare
`*.trycloudflare.com` public URL (with the ComfyUI proxy URL alongside it) and a
Gradio Share public link by default. It uses `cloudflared` from `PATH`, or
downloads it into `.cache/cloudflared` on Linux and Windows. Set
`ENABLE_CLOUDFLARE_TUNNEL=false` or `GRADIO_SHARE=false` to disable either link
(set both to `false` for local access only). When invoking `gradio_app.py`
directly, Cloudflare is on by default and setting `GRADIO_SHARE=true` replaces
it unless `ENABLE_CLOUDFLARE_TUNNEL=true` is also set. Gradio's share relay
sometimes refuses connections, from Colab especially, so the launcher tries
three times, 5 and 15 seconds apart, then opens a Cloudflare URL instead when
Cloudflare was not already started.
Modal continues to use its own public endpoint.

Cloudflare's [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/#limitations)
do not support Server-Sent Events (SSE), which Gradio uses for queue progress.
The workspace browser carries queue updates and session heartbeats over
WebSockets, so generation progress and intermediate results reach the UI through
Cloudflare without relying on public SSE support. External Gradio API clients
still use HTTP/SSE; use a named Cloudflare tunnel when those clients require SSE.
Disable the automatic Quick Tunnel with `ENABLE_CLOUDFLARE_TUNNEL=false` when
running your own tunnel.

To provision without launching:

```bash
python3 setup_h3.py --install-dir ./h3
```

To refresh an existing installation without reinstalling its environment:

```bash
python3 setup_h3.py --install-dir ./h3 --skip-env
```

## Deploy on Google Colab

Run MiniMax H3 directly on Google Colab using [`minimax_h3_colab.ipynb`](./minimax_h3_colab.ipynb):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/keboqi/minimax-h3/blob/main/minimax_h3_colab.ipynb)

Features in the Colab notebook:
- **Instant startup with Python 3.12**: Automatically provisions an isolated Python 3.12 environment with `uv` matching the pinned PyTorch 2.11 + CUDA 13 and SageAttention cp312 runtime requirements.
- **Background model provisioning**: The launch cell's ticked groups (MiniMax H3 by default; Drama 3 and Qwen Image 2.1 optional) download while the app starts, without delaying it. Everything else downloads automatically on first use.
- **Cheaper repeat launches**: Successful setup records its inputs, installed package versions and dependency checkout files. Unchanged installations skip dependency installs and Git fetch/reset operations. Changed inputs, package drift or missing source files trigger setup again. Set `H3_REFRESH_SETUP=1` when launching, or run `python setup_h3.py --refresh`, to force a refresh.
- **Resumable RAM transfers**: Interrupted checkpoint downloads keep their private Hugging Face transfer cache for retry within the same Colab runtime. Completed transfers release that cache; a new runtime loses RAM contents. Transfers lock individual model destinations, with short manifest commits, so unrelated on-demand downloads can proceed during background preparation.
- **Model checkpoints in RAM**: Cell 5 sets `H3_RAM_MODELS_DIR=/dev/shm/minimax-h3-models`, so those preloaded files (the Drama 3 checkpoint included) and Qwen Image 2.1 checkpoints download into RAM behind symlinks at their usual model paths. Colab's disk writes about 340 MB/s and lets only ~2% of RAM wait to be written, so tens of gigabytes on disk stall setup; in RAM they download at network speed. A file goes to disk instead when it would leave less than 32 GiB of RAM or 8 GiB of `/dev/shm` free.
- **Public access via Cloudflare Tunnel**: Generates a `*.trycloudflare.com` URL by default. Enable the independent `ENABLE_GRADIO_SHARE` checkbox in launch cell 6 to add a Gradio public URL alongside Cloudflare; it defaults to off.

## Drama 3 speech studio

Compose dialogue, reuse a saved cast, and generate speech on SGLang-Omni
(Linux). Auto can rewrite a draft, prepare voices and sounds, and render it.
See the [Drama 3 guide](docs/features/soundstage.md) for the workflow, speaker library,
backend configuration and deployment requirements.

## Deploy with Modal

Install and authenticate the Modal CLI, then run:

```bash
modal secret create custom-secret HF_TOKEN="$HF_TOKEN"
modal deploy modal_h3.py
```

By default `modal_h3.py` provisions `RTX-PRO-6000`. Set `H3_MODAL_GPU` to
`L4`, `L40S`, `A100-80GB`, `H100`, `H200`, `B200`, or `B300` before `modal deploy` to target another
supported GPU profile.

Keep `h3_modal_image.py` and `h3_modal_sources.py` beside the deploy scripts.
The GPU build installs isolated workers before copying ComfyUI build inputs,
so changing a node pin can reuse those worker layers. It fetches up to four
nodes at once and retries failed fetches twice at the same commit. UI and
prompt edits use runtime mounts. Redeploy normally to pick them up.

For fast CPU-only deployment focused on project review, media browsing, and
backup/transfer without building the GPU image, Playwright, or URL
downloaders, deploy the standalone minimal Workshop script instead:

```bash
modal deploy modal_workshop.py
```

`modal_workshop.py` deploys a separate Modal app (`minimax-h3-workshop` by
default, endpoint label `workshop-cpu`) attached to the same shared volume
(`minimax-h3-data`) so it does not overwrite `modal_h3.py`'s endpoints. It
keeps 1 warm container (`min_containers=1`; override with
`H3_MODAL_WORKSHOP_MIN_CONTAINERS`), installs Tailscale for persistent Workshop
mode (`H3_MODAL_TAILSCALE_PERSISTENT=1`) with hostname `persistent`
(`H3_TAILSCALE_WORKSHOP_HOSTNAME`) and exit-node advertisement enabled
(`H3_TAILSCALE_WORKSHOP_EXIT_NODE=1`), attaches the `custom-secret` Modal
Secret by default (matching `modal_h3.py`; override with `H3_MODAL_HF_SECRET`
or set `H3_MODAL_HF_SECRET=""` to omit it), and `H3_MODAL_WORKSHOP_APP_NAME`,
`H3_MODAL_WORKSHOP_LABEL`, and `H3_MODAL_VOLUME` override the defaults.

Deployment exposes two independent URLs: `workshop` for the CPU-only
**Prism Workshop**, and `h3` for the GPU **Prism Studio** endpoint. Open the **workshop** URL
printed by Modal first. Workshop uses a separate lightweight CPU image with
Modal's default CPU and RAM; opening it does not start an expensive GPU
endpoint or ComfyUI. It serves the full Prism Studio UI/UX plus a **Models**
manager tab on the shared Modal volume, so you can prepare models and projects
(Media, Storyboard, Remake, Soundstage, Dubbing, hosted prompt writers, and GPT
Image API) or test every Studio page and control on CPU, while failing
immediately with an informative message on GPU-only actions (ComfyUI generation,
on-demand GPU model downloads, and local GPU workers) instead of waiting for
ComfyUI. Open a GPU endpoint when ready to generate on the GPU.

The GPU endpoint scales to zero by default (`H3_MODAL_MIN_CONTAINERS=0`), with a
300-second idle scale-down window (`H3_MODAL_SCALEDOWN_WINDOW`). It uses
Modal CPU and experimental GPU memory snapshots to capture ComfyUI
after startup and readiness checks. Restored containers reuse ComfyUI and
start Gradio after restoration so the workspace database, browser ownership and
media catalog are initialized from the current shared volume. The initialized
workspace is committed before the UI accepts requests. Snapshots are created only
for deployed apps; the initial snapshot creation still performs a full startup.
Model weights continue to load on demand during generation. Use the Modal
Containers tab to confirm snapshot restoration and measure cold-start latency.
Changes to the shared volume do not invalidate snapshots, so redeploy after
changing the installed model inventory to capture fresh startup state.

Both endpoints (`h3` and `workshop`) share the volume and its workspace
database, so use one at a time, as noted below.

The **Media library** tab browses videos, images and audio from the shared
volume with the same search, favorites, tags, lineage, settings, A/B
comparison, import, download, historical scan and safe deletion as the main
app. Enhancement (SeedVR2, LTX restoration and upscaling) needs the GPU
endpoint and is not offered there. **Reload shared volume** picks up outputs
the GPU endpoint saved after the page opened.

Select one or more presets (MiniMax H3, Qwen Image 2.1, LTX 2.5, Music 3, or
YuE2), click **Select preset models**, and adjust the individual model/LoRA
selection. **Download / update selected** checks remote versions and downloads
the batch sequentially with resumable Hugging Face downloads. Optional presets
include Qwen Turbo LoRAs and LTX IC-LoRAs. The inventory shows installed,
missing, and unverified files with their disk sizes and source repositories,
grouped into MiniMax H3, Qwen Image 2.1, LTX 2.5, Music 3, YuE2, and SeedVR2
catalog tabs. Each tab can add its entire family to the batch selection.
**Select installed files** and **Remove selected** support batch cleanup;
removal requires the confirmation checkbox. Failed downloads are listed for
retry, and completed files remain saved to the shared volume.

Stop the GPU endpoints before downloading or removing models, or before
importing, annotating, or deleting media, or editing projects/storyboards in
Workshop, then start them after you finish: these
services write the same workspace database on the volume. Modal volumes require a reload to see another
container's commits, and their file locks do not coordinate separate containers.
GPU startup now loads the catalog without provisioning models or checking remote
versions. Generation still downloads missing assets on demand. The old
`manage_models` function (URL label `models`), later `storage_console` (label
`storage`), then `library_console` (label `library`), is now `workshop` (label
`workshop`): it manages models, media, and shared storyboards.

The deployment attaches the `custom-secret` Modal Secret to both runtime
services and requires it to contain `HF_TOKEN`. If your existing secret uses a
different name, deploy with `H3_MODAL_HF_SECRET=your-secret-name`. To make a
hosted prompt enhancer available without entering a key in the UI, also store
`GEMINI_API_KEY` and/or `OPENAI_API_KEY` (plus `OPENAI_BASE_URL` for a
non-OpenAI endpoint) in that Modal Secret. To enable **GPT Image** on the
Image page in Studio and the CPU Workshop, add `GPT_IMAGE_API_URL` and `GPT_IMAGE_API_KEY` (and optionally
`GPT_IMAGE_API_FAILBACK_URL` and `GPT_IMAGE_API_FAILBACK_KEY` for failback)
to that Modal Secret, Colab Secrets, or local `.env`.
GPT Image also edits Remake frames and draws Sound Stage illustrations and style
previews without a GPU. Sound Stage can draw a saved shot plan before speech;
its images carry over when speech supplies the final timing. Independent API
images share a two-requests-per-minute budget per model on each endpoint.
Select **Primary**, **Failback**, or both in Image → GPT Image → Endpoints.
Selecting both distinct endpoints combines their budgets and lets failed requests
retry on the other endpoint. Rate-limited requests wait and retry, while
character matching waits for its portrait and scene images.
GPT Image shows the estimated output cost for the selected quality at its
supported canvas sizes. [OpenAI image generation cost calculator](https://developers.openai.com/api/docs/guides/image-generation#calculating-costs).
The Image page in Studio and CPU Workshop also supports **Nano Banana** with
`GEMINI_API_KEY` and **MAI-Image** with the primary `GPT_IMAGE_API_URL` and
`GPT_IMAGE_API_KEY`. Nano Banana shares 10 requests per minute across its three
Gemini models. MAI-Image 2.7 and 2.7 Flash share 6 requests per minute.
The picker shows native sizes, aspect ratios, and estimated prices. Nano Banana 3
offers 1K, 2K, 4K and 8K alongside native alpha transparency, direct upsampling
(2K/4K/8K), layered SVG output, hard mask-based editing, layer decomposition,
configurable thinking levels, and Google Web/Image Search grounding. Nano Banana 2.1
offers 1K, 2K and 4K. Gemini 3.1 Flash Lite offers 1K, and both MAI models
offer 1K and 2K. For Foundry image edits, the selected framing is passed as
prompt guidance. MAI estimates
use Microsoft's typical per-image price as a baseline and scale with output
area. Actual charges depend on usage and the configured gateway.
[Gemini API pricing](https://aistudio.google.com/docs/pricing).
[Microsoft's MAI Image 2.7 pricing](https://microsoft.ai/news/introducing-mai-image-2-7/).
The same Gemini key also gives the writers optional free Gemma checks (song style detection,
pronunciation note fixes and the strict source check), which stay inside the free per-minute quota
and fall back to the built-in rules. Set `H3_GEMMA=0` to turn them off.
The Modal runtime mounts every model-specific prompt instruction file, including
the Qwen Image 2.1 and YuE2 writers, without rebuilding the heavy ComfyUI image.

The deployment pins the ComfyUI v0.50.0 release at immutable revision
`908b255d84823bcd8449ce149bdd1ef3706a6490`. It includes native Ideogram 4.6 Dev
support (`Ideogram4Scheduler`, `Ideogram46MagicPrompt`, `Ideogram46Snapback`,
[Comfy-Org/ComfyUI#18322](https://github.com/Comfy-Org/ComfyUI/pull/18322),
[Comfy-Org/ComfyUI#18325](https://github.com/Comfy-Org/ComfyUI/pull/18325)),
MiniMax-H3 MLP peak-VRAM chunking ([Comfy-Org/ComfyUI#18298](https://github.com/Comfy-Org/ComfyUI/pull/18298)),
Spark-Attn and VSA2 sparse attention, and retains all prior v0.47.0 fixes:
avoiding INT8 linear dispatch on GB300
([Comfy-Org/ComfyUI#17973](https://github.com/Comfy-Org/ComfyUI/pull/17973)),
`ModelMergeMiniMaxH3` ([Comfy-Org/ComfyUI#17843](https://github.com/Comfy-Org/ComfyUI/pull/17843)),
reduced Flux activation memory ([Comfy-Org/ComfyUI#17688](https://github.com/Comfy-Org/ComfyUI/pull/17688)),
the Dynamic VRAM sampling-schedule restore fix
([Comfy-Org/ComfyUI#16491](https://github.com/Comfy-Org/ComfyUI/pull/16491)),
native RelayVSR, adaptive SeedVR2
VAE slicing ([Comfy-Org/ComfyUI#17508](https://github.com/Comfy-Org/ComfyUI/pull/17508)), native Sol H3 VAE decoding,
H3 latent upscaling, official H3 Image conditioning/PDD sampling, Pruna LoRA bypass support,
and native Fibo 2.0 support ([Comfy-Org/ComfyUI#17240](https://github.com/Comfy-Org/ComfyUI/pull/17240),
[Comfy-Org/ComfyUI#17285](https://github.com/Comfy-Org/ComfyUI/pull/17285)).
It requires frontend package 1.62.3, Comfy Kitchen 0.2.45,
aimdo 0.6.2, workflow templates 0.11.145 and embedded docs 0.5.21.

- H3 temporal de-smear uses V3-A on first use. Select a mode prefixed with
  **V2** to use the earlier checkpoint. Both are CC BY-NC 4.0.
- In Reference media mode, **Singularity V3 LoRA (Ref2VA only)** downloads
  the pruned INT8 ConvRot base and WAS rank 32 adapter on demand. It does
  not need the merged Singularity checkpoint.
- **ForecastCache** is experimental. It shares EasyCache's threshold and timing
  controls and skips at most two consecutive steps. Compare against Off with
  the same seed, resolution and prompt. Accelerator remains the default.
- Ideogram 4.6 Dev supports either Turbo 2-step DMD2 or Turbo 3-step eDMD-LADD
  for generation and editing. The adapters are mutually exclusive.

Media offers native RelayVSR 2x and 4x enhancement for videos and images,
ReCaVSR 2x/4x and Kandinsky 6.0 VSR 2x/2.25x/4x for videos, and Kandinsky
ImageSR 2.0 (1x/2x/4x with Creativity 0–8) for images, with matching models
downloaded on first use and no additional resizing.
v0.42 adds native MOSS-Image, Qwen 3.x decode speedups, TextGenerate cleanup,
baked-in H3 PDD heads and synchronized CUDA-graph teardown.
v0.40.0 fixed Qwen Image 2.1 caching under low VRAM and updates shared
Linear/fusion and bypass-LoRA dispatch. Our optional 500K decoder supplies the
direct single-latent metadata required by the new native H3 still-image path.
The asset system stays off by default for ordinary Linux/Modal launches;
`--enable-assets` opts in. Existing deployments need updated setup and a ComfyUI
restart; rebuild/redeploy Modal images. GPU quality and memory validation remain
separate from the CPU/browser checks.
Version 0.39.0 also reduces asset scan/database contention, pauses scans during
generation, fixes cross-volume uploads, and updates Qwen Image attention support.
This update includes native Qwen Image 2.1 generation/editing, corrected edit
KV-cache placement, compiled Qwen transformer blocks, sparse attention, Comfy
Compiler, optional H3 reference VAEs and DiffSynth/ModelScope H3 LoRA support.
KJNodes 1.5.1 includes the matching H3 low-memory attention callback fix.
This ComfyUI revision also fixes offloaded H3 VAE normalization and blends tiled
VAE output against composited neighbours. It handles RGBA Qwen-VL reference
images and clamps Qwen Image 2.1 FP16 activations in place. Version 0.38.0 adds
SeedVR2 and YuE2 autoregressive optimizations, Qwen Image 2.1 Union ControlNet
support, and asset database startup fixes.

TensorRT VAE is pinned to `4360e00867eca86ab61b3899216c0ec281367b46`.
Upstream now owns optional encoder loading and single-frame encoding. Our
version-5 patch retains reference single-frame decoding, temporal tail trimming
and explicit FP32 decoder normalization casts after ONNX parsing. Provisioning
also installs ONNX for graph-based quantization detection in the compiler. The engine
quality marker is version 4, so existing engines rebuild lazily on the next
TensorRT decode. Model weights are reused. These source and CPU checks do not
replace matched-seed video/audio and memory validation on the deployment GPU.
Changing that pin invalidates the Modal image cache so ComfyUI and its matching
`comfy-kitchen` dependency are rebuilt together.

For local installations, `run_h3.sh` checks the installed ComfyUI revision and
`comfy-kitchen` and frontend-package versions at startup. It also verifies every
static file referenced by the frontend index. It automatically refreshes and
repairs the environment when any check fails; model files are preserved.
Frontend assets are installed in copy mode because aiohttp intentionally rejects
static files that are symlinked outside the package's declared web root.
Both the standalone launcher and Modal deployment also probe the rendered
`/comfyui/` page, its immutable assets, and one encoded nested LTX workflow. A
failed proxy check is reported without withholding the main Gradio UI.
Encoded nested userdata paths are forwarded unchanged so saved workflow folders
load correctly through the proxy, including the bundled LTX 2.5 workflows.

The default LTX 2.5 INT8 option uses the official Comfy ConvRot weights from
`Lightricks/LTX-2.5`. The official workflow inventory also uses
the current LTX-2.5 duration head and spatial/temporal latent upscalers. The
INT8 ConvRot and BF16 options continue to come directly from the same
repository.

Useful environment variables include `H3_MODAL_APP_NAME`,
`H3_MODAL_VOLUME`, `H3_MODAL_MIN_CONTAINERS`,
`H3_MODAL_SCALEDOWN_WINDOW`, and `H3_MODAL_PROXY_AUTH`. Set
`H3_MODAL_PROXY_AUTH=1` for Modal proxy authentication.
For hosted Gemini API calls, set `GEMINI_API_KEY` and optionally `GEMINI_FREE_API_KEY` (used ahead of `GEMINI_API_KEY` for light models `gemini-3.5-flash-lite`, `gemini-decision-2`, `gemma-4-31b-it`, and `gemma-4-26b-a4b-it`, below any System session key; add it to Modal's `custom-secret` secret to enable it on Modal).

The Gradio service also exposes the full ComfyUI interface at `/comfyui/`
on the same public URL. HTTP, uploads, and live WebSocket progress are proxied
to the private ComfyUI backend on port 8188. Its public Uvicorn transport uses
`wsproto` with per-message compression disabled, matching Modal's WebSocket
feature set while remaining compatible with standalone servers.

Runtime-only Python sources (`gradio_app.py`, the `h3_app` and `h3_ui` packages,
`h3_models.py`, `h3_attention.py`, `h3_prompt_rewriter.py`, and the bundled
H3Acceleration node) are mounted into Modal containers at startup after the
expensive ComfyUI image layer is built. Changes to those sources
therefore reuse the cached ComfyUI, CUDA, Torch, and dependency layers.
`h3_requirements.py` and `h3_sources.py`, which control build-time package
installation, ABI policy and source pins, are copied into an earlier image layer.
Workshop-only packages live in `h3_workshop_requirements.py`, which is excluded
from Studio's build inputs and build-time imports. Changing that list rebuilds
the CPU Workshop dependency layer while reusing Studio's cached image. Changing
shared version pins in `h3_requirements.py` still rebuilds Studio as intended.

## Validation

The consolidated checks run offline and do not require a GPU:

```bash
python -m tests
python -m tests --browser
```

The first command runs discovery, standalone provisioning checks, focused service
contracts and 15 baseline workflow fixtures. Graph fixtures call pure builders
directly, without importing the UI. The second adds browser acceptance using
headless Chrome/Chromium. `python gradio_app.py --selftest` runs the same CPU suite.
CPU PyTorch numerical tests and cached upstream contract tests run when
their optional dependencies are present. Supported GPU inference, TensorRT
compilation and deployment remain separate checks.

See [the architecture guide](docs/architecture.md) for test setup, module
ownership and cancellation boundaries.

## Repository layout

- `gradio_app.py` — workspace launcher
- `h3_app/` — configuration, model services, workflows, generation, media and execution
- `h3_ui/` — application composition, visible sections, events and UI adapters
- `h3_sources.py` — shared local/Modal source pins
- `h3_prompt_rewriter.py` — lazy local Qwen3-VL 8B + MiniMax-H3 LoRA writer
- `prompts/` — system prompts for each engine's prompt writer
- `docs/` — feature guides, architecture, workspace operations and upstream status
- `setup_h3.py` — local environment and model provisioning
- `modal_h3.py` — Modal image, volume, and service lifecycle
- `h3_models.py` — shared model inventory and download logic
- `h3_node_patches.py` — verified compatibility patches for pinned external nodes
- `h3_requirements.py` — shared dependency compatibility policy
- `h3_attention.py` — runtime SageAttention capability probe
- `custom_nodes/H3Acceleration` — bundled H3 acceleration and stage-offload nodes
- Larry's pinned `ComfyUI-MiniMax-H3-Turbo` — quantization-aware Turbo loader/sampler
- Lightricks' pinned `ComfyUI-LTXVideo` plus the pinned KJNodes, ControlNet
  preprocessors, and Video Depth Anything nodes required by the official LTX-2.5
  workflow collection

See [the architecture guide](docs/architecture.md) for preset behavior, module
boundaries, cancellation ownership, preference migration and result metadata.
[Upstream status](docs/upstream-status.md) lists open component and model
upgrade items.
