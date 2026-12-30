# Upstream status

## Component, Tela, and CodecOPSD V1.5 upgrades — 2026-12-30

Checked 34 pinned Git sources, 29 PyPI packages, and 109 Hugging Face
repositories (metadata in `.cache/upstream-audit-2026-12-30/`). ComfyUI
`v0.50.0` (`comfy-kitchen==0.2.45`) remains the latest tagged release.

### Implemented upgrades & adaptations

- **CrispVAE (`ComfyUI-H3-CrispVAE`)** now pins **`v0.3.0`**
  (`d5081eaeb163af01731e9fee29011d79420e901a`): native `comfy_kitchen` INT8
  ConvRot-256 + `CoreModelPatcher` memory management for
  `minimax_h3_crispvae_enc_int8_convrot.safetensors`.
- **Spectrum MiniMax H3 (`ComfyUI-Spectrum-MiniMax-H3`)** now pins
  **`v0.2.31`** (`578143d2021bc9b344a4f858d2a2121c824721b6`): samples INT8 base
  weights without dequantizing them, assembles forecasts on the history device,
  releases actual-forward capture references on return/interrupt, and restores
  native ER-SDE acceleration on ComfyUI `v0.50.0`.
- **CodecOPSD (`Kiteretsu77/CodecOPSD`) + V1.5 weights** now pin `2def493ed1`
  and `HikariDawn/CodecOPSD-H3-Ref2VA` @ `c2b05dab44`. ComfyUI uses
  **`codecopsd_minimax_h3_ref2va_v1.5.safetensors`** (2.66 GB, SHA-256 pinned,
  all-rows LoRA auto-detected via `lora_scope="auto"`). Tela's `:ref` path
  keeps **`codecopsd_minimax_h3_ref2va.safetensors`** (`codecopsd_ref2va_v1_lora`,
  reference-rows LoRA) so Tela's ref-row-only adapter contract stays matched.
- **Basalt** now pins **`v0.12.0`** (`BASALT_VERSION`; ships all three
  configured release archives, ~7% faster Qwen4 decode, side-by-side LoRA /
  control-vector serving, and Hy4.1-flash support).
- **T8 Audio (`comfyui-minimax-h3-audio-T8`)** now pins **`v1.119.0`**
  (`59a6082e72bdf1bebf2a5a8b2d6fb5a44e90462a`): retains the
  `MiniMaxH3AudioConditioningT8` contract and bundles `MiniMaxH3SageLongGuardT8`.
- **Kandinsky Video SR (`kandinskylab/kandinsky-video-sr`)** now pins
  **`0.2.0`** (`7bbb6024f9a06b34d40103fc11df562a96e2c03f`): adds Split KVAE
  (`vae_backend`/`low_vram_conv`), GGUF loader (`Kandinsky6SRGGUFLoader`), and
  Split KVAE tiling / NABLA isolation fixes (`#14`).
- **Tela (`sfumato-ai/tela`)** now pins **`v0.6.2`**
  (`b714e2419016fe2b7475c354fcfda447cc5d67bd`, `TELA_PATCH_ID="upstream-v0.6.2"`):
  upstreamed the RAII ref-grant fix (`DecodedRefs::reserve_and_back`, `#595`),
  unified step-cache window planner, live-VRAM auto VAE decode budget,
  decode-time downscale/VFR, and `cu134` release fallback URLs. Rebuilt and
  verified the portable `sm_120` bundle
  `vendor/tela/tela-v0.6.2-sm120-linux-x86_64.tar.gz` (Ubuntu 22.04 / glibc 2.35
  clean-container verified, SHA-256 `13c5e6c8...a2d56e`) and removed the
  retired `v0.6.1` archive.

### Verification (local + temporary Nebius RTX PRO 6000 VM)

- **Local unit tests:** 25/25 passed across `test_tela_sidecar.py`,
  `test_llm_basalt.py`, and `test_modal_sources.py`, plus
  `h3_requirements.selftest()`.
- **RTX PRO 6000 GPU validation** (`computeinstance-e05yx865bpk4b891ca`,
  deleted after verification):
  - `setup_h3.py` provisioned all upgraded nodes cleanly; ComfyUI loaded all
    2,553 nodes including `MiniMaxH3CrispVAELoader`, `SpectrumApplyMiniMaxH3`,
    `CodecOPSDLoRA` (`lora_scope`), `MiniMaxH3AudioConditioningT8`,
    `MiniMaxH3SageLongGuardT8`, `Kandinsky6SRVAELoader` (`vae_backend`,
    `low_vram_conv`), and `Kandinsky6SRGGUFLoader`.
  - **Basalt `v0.12.0`** downloaded, extracted, and launched cleanly.
  - **Tela `v0.6.2` (`sm_120`)** rendered 512×512 49f T2VA (8-step TurboFusion)
    in **7.7s** (821 KB MP4) and Ref2VA + CodecOPSD V1.0 `:ref` in **11.4s**
    (231 KB MP4).
  - **ComfyUI Spectrum `v0.2.31` + CrispVAE `v0.3.0`** (12-step INT8
    non-dequant + native INT8 ConvRot-256 decode) succeeded in **20.0s**.
  - **ComfyUI CodecOPSD V1.5 + CrispVAE `v0.3.0`** (8-step Ref2VA,
    `codecopsd_minimax_h3_ref2va_v1.5.safetensors`, auto-resolved
    `lora_scope="all"`, 65.1% token drop) succeeded in **48.3s** (0.605s/step
    after init).

## Framework, component and LoRA upgrades — 2026-12-24

Local setup and Modal share the following pins.

- [ComfyUI v0.50.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.50.0)
  at `908b255d84823bcd8449ce149bdd1ef3706a6490` with comfy-kitchen 0.2.45,
  frontend 1.62.3, templates 0.11.145 and embedded docs 0.5.21. Both local
  Realita and Kandinsky Flash patches apply, compile and are idempotent
  against the release files. The existing shared Torch and FP8 stack is unchanged.
- [T8 v1.113.0](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/commit/6e71cd62cdf9f83c4617049ad8140d123de0314b)
  retains the voice-reference conditioning inputs used by our graphs.
- [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)
  ships all three configured archives. The existing Muse Glimmer NVFP4
  profile remains unchanged.

### Models and workflow choices

- All 46 existing LoRA files matched their configured hashes or the December 15
  snapshot. Added 18 missing hashes and 35 missing revisions. All 48 LoRA
  entries including the two additions now have both pins.
- [Temporal V3-A](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x/tree/527521d7964e8741592340f2eac091414b8b1ef3)
  is the default when de-smear is enabled. Existing unprefixed settings use
  V3-A. Select the V2 version of any motion mode to reproduce an older run.
  The [loader](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/commit/6776c5bccf16c1fb359e79e1a67c176c5f707183)
  matched all 385 V3-A tensor names and shapes in a strict meta-device check
  against the checkpoint header. The local memory guards remain in place.
- [WAS Singularity V3 rank 32](https://huggingface.co/WAS/Minimax-h3_Singularity_v3_lora)
  uses the Comfy-Org pruned INT8 ConvRot Ref2VA base and strength 1.0.
  The profile loads both files on demand and rejects non-reference requests.
- [Ideogram 4.6 three-step](https://huggingface.co/lvladikov/Ideogram-4.6-dev-Distill-3steps-eDMD-LADD-LoRA)
  uses the fused ComfyUI file, native scheduler and BasicGuider. The two-step
  DMD2 option stays separate.

### Runtime validation still needed

ForecastCache is opt-in. Compare Off, Accelerator and ForecastCache on the
same GPU using identical inputs, seed and resolution. Use a single window
without refinement or CodecOPSD, warm each mode, then compare three runs
for sampling time, peak VRAM and visible motion artifacts. Test temporal
V3-A against V2 separately. No GPU render or Basalt model load was performed.
Audit metadata is in `.cache/upstream-audit-2026-12-24/`.

## Component and LoRA audit & upgrades — 2026-12-20

Applied all user-approved drop-in upgrades, adaptation-gated upgrades, and new
model/checkpoint integrations from the 2026-12-20 upstream audit. Held core
dependencies (`torch`, `transformers`, `diffusers`, `huggingface-hub`,
`kernels`, `vllm-omni`, `NeMo Speech`, `FlexGEMM`, `mediapipe`) and declined
models remain untouched.

### Implemented upgrades & adaptations

- **ComfyUI** now pins `3345662d7ab15b79fad722a618152b8d3d4dc7a7` (keeping
  `comfy-kitchen==0.2.44` and `comfyui-frontend-package==1.62.3`).
- **SenseNova-Realita ComfyUI patch (`h3_node_patches.py` v3)**: rebased hunk 0
  of `_REALITA_STREAMING_DIFF` on `comfy/ldm/minimax/model.py` for
  `from comfy_kitchen.backends import eager`.
- **Kandinsky ImageSR 2.0 Flash 2B ComfyUI patch (`h3_node_patches.py` v1)**:
  added fail-closed `patch_comfy_kandinsky_imagesr_flash(comfy_dir)` patching
  `comfy/model_detection.py` and `comfy/ldm/kandinsky5/model.py` for per-block
  `flash_layout`, fused `self_attention.qkv`, block-35 `bridge` / `bridge_bias`,
  and 2D `31×31` sliding neighborhood attention (pure PyTorch SDPA fallback with
  optional NATTEN acceleration). Wired into both `setup_h3.py` and
  `modal_h3.py`.
- **`ComfyUI-H3-FaceRefine`** now pins **`v1.1.3`**
  (`9b4a7c13493272b2341d57d28739686a11f891e8`), fixing `H3PerFrameDenoise` hook
  lookup on ComfyUI `>=0.48.0`.
- **Basalt** now pins **`v0.10.0`** (`BASALT_VERSION`; runtime dependencies
  unchanged).
- **`comfyui-minimax-h3-audio-T8`** now pins **`v1.111.1`**
  (`e119f3f8ced7dc80835c47b844c1eee402cfc231`).
- **`ComfyUI-KJNodes`** now pins `01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db`
  (rectangular conv kernel fix).
- **AmphionLive** now pins **`v1.0.2`**
  (`76706046757eef33ee32bc1a927832de6f31423c`).
- **SGLang-Omni** now pins **`v0.3.0`**
  (`178efb5ce091213cf11bd41a21aa1daebbe8876d`, including `#5119`).
- **`comfyui_controlnet_aux`** now pins
  `31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c`, paired with explicit
  `onnxruntime-gpu>=1.20,<2` installation on Linux/Windows x86_64 in both
  `setup_h3.py` and `modal_h3.py` so upstream's new import-time CPU
  `onnxruntime` installer fallback never triggers.
- **Vendored `custom_nodes/H3TemporalUpscaler`** ported upstream improvements
  from `HyRo34/Minimax-H3-Temporal-Latent-Upscaler` through
  `115f43b05de0a23580181635d12a282ad0f52548` (`TaoMateSpatialLatentUpscaler`,
  `_step_motion_scores` hard-cut filter, `max_avg_dilation` budget trimming,
  `auto_adaptive_4x_bursts`, `spatial_scale` max `4.0`, optional `ref_image_3` +
  HD Ref2V re-encoding, `taomate_2step` / `openregen_ic_*` schedule presets, and
  Sol-H3-VAE 1080p/2K OOM guard) while preserving all local extensions/guards.

### New checkpoints & models

- **MiniMax-H3 Singularity V3** (`singularity_v3_fl2va` /
  `singularity_v3_ref2va`, profile **Singularity V3**):
  `DataifyResearch/Minimax-h3_Singularity_V3` @
  `84f681f33ae00fe194b508392da926555b502e95`,
  `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` (SHA-256 pinned).
- **Kandinsky ImageSR 2.0 quantized & Flash 2B** (native ComfyUI, zero extra
  venv): added `kandinsky_imagesr_int8` (new default 4B INT8 ConvRot),
  `kandinsky_imagesr_w4a8`, `kandinsky_imagesr_flash_bf16`,
  `kandinsky_imagesr_flash_int8`, and `kandinsky_imagesr_flash_w4a8` with full
  model selection in Media Enhance and Flash 2x/4x shortcuts in H3 input
  image upscaling.
- **Basalt `Muse-Glimmer-1.5-30B-NVFP4`** (`basalt_muse_glimmer_15_30b`):
  `jesdga/Muse-Glimmer-1.5-Basalt` @
  `cc9927ff66a17699b784c3840ca2537e61a841d3`,
  `Muse-Glimmer-1.5-30B-NVFP4.basalt` (~19.3 GB, SHA-256 pinned, 16 GiB VRAM
  headroom default).

## Component and LoRA audit & upgrades — 2026-12-15

Checked 42 pinned Git sources, 31 PyPI packages, and 46 configured LoRAs across
60+ Hugging Face repositories. Twenty-seven Git pins already matched upstream
HEAD (including T8 Audio `v1.110.0`, PlagueKind SLA `v1.7.4`, KJNodes,
LTXVideo, ControlNet Aux, and all three Spectrum packs). All 46 configured LoRA
files resolve at upstream HEAD with zero SHA-256 mismatches. Evidence is in
`.cache/upstream-audit-2026-12-15/`.

### Implemented upgrades & adaptations

- **ComfyUI** now pins `d165b10a4d38dd71a2e3202429fe8ce187b2cfb5` (master
  immediately after **`v0.49.0`**), paired with **`comfy-kitchen==0.2.44`**,
  **`comfyui-frontend-package==1.61.21`**, workflow templates `0.11.136`, and
  embedded docs `0.5.20`. Fixes the comfy-kitchen attention crash on ACE Music
  V1 Flash (`#18428`), fixes SAM 3 face detection and SAM 3.1 pixel range /
  position grid / object pointers (`#18394`, `#18453`), adds Seamless Tiling
  nodes (`#18431`), and optimizes quantized weight dequantization & resident
  GEMM (`#18415`, `#17861`).
- **SenseNova-Realita ComfyUI patch (`h3_node_patches.py` v2)**: rebased hunk 0
  of `_REALITA_STREAMING_DIFF` on `comfy/ldm/minimax/model.py` for `#18431`'s
  `import comfy.ldm.modules.torus` line; verified all 8 hunks apply and compile
  cleanly against `d165b10a4d`.
- **AmphionLive** now pins `8dfe8651954768a0d3f9b5d7463e95be090956a9`
  (**`v1.0.0`** + main): adds chunked duplex window attention, interruptible
  queued replies with clean short endings (`#163`), restored 9B delegate schema
  & steer routing (`#165`), continuous speech across tool calls (`#166`), and
  optional Qwen ASR delegation (`#168`). Requirements, constraints, and all
  used `batched_server.py` CLI flags are unchanged.
- **Ideogram 4.6 Dev 2-step DMD2 LoRA**: added `ideogram46_dmd2_2step_lora`
  (`siraxe/FUSION_ideogram_4.6` @ `5d7278e833`,
  `Ideogram46_dev_DMD2_2steps_comfy.safetensors`, SHA-256 verified; ComfyUI
  fused-QKV conversion of `linoyts/Ideogram-4.6-dev-DMD2-2steps`) as an opt-in
  **Turbo 2-step (DMD2 LoRA)** toggle in Ideogram 4.6 Dev (`LoraLoaderModelOnly`,
  strength 1.0, auto-switching steps 12 ↔ 2).

### Held / Watch items

- **SGLang-Omni** (+7 commits past our Dec 14 pin `9563428e`): 1 CUDA-relevant
  commit (`#5119`, host token-ID staging in Drama 3 synchronous
  `collect_frames`); optional micro-bump on next rebuild.
- **vLLM-Omni** (+252 commits, still tagged `v0.34.0`) & **`vllm`** (`0.35.0`):
  landed Fish Audio Realtime1-Mini full-duplex support (`#12270`), held pending
  the `v0.35.0` release tag.
- **Basalt** (`v0.7.3` remains latest release): `jesdga/Qwen4-35B-A3B-Basalt`
  now also offers `Qwen4-35B-A3B-MXFP8.basalt` (61.9 GB) for 96 GB+ GPUs.
- **`baidu/Unlimited-SVG`** updated `model-00001-of-000001.safetensors` on
  2026-12-14 (`b75458ab` → `cc45db73`); evaluate before bumping the pinned
  revision.
- **LoRA watch list:** `CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs`
  added a scene-splitting long-video workflow JSON (weights unchanged);
  `linoyts/Qwen-Image-2.1-DMD2-1step` / `2steps`,
  `ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`, Kijai **pi-H3 1.5**, Kijai compact
  **Pika H3 Flex**, ModelsLab **Turbo V4 RL Stage 6**, and LightX2V Turbo
  Fusion `lite_r32`.

Re-run local setup (or rebuild/redeploy Modal) to pick up ComfyUI `d165b10a`,
`comfy-kitchen==0.2.44`, `comfyui-frontend-package==1.61.21`, and AmphionLive
`v1.0.0+`. GPU inference, SAM 3.1 segmentation deltas, AmphionLive interrupt
handling, and Ideogram 4.6 2-step DMD2 quality remain unverified on GPU.

## Component and LoRA audit & upgrades — 2026-12-12

Checked 40 pinned Git sources, 21 PyPI packages, and 45 configured LoRAs across
37 Hugging Face repositories. Twenty-seven Git pins already matched upstream
HEAD (including ComfyUI `35415aed`, T8 Audio `v1.110.0`, KJNodes, LTXVideo, and
all three Spectrum packs). All 45 configured LoRA files resolve at upstream HEAD
with matching SHA-256 checksums. Evidence is in
`.cache/upstream-audit-2026-12-12/`.

### Implemented upgrades & adaptations

- **CodecOPSD** now pins `c714689fb1eebf7ebde8302409fc18796b65e312` (`fix: keep
  ComfyUI layout cache`). Moves `_layouts` caching out of the conditioning dict
  into an LRU cache in `comfyui/patch.py` so encode outputs are not mutated
  during sampling. No graph changes needed.
- **PlagueKind SLA (`ComfyUI-PlagueKind-Nodes`)** now pins **v1.7.4**
  (`6f143cb7b87cb3e93f4c6006134272cdbbdd5c4a`). Adds compiled **Spark-Attn**
  (`engine="spark"`, paired with our pinned `comfy-kitchen==0.2.43`), 4096-token
  streaming QKV chunking on H3 to avoid long-video OOMs, `Heavy / Light / Off`
  reference protection, and aimdo/staged-weight crash fixes. Added the opt-in
  **`Spark`** SLA preset (`engine="spark"`, `tail_correction=True`) alongside
  `Fast`, `Balanced`, and `Quality` (which preserve `engine="triton"`).
- **Basalt** now pins **`v0.7.3`** (`BASALT_VERSION`), a Qwen4-35B-A3B patch
  release adding page-locked parked conversations in RAM, tensor-core attention
  for resident/streamed NVFP4 K/V, and short-prompt decode batching while
  keeping `.basalt` v2 and config v2 compatibility.
- **CQdesign LTX-2.5 Video Enhancer (Rank 128)**: added
  `ltx25_cq_video_enhancer_rank128`
  (`ltx2.5-CQ-enhancer-lora-for-videos-rank128.safetensors`, SHA-256 verified)
  as a selectable lazy LTX-2.5 restoration option alongside V2, and recorded
  SHA-256 checksums for the existing V2 video and rank-128 image enhancers.

### Held / Watch items

- **SGLang-Omni** (+458 commits) added SM120 Blackwell fused Triton sampling and
  tower kernels for Drama 3 (`#5079`), but remains held pending adaptation of our
  3-worker CUDA checkpoint/sleep topology.
- **vLLM-Omni** (+192) & **`vllm`** (`0.35.0`), **AmphionLive** (+4), **FlexGEMM**
  (+5, lacks our Triton 3.6+ `0xffffffff` sentinel patch), **NeMo Speech**
  (+191, `v3.0.0`), and **Cohere Transformers** (+102, `v5.27.1`) remain held.
- **LoRA candidates to evaluate separately:** Kijai **pi-H3 1.5** (2-step &
  4-step FL2VA, requires `ComfyUI-piFlow`), Kijai compact **Pika H3 Flex**
  (~530 MB), ModelsLab **Turbo V4 RL Stage 6**, and LightX2V Turbo Fusion
  `lite_r32`.

Re-run local setup (or rebuild/redeploy Modal) to pick up the updated CodecOPSD,
PlagueKind SLA v1.7.4, and Basalt v0.7.3 pins. GPU inference and quality for the
new Spark SLA preset and CQdesign rank-128 video LoRA remain unverified.

## MiniMax H3 fused Turbo checkpoints — 2026-11-23

**Test Spectrallic's fused DMAD and LightX2V builds first.** They keep the
stock FL2VA or Ref2VA tensor layout and bake one known distillation
adapter into the corresponding base. Hugging Face range reads confirmed
all 932 tensor names, shapes and dtypes match the appropriate Comfy-Org
INT8 ConvRot base for the sampled DMAD FL2VA 4-step, DMAD Ref2VA 8-step,
LightX2V FL2VA 4-step and LightX2V Ref2VA 4-step files. The headers also
identify the merged adapter and strength. These are loader-layout
checks. Generation, peak memory and render quality still need GPU runs.

| Checkpoint | Steps and size | Integration notes |
| --- | --- | --- |
| **Spectrallic DMAD INT8 ConvRot** | FL2VA and Ref2VA, **4 or 8**, **20.97 GB each** | Separate full-critic students for four and eight steps, merged at strength 1. Keep the matching DMAD recipe and video/audio shifts 12/2. The four-step FL2VA build is the cleanest comparison with our existing separate-adapter path. [Weights and recipes](https://huggingface.co/Spectrallic/MiniMax-H3-DMAD-int8-convrot) |
| **Spectrallic LightX2V INT8 ConvRot** | FL2VA and Ref2VA, **4 or 8**, **20.97 GB each** | The four-step files bake FL2VA v1.3 and Ref2VA v1.0. The eight-step files bake v1.1, while our catalog uses v1.2. The publisher lists 6/3 shifts for its builds. Our current Ref2VA policy uses 12/3, so validate the fused Ref2VA recipe independently. [Weights and recipes](https://huggingface.co/Spectrallic/MiniMax-H3-LightX2V-int8-convrot) |
| **OliviaRossi Hybrid DMAD + PDMD** | **6–8** recommended, **4** for preview. **15.90 GB W6A8**, **20.29 GB INT8** | One FL2VA/Ref2VA hybrid with DMAD 0.85 and PDMD 0.333 baked in. Start at eight steps, Euler/simple, CFG 1 and shifts 12/3. Best candidate if sharing one file across modes matters. [Model card](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) |
| **PRISM DMAD + PDMD** | **8**, **15.90 GB W6A8**, **20.28 GB INT8** | Singularity × 10Eros derivative. The author recommends Euler/Beta57 and 12/3 for this file. The same repo also ships Pika Flex merges. Sulphur3 × 10Eros is a separate DMAD/PDMD merge with a 21.06 GB INT8 file and a nine-step example. [PRISM](https://huggingface.co/OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM) · [Sulphur3 merge](https://huggingface.co/OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-Merge) |
| **MATLOWAI RefDelta + LightX2V + Mystic** | **4** recommended, **20.98 GB INT8** | The checkpoint bakes in Ref2VA behavior, LightX2V's eight-step weights and Mystic. Use the author's four-step res_multistep/simple recipe with 12/3. A style and motion candidate. [Weights and workflows](https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot) |
| **Kijai TurboH3 I2VA INT8 ConvRot** | **5** in the upstream I2VA recipe, **20.97 GB** | Full distilled I2VA transformer. Its tensor header matches stock FL2VA INT8. The upstream schedule is five steps at 12/3. Validate the converted checkpoint on that schedule and with first-frame conditioning. [Kijai conversion](https://huggingface.co/Kijai/MiniMax-H3_comfy/blob/main/diffusion_models/minimax_h3_fl2va_turboh3_i2va_pruned_int8_convrot.safetensors) · [Upstream recipe](https://huggingface.co/TurboDiffusion/TurboH3-FL2VA-I2VA) |
| **Wuli Turbo INT8 and F2 hybrid** | **8**, **21.39 GB** plain FL2VA or **25.01 GB** F2 | Wuli's full eight-step distill has a baked timestep table. The F2 community merge adds late Ref2VA blocks and FlashGen. Use the documented Euler/simple, CFG 1, 12/3 schedule. [ComfyUI ports and configs](https://huggingface.co/sandpies/Wuli-MiniMax-H3-Turbo-ComfyUI) |
| **QuantFunc INT4, ChrisColeTech GGUF, rotated NVFP4** | QuantFunc **4 FL2VA / 8 Ref2VA**, **12.37 GB**. ChrisColeTech **8**, **11.39 GB Q4_K_M**. Rotated FL2VA **4**, about **12.5 GB**. | Compact fused alternatives with distinct loader paths. The ChrisColeTech release also provides a **20.96 GB** FL2VA FP8 safetensors file. [QuantFunc](https://huggingface.co/QuantFunc/Minimax-H3-Quantfunc-4bit) · [ChrisColeTech](https://huggingface.co/ChrisColeTech/minimax-h3-turbo-GGUF) · [Rotated NVFP4](https://huggingface.co/pottokao/MiniMax-H3-FL2VA-turbo-4step-v1.2-768p-NVFP4-rotated-T1) |

The two ibyteohdear fused builds are sharded Diffusers transformers at
about 40.23 GB each. The published 2/4-step pi-H3 DWD files from
DeepBeepMeep are 1.74 GB INT8 or 3.35 GB BF16 DWD components that pair with
an H3 transformer. SMD 4/8-step ComfyUI packages also use a separate
adapter and base. [ibyteohdear DMD](https://huggingface.co/ibyteohdear/MiniMax-H3-Pruned-DMD-FL2VA-Turbo-Fused) ·
[pi-H3 weights and workflow](https://github.com/Lakonik/ComfyUI-piFlow/blob/main/docs/piH3.md) ·
[SMD releases](https://huggingface.co/collections/zjwfufu/smd)

For an app integration, let the selected fused checkpoint activate its
sampler, shifts and step count independently of the LoRA loader. The
current graph treats an empty Turbo LoRA filename as standard sampling.
Benchmark the fused DMAD checkpoint against the equivalent base and
adapter with the same prompts, seeds, clip lengths and attention settings.
Compare cold load, sampling time, peak VRAM, speech sync and motion.
Source metadata and headers are in `.cache/h3-fused-audit-2026-11-23/`.

## MiniMax H3 video base checkpoint audit — 2026-11-23

MiniMax still publishes the same BF16 FL2VA and Ref2VA bases. Its latest
repository update fixes the download instructions. The catalog's five H3
profiles all resolve, including both aliases for each Singularity version.
Keep Singularity v1.3 as the default and use the existing Original BF16
profile as the quality reference.
[MiniMax release history](https://huggingface.co/MiniMaxAI/MiniMax-H3/commits/main)

| What to evaluate | Candidate | Fit for this repo |
| --- | --- | --- |
| Quality on the current workflows | **Singularity V2 pruned INT8**, 20.97 GB | Already selectable and the same size as v1.3. The author reports broader action coverage, better prompt adherence and a reference-audio conditioning fix. Compare both versions with matching prompts, seeds and sampler settings on action and multimodal reference clips. [Model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity) |
| Smaller checkpoint for the existing FL2VA and Ref2VA graphs | **Comfy-Org pruned W6A8**, 15.98 GB each | The pinned Core registers W6A8. These files are 24% smaller than the equivalent Comfy-Org INT8 ConvRot bases. Test against those INT8 bases first to isolate quantization effects, including with the LoRA and offload paths the app uses. A third-party Singularity V2 W6A8 is also 15.98 GB and has more limited published validation. [Comfy weights](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models) · [Pinned loader](https://github.com/Comfy-Org/ComfyUI/blob/v0.46.0/comfy/quant_ops.py) · [V2 conversion](https://huggingface.co/boricuapab/Minimax-h3_Singularity_ref2va_v2_pruned_w6a8) |
| Faster text and keyframe generation | **HyperFlow H3 Flash FL2VA INT8**, 16.01 GB | The 14B distill uses a dedicated loader and two-time schedule. Start with the publisher's six-step INT8 workflow. Its Ref2VA ComfyUI templates take image references, while the Python pipeline also accepts video and audio. [Weights and task matrix](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) · [ComfyUI nodes](https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash) |
| Faster multimodal Ref2VA | **FastH3 Omni INT8 ConvRot**, 22.21 GB, or **NVFP4 QAD**, 13.77 GB | The native ComfyUI recipe uses eight steps, CFG 1 and video/audio shifts 12/3. It accepts image, video and audio references. The published companion encoder and VAE hashes match the equivalent Comfy-Org files. Qualify it as a Ref2VA preset with its own sampling settings. Native NVFP4 acceleration targets Blackwell. [INT8 release](https://huggingface.co/FastVideo/FastH3-Omni-Comfy) · [QAD release](https://huggingface.co/FastVideo/FastH3-Omni-NVFP4-QAD-Comfy) |

For an existing Blackwell FL2VA speed profile, the 12.7 GB calibrated
NVFP4 experiment has lower author-measured one-step error than the 12.5 GB
lilcheaty file. The normal ComfyUI weight-LoRA merge requantizes and loses
that calibration, so evaluate it on a workflow that preserves the scales.
Intel's MXFP8 FL2VA files target XPU and Blackwell and weigh 21.56 GB,
compared with 20.97 GB for Comfy-Org INT8 ConvRot.
[Calibrated NVFP4 measurements](https://huggingface.co/nynxz/MiniMax-H3-Experiments) ·
[Intel model card](https://huggingface.co/intel-ai/MiniMax-H3-MXFP-Comfy)

File sizes describe transformer downloads. The text encoder, VAEs and
runtime allocations also affect peak VRAM. This audit used source and
metadata checks without downloading weights or running GPU inference.
Evidence is in `.cache/h3-base-audit-2026-11-23/`.

## Component and LoRA audit — 2026-11-23

Compared 23 pinned Git sources, 25 PyPI packages and 42 Hugging Face
repositories from the catalog and candidate scan. All 38 configured LoRAs
are listed, including five files at exact revisions. All 19 configured
SHA-256 values match Hugging Face metadata, and the other 19 file hashes
match the November 20 snapshot. The separate prompt-rewriter adapter is
still listed. Metadata and comparisons are in
`.cache/upstream-audit-2026-11-23/`.

### Components

- **Keep ComfyUI v0.46.0.** It remains the latest tagged release. Main is
  36 commits ahead and adds H3 model merging, intermediate-device
  accumulation for context windows, and Kitchen 0.2.42. Our graphs do not
  call the model merge or context-window nodes. Verify A → B → A model
  switching with distinct H3 schedules and stage offload on the current tag.
  [Release](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.46.0) ·
  [Comparison](https://github.com/Comfy-Org/ComfyUI/compare/v0.46.0...5ea159fa614bca9fb38a25a099189d6d0b4f3597)
- **Qualify T8 Audio v1.106.3 first.** The tag remains current and adds
  Core FinalLayer grid compatibility. Confirm node registration and run
  an FL2VA voice-reference generation on v0.46.0 with the existing
  `MiniMaxH3AudioConditioningT8` graph before updating the pin.
  [T8 release](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.106.3)
- **Adapt Drama 3 worker detection before moving SGLang-Omni.** Omni is
  148 commits ahead of the deployed pin. Our checkpoint path expects
  three CUDA workers and the upstream single-GPU default can colocate the
  vocoder with the engine. Verify sleep/wake and output after aligning that
  expectation with the launched topology. NeMo Speech is 71 commits ahead
  of its pin, including a cache-aware streaming fix that should be checked
  against the dubbing transcription path. OpenMOSS Transcribe-Diarize is
  three commits ahead with README changes only.
  [Omni comparison](https://github.com/sgl-project/sglang-omni/compare/e560005fc7e2f3d7152651fe81704377962118dd...c15bfc80bf873fb339dfc576658d060412653cb5) ·
  [NeMo comparison](https://github.com/NVIDIA-NeMo/Speech/compare/a837f4e588ca778f46e586a8ad1acf5dc9a244a7...c02239ab43822ea837b21fb5c0c29e45fbd063fd) ·
  [OpenMOSS comparison](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/compare/61bc29cd4120be7b5d3b761b64cd5dff57263642...79c675f0670cc2f824bcbcdd98263704f40f1f7e)
- **Keep paired dependencies.** The four PyPI movements were frontend
  1.59.13, Kitchen 0.2.42, Transformers 5.24.0, and OpenAI 3.57.0.
  Frontend and Kitchen follow the selected Core revision. The
  Transformers and OpenAI updates do not justify a standalone bump.
  [Frontend](https://pypi.org/project/comfyui-frontend-package/#history) ·
  [Kitchen](https://pypi.org/project/comfy-kitchen/#history) ·
  [Transformers](https://pypi.org/project/transformers/#history) ·
  [OpenAI](https://pypi.org/project/openai/#history)

### LoRAs

- **pi-H3 is the strongest new FL2VA candidate.** Kijai published two
  rank-64 conversions at about 582 MB each. Start with the four-step
  workflow using pi-Flow scheduling and standard video VAE decoding.
  Compare it with LightX2V on matched prompts and seeds at 768p, including
  first/last-frame fidelity, motion, speech sync, and end-to-end latency.
  The official DWD variants add a decoder head and can skip the video
  VAE decode. Keyframe encoding and audio VAE decoding still apply.
  Qualify DWD after the four-step comparison.
  [Kijai conversions](https://huggingface.co/Kijai/MiniMax-H3_comfy/tree/main/loras/pi-H3) ·
  [Official workflow and scheduler](https://github.com/Lakonik/ComfyUI-piFlow/blob/main/docs/piH3.md)
- **Compact LightX2V v1.2 remains the lower-effort FL2VA option.** Its
  336 MB conversion is about 84% smaller than the configured 2.12 GB
  adapter. Use the existing eight-step profile and compare matched
  outputs before offering it as an option.
  [Weight upload](https://huggingface.co/Kijai/MiniMax-H3_comfy/commit/c64ac4de8c5101af8a1b2057038d13fc1e72f950)
- **ModelsLab added two Ref2VA experiments.** Stage 5 is labeled an RLHF
  evaluation candidate. A separate 1.18 GB DWD head targets the
  Ref2VA + V4 + RL stack. Use the documented Stage 3 adapter as the
  quality baseline and compare both LoRAs on a shared eight-forward
  schedule before assigning any benefit to Stage 5.
  [Stage 5 upload](https://huggingface.co/ModelsLab/MiniMax-H3-Turbo-RL/commit/fead0019c) ·
  [DWD upload](https://huggingface.co/ModelsLab/MiniMax-H3-Turbo-RL/commit/2e90452fcbbea0a541593d7b5f51b2813d95f07e)
- **Pruna is a naming cleanup.** Both repository IDs resolve at
  `44a0fb73`. The newly named `p-image-oss_lora_bf16.safetensors`
  has the same SHA-256 as the configured filename.
  [Pruna inventory](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/tree/main/loras)

All 25 focused upstream compatibility, LightX2V loader and FL2VA voice
tests passed on the current checkout. Candidate GPU compatibility,
performance and output quality remain unverified.

## ComfyUI v0.46.0 pin updated — 2026-11-20

Local, Colab and Modal provisioning now share the v0.46.0 pin (`a277b5bf`)
and frontend 1.59.6. The tagged requirements install workflow templates
0.11.111 and embedded docs 0.5.17. The release fixes Dynamic VRAM restoring a
different model's sampling schedule. An H3 A → B → A model-switch run with
distinct schedules and stage offload still needs GPU verification.
[Release](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.46.0) ·
[Tagged requirements](https://github.com/Comfy-Org/ComfyUI/blob/v0.46.0/requirements.txt)

## Component and LoRA audit — 2026-11-20

Rechecked 19 pinned Git sources, 25 PyPI packages and 34 Hugging Face
repositories, including every repository in the November 18 LoRA audit.
Eleven Git pins match their upstream heads. All 38 configured LoRA files are
listed, including all five files at their exact pinned revisions. Hugging Face
metadata matches all 19 configured SHA-256 values, and the other 19 catalog
entries have no configured checksum. The separate prompt-rewriter adapter is
still listed. Metadata and source comparisons are in
`.cache/upstream-audit-2026-11-20/`.

### Components

- **ComfyUI v0.46.0 is the first upgrade to qualify.** The repo pins v0.45.0.
  The new tag (`a277b5bf`) includes the Dynamic VRAM sampling-schedule fix
  tracked in the last audit and pins frontend 1.59.6 and workflow templates
  0.11.111. Kitchen 0.2.41 and aimdo 0.6.0 carry over. Test an H3 model switch
  A → B → A with distinct schedules and stage offload enabled. The H3 model
  merge node landed on main after the tag.
  [Release](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.46.0) ·
  [Tagged requirements](https://github.com/Comfy-Org/ComfyUI/blob/v0.46.0/requirements.txt) ·
  [Model merge commit](https://github.com/Comfy-Org/ComfyUI/commit/a286ac2f)
- **T8 Audio v1.106.3 remains the next compatibility check.** Its head is
  unchanged since November 18. Exercise `MiniMaxH3AudioConditioningT8` with an
  FL2VA voice reference on the tagged Core. **KJNodes** added prompt weighting
  for H3 video editing and first/last-frame conditioning. H3 graphs would need
  to adopt the new node to use those features.
  [T8 release](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.106.3) ·
  [KJNodes changes](https://github.com/kijai/ComfyUI-KJNodes/compare/4d6f027c23991aef33698a5c8c57452111df4cdb...aa2b5ea5e7f61b51f5d26d726f23c1d74e951016)
- **SGLang-Omni and NeMo Speech moved.** Omni is 73 commits ahead of our pin.
  The newer changes include a Nemotron encoder CUDA-stream fix. A Drama 3
  bump still needs the worker-topology and sleep/wake checks from November 18.
  NeMo Speech is 65 commits ahead, with RNNT streaming and multi-utterance
  fixes. Their impact on our Nemotron transcription path remains unverified.
  [Omni changes since November 18](https://github.com/sgl-project/sglang-omni/compare/d5ed77a61465e6effec12474f6958c4521779a0c...7d44a50e5d542dae0a27ebc6d8b0e110ebcd592e) ·
  [NeMo Speech comparison](https://github.com/NVIDIA-NeMo/Speech/compare/a837f4e588ca778f46e586a8ad1acf5dc9a244a7...16c8a9e6)
- **PyPI changes.** Frontend moved from 1.59.4 to 1.59.8 and OpenAI from
  3.55.0 to 3.56.0. The frontend should follow the chosen Core tag. The other
  23 checked package versions stayed at their November 18 values.
  [Frontend releases](https://pypi.org/project/comfyui-frontend-package/#history) ·
  [OpenAI releases](https://pypi.org/project/openai/#history)

### LoRAs

- **Configured weights are unchanged from November 18.** Pruna renamed its
  H3 Image repository to `P-Image-OSS-Comfy` and renamed its example workflows.
  The old repository ID still resolves at the catalog's pinned revision, and
  the 1.956 GB LoRA has the same SHA-256.
  [Pruna history](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/commits/main)
- **ReDiverse is a candidate for four-step FL2VA.** The 433 MB ComfyUI
  conversion stacks on LightX2V FL2V 4-step v1.0 at strength 1 for the first
  LCM step. The supplied workflow then runs the remaining three steps with
  the Turbo adapter alone. The split schedule needs graph work. Compare
  across seeds for diversity and across matched seeds for prompt adherence
  and audio sync. [Conversion and workflow](https://huggingface.co/kabachuha/ReDiverse-MiniMax-H3-Comfy)
- **ModelsLab Turbo V4 + RL is a separate Ref2VA candidate.** Its 1.40 GB
  BF16 file includes Larry Turbo V4. The author recommends a 10-evaluation
  Heun-tail schedule and also documents eight-forward Euler. The published
  comparison changes the sampler and the weights together. Start with the
  same eight-forward schedule on both weights to isolate the adapter effect.
  [Model card](https://huggingface.co/ModelsLab/MiniMax-H3-Turbo-RL)
- **MOSS Tile Control V1 is a restoration candidate.** The 103 MB release
  uses the MOSS-LLLite loader and apply nodes with MOSS-Image-SFT. The older
  beta2 is the LoRA variant and uses MOSS-Image-Base with the native
  color/depth conditioning node.
  [Weights and workflows](https://huggingface.co/Xabsurd/MOSS-Image-Tile-Control)

This audit used source and metadata checks. Runtime pins and defaults were
left as configured. GPU compatibility, inference speed and output quality
for the candidates remain unverified.

## Component and LoRA audit — 2026-11-18

Checked 19 pinned Git sources, 25 PyPI packages and the 27 LoRA repositories
from the November 15 audit. Eleven source pins match their upstream heads.
All 38 configured LoRA entries are available, and all 19 configured SHA-256
values match Hugging Face metadata. The other 19 entries have no checksum in
the catalog. Comfy-Org MiniMax-H3 changed its Pika workflow links, and LightX2V
updated its README. Their weight inventories and published hashes are unchanged.
The separate prompt-rewriter adapter is also available. The metadata and exact
source comparisons are in `.cache/upstream-audit-2026-11-18/`.

### Components

- **Qualify T8 Audio v1.106.3 first.** It adds Core 0.45 FinalLayer grid support
  and preserves the legacy shift arguments when a consumer supports both.
  The `MiniMaxH3AudioConditioningT8` class used by FL2VA voice references has an
  identical Python AST at our pin and v1.106.3. The update adds extension
  registration and runtime code across 271 changed files. Check that ComfyUI
  registers the node and accepts the existing graph, then run a voice-reference
  generation with the current Core and accelerator combination before pinning.
  [Release notes](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/be3a3e9219feb63848b3415f1dd1d1571b812203/docs/RELEASE_1.106.3.md)
- **Adapt Drama 3 before moving SGLang-Omni.** The new default runs the vocoder
  inside the engine process for single-GPU serving. Our CUDA checkpoint code
  expects three worker processes, so the default topology would fail that sleep
  check. Make the worker expectation match the launched topology and exercise
  sleep and wake with both GPU profiles. Our `window_cuda_graphs=false` override
  also disables the new short, complete-WAV vocoder graphs. Measure those graphs'
  memory and latency before enabling them. The current head is 47 commits ahead
  and also includes decode and prefill CUDA-graph improvements.
  [Vocoder changes](https://github.com/sgl-project/sglang-omni/pull/3646) · [Engine changes](https://github.com/sgl-project/sglang-omni/pull/3648)
- **Take ComfyUI's next tagged release through a model-switch check.** v0.45.0
  remains the latest tagged release. Main fixes sampling schedules leaking
  between model variants after Dynamic VRAM restores buffers. That path is
  relevant to H3 stage offload. Test A → B → A with different H3 sampler
  schedules and keep the frontend paired with the selected Core revision.
  [Release](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.45.0) · [Dynamic VRAM fix](https://github.com/Comfy-Org/ComfyUI/pull/16491)
- **KJNodes is a preview feature candidate.** Its new TinyVAE loader supports the
  H3 Image decoder's early exits through `ModelPreviewOverride`. It is relevant
  if we add live H3 Image previews. LTXVideo and all three Spectrum pins already
  match upstream. No additional package change emerged from the PyPI check.
  [KJNodes change](https://github.com/kijai/ComfyUI-KJNodes/commit/ff6bdf6c)

### LoRA candidates

- **Try Kijai's compact LightX2V FL2V 8-step v1.2 first for download savings.**
  The new rank-24 BF16 conversion is 336 MB versus 2.12 GB for the configured
  official file. Compare matched seeds at 768p on the FL2VA profiles we ship.
  Check motion and audio sync before exposing it as an optional FL2VA choice.
  The size difference establishes a download saving. Inference speed and output
  quality still need measurement. [Weight upload](https://huggingface.co/Kijai/MiniMax-H3_comfy/commit/c64ac4de8c5101af8a1b2057038d13fc1e72f950)
- **Keep DMAD eight-step and Regenerate IC as separate evaluation candidates.**
  DMAD eight-step uses LCM/simple, CFG 1, strength 1 and video/audio shifts
  12/2. The rank-21 Regenerate IC conversion needs the draft-video Ref2VA
  conditioning path and its HyperFlow and LMS stack. TaoMate-HD likewise has
  its own progressive-resolution sampling path and is lower priority.
  [DMAD](https://huggingface.co/ZhengmingYu/DMAD) · [Regenerate IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) · [TaoMate-HD](https://huggingface.co/TaoLiveAIGC/TaoMate-HD-preview)

The 113 focused FL2VA voice, Drama 3 serving and component tests passed against
the current checkout. The candidate assessment uses metadata and source review.
GPU output quality, performance and CUDA checkpoint behavior on the candidate
versions remain unverified.

## ComfyUI, LTXVideo and SGLang-Omni upgrades implemented — 2026-11-15

- **ComfyUI** now pins the **v0.45.0** release (`989d93d0`): the previous pin
  plus workflow templates 0.11.105. Frontend 1.58.5 and Kitchen 0.2.41 stay paired.
- **LTXVideo** pins `ced6bad9`. The SDR→HDR graph follows upstream's own example,
  using only core nodes: `ImageColorSpace` sRGB → HDR ACEScct on ingest,
  `VAEComputeDtype(fp32)`, then ACEScct → linear ACEScg → HDR (Rec.2020 HLG),
  `CreateVideo(color_space=HDR, bit_depth=10)` and `SaveVideo` (H.264 MP4).
  `LTXVSDRToHDRWorkingSpace`, `LTXVVAEForceFloat32`, `LTXVHDRDecodePostprocess`
  and `LTXVSaveHLG` are gone. The output was HEVC 10-bit HLG and is now
  H.264 High 10 HLG. Core's HLG conversion uses a 1000-nit reference display.
  The new AlphaGen example is installed as a template only, because it needs the dev
  transformer and the alpha-gen IC-LoRA, which we don't provision. Every other
  LTX node we use still exists, and `iclora.py`/`tiled_fusion_sampler.py` are unchanged.
- **SGLang-Omni** pins main `e560005f` (no release after v0.2.0). It includes
  Drama 3 kernel fusion and chunk decode (#3630), CUDA-graph reference encodes
  (#3647) and tensor parallelism (#3717), on SGLang 0.5.23 and FlashInfer
  0.7.2. Python 3.12, Torch 2.14.1 and the protobuf override are unchanged.
  Upstream now defaults the vocoder to incremental stream decoding, which holds
  about 6.4 GiB of stream state and does not fit our 0.08 codec share. We now
  pass `--vocoder.factory.stream_decode overlap`, which keeps v0.2.0's
  complete-WAV path. Reference sampling stays off. Reference audio is now
  padded to its graph length (to a multiple of 1.02 s, up to 20 s), which
  changes 4.6% of BF16 reference code elements. Upstream reports Seed-TTS WER
  as unchanged or slightly better.

Re-run local setup (the changed SGLang fingerprint reinstalls the Drama venv),
or rebuild/redeploy Modal. GPU inference, HDR output colour/levels, and Drama 3
memory, speed, sleep/checkpoint and listening quality remain unverified.

## Component and LoRA audit — 2026-11-15

Refreshed the 19 pinned Git sources, 25 PyPI packages and 27 LoRA source
repositories against the November 12 snapshot. All **38 configured LoRA files
exist** and every configured SHA-256 matches. The only LoRA repository change
is LightX2V's 8-step v1.2 768p upload, which the project already configures
with a matching checksum. Evidence is in `.cache/upstream-audit-2026-11-15/`.
Source review only; no runtime pins, weights or deployments changed.

| Priority | Finding | Recommendation |
| --- | --- | --- |
| **Adapt now: LTXVideo HDR graph** | Head `ced6bad9` adds `node_replacements.py` mapping `LTXVSDRToHDRWorkingSpace` → core `ImageColorSpace` (sRGB → HDR ACEScct) and `LTXVVAEForceFloat32` → `VAEComputeDtype(fp32)`. Upstream's SDR→HDR example now decodes, converts ACEScct → linear ACEScg → HDR with two `ImageColorSpace` nodes, then `CreateVideo(color_space=HDR)` + `SaveVideo`. `LTXVSaveHLG` is gone. Our ComfyUI pin `ede4e5fe` already has all of those core nodes. | Migrate `build_ltx25_hdr_graph` (and `required_ltx25_hdr_nodes`) to the core chain, then bump the LTXVideo pin. Check 10-bit, BT.2020/HLG tags, FPS and audio passthrough against a current output. This clears the blocker held since November 4. |
| **Easy: ComfyUI release tag** | v0.45.0 (Nov 10) is our pin plus a templates bump 0.11.103 → 0.11.105; frontend 1.58.5 and Kitchen 0.2.41 unchanged. Main is 29 commits ahead: Video Deflicker node, APG-at-CFG-1 fix (unused here), Qwen3.5 embedded-tokenizer/video-token fixes (MOSS encoder only), DirectML removal. | Move `COMFY_REF` to the v0.45.0 tag per release-tag policy. No graph changes needed. Main's extras are optional. |
| **Prior art: PlagueKind H3 Video Upsampler `ic`** | v1.6.4 (`cc944b50`, MIT) adds a ComfyUI-native Open-H3-Regenerate-2K-IC path: HyperFlow 8-step with its two-time embedder, LMS Sharp 1.0, Kijai rank-21 IC (measured within noise of r384), Diffusers → core fused qkv/fc1 key mapping, draft-in-context per chunk and the clip's soundtrack instead of silence rows. | Use as the reference implementation for `docs/plans/h3-regenerate-ic-integration.md` before writing our own. The soundtrack-rows choice differs from the official silence contract; compare both. |
| **Watch: SGLang-Omni Drama 3 perf** | Main (278 ahead of v0.2.0) merged Drama 3 tensor parallelism (#3717), kernel fusion + chunk decode (#3630) and CUDA-graph reference encodes (#3647) on Nov 14. No new `v0.x` release; only Voxt beta tags. | Hold for a release; these are the most relevant changes for the primary Drama backend. |
| **Hold** | Drama3 node pack (5 ahead) adds 10-29 weight support, Speed Options, voice guidance and `pin_experts`, but we only use its Qwen3-ASR nodes, which did not change. KJNodes adds MiniMax H3 prompt weight/blending (feature candidate). ControlNet Aux fixes hub 1.0 download args. NeMo, T8 Audio unchanged in substance. | No action. |

Packages: Transformers 5.23.0 and Diffusers 0.43.0 remain outside current
policy; Gradio 6.32.0, kernels 0.18.3, OpenAI 3.51.0, Playwright 1.65.2 and
Modal 1.6.4 are routine and do not justify changing the validated stack alone.

## Spectrum upgrades implemented — 2026-11-12

The shared source catalog now pins H3 Spectrum **v0.2.30**
(`7df883bb2361b7884ad789e97effd1dc37c8963a`) and Spectrum-MOSS
`1e5eb359160b50be02ff95d1a93f22af2947888c` for local setup and Modal builds.
H3 Spectrum supports the native PDD `grids` output interface and both reviewed
`PackedLayout` constructors. MOSS graphs now supply the new required
`warn_unverified_sampler=True` input, retaining Euler/SGM-uniform and the existing
forecast settings. ER-SDE remains a separate experiment.

Validation: 51 focused MOSS, H3 workflow, Remake wrapper and setup-reuse tests
ran; **50 passed and one optional test was skipped**. Exact-source checks
verified one-/three-/six-head native PDD grid dispatch and cache reuse, old/new
layout constructors and padding, and both graph schemas/execution signatures.
The source checks are in `.cache/spectrum-upgrade-2026-11-12/`. Gradio's UI test
needed execution outside the sandbox for its asyncio socket pair. GPU inference
and forecast quality remain unverified; no full test suite was run.

Re-run local setup/restart ComfyUI, or rebuild/redeploy Modal, to apply the node
updates. Local setup detects the changed `h3_sources.py` input automatically.
ComfyUI, its paired frontend/Kitchen, other components and model selections
retain their existing pins. The audit below records the pre-upgrade findings.

## Component and LoRA audit — 2026-11-12

Refreshed **19 pinned Git repositories**, **25 PyPI packages**, and **27 LoRA
source repositories** against public upstream metadata. Eight source pins match
their default-branch heads; eleven have later commits. All **38 configured LoRA
files exist**, and all **19 configured SHA-256 values match**. The other nineteen
have no configured checksum baseline. This checks the project configuration,
not packages or weights installed in a deployment. Evidence and exact source
comparisons are saved under `.cache/upstream-audit-2026-11-12/`.

### Upgrade and adaptation priorities

| Priority | Finding | Recommendation |
| --- | --- | --- |
| **First: H3 Spectrum compatibility** | Pinned v0.2.29 (`806fe498`) does not accept the native PDD `grids` interface in our current ComfyUI pin `ede4e5fe`. Its output-head detector raises `native MiniMax H3 FinalLayer exposes an incomplete PDD projection contract`. Upstream v0.2.30 (`7df883bb`) adds grid-based projection and conditional `PackedLayout.frame_count` handling. | Upgrade Spectrum first. This affects the project's default H3 accelerator. Validate forecast steps, CPU streaming, and combinations with Sol/LoRA patches before rollout. The exact pinned detector/signature mismatch was reproduced without loading weights; GPU behavior remains unverified. [Source comparison](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/compare/806fe498d574a726fecb8818917f00a4b993fd77...7df883bb2361b7884ad789e97effd1dc37c8963a). |
| **Adapt before upgrading: LTXVideo** | Head remains `220e1d45` (six commits beyond our pin). It removes `LTXVSDRToHDRWorkingSpace` and `LTXVSaveHLG`, both still emitted and required by `h3_app/workflows/upscale.py`. | Keep the pin until HDR ingest uses native color conversion and HLG delivery uses native Create/Save Video. Check ACEScg/Rec.2020 primaries, transfer, bit depth, FPS and audio. Other removed nodes also require a saved-workflow review. [Source comparison](https://github.com/Lightricks/ComfyUI-LTXVideo/compare/3bf3ca62595f1764c47d01c35c8e5dfe47e1a88f...220e1d45aa0469f518e982102fca4dca92a61862). |
| **Adapt before upgrading: Spectrum-MOSS** | Head remains `1e5eb359`; its adaptive node requires `warn_unverified_sampler`, which our graph does not supply. It also adds an ER-SDE solver bridge. | Add the required input as part of the pin upgrade. Preserve the existing Euler/SGM-uniform schedule initially; evaluate ER-SDE independently. [Source comparison](https://github.com/Rkkss/ComfyUI-Spectrum-MOSS/compare/3fde0674b29342565e7f42a0674af48d65aabc4a...1e5eb359160b50be02ff95d1a93f22af2947888c). |
| **Evaluate: T8 Audio v1.105.0** | New head `ee569dab` adds stage recovery, progressive noise, local SFX, refinement endpoints, masked color stabilization and AV fixes. Although one commit beyond our pin, the comparison contains 146 changed files. | Review the existing `MiniMaxH3AudioConditioningT8` execution/schema and extension registration before upgrading. New stage-reuse and sampling features need explicit integration work; the single-commit count does not make this a small update. [Release notes](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/ee569dab831cf0d14bf8578215c7250874fad2f6/docs/RELEASE_1.105.0.md). |
| **Optional: ComfyUI maintenance** | Current head `b2f67074` is ten commits after our official H3 Image pin. It adds mixed-FPS/audio conformance for concatenated clips, workflow fixes and partner API changes. Requirements only move workflow templates 0.11.103 to 0.11.106; frontend 1.58.5 and Kitchen 0.2.41 stay paired. | Lower priority than fixing Spectrum. Test mixed-FPS clips and audio materialization if adopting the video changes. Do not independently bump frontend merely because PyPI has 1.59.1. [Source comparison](https://github.com/Comfy-Org/ComfyUI/compare/ede4e5fe8d15445c6fcd6828d70b202c22f9502c...b2f670744386d36d39c41cc37cd1e30151046222). |

KJNodes, ControlNet Aux and PlagueKind retain the November 9 candidates. Drama3's
one newer commit concerns Registry packaging, not inference. SGLang-Omni is now
244 commits beyond our v0.2.0 pin; retain the release until a separately scoped
Drama serving review. NeMo Speech remains a separate compatibility evaluation.
The eight matching sources are Larry Turbo, Veda, Sol, FaceRefine, Qwen Spectrum,
Video Depth Anything, stable-audio-tools and TensorRT VAE.

### LoRA findings

Only Kijai's experimental H3 repository has a changed head relative to the
November 9 audit. The added file is
`loras/minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors`
(199,951,344 bytes, SHA-256
`96f7cbe37883a15c3986821d768d28e565ad966ceba35b02c46140daae5c81c2`),
uploaded November 9 at 11:22 UTC. Treat it as a **new optional IC-LoRA candidate**,
not an automatic replacement for the configured rank-16/rank-384 refiners:
its card does not establish the new adapter's conditioning/sampler contract.
Inspect tensor keys, required conditioning and a reference workflow before
adding it. [Upload](https://huggingface.co/Kijai/MiniMax-H3-experimental/commit/c2e7b89b1800123c49a0f620a1932c01d8952256).

The **DMAD eight-step** option remains the strongest previously identified
acceleration candidate, as a separate preset using the author's LCM/simple,
CFG 1, strength 1 and video/audio shifts 12/2. Larry v4-600 EMA, LightX2V H3,
Qwen Lightning/Pruna/Viggle and the configured LTX adapters have no newer heads
since November 9. Keep current selections pending matched-seed GPU comparisons.
Viggle Remake low-rank, MOSS three-step and Fibo Turbo remain optional experiments.
[DMAD sampler instructions](https://huggingface.co/ZhengmingYu/DMAD),
[Larry instructions](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora).

### Package policy and verification scope

Gradio 6.31.0, audio-separator 0.48.0 and Kitchen 0.2.41 remain current.
Since November 9, independently published frontend moves 1.58.7 to 1.59.1,
kernels 0.18.1 to 0.18.2, OpenAI SDK 3.46.0 to 3.49.0 and Playwright 1.64.1
to 1.65.1. These do not justify changing the validated runtime stack by
themselves. Keep Torch/CUDA/NumPy and the Transformers/kernels limits together;
Transformers 5.22.2, Hub 2.x and Diffusers 0.42.x remain outside current policy.

This audit changes documentation only. No runtime pins/defaults, model weights,
deployments or installed dependencies were changed. No full test suite or GPU
inference was run. The focused Spectrum source-contract reproduction is saved
as `spectrum-contract-check.json` with the other audit evidence.

## Official H3 Image integrated — 2026-11-11

ComfyUI now pins the November 10 image-support merge `ede4e5fe` (#17655), eight
commits after `fca60fe7`. Frontend 1.58.5 and Kitchen 0.2.41 stay aligned with that
revision. H3 Image defaults to the official INT8 image checkpoint and FP16 image
VAE, with native six-step PDD sampling, shared H3 INT8 conditioning and sixteen
reference images. Pruna remains selectable. The Comfy-Org model files are pinned
to `892de7cb61df49753bf15145a711154803a355cb` and download lazily.

## ComfyUI video-buffer upgrade implemented — 2026-11-09

The shared `COMFY_REF` now pins
`fca60fe70e5b84c5c6b058263653d15cb3401e44` for local provisioning and Modal
builds. It includes the decoded-frame buffer change
[#17562](https://github.com/Comfy-Org/ComfyUI/pull/17562).
Core's requirements update workflow templates to 0.11.103 and retain frontend
1.58.5 and Kitchen 0.2.41. All 64 focused RelayVSR, FaceRefine, regenerate,
tiled upscale, HDR and restoration tests passed. GPU inference and long-clip
peak host memory still require deployment checks. Reprovision local ComfyUI
or rebuild/redeploy Modal to adopt the source upgrade.

## LoRA audit — 2026-11-09

All 38 configured LoRA files are present at their upstream heads. All 19
configured SHA-256 values match. For the other 19, upstream metadata confirms
availability only against the project configuration. Checked 26 adapter source
repositories plus Fibo and compared weight filenames and LFS hashes with the
November 4 snapshot where available. Viggle Remake has its first baseline here.
The only weight addition or change in the 26 repositories with a prior snapshot
was Kijai's smaller eight-step DMAD conversion. Evidence is in
`.cache/lora-audit-2026-11-09/audit.json`. No weights or inference runs were needed.

| Candidate | Fit and next check |
| --- | --- |
| **H3 DMAD eight-step** | First choice for an optional H3 preset. The official exact ComfyUI conversion is 1.956 GB. Kijai's average-rank-58 BF16 version is 0.562 GB. Compare both at eight steps on the same seeds with model strength 1, CFG 1, video/audio shifts 12/2 and LCM/simple. Compare motion, audio alignment and runtime with the existing four-step preset. Smaller download size alone establishes no inference speedup. [Official sampler instructions](https://huggingface.co/ZhengmingYu/DMAD) · [Kijai weights](https://huggingface.co/Kijai/MiniMax-H3-experimental/tree/main/loras) |
| **Viggle Remake low-rank** | Edit and Swap each have rank-128 (1.34 GB) and rank-64 (0.67 GB) options versus 3.77 GB per configured ComfyUI adapter. Upstream documents these for its reference sampler. Verify key mapping and scaling against our ComfyUI loader, then test identity retention and edit fidelity on the same clip. [Viggle card](https://huggingface.co/Viggle/Viggle-Remake) |
| **FLUX 3 Klein optional features** | A broader Hub search surfaced a camera-angle adapter for the base model and a separate transparency suite. Camera control could serve reference-image editing, though the author reports subject substitution on some objects. Transparency requires a four-channel VAE and custom nodes for RGBA I/O. Validate PNG alpha through the Media save path before exposing it. [Camera-angle card](https://huggingface.co/vdaular/flux-3-image-klein-angles-lora) · [RGBA workflows](https://huggingface.co/DenRakEiw/FLUX3-Image-Klein-Native-RGBA-Transparent-LoRA) |

The November 4 MOSS three-step draft and Fibo Turbo candidates remain available.
The configured Qwen Lightning, Pruna, Viggle Turbo, LightX2V H3 and LTX
adapter repositories showed no weight changes versus that snapshot.

## Component audit — 2026-11-09

Compared the configured pins of 18 Git repositories with their default branches
and refreshed the 25 PyPI package lookups from November 4. Nine source pins
match upstream and nine have later commits. These are source and package-index
checks. Deployed environments, model weights and GPU performance were outside
this review. Exact comparisons are in `.cache/component-audit-2026-11-09/audit.json`.

| Priority | Finding and decision |
| --- | --- |
| Upgrade first | **ComfyUI** `2f894332` → `fca60fe7` (19 commits). RelayVSR, FaceRefine, regenerate and the video upscalers already call `GetVideoComponents`. Upstream eliminates a second decoded-frame buffer, making this a host-memory improvement candidate with no graph migration. The only requirements change is workflow templates 0.11.102 → 0.11.103. Keep the source-paired frontend 1.58.5 and Kitchen 0.2.41. Validate long-clip peak host memory, frame count, FPS and audio passthrough before rollout. [Video change](https://github.com/Comfy-Org/ComfyUI/pull/17562) · [Full comparison](https://github.com/Comfy-Org/ComfyUI/compare/2f8943324e1eae89a5ee6c7db93602299246b5f1...fca60fe70e5b84c5c6b058263653d15cb3401e44) |
| Evaluate separately | **PlagueKind v1.6.2** adds an H3 image edit node with up to nine reference slots. Our native Pruna graph already handles eight images and uses its own prompt expansion and eight-step schedule. Evaluate the ninth reference or a distinct editing capability before adding a second route. Provisioning currently checks for the SLA node. Exercise its registration alongside the new pack modules before a pin bump. [Image node source](https://github.com/PlagueKind/ComfyUI-PlagueKind-Nodes/blob/cfb88a01d8922ca634d4ac1e753c7ae2c3c4273e/ltx_lora_loader/pk_minimax_h3_image.py) |
| Adapt with a graph change | **Spectrum-MOSS** still has the same candidate as November 4. Supply its required `warn_unverified_sampler` input for the existing Euler graph. Evaluate ER-SDE separately with matched seeds, image quality and runtime. **LTXVideo** also has the same outstanding HDR node removals. Migrate the two HDR node references before upgrading. [Spectrum-MOSS changes](https://github.com/Rkkss/ComfyUI-Spectrum-MOSS/compare/3fde0674b29342565e7f42a0674af48d65aabc4a...1e5eb359160b50be02ff95d1a93f22af2947888c) · [LTXVideo changes](https://github.com/Lightricks/ComfyUI-LTXVideo/compare/3bf3ca62595f1764c47d01c35c8e5dfe47e1a88f...220e1d45aa0469f518e982102fca4dca92a61862) |
| Hold | **SGLang-Omni** main is 186 commits beyond the pinned release. Its Drama 3 reference sampling and earlier first streaming window remain targeted experiments. NeMo Speech has additional artifact restoration changes with no verified benefit to our serving path. KJNodes, ControlNet Aux and Drama3 nodes retain their November 4 assessments. |

The nine matching source heads are T8 Audio, Larry Turbo, Veda, Sol, H3 Spectrum,
Qwen Spectrum, Video Depth Anything, TensorRT VAE and stable-audio-tools.
Gradio 6.31.0 and audio-separator 0.48.0 are current. Frontend 1.58.7 is
available independently. Transformers 5.22.2 is outside our kernels-compatible
range. Keep the existing Torch/CUDA and NumPy constraints for this upgrade.

## Native RelayVSR added — 2026-11-06

`COMFY_REF` pins `2f8943324e1eae89a5ee6c7db93602299246b5f1`, including
[native RelayVSR (#17511)](https://github.com/Comfy-Org/ComfyUI/pull/17511).
This is 11 commits ahead of the previous pin and retains adaptive SeedVR2 VAE slicing.
Kitchen moves to 0.2.41 for `window_attention`; frontend stays at 1.58.5.
Media exposes separate native 2x and 4x options for videos and single images,
without input/output resizing or target-resolution presets. Only the selected
INT8 checkpoint and matching Flash decoder download on first use, from pinned
`Comfy-Org/RelayVSR` revision `340486a3adf9544e660e9146911c3ced59e58dd3`.
Video graphs reuse the source audio and FPS. GPU inference and quality comparisons
remain unverified. Reprovision local ComfyUI or rebuild/redeploy Modal to apply it.

## ComfyUI SeedVR2 VAE pin updated — 2026-11-04

`COMFY_REF` now pins `56f179f6c50dad0c4c860ae4da427415c8e86415`, including
[adaptive SeedVR2 VAE slicing (#17508)](https://github.com/Comfy-Org/ComfyUI/pull/17508).
The two-commit upgrade changes no dependency requirements. Our native tiled
SeedVR2 encode/decode graphs use the updated implementation without graph changes.
It uses spare memory for longer slices and, where supported, device-held caches;
lower peak VRAM and a particular speedup are not guaranteed. GPU performance
remains unverified. Reprovision local ComfyUI or rebuild/redeploy Modal to apply it.

## Drama 3 FP8 pin updated — 2026-11-04

`DRAMA3_HF_REVISION` now pins `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216`,
the audited October 29 FP8 repack. After redeploying, first use downloads this
revision into its own cache directory; the old checkpoint directory is not
reused. INT4 retains its existing pin. Parsed upstream model configuration is
unchanged, but GPU loading and listening comparisons remain unverified.
Focused validation passed: 96 Drama serving tests and five preparation tests.
The audit below records the pre-update decision.

## Model and LoRA audit — 2026-11-04

Checked all **134 configured files across 42 model repositories** in
`h3_models.py`, plus **nine speech/audio repositories** referenced by the
workers: **51 repositories total**. All configured filenames still exist;
all **59 configured SHA-256 values match** current upstream metadata. The
remaining 75 entries have no configured checksum baseline, so their presence
does not establish that their contents are unchanged. This compares the source
inventory, not files installed in a deployed container.

### Candidates and decisions

| Model / adapter | Current project state → upstream observation | Decision |
| --- | --- | --- |
| DMAD H3 | Uses `dmad_minimax_h3_4step_full_critic_comfyui.safetensors`. A separately trained eight-step student was uploaded October 30 UTC (the card announces October 29), including `minimax_h3/dmad_minimax_h3_8step_full_critic_comfyui.safetensors`. | Highest-priority new LoRA candidate. Add as a separate eight-step option with the author's sampler contract; compare video, audio and runtime before changing defaults. The author's quality claim is not a local benchmark. |
| Drama 3 FP8 | Pin `e0a9218a` → head `78e5ab79`. October 29 replaces eight weight shards with fifteen and changes the shard index. Parsed config objects are identical, including `bsgemm-moe`; shard bytes total 39.603574 GB → 39.603551 GB. | Review the repack before upgrading. Metadata does not establish tensor equality or improved speech quality. Keep the pin pending loading/listening checks. INT4 remains exactly at our `a6f58869` pin. |
| Fibo 2.0 | Configured Dev and Edit Turbo hashes match. Upstream also contains `loras/fibo_2.0_turbo_lora_avg_rank_270_bf16.safetensors`, uploaded October 21 and already mentioned by the October 28 audit. | Optional separate acceleration experiment; our merged Edit Turbo checkpoint is already available. This is not a newly discovered replacement for those checkpoints. |
| MOSS few-step | Our frozen four-step v2.0 file still matches. The same repository offers `moss_image_sft_3step_v1.0.safetensors` for exactly three steps, Euler/simple, CFG 1, strength 1. | Optional draft mode, not a four-step replacement. It predates this audit; retain the current four-step final mode. |
| P-H3 Image | Our `44a0fb73` pin is the current head, including native ComfyUI workflows. | Keep. Other precisions/merged files are alternatives, not a later release. |
| H3 base / Turbo / Singularity | Pika Flex, Sol INT8, both regenerate refiners, LightX2V four/eight-step adapters and Singularity V2 are already represented. All their configured checksums match. Larry remains v4-600 EMA; its latest experimental v5 upload is an older `.bin`, not a new ComfyUI release. | Keep existing selections. No newer drop-in adapter was found in these repositories. |
| Qwen Image 2.1 | Official Turbo, Pruna v0.2/v0.1 and Viggle v0.3 configured hashes match. October 29 adds Pruna adapters to the Comfy-Org repository; we already source them from Pruna directly. Lightning's configured hash also matches. | Keep. No replacement Lightning weight was published; community schedule suggestions do not establish an edit-drift fix. |
| FLUX 3 Klein | All eleven configured hashes match metadata at current head `9d36114c` (November 2 UTC). | No configured weight replacement indicated. Commit history requires authenticated access, so the latest repository change was not classified. |
| LTX / enhancement / upscaling | All configured LTX-2.5, legacy 2.3 IC-LoRAs, CQ enhancer, SeedVR2, H3 latent upscaler and VAE filenames exist; configured hashes match where present. | No newer replacement identified. Several gated histories could not be read; retain current compatibility choices. |
| Other speech / music | Music 3, YuE2, Qwen VoiceDesign, Qwen ASR/aligner and Hy-MT2 repositories show no newer activity since the October 30 cutoff. MOSS Transcribe head differs from our pin only in README. Nemotron's latest commits concern documentation/chat templates, not a newly uploaded checkpoint. | Keep. Nemotron is unpinned, so an already cached deployment need not contain the latest template; that is separate from a weight upgrade. |

Sources: [DMAD card and usage](https://huggingface.co/ZhengmingYu/DMAD),
[Drama 3 history](https://huggingface.co/fishaudio/drama-3/commits/main),
[Fibo history](https://huggingface.co/Comfy-Org/Fibo-2.0/commits/main),
[MOSS draft instructions](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps),
[P-H3 Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy),
[Qwen adapters](https://huggingface.co/Comfy-Org/Qwen-Image-2.1),
[Lightning community report](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning/discussions/5).
Exact heads, file metadata, recent commit summaries, configured checksum
comparisons and Drama/MOSS pinned-to-head comparisons are saved under
`.cache/model-audit-2026-11-04/`.

Public metadata was available for all 51 repositories. Commit-history requests
returned HTTP 401 for FLUX, Stable Audio and ten LTX repositories; those histories
remain unverified. No model weights were downloaded, model defaults or revisions
changed, tests run, deployment performed or GPU quality claims validated.

## Implemented upgrades — 2026-11-04

The five recommended upgrades from the audit below are now pinned in
`h3_requirements.py` for local setup and Modal builds:

| Component | New pin |
| --- | --- |
| Gradio | 6.31.0, also in `requirements-test.txt` |
| audio-separator | 0.48.0, isolated dubbing environment |
| ComfyUI / frontend | `56f179f6c50dad0c4c860ae4da427415c8e86415` / 1.58.5 |
| T8 Audio | `3a23f333537d9a715aad7ce79af8d9ec891d9ad8` |
| SGLang-Omni | v0.2.0 / `e8c635ecb9c68bcf2fbc32ceb3c40f85f3590657` |

Kitchen remains 0.2.40. ComfyUI's Torch/CUDA/NumPy stack and model defaults
remain unchanged; Omni's new Torch 2.14.1 dependency stays in its separate
environment. The existing environment fingerprints invalidate older Omni and
dubbing readiness markers when their pins change.

Validation completed with Gradio 6.31.0 and Brotli 1.2.1 installed in the local
UI test environment:

- The focused transport/proxy, Drama serving/checkpoint/snapshot, dubbing,
  audio-worker, FL2VA and standalone suite ran 306 tests: 302 passed and four
  optional Torch/audio numerical tests were skipped. Three additional file-range
  regressions passed, covering oversized ranges, starts past EOF/empty files,
  and media truncated after stat. The existing frontend bundle patch still applies.
- Browser queue acceptance passed, including reconnecting after dropped sockets
  with SSE blocked. Browser media acceptance passed for cached previews,
  image selection and audio/video/image switching.
- Exact-source checks verified Core's paired frontend/Kitchen requirements,
  T8's unchanged voice node schema/execution method, and audio-separator's used
  interfaces. The actual v0.2.0 Drama config accepts our launch overrides; its
  router methods honor H3's SHM platform override without using direct CUDA IPC.
- Omni's fishaudio dependencies resolved for Python 3.12, Linux glibc >=2.34
  and CUDA 13 using the existing protobuf override. The shared requirements
  self-test passed. Evidence is in `.cache/component-upgrade-2026-11-04/`.

No full test suite, GPU inference, speech listening comparison or deployment
was run. Rebuild/redeploy Modal to adopt the new build dependencies. Local
startup detects the changed Core/frontend/Gradio and refreshes setup; the
isolated speech/dubbing environments refresh on next use. GPU engine loading,
snapshot/sleep/wake behavior and separation output still need deployment checks.
The audit below records the pre-upgrade state and rationale.

## Component audit — 2026-11-04

This section supersedes the older recommendations below. Compared the actual
pins against all **18 Git repositories**: nine match their default-branch head
and nine have updates. Queried 25 PyPI packages; 24 returned a latest version,
while `kornia-rs` returned no usable version. These are upstream observations,
not an inventory of packages resolved in a deployed container. No runtime pins,
installed packages or model defaults were changed.

### Recommended upgrade order

1. **Gradio 6.30.0 → 6.31.0.** Highest-priority UI maintenance candidate:
   fixes an infinite loop on file ranges past EOF, requires `brotli>=1.2.1`
   for the security issue identified in its release notes, and puts Video
   conversions/watermarks in the cache. Update the shared pin and test
   requirements together. Run focused queue/WebSocket, media-range, video-cache
   and browser checks. Its metadata also requires Hub >=1.16,<3 and
   gradio-client 2.7.2; Hub 1.x remains allowed by both policies, but validate
   the resolved FastAPI/Starlette stack with our custom routes/proxy.
   [Release notes](https://github.com/gradio-app/gradio/releases/tag/gradio%406.31.0).
2. **audio-separator 0.47.1 → 0.48.0, in the dubbing venv only.** Restricts
   checkpoint deserialization, adds mirror-first downloads and SHA-256 checks
   where a published checksum exists, and uses temporary files for downloads.
   The two-commit comparison changes no dependencies besides the package's
   version. Check loading our chosen separation models, cached/fresh downloads
   and stem outputs before adoption; unknown-checksum files are still allowed.
   [Exact changes](https://github.com/nomadkaraoke/python-audio-separator/compare/v0.47.1...v0.48.0).
3. **ComfyUI/frontend as a pair:** `2c75dc1b` (already v0.44.0) →
   `7f09d3fa`, frontend 1.57.6 → 1.58.5. The single Core commit only changes
   the frontend requirement; Kitchen remains 0.2.40. Frontend 1.58.5 includes
   canvas recovery and picking up new node types after backend restarts.
   Validate `/comfyui/`, immutable assets, encoded nested workflows and a saved
   workflow reload. No inference improvement is established by this change.
   [Core diff](https://github.com/Comfy-Org/ComfyUI/compare/2c75dc1b379a59e0880619d029607af5169a62ef...7f09d3fa4a783868fe39d4d63cf4f815e58abecd),
   [frontend notes](https://github.com/Comfy-Org/ComfyUI_frontend/releases/tag/v1.58.5).
4. **T8 Audio:** evaluate `3a23f333` (37 commits beyond our pin). New
   compatibility fixes stop rejecting an unchanged native SigmaShift factory
   merely because other Core source changed, and handle explicitly exported
   nonpersistent buffers. This is more relevant than the earlier audit's
   feature-only assessment, particularly for composed semantic-bridge paths.
   Our voice graph uses `MiniMaxH3AudioConditioningT8`; it is not established
   that this ordinary path needs the fix. Check its input contract, reference
   conditioning and native/bridge sampling before adopting the larger update.
   Upstream's tiny-model CPU checks establish software compatibility, not GPU
   output quality. [Compatibility report](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/3a23f333537d9a715aad7ce79af8d9ec891d9ad8/docs/CORE_COMPAT_20261031.md).
5. **SGLang-Omni:** evaluate released **v0.2.0** at `e8c635ec`
   (134 commits past our v0.1.9), rather than jumping directly to main
   `b3064b2e` (251 commits). The release includes fused Snake activation/padding
   for Drama 3's vocoder. Main additionally offers opt-in reference sampling
   with epsilon cutoff and a shorter first streaming window; those are separate
   candidates, not v0.2.0 features. Review install requirements, CLI/router and
   host-SHM platform compatibility, then run speech, GPU snapshot and
   sleep/wake checks. Keep reference sampling opt-in pending listening tests.
   [Release](https://github.com/sgl-project/sglang-omni/releases/tag/v0.2.0),
   [vocoder change](https://github.com/sgl-project/sglang-omni/commit/cc5ca8d8982bad577f19390d941f6bb455dc02d1),
   [later reference sampling](https://github.com/sgl-project/sglang-omni/commit/b1097644c09fd3dbe00c26e46d114dbec87f923d).

### Remaining source decisions

| Component | Pin → checked head | Decision |
| --- | --- | --- |
| KJNodes | `57105374` → `ab72eda7`, 31 commits | Optional: H3 audio-preview scaling, prompt builders and subgraph/UI fixes. No demonstrated fix to our generated inference graphs; review the LoRA/model-optimization changes when upgrading. |
| ControlNet Aux | `59b1fc41` → `a587a4c1`, 7 commits | Low priority; MediaPipe face-mesh, animal-pose JSON and dependency cleanup. |
| LTXVideo | `3bf3ca62` → `220e1d45`, 6 commits | Hold a pin-only update: still removes `LTXVSDRToHDRWorkingSpace` and `LTXVSaveHLG`, both used by `h3_app/workflows/upscale.py`. Migrate HDR graphs/templates first. |
| Spectrum-MOSS | `3fde0674` → `1e5eb359`, 15 commits | Hold a pin-only update: requires `warn_unverified_sampler`. ER-SDE support needs graph integration and benchmarking; preserve our explicit tail steps. |
| Drama3 nodes | `67a733a9` → `8cb3c643`, 1 commit | Registry publishing only; no runtime upgrade needed. |
| NeMo Speech | `a837f4e5` → `0fc5d7ad`, 3 commits | Word-confidence boundaries, codec training and duplex early-interruption fixes; no demonstrated benefit to our Nemotron vLLM path. |

Unchanged heads: Larry Turbo, SLA, Veda, Sol (public fork), H3 Spectrum,
Qwen Spectrum, Video Depth Anything, TensorRT VAE and stable-audio-tools.
Exact compared SHAs, commit summaries and changed filenames are recorded in
`.cache/component-audit-2026-11-04/repos.json`.

### Remaining package decisions

| Package | Policy/pin → checked latest | Decision |
| --- | --- | --- |
| Torch / torchvision / torchaudio | 2.11.0 / 0.26.0 / 2.11.0 → 2.15.0 / 0.29.2 / 2.11.1 | Hold the validated CUDA/attention ABI; do not independently choose each package's latest version. |
| NumPy / SciPy | 1.26.4 / 1.15.3 → 2.5.4 / 1.18.1 | Hold main environment's ABI/HDR constraints. Dubbing already uses an isolated NumPy 2 environment. |
| Transformers / kernels / Hub | <5.18 / 0.16.0 / <2 → 5.22.1 / 0.18.1 / 2.4.0 | Review jointly. Latest Transformers' kernels extra requires >=0.17.2,<0.18, so even the latest kernels is outside that range. Hub 2 is not required: Transformers still allows Hub >=1.31,<3. |
| Diffusers / Kornia | <0.37 / 0.8.3 → 0.42.1 / 0.9.0 | Hold pending model/node compatibility work. `kornia-rs` latest could not be determined. |
| Kitchen | 0.2.40 → same | Keep. |
| wsproto / Pedalboard | 1.2.0 / 0.9.19 → 1.3.2 / 0.9.26 | Secondary maintenance candidates; validate queue transport and speaker effects. |
| OpenAI SDK | runtime >=3.16.2,<4; tests 3.16.2 → 3.45.0 | Already allowed at runtime; align tested/deployed resolution in a separate prompt-writer check. |
| Playwright | tests 1.62.0 → 1.64.1 | Optional test tooling refresh; reinstall its matching browser if adopted. |
| TensorRT CU13 / yt-dlp | >=11.2,<12 / >=2026.8.19 → 11.4.0.106 / 2026.10.26 | Already allowed; a cached deployment may still need a rebuild to resolve them. |
| Qwen TTS / Qwen ASR / OmniVAD | 0.1.1 / 0.0.6 / 0.2.13 → same | Keep isolated environments. |
| Modal | queried latest 1.6.3 | Deployment tooling candidate; installed SDK version was not inspected. |

Package evidence: public [PyPI JSON metadata](https://docs.pypi.org/api/json/),
saved with dependency metadata in `.cache/component-audit-2026-11-04/packages.json`.
This audit reviewed source diffs and local graph usage. No test suite, package
installation, deployment or GPU inference was run. Model repositories were not
re-audited; model candidates below retain their earlier validation boundaries.

## Targeted recheck — 2026-10-30

Pika H3 Flex is integrated as a selectable six-step Turbo/refinement LoRA using
the official Comfy workflow's LCM + ManualSigmas contract. Both task adapters
are pinned to `Comfy-Org/MiniMax-H3@912b6e38b2092ec4d2e86d24183e0d59ea059d48`
and downloaded on demand with SHA256 verification. Existing native upscale and
other options remain available for user testing; deployment GPU results are
pending. The [integration record](plans/pika-h3-flex-integration-plan.md) lists
the reviewed sources and implementation details. No dependency pin was changed.

ComfyUI is pinned at `0df1646a9cd71d4c990a87014fb37797a2956ead`, the merged
[Sol H3 VAE support](https://github.com/Comfy-Org/ComfyUI/pull/17411) revision.
Frontend is paired at 1.57.6; Kitchen remains 0.2.40. Fast and Singularity use
Sol INT8 decoding and retain LightVAE Lite encoding. Balanced and Quality retain
Official INT8 decoding. Sol cannot tile, so compare peak memory on long and
high-resolution clips. The pin also includes the native H3 latent upscaler;
our refinement and H3 Regenerate graphs use its native optimized execution node
with a bundled precision-selectable loader. The old upscaler custom-node repository
is no longer installed by local setup or Modal builds.

## Targeted recheck — 2026-10-28

This recheck focused on the new Core release and model/LoRA candidates, not a
fresh comparison of every pinned repository or Python package.

- **ComfyUI v0.43.0** is now pinned and includes native Fibo 2.0, its negative-prompt fix,
  MOSS edit support and the MOSS memory change. Frontend is paired at 1.57.4.
  Validate graph execution and GPU workflows. [Release notes](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.43.0).
- **PTD RefAsymOPD LoRAs** are promising experimental Ref2VA accelerators:
  the authors offer 6- and 8-step weights and claim improved quality over plain
  PTD. They use per-step adapters and PDD heads, and require their custom nodes
  plus ComfyUI-PTD; they are not a drop-in ordinary H3 LoRA. Evaluate on the
  official H3 base and benchmark video/audio quality and memory before considering
  compatibility with Singularity or a default change. [Model card](https://huggingface.co/taobao-content-ai/MiniMax-H3-PTD-RefAsymOPD-LoRAs).
- **MOSS edit and color-depth adapters** offer new functionality rather than
  checkpoint upgrades. Edit is integrated with Core's native reference conditioning;
  validate its output on a GPU. Color-depth still needs a conditioning graph and UI.
  [Edit model](https://huggingface.co/chinoll/Moss-Image-Edit),
  [color-depth model](https://huggingface.co/darask0/MOSS-Image-color-depth-control).
- **Singularity V2** remains an opt-in candidate. Its author reports stronger
  prompt adherence and an audio-reference fix; compare against v1.3 on our
  prompts and reference audio before changing the default. [Model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity).
- **Fibo turbo LoRA** still has no documented settings in the Comfy-Org model
  card; keep waiting rather than assuming settings from the separate fused turbo
  checkpoint. [Files](https://huggingface.co/Comfy-Org/Fibo-2.0/tree/main).
- **Viggle v0.3** is already present in the working tree. Upstream describes it
  as a different quality tradeoff from v0.2.1, not a strict upgrade; its 9-step
  hybrid requires seven LoRA steps followed by two base steps. The local graph
  implements a split, but inference parity and quality still need GPU validation.
  [Model card](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo).

The Core and frontend pins were updated after this recheck. No model defaults
were changed, and no GPU inference or full test suite was run.

Open upstream items as of the 2026-10-25 component audit. Pins live in
`h3_sources.py` and `h3_requirements.py`. Earlier dated audits are in git
history (`git log --diff-filter=D -- 'docs/upstream-audit-*'`). Update this
page when an item is resolved or a new audit finds one.

## Recommended next changes

This audit checked all 18 pinned Git repositories against their default-branch
heads and queried 25 Python packages. Ten Git pins already match upstream;
eight have changes. Runtime pins were left unchanged apart from the
Transformers bound in the package table. Package metadata for
`kornia-rs` was unavailable in this check.

1. **Evaluate ComfyUI `067f8533` for MOSS memory use.** It is six commits
   beyond our `bc5f880d` pin, with shorter-lived MOSS attention intermediates,
   attention-bias conditioning, and edit image strength. Kitchen 0.2.40,
   frontend 1.57.1 and aimdo 0.6.0 remain unchanged. The memory change benefits
   existing MOSS generation; prompt weighting and image editing require
   separate graph/UI work. The update also includes an execution-engine Branch
   node change, so validate normal graph execution as well as MOSS with
   Spectrum on/off before adopting it. No GPU memory reduction was measured here.
   Source: [exact comparison](https://github.com/Comfy-Org/ComfyUI/compare/bc5f880dbdd43e426077f42ccec53bb577ffee9f...067f853305e74a051dd17f15964d5b0e7887abf5).
2. **Adapt Spectrum-MOSS when adding an ER-SDE option.** Upstream is now
   v0.8.1 at `1e5eb359` (15 commits ahead), with native ER-SDE bridging,
   synchronized CFG/SLG forecast decisions, and a fix respecting a user horizon
   cap of one. Add the required `warn_unverified_sampler=True` graph input
   alongside the pin update. Keep our explicit two tail steps: upstream now
   defaults to one. Our current Euler + `sgm_uniform` graph already matches
   the upstream recommendation, so this is not an urgent speed upgrade for
   today's default. Benchmark ER-SDE independently before changing presets.
   Sources: [source and input contract](https://github.com/Rkkss/ComfyUI-Spectrum-MOSS/blob/1e5eb359160b50be02ff95d1a93f22af2947888c/nodes.py),
   [sampler guidance](https://github.com/Rkkss/ComfyUI-Spectrum-MOSS/blob/1e5eb359160b50be02ff95d1a93f22af2947888c/README.md).

## Other source updates

| Component | Current → checked upstream | Assessment |
| --- | --- | --- |
| LTXVideo | `3bf3ca62` → `220e1d45`, 6 commits | Requires the HDR graph migration described below; avoid a pin-only update. |
| KJNodes | `57105374` → `37ca7aff`, 22 commits | H3 audio-preview scaling fix, FLUX/MOSS prompt builders and MOSS prompt weighting. Our generated graphs do not use the affected preview node; low urgency. New MOSS weighting should travel with compatible Core support. |
| ControlNet Aux | `59b1fc41` → `a587a4c1`, 7 commits | MediaPipe 1.0 face-mesh compatibility, animal-pose JSON encoding, dependency cleanup. Useful if exposing those preprocessors; no demonstrated benefit to current graphs. |
| T8 Audio | `6063fafb` → `5bea92d2`, 29 commits | Through v1.102.0: Director, sampling extensions, reference workflows and authoring improvements. Feature integration work, not a required voice-conditioning update. |
| SGLang-Omni | v0.1.9 / `8200f499` → `2fca2035`, 51 commits | v0.1.9 remains the latest backend release; newer Voxt tags are a different app. Hold while validating our current sleep/checkpoint path. The apparent Drama EOS fix in #3100 changes a test server, not production sampling. |
| H3 latent upscaler | `d7c01b90` → `40316cf0`, 1 commit | MIT license addition only; no runtime adaptation. |

Comparisons:
[LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo/compare/3bf3ca62595f1764c47d01c35c8e5dfe47e1a88f...220e1d45aa0469f518e982102fca4dca92a61862),
[KJNodes](https://github.com/kijai/ComfyUI-KJNodes/compare/57105374f47d0fbb49c9c3926fb981702e0a4b5c...37ca7aff7ed14dde6ba3c0b25713e21c18b28dcb),
[ControlNet Aux](https://github.com/Fannovel16/comfyui_controlnet_aux/compare/59b1fc411ede8623b2997855b8018f0b3b6cf49f...a587a4c1594524c1d2de5cd1a86cd868ff448e1c),
[T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/compare/6063fafbd9c3b85c5ff40aef435ae11b2844e558...5bea92d2e5c681fd8992eb8f297e9901158708d7),
[Omni test-only EOS fix](https://github.com/sgl-project/sglang-omni/commit/07367c2ae1308014d3c0a39c5b1cea6d1b3dbfbe).

A same-day recheck found three more heads, none needing adaptation: ComfyUI
`4281eb0a` (feature-flagged deploy-to-cloud endpoints), Drama3 `8cb3c643`
(Comfy Registry metadata only) and SGLang-Omni `44ba1227` (realtime duplex,
MiniCPM-o and Qwen3-Omni session fixes).

Already at the checked upstream head: Drama3 nodes, H3 Spectrum, Qwen Spectrum,
Larry Turbo, SLA, Veda, Sol, TensorRT VAE nodes, Video Depth Anything and
stable-audio-tools.

## Python package decisions

| Package | Project policy → current upstream | Decision |
| --- | --- | --- |
| Gradio / Kitchen | 6.30.0 / 0.2.40 → same | Keep. |
| Frontend | 1.57.1 → 1.57.3 | Keep aligned with Core's exact requirements, including the proposed Core head. |
| Torch / torchvision | 2.11.0 / 0.26.0 → 2.14.1 / 0.29.1 | Hold: Sage/FlashAttention wheels and CUDA extensions are tied to the existing ABI. Torchaudio's queried latest is still 2.11.0. |
| NumPy / SciPy | 1.26.4 / 1.15.3 → 2.5.4 / 1.18.1 | Hold the validated ABI stack and HDR dependency constraints. |
| Hub / kernels | Hub >=1.5,<2; kernels 0.16.0 → 2.3.0 / 0.17.2 | Review with Transformers as a set. New Transformers still permits Hub 1.x; a Hub 2 migration is not inherently required. |
| Transformers | >=4.57.1,<5.18 → 5.20.2 | Bounded on 2026-10-25 and added to the shared install constraints with kernels 0.16.0. Transformers 5.18+ require kernels 0.17 for the fine-grained FP8 loader, so move both together and validate on a GPU. SGLang-Omni (5.19.0) and the audio tools (4.57.3) use separate environments. |
| Diffusers | >=0.36,<0.37 → 0.42.0 | Deliberately bounded; review model-loading compatibility separately. |
| Kornia | 0.8.3 → 0.9.0 | Hold until the LTX/node compatibility review. |
| wsproto / Pedalboard | 1.2.0 / 0.9.19 → 1.3.2 / 0.9.26 | Maintenance candidates, not established fixes for this app. Validate queue transport and speaker effects separately. |
| TensorRT CU13 | >=11.2,<12 → 11.4.0.106 | Already allowed by the range; validate VAE engine building and decoding on an actual resolved version. |
| Qwen TTS / Qwen ASR / OmniVAD / audio-separator | 0.1.1 / 0.0.6 / 0.2.13 / 0.47.1 → same | Keep isolated environments. |
| OpenAI SDK | Runtime >=3.16.2,<4; tests 3.16.2 → 3.37.0 | Runtime already allows it. Align the tested version with deployment resolution. |
| yt-dlp | >=2026.8.19 → 2026.10.21 | Already allowed; refresh installed environments when needed. |

Versions above are public PyPI metadata observed on the audit date, not an
inventory of an installed deployment. Modal's queried release was 1.6.2.
Sources: [PyPI](https://pypi.org/),
[Core requirements at the proposed commit](https://github.com/Comfy-Org/ComfyUI/blob/067f853305e74a051dd17f15964d5b0e7887abf5/requirements.txt).

Read-only AST/source checks confirmed the Transformers/kernels incompatibility,
the missing Spectrum-MOSS required input, and the unchanged Core Kitchen/frontend
requirements. No full test suite, package installation, or GPU inference was run.
Local evidence is in `.cache/component-audit-2026-10-25/`; model candidates below
are carried forward from the previous audit, not a fresh model-repository review.

## Previously waiting for an upstream release

- **ComfyUI** is pinned to official master `bc5f880d` (2026-10-23) because
  Fibo 2.0 support
  ([Comfy-Org/ComfyUI#17240](https://github.com/Comfy-Org/ComfyUI/pull/17240))
  is not in a release yet. The v0.42.x tags (through v0.42.5) are cut from a
  release branch without it. v0.43.0 now includes the merge; see the recheck above.

## Do not bump without graph changes

- **LTXVideo** (pinned `3bf3ca62`; upstream was 6 commits ahead on
  2026-10-21). Upstream removes `LTXVSDRToHDRWorkingSpace` and `LTXVSaveHLG`.
  Our SDR→HDR graph in `h3_app/workflows/upscale.py` uses both. Upstream
  replaced them with core colour-space conversion and Create/Save Video.
- **Spectrum-MOSS v0.8.1** (pinned `3fde0674`). Adds a required
  `warn_unverified_sampler` input that our graph does not pass.

## Model candidates

- **Singularity V2 as default.** WarmBloodAban's official
  `Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors` (2026-10-23) is
  the opt-in "Singularity V2" base model. v1.3 stays the default and
  preloaded profile until V2 has been compared on our prompts. There is no
  official V2 W4A8 prune yet.
- **Fibo 2.0 turbo LoRA**
  (`loras/fibo_2.0_turbo_lora_avg_rank_270_bf16.safetensors`) is in
  `Comfy-Org/Fibo-2.0` without a model card entry or workflow. Wait for
  documented settings.
- **MOSS-Image `moss_image_color_depth_control` LoRA** in
  `Comfy-Org/MOSS-Image` is a feature candidate.

## Feature candidates that need integration work

- **T8 Audio 1.100+**: AudioFirst diagnostics, Wuli Hybrid workflows, and
  LoRA scoping by generated modality. These need graph and UI work, plus a
  model review for Hybrid. Upstream showed no benefit for our
  voice-conditioning graph.
- **Drama 3**: the upstream editor, code persistence and optional forced
  aligner are separate from the decoding fixes we already adopted.

## Unverified

- The 2026-10-23 bump (ComfyUI `bc5f880d`, Kitchen 0.2.40, aimdo 0.6.0,
  Spectrum v0.2.29) has only passed CPU tests. Smoke-test Fibo 2.0
  text-to-image, Qwen Image 2.1, Drama 3 and Spectrum H3 forecasting on a GPU.
  Drama 3 uses Core's `FixedKVBias`/`FixedKVCache` and Qwen3.5 layers, whose
  signatures were unchanged at the new pin.
- The Drama 3 SGLang venv now includes `torch_memory_saver==0.0.10`. How it
  interacts with the sleep/checkpoint path has not been tested on a GPU.
- Drama 3 sleep on drivers 580-609 (Colab) depends on Omni's host-SHM stage
  transport and on checkpointing without `--launch-job`; neither has run on a
  GPU yet. `tests/colab_drama3_sleep.py` is the check. SGLang-Omni has no
  transport setting, so H3 overrides its CUDA platform; drop that if upstream
  adds one.
- No Linux/Python 3.12 dependency lock exists. Git sources are pinned by SHA,
  but most packages use ranges. Record a working resolution once a GPU
  environment is validated.

## Known upstream issue

- [Qwen Image 2.1 Lightning edit drift](qwen-lightning-edit-drift.md): a
  leftward shift in Max resolution edits with the LightX2V Lightning adapter.
  It is reported upstream with no fix. The official eight-step Turbo is the
  available fallback.
