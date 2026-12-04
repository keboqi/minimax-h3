# Media and finishing

The Media library and the upscale, restoration, HDR and interpolation methods
available from Media and as automatic H3 finishing.

## Result scores and automatic tags

With **Score results and tag them** on (the default; it sits with the prompt
writer on the MiniMax H3, Image, Song and LTX 2.5 pages), each saved video,
image, and song is sent with its prompt
to Gemini Decision (`h3_app/media_review.py`) in a background thread, so
generation never waits for it. Storyboard has its own per-storyboard
**Automatically score each take in the background after generation** toggle under
**Storyboard settings** (off by default). One request asks how well the result fits the
prompt (a five-level rubric shown as **Prompt fit 0–100** with a label; for an
edit, whether the edit was made; for a song, the brief and lyrics; for generated
videos and Storyboard takes, a multi-aspect rubric covering prompt fit, visuals,
style, camera, action, continuity, audio, speech, plus references and advice when
supplied, shown as an interactive radar chart) and a set of
tag questions from a fixed vocabulary: shot, setting, time of day, mood, style,
people, animals and text for pictures, plus speech, music and motion for video;
genre, vocals, mood and tempo for songs. The result is saved beside the file as
`<name>.review.json` and the tags are added to its Media library tags (your own
tags and Favorite are kept), so search finds them. Pages show **Scoring…** until
it arrives. It uses the page's temporary Gemini key, else `GEMINI_API_KEY`; with
no key, or `H3_DECISION=0`, nothing is sent. At most three reviews run at once
(`H3_REVIEW_WORKERS`).

Open **Media** to browse the video library (the default), or switch the type
at the top to **Image** or **Audio**; each shows its item count. Media is its own
page at `/media/` (`h3_ui/media/page.py`), outside Gradio like Song and Image;
the Gradio library stays built but hidden for the published API and the
enhancement job. Image mode includes generated Qwen/H3 stills
and SeedVR2 results; Audio mode includes MiniMax H3, MiniMax Music 3, and YuE2
outputs. All three use the same card grid and inspector: the preview, Favorite,
download, and the **Details**, **Tags & lineage** and **Enhance selected media**
tabs. Search filters as you type. **Add media** opens one sheet with **From your
computer** (pick or drop any number of videos, images and audio at once, up to
100 per batch; each joins the library under its own type, the last one is
selected, and a file that can't be added stays listed while the rest go in),
**From a link** (yt-dlp download with saved sign-in cookies)
and **Library upkeep** (Scan historical media). **Set as** sends the selected
image to a Create input; it lands the next time you open **Create**.
**Delete selected…** and **Empty library…** list what goes and ask once more;
media used by a queued or active job stays protected.
New and imported images, videos, and audio create their thumbnails and catalog
metadata when they are saved. The persistent SQLite catalog lives at
`outputs/.h3-workspace/workspace.sqlite3`, and thumbnails live in
`outputs/.gallery_thumbnails`. Browsing, switching media types, and restarting
the server read the catalog without scanning the output folders. This workflow
is the same for local storage and mounted Google Drive.
Use **Scan historical media** once to add older or externally created files,
or to reconcile files changed outside the app. This explicit scan preserves
existing tags and favorites. Clicking an image thumbnail displays the full
original image; the grid uses the smaller saved thumbnails.
To compare outputs, select a library thumbnail and choose **Add to compare A**
or **Add to compare B**. The slots show thumbnails and keep their picks while
you filter the library. Choose two different images or two different videos;
adding another type starts a new pair. **Clear A** and **Clear B** remove picks.
In **Jobs**, click a history row (or focus it and press Enter/Space) to inspect
that request and its available actions. **Save as project** keeps its prompt,
settings and sources; saved requests open in **Projects**.
Selecting a **Soundstage** result shows its generate-flow view again under the
player: voices and sounds on a timeline, subtitles that follow playback and seek
on click, and where each voice stands on the stage. A **Dubbing** result
(its audio or video) opens in its own result player, with either voice, background
music on or off and original or translated subtitles. Both are read from files kept
beside the output on the volume (the settings snapshot, and the dub's
`.dub-player/<name>/` tracks with `player.json`), so the Library Console shows them
too. A dub's player tracks are removed once both its audio and video are deleted.
**RelayVSR 2x** and **RelayVSR 4x** are available for both videos and images.
They multiply the original width and height by exactly 2 or 4. Target-resolution
presets are hidden for these methods; no input or output resizing is added.
Each downloads its own INT8 model and matching Flash decoder on first use.
An output wider or taller than 8192 pixels is refused before anything downloads.
Video runs preserve the source frame rate, frame count and audio. RelayVSR is
designed for video; still images use a single-frame input. No scene prompt is needed.
Update setup and restart ComfyUI (or rebuild/redeploy the Modal image) to load
the native RelayVSR nodes and matching comfy-kitchen dependency.

Video mode also offers **ReCaVSR 2x** / **ReCaVSR 4x** (INT8 ConvRot) and **ReCaVSR 2x (BF16)** / **ReCaVSR 4x (BF16)** (one-step streaming Wan2.2
VSR with `FlashDecoder` via `ComfyUI-ReCaVSR`, preserving
source FPS and audio) and **Kandinsky VSR 2x** / **2.25x** / **4x** (Kandinsky 6.0
VSR 2.0 distilled 2-step tiled video super-resolution via `kandinsky6-sr`, up to
361 frames at 24 fps with audio trimmed to match). Both refuse outputs above 8192
pixels on either side before downloading weights on first use.

Image mode also offers **Kandinsky ImageSR 1x**, **2x**, and **4x** (Kandinsky
ImageSR 2.0 zero-text generative enhancement/upscaling with a **Creativity 0–8**
dial, level 4 default). Because it requires `diffusers>=0.41` and
`transformers>=5.20`, it runs in an isolated resident worker beside ComfyUI and
downloads its BF16 bundle on first use.

Image mode also offers the one-step **SeedVR2 2x** workflow and
**LTX-2.5 CQ Image Enhancer**, using the same target-resolution presets.
CQ resizes the selected still to fit the target, then generatively restores
detail using the dedicated image LoRA, the LTX development INT8 model, a
0.5-strength distillation adapter, and the convolutional VAE. It needs no prompt
and can also enhance at the same resolution or resize downward. Its required
models download on first use. Reconstructed detail may differ from the source.
The methods preserve the image's aspect ratio;
the processed image is added back to the image gallery with its settings and a
download link. Audio mode provides playback and downloads. Video mode retains
all existing enhancement methods. Each run
preserves the source and adds a new processed output. Choose a target preset from
**1280 × 1280**, **1920 × 1920**, **2560 × 2560**, or **3840 × 3840**; the source
is fitted inside that square without cropping, so its original aspect ratio is
preserved. **SeedVR2 2x** uses ComfyUI's native one-step restoration workflow.
**LTX-2.5 IC-LoRA 2x** is a generative
alternative that synthesizes fine detail with the transformer selected in the
**LTX 2.5**
tab and the official gated pixel spatial upscaler IC-LoRA. Gallery runs accept
an optional scene prompt; automatic post-processing reuses the H3 generation
prompt. **LTX-2.5 Tiled Upscale** adds the upstream Tiled Fusion sampler with
overlapping spatial tiles and 97-frame temporal windows on one shared canvas.
Use it for large target resolutions.
It uses the gated [Refine Details IC-LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details),
downloaded on first use, and the selected LTX base model. Streaming guides are
encoded freshly for each temporal window. Media accepts an optional texture or
lighting prompt; automatic H3 finishing uses a neutral detail prompt. Avoid
named subjects in tiled prompts because each spatial tile receives that prompt.
Inputs are padded to LTX-compatible frame counts and trimmed back after decoding.
All four upscale methods preserve the source audio and frame rate and can
also run automatically as soon as the base H3 video finishes. Enable
**Unload resident models first** in Gallery, or **Unload H3 models before
upscaling** in MiniMax H3, when
lower peak VRAM is more important than avoiding an H3 model reload on the next
generation. **48 fps interpolation** remains available as a non-upscale option
and requires FFmpeg on the server `PATH`.

**H3 refinement** uses the current **MiniMax H3** processing settings: base model,
text encoder, video encoder and decoder, attention, Semantic Bridge, prompt, seed,
memory/offload controls, and native upscale method, precision, steps and LoRA. It shares H3's effective settings and refinement sampler policy,
including fixed Regenerate schedules, BF16 stage offload and native refinement's
cache restrictions. **Target resolution** in Media is the only processing-setting
override. The selected video supplies the source frames, timing and audio; H3's
reference uploads, generation duration and after-generation processing are not
reapplied. Media hides its separate prompt, seed and model/memory controls for
this method.

Choose **H3 Regenerate 2K · rank 16** or **rank 384 (experimental)** under
**MiniMax H3 → High-resolution refinement method**, then select **H3 refinement**
in **Enhance selected media**. These ranks use the selected H3 FL2VA model,
selected H3 text encoder and VAE settings. The selected refiner, LightX2V
companion and selected latent upscaler download
on first use. The source is fitted to half the target dimensions, encoded to H3
latents, upscaled 2x, refined with three Euler steps, decoded and resized to the
requested output. Frames are padded by repeating the last frame to H3's temporal
grid and trimmed back afterwards; original frame count, fps and audio are retained.
The optional **Scene prompt** describes the source scene. Short 24 fps drafts are
closest to the upstream recipe; other lengths, frame rates and Ref2VA-derived
footage need visual validation. This route processes the full clip without the
upstream demo's fixed five-second crop. It can require substantial VRAM and may
change faces or fine details. LMS Sharp and the upstream SoL-Engine fast runtime
are not included. Restart ComfyUI after updating to register the new H3 nodes.

Gallery also offers **LTX-2.5 IC-LoRA Decompression** to remove compression
artifacts and **LTX-2.5 IC-LoRA Deblur** to restore defocused footage. These
options preserve the source resolution and audio; the target-resolution selector
is hidden. Describe the source scene in **LTX-2.5 scene prompt**; the appropriate
restoration instructions are added automatically. Both use a single-stage,
1x-reference IC-LoRA workflow with the base model selected in the **LTX 2.5** tab.
**LTX-2.5 CQ Video Enhancer V2** is also available for prompt-free generative
quality enhancement of low-resolution or poor-quality video. It preserves the
source resolution and audio and lazily downloads the V2 video LoRA from
[CQdesign's enhancer repository](https://huggingface.co/CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs).
The adapters download on first use and require access to their separate gated
[Decompression](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Decompression)
and [Deblur](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Deblur)
repositories. Deblur targets defocus, not motion blur.

**LTX-2.5 IC-LoRA SDR to HDR** converts an SDR gallery video into a 10-bit
BT.2020/HLG HEVC MP4 while preserving source resolution, frame rate, and audio.
It uses the LTX base selected in the **LTX 2.5** tab, precomputed scene embeddings
(no prompt or runtime text encoder), ACEScct input conversion, and the full
LTX video VAE in float32. The adapter, embeddings, and required base/VAE weights
download on first use. Accept access to the separate gated
[SDR-to-HDR repository](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR)
and authenticate with `hf auth login` or `HF_TOKEN`. HDR playback requires an
HLG/HEVC-capable player and display. This uses plain IC-LoRA conditioning; the upstream
pipeline's optional seam-keyframe/high-quality mode and EXR export are not enabled.

Every LTX job processes the whole source in one pass. Tiled Fusion streams
temporal windows internally, but source frames, output frames, and the shared
latent canvas still require memory. Independent clip splitting was removed
because the cuts produced visible detail and motion changes.

Existing installations need setup and a ComfyUI restart to load the new pinned
LTX nodes and local frame-padding node; rebuild/redeploy Modal images as applicable.
The bundled upstream workflow inventory includes ten classic workflows and the two
Tiled Fusion examples. Tiled upscaling is exposed through Media and H3 finishing.

SeedVR2 offers **7B FP16**, **7B INT8 (default)**, **3B FP16**, **3B INT8**,
**7B Sharp FP16**, experimental **7B MXFP8**, and legacy fast/experimental
**NVFP4** choices. Only the
selected checkpoint downloads on first use; all choices share the same lazy FP16
SeedVR2 VAE. The native workflow uses
1024-pixel VAE encode/decode tiles for the RTX PRO 6000 target. SeedVR2 and main
H3 generation run eagerly because full-model compile did not improve measured
performance and conflicts with the active attention and cache optimizations.
