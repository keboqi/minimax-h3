# Vidu S3 (Editing & Avatar)

Prism Studio integrates [Shengshu AI's Vidu S3](https://github.com/shengshu-ai/Vidu-S3) locally on a **single GPU**, running **Mini (Dense)** by default and offering **Pro (MoE W4A8)** as an option for high-VRAM GPUs (H200, B200, B300).

## Single-GPU Staged Execution & Hardware Guide

Upstream Vidu S3 CLI scripts launch across 4 GPUs with `torchrun`. Prism Studio's isolated worker (`h3_app/vidu_s3/worker.py`, inside `h3/vidu-s3-venv` on Python 3.14 + PyTorch 2.11+cu130) runs all four stages sequentially on a **single GPU** (`cp_group=None`, `tp_group=None`, `pipeline_parallel=False`, `parallel=False`) with full VRAM release between stages:

1. **Stage 1:** `T5Gemma-9B` prompt encoding → release VRAM
2. **Stage 2:** `Wan2.2 VAE` encoding (plus `Wav2Vec2` + `AudioVAE` for Avatar) → release VRAM
3. **Stage 3:** Vidu S3 Backbone (`Mini` or `Pro`) prefill + chunked decode → release VRAM
4. **Stage 4:** Vidu S3 Refiner (2× HD) + `LightVAE` streaming decode → H.264 MP4 + audio mux *(or enable **Fast draft (1×)** to skip the Refiner, decode 1× via `LightVAE`, cache the latent bundle under `output/vidu_s3/drafts/*.pt`, and later click **Refine to 2× HD** on approved drafts without re-running the Backbone)*

| Variant | Editing Backbone + Refiner | Avatar Backbone + Refiner | Recommended GPUs |
| --- | --- | --- | --- |
| **Mini (Default)** | `16.8 GB` + `7.9 GB` (INT8; BF16 auto on B300) | `24.5 GB` + `15.6 GB` (INT8; BF16 auto on B300) | Editing: L4 (24 GB, tight / Fast draft), L40S (48 GB), A100 80 GB, H100, RTX PRO 6000, H200, B200, B300 · Avatar: L40S (48 GB) and larger |
| **Pro (Optional)** | `76.1 GB` + `7.9 GB` (W4A8 MoE) | `82.8 GB` + `15.6 GB` (W4A8 MoE) | **H200 (141 GB), B200 (192 GB), B300 (288 GB)** (tight on 96 GB) |

Checkpoints download lazily on first use into `ComfyUI/models/vidu_s3/` (or can be pre-downloaded in Workshop's **Models** tab under the **Vidu S3** group). Requires Hugging Face access (`HF_TOKEN`) to `GensPI/Vidu-S3` and accepted terms on `google/t5gemma-9b-9b-prefixlm-it`.

## Phase 1 · Vidu S3-Editing inside Remake

In **Create → Remake**, choose the **Vidu S3** mode alongside Viggle Remake's Swap and Edit modes:

- **Zero keyframe repainting & per-segment reference switching:** Upload or select a source video and author one or more **timed edit segments**, each carrying its own **0–2 raw reference images** (`<Image1>`, `<Image2>`) for outfits, characters, props, or backgrounds (0 references runs text-only `TV2V`). Split segments at the playhead or click **+ Add segment** to swap prompts and reference images mid-video while keeping the 2× HD Refiner decode continuous.
- **Fast Draft (1×) & Single-Segment Partial Regeneration:** Enable **Fast draft (1×)** to skip the 2× Refiner and cache latents (`output/vidu_s3/drafts/*.pt`). Use **Test seg (1×)** to prototype one segment alone, or **Regen only this seg** to patch a single segment inside the cached draft without regenerating other segments. Once approved, click **Refine draft to 2× HD** (auto-deletes the cached draft after refining, or use **Clear cache** anytime).
- **Continuous full-selection editing:** No 3.75–14.4 s window splits needed; supports `Reuse rest of video` splicing and preserves source audio.
- **Six-section AI prompt writer:** Uses `prompts/prompt_vidu_s3_editing.txt` derived from Vidu S3's official editing prompt contract — write a single segment or click **Write all with AI** to generate continuity-aware 6-section prompts across all timed segments.

## Phase 2 · Avatar Studio (`/avatar/`) & Cross-Workspace Handoffs

Open **Create → Avatar** (available for CPU preparation in Workshop and single-GPU rendering in Studio):

- **Inputs:** Initial portrait image + driving audio + optional **Isolate vocals for lip-sync** toggle (uses BS-Roformer/audio-separator for singing lip-sync while muxing the full song mix into the output MP4).
- **Reference Timeline (`<Image1>`–`<Image3>`):** Schedule up to 3 active reference images at exact timestamps (or clear active references) to introduce/swap props, garments, or backgrounds mid-video.
- **7-Section Performance Prompt Timeline:** Auto-split into balanced 3–5 s segments or generate the full chronological JSON timeline with AI (`prompts/prompt_vidu_s3_avatar.txt`).
- **Fast Draft (1×), Isolated Beat Tests & Opt-in KV Checkpoints:** Enable **Fast draft (1×)** for rapid 1× previews and **Beat KV checkpoints** (opt-in, off by default) to snapshot the backbone's exact rolling KV cache at each beat boundary (`kv_<take>/seg_<N>.kv.pt`). Click **Test beat (1×)** on any segment to test that 3–5 s slice in isolation, or **Regen from Beat N** to seamlessly resume from Beat N onward with zero motion reset. Both draft latents and KV checkpoint folders are **auto-deleted after 2× HD Refine**, on project deletion, after 7 days, or immediately via **Clear cache**.
- **One-click Handoffs into Avatar:**
  - **Soundstage:** Click **Animate in Avatar** in Mix & review to animate a rendered Drama 3 mix.
  - **Podcast:** Send **Host A**, **Host B**, or **Master Mix** from Step 5 Export Bundle to build video podcasts (with silence-aware listening prompt guidance).
  - **Audio / Song:** Click **Animate in Avatar** on any MiniMax Music 3, YuE2, or speech take (songs auto-enable vocal isolation).

## Phase 3 · Storyboard Round-Trip & Continuity

- On any generated Storyboard take, click **Edit in Vidu S3** to open it straight in Remake's Vidu S3-Editing mode.
- Click **Avatar scene** on a Storyboard scene to pre-load its cast portrait, audio, and prompt into Avatar Studio; once rendered, click **Send to Storyboard** inside Avatar Studio to import the 24 fps H.264 MP4 take directly back into that Storyboard scene.
- `h3_app/vidu_s3/recap.py` provides a reusable visual continuity state tracker (separating persistent identity/attire/props/environment from transient ending poses) for multi-segment timelines.

## License & Attribution

Vidu S3 is governed by the **Vidu S3 Community Model License Agreement** (plus Gemma Terms of Use for `T5Gemma-9B`). Prism Studio displays `"Powered by Vidu S3"` attribution and preserves upstream watermarking. Review the license's territorial restrictions (Excluded Territories: EU, UK, US, South Korea) and revenue threshold before public or commercial hosting.
