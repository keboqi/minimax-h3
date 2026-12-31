# Kandinsky3D in Unified `h3-serve` & Studio Use-Case Integration Research

## 1. Upstream Technical Profile (`ai-forever/Kandinsky3D`)

**Repository:** `https://github.com/ai-forever/Kandinsky3D` (pinned at `9e93523d15308afc4dfe6a247b8640a82958b531`, Apache 2.0)  
**Checkpoints:**
- **Geometry:** `ai-forever/Kandinsky3D-geo` (`a01e741b3367179a23bef6a338518fc059aca212`, ungated, ~18 GB, 8.77B params)
- **PBR Texture:** `ai-forever/Kandinsky3D-tex` (`2dfe28d9346aa33184d0e73b3971548b7834427e`, ungated, ~14 GB)
- **Image Encoder (Geometry):** `facebook/dinov3-vith16plus-pretrain-lvd1689m` (`c807c9eeea853df70aec4069e6f56b28ddc82acc`, **gated**)
- **Optional Foreground Matte:** `briaai/RMBG-2.0` (`21d558afe7050ed1d07bf7302ed77e1f440c81ab`, **gated** — bypassed automatically when input already has alpha or when co-hosted `sam31` supplies a foreground mask)

### Architecture & Performance Characteristics
1. **Two-stage Geometry Pipeline (`Kandinsky3DGeometryPipeline`)**:
   - **Coarse stage:** DINOv3 ViT-H+/16 conditioning → Flow-matching `HybridFlowTransformerModel` on fixed BCC lattice → `AutoencoderHybrid` decodes a 512³ coarse surface.
   - **Detail stage:** Samples 32,768 surface anchors from the coarse mesh → second `HybridFlowTransformerModel` → sparse `AutoencoderHybrid` (`FlexGEMM` 3D submanifold convolutions) upsamples to 1024³ feature grid and evaluates SDFs at 2048³ resolution → sparse Flexible Marching Cubes (FMC) → CUDA hole filling, QEM simplification (`n_faces`), ray-traced face orientation, and isolated floater cleanup → watertight `.glb` with **0 non-manifold edges**.
   - **H100 reference footprint & speed:**
     - Resident (`placement="resident"`): ~90–125 s, 29.5–30.2 GiB allocated (32–36 GiB reserved).
     - Staged pinned-CPU offload (`placement="staged"`, `h3-serve` default): ~104–138 s, **13.4–14.1 GiB allocated (15.8–17.9 GiB reserved)** — leaves ~0 GiB VRAM resident when idle between requests.
2. **Six-View PBR Texture Pipeline (`Kandinsky3DTexturePipeline`)**:
   - Preserves input mesh topology; runs isolated `xatlas` UV unwrapping (`max_faces <= 100k–150k` recommended for fast UV packing).
   - Renders 6 orthographic geometry passes (front, right, back, left, top, bottom): world `position`, `normal`, `depth`, and `cosine` confidence.
   - Runs `Kandinsky3DTextureTransformer` (CogView4 DiT, **requires `bfloat16`**, rejects `float16`) + CogView4 VAE to jointly generate a 2×3 albedo contact sheet and metallic-roughness sheet.
   - Projects views onto UV space via DEF (`inverse_projection` → RGB `conflict_ownership` → `f2_fill` UV-local + mesh-Dijkstra + Navier-Stokes inpainting) and packs glTF 2.0 `PBRMaterial` (`baseColorTexture` + `metallicRoughnessTexture` where G = roughness, B = metallic).
   - **H100 reference footprint & speed:** `model` offload ~72 s / 22.9 GiB allocated; `sequential` offload ~127–138 s / **10.3 GiB allocated**.

---

## 2. Unified `h3-serve` Engine Integration (Implemented)

Both pipelines are integrated as first-class `ManagedModelRunner` kinds inside `h3-serve` so they share a single CUDA context and `ModelSupervisor` LRU VRAM pool with all 24 existing audio, speech, vision, and duplex runners:

| Component | Path | Responsibility |
|---|---|---|
| Runners & Native Rasterizers | `h3_app/serve/models/kandinsky3d.py` | `Kandinsky3DGeometryRunner` (`kandinsky3d_geo`), `Kandinsky3DTextureRunner` (`kandinsky3d_tex`), FlexGEMM Triton 3.6+ patcher, zero-Blender `render_six_view_native()`, multi-angle `render_mesh_views()` |
| HTTP & SSE Routes | `h3_app/serve/routes/mesh3d.py` | `POST /v1/vision/mesh3d`, `POST /v1/vision/texture3d`, `POST /v1/vision/mesh3d/render` with SSE `stream: true`, step-level cancellation, and `MediaPathPolicy` 403/400 guards |
| Registry & Supervisor | `h3_app/serve/registry.py`, `client.py` | Declarative `ModelKindDescriptor`s, checkpoint completeness validators, aliases, footprint reservations (18 GiB geo / 24 GiB tex), `TORCH_EXTENSIONS_DIR` inside persistent compile cache for JIT CUDA ops |
| Studio Client & Weights | `h3_app/kandinsky3d.py` | Weight layout under `models/kandinsky3d/`, pinned HF downloaders, `generate_mesh()`, `texture_mesh()`, two-stage `image_to_3d()` (auto-sleeps geo before waking tex), `render_turnaround()`, and zero-RMBG co-hosted SAM 3.1 foreground masking |
| Provisioning & System UI | `h3_sources.py`, `h3_requirements.py`, `h3_gpu.py`, `h3_workshop.py`, `h3_ui/system/page.py`, `setup_h3.py`, `modal_h3.py` | Pinned git source (`#subdirectory=kandinsky3d`), ABI-safe extras (`trimesh`, `mapbox-earcut`, `xatlas`), `kandinsky3d` GPU capability (`>=16 GiB`), Workshop `SnapshotSpec`s, and System page unified runtime catalog |

### Key Engineering Mitigations Built Into `h3-serve`
1. **PyTorch 2.11 + cu130 / Triton 3.6+ FlexGEMM compatibility:** `patch_flex_gemm_triton_kernels()` runs automatically before loading `kandinsky3d_geo`, fixing `tl.pointer_type` constness in `hashmap.py` and unsigned `0xffffffff` sentinels in sparse-conv Triton kernels (identical to the MoGe-3 fix).
2. **Zero-Blender Texture Conditioning Fallback:** Upstream `generate_texture.py` requires downloading a ~350 MB Blender 4.1.1 binary + `OpenEXR`. `Kandinsky3DTextureRunner` defaults to `renderer="auto"`, using Blender when `BLENDER_PATH` / `blender` is available and seamlessly falling back to `render_six_view_native()` — a vectorized orthographic z-buffer rasterizer matching `blender_six_view.py`'s exact Z-up normalization and `texture_projection.py`'s `world_to_camera` inverse-projection grid.
3. **Zero-Gated-RMBG Foreground Cutout Synergy:** Both endpoints accept an optional `mask` / `mask_path` (from SAM 3.1 or Ming-Image Design-Layer RGBA cutouts), and `h3_app/kandinsky3d.py` can invoke co-hosted `POST /v1/vision/segment` (`sam31`) on the same `h3-serve` daemon when given an opaque RGB still — avoiding gated `briaai/RMBG-2.0` unless explicitly requested.
4. **Persistent CUDA Extension Cache:** `h3-serve` exports `TORCH_EXTENSIONS_DIR=<compile_cache>/<gpu_profile>/torch_extensions` so `libmesh`, `libsparse`, `librope`, and `librepair_ops` JIT-compile once per GPU architecture and persist across Modal container restarts.

---

## 3. Research: High-Value Use Cases Integrated into Existing Studio Functions

A codebase audit across **Media**, **Image**, **MiniMax H3**, **Storyboard**, **Soundstage**, **Viggle Remake**, **Avatar / Virtual Hosts**, and **LTX 2.5** identifies six concrete integrations where Kandinsky3D directly solves existing limitations and amplifies existing workflows.

### Use Case 1: Media Library Finishing — "Convert to 3D (GLB)" & Interactive Turnaround Sheet
- **Existing modules:** `h3_ui/media/finishing.py`, `h3_ui/media/enhance_routes.py`, `h3_ui/media/state.py`, `h3_ui/media/page/app.js`, `h3_app/layered_images.py`, `h3_app/unlimited_svg.py`
- **Current workflow:** Media Image finishing already routes stills to `h3-serve` for `Kandinsky ImageSR 2.0` (super-resolution), `Ming-Image 0.2 Design-Layer` (RGBA layer decomposition `.ora`), and `Unlimited-SVG` (vectorization with SSE progress and interactive pan/zoom viewer).
- **Kandinsky3D integration:**
  1. Add **Kandinsky3D (Mesh + PBR GLB)** and **Kandinsky3D (Geometry GLB)** to `IMAGE_METHODS` right alongside `UNLIMITED_SVG` and `LAYER_DECOMPOSITION`, with controls for `with_texture` (toggle), `max_faces` (default 100k when texturing, 500k geometry-only), and `seed`.
  2. **Direct Ming-Image Layer Synergy:** In Media's Layer Inspector (`h3_ui/media/page/layers.js`), add a **"Lift layer to 3D"** action on any foreground RGBA layer (`read_layer_png`). Because Ming-Image already isolates foreground objects on transparent alpha, Kandinsky3D skips background removal completely and produces much cleaner geometry than whole-scene cutouts.
  3. **Zero-dependency Stage Inspection & Library Reuse:** Save `<stem>.glb` plus a deterministic 6-angle turnaround contact sheet PNG (`render_turnaround`) and `.json` provenance sidecar. Media Stage can display the turntable preview immediately (or load an interactive WebGL/Three.js orbit viewer) and offer **"Send views to Create (Set as)"** so any rendered angle feeds straight into H3 / Storyboard / Image / Remake!
- **Estimated effort:** Medium (1–2 days; follows the exact `Unlimited-SVG` finishing pattern in `finishing.py` / `enhance_routes.py` / `state.py`).

### Use Case 2: Multi-View Character, Prop & Vehicle Consistency for Storyboard, MiniMax H3 (`Ref2VA`), and Remake
- **Existing modules:** `h3_app/storyboard/model.py` (`cast`, `ref_images`, up to 9 `<Picture n>` slots), `h3_ui/h3/` (`Ref2VA` & `FL2VA`), `h3_app/remake/runner.py`, `h3_ui/soundstage/page_video.py` (Characters & places)
- **Existing pain point:** Generating a hero prop, vehicle, creature, or stylized character across multi-shot Storyboards or H3 `Ref2VA` from a *single* front-view reference causes severe rear-view/profile geometry drift across camera angles. (`docs/features/soundstage.md` explicitly notes that edit models struggle with prop consistency across novel angles.)
- **Kandinsky3D integration:**
  1. In **Storyboard Cast** and **H3 Reference Media**, add a **"Build 3D Turnaround"** button on any uploaded/generated hero prop or character reference.
  2. Run `kandinsky3d.image_to_3d(..., max_faces=100_000, with_texture=True)` once to store `<asset>.glb` beside the cast image.
  3. Render angle-specific views via `POST /v1/vision/mesh3d/render` (zero GPU diffusion cost — works even on CPU Workshop!):
     - Standard 4-angle reference pack (`front`, `3/4 left`, `3/4 right`, `back`) auto-attached as `<Picture 1>..<Picture 4>` for `Ref2VA` / Storyboard cast!
     - **Camera-Matched First/Last Frame (`FL2VA`)**: Pick start azimuth/elevation and end azimuth/elevation (e.g. `0° → 90°` hero orbit) to render exact geometrically consistent Start Frame and End Frame images for MiniMax H3 `FL2VA` or LTX 2.5!
  4. In **Viggle Remake**, when replacing a foreground prop/object in a shot whose camera rotates, render the replacement object at the exact yaw/pitch matching each Remake window's keyframe.
- **Estimated effort:** Medium (1–2 days; `render_turnaround` is already built and works on CPU Workshop).

### Use Case 3: Soundstage Illustrate — Hero 3D Artifact HyperFrames & True-Geometry WebGPU Sidecars
- **Existing modules:** `h3_app/soundstage/hyperframes.py`, `h3_app/soundstage/geometry/{depth.py,normal.py,regions.py,layers.py}`, `h3_app/soundstage/visual_effects.py` (`look_3d`, `dolly_focus`, `light_3d`, `env_light`), `h3_ui/soundstage/page/effects_webgpu.js`
- **Existing pain point:** Soundstage's WebGPU `look_3d` and `light_3d` rely on monocular 2.5D depth heightfields (`Depth Pro 2` / `MoGe-3`) + 3-layer RGBA cutouts (`layers.py`) with 36 px Navier-Stokes disocclusion rims. That works well for gentle `<15°` parallax, but stretches on wide orbits or rotating centerpiece objects (documentary artifacts, spacecraft, mechanical devices, explainer products).
- **Kandinsky3D integration:**
  1. **New HyperFrame Template `3d_artifact_showcase` (`motion` & transparent `hybrid`):** Soundstage HyperFrames already render deterministic seekable HTML/Canvas/WebGL bundles synchronized to the narration clock and exported frame-by-frame via Playwright (`PLAYWRIGHT_REQUIREMENT`). A textured Kandinsky3D `.glb` drops directly into a `3d_artifact_showcase` HyperFrame with timeline-driven 360° orbit, animated callout pins (`pin_x`, `pin_y`), and real PBR metallic/roughness lighting — ideal for the **Visual Documentary** and **Explainer & Data** story profiles!
  2. **SAM 3.1 → Kandinsky3D Hero Object Lift:** Soundstage already computes per-object SAM 3.1 masks (`h3_app/soundstage/geometry/regions.py`). Any masked foreground hero prop can be lifted into Kandinsky3D using its existing SAM mask (zero RMBG needed) to create a rotatable 3D cutaway or pop-out callout shot.
  3. **Exact Mesh Depth + Normal Sidecars:** Rendering orthographic/perspective depth and OpenCV view-space normals from a `.glb` directly into `encode_depthpro2_artifacts()` / `encode_moge_normal_artifacts()` format plugs straight into Soundstage's existing WebGPU `light_3d` / `env_light` shaders with razor-sharp sub-pixel geometry edges.
- **Estimated effort:** Medium–High (2–3 days for `3d_artifact_showcase` HyperFrame template + Playwright WebGL export check).

### Use Case 4: Avatar / Virtual Host Studio — 3D Collectible Busts, Headwear Props & Vidu S3 Multi-Angle Conditioning
- **Existing modules:** `h3_app/virtual_hosts/creator.py`, `h3_app/virtual_hosts/nextgen.py`, `h3_ui/avatar/page/` (`style-studio3d.webp`), `h3_app/vidu_s3/`
- **How it fits existing artifacts:**
  1. Avatar Studio already generates clean transparent RGBA portraits (`base_preview.png` in `creator.py`) and explicitly supports a **Studio 3D** visual style (`style-studio3d.webp`).
  2. One-click **"Export 3D Bust / Figurine (GLB)"** feeds `base_preview.png` straight into `kandinsky3d.image_to_3d()` (no background removal needed!). Because Kandinsky3D's CUDA repair pipeline enforces **0 non-manifold edges**, outputs are directly usable in Bambu Studio / Blender / Unity / VRChat / web viewers.
  3. **Multi-angle Avatar Reference Pack for Vidu S3 Avatar / H3:** Rendering left/right 3/4 and profile views from the textured bust gives Vidu S3 / H3 video generation stable side-angle anatomy for head turns.
- **Estimated effort:** Low–Medium (1 day; `base_preview.png` is already RGBA).

### Use Case 5: Image Studio & LTX 2.5 — 3D-Pose-Guided Generation & Camera-Orbit Control Maps
- **Existing modules:** `h3_ui/image/page.py`, `h3_app/workflows/ltx.py` (`LTX-2.5_ICLoRA_Union_Control_Distilled`), `h3_app/workflows/qwen.py`, `h3_app/workflows/flux3.py`
- **How it fits:**
  1. Generate a concept object on **Image Studio** (FLUX 3 / Qwen Image 2.1 / Ideogram 4.6 / GPT Image / Nano Banana 3) → convert to 3D via `h3-serve` → rotate to any desired composition angle → render clean RGB + depth + normal map → feed back into Image Studio I2I (for style relighting / scene compositing at that exact angle) or **LTX 2.5 Union Control** (for physically coherent 3D camera-orbit video generation driven by an exact rendered depth/normal sequence!).
- **Estimated effort:** Medium (1–2 days to add depth/normal sequence rendering to `/v1/vision/mesh3d/render`).

### Use Case 6: End-to-End `h3-serve` Single-Process Multi-Model Pipeline (Zero Idle VRAM)
- **Existing modules:** `h3_app/serve/` (`kandinsky_imagesr`, `sam31`, `kandinsky3d_geo`, `kandinsky3d_tex`, `depth_pro2`, `moge3`)
- **Architectural advantage:** Hosting Kandinsky3D inside `h3-serve` instead of a standalone ComfyUI workflow unlocks composable multi-model chains in one CUDA context with automatic `ModelSupervisor` LRU eviction and `<0.5s` pinned-RAM sleep/wake:
  ```
  Low-res still
    └─► [optional] kandinsky_imagesr (2x sharp upscale)  ──sleep──►
    └─► [if RGB]   sam31 (foreground alpha matte)        ──sleep──►
    └─►            kandinsky3d_geo (staged 2048^3 GLB)   ──sleep──►
    └─►            kandinsky3d_tex (6-view PBR GLB)      ──sleep──►
    └─►            mesh3d/render (turnaround PNGs / Media / Storyboard / Soundstage)
  ```
  Peak VRAM stays bounded to `max(stage_footprint)` (~18 GiB geo staged / ~24 GiB tex model-offload, or ~12 GiB tex sequential-offload), safely running alongside Drama 3, MiniCPM-o, and ComfyUI on RTX PRO 6000 (96 GB), H100 (80 GB), A100 (40/80 GB), or 24 GB local GPUs.

---

## 4. Recommended Implementation Roadmap

| Phase | Scope | Target Modules | User-Facing Outcome |
|---|---|---|---|
| **Phase 1 (Complete)** | Unified `h3-serve` runners, HTTP/SSE routes, native 6-view rasterizer, turnaround renderer, Studio client, weight specs, provisioning, System UI catalog | `h3_app/serve/models/kandinsky3d.py`, `routes/mesh3d.py`, `registry.py`, `h3_app/kandinsky3d.py`, `h3_workshop.py`, `h3_ui/system/page.py` | Full API & Studio client for Image→3D GLB, PBR Texture, and Turnaround rendering inside `h3-serve` |
| **Phase 2 (Next — Highest ROI)** | Media Library Finishing (`Kandinsky3D 3D Mesh + PBR`) + Ming-Image "Lift layer to 3D" + GLB download & turnaround contact sheet + "Set as" handoff | `h3_ui/media/{state,finishing,enhance_routes}.py`, `h3_ui/media/page/`, `h3_app/gallery_store.py` | One-click Image-to-3D and Layer-to-3D directly in Media Library with preview & Create handoff |
| **Phase 3** | Storyboard Cast & H3 Ref2VA/FL2VA "Build 3D Turnaround" angle picker (CPU-Workshop-compatible once `.glb` is built) | `h3_ui/storyboard/`, `h3_ui/h3/`, `h3_app/storyboard/` | Multi-angle prop & character consistency across 24-scene Storyboards and exact orbit Start/End frames |
| **Phase 4** | Soundstage `3d_artifact_showcase` HyperFrame template + SAM 3.1 hero prop lift + true-geometry depth/normal sidecars | `h3_app/soundstage/hyperframes.py`, `h3_ui/soundstage/page/` | Narration-synced 360° PBR 3D artifact reveals inside Soundstage Documentary & Explainer videos |
| **Phase 5** | Avatar Studio "Export 3D Bust (GLB)" + LTX 2.5 Union Control depth/normal orbit sequence renderer | `h3_app/virtual_hosts/`, `h3_ui/avatar/`, `h3_app/serve/routes/mesh3d.py` | 3D-printable Avatar busts and 3D-consistent camera-orbit video conditioning |

---

## 5. Constraints, Licensing & Risks

- **Hardware:** Geometry CUDA ops (`libmesh`, `libsparse`, `librope`, `librepair_ops`) require **NVIDIA SM 8.0+** (Ampere / Ada / Hopper / Blackwell) and `nvcc` on first JIT compile. On RTX 50 / RTX PRO 6000 (`sm_120`), Kandinsky3D automatically selects its fused `kandi` attention backend (`flash_attn_backend.py`) and `FlexGEMM` runs cleanly with `patch_flex_gemm_triton_kernels()`.
- **Gated checkpoints:** `ai-forever/Kandinsky3D-geo` and `ai-forever/Kandinsky3D-tex` are ungated (Apache 2.0), but `facebook/dinov3-vith16plus-pretrain-lvd1689m` is gated on Hugging Face and requires accepting Meta's terms + setting `HF_TOKEN`. `briaai/RMBG-2.0` is also gated, which we mitigate by accepting RGBA inputs, Ming-Image layers, and co-hosted `sam31` masks.
- **Native vs. Blender 6-view conditioning:** `render_six_view_native()` matches Blender's normalization, camera extrinsics, depth, position, face-normal, and cosine buffers mathematically without needing Blender 4.1.1 or OpenEXR. For pixel-exact parity with upstream Cycles EXR benchmarks (e.g., complex self-shadowed micro-geometry), setting `BLENDER_PATH` automatically switches `renderer="auto"` to Blender.
- **UV unwrap performance:** Upstream `xatlas` slows down significantly above 150k faces. Defaulting `max_faces=100_000` whenever `with_texture=True` keeps UV unwrapping fast (~5–15 s) while preserving sharp surface detail.
