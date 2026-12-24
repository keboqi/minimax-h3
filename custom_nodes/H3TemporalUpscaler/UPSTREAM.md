Vendored from https://huggingface.co/BobMcoy/Minimax-H3-Temporal-Latent-Upscaler
at revision `633ce4dfaef977a771f8c00ae50b73b4da5e5080`, with targeted upstream updates
ported from https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler through
`115f43b05de0a23580181635d12a282ad0f52548` (2026-12-19; earlier baseline v2.0.0 at
`240ba87c056679d1314908ba90f277f14579a32e`, mirror `BobMcoy/Minimax-H3-Temporal-Latent-Upscaler`
at `884061df4782`).

Ported upstream improvements (2026-12-20):
- `temporal_checkpoint.py`: `TaoMateSpatialLatentUpscaler`, `_TaoMateSpatialResidual`,
  `_taomate_conv3d`, and `spatial_residual.depthwise.weight` detection in `load_resizer()`.
- `__init__.py`: `_step_motion_scores` hard-cut and camera-shake filter, updated
  `_auto_block_metrics` / `_auto_motion_windows` / `_auto_adaptive_block_dilations`
  (with `max_avg_dilation` budget trimming), `auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)`,
  `spatial_scale` max `4.0`, optional `ref_image_3` + HD Ref2V re-encoding,
  `taomate_2step` / `openregen_ic_2step` / `openregen_ic_up3` schedule presets, and
  Sol-H3-VAE 1080p/2K tight-VRAM block-sizing OOM guard.

On 2026-12-24, updated `temporal_checkpoint.py` to upstream
`6776c5bccf16c1fb359e79e1a67c176c5f707183` for V3-A, retaining the local node
wrapper and memory guards. V3-A uses
`minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors` from the same
weight repository at `527521d7964e8741592340f2eac091414b8b1ef3` (CC BY-NC 4.0).
V2 remains selectable. The application does not provision the experimental RF model.

Model weights are NOT part of this directory; the V2 temporal upscaler checkpoint
(`minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors`, derived from
George0667/MiniMax_Temporal_Upscaler under CC BY-NC 4.0) is downloaded on demand
from https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x at revision
`1a45812b8598d7225fb18dcf9e7a13def7aff59a` into `ComfyUI/models/h3_temporal_models/`.

The adapted LBH 3D upscaler backbone in `temporal_checkpoint.py` is licensed under
the LBH MIT license (`LICENSE-MIT.txt`).

Local changes in `__init__.py`:
- Adds `H3TemporalRemapConditioning` so Pass 3 (this app's existing native 2x
  spatial latent upscaler and refinement pass) remaps full-resolution
  `minimax_keyframes` (`resolved_frame_index`) onto the dilated `hold_map` clock
  without re-encoding `first_frame` / `last_frame`.
- Pops any stale `noise_mask` on a shallow copy in `MiniMaxH3MergeMotionWindow`
  even on uncropped (`full_*` or calm passthrough) clips so downstream
  `H3SeparateAVLatent` / `H3CombineAVLatent` never carry a half-resolution mask
  into Pass-3 spatial refinement.
- Guards `getattr(vae, "patcher", None) is not None` in
  `MiniMaxH3TemporalVAEDecode` and `MiniMaxH3TemporalUpscaler` for TensorRT VAE
  compatibility, and guards `getattr(rlat, "ndim", 0) == 5` when scanning
  `minimax_refs` for CodecOPSD compatibility.
- Omits `MiniMaxH3FastPatch` and the `comfy.sd.load_bypass_lora_for_models`
  monkey-patch because this application manages attention, SwiGLU chunking, and
  LoRA bypass through its own graph stack.
