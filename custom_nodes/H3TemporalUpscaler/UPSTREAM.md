Vendored from https://huggingface.co/BobMcoy/Minimax-H3-Temporal-Latent-Upscaler
at revision `633ce4dfaef977a771f8c00ae50b73b4da5e5080` (mirror:
https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler at
`240ba87c056679d1314908ba90f277f14579a32e`, v2.0.0).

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
  `MiniMaxH3TemporalVAEDecode` for TensorRT VAE compatibility, and guards
  `getattr(rlat, "ndim", 0) == 5` when scanning `minimax_refs` for CodecOPSD
  compatibility.
- Omits `MiniMaxH3FastPatch` because this application manages attention, SwiGLU
  chunking, and LoRA bypass through its own graph stack.
