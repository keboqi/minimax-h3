"""Stable positional API boundary; internal callers use named request values."""

from dataclasses import dataclass, replace
from h3_app.catalog import (
    DEFAULT_CODECOPSD,
    DEFAULT_CODECOPSD_DROP_RATE,
    DEFAULT_CODECOPSD_PRUNING,
    DEFAULT_CODECOPSD_VLM_DROP,
    DEFAULT_H3_ACCELERATOR_PRESET,
    DEFAULT_SILENT_ACTING,
    DEFAULT_SILENT_ACTING_STRENGTH,
    DEFAULT_TEMPORAL_LATENT_UPSCALE,
    DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
    DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS,
    H3_EDIT_SIZE_MATCH,
)
from typing import Any

GENERATION_FIELDS = (
    "mode",
    "model_profile",
    "text_encoder",
    "stage_model_offload",
    "generation_mode",
    "turbo_variant",
    "prompt",
    "first_image",
    "last_image",
    "ref_image_1",
    "ref_image_2",
    "ref_image_3",
    "ref_image_4",
    "ref_image_5",
    "ref_image_6",
    "ref_image_7",
    "ref_image_8",
    "ref_image_9",
    "ref_video_1",
    "ref_video_2",
    "ref_video_3",
    "ref_audio_1",
    "ref_audio_2",
    "ref_audio_3",
    "duration",
    "width",
    "height",
    "steps",
    "scheduler",
    "seed",
    "attention_mode",
    "sla_preset",
    "sol_tau",
    "sol_thresh_type",
    "sol_exact_mode",
    "sol_dense_steps",
    "sol_step_off",
    "sol_sink_tokens",
    "cache_mode",
    "fbcache_preset",
    "fbcache_threshold",
    "fbcache_start",
    "fbcache_end",
    "fbcache_max_hits",
    "fbcache_temporal_guard",
    "easycache_threshold",
    "easycache_start",
    "easycache_end",
    "easycache_verbose",
    "ref_image_size",
    "postprocess",
    "reuse_unchanged_inputs",
    "latent_upscale",
    "latent_upscaler_model",
    "latent_upscale_refine_steps",
    "latent_upscale_method",
    "upscale_force_offload",
    "upscale_resolution",
    "seedvr2_model",
    "ltx25_model",
    "use_int8_vae",
    "use_trt_vae",
    "image_vae",
    "result_format",
    "image_frames",
    "semantic_bridge",
    "semantic_bridge_alpha",
    "fl2va_audio_1",
    "fl2va_audio_2",
    "fl2va_audio_3",
    "encoder_small_input",
    "use_lynnreal_vae",
    "latent_upscale_refine_lora",
    "video_encoder",
    "lightvae_decoder",
    "use_sol_vae",
    "auto_megapixels",
    "image_edit_size",
    "face_refine",
    "face_refine_strength",
    "codecopsd",
    "codecopsd_pruning",
    "codecopsd_drop_rate",
    "codecopsd_vlm_drop",
    "temporal_latent_upscale",
    "temporal_latent_upscale_mode",
    "temporal_latent_upscale_steps",
    "accelerator_preset",
    "silent_acting",
    "silent_acting_strength",
    "use_crisp_vae",
)
GENERATION_COMPONENTS = (
    "mode",
    "model_profile",
    "text_encoder",
    "stage_model_offload",
    "generation_mode",
    "turbo_variant",
    "prompt",
    "first",
    "last",
    "ref_image_1",
    "ref_image_2",
    "ref_image_3",
    "ref_image_4",
    "ref_image_5",
    "ref_image_6",
    "ref_image_7",
    "ref_image_8",
    "ref_image_9",
    "ref_video_1",
    "ref_video_2",
    "ref_video_3",
    "ref_audio_1",
    "ref_audio_2",
    "ref_audio_3",
    "duration",
    "width",
    "height",
    "steps",
    "scheduler",
    "seed",
    "attention_mode",
    "sla_preset",
    "sol_tau",
    "sol_thresh_type",
    "sol_exact_mode",
    "sol_dense_steps",
    "sol_step_off",
    "sol_sink_tokens",
    "cache_mode",
    "fbcache_preset",
    "fbcache_threshold",
    "fbcache_start",
    "fbcache_end",
    "fbcache_max_hits",
    "fbcache_temporal_guard",
    "easycache_threshold",
    "easycache_start",
    "easycache_end",
    "easycache_verbose",
    "ref_size",
    "generation_postprocess",
    "reuse_unchanged_inputs",
    "latent_upscale",
    "latent_upscaler_model",
    "latent_upscale_refine_steps",
    "latent_upscale_method",
    "generation_force_offload",
    "generation_upscale_resolution",
    "generation_seedvr2_model",
    "ltx25_model",
    "use_int8_vae",
    "use_trt_vae",
    "image_vae",
    "result_format",
    "image_frames",
    "semantic_bridge",
    "semantic_bridge_alpha",
    "fl2va_audio_1",
    "fl2va_audio_2",
    "fl2va_audio_3",
    "encoder_small_input",
    "use_lynnreal_vae",
    "latent_upscale_refine_lora",
    "video_encoder",
    "lightvae_decoder",
    "use_sol_vae",
    "auto_megapixels",
    "image_edit_size",
    "face_refine",
    "face_refine_strength",
    "codecopsd",
    "codecopsd_pruning",
    "codecopsd_drop_rate",
    "codecopsd_vlm_drop",
    "temporal_latent_upscale",
    "temporal_latent_upscale_mode",
    "temporal_latent_upscale_steps",
    "accelerator_preset",
    "silent_acting",
    "silent_acting_strength",
    "use_crisp_vae",
)


@dataclass(frozen=True)
class GenerationArguments:
    values: dict[str, Any]

    @classmethod
    def from_positional(cls, args):
        # Preserve each published boundary as new optional fields are appended.
        if len(args) == GENERATION_FIELDS.index("semantic_bridge"):
            args = (*args, True, 0.10)
        if len(args) == GENERATION_FIELDS.index("fl2va_audio_1"):
            args = (*args, None, None, None)
        if len(args) == GENERATION_FIELDS.index("encoder_small_input"):
            args = (*args, False)
        if len(args) == GENERATION_FIELDS.index("use_lynnreal_vae"):
            args = (*args, False)
        if len(args) == GENERATION_FIELDS.index("latent_upscale_refine_lora"):
            args = (*args, "Same as generation")
        if len(args) == GENERATION_FIELDS.index("video_encoder"):
            args = (*args, "Original", "none")
        if len(args) == GENERATION_FIELDS.index("use_sol_vae"):
            args = (*args, False)
        if len(args) == GENERATION_FIELDS.index("auto_megapixels"):
            args = (*args, "1 MP")
        if len(args) == GENERATION_FIELDS.index("image_edit_size"):
            args = (*args, H3_EDIT_SIZE_MATCH)
        if len(args) == GENERATION_FIELDS.index("face_refine"):
            args = (*args, False, 0.4)
        if len(args) == GENERATION_FIELDS.index("codecopsd"):
            args = (
                *args,
                DEFAULT_CODECOPSD,
                DEFAULT_CODECOPSD_PRUNING,
                DEFAULT_CODECOPSD_DROP_RATE,
                DEFAULT_CODECOPSD_VLM_DROP,
            )
        if len(args) == GENERATION_FIELDS.index("temporal_latent_upscale"):
            args = (
                *args,
                DEFAULT_TEMPORAL_LATENT_UPSCALE,
                DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
                DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS,
            )
        if len(args) == GENERATION_FIELDS.index("accelerator_preset"):
            args = (*args, DEFAULT_H3_ACCELERATOR_PRESET)
        if len(args) == GENERATION_FIELDS.index("silent_acting"):
            args = (*args, DEFAULT_SILENT_ACTING, DEFAULT_SILENT_ACTING_STRENGTH)
        if len(args) == GENERATION_FIELDS.index("use_crisp_vae"):
            args = (*args, False)
        if len(args) != len(GENERATION_FIELDS):
            raise ValueError(
                f"Expected {len(GENERATION_FIELDS)} generation inputs, received {len(args)}."
            )
        return cls(dict(zip(GENERATION_FIELDS, args, strict=True)))

    @property
    def references(self):
        return {
            kind: tuple(self.values[f"ref_{kind}_{i}"] for i in range(1, count + 1))
            for kind, count in (("image", 9), ("video", 3), ("audio", 3))
        }

    def with_seed(self, seed):
        return replace(self, values={**self.values, "seed": seed})
