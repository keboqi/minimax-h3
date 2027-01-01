"""Static choices, limits and defaults shared by settings, workflows and the UI."""

from __future__ import annotations

from dataclasses import dataclass

from h3_app.settings import (
    BUILTIN_TURBO,
    DEFAULT_PRESET,
    DEFAULT_SILENT_ACTING_STRENGTH,
    H3_MAX_DURATION_SECONDS,
    H3_MIN_DURATION_SECONDS,
    H3_SINGLE_WINDOW_MAX_SECONDS,
    PRESETS,
    PRESET_MODEL_PROFILES,
    H3_REGENERATE_16, H3_REGENERATE_384,
    PDMD_4STEP as PDMD_4STEP_LORA, DMAD_4STEP as DMAD_4STEP_LORA, DMAD_8STEP as DMAD_8STEP_LORA,
    PIKA_FLEX, PIKA_FLEX_SIGMAS as PIKA_FLEX_SIGMAS,
    LIGHTX2V_FUSION_4STEP_FULL, LIGHTX2V_FUSION_8STEP_FULL,
    preset_settings,
    preset_vae_settings,
)
from h3_gpu import is_b300
from h3_models import (
    DEFAULT_H3_LATENT_UPSCALER_MODEL,
    DEFAULT_LTX25_MODEL,
    DEFAULT_MUSIC3_MODEL,
    DEFAULT_QWEN_IMAGE21_TEXT_ENCODER,
    DEFAULT_YUE2_MODEL,
    DEFAULT_ACE_MUSIC_FLASH_MODEL,
    MOSS_IMAGE_DMD_8STEP,
    MOSS_IMAGE_SFT_BF16,
    MOSS_IMAGE_SFT_INT8,
    MOSS_IMAGE_VAE_FULL,
    MOSS_IMAGE_VAE_SMALL,
    DEFAULT_SEEDVR2_MODEL,
    PROFILE_LABELS,
    QWEN_IMAGE21_OFFICIAL_TURBO,
    QWEN_IMAGE21_TURBO_MODES,
    SEEDVR2_MODEL_CHOICES,
)

COMFY_PROXY_PATH = "/comfyui"


UVICORN_WEBSOCKET_OPTIONS = {
    "ws": "wsproto",
    "ws_per_message_deflate": False,
}


AUTO_SOL_TOKEN_THRESHOLD = 8_192


MAX_REFERENCE_IMAGES = 9


MAX_REFERENCE_VIDEOS = 3


MAX_REFERENCE_AUDIOS = 3


STAGED_INPUT_HASH_CHUNK_BYTES = 8 * 1024 * 1024


REFERENCE_VIDEO_TRANSCODE_CACHE_VERSION = "video-v1"


GEMINI_PROMPT_MODELS = (
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
)


DEFAULT_GEMINI_PROMPT_MODEL = "gemini-3.5-flash-lite"


GEMINI_API_ROOT = "https://generativelanguage.googleapis.com"


OPENAI_PROMPT_MODELS = ("gpt-6-luna",)


# Former presets; a saved choice of one falls back to the current default.
LEGACY_OPENAI_PROMPT_MODELS = frozenset({
    "openai/gpt-5.6-luna",
    "openai/gpt-6.1-sol",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-uncensored",
    "glm-5.3-flash",
})


DEFAULT_OPENAI_PROMPT_MODEL = OPENAI_PROMPT_MODELS[0]


# Legacy name for the default OpenAI-compatible writer.
OPENAI_PROMPT_MODEL = DEFAULT_OPENAI_PROMPT_MODEL


# Optional OpenAI-compatible endpoint; the official OpenAI API is used when it is unset.
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"


OPENAI_API_ROOT = "https://api.openai.com/v1"


PROMPT_WRITER_BACKENDS = ("Local MiniMax-H3 8B", "Local (Basalt)", "Gemini", "OpenAI-compatible")


# Saved browser preferences from before the switch to an OpenAI-compatible writer.
LEGACY_PROMPT_WRITER_BACKENDS = {"Lightning AI": "OpenAI-compatible"}


DEFAULT_PROMPT_WRITER_BACKEND = "Gemini"


DEFAULT_FBCACHE_PRESET = "Fast"


DEFAULT_FBCACHE_THRESHOLD = 0.10


DEFAULT_FBCACHE_START = 0.10


DEFAULT_FBCACHE_END = 0.95


DEFAULT_FBCACHE_MAX_HITS = 2


DEFAULT_FBCACHE_TEMPORAL_GUARD = True


H3_ACCELERATOR_PRESETS = ("Balanced", "Max Speed", "Reference Cache Only")


DEFAULT_H3_ACCELERATOR_PRESET = "Balanced"


CACHE_MODE_CHOICES = ("Accelerator", "Spectrum", "FirstBlockCache", "EasyCache", "ForecastCache", "Off")


DEFAULT_ACCELERATOR = "Accelerator"


DEFAULT_SLA_PRESET = "Balanced"


SLA_PRESET_INPUTS = {
    "Fast": {
        "sparsity_ratio": 0.90,
        "block_size": "64",
        "min_seq_len": 8192,
        "dense_last_steps": 0,
        "protect_audio": True,
    },
    "Balanced": {
        "sparsity_ratio": 0.85,
        "block_size": "64",
        "min_seq_len": 8192,
        "dense_last_steps": 0,
        "protect_audio": True,
    },
    "Quality": {
        "sparsity_ratio": 0.85,
        "block_size": "64",
        "min_seq_len": 8192,
        "dense_last_steps": 1,
        "protect_audio": True,
    },
    "Spark": {
        "sparsity_ratio": 0.85,
        "block_size": "64",
        "min_seq_len": 8192,
        "dense_last_steps": 0,
        "protect_audio": True,
        "engine": "spark",
        "tail_correction": True,
    },
}


LIGHTX2V_4STEP_TURBO = "LightX2V / 4-step 768p (FL2V v1.3 · Ref2V v1.0)"


LIGHTX2V_8STEP_TURBO = "LightX2V v1.2 / 8-step 768p"


LARRY_TURBO = "Larry v4-600 EMA"


DEFAULT_TURBO = LIGHTX2V_FUSION_8STEP_FULL


# Labels saved by earlier releases, mapped to the variant that replaced them.
LEGACY_TURBO_VARIANTS = {
    "LightX2V / 4-step (FL2V 768p · Ref2V 544p)": LIGHTX2V_4STEP_TURBO,
    "LightX2V v1.0 / 8-step 768p": LIGHTX2V_8STEP_TURBO,
    "LightX2V v1.1 / 8-step 768p": LIGHTX2V_8STEP_TURBO,
    "LightX2V Turbo Fusion v1.0 / 4-step Lite r32": LIGHTX2V_FUSION_4STEP_FULL,
    "LightX2V Turbo Fusion v1.0 / 8-step Lite r32": LIGHTX2V_FUSION_8STEP_FULL,
}


RESULT_FORMATS = ("Video", "Image", "Audio")


DEFAULT_RESULT_FORMAT = RESULT_FORMATS[0]


MIN_VIDEO_BATCH_COUNT = 1


MAX_VIDEO_BATCH_COUNT = 4


DEFAULT_VIDEO_BATCH_COUNT = 1


OFFICIAL_IMAGE_VAE = "Official video VAE"


SINGLE_FRAME_IMAGE_VAE = "Single-frame 500K (experimental)"


IMAGE_VAE_CHOICES = (OFFICIAL_IMAGE_VAE, SINGLE_FRAME_IMAGE_VAE)


DEFAULT_IMAGE_VAE = OFFICIAL_IMAGE_VAE


DEFAULT_IMAGE_FRAMES = 5


MIN_IMAGE_FRAMES = 1


MAX_IMAGE_FRAMES = 20


LTX25_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


LTX25_DEFAULTS = {
    "model": DEFAULT_LTX25_MODEL,
    "mode": "Text to video",
    "duration": 5,
    "fps": 24,
    "width": 960,
    "height": 544,
    "seed": -1,
    "cfg": 1.0,
    "sampler": "euler_ancestral",
    "image_strength": 0.7,
    "middle_time": 2.5,
    "middle_strength": 0.7,
    "end_strength": 0.7,
}


MUSIC3_DEFAULTS = {
    "model": DEFAULT_MUSIC3_MODEL,
    "duration": 120,
    "seed": -1,
    "steps": 30,
    "cfg": 1.7,
    "ar_cfg": 1.7,
    "top_k": 50,
    "tiled_decode": True,
}
YUE2_DEFAULTS = {
    "model": DEFAULT_YUE2_MODEL,
    "duration": 180,
    "seed": -1,
    "mode": "full",
    "steps": 32,
    "cfg": 1.0,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 100,
    "repetition_penalty": 1.2,
    "abc_temperature": 0.7,
    "abc_top_p": 0.9,
    "abc_top_k": 30,
    "abc_repetition_penalty": 1.005,
    "abc_penalty_window": 100,
    "max_abc_tokens": 8192,
    "tiled_decode": True,
}
ACE_MUSIC_FLASH_DEFAULTS = {
    "model": DEFAULT_ACE_MUSIC_FLASH_MODEL,
    "duration": 120,
    "seed": -1,
    "mode": "abc",
    "steps": 15,
    "cfg": 1.0,
    "loop_depth": 2,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 100,
    "repetition_penalty": 1.2,
    "penalty_window": 50,
    "abc_temperature": 0.7,
    "abc_top_p": 0.9,
    "abc_top_k": 30,
    "abc_repetition_penalty": 1.005,
    "abc_penalty_window": 100,
    "max_abc_tokens": 8192,
    "tiled_decode": True,
}
QWEN_EDIT_SIZE_MATCH = "Match first image size"
QWEN_EDIT_SIZE_MAX = "Max resolution (up to 4 MP)"
QWEN_EDIT_SIZE_MANUAL = "Use width and height above"


QWEN_IMAGE21_DYNAMIC_SCHEDULER = "qwen_image21"


QWEN_IMAGE21_PRESETS = {
    "Fast": (
        "INT8 ConvRot (lower VRAM)",
        QWEN_IMAGE21_OFFICIAL_TURBO,
        QWEN_IMAGE21_TURBO_MODES[QWEN_IMAGE21_OFFICIAL_TURBO][1],
        "Off",
    ),
    "Normal": ("BF16", "Off", 25, "Spectrum (Quality)"),
    "Quality": ("BF16", "Off", 40, "Spectrum (Quality)"),
}


# Preset -> (Turbo LoRA, steps, CFG, image model, VAE). Fast trades precision
# for speed; Balanced and Quality follow OpenMOSS's CFG 3 recipe at full precision.
MOSS_IMAGE_PRESETS = {
    "Fast": (MOSS_IMAGE_DMD_8STEP, 8, 1.0, MOSS_IMAGE_SFT_INT8, MOSS_IMAGE_VAE_SMALL),
    "Balanced": ("Off", 25, 3.0, MOSS_IMAGE_SFT_BF16, MOSS_IMAGE_VAE_FULL),
    "Quality": ("Off", 50, 3.0, MOSS_IMAGE_SFT_BF16, MOSS_IMAGE_VAE_FULL),
}
DEFAULT_MOSS_IMAGE_PRESET = "Balanced" if is_b300() else "Fast"
_DEFAULT_QWEN_IMAGE21_PRESET = "Normal" if is_b300() else "Fast"


QWEN_IMAGE21_DEFAULTS = {
    "preset": _DEFAULT_QWEN_IMAGE21_PRESET,
    "turbo_variant": QWEN_IMAGE21_PRESETS[_DEFAULT_QWEN_IMAGE21_PRESET][1],
    "mode": "Text to image",
    "model": QWEN_IMAGE21_PRESETS[_DEFAULT_QWEN_IMAGE21_PRESET][0],
    "text_encoder": DEFAULT_QWEN_IMAGE21_TEXT_ENCODER,
    "width": 1024,
    "height": 1024,
    "reference_resolution": 0,
    "edit_size": QWEN_EDIT_SIZE_MATCH,
    "seed": -1,
    "steps": QWEN_IMAGE21_PRESETS[_DEFAULT_QWEN_IMAGE21_PRESET][2],
    "cfg": 1.0,
    "sampler": "euler",
    "scheduler": QWEN_IMAGE21_DYNAMIC_SCHEDULER,
    "cache_device": "auto",
    "cache_dtype": "default",
    "attention_backend": "pytorch attention",
    "accelerator": QWEN_IMAGE21_PRESETS[_DEFAULT_QWEN_IMAGE21_PRESET][3],
}


QWEN_IMAGE21_SPECTRUM_QUALITY_INPUTS = {
    # Protect the early composition and late high-frequency detail. Community
    # comparisons consistently show that Qwen 2.1 loses outlines, hair/skin
    # texture, and other micro-detail when forecasting is used too close to
    # either end of the denoising trajectory.
    "warmup_steps": 10,
    "tail_actual_steps": 8,
    "history_points": 5,
    "chebyshev_degree": 3,
    "max_consecutive_forecasts": 1,
    "ridge_lambda": 0.0001,
    "cache_device": "main_device",
    "force_actual_on_control": True,
    "debug": False,
}

QWEN_IMAGE21_SPECTRUM_EDIT_QUALITY_INPUTS = {
    **QWEN_IMAGE21_SPECTRUM_QUALITY_INPUTS,
    # Reference-conditioned edits are especially sensitive to late forecast
    # bias because it can smooth identity and source-image texture.
    "tail_actual_steps": 10,
}

QWEN_IMAGE21_SPECTRUM_PREVIEW_INPUTS = {
    "warmup_steps": 5,
    "tail_actual_steps": 2,
    "history_points": 5,
    "chebyshev_degree": 3,
    "max_consecutive_forecasts": 1,
    "ridge_lambda": 0.0001,
    "cache_device": "main_device",
    "force_actual_on_control": True,
    "debug": False,
}

LTX25_WORKFLOWS = {
    "Text / image to video — single stage": {
        "id": "t2v-i2v-single-stage",
        "filename": "LTX-2.5_T2V_I2V_Single_Stage_Distilled.json",
        "description": "The official 8-step text-to-video and start-image workflow.",
        "inputs": "Prompt and optional start image.",
        "extra_models": (),
    },
    "Text / image to video — two stage": {
        "id": "t2v-i2v-two-stage",
        "filename": "LTX-2.5_T2V_I2V_Two_Stage_Distilled.json",
        "description": "Generates low resolution, then performs a 2x latent refinement pass.",
        "inputs": "Prompt and optional start image.",
        "extra_models": ("ltx25_spatial_upscaler",),
    },
    "Audio to video — two stage": {
        "id": "audio-to-video-two-stage",
        "filename": "LTX-2.5_A2V_Two_Stage_Distilled.json",
        "description": ("Generates video synchronized to a trimmed source soundtrack."),
        "inputs": "Audio, prompt, and optional first-frame image.",
        "extra_models": ("ltx25_spatial_upscaler",),
    },
    "Text to audio": {
        "id": "text-to-audio",
        "filename": "LTX-2.5_T2A_Single_Stage_Distilled.json",
        "description": "Generates standalone audio from a text description.",
        "inputs": "Prompt, duration, and frame rate; no image or video.",
        "extra_models": (),
        "audio_only": True,
    },
    "Ingredients / reference sheet — IC-LoRA": {
        "id": "iclora-ingredients",
        "filename": "LTX-2.5_ICLoRA_Ingredients_Single_Stage_Distilled.json",
        "description": "Uses a reference sheet of characters, props, wardrobe, or locations.",
        "inputs": "Prompt and one reference-sheet image.",
        "extra_models": ("ltx25_iclora_ingredients",),
    },
    "Video to video / instant shave — IC-LoRA": {
        "id": "iclora-video-to-video",
        "filename": "LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json",
        "description": "Applies the official instant-shave edit while preserving timing and audio.",
        "inputs": "Source video, prompt, and optional start image.",
        "extra_models": ("ltx25_iclora_instant_shave",),
    },
    "Motion tracking — IC-LoRA": {
        "id": "iclora-motion-track",
        "filename": "LTX-2.5_ICLoRA_Motion_Track_Distilled.json",
        "description": "Draws sparse point tracks that control motion through the clip.",
        "inputs": "Prompt, start image, and tracks drawn in ComfyUI.",
        "extra_models": ("ltx25_iclora_motion_track",),
    },
    "Video inpaint — two stage IC-LoRA": {
        "id": "iclora-inpaint",
        "filename": "LTX-2.5_ICLoRA_Inpaint_Two_Stage_Distilled.json",
        "description": "Regenerates masked areas and blends them into a source video.",
        "inputs": "Source video, matching black/white mask video, prompt, and optional start image.",
        "extra_models": (
            "ltx25_iclora_in_outpaint",
            "ltx25_spatial_upscaler",
        ),
    },
    "Video outpaint — two stage IC-LoRA": {
        "id": "iclora-outpaint",
        "filename": "LTX-2.5_ICLoRA_Outpaint_Two_Stage_Distilled.json",
        "description": "Extends a source video beyond its original frame and refines at 2x.",
        "inputs": "Source video, target canvas/padding, prompt, and optional start image.",
        "extra_models": (
            "ltx25_iclora_in_outpaint",
            "ltx25_spatial_upscaler",
        ),
    },
    "Pose / depth / canny control — IC-LoRA": {
        "id": "iclora-union-control",
        "filename": "LTX-2.5_ICLoRA_Union_Control_Distilled.json",
        "description": "Controls generation from pose, depth, or canny guidance extracted from video.",
        "inputs": "Reference video, control type, prompt, and optional start image.",
        "extra_models": (
            "ltx25_iclora_union_control",
            "ltx25_spatial_upscaler",
        ),
    },
}


LTX25_WORKFLOW_COMMON_MODEL_KEYS = (
    "ltx25_distilled",
    "ltx25_text_encoder",
    "ltx25_video_vae",
    "ltx25_video_vae_full",
    "ltx25_audio_vae",
    "ltx25_text_enhancer",
)


MODEL_PROFILE_CHOICES = list(PROFILE_LABELS.values())


CORE_LORA_LOADER_NODE = "LoraLoaderModelOnly"


CORE_SAMPLER_NODE = "KSamplerSelect"


H3_SIGMA_SHIFT_NODE = "MiniMaxH3SigmaShift"


LARRY_TURBO_LORA_NODE = "MiniMaxH3TurboLoRA"


LARRY_TURBO_SAMPLER_NODE = "MiniMaxH3TurboSampler"


LIGHTX2V_BYPASS_LORA_NODE = "H3LightX2VBypassLoRA"


H3_LATENT_UPSCALER_NODE = "MiniMaxH3LatentUpscaleWithModel"
H3_LATENT_UPSCALER_LOADER_NODE = "H3LatentUpscaleModelLoader"

H3_TEMPORAL_UPSCALER_NODE = "MiniMaxH3TemporalUpscaler"
H3_TEMPORAL_CROP_NODE = "MiniMaxH3CropMotionWindow"
H3_TEMPORAL_SCHEDULE_NODE = "MiniMaxH3UpscaleSchedule"
H3_TEMPORAL_SAMPLER_NODE = "MiniMaxH3DMADReNoiseSampler"
H3_TEMPORAL_MERGE_NODE = "MiniMaxH3MergeMotionWindow"
H3_TEMPORAL_DECODE_NODE = "MiniMaxH3TemporalVAEDecode"
H3_TEMPORAL_REMAP_CONDITIONING_NODE = "H3TemporalRemapConditioning"

H3_TEMPORAL_UPSCALE_MODES = {
    "Adaptive 4x (recommended)": "auto_adaptive_4x (1x/2x/3x/4x)",
    "Adaptive 4x bursts (fast 10s)": "auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)",
    "Adaptive 3x": "auto_adaptive (1x/2x/3x)",
    "Auto 2x": "auto_2x",
    "Auto 4x": "auto_4x",
    "Full clip 2x": "full_2x",
    "Full clip 4x": "full_4x",
}
# Unprefixed motion modes use V3-A. Keep every dilation strategy available on V2.
H3_TEMPORAL_UPSCALE_MODES.update({
    f"V2 · {label.removesuffix(' (recommended)')}": raw
    for label, raw in H3_TEMPORAL_UPSCALE_MODES.items()
})


def temporal_upscaler_key(mode: str) -> str:
    return "h3_temporal_upscaler_4x_v2" if mode.startswith("V2 · ") else "h3_temporal_upscaler_4x_v3"


DEFAULT_TEMPORAL_LATENT_UPSCALE = False
DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE = "Adaptive 4x (recommended)"
DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS = 2
TEMPORAL_LATENT_UPSCALE_STEPS_RANGE = (1, 3)


H3_REFINEMENT_COMPILER_GUARD_NODE = "H3RefinementCompilerGuard"


H3_SEPARATE_AV_LATENT_NODE = "H3SeparateAVLatent"
H3_SOURCE_AUDIO_LATENT_NODE = "H3SourceAudioLatent"


H3_COMBINE_AV_LATENT_NODE = "H3CombineAVLatent"


H3_CONTINUATION_PREFIX_NODE = "H3ContinuationPrefix"
H3_SAVE_AV_LATENT_NODE = "H3SaveAVLatent"
H3_LOAD_AV_LATENT_NODE = "H3LoadAVLatent"
STORYBOARD_NODES = frozenset({H3_CONTINUATION_PREFIX_NODE, H3_SAVE_AV_LATENT_NODE, H3_LOAD_AV_LATENT_NODE})
# Only a scene that continues a video from Media needs it.
H3_ENCODE_AV_TAIL_NODE = "H3EncodeAVTail"
H3_TAIL_FRAMES = 73

# ComfyUI native sequential context windows for >15 s single-clip / single-scene H3 runs (#17993).
H3_CONTEXT_WINDOWS_NODE = "MiniMaxH3ContextWindows"
H3_SINGLE_WINDOW_MAX_FRAMES = 362  # frame_length(15): 17*21 + 5
H3_CONTEXT_WINDOW_LONG_FRAMES = 243  # ~10.1 s (17*14 + 5) for <= 768p canvases
H3_CONTEXT_WINDOW_COMPACT_FRAMES = 124  # ~5.2 s (17*7 + 5) for > 768p canvases / Stage-2 refinement
H3_CONTEXT_WINDOW_PIXEL_THRESHOLD = 1_100_000
H3_CONTEXT_WINDOW_OVERLAP_FRAMES = 39  # 17*2 + 5
H3_CONTEXT_WINDOW_CARRY_FRAMES = 5  # 17*0 + 5 (2 video latents; audio overlap held in full)
H3_CONTEXT_WINDOW_FUSE_METHOD = "pyramid"


H3_SINGLE_FRAME_VAE_LOADER_NODE = "H3SingleFrameVAELoader"


H3_IMAGE_SLICES_NODE = "H3VideoLatentSlicesToBatch"


H3_STAGE_OFFLOAD_NODE = "H3StageModelOffload"


H3_SEMANTIC_BRIDGE_NODE = "H3SemanticBridge"
H3_CODECOPSD_ENCODE_NODE = "CodecOPSDRef2VAEncode"
H3_CODECOPSD_LORA_NODE = "CodecOPSDLoRA"
CODECOPSD_PRUNING_CHOICES = ("default", "priority", "threshold")
CODECOPSD_DROP_RATE_RANGE = (5, 95)
DEFAULT_CODECOPSD = True
DEFAULT_CODECOPSD_PRUNING = "default"
DEFAULT_CODECOPSD_DROP_RATE = 66
DEFAULT_CODECOPSD_VLM_DROP = True
DEFAULT_SILENT_ACTING = False
SILENT_ACTING_STRENGTH_RANGE = (0.0, 2.0)


H3_CONDITIONING_CACHE_NODE = "H3ConditioningCache"


H3_STAGE_OFFLOAD_POLICY_NODE = "H3StageOffloadPolicy"


H3_NVENC_SAVE_NODE = "H3SaveVideoNVENC"


H3_LATENT_UPSCALE_SCALE = 2.0


H3_LATENT_UPSCALE_STANDARD = "Full-frame refinement"


H3_REGENERATE_MODELS = {
    H3_REGENERATE_16: "h3_regenerate_refiner_16",
    H3_REGENERATE_384: "h3_regenerate_refiner_384",
}
H3_REFINEMENT = "H3 refinement"
H3_REGENERATE_SIGMAS = "0.909375, 0.857143, 0.666667, 0"


H3_LATENT_UPSCALE_METHODS = (
    H3_LATENT_UPSCALE_STANDARD,
    *H3_REGENERATE_MODELS,
)


SOL_ATTENTION_NODE = "MiniMaxH3MemoryEfficientSolAttentionPatch"


SAGE_ATTENTION_NODE = "PathchSageAttentionKJ"


SLA_ATTENTION_NODE = "H3SLAAttention"
VEDA_ATTENTION_NODE = "VedaSparseAttention"


FUSED_MODULATION_NODE = "MiniMaxH3FusedModulation"


CHUNK_FEED_FORWARD_NODE = "MiniMaxH3ChunkFeedForward"


H3_ACCELERATOR_NODE = "MiniMaxH3Accelerator"


SEEDVR2_UPSCALE = "SeedVR2 2x"
RELAYVSR_2X = "RelayVSR 2x"
RELAYVSR_4X = "RelayVSR 4x"
RELAYVSR_OPTIONS = {RELAYVSR_2X: 2, RELAYVSR_4X: 4}
RELAYVSR_MAX_OUTPUT_SIDE = 8192

RECAVSR_2X = "ReCaVSR 2x"
RECAVSR_4X = "ReCaVSR 4x"
RECAVSR_2X_BF16 = "ReCaVSR 2x (BF16)"
RECAVSR_4X_BF16 = "ReCaVSR 4x (BF16)"
RECAVSR_OPTIONS = {
    RECAVSR_2X: 2,
    RECAVSR_4X: 4,
    RECAVSR_2X_BF16: 2,
    RECAVSR_4X_BF16: 4,
}
RECAVSR_BF16_OPTIONS = frozenset({RECAVSR_2X_BF16, RECAVSR_4X_BF16})
DEFAULT_RECAVSR_OPTION = RECAVSR_4X_BF16 if is_b300() else RECAVSR_4X
RECAVSR_MAX_OUTPUT_SIDE = 8192

KANDINSKY_VSR_2X = "Kandinsky VSR 2x"
KANDINSKY_VSR_225X = "Kandinsky VSR 2.25x"
KANDINSKY_VSR_4X = "Kandinsky VSR 4x"
KANDINSKY_VSR_OPTIONS = {
    KANDINSKY_VSR_2X: "2x",
    KANDINSKY_VSR_225X: "2.25x",
    KANDINSKY_VSR_4X: "4x",
}
KANDINSKY_VSR_SCALES = {
    KANDINSKY_VSR_2X: 2.0,
    KANDINSKY_VSR_225X: 2.25,
    KANDINSKY_VSR_4X: 4.0,
}
KANDINSKY_VSR_MAX_OUTPUT_SIDE = 8192

KANDINSKY_IMAGESR_1X = "Kandinsky ImageSR 1x"
KANDINSKY_IMAGESR_2X = "Kandinsky ImageSR 2x"
KANDINSKY_IMAGESR_4X = "Kandinsky ImageSR 4x"
KANDINSKY_IMAGESR_OPTIONS = {
    KANDINSKY_IMAGESR_1X: 1,
    KANDINSKY_IMAGESR_2X: 2,
    KANDINSKY_IMAGESR_4X: 4,
}
KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE = 8192
KANDINSKY_IMAGESR_DEFAULT_CREATIVITY = 4

UNLIMITED_SVG = "Unlimited-SVG"
UNLIMITED_SVG_DEFAULT_TEMPERATURE = 0.0
UNLIMITED_SVG_MAX_TEMPERATURE = 1.0

KANDINSKY3D_3D = "Kandinsky3D Image to 3D (GLB)"
KANDINSKY3D_FACE_PRESETS: dict[str, int] = {
    "simple_object": 16_000,
    "standard_prop": 36_000,
    "complex_character": 64_000,
    "high_detail": 100_000,
}
KANDINSKY3D_FACE_PRESET_LABELS: tuple[tuple[str, str, int | None], ...] = (
    ("simple_object", "Simple object · 16k faces", 16_000),
    ("standard_prop", "Standard prop · 36k faces", 36_000),
    ("complex_character", "Complex character · 64k faces", 64_000),
    ("high_detail", "Hero sculpt · 100k faces", 100_000),
    ("custom", "Custom face count", None),
)
KANDINSKY3D_DEFAULT_FACE_PRESET = "standard_prop"
KANDINSKY3D_DEFAULT_MAX_FACES = KANDINSKY3D_FACE_PRESETS[KANDINSKY3D_DEFAULT_FACE_PRESET]
KANDINSKY3D_MIN_FACES = 2_000
KANDINSKY3D_MAX_FACES = 250_000
KANDINSKY3D_BACKGROUND_MODES = ("auto", "clean_bg", "alpha", "sam31", "rmbg")
KANDINSKY3D_DEFAULT_BACKGROUND_MODE = "auto"


LTX25_UPSCALE = "LTX-2.5 IC-LoRA 2x"
LTX25_TILED_UPSCALE = "LTX-2.5 Tiled Upscale"
LTX25_DECOMPRESSION = "LTX-2.5 IC-LoRA Decompression"
LTX25_DEBLUR = "LTX-2.5 IC-LoRA Deblur"
LTX25_CQ_ENHANCER = "LTX-2.5 CQ Video Enhancer V2"
LTX25_CQ_VIDEO_RANK128 = "LTX-2.5 CQ Video Enhancer (Rank 128)"
LTX25_CQ_VIDEO_ENHANCERS = {LTX25_CQ_ENHANCER, LTX25_CQ_VIDEO_RANK128}
LTX25_CQ_IMAGE_ENHANCER = "LTX-2.5 CQ Image Enhancer"
LTX25_REFINE_DETAILS = "LTX-2.5 IC-LoRA Refine Details"
LTX25_RESTORE = "LTX-2.5 IC-LoRA Restore"
LTX25_SDR_TO_HDR = "LTX-2.5 IC-LoRA SDR to HDR"
LTX25_POSTPROCESS_MODELS = {
    LTX25_UPSCALE: "ltx25_pixel_upscaler_x2",
    LTX25_TILED_UPSCALE: "ltx25_refine_details",
    LTX25_DECOMPRESSION: "ltx25_decompression",
    LTX25_DEBLUR: "ltx25_deblur",
    LTX25_CQ_ENHANCER: "ltx25_cq_video_enhancer_v2",
    LTX25_CQ_VIDEO_RANK128: "ltx25_cq_video_enhancer_rank128",
    LTX25_REFINE_DETAILS: "ltx25_refine_details",
    LTX25_RESTORE: "ltx25_restore",
    LTX25_SDR_TO_HDR: "ltx25_sdr_to_hdr",
}
LTX25_RESTORATION_OPTIONS = {
    LTX25_DECOMPRESSION,
    LTX25_DEBLUR,
    LTX25_CQ_ENHANCER,
    LTX25_CQ_VIDEO_RANK128,
    LTX25_REFINE_DETAILS,
    LTX25_RESTORE,
}
LTX25_SAME_RESOLUTION_OPTIONS = LTX25_RESTORATION_OPTIONS | {LTX25_SDR_TO_HDR}


LTX25_UPSCALE_OPTIONS = {LTX25_UPSCALE, LTX25_TILED_UPSCALE}
COMFY_UPSCALE_OPTIONS = (
    {SEEDVR2_UPSCALE, H3_REFINEMENT}
    | LTX25_UPSCALE_OPTIONS
    | set(H3_REGENERATE_MODELS)
    | set(RELAYVSR_OPTIONS)
    | set(RECAVSR_OPTIONS)
    | set(KANDINSKY_VSR_OPTIONS)
)


COMFY_POSTPROCESS_OPTIONS = COMFY_UPSCALE_OPTIONS | LTX25_SAME_RESOLUTION_OPTIONS
AI_POSTPROCESS_OPTIONS = COMFY_POSTPROCESS_OPTIONS


POSTPROCESS_OPTIONS = [
    SEEDVR2_UPSCALE,
    *RELAYVSR_OPTIONS,
    *RECAVSR_OPTIONS,
    *KANDINSKY_VSR_OPTIONS,
    H3_REFINEMENT,
    LTX25_UPSCALE,
    LTX25_TILED_UPSCALE,
    LTX25_DECOMPRESSION,
    LTX25_DEBLUR,
    LTX25_CQ_ENHANCER,
    LTX25_CQ_VIDEO_RANK128,
    LTX25_REFINE_DETAILS,
    LTX25_RESTORE,
    LTX25_SDR_TO_HDR,
    "48 fps interpolation",
]


GENERATION_POSTPROCESS_OPTIONS = [
    "None",
    RECAVSR_4X,
    RECAVSR_2X,
    RECAVSR_4X_BF16,
    RECAVSR_2X_BF16,
    SEEDVR2_UPSCALE,
    *H3_REGENERATE_MODELS,
    LTX25_UPSCALE,
    LTX25_TILED_UPSCALE,
]


UPSCALE_RESOLUTION_PRESETS = {
    "1280 × 1280": (1280, 1280),
    "1920 × 1920": (1920, 1920),
    "2560 × 2560": (2560, 2560),
    "3840 × 3840": (3840, 3840),
}


DEFAULT_UPSCALE_RESOLUTION = "1920 × 1920"


INPUT_IMAGE_UPSCALE_SLOTS = (
    "First frame",
    "Last frame",
    *(f"Picture {index}" for index in range(1, MAX_REFERENCE_IMAGES + 1)),
)

DEFAULT_INPUT_IMAGE_UPSCALE_MODEL = KANDINSKY_IMAGESR_4X
KANDINSKY_IMAGESR_FLASH_2X = "Kandinsky ImageSR Flash 2x"
KANDINSKY_IMAGESR_FLASH_4X = "Kandinsky ImageSR Flash 4x"
INPUT_IMAGE_KANDINSKY_SCALES = {
    KANDINSKY_IMAGESR_4X: 4,
    KANDINSKY_IMAGESR_2X: 2,
    KANDINSKY_IMAGESR_FLASH_4X: 4,
    KANDINSKY_IMAGESR_FLASH_2X: 2,
}
INPUT_IMAGE_KANDINSKY_OPTIONS = tuple(INPUT_IMAGE_KANDINSKY_SCALES)
INPUT_IMAGE_UPSCALE_MODELS = (*INPUT_IMAGE_KANDINSKY_OPTIONS, *SEEDVR2_MODEL_CHOICES)


INPUT_IMAGE_FRAME_PRESETS = {
    "1280 × 1280": (1280, 1280),
    "1920 × 1920": (1920, 1920),
    "3840 × 3840": (3840, 3840),
    "Custom": None,
}


DEFAULT_INPUT_IMAGE_FRAME_PRESET = "1920 × 1920"


@dataclass(frozen=True)
class TurboSpec:
    steps: int
    strength: float
    lora_attr: str
    ref_lora_attr: str
    custom_nodes: bool = False
    builtin: bool = False


TURBO_SETTINGS = {
    LARRY_TURBO: TurboSpec(
        steps=6,
        strength=1.0,
        lora_attr="larry_turbo_lora",
        ref_lora_attr="larry_turbo_ref_lora",
        custom_nodes=True,
    ),
    LIGHTX2V_4STEP_TURBO: TurboSpec(
        steps=4,
        strength=1.0,
        lora_attr="turbo_lora",
        ref_lora_attr="turbo_ref_lora",
    ),
    LIGHTX2V_8STEP_TURBO: TurboSpec(
        steps=8,
        strength=1.0,
        lora_attr="turbo_8step_lora",
        ref_lora_attr="turbo_8step_ref_lora",
    ),
}


SAME_REFINEMENT_LORA = "Same as generation"
PDMD_REFINEMENT_SETTINGS = {
    PDMD_4STEP_LORA: TurboSpec(4, 1.0, "pdmd_4step_lora", "pdmd_4step_lora"),
}
STANDARD_TURBO_LORA_SETTINGS = {
    **PDMD_REFINEMENT_SETTINGS,
    DMAD_4STEP_LORA: TurboSpec(4, 1.0, "dmad_4step_lora", "dmad_4step_lora"),
    DMAD_8STEP_LORA: TurboSpec(8, 1.0, "dmad_8step_lora", "dmad_8step_lora"),
    PIKA_FLEX: TurboSpec(6, 1.0, "pika_flex_fl2va_lora", "pika_flex_ref2va_lora"),
}
LIGHTX2V_FUSION_TURBO_SETTINGS = {
    LIGHTX2V_FUSION_4STEP_FULL: TurboSpec(
        4, 1.0, "turbo_fusion_4step_full_lora", "turbo_fusion_4step_full_lora",
    ),
    LIGHTX2V_FUSION_8STEP_FULL: TurboSpec(
        8, 1.0, "turbo_fusion_8step_full_lora", "turbo_fusion_8step_full_lora",
    ),
}
BUILTIN_TURBO_SETTINGS = {
    BUILTIN_TURBO: TurboSpec(
        8, 1.0, "", "", builtin=True,
    ),
}
TURBO_SETTINGS.update(STANDARD_TURBO_LORA_SETTINGS)
TURBO_SETTINGS.update(LIGHTX2V_FUSION_TURBO_SETTINGS)
REFINEMENT_LORA_SETTINGS = dict(TURBO_SETTINGS)
REFINEMENT_LORA_CHOICES = (SAME_REFINEMENT_LORA, *REFINEMENT_LORA_SETTINGS)
TURBO_SETTINGS.update(BUILTIN_TURBO_SETTINGS)


SAMPLING_PRESET_TEXT_ENCODERS = {name: settings.text_encoder for name, settings in PRESETS.items()}
_DEFAULT_SAMPLING = preset_settings(DEFAULT_PRESET, "Turbo")


UI_DEFAULTS = {
    "mode": "Text to video",
    "result_format": DEFAULT_RESULT_FORMAT,
    "image_vae": DEFAULT_IMAGE_VAE,
    "image_frames": DEFAULT_IMAGE_FRAMES,
    "model_profile": PRESET_MODEL_PROFILES[DEFAULT_PRESET],
    "text_encoder": _DEFAULT_SAMPLING.text_encoder,
    "stage_model_offload": _DEFAULT_SAMPLING.stage_model_offload,
    "encoder_small_input": _DEFAULT_SAMPLING.encoder_small_input,
    "semantic_bridge": True,
    "semantic_bridge_alpha": 0.10,
    "codecopsd": DEFAULT_CODECOPSD,
    "codecopsd_pruning": DEFAULT_CODECOPSD_PRUNING,
    "codecopsd_drop_rate": DEFAULT_CODECOPSD_DROP_RATE,
    "codecopsd_vlm_drop": DEFAULT_CODECOPSD_VLM_DROP,
    "silent_acting": DEFAULT_SILENT_ACTING,
    "silent_acting_strength": DEFAULT_SILENT_ACTING_STRENGTH,
    "reuse_unchanged_inputs": True,
    **preset_vae_settings(DEFAULT_PRESET),
    "generation_mode": "Turbo",
    "turbo_variant": _DEFAULT_SAMPLING.turbo_variant,
    "duration": 5,
    "width": 1376,
    "height": 768,
    "steps": _DEFAULT_SAMPLING.steps,
    "scheduler": _DEFAULT_SAMPLING.scheduler,
    "seed": -1,
    "attention_mode": _DEFAULT_SAMPLING.attention_mode,
    "sla_preset": _DEFAULT_SAMPLING.sla_preset,
    "sol_tau": _DEFAULT_SAMPLING.sol_tau,
    "sol_thresh_type": _DEFAULT_SAMPLING.sol_thresh_type,
    "sol_exact_mode": _DEFAULT_SAMPLING.sol_exact_mode,
    "sol_dense_steps": _DEFAULT_SAMPLING.sol_dense_steps,
    "cache_mode": DEFAULT_ACCELERATOR,
    "accelerator_preset": DEFAULT_H3_ACCELERATOR_PRESET,
    "fbcache_preset": DEFAULT_FBCACHE_PRESET,
    "fbcache_threshold": DEFAULT_FBCACHE_THRESHOLD,
    "fbcache_start": DEFAULT_FBCACHE_START,
    "fbcache_end": DEFAULT_FBCACHE_END,
    "fbcache_max_hits": DEFAULT_FBCACHE_MAX_HITS,
    "fbcache_temporal_guard": DEFAULT_FBCACHE_TEMPORAL_GUARD,
    "easycache_threshold": 0.10,
    "easycache_start": 0.15,
    "easycache_end": 0.85,
    "easycache_verbose": False,
    "ref_image_size": "match",
    "latent_upscale": True,
    "latent_upscaler_model": DEFAULT_H3_LATENT_UPSCALER_MODEL,
    "latent_upscale_refine_steps": 2,
    "latent_upscale_refine_lora": SAME_REFINEMENT_LORA,
    "latent_upscale_method": H3_LATENT_UPSCALE_STANDARD,
    "temporal_latent_upscale": DEFAULT_TEMPORAL_LATENT_UPSCALE,
    "temporal_latent_upscale_mode": DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
    "temporal_latent_upscale_steps": DEFAULT_TEMPORAL_LATENT_UPSCALE_STEPS,
    "postprocess": "None",
    "seedvr2_model": DEFAULT_SEEDVR2_MODEL,
    "upscale_force_offload": False,
    "face_refine": False,
    "face_refine_strength": 0.4,
}
FACE_REFINE_STRENGTH_RANGE = (0.2, 0.6)


SPECTRUM_DEFAULT_INPUTS = {
    "enabled": True,
    "blend_weight": 0.50,
    "degree": 1,
    "ridge_lambda": 0.10,
    "window_size": 2.0,
    "flex_window": 0.75,
    "warmup_steps": 1,
    "tail_actual_steps": 1,
    "max_history": 8,
    "debug": False,
    "history_storage": "system_ram",
    "bootstrap_first_forecast": True,
    "anchor_residual_feedback": False,
    "selective_rollback_correction": False,
    "offline_smoothing_replay": True,
    "audio_blend_weight": 0.0,
    # Spectrum separates the unbounded replay archive from the capped
    # causal history. Keep all replay anchors in host RAM unless a workflow
    # explicitly opts into the higher-VRAM path.
    "offline_archive_storage": "system_ram",
    # v0.2.7 keeps legacy behavior when model-aware forecasting is off. Make
    # that compatibility policy explicit instead of relying on the node default.
    "model_aware_mode": "off",
    "model_aware_risk_threshold": 0.65,
}


NATIVE_PIXEL_CAP = 768 * 1344


AUTO_RESOLUTION_MEGAPIXEL_PRESETS = {
    "1 MP": 1_000_000 - 1,
    "2 MP": 2_000_000 - 1,
    "4 MP": 4_000_000 - 1,
    "8 MP": 8_000_000 - 1,
}


DEFAULT_AUTO_RESOLUTION_MEGAPIXELS = _DEFAULT_SAMPLING.auto_megapixels


# How H3 sizes an image edit from its first frame. Match stops at the largest cap.
H3_EDIT_SIZE_MATCH = "Match first image size"
H3_EDIT_SIZE_CAP = "Scale to the start-frame cap"
H3_EDIT_SIZE_MAX_PIXELS = AUTO_RESOLUTION_MEGAPIXEL_PRESETS["8 MP"]
# The Image workspace's H3 edit choices; the manual choice is QWEN_EDIT_SIZE_MANUAL.
H3_IMAGE_EDIT_SIZE_MAX = "Max resolution (up to 8 MP)"
# Pruna recommends 8 MP for generation (2912×2912 square) and 4 or 8 MP for edits.
H3_IMAGE_4M_RESOLUTION_PRESETS = (
    "4M · 1:1 · 2048×2048", "4M · 4:3 · 2304×1728", "4M · 3:2 · 2496×1664", "4M · 16:9 · 2720×1536",
    "4M · 3:4 · 1728×2304", "4M · 2:3 · 1664×2496", "4M · 9:16 · 1536×2720",
)
H3_IMAGE_8M_RESOLUTION_PRESETS = (
    "8M · 1:1 · 2912×2912", "8M · 4:3 · 3360×2528", "8M · 3:2 · 3552×2368", "8M · 16:9 · 3872×2176",
    "8M · 3:4 · 2528×3360", "8M · 2:3 · 2368×3552", "8M · 9:16 · 2176×3872",
)


# Set on a job after a canvas transform: its derived frame is already the size.
EXACT_CANVAS_MEGAPIXELS = "Exact canvas"


AUTO_RESOLUTION_PIXEL_CAP = AUTO_RESOLUTION_MEGAPIXEL_PRESETS[
    DEFAULT_AUTO_RESOLUTION_MEGAPIXELS
]


DRAFT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1:1 · 768×768": (768, 768),
    "16:9 · 1376×768": (1376, 768),
    "9:16 · 768×1376": (768, 1376),
    "4:3 · 1024×768": (1024, 768),
    "3:4 · 768×1024": (768, 1024),
    "4:5 · 768×960": (768, 960),
    "5:4 · 960×768": (960, 768),
    "21:9 · 1792×768": (1792, 768),
    "9:21 · 768×1792": (768, 1792),
}


FAST_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1:1 · 1088×1088": (1088, 1088),
    "16:9 · 1920×1088": (1920, 1088),
    "9:16 · 1088×1920": (1088, 1920),
    "4:3 · 1440×1088": (1440, 1088),
    "3:4 · 1088×1440": (1088, 1440),
    "4:5 · 1088×1344": (1088, 1344),
    "5:4 · 1344×1088": (1344, 1088),
    "21:9 · 2528×1088": (2528, 1088),
    "9:21 · 1088×2528": (1088, 2528),
}


LARGE_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1:1 · 1440×1440": (1440, 1440),
    "16:9 · 2560×1440": (2560, 1440),
    "9:16 · 1440×2560": (1440, 2560),
    "4:3 · 1920×1440": (1920, 1440),
    "3:4 · 1440×1920": (1440, 1920),
    "4:5 · 1440×1792": (1440, 1792),
    "5:4 · 1792×1440": (1792, 1440),
    "21:9 · 3360×1440": (3360, 1440),
    "9:21 · 1440×3360": (1440, 3360),
}


RESOLUTION_TIERS: dict[str, dict[str, tuple[int, int]]] = {
    "draft": DRAFT_RESOLUTIONS,
    "fast": FAST_RESOLUTIONS,
    "large": LARGE_RESOLUTIONS,
}


VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".mkv", ".gif"})


AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac", ".ogg", ".m4a"})


IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
SVG_EXTENSIONS = frozenset({".svg"})
MODEL_3D_EXTENSIONS = frozenset({".glb"})
MEDIA_IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | SVG_EXTENSIONS | MODEL_3D_EXTENSIONS
LAYER_STAGING = "ming_layer_staging"
LAYER_DECOMPOSITION = "Layer decomposition"
