"""Immutable runtime paths and transport limits, loaded once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from h3_gpu import uses_pytorch_attention

from .h3_image import h3_image_prompt_path


PROMPT_SYSTEM_FILES: dict[str, str] = {
    "MiniMax H3": "prompt.txt",
    "MiniMax H3 Image": "prompt_h3_image_t2i.txt",
    "MiniMax H3 Image edit": "prompt_h3_image_edit.txt",
    "MiniMax Music 3": "prompt_music3.txt",
    "LTX-2.5": "prompt_ltx25.txt",
    "Qwen Image 2.1": "prompt_qwen_image21.txt",
    "YuE2": "prompt_yue2.txt",
    "FLUX 3 Image Klein": "prompt_flux3_t2i.txt",
    "FLUX 3 Image Klein edit": "prompt_flux3_i2i.txt",
    "MOSS-Image": "prompt_moss_image.txt",
    "Viggle Remake": "prompt_remake.txt",
    "Vidu S3 Editing": "prompt_vidu_s3_editing.txt",
    "Vidu S3 Avatar": "prompt_vidu_s3_avatar.txt",
    "Sound Stage": "prompt_soundstage.txt",
    "Sound Stage direction": "prompt_soundstage_direction.txt",
    "Sound Stage visuals": "prompt_soundstage_visuals.txt",
    "Sound Stage HyperFrame": "prompt_soundstage_hyperframe.txt",
    "Sound Stage effects": "prompt_soundstage_effects.txt",
    "Sound Stage shot effects": "prompt_soundstage_shot_effects.txt",
    "Sound Stage region grounding": "prompt_soundstage_region_grounding.txt",
    "Sound Stage guided plan": "prompt_soundstage_guided_plan.txt",
    "Sound Stage guided preserve": "prompt_soundstage_guided_preserve.txt",
    "Sound Stage guided brief": "prompt_soundstage_guided_brief.txt",
    "Sound Stage guided voices": "prompt_soundstage_guided_voices.txt",
    "Sound Stage guided direction": "prompt_soundstage_guided_direction.txt",
    "Sound Stage guided sound": "prompt_soundstage_guided_sound.txt",
    "Breeze script adapt": "prompt_breeze_script_adapt.txt",
}


@dataclass(frozen=True)
class RuntimeConfig:
    script_dir: Path
    comfy_url: str
    comfy_dir: Path
    models_config: Path
    outputs_dir: Path
    attention_backend: str = "sol"
    dense_attention_backend: str = "comfy-kitchen"
    memory_profile: str = "unknown"
    request_timeout: float = 60
    generation_timeout: float = 10800
    poll_seconds: float = 1
    gallery_limit: int = 200
    gallery_metadata_cache_limit: int = 512

    input_root: Path | None = None
    output_root: Path | None = None
    thumbnail_root: Path | None = None
    image_staging_subdir: str = ""

    @property
    def input_dir(self):
        return (
            self.input_root if self.input_root is not None else self.comfy_dir / "input"
        )

    @property
    def output_dir(self):
        return (
            self.output_root
            if self.output_root is not None
            else self.comfy_dir / "output"
        )

    @property
    def gallery_thumbnails_dir(self):
        return (
            self.thumbnail_root
            if self.thumbnail_root is not None
            else self.outputs_dir / ".gallery_thumbnails"
        )

    @property
    def workflow_dir(self):
        return self.comfy_dir / "user" / "default" / "workflows" / "LTX 2.5"

    @property
    def prompt_system_path(self):
        return self.script_dir / "prompts" / "prompt.txt"

    @property
    def prompt_systems(self):
        prompts_dir = self.script_dir / "prompts"
        systems = {
            target: prompts_dir / filename
            for target, filename in PROMPT_SYSTEM_FILES.items()
        }
        systems["MiniMax H3"] = self.prompt_system_path
        systems["MiniMax H3 Image"] = h3_image_prompt_path(root=self.script_dir)
        systems["MiniMax H3 Image edit"] = h3_image_prompt_path(True, root=self.script_dir)
        return systems

    @classmethod
    def from_environment(cls, script_dir: Path, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        script_dir = script_dir.resolve()
        candidates = [
            script_dir / "h3/ComfyUI",
            script_dir / "ComfyUI",
            Path.cwd() / "h3/ComfyUI",
            Path.cwd() / "ComfyUI",
        ]
        comfy = (
            Path(env["COMFY_DIR"]).expanduser().resolve()
            if env.get("COMFY_DIR")
            else next(
                (p.resolve() for p in candidates if (p / "main.py").is_file()),
                candidates[0].resolve(),
            )
        )
        gallery_limit = max(1, int(env.get("GRADIO_GALLERY_LIMIT", "200")))
        pytorch_attention = uses_pytorch_attention(env)
        return cls(
            script_dir,
            env.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/"),
            comfy,
            Path(env.get("MODELS_CONFIG", str(comfy.parent / "h3_models.json")))
            .expanduser()
            .resolve(),
            Path(env.get("GRADIO_OUTPUT_DIR", str(comfy.parent / "gradio_outputs")))
            .expanduser()
            .resolve(),
            env.get("SERVER_ATTENTION_BACKEND", "sla" if pytorch_attention else "sol").lower(),
            env.get("SERVER_DENSE_ATTENTION_BACKEND", "pytorch" if pytorch_attention else "comfy-kitchen").lower(),
            env.get("SERVER_MEMORY_PROFILE", "unknown").lower(),
            float(env.get("REQUEST_TIMEOUT", "60")),
            float(env.get("GENERATION_TIMEOUT", "10800")),
            float(env.get("POLL_SECONDS", "1")),
            gallery_limit,
            max(
                gallery_limit,
                int(env.get("GRADIO_GALLERY_METADATA_CACHE_LIMIT", "512")),
            ),
            thumbnail_root=(
                Path(env["H3_GALLERY_CACHE_DIR"]).expanduser().resolve()
                if env.get("H3_GALLERY_CACHE_DIR") else None
            ),
        )
