"""Unified Sound Effects (SFX & Ambient Beds) service powered by Stable Audio 3 Medium."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Callable
import uuid

from h3_app import stable_audio
from h3_app.errors import H3Error

MAX_SFX_SECONDS = stable_audio.MAX_DURATION_SECONDS
DEFAULT_SFX_SECONDS = stable_audio.DEFAULT_DURATION_SECONDS


@dataclass(frozen=True)
class SoundEffectTake:
    audio_path: Path | None
    description: str
    duration_seconds: int
    role: str = "cue"  # "cue" | "bed"
    error: str = ""


def generate_sfx_takes(
    description: str,
    duration_seconds: int | float = DEFAULT_SFX_SECONDS,
    *,
    variations: int = 1,
    role: str = "cue",
    publish_to_gallery: bool = True,
    runtime,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
) -> list[SoundEffectTake]:
    """Generate 1–4 sound effect or ambient bed clips via Stable Audio 3 Medium."""
    cleaned, seconds = stable_audio.validate_sound_inputs(description, duration_seconds)
    count = max(1, min(4, int(variations or 1)))
    normalized_role = "bed" if str(role or "").strip().lower() == "bed" else "cue"

    raw_results = stable_audio.generate_sound_results(
        [(cleaned, seconds) for _ in range(count)],
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
    )

    gallery_dir = Path(runtime.output_dir) / "audio"
    if publish_to_gallery:
        gallery_dir.mkdir(parents=True, exist_ok=True)

    takes: list[SoundEffectTake] = []
    for path, error in raw_results:
        if path is not None and path.is_file() and not error:
            final_path = path
            if publish_to_gallery:
                published = gallery_dir / f"sfx_{normalized_role}_{uuid.uuid4().hex[:10]}.wav"
                shutil.copyfile(path, published)
                path.unlink(missing_ok=True)
                final_path = published
            takes.append(SoundEffectTake(final_path, cleaned, seconds, normalized_role))
        else:
            takes.append(SoundEffectTake(None, cleaned, seconds, normalized_role, error or "No audio generated."))

    if all(t.audio_path is None for t in takes):
        first_err = next((t.error for t in takes if t.error), "Stable Audio 3 Medium returned no audio.")
        raise H3Error(first_err)
    return takes


__all__ = [
    "DEFAULT_SFX_SECONDS",
    "MAX_SFX_SECONDS",
    "SoundEffectTake",
    "generate_sfx_takes",
]
