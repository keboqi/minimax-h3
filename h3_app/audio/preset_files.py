"""On-disk naming and replacement of private speaker and sound presets."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from h3_app.errors import H3Error

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".webm"})
MAX_NAME_LENGTH = 64
MAX_PRESETS = 200


def normalize_preset_name(name: str, kind: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "")).strip()
    if not cleaned:
        raise H3Error(f"Name the {kind} before saving it.")
    if len(cleaned) > MAX_NAME_LENGTH or any(ord(char) < 32 for char in cleaned):
        raise H3Error(f"{kind.title()} names are 1–{MAX_NAME_LENGTH} printable characters.")
    return cleaned


def preset_folder(root: Path, name: str, fallback: str) -> Path:
    folded = name.casefold()
    digest = hashlib.sha256(folded.encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:32] or fallback
    return root / f"{slug}-{digest}"


def list_presets(root: Path, read):
    if not root.is_dir():
        return []
    presets = (read(folder) for folder in root.iterdir() if not folder.name.startswith(".") and folder.is_dir())
    return sorted((preset for preset in presets if preset is not None), key=lambda preset: preset.name.casefold())


def write_preset(folder: Path, source: Path, audio_name: str, manifest: str, metadata: dict) -> None:
    """Publish the clip and manifest together while the caller holds its store lock."""
    staging = folder.with_name(f".saving-{folder.name}-{time.time_ns()}")
    staging.mkdir(parents=True)
    try:
        shutil.copyfile(source, staging / audio_name)
        payload = {**metadata, "audio": audio_name, "saved": time.time()}
        (staging / manifest).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        backup = folder.with_name(f".replacing-{folder.name}-{time.time_ns()}")
        if folder.exists():
            folder.rename(backup)
        try:
            staging.rename(folder)
        except OSError:
            if backup.exists():
                backup.rename(folder)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
