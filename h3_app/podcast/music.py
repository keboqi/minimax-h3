"""Content-based background music helpers for Podcast Studio (Track 4)."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from typing import Any
from uuid import uuid4

from h3_app.audio import background_music as bgm_store
from h3_app.audio import music as audio_music
from h3_app.audio.preset_files import AUDIO_SUFFIXES
from h3_app.errors import H3Error

from .schema import resolve_project_file


def extract_podcast_music_content(project: dict[str, Any]) -> tuple[str, str]:
    """Build `(title, content_summary)` from a podcast project's topic, hosts, and chapters."""
    title = str(project.get("title") or "Untitled Podcast").strip()
    parts: list[str] = []
    lang = str(project.get("language") or "auto").strip()
    if lang and lang != "auto":
        parts.append(f"Language: {lang}")

    topic = str(project.get("topic_or_draft") or "").strip()
    if topic:
        parts.append(f"Episode topic & brief:\n{topic}")

    speakers = project.get("speakers") if isinstance(project.get("speakers"), dict) else {}
    host_lines: list[str] = []
    for role, label in (("host_a", "Host A"), ("host_b", "Host B")):
        spk = speakers.get(role) if isinstance(speakers.get(role), dict) else {}
        name = str(spk.get("name") or label).strip()
        style = str(spk.get("speaking_style") or "").strip()
        if style:
            host_lines.append(f"- {name}: {style[:220]}")
    if host_lines:
        parts.append("Hosts:\n" + "\n".join(host_lines))

    scene_lines: list[str] = []
    for idx, sc in enumerate(project.get("scenes") or [], start=1):
        if not isinstance(sc, dict):
            continue
        sc_title = str(sc.get("title") or f"Chapter {idx}").strip()
        beats = [
            str(item.get("text") or "").strip()
            for item in (sc.get("display_script") or [])
            if isinstance(item, dict) and str(item.get("text") or "").strip()
        ]
        cues = sc.get("haru_cues") if isinstance(sc.get("haru_cues"), dict) else {}
        sit = str(cues.get("situation_a") or cues.get("situation_b") or "").strip()
        block = [f"Chapter {idx}: {sc_title}"]
        if beats:
            block.append("  Beats: " + " | ".join(beats[:6]))
        elif sit:
            block.append(f"  Context: {sit[:360]}")
        scene_lines.append("\n".join(block))
    if scene_lines:
        parts.append("Chapters:\n" + "\n".join(scene_lines))

    content = "\n\n".join(parts).strip()
    if not content:
        raise H3Error("Add a topic, draft, or chapter script in Step 1 before generating background music.")
    return title, content


def resolve_project_music_file(project_dir: Path, project: dict[str, Any]) -> Path | None:
    """Return the resolved project music audio path if attached and present on disk."""
    music_bus = project.get("music_bus") if isinstance(project.get("music_bus"), dict) else {}
    rel = str(music_bus.get("file") or "").strip()
    if not rel:
        return None
    try:
        path = resolve_project_file(project_dir, rel)
    except H3Error:
        return None
    return path if path.is_file() else None


def attach_music_file_to_project(
    project_dir: Path,
    source_path: str | Path,
    *,
    previous_rel: str = "",
) -> str:
    """Copy an audio file into `project_dir/music/` and return its project-relative path."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error("Background music audio file does not exist.")
    suffix = src.suffix.lower() or ".wav"
    if suffix not in AUDIO_SUFFIXES:
        raise H3Error("Upload or select a WAV, FLAC, MP3, OGG, M4A, AAC, Opus, or WebM audio clip.")
    music_dir = project_dir / "music"
    music_dir.mkdir(parents=True, exist_ok=True)
    rel = f"music/bgm_{uuid4().hex[:12]}{suffix}"
    target = resolve_project_file(project_dir, rel)
    copyfile(src, target)
    if previous_rel and previous_rel != rel:
        try:
            old_path = resolve_project_file(project_dir, previous_rel)
            if old_path.is_file() and old_path.parent == music_dir.resolve():
                old_path.unlink(missing_ok=True)
        except H3Error:
            pass
    return rel


def default_saved_music_name(project: dict[str, Any], *, explicit_name: str = "", fallback_stem: str = "") -> str:
    """Choose a clean default library preset name for a generated or uploaded podcast music track."""
    raw = str(explicit_name or "").strip()
    if raw:
        return bgm_store.normalize_music_name(raw)
    base = str(fallback_stem or project.get("title") or "Podcast Theme").strip()
    cleaned = " ".join(base.split())[:56].strip() or "Podcast Theme"
    return bgm_store.normalize_music_name(cleaned)


def music_model_label(model_id: str) -> str:
    val = str(model_id or "").strip().lower()
    if val == "upload":
        return "Uploaded"
    return audio_music.BACKGROUND_MUSIC_MODEL_LABELS.get(val, val or "Background music")


def evaluate_podcast_music(
    music_path: str | Path,
    *,
    brief: str = "",
    instrumental: bool = True,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Optionally evaluate a Track 4 background music clip via shared audio Decision QC."""
    from h3_app.audio import decision_qc

    return decision_qc.evaluate_background_music(
        music_path,
        brief=brief,
        instrumental=instrumental,
        api_key=api_key,
    )


__all__ = [
    "attach_music_file_to_project",
    "default_saved_music_name",
    "evaluate_podcast_music",
    "extract_podcast_music_content",
    "music_model_label",
    "resolve_project_music_file",
]
