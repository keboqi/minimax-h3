"""What a Soundstage result records for its rich view, shared by the mix, Speak and Media.

Imports no audio code, so the GPU-free Library Console can read results too.
"""

from __future__ import annotations

from pathlib import Path
import glob
import hashlib

from h3_app.provenance import read_snapshot

# The settings snapshot's family for Soundstage results.
SOUNDSTAGE_FAMILY = "Drama 3"
# The narrator stands in the middle; characters take these places in order of first line.
NARRATOR_NAMES = frozenset({"narrator", "narration", "旁白", "storyteller", "story teller"})
CHARACTER_POSITIONS = (-0.3, 0.3, -0.15, 0.15, -0.45, 0.45)


def script_fingerprint(text: str) -> str:
    """Identify the source script without retaining another copy of its content."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def is_narrator(speaker: str) -> bool:
    return " ".join(str(speaker).split()).casefold() in NARRATOR_NAMES


def result_settings(path: str | Path | None) -> dict:
    """A result's settings snapshot, or {}."""
    return (read_snapshot(path) or {}).get("settings") or {}


def take_keys(settings: dict) -> set[str]:
    """A take can be played many times but only needs one file."""
    keys = set()
    for chunk in settings.get("chunks") or ():
        if isinstance(chunk, dict) and chunk.get("take"):
            keys.add(str(chunk["take"]))
            keys.update(row["id"] for row in chunk.get("auditions", ()) if row.get("id"))
    return keys


def music_mix_filename(source: Path, mtime_ns: int, mix_id: str) -> str:
    key = hashlib.sha256(f"{source.resolve()}:{mtime_ns}:{mix_id}".encode()).hexdigest()
    return f"{key}.mp3"


def lossless_master_path(result: str | Path) -> Path:
    """Hidden lossless WAV master stem beside a Soundstage MP3 mix, outside Media gallery discovery."""
    path = Path(result)
    return path.parent.parent / ".soundstage" / "masters" / f"{path.stem}.wav"


def lossless_master_for(result: str | Path | None) -> Path | None:
    """Return the lossless WAV master stem for ``result`` if it exists on disk."""
    if not result:
        return None
    candidate = lossless_master_path(result)
    return candidate if candidate.is_file() else None


def dialogue_activity_path(result: str | Path) -> Path:
    """Compact 100 Hz clean-dialogue RMS sidecar beside the lossless master for BGM sidechain ducking."""
    path = Path(result)
    return path.parent.parent / ".soundstage" / "masters" / f"{path.stem}.activity.npy"


def dialogue_activity_for(result: str | Path | None) -> Path | None:
    """Return the saved clean-dialogue activity sidecar for ``result`` if it exists on disk."""
    if not result:
        return None
    candidate = dialogue_activity_path(result)
    return candidate if candidate.is_file() else None


def planning_audio(name: str, output_dir: str | Path) -> Path:
    """Stable mix path used for plans and stills before a project has speech."""
    digest = hashlib.sha256(name.encode()).hexdigest()
    return Path(output_dir) / ".soundstage" / "plans" / f"{digest}.wav"


def clips_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / "h3" / ".soundstage" / "clips"


def resolve_result(result: str | Path | None, output_dir: str | Path) -> Path | None:
    """Locate a saved mix, including results moved between Studio and Workshop."""
    if not result:
        return None
    path = Path(result)
    if path.is_file():
        return path
    for subdir in ("drama3", "h3"):
        candidate = Path(output_dir) / subdir / path.name
        if candidate.is_file():
            return candidate
    return None


def latest_illustrated_video(audio_path: str | Path, *, matches=None) -> Path | None:
    audio_path = Path(audio_path)
    videos: list[tuple[int, Path]] = []
    for candidate in audio_path.parent.glob(f"{glob.escape(audio_path.stem)}_illustrated_*.mp4"):
        try:
            if candidate.is_file() and not candidate.is_symlink():
                videos.append((candidate.stat().st_mtime_ns, candidate))
        except OSError:
            continue
    if matches is None:
        return max(videos, default=(0, None))[1]
    return next((path for _, path in sorted(videos, reverse=True) if matches(path)), None)
