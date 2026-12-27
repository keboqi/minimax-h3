"""MOSS-Transcribe-Diarize backends for speaker-aware dubbing transcription.

Unified `h3-serve` (`moss_serve`) is the default managed single-process server (~2–4s cold startup,
dynamic Paged KV Cache starting at ~4.5 GiB VRAM and growing up to 128K tokens / 90 minutes,
concurrent multi-stream continuous batching, and <0.5s host-RAM sleep/wake).
The disposable Python worker (`python`) runs a single recording in `diarization-venv` without a persistent server.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
from typing import Callable

from h3_app.drama3.serving.server import gpu_memory, persist_caches
from h3_app.errors import H3Error
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only, supports_local_gpu

MODEL_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MODEL_REVISION = "704aa4a9c304e8520be88901e0d1960158ef5b15"
DEFAULT_MODEL = "official"
DOWNLOAD_GB = 1.9
MAX_SECONDS = 90 * 60
BACKEND_MOSS_SERVE = "moss_serve"
BACKEND_PYTHON = "python"
ALL_BACKENDS = (BACKEND_MOSS_SERVE, BACKEND_PYTHON)
BACKEND_LABELS = {
    BACKEND_MOSS_SERVE: "Unified h3-serve (moss-serve)",
    BACKEND_PYTHON: "Python",
}
FAMILY = "dubbing_analyze"
SEGMENT_START = re.compile(r"\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d+)\]", re.IGNORECASE)
TRAILING_END = re.compile(r"\[(?P<end>\d+(?:\.\d+)?)\]\s*$")
TIMESTAMP = re.compile(r"\[\d+(?:\.\d+)?\]")
SPEAKER_PREFIX = re.compile(r"^\s*\[(?P<speaker>S\d+)\]\s*", re.IGNORECASE)


@dataclass(frozen=True)
class MossModel:
    label: str
    repo: str
    revision: str

    @property
    def identity(self) -> str:
        return f"{self.repo}@{self.revision[:12]}"


MODELS = {
    DEFAULT_MODEL: MossModel("Official (OpenMOSS)", MODEL_REPO, MODEL_REVISION),
    "ja-nsfw": MossModel(
        "Japanese (JA-NSFW)",
        "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW",
        "0c8efd2309272acca77fb1cccc22b490fbd55957",
    ),
}


def resolve_model(model: str = "") -> MossModel:
    selected = model or DEFAULT_MODEL
    if selected not in MODELS:
        raise H3Error(f"Unknown MOSS model: {selected}.")
    return MODELS[selected]


def parse_transcript(text: str, duration: float | None = None) -> list[dict]:
    """``[start][Sxx]words[end]`` runs as ``{"start", "end", "speaker", "text"}`` lines."""
    text = str(text or "")
    marks = list(SEGMENT_START.finditer(text))
    lines = []
    for index, mark in enumerate(marks):
        following = marks[index + 1] if index + 1 < len(marks) else None
        chunk = text[mark.end():following.start() if following else len(text)].strip()
        start = float(mark["start"])
        ended = TRAILING_END.search(chunk)
        words = " ".join(TIMESTAMP.sub(" ", chunk[:ended.start()] if ended else chunk).split())
        if not words:
            continue
        if ended:
            end = float(ended["end"])
        elif following:
            end = float(following["start"])
        else:
            end = duration if duration and duration > start else start + max(0.6, 0.35 * len(words.split()))
        if duration and duration > start:
            end = min(end, duration)
        lines.append({
            "start": round(start, 3),
            "end": round(max(end, start + 0.05), 3),
            "speaker": mark["speaker"].upper(),
            "text": words,
        })
    return lines


def reply_lines(reply: dict, duration: float | None = None) -> list[dict]:
    """Speaker lines from a verbose_json reply, whose segment texts start with ``[Sxx]``."""
    lines = []
    for segment in reply.get("segments") or []:
        found = SPEAKER_PREFIX.match(str(segment.get("text") or ""))
        words = " ".join(TIMESTAMP.sub(" ", str(segment.get("text") or "")[found.end() if found else 0:]).split())
        if words and segment.get("start") is not None and segment.get("end") is not None:
            lines.append({
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "speaker": found["speaker"].upper() if found else "S01",
                "text": words,
            })
    return lines or parse_transcript(reply.get("text", ""), duration)


def model_dir(root: Path, model: MossModel = MODELS[DEFAULT_MODEL]) -> Path:
    return root / f"{model.repo.replace('/', '--')}--{model.revision[:12]}"


def model_root(runtime) -> Path:
    return Path(
        os.getenv("H3_MOSS_MODELS")
        or os.getenv("H3_MOSS_SGLANG_MODELS")
        or runtime.comfy_dir / "models" / "dubbing" / "moss"
    )


def ensure_model(target: Path, *, model: MossModel = MODELS[DEFAULT_MODEL], token=None, log=print) -> Path:
    """Download the selected pinned checkpoint once."""
    marker = target / ".h3-complete"
    if marker.is_file():
        return target
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import snapshot_download

    from h3_models import cleanup_local_dir_hf_cache

    log(f"[MOSS] Downloading {model.identity} (~{DOWNLOAD_GB:.0f} GB, first use only).")
    try:
        snapshot_download(model.repo, revision=model.revision, local_dir=target, token=token)
    finally:
        cleanup_local_dir_hf_cache(target, prune_sibling_prefix=f"{model.repo.replace('/', '--')}--")
    marker.write_text(model.revision, encoding="utf-8")
    persist_caches()
    return target


def release_for_job(family: str) -> None:
    """Analysis keeps MOSS; every other job sleeps it, and an unload stops it."""
    if family == "unload":
        stop_all()
    elif family != FAMILY:
        release_all()


def release_all() -> None:
    """Sleep idle MOSS (`h3-serve`) runners."""
    from . import moss_native_server

    moss_native_server.release_native()


def stop_all() -> None:
    from . import moss_native_server

    moss_native_server.stop_native()


def _make_room(settings, *, duration: float = 0.0) -> None:
    """Room for MOSS beside a loaded Drama 3: idle dubbing tools go first, then Drama 3 sleeps."""
    from h3_app.drama3.serving import server as drama3_server

    from . import tools

    def short() -> bool:
        memory = gpu_memory()
        if memory is None:
            return False
        try:
            needed = settings.footprint_mib(memory[1], duration_s=duration)
        except TypeError:
            needed = settings.footprint_mib(memory[1])
        return memory[0] < needed

    if short() and tools.stop() and not short():
        return
    if short():
        drama3_server.release_all()


def supported() -> bool:
    """Whether managed persistent MOSS serving (`h3-serve`) is enabled by default."""
    return sys.platform.startswith("linux") or bool(os.getenv("H3_MOSS_NATIVE_URL", "").strip())


def backends() -> tuple[str, ...]:
    if not supported():
        return (BACKEND_PYTHON,)
    return (BACKEND_MOSS_SERVE, BACKEND_PYTHON)


def resolve_backend(backend: str = "") -> str:
    available = backends()
    raw = str(backend or "").strip().lower()
    if raw in {"sglang", "sglang_omni", "sglang-omni", "h3_serve", "h3-serve"}:
        raw = BACKEND_MOSS_SERVE if BACKEND_MOSS_SERVE in available else available[0]
    selected = raw or available[0]
    if selected not in ALL_BACKENDS:
        raise H3Error(f"Unknown MOSS backend: {selected}.")
    if selected == BACKEND_MOSS_SERVE and selected not in available and os.name != "nt":
        raise H3Error("Unified h3-serve MOSS is unavailable on this host. Choose the Python backend here.")
    return selected


def transcribe(
    runtime,
    audio: Path,
    *,
    duration: float,
    free_gpu: Callable[[], None],
    hf_token=None,
    report: Callable[[str], None] = lambda _message: None,
    backend: str = "",
    model: str = "",
) -> list[dict]:
    """Return timed speaker lines from the selected backend."""
    if not supports_local_gpu("moss_asr"):
        raise H3Error(CPU_ONLY_MESSAGE)
    selected = resolve_backend(backend)
    checkpoint = resolve_model(model)
    if duration > MAX_SECONDS:
        raise H3Error(
            f"MOSS transcribes up to {MAX_SECONDS // 60} minutes at once; this source runs "
            f"{duration / 60:.0f}. Use Qwen3-ASR or Gemini, or trim the source."
        )
    if selected == BACKEND_PYTHON:
        from . import moss_python

        raw = moss_python.transcribe(
            runtime,
            audio,
            duration=duration,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
            model=checkpoint,
        )
        return parse_transcript(raw, duration)

    from . import moss_native_server

    native_settings = moss_native_server.MossNativeSettings.from_environment(runtime, checkpoint)
    if not native_settings.endpoint_url:
        report(f"Preparing MOSS model · {checkpoint.label} (downloads on first use)")
        ensure_model(native_settings.model_dir, model=checkpoint, token=hf_token)
    native_srv = moss_native_server.shared_native_server(native_settings)
    _make_room(native_settings, duration=duration)
    native_srv.ensure_ready(free_gpu, report)
    report("Finding speakers and transcribing with MOSS (h3-serve)")
    try:
        return reply_lines(native_srv.transcribe(audio), duration)
    finally:
        try:
            native_srv.release()
        except H3Error as exc:
            native_srv.log_line(f"MOSS (h3-serve) stays awake: {exc}")


def transcribe_batch(
    runtime,
    audios: list[tuple[Path, float]],
    *,
    free_gpu: Callable[[], None],
    hf_token=None,
    report: Callable[[str], None] = lambda _message: None,
    model: str = "",
) -> list[list[dict]]:
    """Transcribe multiple `(audio_path, duration_s)` recordings concurrently on unified `h3-serve`."""
    if not audios:
        return []
    if not supports_local_gpu("moss_asr"):
        raise H3Error(CPU_ONLY_MESSAGE)
    for _path, dur in audios:
        if dur > MAX_SECONDS:
            raise H3Error(f"MOSS transcribes up to {MAX_SECONDS // 60} minutes at once; this source runs {dur / 60:.0f}.")
    from . import moss_native_server

    checkpoint = resolve_model(model)
    native_settings = moss_native_server.MossNativeSettings.from_environment(runtime, checkpoint)
    if not native_settings.endpoint_url:
        report(f"Preparing MOSS model · {checkpoint.label} (downloads on first use)")
        ensure_model(native_settings.model_dir, model=checkpoint, token=hf_token)
    native_srv = moss_native_server.shared_native_server(native_settings)
    max_dur = max(dur for _p, dur in audios)
    _make_room(native_settings, duration=max_dur)
    native_srv.ensure_ready(free_gpu, report)
    report(f"Finding speakers and transcribing {len(audios)} recordings concurrently with MOSS (h3-serve)")
    try:
        replies = native_srv.transcribe_batch([p for p, _d in audios])
        return [reply_lines(rep, dur) for rep, (_p, dur) in zip(replies, audios)]
    finally:
        try:
            native_srv.release()
        except H3Error as exc:
            native_srv.log_line(f"MOSS (h3-serve) stays awake: {exc}")
