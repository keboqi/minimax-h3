"""Project state schema (`podcast_project.json`), dynamic ripple timeline, and persistence."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

from h3_app.audio.music import (
    DEFAULT_LOOP_SECONDS,
    MUSIC_MODEL_MUSIC3,
    clamp_music_duration,
    normalize_music_model,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_gpu import HARU_DEFAULT_CONTEXT_TOKENS, gpu_profile, haru_max_context_tokens, normalize_haru_context_tokens

from .sfx_policy import (
    SFX_END_ANCHOR_ROLES,
    SFX_ROLES,
    normalize_sfx_level,
    normalize_sfx_profile,
    role_spec as sfx_role_spec,
)

SAMPLE_RATE_NATIVE = 24000
EXPORT_SAMPLE_RATES = (32000, 48000)
FRAME_SAMPLES = 3200  # 7.5 Hz tick (133.33 ms @ 24 kHz)
MUTUAL_PAD_FRAMES = 5  # ~667 ms of natural silence pause at scene end
FADE_MS = 30  # cosine fade to room tone at scene boundary
def _env_anchor_seconds(default: float = 12.0) -> float:
    raw = os.getenv("H3_PODCAST_HARU_ANCHOR_S", "").strip()
    if not raw:
        return default
    try:
        return max(3.0, min(30.0, float(raw)))
    except ValueError:
        return default


ANCHOR_SECONDS = _env_anchor_seconds(12.0)
PREV_TAIL_SECONDS = 3.5
BACKCHANNEL_LEVELS = ("", "low", "mid", "high")

DEFAULT_SERVING_BACKEND = "haru_vllm"
SERVING_BACKENDS = (
    "haru_vllm",
    "haru_llama",
    "amphion_live",
    "fish_realtime1_mini",
    "minicpm_o",
    "gemini_live",
    "gemini_live_duplex",
)
PARALLEL_SERVING_BACKENDS = frozenset({"haru_vllm", "amphion_live", "fish_realtime1_mini", "minicpm_o", "gemini_live"})
TIMED_BEAT_BACKENDS = frozenset({"amphion_live", "fish_realtime1_mini", "minicpm_o", "gemini_live"})
CLOUD_SERVING_BACKENDS = frozenset({"gemini_live", "gemini_live_duplex"})
VISION_SERVING_BACKENDS = frozenset({"minicpm_o", "gemini_live", "gemini_live_duplex"})
AMPHION_DEFAULT_PORT = 8765
AMPHION_DEFAULT_MODEL = "AmphionLive/AmphionLive-1.0-9B"
FISH_REALTIME_DEFAULT_PORT = 8093
FISH_REALTIME_DEFAULT_MODEL = "fishaudio/realtime1-mini-thinker"
MINICPM_DEFAULT_PORT = 8094
MINICPM_DEFAULT_MODEL = "Xylolabs/MiniCPM-o-5_5-NVFP4"
GEMINI_LIVE_DEFAULT_MODEL = "gemini-live-1"
GEMINI_LIVE_DUPLEX_DEFAULT_MODEL = "gemini-live-duplex-1"


def is_cloud_serving_backend(backend: str | None) -> bool:
    """True when the realtime backend runs against a cloud API (no local GPU/VRAM required)."""
    return str(backend or "").strip() in CLOUD_SERVING_BACKENDS


def backend_supports_vision(backend: str | None) -> bool:
    """True when the realtime backend accepts live 1 FPS camera/video frames."""
    return str(backend or "").strip() in VISION_SERVING_BACKENDS
FISH_REALTIME_CONTEXT_RANGE: tuple[int, int] = (4096, 131072)
FISH_REALTIME_DEFAULT_CONTEXT = 16384
MINICPM_CONTEXT_RANGE: tuple[int, int] = (4096, 65536)
MINICPM_DEFAULT_CONTEXT = 16384


def normalize_fish_context_tokens(raw: Any, *, default: int = FISH_REALTIME_DEFAULT_CONTEXT) -> int:
    """Clamp a Fish Audio Realtime1-Mini Thinker context window to `[4096, 131072]`."""
    lo, hi = FISH_REALTIME_CONTEXT_RANGE
    try:
        val = int(raw) if raw is not None and str(raw).strip() else int(default)
    except (TypeError, ValueError):
        val = int(default)
    return max(lo, min(hi, val))


def normalize_minicpm_context_tokens(raw: Any, *, default: int = MINICPM_DEFAULT_CONTEXT) -> int:
    """Clamp a MiniCPM-o 5.5 context window to `[4096, 65536]`."""
    lo, hi = MINICPM_CONTEXT_RANGE
    try:
        val = int(raw) if raw is not None and str(raw).strip() else int(default)
    except (TypeError, ValueError):
        val = int(default)
    return max(lo, min(hi, val))
AMPHION_BEAT_MODES: tuple[str, ...] = ("timed", "embed")
PODCAST_BEAT_MODES: tuple[str, ...] = AMPHION_BEAT_MODES
AMPHION_DEFAULT_BEAT_MODE = "timed"
HARU_DEFAULT_BEAT_MODE = "embed"


def default_beat_mode_for_backend(backend: str | None) -> str:
    """Default beat trigger mode per serving backend (`timed` for AmphionLive & Fish Realtime1-Mini, `embed` for Haru)."""
    return AMPHION_DEFAULT_BEAT_MODE if str(backend or "").strip() in TIMED_BEAT_BACKENDS else HARU_DEFAULT_BEAT_MODE
DEFAULT_PARALLEL_SCENES = 1
MAX_PARALLEL_SCENES = 4
MAX_PARALLEL_TAKES = MAX_PARALLEL_SCENES
DEFAULT_GUIDANCE_SCALE = 1.7
GUIDANCE_RANGE = (1.5, 1.9)
DEFAULT_SCENE_DURATION_S = 60
SCENE_DURATION_RANGE_S = (20, 300)
SFX_GAIN_RANGE_DB = (-14.0, -8.0)

# Exact 9 spoken languages supported by higurashi-ai/Haru (`card_templates.json`).
PODCAST_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("zh", "中文 (Chinese)"),
    ("ja", "日本語 (Japanese)"),
    ("ko", "한국어 (Korean)"),
    ("es", "Español (Spanish)"),
    ("fr", "Français (French)"),
    ("de", "Deutsch (German)"),
    ("pt", "Português (Portuguese)"),
    ("ru", "Русский (Russian)"),
)
PODCAST_LANGUAGE_CODES: frozenset[str] = frozenset(code for code, _ in PODCAST_LANGUAGES)
PODCAST_LANGUAGE_LABELS: dict[str, str] = dict(PODCAST_LANGUAGES)


def normalize_language_code(raw: Any, *, allow_auto: bool = True, allow_inherit: bool = False) -> str:
    val = str(raw or "").strip().lower()
    aliases = {
        "english": "en",
        "chinese": "zh",
        "mandarin": "zh",
        "zh-cn": "zh",
        "zh-tw": "zh",
        "japanese": "ja",
        "korean": "ko",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "portuguese": "pt",
        "russian": "ru",
    }
    val = aliases.get(val, val)
    if val in PODCAST_LANGUAGE_CODES:
        return val
    if allow_inherit and val in {"", "inherit", "default", "project"}:
        return ""
    if allow_auto and val in {"", "auto"}:
        return "auto"
    return "" if allow_inherit else ("auto" if allow_auto else "en")

_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
_CUE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
_MOTIF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
_TAKE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
MAX_ARCHIVED_TAKES = 8
_PATH_LOCKS: dict[Path, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def path_lock(path: Path) -> threading.RLock:
    """Return a process-wide reentrant lock keyed by resolved filesystem path."""
    resolved = Path(path).resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


def atomic_write_json(target: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON to `target` via a same-directory temporary file."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        tmp_path.replace(target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def next_scene_id(existing_ids: set[str], *, start: int = 1) -> str:
    """Allocate the next unused `sc_XX` scene identifier."""
    idx = max(1, int(start))
    while f"sc_{idx:02d}" in existing_ids:
        idx += 1
    return f"sc_{idx:02d}"


def resolve_scene_index(project: dict[str, Any], scene_index: int) -> dict[str, Any]:
    """Return `project['scenes'][scene_index]` or raise `H3Error` if out of range."""
    scenes = project.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise H3Error("Scene index out of range.")
    return scenes[scene_index]


def resolve_project_file(project_dir: Path, rel_path: str | Path) -> Path:
    """Resolve a project-relative media path and verify it stays strictly inside `project_dir`."""
    base = Path(project_dir).resolve()
    candidate = (base / str(rel_path or "")).resolve()
    if not candidate.is_relative_to(base) or candidate == base:
        raise H3Error("Invalid project file path.")
    return candidate


def _validate_endpoint_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    if not url:
        return ""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https", "ws", "wss"} or not parsed.netloc:
        raise H3Error("Serving endpoint URL must start with http://, https://, ws://, or wss:// and include a host.")
    return url.rstrip("/")


def _slug_id(prefix: str = "pod") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


_clamp = clamp


def default_avatar(role: str) -> dict[str, Any]:
    return {
        "enabled": True,
        "avatar_id": "host-ren" if role == "host_a" else "host-rin",
        "flip_x": False,
        "scale": 1.0,
    }


def default_host(role: str) -> dict[str, Any]:
    if role == "host_a":
        return {
            "preset_id": "",
            "name": "Alex",
            "pan": -0.20,
            "volume_db": -0.5,
            "gender": "Warm baritone",
            "speaking_style": (
                "Alex is in his early thirties and hosts a weekly deep-dive tech podcast. "
                "He speaks in a warm, steady, grounded voice with an easygoing studio rhythm. "
                "Curious and skeptical in a friendly way—he loves probing how abstract engineering claims "
                "actually hold up in real-world practice whenever someone glosses over a detail, uses concrete "
                "everyday analogies, and laughs easily when his co-host teases him."
            ),
            "backchannels": ["right", "mm-hmm", "interesting"],
            "backchannel_level": "mid",
            "voice_description": (
                "A male voice: early thirties, warm baritone with close-mic studio presence, "
                "clear articulation, steady conversational pacing, and an inquisitive, approachable tone. "
                "Clean dry studio speech, no music or noise."
            ),
            "preview_text": (
                "Welcome back to the studio. Today we are looking at how sparse mixture-of-experts "
                "audio models run live without dropping frames. Most people assume a hundred billion "
                "parameters means high latency, so let us unpack what actually happens under the hood."
            ),
            "voice_language": "English",
            "avatar": default_avatar("host_a"),
        }
    return {
        "preset_id": "",
        "name": "Maya",
        "pan": 0.20,
        "volume_db": -0.5,
        "gender": "Bright alto",
        "speaking_style": (
            "Maya is in her late twenties and works as an ML systems engineer who builds real-time speech pipelines. "
            "She talks at a lively, crisp conversational pace and gets noticeably animated when explaining clever "
            "architecture tricks. Quick-witted and candid—she jumps in with spontaneous reactions, pushes back playfully "
            "on hype, and always backs her claims with real hardware numbers and hands-on stories."
        ),
        "backchannels": ["haha", "wait, really?", "totally"],
        "backchannel_level": "mid",
        "voice_description": (
            "A female voice: late twenties, bright clear mezzo-soprano with crisp consonants, "
            "lively conversational rhythm, and sharp, warm analytical energy. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "It really comes down to how many parameters activate on each frame. When only ten "
            "billion weights fire per step, a single workstation GPU can stream full-duplex audio "
            "smoothly. Separating both hosts onto isolated tracks also keeps every reaction clean."
        ),
        "voice_language": "English",
        "avatar": default_avatar("host_b"),
    }


_HARU_MODEL_ALIASES = {
    "nvfp4": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
    "4b": "higurashi-ai/Haru-4B",
    "bf16": "higurashi-ai/Haru-122B-A10B-Preview",
}

_AMPHION_MODEL_ALIASES = {
    "9b": "AmphionLive/AmphionLive-1.0-9B",
    "amphion-9b": "AmphionLive/AmphionLive-1.0-9B",
    "amphionlive-1.0-9b": "AmphionLive/AmphionLive-1.0-9B",
    "4b": "AmphionLive/AmphionLive-1.0-4B",
    "amphion-4b": "AmphionLive/AmphionLive-1.0-4B",
    "amphionlive-1.0-4b": "AmphionLive/AmphionLive-1.0-4B",
    "1.7b": "AmphionLive/AmphionLive-1.0-1.7B",
    "amphion-1.7b": "AmphionLive/AmphionLive-1.0-1.7B",
    "amphionlive-1.0-1.7b": "AmphionLive/AmphionLive-1.0-1.7B",
    "0.6b": "AmphionLive/AmphionLive-1.0-0.6B",
    "amphion-0.6b": "AmphionLive/AmphionLive-1.0-0.6B",
    "amphionlive-1.0-0.6b": "AmphionLive/AmphionLive-1.0-0.6B",
}


_FISH_REALTIME_MODEL_ALIASES = {
    "realtime1-mini": FISH_REALTIME_DEFAULT_MODEL,
    "realtime1-mini-thinker": FISH_REALTIME_DEFAULT_MODEL,
    "fish-realtime1-mini": FISH_REALTIME_DEFAULT_MODEL,
    "fishaudio/realtime1-mini": FISH_REALTIME_DEFAULT_MODEL,
    "fishaudio/realtime1-mini-thinker": FISH_REALTIME_DEFAULT_MODEL,
    "realtime1-mini-nvfp4": "prithivMLmods/realtime1-mini-thinker-NVFP4",
    "realtime1-mini-thinker-nvfp4": "prithivMLmods/realtime1-mini-thinker-NVFP4",
    "prithivmlmods/realtime1-mini-thinker-nvfp4": "prithivMLmods/realtime1-mini-thinker-NVFP4",
}

_MINICPM_MODEL_ALIASES = {
    "minicpm-o": MINICPM_DEFAULT_MODEL,
    "minicpm-o-5.5": MINICPM_DEFAULT_MODEL,
    "minicpm-o-5_5": MINICPM_DEFAULT_MODEL,
    "minicpmo": MINICPM_DEFAULT_MODEL,
    "nvfp4": MINICPM_DEFAULT_MODEL,
    "xylolabs": MINICPM_DEFAULT_MODEL,
    "xylolabs/minicpm-o-5_5-nvfp4": MINICPM_DEFAULT_MODEL,
    "prithivmlmods/minicpm-o-5_5-nvfp4": "prithivMLmods/MiniCPM-o-5_5-NVFP4",
    "tuevuong/minicpm-o-5.5-nvfp4": "tuevuong/MiniCPM-o-5.5-NVFP4",
    "bf16": "openbmb/MiniCPM-o-5_5",
    "openbmb/minicpm-o-5_5": "openbmb/MiniCPM-o-5_5",
}


def default_port_for_backend(backend: str) -> int:
    if backend == "amphion_live":
        return AMPHION_DEFAULT_PORT
    if backend == "fish_realtime1_mini":
        return FISH_REALTIME_DEFAULT_PORT
    if backend == "minicpm_o":
        return MINICPM_DEFAULT_PORT
    if backend in CLOUD_SERVING_BACKENDS:
        return 443
    if backend == "haru_llama":
        return 8097
    return 8098


def default_model_for_backend(backend: str) -> str:
    profile = gpu_profile()
    if backend == "amphion_live":
        return _AMPHION_MODEL_ALIASES["4b"] if profile == "l4" else AMPHION_DEFAULT_MODEL
    if backend == "fish_realtime1_mini":
        return FISH_REALTIME_DEFAULT_MODEL
    if backend == "minicpm_o":
        return MINICPM_DEFAULT_MODEL
    if backend == "gemini_live":
        return GEMINI_LIVE_DEFAULT_MODEL
    if backend == "gemini_live_duplex":
        return GEMINI_LIVE_DUPLEX_DEFAULT_MODEL
    return _HARU_MODEL_ALIASES["4b"] if profile in {"l4", "l40s"} else _HARU_MODEL_ALIASES["nvfp4"]


def default_serving() -> dict[str, Any]:
    backend = str(os.getenv("H3_PODCAST_HARU_BACKEND", DEFAULT_SERVING_BACKEND) or DEFAULT_SERVING_BACKEND).strip()
    if backend not in SERVING_BACKENDS:
        backend = DEFAULT_SERVING_BACKEND
    default_par = DEFAULT_PARALLEL_SCENES if backend in PARALLEL_SERVING_BACKENDS else 1
    raw_par = os.getenv("H3_PODCAST_HARU_PARALLEL", str(default_par))
    try:
        par = max(1, min(MAX_PARALLEL_SCENES, int(raw_par)))
    except ValueError:
        par = default_par
    default_model = default_model_for_backend(backend)
    if backend == "amphion_live":
        raw_model = os.getenv("H3_PODCAST_AMPHION_MODEL", os.getenv("H3_PODCAST_HARU_MODEL", default_model)).strip()
        model_path = _AMPHION_MODEL_ALIASES.get(raw_model.lower(), raw_model) or default_model
        default_port = int(os.getenv("H3_PODCAST_AMPHION_PORT", os.getenv("H3_PODCAST_HARU_PORT", str(AMPHION_DEFAULT_PORT))))
        endpoint_url = os.getenv("H3_PODCAST_AMPHION_URL", os.getenv("H3_PODCAST_HARU_URL", ""))
        default_ctx = 16384
    elif backend == "fish_realtime1_mini":
        raw_model = os.getenv("H3_PODCAST_FISH_MODEL", os.getenv("H3_PODCAST_HARU_MODEL", default_model)).strip()
        model_path = _FISH_REALTIME_MODEL_ALIASES.get(raw_model.lower(), raw_model) or default_model
        default_port = int(os.getenv("H3_PODCAST_FISH_PORT", os.getenv("H3_PODCAST_HARU_PORT", str(FISH_REALTIME_DEFAULT_PORT))))
        endpoint_url = os.getenv("H3_PODCAST_FISH_URL", os.getenv("H3_PODCAST_HARU_URL", ""))
        default_ctx = FISH_REALTIME_DEFAULT_CONTEXT
    elif backend == "minicpm_o":
        raw_model = os.getenv("H3_PODCAST_MINICPM_MODEL", os.getenv("H3_PODCAST_HARU_MODEL", default_model)).strip()
        model_path = _MINICPM_MODEL_ALIASES.get(raw_model.lower(), raw_model) or default_model
        default_port = int(os.getenv("H3_PODCAST_MINICPM_PORT", os.getenv("H3_PODCAST_HARU_PORT", str(MINICPM_DEFAULT_PORT))))
        endpoint_url = os.getenv("H3_PODCAST_MINICPM_URL", os.getenv("H3_PODCAST_HARU_URL", ""))
        default_ctx = MINICPM_DEFAULT_CONTEXT
    elif backend in CLOUD_SERVING_BACKENDS:
        model_path = default_model
        default_port = 443
        endpoint_url = ""
        default_ctx = 131072
    else:
        raw_model = os.getenv("H3_PODCAST_HARU_MODEL", default_model).strip()
        model_path = _HARU_MODEL_ALIASES.get(raw_model.lower(), raw_model) or default_model
        default_port = int(os.getenv("H3_PODCAST_HARU_PORT", str(default_port_for_backend(backend))))
        endpoint_url = os.getenv("H3_PODCAST_HARU_URL", "")
        default_ctx = min(HARU_DEFAULT_CONTEXT_TOKENS, haru_max_context_tokens())
    raw_ctx = os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip()
    if backend == "fish_realtime1_mini":
        max_model_len = normalize_fish_context_tokens(
            os.getenv("H3_PODCAST_FISH_CONTEXT_LEN", "").strip() or raw_ctx,
            default=default_ctx,
        )
    elif backend == "minicpm_o":
        max_model_len = normalize_minicpm_context_tokens(
            os.getenv("H3_PODCAST_MINICPM_CONTEXT_LEN", "").strip() or raw_ctx,
            default=default_ctx,
        )
    else:
        max_model_len = normalize_haru_context_tokens(raw_ctx, default=default_ctx)
    return {
        "backend": backend,
        "endpoint_url": endpoint_url,
        "port": default_port,
        "model_path": model_path,
        "sleep_mode": os.getenv("H3_PODCAST_HARU_SLEEP", "auto"),
        "parallel_scenes": par,
        "max_model_len": max_model_len,
        "beat_mode": default_beat_mode_for_backend(backend),
    }


def default_music_bus() -> dict[str, Any]:
    return {
        "enabled": False,
        "file": "",
        "name": "",
        "preset_name": "",
        "model": MUSIC_MODEL_MUSIC3,
        "prompt": "",
        "gain_db": -6.0,
        "pan": 0.0,
        "ducking": False,
        "duck_depth_db": 7.5,
        "duration_s": DEFAULT_LOOP_SECONDS,
    }


def new_project_payload(title: str = "Untitled Podcast", *, project_id: str | None = None) -> dict[str, Any]:
    pid = project_id or _slug_id("pod")
    return {
        "project_id": pid,
        "title": " ".join(str(title or "Untitled Podcast").split())[:160] or "Untitled Podcast",
        "language": "auto",
        "relationship": "",
        "topic_or_draft": "",
        "input_mode": "topic",
        "sample_rate_native": SAMPLE_RATE_NATIVE,
        "export_sample_rate": 32000,
        "serving": default_serving(),
        "speakers": {
            "host_a": default_host("host_a"),
            "host_b": default_host("host_b"),
        },
        "sfx_bus": {
            "gain_db": 0.0,
            "pan": 0.0,
            "profile": "auto",
            "level": "auto",
        },
        "music_bus": default_music_bus(),
        "scenes": [],
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def example_project_payload(*, project_id: str | None = None, language: str = "en") -> dict[str, Any]:
    """Seed a full-length 4-segment (~8 minute, 4 beats / 120 s per chapter) conversational podcast episode (`en`, `zh`, or `ja`)."""
    norm_lang = normalize_language_code(language, allow_auto=False)
    if norm_lang == "zh":
        return example_project_payload_zh(project_id=project_id)
    if norm_lang == "ja":
        return example_project_payload_ja(project_id=project_id)
    proj = new_project_payload("Ep. 14 · Why 122B MoE Runs Live", project_id=project_id)
    proj["language"] = "en"
    proj["relationship"] = (
        "Alex and Maya are longtime tech-podcast co-hosts and friendly rivals—Alex brings curious skepticism "
        "and everyday analogies while Maya backs her enthusiasm with real systems-engineering numbers."
    )
    proj["topic_or_draft"] = (
        "A full-length conversational tech podcast episode exploring how Haru-122B-A10B-Preview achieves natural "
        "full-duplex conversation on a single workstation GPU: (1) why 122B total parameters stays fast when sparse MoE "
        "activates only 10B per token in NVFP4, (2) how 7.5 Hz cross-wired dual sessions keep Host A and Host B on "
        "isolated zero-bleed audio tracks, (3) why rich character cards and background briefs produce far more lifelike "
        "banter than stiff word-for-word TTS scripts, and (4) how chapter-level retakes and isolated word alignment "
        "change modern podcast production."
    )
    proj["scenes"] = [
        {
            "scene_id": "sc_01",
            "order": 0,
            "title": "Cold Open & The 122B Latency Myth",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "Warm show intro + playful skepticism", "text": "Open Episode 14 and tease the common assumption that a 122B voice model must lag terribly on live audio."},
                {"speaker": "host_b", "cue": "Chuckle + 10B active MoE reveal", "text": "Debunk the headline: only 8 of 256 MoE experts (~10B active parameters) fire per 133 ms frame, keeping latency snappy."},
                {"speaker": "host_a", "cue": "Practical single-GPU hardware challenge", "text": "Press Maya on hardware reality: how do 122 billion parameters fit on one deskside workstation GPU without multi-node hops?"},
                {"speaker": "host_b", "cue": "NVFP4 proof + bridge to 7.5 Hz dual tracks", "text": "Explain that quantization-aware NVFP4 packs routed experts into ~80 GB (keeping attention and VibeVoice in bfloat16) on one 96 GB Blackwell GPU, then bridge to zero-bleed 7.5 Hz dual tracks."},
            ],
            "haru_cues": {
                "background": (
                    "Episode 14 of Alex and Maya's weekly tech podcast, unpacking how Haru-122B-A10B-Preview streams live audio "
                    "on a single workstation GPU instead of a data-center cluster."
                ),
                "situation_a": (
                    "Alex brings healthy engineering skepticism about massive parameter headlines and pushes Maya for concrete memory and hardware numbers."
                ),
                "situation_b": (
                    "Maya enjoys bursting the 'total parameter count equals slow' myth with crisp systems numbers and bridges smoothly into the dual-track architecture."
                ),
            },
            "stems": {
                "host_a_wav": "scenes/sc_01/host_a.wav",
                "host_b_wav": "scenes/sc_01/host_b.wav",
                "sfx_wav": "scenes/sc_01/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_02",
            "order": 1,
            "title": "7.5 Hz Cross-Wired Dual Tracks",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "Energetic pivot into 7.5 Hz architecture", "text": "Explain the 7.5 Hz clock: both hosts run simultaneously in 133 ms ticks (3,200 samples at 24 kHz) on one server."},
                {"speaker": "host_a", "cue": "Clarify cross-wiring + compare to studio mic bleed", "text": "Compare this to fighting real studio mic bleed and ask what happens when both hosts laugh or interrupt simultaneously."},
                {"speaker": "host_b", "cue": "Payoff: live overlap with zero-bleed stems", "text": "Reveal the cross-wiring trick: Host A's generated frame feeds Host B's listener input directly, capturing overlapping banter on sample-locked zero-bleed mono WAV stems."},
                {"speaker": "host_a", "cue": "Closing takeaway + bridge to character cards", "text": "Wrap up how isolated tracks solve the audio engineering and bridge to directing hosts naturally without sounding scripted."},
            ],
            "haru_cues": {
                "background": (
                    "Traditional turn-based TTS stitches one speaker at a time, while real studio mics suffer from acoustic bleed whenever co-hosts talk over each other."
                ),
                "situation_a": (
                    "Alex thinks like a studio producer worried about mic bleed and overlapping laughter, testing whether live cross-wiring really stays clean."
                ),
                "situation_b": (
                    "Maya contrasts live full-duplex listening against stitched turn-based TTS and highlights how effortless overlapping banter becomes."
                ),
            },
            "stems": {
                "host_a_wav": "scenes/sc_02/host_a.wav",
                "host_b_wav": "scenes/sc_02/host_b.wav",
                "sfx_wav": "scenes/sc_02/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_03",
            "order": 2,
            "title": "Why Character Cards Beat Rigid Scripts",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "Surprised realization about teleprompters", "text": "Question how Haru avoids robotic delivery if you don't hand it a word-for-word teleprompter script."},
                {"speaker": "host_b", "cue": "Explain character cards + beat-guided improv", "text": "Explain character cards (persona, relationship, shared context, sparse asymmetric beats) plus reference audio across 60–180 s chapters for genuine reactions."},
                {"speaker": "host_a", "cue": "Relatable radio show-notes analogy", "text": "Compare it to briefing two radio hosts with bullet-point show notes, and ask where improv shines versus where guardrails matter."},
                {"speaker": "host_b", "cue": "Closing takeaway + bridge to retakes and mixing", "text": "Summarize why ultra-short clips kill rhythm while modular chapter cards unlock chemistry and painless retakes."},
            ],
            "haru_cues": {
                "background": (
                    "Most synthetic podcasts sound stiff because conventional TTS reads literal lines verbatim with no awareness of conversational timing."
                ),
                "situation_a": (
                    "Alex grounds the idea with a radio show-notes analogy and probes where improvisation needs guardrails."
                ),
                "situation_b": (
                    "Maya explains why asymmetric character cards and longer chapter windows preserve spontaneous chemistry, then bridges to retakes and mixing."
                ),
            },
            "stems": {
                "host_a_wav": "scenes/sc_03/host_a.wav",
                "host_b_wav": "scenes/sc_03/host_b.wav",
                "sfx_wav": "scenes/sc_03/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_04",
            "order": 3,
            "title": "Chapter Retakes, Mixing & Sign-Off",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "Highlight single-chapter retakes", "text": "Explain modular retakes: if one chapter drifts, re-roll only that chapter (or compare parallel takes) without touching the rest of the episode."},
                {"speaker": "host_a", "cue": "Appreciate isolated alignment + 3-bus stereo mix", "text": "Highlight how per-stem transcription keeps overlapping words, Track 3 SFX anchors, and stereo panning (Host A left, Host B right, SFX center) locked."},
                {"speaker": "host_b", "cue": "Synthesize episode takeaway + warm teaser", "text": "Tie the whole stack together: one workstation GPU becomes a complete zero-bleed conversational podcast studio."},
                {"speaker": "host_a", "cue": "Warm complete episode sign-off", "text": "Wrap up Episode 14 warmly, thank listeners for tuning in, and say goodbye until next week!"},
            ],
            "haru_cues": {
                "background": (
                    "Final chapter of Episode 14, wrapping up how modular chapters and isolated vocal stems transform post-production mixing."
                ),
                "situation_a": (
                    "Alex appreciates clean multi-bus mixing and delivers a warm, upbeat episode sign-off."
                ),
                "situation_b": (
                    "Maya shares why single-chapter retakes are her favorite workflow win, lands the big takeaway, and joins Alex in saying goodbye."
                ),
            },
            "stems": {
                "host_a_wav": "scenes/sc_04/host_a.wav",
                "host_b_wav": "scenes/sc_04/host_b.wav",
                "sfx_wav": "scenes/sc_04/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
    ]
    return normalize_project(proj)


def example_project_payload_zh(*, project_id: str | None = None) -> dict[str, Any]:
    """Seed a full-length 4-chapter (~8 minute, 4 beats / 120 s per chapter) pure-Chinese conversational podcast engineered for natural Haru banter."""
    proj = new_project_payload("第18期 · 为什么越想早睡越熬到凌晨", project_id=project_id)
    proj["language"] = "zh"
    proj["relationship"] = (
        "林远和苏晚是合作多年的中文播客搭档，平时就爱互怼拆台——林远代表嘴硬爱找借口的普通上班族，"
        "苏晚总拿反直觉的科学事实笑着拆穿他。"
    )
    proj["topic_or_draft"] = (
        "一期节奏明快、有观点交锋的中文科普与生活对谈播客，两位主播拆解“明明很困却舍不得睡”的幕后真相："
        "（1）为什么白天越累晚上越想刷手机，心理学里的“报复性熬夜”到底在补偿什么；"
        "（2）护眼模式为什么治不好熬夜，真正让大脑停不下来的是十几秒一次的短视频即时刺激；"
        "（3）下午四点的冰美式与周末补觉为什么是最隐蔽的两个睡眠陷阱（咖啡因五到六小时半衰期与周末“社交时差”）；"
        "（4）抛开反人性的十点断网口号，两个真正能坚持下来的温和早睡办法与节目收尾。"
    )
    proj["speakers"]["host_a"] = {
        **default_host("host_a"),
        "name": "林远",
        "pan": -0.20,
        "volume_db": -0.5,
        "gender": "沉稳男中音",
        "speaking_style": (
            "林远三十二岁，是一位做了多年科普对谈的播客主理人，也是平时嘴硬爱熬夜的普通上班族代表。"
            "他声线沉稳洪亮、节奏从容，表达接地气，擅长讲自己生活里的真实糗事。"
            "他天生带着温和的怀疑精神，总喜欢站在普通人的立场替常见习惯辩解并追问搭档，"
            "被拆台时会爽朗大笑，顺势把话题推向更深的讨论。"
        ),
        "backchannels": ["嗯", "真的假的", "有道理"],
        "backchannel_level": "mid",
        "voice_description": (
            "A male voice: early thirties, warm resonant standard Mandarin baritone with clear studio projection, "
            "crisp articulation, relaxed yet energetic conversational rhythm, and a wry, approachable sense of humor. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "大家好，今天想和大家聊一个几乎每个人都有共鸣的话题。"
            "明明白天已经累得不行，晚上躺下却总想再刷一会儿手机，结果一抬头就过了凌晨。"
            "这背后其实不全是自制力的问题，咱们慢慢把它聊透。"
        ),
        "voice_language": "Chinese",
    }
    proj["speakers"]["host_b"] = {
        **default_host("host_b"),
        "name": "苏晚",
        "pan": 0.20,
        "volume_db": -0.5,
        "gender": "清亮女中音",
        "speaking_style": (
            "苏晚二十八岁，是行为科学与健康专栏编辑，思维敏锐、最爱拆穿生活里的伪常识。"
            "她声线清亮干脆、语速偏轻快，聊到反直觉的科研数据时特别来劲。"
            "她反应极快、风趣直接，经常第一时间笑着拆穿林远的各种熬夜借口，"
            "用具体数字和接地气的比喻讲清生理机制，既犀利又有分寸。"
        ),
        "backchannels": ["哈哈", "等一下", "确实"],
        "backchannel_level": "mid",
        "voice_description": (
            "A female voice: late twenties, bright clear standard Mandarin mezzo-soprano with crisp consonants, "
            "lively articulate conversational pacing, and warm, quick-witted studio energy. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "很多人一提到睡不好，第一反应就是把手机调成护眼模式，或者想着周末好好补一觉。"
            "但真正打乱作息的，往往是白天被忽略的小习惯。"
            "今天我们就用几个实打实的例子，把这些常见误区一次说清楚。"
        ),
        "voice_language": "Chinese",
    }
    proj["scenes"] = [
        {
            "scene_id": "sc_01",
            "order": 0,
            "title": "凌晨一点的倔强 · 为什么越累越舍不得睡",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "热情开场 + 自嘲熬夜翻车", "text": "热情开场第18期，自嘲昨晚发誓十一点前必睡却又刷手机到一点半。"},
                {"speaker": "host_b", "cue": "笑着拆台 + 点出报复性熬夜", "text": "笑着拆穿：这不是不困，而是心理学里的报复性熬夜——白天时间被工作切碎，只有深夜两小时才归自己。"},
                {"speaker": "host_a", "cue": "共鸣追问 + 质疑为何停不下", "text": "深有共鸣：一闭眼好像明天立刻要上班，追问为什么明明眼皮打架还是放不下手机。"},
                {"speaker": "host_b", "cue": "收束动机 + 引出屏幕陷阱", "text": "点出心理补偿只是前半段，顺势把话题引向手机屏幕真正让大脑停不下来的刺激机制。"},
            ],
            "haru_cues": {
                "background": (
                    "第18期中文科普对谈开场，聚焦很多上班族白天累到崩溃、晚上却舍不得闭眼入睡的日常矛盾。"
                ),
                "situation_a": "林远大方拿自己昨晚熬夜翻车当引子，带着普通上班族的共鸣追问背后原因。",
                "situation_b": "苏晚笑着拆穿林远的心理补偿，把话题自然过渡到下一章的屏幕机制。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_01/host_a.wav",
                "host_b_wav": "scenes/sc_01/host_b.wav",
                "sfx_wav": "scenes/sc_01/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_02",
            "order": 1,
            "title": "护眼模式救不了你 · 真正让大脑清醒的元凶",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "打破护眼模式与蓝光迷思", "text": "直接打破误区：屏幕蓝光只是配角，开了暖色护眼模式照样睡不着，关键在内容刺激本身。"},
                {"speaker": "host_a", "cue": "嘴硬反驳 + 举轻松视频为例", "text": "替自己辩解：睡前不打游戏，只看几条轻松的做饭或科普短视频，质疑这也能让大脑兴奋。"},
                {"speaker": "host_b", "cue": "拆解十几秒即时刺激机制", "text": "拆解短视频陷阱：每隔十几秒就抛一次反转、笑点或悬念，让大脑不断期待下一条更好看而关不了机。"},
                {"speaker": "host_a", "cue": "认栽总结 + 过渡到咖啡与补觉", "text": "笑着认栽每次说再看最后一条就过四十分钟，顺势引出白天喝咖啡和周末补觉两个更隐蔽的坑。"},
            ],
            "haru_cues": {
                "background": (
                    "很多人睡前习惯把手机调暗并打开护眼模式，以为挡住蓝光就能安心刷手机，结果依然越刷越精神。"
                ),
                "situation_a": "林远嘴硬辩解自己只看轻松的日常视频，被拆穿后痛快认栽并把话头引向白天习惯。",
                "situation_b": "苏晚先戳破蓝光背锅误区，再用接地气的机制拆穿短视频为什么让人停不下来。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_02/host_a.wav",
                "host_b_wav": "scenes/sc_02/host_b.wav",
                "sfx_wav": "scenes/sc_02/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_03",
            "order": 2,
            "title": "下午四点的美式与周末补觉 · 两个隐蔽睡眠陷阱",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "抛出下午喝美式照样睡着", "text": "拿自己当反例：每天下午三四点喝冰美式晚上照样睡得着，觉得咖啡对自己早不起作用。"},
                {"speaker": "host_b", "cue": "甩出五六小时半衰期真相", "text": "用数据拆穿：咖啡因半衰期长达五到六小时，占住腺苷受体，下午四点喝到晚上十点仍剩一半在削减深度睡眠。"},
                {"speaker": "host_a", "cue": "追问周末睡到中午能否补觉", "text": "继续追问：工作日缺的觉，周六周日一觉睡到中午十二点补回来，总该把亏空还上了。"},
                {"speaker": "host_b", "cue": "点破社交时差 + 引出实用解法", "text": "点破周末晚起三四小时会制造社交时差，像每周飞一趟跨时区航班导致周一更昏沉，并引出真正可执行的早睡办法。"},
            ],
            "haru_cues": {
                "background": (
                    "职场人最常见的两个习惯：下午靠冰美式续命，工作日睡不够就指望周末睡到中午补回来。"
                ),
                "situation_a": "林远自信拿自己的喝咖啡和周末补觉经验当反例，被生理数据打脸后顺势求实用解法。",
                "situation_b": "苏晚拿具体生理机制和数字笑着连拆两个错觉，干脆引向温和可坚持的早睡方案。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_03/host_a.wav",
                "host_b_wav": "scenes/sc_03/host_b.wav",
                "sfx_wav": "scenes/sc_03/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_04",
            "order": 3,
            "title": "不反人性的早睡指南 · 把夜晚还给睡眠",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "否决极端断网 + 提前快乐时间", "text": "吐槽一刀切十点断网越压抑越反弹，建议把属于自己的半小时快乐放空时间提前到晚饭后。"},
                {"speaker": "host_a", "cue": "赞同接招 + 充电线放离床两米", "text": "赞同这个思路，并补充最省意志力的土办法：把手机充电线放到离床两米远的书桌上增加阻力。"},
                {"speaker": "host_b", "cue": "幽默约定打卡 + 总结全期要点", "text": "顺势加上下午两点后少碰浓茶咖啡，笑着约定今晚两人互相监督打卡，别再嘴硬熬到凌晨。"},
                {"speaker": "host_a", "cue": "轻松温暖地向听众道别", "text": "痛快应下约定，感谢听众收听第18期，祝大家今晚睡个好觉并温暖道别！"},
            ],
            "haru_cues": {
                "background": (
                    "本期最后一章，抛开反人性的十点强制断网口号，分享普通人真正能坚持下来的温和早睡招数并收尾。"
                ),
                "situation_a": "林远赞同不靠硬扛意志力的办法，分享充电线放远妙招，爽快应下打卡并温暖道别。",
                "situation_b": "苏晚吐槽极端自律反人性，接住林远的妙招约好今晚互相监督，配合林远轻松收尾。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_04/host_a.wav",
                "host_b_wav": "scenes/sc_04/host_b.wav",
                "sfx_wav": "scenes/sc_04/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
    ]
    return normalize_project(proj)


def example_project_payload_ja(*, project_id: str | None = None) -> dict[str, Any]:
    """Seed a full-length 4-chapter (~8 minute, 4 beats / 120 s per chapter) pure-Japanese conversational podcast engineered for natural Haru banter."""
    proj = new_project_payload("第24回 · コンビニのおにぎりはなぜ毎年おいしくなるのか", project_id=project_id)
    proj["language"] = "ja"
    proj["relationship"] = (
        "健太と美咲は息の合った日本語ポッドキャストの共同ホスト。食いしん坊でツッコミ役の健太に対し、"
        "食文化ライターの美咲が裏話と豆知識で軽快に切り返す仲の良いコンビ。"
    )
    proj["topic_or_draft"] = (
        "日本の身近な食文化と日常の工夫を軽快な掛け合いで掘り下げる日本語ポッドキャスト："
        "（1）食べる直前に海苔とごはんを合わせるパリパリ包装の発明と、開ける瞬間の香りの秘密；"
        "（2）米粒をつぶさず空気を含ませる成形と、冷蔵庫より高い約二十度前後で運ぶ専用温度管理の仕組み；"
        "（3）実はコンビニ発で全国に定着したツナマヨの誕生秘話と、半熟卵やだし醤油など小さな定食のように進化した具材；"
        "（4）塩むすび・梅干し派とツナマヨ・鮭派による二人の推しおにぎり対決と、温かい番組エンディング。"
    )
    proj["speakers"]["host_a"] = {
        **default_host("host_a"),
        "name": "健太",
        "pan": -0.20,
        "volume_db": -0.5,
        "gender": "落ち着いた男声バリトン",
        "speaking_style": (
            "健太は三十二歳で、日常のちょっとした疑問や食文化を面白がるポッドキャスト進行役。"
            "温かみがあり聞き取りやすい低めの声で、落ち着いたテンポながらノリよくツッコミを入れる。"
            "大のツナマヨ好きで、最初は大量生産の食品に対して軽く懐疑的な姿勢を見せるが、"
            "具体的な裏話を聞くと素直に驚いて楽しく掘り下げるタイプ。"
        ),
        "backchannels": ["うん", "へえ", "たしかに"],
        "backchannel_level": "mid",
        "voice_description": (
            "A male voice: early thirties, warm clear standard Japanese baritone with crisp studio presence, "
            "steady conversational cadence, and a friendly, curious tone. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "こんにちは、健太です。普段何気なく手に取っている身近な食べ物にも、"
            "実は驚くほど細かい工夫が詰まっています。今日はその裏側を、わかりやすく楽しく紐解いていきましょう。"
        ),
        "voice_language": "Japanese",
    }
    proj["speakers"]["host_b"] = {
        **default_host("host_b"),
        "name": "美咲",
        "pan": 0.20,
        "volume_db": -0.5,
        "gender": "明るい女声メゾソプラノ",
        "speaking_style": (
            "美咲は二十八歳で、食文化と商品開発を取材してきたフードライター。"
            "明るく歯切れのいい声と軽快なテンポが持ち味で、温度管理や包装の工夫など現場のディテールを語るときに目が輝く。"
            "塩むすびと梅干しを愛するこだわり派で、健太の思い込みを笑いながらスパッと訂正し、"
            "わかりやすい具体例とユーモアで掛け合いを弾ませる。"
        ),
        "backchannels": ["ふふっ", "ちょっと待って", "そうそう"],
        "backchannel_level": "mid",
        "voice_description": (
            "A female voice: late twenties, bright clear standard Japanese mezzo-soprano with crisp articulation, "
            "lively conversational rhythm, and warm, witty studio energy. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "こんにちは、美咲です。おいしいものには必ずちゃんとした理由があって、"
            "温度や食感のちょっとした違いが満足感を大きく左右します。今日は具体的な裏話をたっぷりお届けしますね。"
        ),
        "voice_language": "Japanese",
    }
    proj["scenes"] = [
        {
            "scene_id": "sc_01",
            "order": 0,
            "title": "パリパリ海苔の魔法 · なぜコンビニおにぎりは飽きないのか",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "明るい挨拶＋身近な疑問を投げる", "text": "第24回を明るく切り出し、コンビニおにぎりは家で作るものと何が決定的に違うのか素朴な疑問を投げる。"},
                {"speaker": "host_b", "cue": "笑いながらツッコミ＋パリパリ包装", "text": "一九七〇年代後半に広まった三段階フィルム包装を紹介し、食べる直前まで海苔とごはんを分けて食感と香りを守る仕組みを語る。"},
                {"speaker": "host_a", "cue": "開け方の失敗談で笑いを取る", "text": "昔うまく開けられず海苔だけ残った大惨事の失敗談で笑いを取りつつ、開けた瞬間の香りの良さを認める。"},
                {"speaker": "host_b", "cue": "海苔の工夫を締め＋米の秘密へ橋渡し", "text": "海苔だけでなく、次は冷めてもふっくらおいしいごはんと温度管理の秘密へ自然に橋渡しする。"},
            ],
            "haru_cues": {
                "background": (
                    "第24回のオープニング。日本の日常に欠かせないコンビニおにぎりのおいしさを、身近な体験から軽快に掘り下げる。"
                ),
                "situation_a": "健太は素朴な疑問から入り、フィルムを開け損ねた失敗談で笑いを取りながら話を広げる。",
                "situation_b": "美咲は健太の失敗談に笑いながら海苔の工夫をテンポよく解説し、次のごはんの秘密へつなぐ。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_01/host_a.wav",
                "host_b_wav": "scenes/sc_01/host_b.wav",
                "sfx_wav": "scenes/sc_01/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_02",
            "order": 1,
            "title": "冷めてもふっくら · ごはんと温度管理の計算",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "握り方の常識を覆す", "text": "家でぎゅっと握ると硬くなるのに対し、成形機は米粒をつぶさず空気を抱き込んで口の中でほどける食感を作ると解説する。"},
                {"speaker": "host_a", "cue": "驚きの反応＋冷蔵との違いを質問", "text": "ほろっとほどける理由に驚きつつ、店に並ぶまで冷やしているのに硬くならない理由を素直に質問する。"},
                {"speaker": "host_b", "cue": "約二十度の専用温度帯を解説", "text": "冷蔵庫並みに冷やすとでんぷんが硬くなるため、おにぎり専用の約二十度前後で配送・陳列する温度管理の裏話を明かす。"},
                {"speaker": "host_a", "cue": "納得のまとめ＋具材の進化へ橋渡し", "text": "専用温度帯まで計算されたおいしさに納得し、次の具材の進化とツナマヨの話題へ橋渡しする。"},
            ],
            "haru_cues": {
                "background": (
                    "家で作ったおにぎりは冷めると硬くなりがちだが、コンビニのおにぎりはそのまま食べてもふっくらほどける。"
                ),
                "situation_a": "健太は意外な成形方法に素直に驚き、冷えているのに硬くならない疑問を美咲にぶつける。",
                "situation_b": "美咲は成形と温度管理の裏話を鮮やかに解説し、健太へ次の具材トークをパスする。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_02/host_a.wav",
                "host_b_wav": "scenes/sc_02/host_b.wav",
                "sfx_wav": "scenes/sc_02/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_03",
            "order": 2,
            "title": "ツナマヨ革命 · 具材が小さな定食になるまで",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "ツナマヨ愛を熱弁＋昔からあると思う", "text": "王様はツナマヨだと熱弁し、梅干しや鮭と同じくらい大昔からある伝統定番だと思い込んで語る。"},
                {"speaker": "host_b", "cue": "笑いながら訂正＋コンビニ発の定番", "text": "笑いながら訂正し、ツナマヨは実は一九八〇年代にコンビニ発で全国に定着した比較的新しい定番だと明かす。"},
                {"speaker": "host_a", "cue": "意外な事実に驚く＋豪華具材に触れる", "text": "コンビニ発と知って素直に驚き、最近の半熟卵やだし醤油仕立てなど小さな定食のような豪華具材で盛り上がる。"},
                {"speaker": "host_b", "cue": "具材の配置を締め＋推し対決へ橋渡し", "text": "ひと口目から具に当たる配置計算を締めつつ、最後は二人の最強推しおにぎり対決へ橋渡しする。"},
            ],
            "haru_cues": {
                "background": (
                    "コンビニのおにぎり棚には梅干しや鮭だけでなく、ツナマヨや豪華な総菜系まで多彩な具材が並ぶ。"
                ),
                "situation_a": "健太はツナマヨを昔からの伝統具材だと信じて熱弁し、訂正されて素直に驚きつつ最近の豪華具材を語る。",
                "situation_b": "美咲は健太の思い込みを楽しく訂正し、具材配置の工夫を添えて最後の推し対決へつなぐ。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_03/host_a.wav",
                "host_b_wav": "scenes/sc_03/host_b.wav",
                "sfx_wav": "scenes/sc_03/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
        {
            "scene_id": "sc_04",
            "order": 3,
            "title": "結局どれを選ぶ？ · 二人の推しおにぎりと締め",
            "target_duration_s": 120,
            "duration_samples": 2880000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "塩むすびと梅干し派として勝負を挑む", "text": "新作が並んでも最後は米の甘さと塩加減がわかる塩むすびと紀州梅に戻ると主張する。"},
                {"speaker": "host_a", "cue": "ツナマヨと焼き鮭で楽しく応戦", "text": "忙しい日のツナマヨと焼き鮭の満足感は別格だと応戦し、話していたらお腹がすいて収録後に買いに行きそうと笑う。"},
                {"speaker": "host_b", "cue": "笑いながら共感＋番組全体のまとめ", "text": "笑いながら共感し、身近な一個の裏側を知ると普段の昼ごはんが少し楽しくなると全体をまとめる。"},
                {"speaker": "host_a", "cue": "温かくリスナーへ感謝と締めの挨拶", "text": "リスナーの推し具材も呼びかけつつ、聴いてくれた感謝を伝えて温かく番組を締めくくる！"},
            ],
            "haru_cues": {
                "background": (
                    "第24回のエンディング。シンプル派と食べ応え派による二人の推しおにぎり対決で盛り上がり、温かく番組を締めくくる。"
                ),
                "situation_a": "健太はツナマヨ・焼き鮭派として楽しく応戦し、リスナーへ温かく感謝を伝えて番組を締める。",
                "situation_b": "美咲は塩むすび・梅干し派として譲らず笑い合い、全体のまとめを添えて健太のエンディングに寄り添う。",
            },
            "stems": {
                "host_a_wav": "scenes/sc_04/host_a.wav",
                "host_b_wav": "scenes/sc_04/host_b.wav",
                "sfx_wav": "scenes/sc_04/sfx.wav",
            },
            "words": [],
            "sfx_cues": [],
        },
    ]
    return normalize_project(proj)


def parse_beat_at_s(value: Any) -> int | float | None:
    """Parse an optional non-negative beat trigger timestamp in seconds (capped at 3600 s)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    clamped = round(min(3600.0, parsed), 1)
    return int(clamped) if clamped.is_integer() else clamped


def _unique_takes(history: list) -> list[dict[str, Any]]:
    """Keep the newest metadata per take ID, honoring pins on older duplicates."""
    unique = {}
    for item in history:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("take_id") or "").strip()
        if not _TAKE_ID_RE.fullmatch(tid):
            continue
        if tid not in unique:
            unique[tid] = {**item, "take_id": tid}
        elif item.get("pinned"):
            unique[tid]["pinned"] = True
    return list(unique.values())


def _take_metadata(scene_id: str, tk: dict[str, Any]) -> dict[str, Any]:
    tid = tk["take_id"]
    tk_samples = max(0, int(tk.get("duration_samples") or 0))
    tk_tx = tk.get("render_transcript") if isinstance(tk.get("render_transcript"), dict) else {}
    tk_entry: dict[str, Any] = {
        "take_id": tid,
        "created_at": str(tk.get("created_at") or ""),
        "duration_samples": tk_samples,
        "duration_s": round(tk_samples / float(SAMPLE_RATE_NATIVE), 2) if tk_samples > 0 else 0.0,
        "guidance_scale": round(_clamp(float(tk.get("guidance_scale") or DEFAULT_GUIDANCE_SCALE), *GUIDANCE_RANGE), 2),
        "director_tweak": str(tk.get("director_tweak") or "").strip()[:500],
        "render_transcript": {
            "host_a": str(tk_tx.get("host_a") or "").strip()[:4000],
            "host_b": str(tk_tx.get("host_b") or "").strip()[:4000],
        },
        "host_a_wav": f"scenes/{scene_id}/takes/{tid}/host_a.wav",
        "host_b_wav": f"scenes/{scene_id}/takes/{tid}/host_b.wav",
    }
    tk_label = " ".join(str(tk.get("label") or "").split())[:40]
    if tk_label:
        tk_entry["label"] = tk_label
    if tk.get("pinned"):
        tk_entry["pinned"] = True
    if isinstance(tk.get("decision"), dict) and tk["decision"].get("status"):
        tk_entry["decision"] = deepcopy(tk["decision"])
    return tk_entry


def normalize_scene(raw: dict[str, Any], index: int) -> dict[str, Any]:
    scene_id = str(raw.get("scene_id") or f"sc_{index + 1:02d}").strip()
    if not _SCENE_ID_RE.match(scene_id):
        scene_id = f"sc_{index + 1:02d}"

    raw_lines = raw.get("display_script") or []
    display_script: list[dict[str, Any]] = []
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        spk = str(item.get("speaker") or "host_a").strip().lower()
        if spk not in {"host_a", "host_b"}:
            spk = "host_b" if spk in {"b", "speaker_b", "cohost", "co-host"} else "host_a"
        text = " ".join(str(item.get("text") or "").split()).strip()
        cue = " ".join(str(item.get("cue") or item.get("intent") or "").split()).strip()[:160]
        at_s = parse_beat_at_s(item.get("at_s"))
        if text:
            entry: dict[str, Any] = {"speaker": spk, "text": text}
            if cue:
                entry["cue"] = cue
            if at_s is not None:
                entry["at_s"] = at_s
            display_script.append(entry)

    cues_raw = raw.get("haru_cues") if isinstance(raw.get("haru_cues"), dict) else {}
    shared_bg = str(cues_raw.get("background") or "").strip()
    situation_a = str(cues_raw.get("situation_a") or "").strip()
    situation_b = str(cues_raw.get("situation_b") or "").strip()

    first_speaker = str(raw.get("first_speaker") or "").strip().lower()
    if first_speaker not in {"host_a", "host_b"}:
        first_speaker = display_script[0]["speaker"] if display_script else "host_a"

    raw_samples = int(raw.get("duration_samples") or 0)
    if raw_samples > 0:
        # Quantize to Haru 7.5 Hz frame boundaries (N * 3200 samples) when positive.
        frames = max(1, round(raw_samples / FRAME_SAMPLES))
        duration_samples = frames * FRAME_SAMPLES
    else:
        duration_samples = 0

    guidance = _clamp(float(raw.get("guidance_scale") or DEFAULT_GUIDANCE_SCALE), *GUIDANCE_RANGE)
    target_duration_s = int(
        round(
            _clamp(
                float(raw.get("target_duration_s") or DEFAULT_SCENE_DURATION_S),
                float(SCENE_DURATION_RANGE_S[0]),
                float(SCENE_DURATION_RANGE_S[1]),
            )
        )
    )

    # Always derive stem paths canonically from validated `scene_id` to prevent path traversal.
    stems = {
        "host_a_wav": f"scenes/{scene_id}/host_a.wav",
        "host_b_wav": f"scenes/{scene_id}/host_b.wav",
        "sfx_wav": f"scenes/{scene_id}/sfx.wav",
    }

    words: list[dict[str, Any]] = []
    for w_idx, w in enumerate(raw.get("words") or []):
        if not isinstance(w, dict):
            continue
        word_text = str(w.get("word") or "").strip()
        if not word_text:
            continue
        w_spk = "host_b" if str(w.get("speaker") or "").strip().lower() == "host_b" else "host_a"
        start_ms = max(0, int(round(float(w.get("start_ms") or 0))))
        end_ms = max(start_ms + 20, int(round(float(w.get("end_ms") or (start_ms + 200)))))
        words.append({
            "id": str(w.get("id") or f"w_{w_idx}"),
            "speaker": w_spk,
            "word": word_text,
            "start_ms": start_ms,
            "end_ms": end_ms,
        })

    sfx_cues: list[dict[str, Any]] = []
    seen_cues: set[str] = set()
    for c_idx, cue in enumerate(raw.get("sfx_cues") or []):
        if not isinstance(cue, dict):
            continue
        raw_cid = str(cue.get("cue_id") or f"sfx_{c_idx + 1:02d}").strip()
        cue_id = raw_cid if _CUE_ID_RE.match(raw_cid) else f"sfx_{c_idx + 1:02d}"
        while cue_id in seen_cues:
            cue_id = f"sfx_{len(seen_cues) + 1:02d}"
        seen_cues.add(cue_id)
        prompt = " ".join(str(cue.get("prompt") or "").split()).strip()
        if not prompt:
            continue
        raw_role = str(cue.get("role") or "").strip().lower()
        role = raw_role if raw_role in SFX_ROLES else ""
        r_spec = sfx_role_spec(role)
        reason = " ".join(str(cue.get("reason") or "").split()).strip()[:200]
        raw_motif = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cue.get("motif_id") or "").strip()).strip("_-")[:40]
        motif_id = raw_motif if (raw_motif and _MOTIF_ID_RE.match(raw_motif)) else ""
        default_dur = float(r_spec["default_duration_s"]) if role else 2.0
        default_gain = float(r_spec["default_gain_db"]) if role else -10.0
        cue_file = f"scenes/_motifs/{motif_id}.wav" if motif_id else f"scenes/{scene_id}/{cue_id}.wav"
        cue_pan = round(_clamp(float(cue.get("pan") or 0.0), -1.0, 1.0), 2)
        cue_loop = bool(cue["loop"]) if "loop" in cue else bool(r_spec["default_loop"] if role else False)
        cue_out: dict[str, Any] = {
            "cue_id": cue_id,
            "anchor_word_id": str(cue.get("anchor_word_id") or (words[0]["id"] if words else "")),
            "offset_ms": int(round(float(cue.get("offset_ms") or 0))),
            "prompt": prompt,
            "duration_s": round(_clamp(float(cue.get("duration_s") or default_dur), 0.3, 45.0), 2),
            "gain_db": round(_clamp(float(cue.get("gain_db") if cue.get("gain_db") is not None else default_gain), -30.0, 0.0), 1),
            "pan": cue_pan,
            "loop": cue_loop,
            "muted": bool(cue.get("muted", False)),
            "file": cue_file,
        }
        if role:
            cue_out["role"] = role
        if motif_id:
            cue_out["motif_id"] = motif_id
        if reason:
            cue_out["reason"] = reason
        if cue.get("decision_fit") is not None:
            try:
                cue_out["decision_fit"] = max(0, min(100, int(round(float(cue["decision_fit"])))))
            except (TypeError, ValueError):
                pass
        sfx_cues.append(cue_out)

    raw_tx = raw.get("render_transcript") if isinstance(raw.get("render_transcript"), dict) else {}
    render_transcript = {
        "host_a": str(raw_tx.get("host_a") or "").strip()[:4000],
        "host_b": str(raw_tx.get("host_b") or "").strip()[:4000],
    }

    take_history: list[dict[str, Any]] = []
    unpinned_kept = 0
    for tk in _unique_takes(raw.get("take_history") or []):
        is_pinned = bool(tk.get("pinned", False))
        if not is_pinned:
            if unpinned_kept >= MAX_ARCHIVED_TAKES:
                continue
            unpinned_kept += 1
        take_history.append(_take_metadata(scene_id, tk))

    out_scene: dict[str, Any] = {
        "scene_id": scene_id,
        "order": index,
        "title": " ".join(str(raw.get("title") or f"Scene {index + 1}").split())[:120],
        "language": normalize_language_code(raw.get("language"), allow_auto=False, allow_inherit=True),
        "target_duration_s": target_duration_s,
        "duration_samples": duration_samples,
        "first_speaker": first_speaker,
        "guidance_scale": round(guidance, 2),
        "director_tweak": str(raw.get("director_tweak") or "").strip()[:500],
        "embed_prev_summary": bool(raw.get("embed_prev_summary", False)),
        "needs_retake": bool(raw.get("needs_retake", False)),
        "take_pinned": bool(raw.get("take_pinned", False)),
        "display_script": display_script,
        "haru_cues": {
            **({"background": shared_bg} if shared_bg else {}),
            "situation_a": situation_a,
            "situation_b": situation_b,
        },
        "render_transcript": render_transcript,
        "stems": stems,
        "aligned_stems_sig": str(raw.get("aligned_stems_sig") or "").strip()[:120],
        "words": words,
        "sfx_cues": sfx_cues,
        "take_history": take_history,
    }
    if isinstance(raw.get("decision"), dict) and raw["decision"].get("status"):
        out_scene["decision"] = dict(raw["decision"])
    if isinstance(raw.get("script_decision"), dict) and raw["script_decision"].get("status"):
        out_scene["script_decision"] = dict(raw["script_decision"])
    if isinstance(raw.get("last_refine"), dict) and raw["last_refine"].get("applied_at"):
        lr = raw["last_refine"]
        out_scene["last_refine"] = {
            "applied_at": str(lr.get("applied_at") or "")[:40],
            "backup_take_id": str(lr.get("backup_take_id") or "")[:40],
            "cuts_applied": max(0, int(lr.get("cuts_applied") or 0)),
            "muted_spans": max(0, int(lr.get("muted_spans") or 0)),
            "deleted_spans": max(0, int(lr.get("deleted_spans") or 0)),
            "original_duration_s": round(max(0.0, float(lr.get("original_duration_s") or 0.0)), 2),
            "refined_duration_s": round(max(0.0, float(lr.get("refined_duration_s") or 0.0)), 2),
            "removed_s": round(max(0.0, float(lr.get("removed_s") or 0.0)), 2),
            "summary": " ".join(str(lr.get("summary") or "").split())[:240],
        }
    return out_scene


def normalize_project(raw: dict[str, Any]) -> dict[str, Any]:
    pid = str(raw.get("project_id") or _slug_id("pod")).strip()
    if not _PROJECT_ID_RE.match(pid):
        raise H3Error("Invalid podcast project ID.")
    export_sr = int(raw.get("export_sample_rate") or 32000)
    if export_sr not in EXPORT_SAMPLE_RATES:
        export_sr = 32000

    raw_speakers = raw.get("speakers") if isinstance(raw.get("speakers"), dict) else {}
    speakers: dict[str, dict[str, Any]] = {}
    for role in ("host_a", "host_b"):
        base = default_host(role)
        incoming = raw_speakers.get(role) if isinstance(raw_speakers.get(role), dict) else {}
        merged = {**base, **incoming}
        merged["preset_id"] = str(merged.get("preset_id") or "").strip()
        merged["name"] = " ".join(str(merged.get("name") or base["name"]).split())[:60] or base["name"]
        merged["pan"] = round(_clamp(float(merged.get("pan") if merged.get("pan") is not None else base["pan"]), -1.0, 1.0), 2)
        merged["volume_db"] = round(_clamp(float(merged.get("volume_db") if merged.get("volume_db") is not None else -0.5), -24.0, 6.0), 1)
        merged["gender"] = str(merged.get("gender") or base["gender"]).strip()[:80]
        merged["speaking_style"] = str(merged.get("speaking_style") or base["speaking_style"]).strip()[:1500]
        merged["voice_description"] = " ".join(
            str(merged.get("voice_description") if merged.get("voice_description") is not None else base["voice_description"]).split()
        )[:2000]
        merged["preview_text"] = " ".join(
            str(merged.get("preview_text") if merged.get("preview_text") is not None else base["preview_text"]).split()
        )[:1000]
        merged["voice_language"] = str(merged.get("voice_language") or base["voice_language"]).strip()[:40] or "Auto"
        bc = merged.get("backchannels")
        if isinstance(bc, str):
            bc = [item.strip() for item in bc.split(",") if item.strip()]
        elif isinstance(bc, list):
            bc = [str(item).strip() for item in bc if str(item).strip()]
        else:
            bc = list(base["backchannels"])
        merged["backchannels"] = bc[:12]
        raw_bc_lvl = str(merged.get("backchannel_level") or "").strip().lower()
        merged["backchannel_level"] = raw_bc_lvl if raw_bc_lvl in {"low", "mid", "high"} else ""
        base_av = default_avatar(role)
        raw_av = merged.get("avatar") if isinstance(merged.get("avatar"), dict) else {}
        av_id = str(raw_av.get("avatar_id") if raw_av.get("avatar_id") is not None else base_av["avatar_id"]).strip().lower()
        if av_id and not re.match(r"^[a-z0-9][a-z0-9_-]{0,63}$", av_id):
            av_id = base_av["avatar_id"]
        try:
            av_scale = round(_clamp(float(raw_av.get("scale") if raw_av.get("scale") is not None else base_av["scale"]), 0.5, 1.8), 2)
        except (TypeError, ValueError):
            av_scale = base_av["scale"]
        merged["avatar"] = {
            "enabled": bool(raw_av.get("enabled", base_av["enabled"])),
            "avatar_id": av_id,
            "flip_x": bool(raw_av.get("flip_x", base_av["flip_x"])),
            "scale": av_scale,
        }
        speakers[role] = merged

    base_serving = default_serving()
    raw_serving = raw.get("serving") if isinstance(raw.get("serving"), dict) else {}
    serving = {**base_serving, **raw_serving}
    if serving.get("backend") not in SERVING_BACKENDS:
        serving["backend"] = DEFAULT_SERVING_BACKEND
    serving["endpoint_url"] = _validate_endpoint_url(str(serving.get("endpoint_url") or ""))
    fallback_port = default_port_for_backend(serving["backend"])
    min_port = 1 if is_cloud_serving_backend(serving["backend"]) else 1024
    serving["port"] = max(min_port, min(65535, int(serving.get("port") or fallback_port)))
    fallback_model = default_model_for_backend(serving["backend"])
    serving["model_path"] = str(serving.get("model_path") or fallback_model).strip() or fallback_model
    serving["sleep_mode"] = "off" if str(serving.get("sleep_mode") or "auto").lower() == "off" else "auto"
    raw_par = serving.get("parallel_scenes")
    try:
        par_val = int(raw_par) if raw_par is not None else base_serving["parallel_scenes"]
    except (TypeError, ValueError):
        par_val = DEFAULT_PARALLEL_SCENES
    serving["parallel_scenes"] = max(1, min(MAX_PARALLEL_SCENES, par_val))
    if serving["backend"] == "fish_realtime1_mini":
        serving["max_model_len"] = normalize_fish_context_tokens(
            serving.get("max_model_len"),
            default=FISH_REALTIME_DEFAULT_CONTEXT,
        )
    elif serving["backend"] == "minicpm_o":
        serving["max_model_len"] = normalize_minicpm_context_tokens(
            serving.get("max_model_len"),
            default=MINICPM_DEFAULT_CONTEXT,
        )
    else:
        serving["max_model_len"] = normalize_haru_context_tokens(
            serving.get("max_model_len"),
            default=base_serving["max_model_len"],
        )
    serving["beat_mode"] = default_beat_mode_for_backend(serving["backend"])

    raw_sfx_bus = raw.get("sfx_bus") if isinstance(raw.get("sfx_bus"), dict) else {}
    sfx_bus = {
        "gain_db": round(_clamp(float(raw_sfx_bus.get("gain_db") or 0.0), -24.0, 6.0), 1),
        "pan": round(_clamp(float(raw_sfx_bus.get("pan") or 0.0), -1.0, 1.0), 2),
        "profile": normalize_sfx_profile(raw_sfx_bus.get("profile"), allow_auto=True),
        "level": normalize_sfx_level(raw_sfx_bus.get("level"), allow_auto=True),
    }

    base_music = default_music_bus()
    raw_music_bus = raw.get("music_bus") if isinstance(raw.get("music_bus"), dict) else {}
    raw_music_file = str(raw_music_bus.get("file") or "").strip().replace("\\", "/")
    if raw_music_file and (
        raw_music_file.startswith("/")
        or ".." in Path(raw_music_file).parts
        or not raw_music_file.startswith("music/")
    ):
        raw_music_file = ""
    raw_music_model = str(raw_music_bus.get("model") or base_music["model"]).strip().lower()
    music_model = "upload" if raw_music_model == "upload" else normalize_music_model(raw_music_model)
    try:
        music_gain = round(_clamp(float(raw_music_bus.get("gain_db") if raw_music_bus.get("gain_db") is not None else base_music["gain_db"]), -24.0, 6.0), 1)
    except (TypeError, ValueError):
        music_gain = base_music["gain_db"]
    try:
        music_pan = round(_clamp(float(raw_music_bus.get("pan") if raw_music_bus.get("pan") is not None else base_music["pan"]), -1.0, 1.0), 2)
    except (TypeError, ValueError):
        music_pan = base_music["pan"]
    try:
        music_duck_db = round(_clamp(float(raw_music_bus.get("duck_depth_db") if raw_music_bus.get("duck_depth_db") is not None else base_music["duck_depth_db"]), 0.0, 18.0), 1)
    except (TypeError, ValueError):
        music_duck_db = base_music["duck_depth_db"]
    dur_model = MUSIC_MODEL_MUSIC3 if music_model == "upload" else music_model
    music_duration = clamp_music_duration(dur_model, raw_music_bus.get("duration_s", base_music["duration_s"]))
    music_bus = {
        "enabled": bool(raw_music_bus.get("enabled", False)),
        "file": raw_music_file,
        "name": " ".join(str(raw_music_bus.get("name") or "").split())[:120],
        "preset_name": " ".join(str(raw_music_bus.get("preset_name") or "").split())[:64],
        "model": music_model,
        "prompt": str(raw_music_bus.get("prompt") or "").strip()[:2000],
        "gain_db": music_gain,
        "pan": music_pan,
        "ducking": bool(raw_music_bus.get("ducking", False)),
        "duck_depth_db": music_duck_db,
        "duration_s": music_duration,
    }

    raw_identity = raw.get("sfx_identity") if isinstance(raw.get("sfx_identity"), dict) else None
    sfx_identity: dict[str, Any] | None = None
    if raw_identity:
        cleaned_ident: dict[str, Any] = {}
        if raw_identity.get("profile"):
            cleaned_ident["profile"] = normalize_sfx_profile(raw_identity.get("profile"), allow_auto=False)
        if raw_identity.get("level"):
            cleaned_ident["level"] = normalize_sfx_level(raw_identity.get("level"), allow_auto=False)
        if raw_identity.get("mood"):
            cleaned_ident["mood"] = " ".join(str(raw_identity.get("mood") or "").split())[:120]
        if raw_identity.get("palette"):
            cleaned_ident["palette"] = " ".join(str(raw_identity.get("palette") or "").split())[:300]
        if cleaned_ident:
            sfx_identity = cleaned_ident

    raw_scenes = raw.get("scenes") if isinstance(raw.get("scenes"), list) else []
    sorted_scenes = sorted(
        [s for s in raw_scenes if isinstance(s, dict)],
        key=lambda item: int(item.get("order", 0)),
    )
    scenes: list[dict[str, Any]] = []
    seen_scenes: set[str] = set()
    for idx, sc in enumerate(sorted_scenes):
        norm = normalize_scene(sc, idx)
        if norm["scene_id"] in seen_scenes:
            # Ensure unique scene_id so stems never collide on disk.
            norm = normalize_scene({**sc, "scene_id": next_scene_id(seen_scenes, start=idx + 1)}, idx)
        seen_scenes.add(norm["scene_id"])
        scenes.append(norm)

    out_proj: dict[str, Any] = {
        "project_id": pid,
        "title": " ".join(str(raw.get("title") or "Untitled Podcast").split())[:160] or "Untitled Podcast",
        "language": normalize_language_code(raw.get("language"), allow_auto=True),
        "relationship": " ".join(str(raw.get("relationship") or "").split())[:400],
        "topic_or_draft": str(raw.get("topic_or_draft") or ""),
        "input_mode": "draft" if str(raw.get("input_mode") or "topic") == "draft" else "topic",
        "sample_rate_native": SAMPLE_RATE_NATIVE,
        "export_sample_rate": export_sr,
        "serving": serving,
        "speakers": speakers,
        "sfx_bus": sfx_bus,
        "music_bus": music_bus,
        "scenes": scenes,
        "updated_at": str(raw.get("updated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
    }
    if sfx_identity:
        out_proj["sfx_identity"] = sfx_identity
    return out_proj


def estimate_scene_samples(scene: dict[str, Any], sample_rate: int = SAMPLE_RATE_NATIVE) -> int:
    """Fallback duration estimate (quantized to N * 3200 samples) before stems are rendered."""
    if int(scene.get("duration_samples") or 0) > 0:
        return int(scene["duration_samples"])
    target_sec = float(scene.get("target_duration_s") or DEFAULT_SCENE_DURATION_S)
    est_sec = _clamp(target_sec, float(SCENE_DURATION_RANGE_S[0]), float(SCENE_DURATION_RANGE_S[1]))
    frames = max(1, round(est_sec * sample_rate / FRAME_SAMPLES))
    return frames * FRAME_SAMPLES


_FILE_SIG_CACHE_LOCK = threading.Lock()
_FILE_SIG_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_FILE_SIG_CACHE_MAX = 4096
_LEGACY_FILE_SIG_RE = re.compile(r"^(\d+):(\d+)$")


def file_signature(path: Path | None) -> str:
    """Return a content-based size+blake2b fingerprint for a media file, or empty string if absent.

    Cached in memory by `(resolved_path, size, mtime_ns)` so repeat checks cost a single stat(),
    while persisted markers stay valid across Modal volume commits/remounts, redeploys, and copies
    where filesystem mtime precision changes.
    """
    if path is None:
        return ""
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return ""
    if not stat.S_ISREG(st.st_mode):
        return ""
    cache_key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _FILE_SIG_CACHE_LOCK:
        cached = _FILE_SIG_CACHE.get(cache_key)
        if cached is not None:
            _FILE_SIG_CACHE.move_to_end(cache_key)
            return cached
    try:
        digest = hashlib.blake2b(digest_size=12)
        with resolved.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        after = resolved.stat()
    except OSError:
        return ""
    sig = f"{after.st_size}:b2_{digest.hexdigest()}"
    if after.st_size == st.st_size and after.st_mtime_ns == st.st_mtime_ns:
        with _FILE_SIG_CACHE_LOCK:
            _FILE_SIG_CACHE[cache_key] = sig
            _FILE_SIG_CACHE.move_to_end(cache_key)
            while len(_FILE_SIG_CACHE) > _FILE_SIG_CACHE_MAX:
                _FILE_SIG_CACHE.popitem(last=False)
    return sig


def file_signature_matches(recorded: str, path: Path | None, *, current: str | None = None) -> bool:
    """Compare a recorded file signature against ``path``, supporting legacy `size:mtime_ns` markers."""
    rec = str(recorded or "").strip()
    cur = file_signature(path) if current is None else str(current or "").strip()
    if not rec and not cur:
        return True
    if not rec or not cur:
        return False
    if rec == cur:
        return True
    if path is None:
        return False
    m = _LEGACY_FILE_SIG_RE.match(rec)
    if not m:
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    rec_size, rec_ns = int(m.group(1)), int(m.group(2))
    if st.st_size != rec_size:
        return False
    if st.st_mtime_ns == rec_ns:
        return True
    # Modal Volumes may truncate mtime_ns to whole seconds across container remounts.
    return st.st_mtime_ns % 1_000_000_000 == 0 and (st.st_mtime_ns // 1_000_000_000) == (rec_ns // 1_000_000_000)


def _scene_has_stems(project_dir: Path | None, scene: dict[str, Any]) -> bool:
    if project_dir is None:
        return False
    stems = scene.get("stems") if isinstance(scene.get("stems"), dict) else {}
    rel_a = str(stems.get("host_a_wav") or "").strip()
    rel_b = str(stems.get("host_b_wav") or "").strip()
    if not rel_a or not rel_b:
        return False
    return (project_dir / rel_a).is_file() and (project_dir / rel_b).is_file()


def scene_stems_signature(project_dir: Path | None, scene: dict[str, Any]) -> str:
    """Return a content-based fingerprint of a scene's on-disk Host A / Host B WAV stems."""
    if project_dir is None:
        return ""
    stems = scene.get("stems") if isinstance(scene.get("stems"), dict) else {}
    rel_a = str(stems.get("host_a_wav") or "").strip()
    rel_b = str(stems.get("host_b_wav") or "").strip()
    if not rel_a or not rel_b:
        return ""
    sig_a = file_signature(project_dir / rel_a)
    sig_b = file_signature(project_dir / rel_b)
    if not sig_a or not sig_b:
        return ""
    return f"{sig_a}|{sig_b}"


def scene_stems_signature_matches(
    recorded: str,
    project_dir: Path | None,
    scene: dict[str, Any],
    *,
    current: str | None = None,
) -> bool:
    """Compare a recorded `host_a|host_b` stem signature against disk, supporting legacy mtime markers."""
    rec = str(recorded or "").strip()
    cur = scene_stems_signature(project_dir, scene) if current is None else str(current or "").strip()
    if not rec and not cur:
        return True
    if not rec or not cur:
        return False
    if rec == cur:
        return True
    if project_dir is None or "|" not in rec:
        return False
    rec_a, rec_b = rec.split("|", 1)
    stems = scene.get("stems") if isinstance(scene.get("stems"), dict) else {}
    rel_a = str(stems.get("host_a_wav") or "").strip()
    rel_b = str(stems.get("host_b_wav") or "").strip()
    if not rel_a or not rel_b:
        return False
    return file_signature_matches(rec_a, project_dir / rel_a) and file_signature_matches(rec_b, project_dir / rel_b)


def mix_sources(project: dict[str, Any], project_dir: Path) -> dict[str, Any]:
    """Ordered media inputs, independent of live mixer fader adjustments."""
    from .music import resolve_project_music_file

    bus = project.get("music_bus") or {}
    music = resolve_project_music_file(project_dir, project) if bus.get("enabled") else None
    return {
        "scenes": [[sc["scene_id"], scene_stems_signature(project_dir, sc)] for sc in project["scenes"]],
        "sfx": [file_signature(project_dir / sc["stems"]["sfx_wav"]) for sc in project["scenes"]],
        "music": file_signature(music),
        "music_path": bus.get("file") if music else "",
        "duck_depth_db": bus.get("duck_depth_db", 7.5) if music and bus.get("ducking") else None,
        "export_sample_rate": int(project.get("export_sample_rate") or 32000),
    }


def compute_timeline(project: dict[str, Any], project_dir: Path | None = None) -> dict[str, Any]:
    """Dynamically compute ripple-safe global offsets for every scene, word, and SFX cue."""
    sr = int(project.get("sample_rate_native") or SAMPLE_RATE_NATIVE)
    cursor_samples = 0
    scene_rows: list[dict[str, Any]] = []
    global_words: list[dict[str, Any]] = []
    global_cues: list[dict[str, Any]] = []

    for scene in project.get("scenes") or []:
        sid = scene["scene_id"]
        rendered_a = bool(project_dir and (project_dir / scene["stems"]["host_a_wav"]).is_file())
        rendered_b = bool(project_dir and (project_dir / scene["stems"]["host_b_wav"]).is_file())
        rendered_sfx = bool(project_dir and (project_dir / scene["stems"]["sfx_wav"]).is_file())

        dur_samples = int(scene.get("duration_samples") or 0)
        is_estimated = dur_samples <= 0
        effective_samples = estimate_scene_samples(scene, sr) if is_estimated else dur_samples

        start_samples = cursor_samples
        end_samples = cursor_samples + effective_samples
        start_ms = int(round(start_samples * 1000.0 / sr))
        end_ms = int(round(end_samples * 1000.0 / sr))
        dur_ms = end_ms - start_ms

        word_index: dict[str, dict[str, Any]] = {}
        sorted_words = sorted(scene.get("words") or [], key=lambda item: (item["start_ms"], item["speaker"]))
        words_a = [w for w in sorted_words if w["speaker"] == "host_a"]
        words_b = [w for w in sorted_words if w["speaker"] == "host_b"]
        overlap_word_ids: set[str] = set()
        overlap_count = 0
        ia = ib = 0
        while ia < len(words_a) and ib < len(words_b):
            wa, wb = words_a[ia], words_b[ib]
            lo = max(wa["start_ms"], wb["start_ms"])
            hi = min(wa["end_ms"], wb["end_ms"])
            if hi > lo + 30:
                overlap_count += 1
                overlap_word_ids.add(wa["id"])
                overlap_word_ids.add(wb["id"])
            if wa["end_ms"] <= wb["end_ms"]:
                ia += 1
            else:
                ib += 1

        for w in sorted_words:
            entry = {
                **w,
                "scene_id": sid,
                "global_start_ms": start_ms + w["start_ms"],
                "global_end_ms": start_ms + w["end_ms"],
                "overlap": w["id"] in overlap_word_ids,
            }
            word_index[w["id"]] = entry
            global_words.append(entry)

        scene_cues: list[dict[str, Any]] = []
        for cue in scene.get("sfx_cues") or []:
            anchor = word_index.get(cue.get("anchor_word_id") or "")
            if anchor:
                anchor_local_ms = anchor["end_ms"] if cue.get("role") in SFX_END_ANCHOR_ROLES else anchor["start_ms"]
            else:
                anchor_local_ms = 0
            local_trigger_ms = max(0, anchor_local_ms + int(cue.get("offset_ms") or 0))
            global_trigger_ms = max(0, start_ms + anchor_local_ms + int(cue.get("offset_ms") or 0))
            cue_path = (project_dir / cue["file"]) if project_dir else None
            cue_file_ready = bool(cue_path and cue_path.is_file())
            cue_entry = {
                **cue,
                "scene_id": sid,
                "anchor_word": anchor["word"] if anchor else "",
                "local_trigger_ms": local_trigger_ms,
                "global_trigger_ms": global_trigger_ms,
                "rendered": cue_file_ready,
                "file_sig": file_signature(cue_path) if cue_file_ready else "",
            }
            scene_cues.append(cue_entry)
            global_cues.append(cue_entry)

        rendered_stems = rendered_a and rendered_b
        stems_sig = scene_stems_signature(project_dir, scene) if rendered_stems else ""
        sfx_sig = file_signature(project_dir / scene["stems"]["sfx_wav"]) if (rendered_sfx and project_dir) else ""
        aligned_sig = str(scene.get("aligned_stems_sig") or "").strip()
        max_word_end_ms = max((int(w.get("end_ms") or 0) for w in sorted_words), default=0)
        stale_alignment = bool(
            rendered_stems
            and sorted_words
            and (
                (aligned_sig and stems_sig and not scene_stems_signature_matches(aligned_sig, project_dir, scene, current=stems_sig))
                or (not is_estimated and dur_ms > 0 and max_word_end_ms > dur_ms + 750)
            )
        )
        needs_align = bool(rendered_stems and (not sorted_words or stale_alignment))

        scene_rows.append({
            "scene_id": sid,
            "order": scene["order"],
            "title": scene["title"],
            "start_samples": start_samples,
            "end_samples": end_samples,
            "duration_samples": effective_samples,
            "frames": effective_samples // FRAME_SAMPLES,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": dur_ms,
            "estimated": is_estimated,
            "rendered_stems": rendered_stems,
            "rendered_sfx": rendered_sfx,
            "stems_sig": stems_sig,
            "sfx_sig": sfx_sig,
            "stale_alignment": stale_alignment,
            "needs_align": needs_align,
            "needs_retake": bool(scene.get("needs_retake", False)),
            "decision_score": (scene.get("decision") or {}).get("score") if isinstance(scene.get("decision"), dict) else None,
            "decision_pass": (scene.get("decision") or {}).get("pass") if isinstance(scene.get("decision"), dict) else None,
            "word_count": len(sorted_words),
            "overlap_count": overlap_count,
            "sfx_count": len(scene_cues),
        })
        cursor_samples = end_samples

    return {
        "sample_rate_native": sr,
        "total_samples": cursor_samples,
        "total_ms": int(round(cursor_samples * 1000.0 / sr)),
        "total_seconds": round(cursor_samples / float(sr), 3),
        "scenes": scene_rows,
        "words": global_words,
        "sfx_cues": global_cues,
    }


def _next_take_id(existing_ids: set[str]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%H%M%S")
    tid = f"tk_{stamp}_{uuid.uuid4().hex[:4]}"
    while tid in existing_ids:
        tid = f"tk_{stamp}_{uuid.uuid4().hex[:4]}"
    return tid


def _trim_scene_take_history(
    project_dir: Path,
    scene: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    max_takes: int = MAX_ARCHIVED_TAKES,
) -> None:
    """Keep all pinned takes plus up to `max_takes` newest unpinned takes, deleting pruned take directories."""
    sid = str(scene.get("scene_id") or "").strip()
    unpinned_limit = max(1, int(max_takes))
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    unpinned_count = 0
    for item in history:
        if bool(item.get("pinned", False)):
            kept.append(item)
        elif unpinned_count < unpinned_limit:
            kept.append(item)
            unpinned_count += 1
        else:
            dropped.append(item)
    for old in dropped:
        old_id = str(old.get("take_id") or "").strip()
        if old_id and _TAKE_ID_RE.match(old_id):
            old_dir = resolve_project_file(project_dir, f"scenes/{sid}/takes/{old_id}")
            shutil.rmtree(old_dir, ignore_errors=True)
    scene["take_history"] = kept


def archive_current_scene_take(
    project_dir: Path,
    scene: dict[str, Any],
    *,
    label: str = "",
    max_takes: int = MAX_ARCHIVED_TAKES,
) -> dict[str, Any] | None:
    """Copy a chapter's existing rendered stems into `scenes/<sid>/takes/<take_id>/` before overwriting."""
    sid = str(scene.get("scene_id") or "").strip()
    if not sid:
        return None
    cur_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
    cur_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
    if not (cur_a.is_file() and cur_b.is_file()):
        return None

    return _archive_take(project_dir, scene, {
        "duration_samples": scene.get("duration_samples"),
        "guidance_scale": scene.get("guidance_scale"),
        "director_tweak": scene.get("director_tweak"),
        "render_transcript": scene.get("render_transcript"),
        "pinned": scene.get("take_pinned"),
        "decision": scene.get("decision"),
        "label": label,
    }, (cur_a, cur_b), shutil.copy2, max_takes)


def _archive_take(
    project_dir: Path,
    scene: dict[str, Any],
    metadata: dict[str, Any],
    stems: tuple[Any, Any],
    write: Callable[[Any, Path], Any],
    max_takes: int,
) -> dict[str, Any]:
    history = _unique_takes(scene.get("take_history") or [])
    entry = _take_metadata(scene["scene_id"], {
        **metadata,
        "take_id": _next_take_id({item["take_id"] for item in history}),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    paths = [resolve_project_file(project_dir, entry[key]) for key in ("host_a_wav", "host_b_wav")]
    paths[0].parent.mkdir(parents=True, exist_ok=False)
    try:
        for stem, path in zip(stems, paths):
            write(stem, path)
    except Exception:
        shutil.rmtree(paths[0].parent, ignore_errors=True)
        raise
    _trim_scene_take_history(project_dir, scene, [entry, *history], max_takes=max_takes)
    return entry


def save_archived_scene_take(
    project_dir: Path,
    scene: dict[str, Any],
    *,
    stem_a: Any,
    stem_b: Any,
    guidance_scale: float,
    director_tweak: str = "",
    render_transcript: dict[str, str] | None = None,
    decision: dict[str, Any] | None = None,
    label: str = "",
    max_takes: int = MAX_ARCHIVED_TAKES,
) -> dict[str, Any]:
    """Write an in-memory alternate chapter take directly into `scenes/<sid>/takes/<take_id>/`."""
    from h3_app.audio import pcm

    sid = str(scene.get("scene_id") or "").strip()
    if not sid:
        raise H3Error("Cannot archive take for scene without scene_id.")
    return _archive_take(project_dir, scene, {
        "duration_samples": len(stem_a),
        "guidance_scale": guidance_scale,
        "director_tweak": director_tweak,
        "render_transcript": render_transcript,
        "decision": decision,
        "label": label,
    }, (stem_a, stem_b), lambda stem, path: pcm.write_wav(stem, SAMPLE_RATE_NATIVE, path), max_takes)


def reset_take_analysis(scene: dict[str, Any]) -> None:
    """Discard analysis tied to the previous active audio."""
    scene["words"] = []
    scene["aligned_stems_sig"] = ""
    scene["needs_retake"] = False
    scene.pop("decision", None)
    scene.pop("last_refine", None)


def restore_scene_take(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    take_id: str,
) -> dict[str, Any]:
    """Reversibly restore an archived chapter take back to the active stems (archiving the current take)."""
    scene = resolve_scene_index(project, scene_index)
    sid = scene["scene_id"]
    tid = str(take_id or "").strip()
    history = list(scene.get("take_history") or [])
    target = next((tk for tk in history if tk.get("take_id") == tid), None)
    if target is None:
        raise H3Error(f'Archived take "{tid}" was not found for {sid}.')

    src_a = resolve_project_file(project_dir, target["host_a_wav"])
    src_b = resolve_project_file(project_dir, target["host_b_wav"])
    if not (src_a.is_file() and src_b.is_file()):
        raise H3Error(f'Archived audio files for take "{tid}" are missing on disk.')

    with tempfile.TemporaryDirectory(prefix="podcast-restore-") as tmp:
        staged_a = Path(tmp) / "host_a.wav"
        staged_b = Path(tmp) / "host_b.wav"
        shutil.copy2(src_a, staged_a)
        shutil.copy2(src_b, staged_b)

        # Remove target from history first, archive the currently active take, then promote staged stems.
        scene["take_history"] = [tk for tk in history if tk.get("take_id") != tid]
        archive_current_scene_take(project_dir, scene)

        out_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
        out_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
        out_a.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged_a, out_a)
        shutil.copyfile(staged_b, out_b)

    old_take_dir = resolve_project_file(project_dir, f"scenes/{sid}/takes/{tid}")
    shutil.rmtree(old_take_dir, ignore_errors=True)

    scene["duration_samples"] = int(target.get("duration_samples") or scene.get("duration_samples") or 0)
    scene["guidance_scale"] = float(target.get("guidance_scale") or scene.get("guidance_scale") or DEFAULT_GUIDANCE_SCALE)
    scene["director_tweak"] = str(target.get("director_tweak") or "")
    scene["render_transcript"] = deepcopy(target.get("render_transcript") or {"host_a": "", "host_b": ""})
    scene["take_pinned"] = bool(target.get("pinned", False))
    reset_take_analysis(scene)
    if isinstance(target.get("decision"), dict) and target["decision"].get("status"):
        scene["decision"] = deepcopy(target["decision"])
        scene["needs_retake"] = not bool(scene["decision"].get("pass", True))
    return target


def set_scene_take_pinned(
    project: dict[str, Any],
    scene_index: int,
    *,
    take_id: str | None = None,
    pinned: bool = True,
) -> dict[str, Any]:
    """Pin or unpin the active take or an archived take so it is never auto-pruned on regeneration."""
    scene = resolve_scene_index(project, scene_index)
    sid = scene["scene_id"]
    flag = bool(pinned)
    tid = str(take_id or "").strip()
    if not tid:
        scene["take_pinned"] = flag
        return {"scene_id": sid, "take_id": None, "pinned": flag}
    history = list(scene.get("take_history") or [])
    target = next((tk for tk in history if tk.get("take_id") == tid), None)
    if target is None:
        raise H3Error(f'Archived take "{tid}" was not found for {sid}.')
    if flag:
        target["pinned"] = True
    else:
        target.pop("pinned", None)
    scene["take_history"] = history
    return {"scene_id": sid, "take_id": tid, "pinned": flag}


class PodcastStore:
    """Filesystem store keeping one folder per podcast project (`podcast_project.json` + stems)."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = path_lock(self.root)

    @classmethod
    def for_runtime(cls, runtime: RuntimeConfig) -> "PodcastStore":
        workspace = os.getenv("H3_WORKSPACE_DIR")
        base = Path(workspace) if workspace else runtime.outputs_dir / ".h3-workspace"
        return cls(base.resolve() / "podcast_projects")

    def project_dir(self, project_id: str) -> Path:
        pid = str(project_id or "").strip()
        if not _PROJECT_ID_RE.match(pid):
            raise H3Error("Invalid podcast project ID.")
        folder = (self.root / pid).resolve()
        if folder.parent != self.root:
            raise H3Error("Invalid podcast project path.")
        return folder

    def json_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "podcast_project.json"

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            if not self.root.is_dir():
                return items
            for folder in sorted(self.root.iterdir()):
                meta_file = folder / "podcast_project.json"
                if not folder.is_dir() or not meta_file.is_file():
                    continue
                try:
                    data = normalize_project(json.loads(meta_file.read_text(encoding="utf-8")))
                except (OSError, ValueError, H3Error):
                    continue
                # The picker needs counts and duration only, never word/cue timelines.
                sr = data["sample_rate_native"]
                samples = sum(sc["duration_samples"] or estimate_scene_samples(sc, sr) for sc in data["scenes"])
                rendered = sum(bool(_scene_has_stems(folder, sc)) for sc in data["scenes"])
                avatars = [
                    str(av["avatar_id"])
                    for role in ("host_a", "host_b")
                    if (av := ((data.get("speakers") or {}).get(role) or {}).get("avatar") or {}).get("enabled", True)
                    and av.get("avatar_id")
                ]
                items.append({
                    "project_id": data["project_id"],
                    "title": data["title"],
                    "scene_count": len(data["scenes"]),
                    "rendered_scenes": rendered,
                    "total_seconds": round(samples / sr, 3),
                    "updated_at": data["updated_at"],
                    "avatars": avatars,
                })
            items.sort(key=lambda item: item["updated_at"], reverse=True)
            return items

    def load(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            path = self.json_path(project_id)
            if not path.is_file():
                raise H3Error(f'Podcast project "{project_id}" was not found.')
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise H3Error(f"Could not read podcast project: {exc}") from exc
            return normalize_project(raw)

    def save(self, project: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            clean = normalize_project(project)
            clean["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            folder = self.project_dir(clean["project_id"])
            atomic_write_json(folder / "podcast_project.json", clean)
            return clean

    def edit(self, project_id: str, mutator: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        """Atomically load, mutate, and save a project under the shared store lock."""
        with self._lock:
            project = self.load(project_id)
            mutator(project)
            return self.save(project)

    def replace_script(self, project_id: str, mutator: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        """Commit a new script together with invalidation of its predecessor's audio."""
        with self._lock:
            project = self.load(project_id)
            mutator(project)
            folder = self.project_dir(project_id)
            with tempfile.TemporaryDirectory(dir=folder) as backup:
                moved = []
                try:
                    for name in ("scenes", "export", ".mp3_cache"):
                        original = folder / name
                        if original.exists():
                            detached = Path(backup) / name
                            original.rename(detached)
                            moved.append((detached, original))
                    return self.save(project)
                except Exception:
                    for detached, original in reversed(moved):
                        detached.rename(original)
                    raise

    def create(self, title: str = "Untitled Podcast", *, example: bool = False, example_language: str = "en") -> dict[str, Any]:
        payload = (
            example_project_payload(language=example_language)
            if example
            else new_project_payload(title)
        )
        if not example and title:
            payload["title"] = " ".join(str(title).split())[:160]
        return self.save(payload)

    def duplicate(self, project_id: str, new_title: str | None = None) -> dict[str, Any]:
        with self._lock:
            src_dir = self.project_dir(project_id)
            src = self.load(project_id)
            copy_data = deepcopy(src)
            new_id = _slug_id("pod")
            copy_data["project_id"] = new_id
            copy_data["title"] = (new_title or f"{src['title']} (Copy)").strip()[:160]
            dst_dir = self.project_dir(new_id)
            # Cached previews include the old source path. ZIPs embed the old project ID.
            shutil.copytree(src_dir, dst_dir, ignore=shutil.ignore_patterns(".mp3_cache", "*_production_bundle.zip"))
            return self.save(copy_data)

    def delete(self, project_id: str) -> None:
        with self._lock:
            folder = self.project_dir(project_id)
            if not folder.is_dir():
                raise H3Error(f'Podcast project "{project_id}" does not exist.')
            shutil.rmtree(folder)
