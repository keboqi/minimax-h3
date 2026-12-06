"""Project state schema (`podcast_project.json`), dynamic ripple timeline, and persistence."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

SAMPLE_RATE_NATIVE = 24000
EXPORT_SAMPLE_RATES = (32000, 48000)
FRAME_SAMPLES = 3200  # 7.5 Hz tick (133.33 ms @ 24 kHz)
MUTUAL_PAD_FRAMES = 5  # ~667 ms of natural silence pause at scene end
FADE_MS = 30  # cosine fade to room tone at scene boundary
ANCHOR_SECONDS = 20.0
PREV_TAIL_SECONDS = 3.5

DEFAULT_SERVING_BACKEND = "haru_vllm"
SERVING_BACKENDS = ("haru_vllm", "haru_llama")
DEFAULT_PARALLEL_SCENES = 2
MAX_PARALLEL_SCENES = 4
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
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise H3Error("Haru endpoint URL must start with http:// or https:// and include a host.")
    return url.rstrip("/")


def _slug_id(prefix: str = "pod") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


_clamp = clamp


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
                "Curious and skeptical in a friendly way—he loves asking 'wait, how does that actually work in practice?' "
                "when someone glosses over an engineering detail, uses concrete everyday analogies, "
                "and laughs easily when his co-host teases him."
            ),
            "backchannels": ["right", "mm-hmm", "interesting"],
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
        "backchannels": ["haha", "wait, really?", "totally", "exactly"],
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
    }


def default_serving() -> dict[str, Any]:
    backend = os.getenv("H3_PODCAST_HARU_BACKEND", DEFAULT_SERVING_BACKEND)
    default_par = DEFAULT_PARALLEL_SCENES if backend == "haru_vllm" else 1
    raw_par = os.getenv("H3_PODCAST_HARU_PARALLEL", str(default_par))
    try:
        par = max(1, min(MAX_PARALLEL_SCENES, int(raw_par)))
    except ValueError:
        par = default_par
    return {
        "backend": backend,
        "endpoint_url": os.getenv("H3_PODCAST_HARU_URL", ""),
        "port": int(os.getenv("H3_PODCAST_HARU_PORT", "8098")),
        "model_path": os.getenv("H3_PODCAST_HARU_MODEL", "higurashi-ai/Haru-122B-A10B-Preview-NVFP4"),
        "sleep_mode": os.getenv("H3_PODCAST_HARU_SLEEP", "auto"),
        "parallel_scenes": par,
    }


def new_project_payload(title: str = "Untitled Podcast", *, project_id: str | None = None) -> dict[str, Any]:
    pid = project_id or _slug_id("pod")
    return {
        "project_id": pid,
        "title": " ".join(str(title or "Untitled Podcast").split())[:160] or "Untitled Podcast",
        "language": "auto",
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
        },
        "scenes": [],
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def example_project_payload(*, project_id: str | None = None) -> dict[str, Any]:
    """Seed a full-length 4-segment (~4 minute) conversational podcast episode with rich Haru personas & scene briefs."""
    proj = new_project_payload("Ep. 14 · Why 122B MoE Runs Live", project_id=project_id)
    proj["language"] = "en"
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "text": "Welcome back to the show—everyone thinks bigger models kill live audio latency, right?"},
                {"speaker": "host_b", "text": "Right—until sparse MoE keeps active parameters at ten billion per frame."},
                {"speaker": "host_a", "text": "So you can really fit a 122B full-duplex voice model on a single workstation GPU?"},
                {"speaker": "host_b", "text": "With NVFP4 routed experts, it sits around 80 gigs on one Blackwell card with zero multi-node overhead."},
            ],
            "haru_cues": {
                "situation_a": (
                    "Alex and Maya are opening episode 14 of their weekly tech podcast. "
                    "Background facts for this chapter: Haru-122B-A10B-Preview has 122 billion total parameters across 256 MoE experts, "
                    "but only 8 experts (~10B active parameters) run on each 133 ms audio frame, and quantization-aware NVFP4 packs "
                    "the experts into roughly 80 GB so the whole model lives on one 96 GB Blackwell workstation GPU. "
                    "Alex opens the show warmly, welcomes listeners, teases how people panic whenever they hear '122 billion parameters,' "
                    "and asks Maya how something that big can feel snappy in live voice conversation. He digs in with practical follow-up "
                    "questions about memory bandwidth, quantization quality, and whether it really beats smaller dense models."
                ),
                "situation_b": (
                    "Alex and Maya are opening episode 14 of their weekly tech podcast. "
                    "Background facts for this chapter: Haru-122B uses sparse MoE (only 10B active parameters per token out of 122B total) "
                    "and quantization-aware NVFP4 for the routed experts while keeping attention, linear attention, and the VibeVoice audio codec "
                    "in bfloat16, fitting on a single 96 GB Blackwell GPU without multi-GPU network hops. "
                    "Maya reacts warmly to Alex's intro with a chuckle, breaks down why active parameters and local memory bandwidth matter "
                    "far more than headline parameter count, shares her excitement about running a 122B model on a single deskside GPU, "
                    "and banters naturally with Alex as they set up the rest of the episode."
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "text": "At 7.5 Hz, every tick is 133 milliseconds—3,200 samples at 24 kHz."},
                {"speaker": "host_a", "text": "And you cross-wire both sessions on every single tick?"},
                {"speaker": "host_b", "text": "Frame A feeds session B directly, so laughs and interruptions stay on completely isolated stems."},
            ],
            "haru_cues": {
                "situation_a": (
                    "In chapter 2 of their podcast, Maya shifts the conversation to how two full-duplex AI sessions can talk "
                    "to each other like real co-hosts in a studio. Background facts: both hosts run simultaneously on one server "
                    "clocked at 7.5 Hz (133 ms / 3,200 samples at 24 kHz); Host A's generated frame feeds Host B's listener input "
                    "and Host B's frame feeds Host A's input, while recording two completely isolated mono WAV files with zero bleed. "
                    "Alex listens closely, compares it to fighting microphone bleed in real podcast studios, asks what happens when "
                    "both hosts laugh or interrupt at the same moment, and appreciates how clean separate stems are for editing."
                ),
                "situation_b": (
                    "In chapter 2 of their podcast, Maya enthusiastically explains how cross-wired full-duplex sessions work. "
                    "Background facts: every 133 ms tick (3,200 samples at 24 kHz), session A's output audio is piped into session B's "
                    "input stream and vice versa, so both hosts react live to each other's tone, pauses, and chuckles while saving "
                    "two sample-locked zero-bleed mono WAV stems. Maya kicks off the topic with energy, explains why traditional "
                    "turn-based TTS sounds stitched together compared to live 7.5 Hz listening, and riffs with Alex on real studio banter."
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "text": "So you don't actually hand the model a word-for-word teleprompter script?"},
                {"speaker": "host_b", "text": "No—giving each host a persona and scene background produces way more natural timing and reactions."},
                {"speaker": "host_a", "text": "It's more like briefing two real hosts before you hit record."},
            ],
            "haru_cues": {
                "situation_a": (
                    "In chapter 3 of their podcast, Alex brings up a surprising creative insight about directing full-duplex models. "
                    "Background facts: unlike conventional TTS that reads literal lines verbatim, Haru is conditioned on a character card "
                    "(persona, relationship, backchannel style, and shared scene background) plus a clean voice reference clip, so the two "
                    "hosts improvise natural phrasing, follow-ups, and laughs over a 1-minute segment. "
                    "Alex opens by comparing it to handing real podcast hosts bullet-point show notes instead of a robotic teleprompter, "
                    "asks Maya where improvisation shines versus where you want tighter guardrails, and shares a funny example of stiff radio reads."
                ),
                "situation_b": (
                    "In chapter 3 of their podcast, Alex asks Maya why full-duplex podcast models work better with character cards and "
                    "background briefs than rigid line-by-line scripts. Background facts: when each host gets a clear persona, shared facts, "
                    "and enough time (45–90 seconds per chapter) to build rhythm, real conversational dynamics—spontaneous backchannels, "
                    "thoughtful pauses, playful pushback—emerge naturally. Maya agrees enthusiastically, explains why ultra-short 10-second "
                    "clips never give speakers room to breathe, and trades stories with Alex about what makes a podcast feel genuinely human."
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "text": "And if one chapter drifts, you only re-roll that chapter—not the whole episode."},
                {"speaker": "host_a", "text": "Plus transcribing each stem separately keeps overlapping subtitles and sound effects locked."},
                {"speaker": "host_a", "text": "That wraps up episode 14—thanks for listening everyone!"},
            ],
            "haru_cues": {
                "situation_a": (
                    "Alex and Maya are bringing episode 14 to a close in the final chapter. "
                    "Background facts: structuring an episode into 1-minute chapters lets producers regenerate a single chapter with a "
                    "director tweak if a take drifts, while per-stem forced alignment transcribes Host A and Host B separately so overlapping "
                    "laughs never scramble word timestamps or word-anchored Track 3 sound effects. "
                    "Alex reacts to Maya's recap on post-production, highlights how liberating it is to mix three clean buses (Host A left, "
                    "Host B right, SFX center), and leads into a warm, friendly sign-off thanking listeners and teasing next week's show."
                ),
                "situation_b": (
                    "Alex and Maya are wrapping up episode 14 in the final chapter. "
                    "Background facts: modular podcast chapters chain each host's shared voice preset anchor with a short tail from the "
                    "previous chapter for seamless vocal continuity, while isolated stems make word-level alignment, subtle SFX placement, "
                    "and stereo mastering effortless. Maya kicks off the wrap-up by sharing her favorite part of the 3-track workflow, "
                    "banters warmly with Alex about their favorite moment from today's talk, and joins him for a cheerful, natural goodbye."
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


def normalize_scene(raw: dict[str, Any], index: int) -> dict[str, Any]:
    scene_id = str(raw.get("scene_id") or f"sc_{index + 1:02d}").strip()
    if not _SCENE_ID_RE.match(scene_id):
        scene_id = f"sc_{index + 1:02d}"

    raw_lines = raw.get("display_script") or []
    display_script: list[dict[str, str]] = []
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        spk = str(item.get("speaker") or "host_a").strip().lower()
        if spk not in {"host_a", "host_b"}:
            spk = "host_b" if spk in {"b", "speaker_b", "maya", "cohost", "co-host"} else "host_a"
        text = " ".join(str(item.get("text") or "").split()).strip()
        if text:
            display_script.append({"speaker": spk, "text": text})

    cues_raw = raw.get("haru_cues") if isinstance(raw.get("haru_cues"), dict) else {}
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
        sfx_cues.append({
            "cue_id": cue_id,
            "anchor_word_id": str(cue.get("anchor_word_id") or (words[0]["id"] if words else "")),
            "offset_ms": int(round(float(cue.get("offset_ms") or 0))),
            "prompt": prompt,
            "duration_s": round(_clamp(float(cue.get("duration_s") or 2.0), 0.3, 15.0), 2),
            "gain_db": round(_clamp(float(cue.get("gain_db") if cue.get("gain_db") is not None else -10.0), -24.0, 0.0), 1),
            "muted": bool(cue.get("muted", False)),
            "file": f"scenes/{scene_id}/{cue_id}.wav",
        })

    return {
        "scene_id": scene_id,
        "order": index,
        "title": " ".join(str(raw.get("title") or f"Scene {index + 1}").split())[:120],
        "language": normalize_language_code(raw.get("language"), allow_auto=False, allow_inherit=True),
        "target_duration_s": target_duration_s,
        "duration_samples": duration_samples,
        "first_speaker": first_speaker,
        "guidance_scale": round(guidance, 2),
        "director_tweak": str(raw.get("director_tweak") or "").strip()[:500],
        "display_script": display_script,
        "haru_cues": {
            "situation_a": situation_a,
            "situation_b": situation_b,
        },
        "stems": stems,
        "words": words,
        "sfx_cues": sfx_cues,
    }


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
        speakers[role] = merged

    base_serving = default_serving()
    raw_serving = raw.get("serving") if isinstance(raw.get("serving"), dict) else {}
    serving = {**base_serving, **raw_serving}
    if serving.get("backend") not in SERVING_BACKENDS:
        serving["backend"] = DEFAULT_SERVING_BACKEND
    serving["endpoint_url"] = _validate_endpoint_url(str(serving.get("endpoint_url") or ""))
    serving["port"] = max(1024, min(65535, int(serving.get("port") or 8098)))
    serving["model_path"] = str(serving.get("model_path") or base_serving["model_path"]).strip()
    serving["sleep_mode"] = "off" if str(serving.get("sleep_mode") or "auto").lower() == "off" else "auto"
    raw_par = serving.get("parallel_scenes")
    try:
        par_val = int(raw_par) if raw_par is not None else base_serving["parallel_scenes"]
    except (TypeError, ValueError):
        par_val = DEFAULT_PARALLEL_SCENES
    serving["parallel_scenes"] = max(1, min(MAX_PARALLEL_SCENES, par_val))

    raw_sfx_bus = raw.get("sfx_bus") if isinstance(raw.get("sfx_bus"), dict) else {}
    sfx_bus = {
        "gain_db": round(_clamp(float(raw_sfx_bus.get("gain_db") or 0.0), -24.0, 6.0), 1),
        "pan": round(_clamp(float(raw_sfx_bus.get("pan") or 0.0), -1.0, 1.0), 2),
    }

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

    return {
        "project_id": pid,
        "title": " ".join(str(raw.get("title") or "Untitled Podcast").split())[:160] or "Untitled Podcast",
        "language": normalize_language_code(raw.get("language"), allow_auto=True),
        "topic_or_draft": str(raw.get("topic_or_draft") or ""),
        "input_mode": "draft" if str(raw.get("input_mode") or "topic") == "draft" else "topic",
        "sample_rate_native": SAMPLE_RATE_NATIVE,
        "export_sample_rate": export_sr,
        "serving": serving,
        "speakers": speakers,
        "sfx_bus": sfx_bus,
        "scenes": scenes,
        "updated_at": str(raw.get("updated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
    }


def estimate_scene_samples(scene: dict[str, Any], sample_rate: int = SAMPLE_RATE_NATIVE) -> int:
    """Fallback duration estimate (quantized to N * 3200 samples) before stems are rendered."""
    if int(scene.get("duration_samples") or 0) > 0:
        return int(scene["duration_samples"])
    target_sec = float(scene.get("target_duration_s") or DEFAULT_SCENE_DURATION_S)
    est_sec = _clamp(target_sec, float(SCENE_DURATION_RANGE_S[0]), float(SCENE_DURATION_RANGE_S[1]))
    frames = max(1, round(est_sec * sample_rate / FRAME_SAMPLES))
    return frames * FRAME_SAMPLES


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
            anchor_local_ms = anchor["start_ms"] if anchor else 0
            local_trigger_ms = max(0, anchor_local_ms + int(cue.get("offset_ms") or 0))
            global_trigger_ms = max(0, start_ms + anchor_local_ms + int(cue.get("offset_ms") or 0))
            cue_file_ready = bool(project_dir and (project_dir / cue["file"]).is_file())
            cue_entry = {
                **cue,
                "scene_id": sid,
                "anchor_word": anchor["word"] if anchor else "",
                "local_trigger_ms": local_trigger_ms,
                "global_trigger_ms": global_trigger_ms,
                "rendered": cue_file_ready,
            }
            scene_cues.append(cue_entry)
            global_cues.append(cue_entry)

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
            "rendered_stems": rendered_a and rendered_b,
            "rendered_sfx": rendered_sfx,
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
                tl = compute_timeline(data, folder)
                rendered = sum(1 for sc in tl["scenes"] if sc["rendered_stems"])
                items.append({
                    "project_id": data["project_id"],
                    "title": data["title"],
                    "scene_count": len(data["scenes"]),
                    "rendered_scenes": rendered,
                    "total_seconds": tl["total_seconds"],
                    "updated_at": data["updated_at"],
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
                    for name in ("scenes", "export"):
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

    def create(self, title: str = "Untitled Podcast", *, example: bool = False) -> dict[str, Any]:
        payload = example_project_payload() if example else new_project_payload(title)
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
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
            return self.save(copy_data)

    def delete(self, project_id: str) -> None:
        with self._lock:
            folder = self.project_dir(project_id)
            if not folder.is_dir():
                raise H3Error(f'Podcast project "{project_id}" does not exist.')
            shutil.rmtree(folder)
