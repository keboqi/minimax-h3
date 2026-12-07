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

from h3_app.audio.music import (
    DEFAULT_LOOP_SECONDS,
    MUSIC_MODEL_MUSIC3,
    clamp_music_duration,
    normalize_music_model,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_gpu import HARU_DEFAULT_CONTEXT_TOKENS, normalize_haru_context_tokens

from .sfx_policy import (
    PODCAST_SFX_PRESETS,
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
ANCHOR_SECONDS = 20.0
PREV_TAIL_SECONDS = 3.5

DEFAULT_SERVING_BACKEND = "haru_vllm"
SERVING_BACKENDS = ("haru_vllm", "haru_llama")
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


_HARU_MODEL_ALIASES = {
    "nvfp4": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
    "4b": "higurashi-ai/Haru-4B",
    "bf16": "higurashi-ai/Haru-122B-A10B-Preview",
}


def default_serving() -> dict[str, Any]:
    backend = os.getenv("H3_PODCAST_HARU_BACKEND", DEFAULT_SERVING_BACKEND)
    default_par = DEFAULT_PARALLEL_SCENES if backend == "haru_vllm" else 1
    raw_par = os.getenv("H3_PODCAST_HARU_PARALLEL", str(default_par))
    try:
        par = max(1, min(MAX_PARALLEL_SCENES, int(raw_par)))
    except ValueError:
        par = default_par
    raw_model = os.getenv("H3_PODCAST_HARU_MODEL", "higurashi-ai/Haru-122B-A10B-Preview-NVFP4").strip()
    model_path = _HARU_MODEL_ALIASES.get(raw_model.lower(), raw_model) or _HARU_MODEL_ALIASES["nvfp4"]
    raw_ctx = os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip()
    max_model_len = normalize_haru_context_tokens(raw_ctx, default=HARU_DEFAULT_CONTEXT_TOKENS)
    return {
        "backend": backend,
        "endpoint_url": os.getenv("H3_PODCAST_HARU_URL", ""),
        "port": int(os.getenv("H3_PODCAST_HARU_PORT", "8098")),
        "model_path": model_path,
        "sleep_mode": os.getenv("H3_PODCAST_HARU_SLEEP", "auto"),
        "parallel_scenes": par,
        "max_model_len": max_model_len,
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
    """Seed a full-length 4-segment (~4 minute) conversational podcast episode (`en`, `zh`, or `ja`)."""
    norm_lang = normalize_language_code(language, allow_auto=False)
    if norm_lang == "zh":
        return example_project_payload_zh(project_id=project_id)
    if norm_lang == "ja":
        return example_project_payload_ja(project_id=project_id)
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
                {"speaker": "host_a", "cue": "Warm show intro + playful skepticism", "text": "Welcome back to the show—everyone thinks bigger models kill live audio latency, right?"},
                {"speaker": "host_b", "cue": "Chuckle + 10B active MoE reveal", "text": "Right—until sparse MoE keeps active parameters at ten billion per frame."},
                {"speaker": "host_a", "cue": "Curious hardware follow-up", "text": "So you can really fit a 122B full-duplex voice model on a single workstation GPU?"},
                {"speaker": "host_b", "cue": "Concrete NVFP4 proof (~80 GB on one Blackwell)", "text": "With NVFP4 routed experts, it sits around 80 gigs on one Blackwell card with zero multi-node overhead."},
                {"speaker": "host_a", "cue": "Closing takeaway + bridge to 7.5 Hz dual tracks", "text": "That solves the hardware bottleneck—and next up is how two live sessions actually stay in sync without bleeding into each other."},
            ],
            "haru_cues": {
                "situation_a": (
                    "Alex and Maya are opening episode 14 of their weekly tech podcast. "
                    "Background facts for this chapter: Haru-122B-A10B-Preview has 122 billion total parameters across 256 MoE experts, "
                    "but only 8 experts (~10B active parameters) run on each 133 ms audio frame, and quantization-aware NVFP4 packs "
                    "the experts into roughly 80 GB so the whole model lives on one 96 GB Blackwell workstation GPU. "
                    "Alex opens the show warmly, welcomes listeners, teases how people panic whenever they hear '122 billion parameters,' "
                    "and asks Maya how something that big can feel snappy in live voice conversation. He digs in with practical follow-up "
                    "questions about memory bandwidth and single-GPU practicality, then wraps this chapter cleanly with a crisp takeaway "
                    "bridging into how two live sessions stay in sync."
                ),
                "situation_b": (
                    "Alex and Maya are opening episode 14 of their weekly tech podcast. "
                    "Background facts for this chapter: Haru-122B uses sparse MoE (only 10B active parameters per token out of 122B total) "
                    "and quantization-aware NVFP4 for the routed experts while keeping attention, linear attention, and the VibeVoice audio codec "
                    "in bfloat16, fitting on a single 96 GB Blackwell GPU without multi-GPU network hops. "
                    "Maya reacts warmly to Alex's intro with a chuckle, breaks down why active parameters and local memory bandwidth matter "
                    "far more than headline parameter count, shares her excitement about running a 122B model on one deskside card, "
                    "and lets Alex land the chapter's closing takeaway and bridge smoothly toward 7.5 Hz dual-track streaming."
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
                {"speaker": "host_b", "cue": "Energetic pivot into 7.5 Hz architecture", "text": "At 7.5 Hz, every tick is 133 milliseconds—3,200 samples at 24 kHz."},
                {"speaker": "host_a", "cue": "Clarify cross-wiring + compare to studio mic bleed", "text": "And you cross-wire both sessions on every single tick?"},
                {"speaker": "host_b", "cue": "Payoff: live overlap with zero-bleed stems", "text": "Frame A feeds session B directly, so laughs and interruptions stay on completely isolated stems."},
                {"speaker": "host_a", "cue": "Closing takeaway + bridge to character cards", "text": "Clean isolated tracks fix the audio engineering—which leads right into how you actually direct the hosts without making them sound scripted."},
            ],
            "haru_cues": {
                "situation_a": (
                    "In chapter 2 of their podcast, Maya shifts the conversation to how two full-duplex AI sessions can talk "
                    "to each other like real co-hosts in a studio. Background facts: both hosts run simultaneously on one server "
                    "clocked at 7.5 Hz (133 ms / 3,200 samples at 24 kHz); Host A's generated frame feeds Host B's listener input "
                    "and Host B's frame feeds Host A's input, while recording two completely isolated mono WAV files with zero bleed. "
                    "Alex listens closely, compares it to fighting microphone bleed in real podcast studios, asks what happens when "
                    "both hosts laugh or interrupt at the same moment, and closes the chapter cleanly by bridging into how you direct the hosts."
                ),
                "situation_b": (
                    "In chapter 2 of their podcast, Maya enthusiastically explains how cross-wired full-duplex sessions work. "
                    "Background facts: every 133 ms tick (3,200 samples at 24 kHz), session A's output audio is piped into session B's "
                    "input stream and vice versa, so both hosts react live to each other's tone, pauses, and chuckles while saving "
                    "two sample-locked zero-bleed mono WAV stems. Maya kicks off the topic with energy, explains why traditional "
                    "turn-based TTS sounds stitched together compared to live 7.5 Hz listening, and lets Alex wrap the chapter cleanly into directing the hosts."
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
                {"speaker": "host_a", "cue": "Surprised realization about teleprompters", "text": "So you don't actually hand the model a word-for-word teleprompter script?"},
                {"speaker": "host_b", "cue": "Explain character cards + beat-guided improv", "text": "No—giving each host a persona and clear beat sheet produces way more natural timing and reactions."},
                {"speaker": "host_a", "cue": "Relatable radio show-notes analogy", "text": "It's more like briefing two real hosts with show notes before you hit record."},
                {"speaker": "host_b", "cue": "Closing takeaway + bridge to retakes and mixing", "text": "Exactly—character cards give you lifelike chemistry, and splitting the episode into modular chapters makes retakes and mixing effortless."},
            ],
            "haru_cues": {
                "situation_a": (
                    "In chapter 3 of their podcast, Alex brings up a surprising creative insight about directing full-duplex models. "
                    "Background facts: unlike conventional TTS that reads literal lines verbatim, Haru is conditioned on a character card "
                    "(persona, relationship, backchannel style, and shared scene background) plus a clean voice reference clip, so the two "
                    "hosts improvise natural phrasing, follow-ups, and laughs over a 1-minute segment. "
                    "Alex opens by comparing it to handing real podcast hosts bullet-point show notes instead of a robotic teleprompter, "
                    "asks Maya where improvisation shines versus where you want tighter guardrails, and lets Maya wrap the point into modular retakes and mixing."
                ),
                "situation_b": (
                    "In chapter 3 of their podcast, Alex asks Maya why full-duplex podcast models work better with character cards and "
                    "background briefs than rigid line-by-line scripts. Background facts: when each host gets a clear persona, shared facts, "
                    "and enough time (45–90 seconds per chapter) to build rhythm, real conversational dynamics—spontaneous backchannels, "
                    "thoughtful pauses, playful pushback—emerge naturally. Maya agrees enthusiastically, explains why ultra-short 10-second "
                    "clips never give speakers room to breathe, and wraps up the chapter cleanly by bridging into modular chapter retakes and 3-track mixing."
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
                {"speaker": "host_b", "cue": "Highlight single-chapter retakes", "text": "And if one chapter drifts, you only re-roll that chapter—not the whole episode."},
                {"speaker": "host_a", "cue": "Appreciate isolated alignment + 3-bus stereo mix", "text": "Plus transcribing each stem separately keeps overlapping subtitles and sound effects locked."},
                {"speaker": "host_b", "cue": "Synthesize episode takeaway + warm teaser", "text": "Put it all together and a single workstation becomes a full zero-bleed podcast studio."},
                {"speaker": "host_a", "cue": "Warm complete episode sign-off", "text": "That wraps up episode 14—thanks so much for listening everyone, and we will catch you next week!"},
            ],
            "haru_cues": {
                "situation_a": (
                    "Alex and Maya are bringing episode 14 to a close in the final chapter. "
                    "Background facts: structuring an episode into 1-minute chapters lets producers regenerate a single chapter with a "
                    "director tweak if a take drifts, while per-stem forced alignment transcribes Host A and Host B separately so overlapping "
                    "laughs never scramble word timestamps or word-anchored Track 3 sound effects. "
                    "Alex reacts to Maya's recap on post-production, highlights how liberating it is to mix three clean buses (Host A left, "
                    "Host B right, SFX center), and closes cleanly with a warm sign-off thanking listeners and teasing next week's show."
                ),
                "situation_b": (
                    "Alex and Maya are wrapping up episode 14 in the final chapter. "
                    "Background facts: modular podcast chapters chain each host's shared voice preset anchor with a short tail from the "
                    "previous chapter for seamless vocal continuity, while isolated stems make word-level alignment, subtle SFX placement, "
                    "and stereo mastering effortless. Maya kicks off the wrap-up by sharing her favorite part of the 3-track workflow, "
                    "sums up the big takeaway, and joins Alex for a cheerful, complete goodbye to close the episode."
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
    """Seed a full-length 4-chapter (~4 minute) pure-Chinese conversational podcast engineered for natural Haru banter."""
    proj = new_project_payload("第18期 · 为什么越想早睡越熬到凌晨", project_id=project_id)
    proj["language"] = "zh"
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
            "林远三十二岁，是一位做了多年科普对谈的播客主理人，也是典型的“嘴硬熬夜星人”。"
            "他声线沉稳洪亮、节奏从容，表达接地气，擅长讲自己生活里的真实糗事。"
            "他天生带着温和的怀疑精神，总喜欢替普通人找借口反问搭档“难道开个护眼模式、周末多睡会儿还不够吗”，"
            "被拆台时会爽朗大笑，顺势把话题推向更深的追问。"
        ),
        "backchannels": ["嗯", "真的假的", "有道理"],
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "热情开场 + 自嘲熬夜翻车", "text": "欢迎回到第18期节目，先自首一件事——昨晚我发誓十一点前必睡，结果一点半还在刷手机。"},
                {"speaker": "host_b", "cue": "笑着拆台 + 点出报复性熬夜", "text": "哈哈，你这不是不困，心理学管这叫报复性熬夜——白天时间全被工作切碎了，只有凌晨这两小时才真正归自己。"},
                {"speaker": "host_a", "cue": "共鸣追问 + 质疑为何停不下", "text": "太扎心了，好像一闭眼明天早上就立刻要上班，可为什么明明眼皮打架还是死活放不下手机？"},
                {"speaker": "host_b", "cue": "收束动机 + 引出屏幕陷阱", "text": "心里舍不得结束今天只是前半段，接下来真正把大脑彻底拽醒的，其实是手里那块屏幕的刺激机制。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "本期播客开场。共享事实：心理学把白天缺乏自主时间、晚上明知很困却故意晚睡的现象叫做“报复性熬夜”，"
                    "很多上班族白天被会议和消息塞满，只有晚上十一点后才觉得时间属于自己。"
                    "林远热情自然地向听众打招呼，大方自嘲昨晚发誓早睡又翻车到凌晨一点半，觉得一闭眼明天就得上班，"
                    "听完苏晚点破心理原因后顺势追问为什么明明很困却停不下来，自然引出下一段关于手机屏幕的话题。"
                ),
                "situation_b": (
                    "本期播客开场。共享事实：报复性熬夜本质上不是不困，而是用牺牲睡眠来抢回白天的掌控感；"
                    "一闭眼就意味着明天开始，所以大脑会本能地拖延入睡。"
                    "苏晚听完林远的自首忍不住笑着拆台，一针见血点出“报复性熬夜”的心理机制，"
                    "用大白话聊透为什么越忙越舍不得睡，并在收尾处顺势把话题引向手机屏幕和短视频如何把人彻底拽醒。"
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
            "title": "护眼模式救不了你 · 真正让大脑清醒的元凶",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "打破护眼模式与蓝光迷思", "text": "很多人以为睡前调暗亮度、打开护眼模式就能安心刷手机，其实蓝光只是配角，真正让你清醒的是内容本身。"},
                {"speaker": "host_a", "cue": "嘴硬反驳 + 举轻松视频为例", "text": "等一下，我睡前也不打游戏，就随便看几条做饭或者科普短视频，这也能把大脑弄兴奋？"},
                {"speaker": "host_b", "cue": "拆解十几秒即时刺激机制", "text": "恰恰最坑的就是短视频——每隔十几秒就给你一次反转或笑点，大脑一直等着下一条更好看，根本关不了机。"},
                {"speaker": "host_a", "cue": "认栽总结 + 过渡到咖啡与补觉", "text": "怪不得每次说再看最后一条就睡，结果一晃四十分钟就没了，说到这儿，其实白天喝咖啡和周末补觉的坑更隐蔽。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "紧接刚才聊到的手机屏幕继续展开，不要重新问候听众。共享事实：屏幕蓝光确实会轻微抑制褪黑素，"
                    "但更强的唤醒源是信息流每隔十几秒提供一次新鲜刺激和情绪起伏，让大脑持续分泌兴奋信号。"
                    "林远一开始还不服气，替自己辩解睡前只是随便刷点轻松的做饭和科普视频，"
                    "听完苏晚拆解“下一条更好看”的机制后笑着认栽，并顺着这个话题自然过渡到白天喝咖啡和周末补觉这两个更隐蔽的坑。"
                ),
                "situation_b": (
                    "紧接刚才的报复性熬夜直接切入屏幕话题，不要重新开场。共享事实：很多人开了暖色护眼模式依然失眠，"
                    "因为短视频十几秒一次的节奏转换、笑点和悬念会不断给大脑打鸡血，让人陷入“再看一条就睡”的循环。"
                    "苏晚率先打破“蓝光背锅”的误区，笑着反驳林远关于轻松视频无害的借口，讲透大脑停不下来的原因，"
                    "最后让林远顺势引出白天咖啡和周末补觉的话题。"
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
            "title": "下午四点的美式与周末补觉 · 两个隐蔽睡眠陷阱",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "抛出下午喝美式照样睡着", "text": "我自己每天下午三四点犯困就来一杯冰美式，晚上照样能睡着，总觉得咖啡对我早就不起作用了。"},
                {"speaker": "host_b", "cue": "甩出五六小时半衰期真相", "text": "能睡着不代表睡得深——咖啡因在体内的半衰期长达五到六个小时，下午四点喝下去，晚上十点还有一半在挡着深度睡眠。"},
                {"speaker": "host_a", "cue": "追问周末睡到中午能否补觉", "text": "那工作日少睡的觉，我周六周日一觉睡到中午十二点补回来，总该把亏空还上了吧？"},
                {"speaker": "host_b", "cue": "点破社交时差 + 引出实用解法", "text": "这反而会造出社交时差，就像每周硬飞一趟跨时区航班，周一早上只会更昏沉，接下来咱们聊聊普通人真正做得到的早睡办法。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "承接刚才的话题继续深挖白天的睡眠陷阱，不要重新开场。共享事实：咖啡因的体内半衰期约五到六小时，"
                    "下午四点喝一杯咖啡，到晚上十点仍有一半留在体内削减深度睡眠；周末比工作日推迟三四个小时起床会制造“社交时差”，"
                    "打乱生物钟导致周一更累。林远拿自己下午四点靠冰美式续命且自以为免疫的经历当反例，"
                    "被数据打脸后又追问周末补觉管不管用，听完苏晚拆解后把话头交给她引出实用解法。"
                ),
                "situation_b": (
                    "承接上一段继续拆解白天习惯，不要重新介绍节目。共享事实：咖啡因通过占住大脑里的腺苷受体让人感觉不到困，"
                    "半衰期五到六小时，即使入睡也会大幅压缩深度睡眠比例；周末暴睡到中午相当于强行倒时差，并不能真正还清工作日的睡眠债。"
                    "苏晚用干脆利落的数据拆穿林远“喝完照样睡得着”和“周末补觉回血”两个错觉，"
                    "最后干脆收束并顺势引出真正不反人性的早睡指南。"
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
            "title": "不反人性的早睡指南 · 把夜晚还给睡眠",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "否决极端断网 + 提前快乐时间", "text": "别一上来就逼自己十点断网，越压抑越反弹，不如把属于自己的半小时快乐时间提前到晚饭后。"},
                {"speaker": "host_a", "cue": "赞同接招 + 充电线放离床两米", "text": "这个办法确实好执行，再配上一招最土也最管用的——把充电线放到离床两米远的书桌上，躺下就别再伸手够手机。"},
                {"speaker": "host_b", "cue": "幽默约定打卡 + 总结全期要点", "text": "再加上下午两点后少碰浓茶和咖啡，今晚咱俩就互相监督试试看，别再嘴硬熬到凌晨了。"},
                {"speaker": "host_a", "cue": "轻松温暖地向听众道别", "text": "没问题，今天就聊到这儿，感谢大家的收听，也祝大家今晚都能睡个好觉，我们下期见！"},
            ],
            "haru_cues": {
                "situation_a": (
                    "承接上一段进入本期收尾，不要重新开场。共享事实：极端戒断手机往往让人更焦虑反弹，"
                    "更可持续的做法是把半小时专属放松时间提前到晚饭后、下午两点后减少咖啡因摄入，并用物理距离把手机充电线放在离床两米外。"
                    "林远笑着认同提前安排快乐时间的思路，补充把充电线放远这招最省意志力，"
                    "痛快接下苏晚的今晚早睡约定，最后用轻松温暖的话感谢听众收听并道别。"
                ),
                "situation_b": (
                    "承接上一段收尾本期节目，不要重新介绍节目。共享事实：改善报复性熬夜的关键不是靠意志力硬扛，"
                    "而是白天留出可控的放松窗口、下午两点后少碰浓茶咖啡、睡前减少随手刷手机的阻力设计。"
                    "苏晚先吐槽一刀切十点断网太反人性，抛出提前半小时放空的温和解法，"
                    "接住林远把充电线放远的妙招并笑着约好今晚互相监督，最后配合林远愉快地向听众道别。"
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


def example_project_payload_ja(*, project_id: str | None = None) -> dict[str, Any]:
    """Seed a full-length 4-chapter (~4 minute) pure-Japanese conversational podcast engineered for natural Haru banter."""
    proj = new_project_payload("第24回 · コンビニのおにぎりはなぜ毎年おいしくなるのか", project_id=project_id)
    proj["language"] = "ja"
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
            "大のツナマヨ好きで、最初は『工場のおにぎりなんてどれも同じでしょ』と軽く疑ってかかるが、"
            "具体的な裏話を聞くと素直に驚いて楽しく掘り下げるタイプ。"
        ),
        "backchannels": ["うん", "へえ", "たしかに"],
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
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "明るい挨拶＋身近な疑問を投げる", "text": "こんにちは、第24回の配信です。ふと思ったんですけど、コンビニのおにぎりって、家で作るのと何がそんなに違うんですかね。"},
                {"speaker": "host_b", "cue": "笑いながらツッコミ＋パリパリ包装", "text": "ふふっ、まず一番わかりやすいのが海苔ですよ。食べる直前までごはんと分けておくフィルムのおかげで、いつでもパリパリなんです。"},
                {"speaker": "host_a", "cue": "開け方の失敗談で笑いを取る", "text": "あれ最初はよく端っこが破れて、海苔だけ残る大惨事やってましたよ。でも開けた瞬間の香りはたしかに反則ですね。"},
                {"speaker": "host_b", "cue": "海苔の工夫を締め＋米の秘密へ橋渡し", "text": "しかも海苔だけじゃなくて、次は冷めてもふっくらおいしいごはんと温度管理の秘密がすごいんです。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "番組のオープニング。共有事実：コンビニおにぎりの代名詞であるパリパリ包装は、一九七〇年代後半に広まった"
                    "「食べる直前に海苔とごはんを合わせる」三段階フィルムの工夫で、運ぶあいだ海苔が湿気るのを防いでいる。"
                    "健太は明るくリスナーに挨拶して身近な疑問を投げ、昔うまく開けられず海苔が破れた失敗談を笑い話にしながら、"
                    "美咲の話を受けて次のごはんと温度管理の秘密へ自然につなぐ。"
                ),
                "situation_b": (
                    "番組のオープニング。共有事実：おにぎりの海苔はごはんの水分を吸うとすぐ噛み切りにくくなるため、"
                    "フィルムで完全に分けておき、食べる直前に十秒ほどで巻ける仕組みが食感と香りを守っている。"
                    "美咲は健太の素朴な疑問に笑いながら海苔フィルムの工夫を語り、失敗談にツッコミを入れつつ、"
                    "次は冷めてもおいしいごはんと温度管理の秘密へとテンポよく橋渡しする。"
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
            "title": "冷めてもふっくら · ごはんと温度管理の計算",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "握り方の常識を覆す", "text": "家でおにぎりをぎゅっと握ると冷めたとき硬くなりますよね。コンビニは米粒をつぶさず、空気を含ませるように成形しているんです。"},
                {"speaker": "host_a", "cue": "驚きの反応＋冷蔵との違いを質問", "text": "へえ、だからほろっとほどけるのか。でも店に並ぶまで冷やしてるのに、なんで硬くならないんですか？"},
                {"speaker": "host_b", "cue": "約二十度の専用温度帯を解説", "text": "そこが肝心で、冷蔵庫みたいにキンキンに冷やすと米のでんぷんが硬くなるから、おにぎり専用の約二十度前後で運んでいるんですよ。"},
                {"speaker": "host_a", "cue": "納得のまとめ＋具材の進化へ橋渡し", "text": "温度帯までおにぎり専用に組んでるならおいしさも納得です。続いて、具材の進化と定番ツナマヨの話も掘り下げましょう。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "前の海苔の話からそのまま続けて、番組の挨拶はやり直さない。共有事実：ごはんは冷蔵庫の温度帯（約五度以下）で冷やすと"
                    "でんぷんが硬くなりパサつくため、コンビニのおにぎりはお米が固まりにくい約二十度前後の専用温度帯で配送・陳列されている。"
                    "健太は「ぎゅっと握らない」と聞いて驚きつつ、店で冷やしているはずなのに硬くならない理由を素直に質問し、"
                    "温度管理の仕組みに感心して次の具材とツナマヨの話題へ自然につなぐ。"
                ),
                "situation_b": (
                    "前の話を受けてそのままごはんの秘密に入る（挨拶や番組紹介はしない）。共有事実：成形機は米粒をつぶさず"
                    "間にふわっと空気を抱き込むように形を作り、冷めても口の中でほどける食感を実現している。さらに約二十度前後の専用温度帯で"
                    "管理することででんぷんの劣化を防いでいる。美咲は健太の疑問にテンポよく答え、最後は具材の進化の話へスムーズに渡す。"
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
            "title": "ツナマヨ革命 · 具材が小さな定食になるまで",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "ツナマヨ愛を熱弁＋昔からあると思う", "text": "やっぱり王様はツナマヨですよね。梅干しや鮭と同じくらい、大昔から日本にある定番って感じがします。"},
                {"speaker": "host_b", "cue": "笑いながら訂正＋コンビニ発の定番", "text": "ちょっと待って、ツナマヨって実はコンビニがきっかけで全国に広まった、わりと新しい定番なんですよ。"},
                {"speaker": "host_a", "cue": "意外な事実に驚く＋豪華具材に触れる", "text": "えっ、そうだったんですか！最近は半熟卵とかだし醤油仕立てとか、もはや一個で小さな定食みたいですよね。"},
                {"speaker": "host_b", "cue": "具材の配置を締め＋推し対決へ橋渡し", "text": "ひと口目からちゃんと具に当たるように配置まで計算されてるんです。では次は、結局どの一個を選ぶか二人の推し対決で締めましょう。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "前の温度管理の話からそのまま具材の話題へ進む（番組紹介はやり直さない）。共有事実：ツナマヨネーズのおにぎりは"
                    "一九八〇年代にコンビニの商品として登場し、そこから一気に日本の国民的定番になった。"
                    "最近は煮卵やだし醤油仕立てなど、まるで小さな定食のような具材も増えている。"
                    "健太はツナマヨを昔からある伝統具材だと思い込んで熱弁し、美咲に訂正されて素直に驚きながら楽しく盛り上げる。"
                ),
                "situation_b": (
                    "前の話からそのまま具材の進化へ進める（挨拶はやり直さない）。共有事実：ツナマヨはコンビニ発のヒットから定着した定番で、"
                    "現代のおにぎりは「ひと口目から具に当たる」ように中心だけでなく角に近い位置まで具材の配置が工夫されている。"
                    "美咲は健太の思い込みを笑いながら訂正し、最近の贅沢具材や配置の工夫を軽快に紹介して、最後の推しおにぎり対決へつなぐ。"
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
            "title": "結局どれを選ぶ？ · 二人の推しおにぎりと締め",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "塩むすびと梅干し派として勝負を挑む", "text": "いろいろ豪華な新作が出ても、私は結局シンプルな塩むすびか紀州梅に戻っちゃうんですよね。米の甘さが一番わかるので。"},
                {"speaker": "host_a", "cue": "ツナマヨと焼き鮭で楽しく応戦", "text": "そこは譲れませんよ、忙しい日のツナマヨと焼き鮭の安心感は別格です。お腹すいてきたし収録終わったら買いに行きそう。"},
                {"speaker": "host_b", "cue": "笑いながら共感＋番組全体のまとめ", "text": "ふふっ、たしかに話してるだけで食べたくなりますね。身近な一個の裏側を知ると、いつもの昼ごはんもちょっと楽しくなります。"},
                {"speaker": "host_a", "cue": "温かくリスナーへ感謝と締めの挨拶", "text": "みなさんの推し具材もぜひ教えてくださいね。今日も最後まで聴いていただきありがとうございました、また次回お会いしましょう！"},
            ],
            "haru_cues": {
                "situation_a": (
                    "前の具材の話からそのまま最終パートの締めに入る（挨拶のやり直しはしない）。共有事実：シンプルな塩むすびや梅干しは"
                    "米本来の甘さと塩加減が際立ち、ツナマヨや焼き鮭は忙しい日の満足感が高い不動の人気定番。"
                    "健太は美咲の塩むすび推しにツナマヨと焼き鮭でユーモラスに応戦し、お腹がすいてきたと笑い合いながら、"
                    "最後はリスナーへ感謝を伝えて温かく番組を締めくくる。"
                ),
                "situation_b": (
                    "前の話からそのままエンディングの推し対決に入る（番組紹介はやり直さない）。共有事実：包装・温度・具材の工夫を知ると、"
                    "普段の一〇〇円台のおにぎりがぐっと面白く感じられる。"
                    "美咲は塩むすびと紀州梅への愛を語って健太と楽しく張り合い、身近な食の面白さをさらっとまとめたあと、"
                    "健太と一緒に明るくリスナーへお別れの挨拶をする。"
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
        cue = " ".join(str(item.get("cue") or item.get("intent") or "").split()).strip()[:160]
        if text:
            entry: dict[str, str] = {"speaker": spk, "text": text}
            if cue:
                entry["cue"] = cue
            display_script.append(entry)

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
    seen_takes: set[str] = set()
    unpinned_kept = 0
    for tk in raw.get("take_history") or []:
        if not isinstance(tk, dict):
            continue
        tid = str(tk.get("take_id") or "").strip()
        if not tid or not _TAKE_ID_RE.match(tid) or tid in seen_takes:
            continue
        is_pinned = bool(tk.get("pinned", False))
        if not is_pinned:
            if unpinned_kept >= MAX_ARCHIVED_TAKES:
                continue
            unpinned_kept += 1
        seen_takes.add(tid)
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
        if is_pinned:
            tk_entry["pinned"] = True
        if isinstance(tk.get("decision"), dict) and tk["decision"].get("status"):
            tk_entry["decision"] = dict(tk["decision"])
        take_history.append(tk_entry)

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
        "needs_retake": bool(raw.get("needs_retake", False)),
        "take_pinned": bool(raw.get("take_pinned", False)),
        "display_script": display_script,
        "haru_cues": {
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
    serving["max_model_len"] = normalize_haru_context_tokens(
        serving.get("max_model_len"),
        default=base_serving["max_model_len"],
    )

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


def scene_stems_signature(project_dir: Path | None, scene: dict[str, Any]) -> str:
    """Return a size+mtime fingerprint of a scene's on-disk Host A / Host B WAV stems."""
    if project_dir is None:
        return ""
    stems = scene.get("stems") if isinstance(scene.get("stems"), dict) else {}
    rel_a = str(stems.get("host_a_wav") or "").strip()
    rel_b = str(stems.get("host_b_wav") or "").strip()
    if not rel_a or not rel_b:
        return ""
    try:
        st_a = (project_dir / rel_a).stat()
        st_b = (project_dir / rel_b).stat()
    except OSError:
        return ""
    return f"{st_a.st_size}:{st_a.st_mtime_ns}|{st_b.st_size}:{st_b.st_mtime_ns}"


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

        rendered_stems = rendered_a and rendered_b
        stems_sig = scene_stems_signature(project_dir, scene) if rendered_stems else ""
        aligned_sig = str(scene.get("aligned_stems_sig") or "").strip()
        max_word_end_ms = max((int(w.get("end_ms") or 0) for w in sorted_words), default=0)
        stale_alignment = bool(
            rendered_stems
            and sorted_words
            and (
                (aligned_sig and stems_sig and aligned_sig != stems_sig)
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

    existing = [dict(item) for item in (scene.get("take_history") or []) if isinstance(item, dict)]
    existing_ids = {str(item.get("take_id") or "") for item in existing}
    take_id = _next_take_id(existing_ids)
    rel_a = f"scenes/{sid}/takes/{take_id}/host_a.wav"
    rel_b = f"scenes/{sid}/takes/{take_id}/host_b.wav"
    dst_a = resolve_project_file(project_dir, rel_a)
    dst_b = resolve_project_file(project_dir, rel_b)
    dst_a.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cur_a, dst_a)
    shutil.copy2(cur_b, dst_b)

    dur_samples = int(scene.get("duration_samples") or 0)
    entry: dict[str, Any] = {
        "take_id": take_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_samples": dur_samples,
        "duration_s": round(dur_samples / float(SAMPLE_RATE_NATIVE), 2) if dur_samples > 0 else 0.0,
        "guidance_scale": round(float(scene.get("guidance_scale") or DEFAULT_GUIDANCE_SCALE), 2),
        "director_tweak": str(scene.get("director_tweak") or "").strip()[:500],
        "render_transcript": deepcopy(scene.get("render_transcript") or {"host_a": "", "host_b": ""}),
        "host_a_wav": rel_a,
        "host_b_wav": rel_b,
    }
    if bool(scene.get("take_pinned", False)):
        entry["pinned"] = True
    if isinstance(scene.get("decision"), dict) and scene["decision"].get("status"):
        entry["decision"] = deepcopy(scene["decision"])

    _trim_scene_take_history(project_dir, scene, [entry, *existing], max_takes=max_takes)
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
    existing = [dict(item) for item in (scene.get("take_history") or []) if isinstance(item, dict)]
    existing_ids = {str(item.get("take_id") or "") for item in existing}
    take_id = _next_take_id(existing_ids)
    rel_a = f"scenes/{sid}/takes/{take_id}/host_a.wav"
    rel_b = f"scenes/{sid}/takes/{take_id}/host_b.wav"
    dst_a = resolve_project_file(project_dir, rel_a)
    dst_b = resolve_project_file(project_dir, rel_b)
    dst_a.parent.mkdir(parents=True, exist_ok=True)
    pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, dst_a)
    pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, dst_b)

    dur_samples = int(len(stem_a))
    tx = render_transcript if isinstance(render_transcript, dict) else {"host_a": "", "host_b": ""}
    entry: dict[str, Any] = {
        "take_id": take_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_samples": dur_samples,
        "duration_s": round(dur_samples / float(SAMPLE_RATE_NATIVE), 2) if dur_samples > 0 else 0.0,
        "guidance_scale": round(_clamp(float(guidance_scale), *GUIDANCE_RANGE), 2),
        "director_tweak": str(director_tweak or "").strip()[:500],
        "render_transcript": {
            "host_a": str(tx.get("host_a") or "").strip()[:4000],
            "host_b": str(tx.get("host_b") or "").strip()[:4000],
        },
        "host_a_wav": rel_a,
        "host_b_wav": rel_b,
    }
    clean_label = " ".join(str(label or "").split())[:40]
    if clean_label:
        entry["label"] = clean_label
    if isinstance(decision, dict) and decision.get("status"):
        entry["decision"] = deepcopy(decision)

    _trim_scene_take_history(project_dir, scene, [entry, *existing], max_takes=max_takes)
    return entry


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
    if isinstance(target.get("decision"), dict) and target["decision"].get("status"):
        scene["decision"] = deepcopy(target["decision"])
        scene["needs_retake"] = not bool(scene["decision"].get("pass", True))
    else:
        scene.pop("decision", None)
        scene["needs_retake"] = False
    scene["words"] = []
    scene["aligned_stems_sig"] = ""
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
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
            return self.save(copy_data)

    def delete(self, project_id: str) -> None:
        with self._lock:
            folder = self.project_dir(project_id)
            if not folder.is_dir():
                raise H3Error(f'Podcast project "{project_id}" does not exist.')
            shutil.rmtree(folder)
