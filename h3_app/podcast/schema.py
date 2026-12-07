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
    """Seed a full-length 4-segment (~4 minute) conversational podcast episode (`en` or `zh`)."""
    if normalize_language_code(language, allow_auto=False) == "zh":
        return example_project_payload_zh(project_id=project_id)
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
    """Seed a full-length 4-chapter (~4 minute) Chinese conversational podcast with rich Haru personas & voice briefs."""
    proj = new_project_payload("第18期 · 一个人就是一座声音工作室", project_id=project_id)
    proj["language"] = "zh"
    proj["topic_or_draft"] = (
        "一期轻松深入的中文科技与创作对谈播客，两位主播聊聊个人创作者在 AI 时代如何用轻量流程做出专业级播客与影像内容："
        "（1）为什么过去录一期高质量双人播客要折腾麦克风串音、剪气口、反复补录，现在全双工独立音轨把这些痛点一次解决；"
        "（2）先用低成本 CPU 工作台打磨脚本、人设和混音，只在真正需要生成语音与对齐时短时唤醒 GPU，把算力成本压到最低；"
        "（3）AI 越能模仿自然插话和笑声，人类创作者真正不可替代的“人味”、观点锋芒和真实经历到底是什么；"
        "（4）从单集播客延伸到声音剧、多语配音与视觉内容，独立创作者下一步怎么做出有辨识度的作品。"
    )
    proj["speakers"]["host_a"] = {
        **default_host("host_a"),
        "name": "林远",
        "pan": -0.20,
        "volume_db": -0.5,
        "gender": "温润男中音",
        "speaking_style": (
            "林远三十出头，是一位做了六年播客的文化科技主理人，也拍过独立纪录片。他说话节奏沉稳、声线温润，有近场电台般的陪伴感。"
            "他善于用生活里的具体小事把复杂技术讲透，喜欢在搭档抛出一堆硬核参数时笑着追问“这对普通创作者到底有什么用”，"
            "遇到有共鸣的观点会自然地附和，被搭档调侃时也很放得开。"
        ),
        "backchannels": ["嗯嗯", "确实", "有意思", "对对对"],
        "voice_description": (
            "A male voice: early thirties, warm grounded Mandarin baritone with close-mic radio presence, "
            "clear articulation, steady conversational rhythm, and an approachable, thoughtful tone. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "欢迎回到深夜声音工作室。今天我们想聊一个很多创作者都在关心的话题：当工具越来越顺手，"
            "一个人到底能不能稳定做出有温度、有节奏的好节目。我们先从最真实的制作流程说起，慢慢拆开来看。"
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
            "苏晚二十八岁，是专注实时语音与音频工作流的产品工程师，同时也是重度播客听众。她语速偏轻快、吐字清脆，聊到巧妙的工程取舍时眼睛发亮。"
            "她反应极快、风趣直接，经常第一时间接话并给出真实体验和一手细节，既不盲吹概念也不泼冷水，"
            "擅长用接地气的类比和林远一唱一和，把技术聊得像朋友深夜聊天一样轻松。"
        ),
        "backchannels": ["哈哈", "等一下", "太真实了", "没错"],
        "voice_description": (
            "A female voice: late twenties, bright clear Mandarin mezzo-soprano with crisp consonants, "
            "lively conversational pacing, and warm, quick-witted studio energy. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "其实很多时候决定节目听感好不好的，并不是设备有多贵，而是对话节奏自不自然。"
            "如果两位主播的声音各自干净独立，笑声和插话互不干扰，后期微调和配音效都会轻松很多，也能把精力留给内容本身。"
        ),
        "voice_language": "Chinese",
    }
    proj["scenes"] = [
        {
            "scene_id": "sc_01",
            "order": 0,
            "title": "开场白 · 从串音噩梦到双轨自由",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "热情开场 + 抛出双人播客痛点", "text": "欢迎回到第18期，今天咱们聊个创作者最头疼的老问题——录双人播客到底有多费劲。"},
                {"speaker": "host_b", "cue": "笑着接梗吐槽串音崩溃", "text": "哈哈，光是一人笑场把另一人的麦也串进去，后期剪辑师就能当场崩溃。"},
                {"speaker": "host_a", "cue": "对比传统单句合成的机械感", "text": "而且传统语音合成总像两个人各念各的稿子，完全没有你一句我一句的火花。"},
                {"speaker": "host_b", "cue": "点出全双工零串音双轨的爽点", "text": "全双工双轨最爽的地方就是一边实时听着对方接话，一边还给你留出两道零串音的干净人声轨。"},
                {"speaker": "host_a", "cue": "本章收束 + 过渡到省钱算力节奏", "text": "声音自然又好剪这一关算是彻底打通了，接下来咱俩聊聊大家最关心的算力账怎么省着花。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "林远和苏晚正在录制第18期中文科技与创作对谈播客的开场章节。背景信息：传统线下录双人播客常遇到麦克风串音、"
                    "嘉宾插话盖住主讲人、录完发现某一段节奏不对却很难局部修补；而传统单句语音合成听起来像拼接朗读，缺乏真实对谈的呼吸感。"
                    "新一代全双工播客流程能在两位主播实时互听、自然插话和大笑的同时，分别导出两道完全独立的零串音人声轨道。"
                    "林远热情自然地开场问候听众，分享自己早年剪双人播客时遇到串音和补录的狼狈经历，听完苏晚对全双工零串音双轨的拆解后，"
                    "用一句完整总结自然收束本章，并顺势引出下一章的成本与算力省钱秘籍。"
                ),
                "situation_b": (
                    "林远和苏晚正在录制第18期中文播客的开场章节。背景信息：全双工双轨对话以每秒7.5次极低延迟互听，"
                    "两位主播能像坐在一个录音棚里那样自然附和、抢话和笑场，却在磁盘上分别保存完全零串音的独立音轨，后续无论做词级字幕还是局部重录都很从容。"
                    "苏晚听完林远的开场忍不住笑出声，顺着吐槽传统串音和机械拼贴配音的违和感，用通俗有趣的说法拆解全双工双轨为什么既自然又好剪，"
                    "配合林远在最后一个节拍平稳收束本章并自然过渡到算力成本话题。"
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
            "title": "省钱秘籍 · CPU备稿与GPU短时爆发",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "打破烧显卡误区", "text": "很多人一听大模型做播客就觉得烧显卡烧钱，其实最耗时间的环节根本用不着 GPU。"},
                {"speaker": "host_a", "cue": "呼应 CPU 工作台备稿与混音", "text": "对，写提纲、改人设、听成品挑毛病、调三轨音量，这些全在 CPU 工作台就能慢慢磨。"},
                {"speaker": "host_b", "cue": "点出短时 GPU 集中出活", "text": "把整集准备妥当再推到 Studio，集中几分钟跑完渲染和词级对齐，完事马上把项目拉回来。"},
                {"speaker": "host_a", "cue": "肯定单章重录与增量同步", "text": "而且哪一章不满意就只标那一章重录，增量同步不用把整集音频反复传来传去。"},
                {"speaker": "host_b", "cue": "本章收束 + 过渡到内容护城河", "text": "备稿在工作台、出活在棚里，成本门槛拉平之后，真正决定节目口碑的还是内容本身。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "进入第二章节，苏晚聊起如何把播客制作里的 GPU 算力开销降到最低。背景信息：一集播客80%的时间其实花在选题构思、"
                    "修改章节背景提示、试听参考声线、回听成片、微调音效触发毫秒偏移、以及三轨混音导出上——这些全都能在几乎零成本的 CPU Workshop 完成。"
                    "只有在真正需要合成人声、跑 Haru 批量章节渲染、词级对齐和生成音效素材时，才短暂打开 GPU Studio 集中跑完；"
                    "第二轮修片时，也只标记需要重录的那一两章，通过增量同步只传改动文件。林远一边听一边连连点头，拿拍片时的“前期磨剧本、进棚抢时间”作类比，"
                    "点赞只重录单章的省心设计，并配合苏晚平稳收束本章、过渡到内容护城河话题。"
                ),
                "situation_b": (
                    "进入第二章节，苏晚主动把话题转向创作者最关心的成本与效率问题。背景信息：把准备工作和审片混音留在便宜的 CPU Workshop，"
                    "把高算力的声音渲染、词级对齐和音效生成集中到短时 GPU 爆发里完成；审片时用压缩后的 MP3 试听秒开不卡顿，"
                    "改完某章备注再通过增量传输推回 Studio 只补录标记章节。苏晚兴致勃勃地算了一笔账，吐槽以前开着顶级显卡发呆改文案有多肉疼，"
                    "最后在收尾节拍用一句干脆利落的结论总结这套省钱节奏，并自然引出“工具拉平后什么最稀缺”的下一章话题。"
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
            "title": "内容护城河 · 工具拉平之后什么最稀缺",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_a",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_a", "cue": "抛出 AI 同质化审美疲劳担忧", "text": "技术门槛降下来是好事，但听众耳朵也变刁了，满大街都是四平八稳的“AI味”节目怎么办？"},
                {"speaker": "host_b", "cue": "点出真实事实与观点反差才是灵魂", "text": "所以千万别只丢一句话让模型自由发挥，真正好听的播客靠的是具体的事实、真实立场和鲜明反差。"},
                {"speaker": "host_a", "cue": "类比真人主播提纲与观点碰撞", "text": "就像给两位真人主播写详细提纲，留出发挥空间，但核心案例和观点碰撞得扎实。"},
                {"speaker": "host_b", "cue": "本章收束 + 过渡到混音收尾", "text": "说到底工具负责解放双手，创作者把心力留给真实故事，最后一步再用三轨混音把质感拉满。"},
            ],
            "haru_cues": {
                "situation_a": (
                    "进入第三章节，林远把视角从工具效率拉回到内容品质本身。背景信息：当大家都能轻松做出音质过关的节目，真正拉开差距的不再是技术门槛，"
                    "而是选题洞察、具体细节、鲜明的人物视角以及两个人之间的观点张力；给模型写好充实的背景事实和性格反差，远比照本宣科的流水账生动得多。"
                    "林远带着一点文化观察者的敏锐，提出“AI 同质化审美疲劳”的担忧，举例说明自己听播客时最受不了毫无营养的正确废话，"
                    "并和苏晚达成共识，让苏晚用一句有力总结收束本章并顺势引入最后的混音与收尾。"
                ),
                "situation_b": (
                    "进入第三章节，林远抛出“AI 工具普及后内容同质化”的问题。背景信息：再聪明的对话模型，如果没有扎实的背景资料、真实的争议点"
                    "和性格迥异的角色设定，聊两分钟也会变空洞；反之，当创作者把自己的调研笔记、亲身踩坑经历和犀利问题放进章节设定，节目立刻就有灵魂。"
                    "苏晚非常认同林远的判断，半开玩笑地说“模型再会捧哏，也替你经历不了凌晨三点改方案的崩溃”，"
                    "最后用一句干脆温暖的结论收束本章，并自然桥接到最后一章的三轨混音与节目收尾。"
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
            "title": "收尾彩蛋 · 从三轨混音到下期预告",
            "target_duration_s": 60,
            "duration_samples": 1440000,
            "first_speaker": "host_b",
            "guidance_scale": 1.7,
            "director_tweak": "",
            "display_script": [
                {"speaker": "host_b", "cue": "盘点三轨对齐混音与字幕导出", "text": "最后一步把两轨人声和第三轨音效对齐混音，再导出双语叠字字幕，一集节目就算大功告成。"},
                {"speaker": "host_a", "cue": "形容声像微调后的耳机临场感", "text": "而且左右微调声像之后，戴耳机听真的像咱俩坐在听众对面聊天。"},
                {"speaker": "host_b", "cue": "预告下期有声剧与跨语种配音", "text": "下期咱们顺便聊聊怎么把这套声音工作流延展到有声剧和多语种配音里，玩法更有意思。"},
                {"speaker": "host_a", "cue": "温暖完整地向听众道别", "text": "好啦，这就是第18期深夜声音工作室，感谢大家的收听，欢迎在评论区聊聊你最想做的主题，我们下期见！"},
            ],
            "haru_cues": {
                "situation_a": (
                    "林远和苏晚进入第18期节目的收尾章节。背景信息：完成各章渲染与独立词级对齐后，创作者可以在工作台里把少量精致音效锚定到具体词上，"
                    "用三轨推子微调左右声像（比如主播A偏左20%、主播B偏右20%、音效居中），一键导出立体声母带、分轨 WAV/MP3 和防重叠卡拉OK字幕。"
                    "林远接过苏晚对混音收尾的总结，笑着形容戴耳机听微调声像后的临场感，听完苏晚的下期预告后，用完整温暖的告别语感谢听众收听并道晚安，圆满结束本期节目。"
                ),
                "situation_b": (
                    "林远和苏晚来到第18期节目的尾声。背景信息：三轨独立母带加上词级锚定音效和防重叠字幕，既能直接发播客平台，"
                    "也能无缝接进后续视频剪辑或二次创作。苏晚轻快地盘点最后一步三轨混音与字幕导出的爽点，"
                    "顺势预告下期想聊有声剧和跨语种配音的幕后玩法，最后配合林远一起元气满满地跟听众说再见，温暖收尾。"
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
