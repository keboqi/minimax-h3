"""OpenAI-compatible client & managed local server for Zyphra ZONOS3-Small.

Supports three deployment modes:
1. Managed local `zonos3-serve` (Linux Hopper CuTe DSL or SM120 CuTe DSL + Triton NVFP4)
   with persistent CuTe kernel cache (`QUACK_CACHE_DIR`) and voice registration cache.
2. SGLang-Omni (`sgl-omni serve --model-path Zyphra/ZONOS3-Small`) via OpenAI-compatible HTTP.
3. Any remote `zonos3-serve` endpoint or Zyphra Inference Cloud API (`Authorization: Bearer`).

Exposes all ZONOS3-Small capabilities from one server:
- TTS, Voice Design, and Voice Cloning (`POST /v1/audio/speech`, `POST /v1/audio/voices`)
- Transcription with speaker separation & optional descriptive audio tags (`POST /v1/audio/transcriptions`)
- Direct speech-to-text translation across 195 languages (`POST /v1/audio/translations`)
- Freeform Audio QA / Analysis and single-call structured JSON transcribe+translate (`POST /v1/chat/completions`)
"""

from __future__ import annotations

import atexit
import base64
from collections import deque
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
import yaml

from h3_app.drama3.serving.server import SpeechRequestError
from h3_app.errors import H3Error
from h3_app.gpu_runtime import gpu_memory, persist_caches
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_app.workers import vllm_omni as omni_worker
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    VLLM_OMNI_READY_MARKER,
    ZONOS3_HF_REPO,
    ZONOS3_READY_MARKER,
    vllm_omni_fingerprint,
    vllm_omni_install_commands,
    vllm_omni_ref,
    zonos3_fingerprint,
    zonos3_install_commands,
)

from .config import (
    BACKEND_REMOTE,
    BACKEND_SGLANG_OMNI,
    BACKEND_VLLM_OMNI,
    BACKEND_ZONOS3_SERVE,
    PRECISION_BF16,
    Zonos3ServingSettings,
    detect_gpu_compute_cap,
    load_zonos3_settings,
    supports_sm120_native,
)

COEXISTING_FAMILIES = frozenset({
    "zonos3_small", "drama3", "drama3_voice", "drama3_sound", "drama3_prepare",
    "drama3_preload", "dubbing_lines", "dubbing", "audio_tts",
})

ZONOS3_AUDIO_RATE = 44100
ZONOS3_FRAME_RATE = 15.0
ZONOS3_TRANSCRIBE_WINDOW_SECONDS = 300.0
# Official Zyphra ZONOS3-Small audio defaults (`zonos3/sampling.py` AUDIO_DEFAULT & Studio `variation.ts`):
# Steady=(0.60, 0.60, 80), Balanced/Default=(0.75, 0.69, 80), Adventurous=(0.95, 0.85, 80), rep_pen=2.4.
ZONOS3_DEFAULT_TEMPERATURE = 0.75
ZONOS3_DEFAULT_TOP_P = 0.69
ZONOS3_DEFAULT_TOP_K = 80
ZONOS3_DEFAULT_REPETITION_PENALTY = 2.4
ZONOS3_STUDIO_INSTRUCTION = ""
ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION = ""
# Official Zyphra ZONOS3-Small ASR / translation system instructions (`zonos3/prompt.py`)
ZONOS3_ASR_INSTRUCTION_TOKENS = 256
ZONOS3_SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."
ZONOS3_TRANSLATE_INSTRUCTION = "Translate the speech into {language}."
ZONOS3_EARLIER_INSTRUCTION = "Earlier in this recording: \u201c{context}\u201d"
_ZONOS3_PAUSE_EDGES: tuple[float, ...] = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
_VLLM_SPEAKER_SPECIAL_RE = re.compile(r"\u27e8speaker:(\d{1,2})\u27e9")
_VLLM_BC_SPECIAL_RE = re.compile(r"\u27e8backchannel:(\d{1,2})\u27e9")
_VLLM_PAUSE_SPECIAL_RE = re.compile(r"\u27e8pause:(\d{1,2})\u27e9")
_VLLM_CONTROL_SPECIAL_RE = re.compile(r"\u27e8[^\u27e8\u27e9]+\u27e9|<\|zonos_[^|]+\|>")


def _normalize_vllm_asr_specials(text: str) -> str:
    """Convert vLLM-Omni's raw `⟨speaker:k⟩` / `⟨pause:k⟩` special tokens into `[speaker:k]` / `[pause:x]`."""
    out = str(text or "")
    out = _VLLM_SPEAKER_SPECIAL_RE.sub(r" [speaker:\1] ", out)
    out = _VLLM_BC_SPECIAL_RE.sub(r" [backchannel:speaker:\1] ", out)

    def _pause_sub(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= len(_ZONOS3_PAUSE_EDGES):
            val = f"{_ZONOS3_PAUSE_EDGES[idx - 1]:g}"
            return f" [pause:{val}] "
        return " "

    out = _VLLM_PAUSE_SPECIAL_RE.sub(_pause_sub, out)
    out = _VLLM_CONTROL_SPECIAL_RE.sub("", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _asr_max_tokens(duration_seconds: float, *, descriptive: bool = False) -> int:
    """Duration-scaled ASR token cap matching official `zonos3/engine.py` (`64 + 12 * s`, roomier for tags)."""
    dur = max(1.0, float(duration_seconds or 0.0))
    if descriptive:
        return int(max(256, min(4096, 128 + 20 * dur)))
    return int(max(160, min(4096, 64 + 12 * dur)))
_ENV_ACOUSTIC_RE = re.compile(
    r"(?:"
    r"\bclose[- ]?(?:to\s+the\s+)?mi(?:c|k\w*)\b|"
    r"\bfull[- ]?bandwidth\b|"
    r"\b(?:clean,?\s+)?dry\s+(?:studio|room|recording|speech|acoustic\w*|booth|space|voice\w*)\b|"
    r"\bacoustically\s+(?:dry|dead|treated|isolated)\b|"
    r"\b(?:recording|broadcast|professional)\s+studio\b|"
    r"\b(?:voiceover|vocal|studio)\s+booth\b|"
    r"\b(?:no|zero|without|free\s+of)\s+(?:background\s+|room\s+|ambient\s+)?(?:noise|music|reverb\w*|ambien\w*|echo\w*)\b|"
    r"\b(?:reverb\w*|echo\w*|hall|roomy|phone|telephone|walkie|intercom|megaphon\w*|lo[- ]?fi|vintage|static|hiss|noisy|"
    r"outdoor\w*|street|crowd|cafe|rain|wind|ambien\w*|asmr|far[- ]?field)\b|"
    r"\bradio(?!\s+(?:host|announcer|presenter|personality|dj|voice))\b|"
    r"\bdistant\s+(?:mic\w*|array|room|voices)\b|"
    r"\bbackground\s+(?:noise|music|chatter|sound\w*|voices|hum|ambien\w*)\b|"
    r"\b(?:lively|small|large)\s+room\b"
    r")|"
    r"(录音棚|无噪音|贴麦|近麦|干声|混响|回声|电话|对讲机|背景音|环境音|街头|户外)",
    re.IGNORECASE,
)
_GENERIC_CLEAN_STUDIO_SUFFIX_RE = re.compile(
    r"(?:^|(?<=[.!?。！？])\s*)"
    r"(?:clean(?:,?\s+dry)?|dry)\s+studio\s+"
    r"(?:recording|speech|voice|audio|delivery|acoustics?)"
    r"(?:,?\s*(?:with\s+)?(?:no|without|zero)\s+[^.!?。！？]{1,80})?"
    r"[.!?。！？]?\s*$",
    re.IGNORECASE,
)
_QWEN_CLEAN_STUDIO_SUFFIX_RE = _GENERIC_CLEAN_STUDIO_SUFFIX_RE
_FULL_BANDWIDTH_CLOSE_MIC_RE = re.compile(
    r"(?=.*\bclose[- ]?(?:to\s+the\s+)?mi(?:c|k\w*)\b)(?=.*\bfull[- ]?bandwidth\b)",
    re.IGNORECASE,
)
_QWEN_VOICE_HEADER_RE = re.compile(
    r"^(a\s+(?:fe)?male\s+voice|a\s+(?:girl|boy)['\u2019]s\s+voice|an\s+androgynous\s+voice)\s*:\s*",
    re.IGNORECASE,
)
_VOICE_DESC_LANG_OR_ACCENT_RE = re.compile(
    r"\b("
    r"mandarin|putonghua|chinese|cantonese|japanese|korean|english|british|american|australian|aussie|"
    r"scottish|irish|welsh|rp\b|received\s+pronunciation|french|german|spanish|italian|portuguese|"
    r"russian|arabic|hindi|urdu|bengali|tamil|telugu|marathi|thai|vietnamese|indonesian|malay|"
    r"tagalog|filipino|turkish|polish|dutch|swedish|danish|norwegian|finnish|czech|slovak|romanian|"
    r"hungarian|ukrainian|greek|hebrew|persian|farsi|swahili|accent\w*|dialect\w*|bilingual"
    r")\b|"
    r"(普通话|中文|国语|粤语|日语|韩语|英语|法语|德语|西班牙语|俄语)",
    re.IGNORECASE,
)
# Official 43 opt-in languages supported by `zyphra_textnorm` (`zonos3/textnorm.py`)
_ZONOS3_TEXTNORM_CODES: frozenset[str] = frozenset({
    "ar", "bg", "bn", "cs", "da", "de", "el", "en", "es", "fi", "fr", "gu", "he", "hi", "hu",
    "id", "it", "ja", "ka", "kn", "ko", "ml", "mr", "ms", "nb", "nl", "or", "pa", "pl", "pt",
    "ro", "ru", "sk", "sv", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "zh",
})
_ZONOS3_TEXTNORM_NAMES: dict[str, str] = {
    "english": "en", "german": "de", "spanish": "es", "french": "fr", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "mandarin chinese": "zh",
    "simplified chinese": "zh", "traditional chinese": "zh", "简体中文": "zh", "中文": "zh",
    "korean": "ko", "dutch": "nl", "polish": "pl", "turkish": "tr", "ukrainian": "uk",
    "czech": "cs", "danish": "da", "finnish": "fi", "greek": "el", "norwegian": "nb",
    "bokmål": "nb", "norwegian bokmål": "nb", "no": "nb", "romanian": "ro", "slovak": "sk",
    "bulgarian": "bg", "hebrew": "he", "thai": "th", "tagalog": "tl", "filipino": "tl", "fil": "tl",
    "malay": "ms", "georgian": "ka", "tamil": "ta", "gujarati": "gu", "kannada": "kn",
    "malayalam": "ml", "punjabi": "pa", "odia": "or", "oriya": "or", "russian": "ru",
    "swedish": "sv", "hungarian": "hu", "arabic": "ar", "vietnamese": "vi", "indonesian": "id",
    "hindi": "hi", "bengali": "bn", "telugu": "te", "marathi": "mr", "urdu": "ur",
}
_ZONOS3_CODE_SPOKEN_LABELS: dict[str, str] = {
    "zh": "crisp, natural Standard Mandarin",
    "ja": "natural Standard Japanese",
    "ko": "natural Standard Korean",
    "fr": "natural French",
    "de": "natural German",
    "es": "natural Spanish",
    "it": "natural Italian",
    "pt": "natural Portuguese",
    "ru": "natural Russian",
    "ar": "natural Arabic",
    "hi": "natural Hindi",
    "nl": "natural Dutch",
    "pl": "natural Polish",
    "tr": "natural Turkish",
    "vi": "natural Vietnamese",
    "th": "natural Thai",
    "id": "natural Indonesian",
}
ZONOS3_CODEC_HF_REPO = "Zyphra/ZAC-1-hf"
ZONOS3_COMPLETE_MARKER = ".h3-complete"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Monolithic Zyphra/ZONOS3-Small repo contains >220 GB across root BF16 shards + gguf/ + lm/ + autoencoder/.
# For vLLM-Omni, only download the root HF safetensors + configs (~122 GB), skipping >100 GB of unused formats.
ZONOS3_VLLM_IGNORE_PATTERNS = ("gguf/*", "lm/*", "autoencoder/*", "zonos3/*", "assets/*")


def normalize_zonos3_language(language: str | None) -> str:
    """Normalize a language name or BCP-47 tag into one of `zyphra_textnorm`'s 43 codes (or `""`).

    Official `zonos3-serve` raises `ValueError: unsupported language` (HTTP 400) if `body["language"]`
    is outside `zyphra_textnorm`'s 43 supported codes; unsupported or `"Auto"` inputs safely return `""`.
    """
    if language is None:
        return ""
    key = " ".join(str(language).strip().lower().replace("_", "-").split())
    if not key or key == "auto":
        return ""
    mapped = _ZONOS3_TEXTNORM_NAMES.get(key)
    if mapped:
        return mapped
    base = key.split("-", 1)[0]
    mapped_base = _ZONOS3_TEXTNORM_NAMES.get(base, base)
    return mapped_base if mapped_base in _ZONOS3_TEXTNORM_CODES else ""


def _infer_spoken_language_label(preview_text: str, language: str) -> str:
    """Return a `ZONOS3-Omni-Atlas` spoken-language phrase when needed for non-English Voice Design."""
    code = normalize_zonos3_language(language)
    if code and code != "en":
        label = _ZONOS3_CODE_SPOKEN_LABELS.get(code)
        if label:
            return label
        raw = " ".join(str(language or "").split()).strip()
        if raw and raw.lower() != "auto":
            return f"natural {raw}"
    sample = str(preview_text or "")
    if re.search(r"[\u3040-\u30ff]", sample):
        return _ZONOS3_CODE_SPOKEN_LABELS["ja"]
    if re.search(r"[\uac00-\ud7af]", sample):
        return _ZONOS3_CODE_SPOKEN_LABELS["ko"]
    if re.search(r"[\u3400-\u9fff]", sample):
        return _ZONOS3_CODE_SPOKEN_LABELS["zh"]
    return ""


def ensure_zonos3_studio_instruction(description: str) -> str:
    """Return a Voice Design description with normalized whitespace, strictly as written."""
    return " ".join(str(description or "").split()).strip()


def format_zonos3_voice_design_instructions(
    description: str,
    *,
    preview_text: str = "",
    language: str = "",
) -> str:
    """Return the caller's Voice Design `instructions` strictly as written (no synthetic prompt rewriting)."""
    del preview_text, language
    return " ".join(str(description or "").split()).strip()


def zonos3_preset_sampling(
    raw_temp: float = ZONOS3_DEFAULT_TEMPERATURE,
    *,
    cloned: bool = True,
    uses_vllm_omni: bool = False,
) -> tuple[float, float, int]:
    """Return Zyphra's official `AUDIO_DEFAULT` sampling for ZONOS3-Small (skips Drama 3 presets).

    Matches `Zyphra/ZONOS3-Small` `generation_config.json` and `zonos3/sampling.py` `AUDIO_DEFAULT`:
    `(temperature=0.75, top_p=0.69, top_k=80)` paired with `repetition_penalty=2.4` on both
    `zonos3-serve` and `vLLM-Omni` (with the 96-frame × 6-codebook audio repetition penalty).
    """
    del raw_temp, cloned, uses_vllm_omni
    return (ZONOS3_DEFAULT_TEMPERATURE, ZONOS3_DEFAULT_TOP_P, ZONOS3_DEFAULT_TOP_K)


def zonos3_preset_temperature(raw_temp: float = ZONOS3_DEFAULT_TEMPERATURE, *, cloned: bool = True, uses_vllm_omni: bool = False) -> float:
    """Return the official default temperature for ZONOS3-Small."""
    return zonos3_preset_sampling(raw_temp, cloned=cloned, uses_vllm_omni=uses_vllm_omni)[0]


def zonos3_frame_budget(text: str, expected_seconds_fn: Callable[[str], float]) -> int:
    """Generous 15-fps frame budget for ZONOS3-Small (ZAC-1 codec)."""
    seconds = float(expected_seconds_fn(text or ".")) * 2.5 + 8.0
    return int(max(180, min(4500, seconds * ZONOS3_FRAME_RATE)))


def zonos3_sampling_params(
    *,
    uses_vllm_omni: bool,
    temperature: float = ZONOS3_DEFAULT_TEMPERATURE,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float = ZONOS3_DEFAULT_REPETITION_PENALTY,
    cloned: bool = True,
    map_preset: bool = False,
    instructions: str = "",
    seed: int | None = None,
    language: str = "",
    reference_cfg: float = 1.0,
    instruction_cfg: float = 1.0,
    tag_cfg: float = 1.0,
    pauses: bool = False,
) -> dict[str, Any]:
    """Build normalized ZONOS3-Small sampling parameters for vLLM-Omni or native zonos3-serve.

    Uses Zyphra's official `AUDIO_DEFAULT` (`temperature=0.75, top_p=0.69, top_k=80,
    repetition_penalty=2.4`) on both backends so all 10 ZAC-1 codebooks stay filtered
    without tail-token noise or silence-locks.
    """
    raw_t = float(temperature)
    if map_preset:
        resolved_t, resolved_p, resolved_k = zonos3_preset_sampling(
            raw_t, cloned=cloned, uses_vllm_omni=uses_vllm_omni
        )
    else:
        resolved_t = max(0.0, min(1.4, raw_t))
        resolved_p = max(0.05, min(1.0, float(top_p))) if top_p is not None else ZONOS3_DEFAULT_TOP_P
        if top_k is not None and (int(top_k) > 0 or (uses_vllm_omni and int(top_k) == -1)):
            resolved_k = int(top_k)
        else:
            resolved_k = ZONOS3_DEFAULT_TOP_K

    resolved_rep = max(0.1, min(5.0, float(repetition_penalty)))
    params: dict[str, Any] = {
        "temperature": resolved_t,
        "top_p": resolved_p,
        "top_k": resolved_k,
        "repetition_penalty": resolved_rep,
    }
    if not uses_vllm_omni:
        if float(reference_cfg) > 1.0:
            params["reference_cfg"] = float(reference_cfg)
        if float(instruction_cfg) > 1.0:
            params["instruction_cfg"] = float(instruction_cfg)
        if float(tag_cfg) > 1.0:
            params["tag_cfg"] = float(tag_cfg)

    if seed is not None and int(seed) >= 0:
        params["seed"] = int(seed)
    if str(instructions or "").strip():
        params["instructions"] = str(instructions).strip()
    norm_lang = normalize_zonos3_language(language)
    if norm_lang:
        params["language"] = norm_lang
    if pauses:
        params["pauses"] = True
    return params


def _clean_log_line(raw: str) -> str:
    cleaned = _ANSI_RE.sub("", str(raw or "")).replace("\r", " ").strip()
    return " ".join(cleaned.split())


def _vram_disk_summary(path: Path) -> str:
    parts: list[str] = []
    try:
        mem = gpu_memory()
    except Exception:
        mem = None
    if mem is not None and len(mem) >= 2:
        free_mib, total_mib = mem[0], mem[1]
        used_gib = max(0.0, (total_mib - free_mib) / 1024.0)
        total_gib = total_mib / 1024.0
        parts.append(f"VRAM {used_gib:.1f}/{total_gib:.1f} GiB")
    try:
        free_disk = shutil.disk_usage(path).free / float(1024 ** 3)
        parts.append(f"Disk {free_disk:.0f} GiB free")
    except OSError:
        pass
    return " · ".join(parts)


def zonos3_models_root(runtime) -> Path:
    configured = os.getenv("H3_ZONOS3_MODELS", "").strip()
    if configured:
        return Path(configured)
    return runtime.comfy_dir / "models" / "zonos3_serving"


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = os.getenv(env_key, "").strip()
        if raw:
            p = Path(raw).expanduser()
            if p not in roots:
                roots.append(p)
    default_hf = Path.home() / ".cache" / "huggingface"
    if default_hf not in roots:
        roots.append(default_hf)
    return roots


def cleanup_zonos3_hf_history(repo_id: str, *, log: Callable[[str], None] = lambda _m: None) -> int:
    """Remove stacked/stale Hugging Face Hub & Xet cache entries for ZONOS3-Small to reclaim disk."""
    repo_slug_lower = ("models--" + str(repo_id or ZONOS3_HF_REPO).strip().replace("/", "--")).lower()
    removed = 0
    targets: list[Path] = []
    for base in _hf_cache_roots():
        for hub_dir in (base / "hub", base):
            if hub_dir.is_dir():
                try:
                    for entry in hub_dir.iterdir():
                        low = entry.name.lower()
                        if low == repo_slug_lower or ("zonos3" in low and low.startswith("models--")):
                            if entry not in targets:
                                targets.append(entry)
                except OSError:
                    pass
            locks_dir = hub_dir / ".locks"
            if locks_dir.is_dir():
                try:
                    for entry in locks_dir.iterdir():
                        low = entry.name.lower()
                        if low == repo_slug_lower or "zonos3" in low:
                            if entry not in targets:
                                targets.append(entry)
                except OSError:
                    pass
        xet_dir = base / "xet"
        if xet_dir.exists() and xet_dir not in targets:
            targets.append(xet_dir)
    for target in targets:
        if target.exists():
            try:
                shutil.rmtree(target, ignore_errors=True)
                removed += 1
                log(f"Cleaned stale cache: {target}")
            except OSError:
                pass
    return removed


def _prune_outdated_zonos3_models(root: Path, keep_names: set[str], *, log: Callable[[str], None]) -> None:
    """Remove outdated/previous ZONOS3-Small checkpoint directories under `root` so old models never stack."""
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if entry.name.startswith(".") or entry.name in keep_names:
            continue
        if entry.is_dir() or entry.is_symlink():
            try:
                if entry.is_symlink():
                    target = entry.resolve()
                    entry.unlink(missing_ok=True)
                    if target.is_dir() and "/dev/shm/" in target.as_posix():
                        shutil.rmtree(target, ignore_errors=True)
                else:
                    shutil.rmtree(entry, ignore_errors=True)
                log(f"Removed outdated ZONOS3 model directory: {entry}")
            except OSError:
                pass


def _ensure_zac1_teacher_config(codec_dir: Path) -> None:
    """Ensure `Zyphra/ZAC-1-hf/config.json` exposes `teacher` (aliased from `semantic_model_config`)
    for `vllm_omni.model_executor.models.zonos3_small.codec_encoder`."""
    cfg_path = codec_dir / "config.json"
    if not cfg_path.is_file():
        return
    try:
        import json as _json

        cfg = _json.loads(cfg_path.read_text(encoding="utf-8"))
        if "teacher" not in cfg and isinstance(cfg.get("semantic_model_config"), dict):
            cfg["teacher"] = cfg["semantic_model_config"]
            cfg_path.write_text(_json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def ensure_zonos3_vllm_weights_local(
    runtime,
    model_id: str | None = None,
    *,
    hf_token: str | None = None,
    progress: Callable[[str], None] = lambda _m: None,
    ram: bool = True,
) -> tuple[Path, Path]:
    """Download only the needed HF safetensors + ZAC-1 codec into local/RAM storage for vLLM-Omni.

    Cleans stale HF Hub / Xet history caches first so repeated runs never stack >200 GB on disk,
    skips unused `gguf/`, `lm/`, and `autoencoder/` subdirs from `Zyphra/ZONOS3-Small`, and routes
    into `/dev/shm` RAM disk on Colab when space permits.
    """
    from h3_models import ram_directory, resolve_hf_token

    repo_or_path = str(model_id or ZONOS3_HF_REPO).strip() or ZONOS3_HF_REPO
    # Normalize lowercase "zyphra/ZONOS3-Small" to canonical HF repo casing.
    if repo_or_path.lower() == ZONOS3_HF_REPO.lower():
        repo_or_path = ZONOS3_HF_REPO
    token = hf_token or resolve_hf_token()
    root = zonos3_models_root(runtime)
    root.mkdir(parents=True, exist_ok=True)

    def _report(msg: str) -> None:
        print(f"[zonos3] {msg}", flush=True)
        progress(msg)

    # 1. ZAC-1 codec (~2 GB)
    codec_dir = root / "zac1_hf"
    codec_marker = codec_dir / ZONOS3_COMPLETE_MARKER
    if not codec_marker.is_file():
        with worker_env.setup_lock(root / ".zac1_hf.lock"):
            if not codec_marker.is_file():
                os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                from huggingface_hub import snapshot_download

                _report(f"Downloading ZAC-1 codec ({ZONOS3_CODEC_HF_REPO})… ({_vram_disk_summary(root)})")
                with ram_directory(codec_dir, int(3e9), log=_report, new=ram):
                    codec_dir.mkdir(parents=True, exist_ok=True)
                    codec_cache = codec_dir / ".hf_cache"
                    try:
                        snapshot_download(
                            repo_id=ZONOS3_CODEC_HF_REPO,
                            local_dir=str(codec_dir),
                            cache_dir=str(codec_cache),
                            ignore_patterns=["model.safetensors"],
                            token=token or None,
                        )
                    finally:
                        shutil.rmtree(codec_cache, ignore_errors=True)
                        shutil.rmtree(codec_dir / ".cache", ignore_errors=True)
                    _ensure_zac1_teacher_config(codec_dir)
                    codec_marker.write_text(f"{ZONOS3_CODEC_HF_REPO}\n", encoding="utf-8")
                _report(f"ZAC-1 codec ready at {codec_dir}")
    else:
        _ensure_zac1_teacher_config(codec_dir)

    # 2. Main ZONOS3-Small checkpoint (local dir or selective HF download)
    candidate_local = Path(repo_or_path)
    if candidate_local.is_dir():
        return candidate_local.resolve(), codec_dir.resolve()

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", repo_or_path).strip("_") or "zonos3_small"
    _prune_outdated_zonos3_models(root, {"zac1_hf", slug}, log=_report)
    model_dir = root / slug
    model_marker = model_dir / ZONOS3_COMPLETE_MARKER
    if not model_marker.is_file():
        with worker_env.setup_lock(root / f".{slug}.lock"):
            if not model_marker.is_file():
                # Clear stacked HF Hub / Xet history downloads first to reclaim disk space.
                cleanup_zonos3_hf_history(repo_or_path, log=_report)
                shutil.rmtree(model_dir / ".cache", ignore_errors=True)
                shutil.rmtree(model_dir / ".hf_cache", ignore_errors=True)
                os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                from huggingface_hub import snapshot_download

                _report(
                    f"Downloading {repo_or_path} for vLLM-Omni (skipping unused gguf/lm/autoencoder subdirs)… "
                    f"({_vram_disk_summary(root)})"
                )
                # Estimate ~42 GB for pre-quantized NVFP4/FP4/INT4 repos, ~122 GB for full root BF16 shards.
                low_repo = repo_or_path.lower()
                est_bytes = int(42e9) if any(t in low_repo for t in ("nvfp4", "fp4", "int4", "w4a")) else int(125e9)
                with ram_directory(model_dir, est_bytes, log=_report, new=ram):
                    model_dir.mkdir(parents=True, exist_ok=True)
                    model_cache = model_dir / ".hf_cache"
                    try:
                        snapshot_download(
                            repo_id=repo_or_path,
                            local_dir=str(model_dir),
                            cache_dir=str(model_cache),
                            ignore_patterns=list(ZONOS3_VLLM_IGNORE_PATTERNS),
                            token=token or None,
                        )
                    finally:
                        shutil.rmtree(model_cache, ignore_errors=True)
                        shutil.rmtree(model_dir / ".cache", ignore_errors=True)
                    model_marker.write_text(f"{repo_or_path}\n", encoding="utf-8")
                # Drop Xet chunk cache after weights are materialized into local_dir so disk isn't doubled.
                cleanup_zonos3_hf_history(repo_or_path, log=_report)
                _report(f"ZONOS3-Small weights ready at {model_dir} ({_vram_disk_summary(root)})")

    # Ensure `wave_encoder.safetensors` is present if declared in `config.json` (protects 3rd-party
    # pre-quantized checkpoints that omitted it before `HF_HUB_OFFLINE=1` is enabled).
    cfg_file = model_dir / "config.json"
    if cfg_file.is_file():
        try:
            import json as _json

            wave_name = str(_json.loads(cfg_file.read_text(encoding="utf-8")).get("wave_encoder") or "").strip()
            if wave_name and not (model_dir / wave_name).is_file():
                from huggingface_hub import hf_hub_download

                _report(f"Fetching missing {wave_name} from {ZONOS3_HF_REPO}…")
                hf_hub_download(
                    repo_id=ZONOS3_HF_REPO,
                    filename=wave_name,
                    local_dir=str(model_dir),
                    token=token or None,
                )
        except Exception:
            pass
    return model_dir.resolve(), codec_dir.resolve()


class Zonos3Server:
    """Managed local `zonos3-serve` or remote OpenAI-compatible ZONOS3-Small client."""

    frames_per_second: float = ZONOS3_FRAME_RATE

    def __init__(self, runtime, settings: Zonos3ServingSettings | None = None):
        self.runtime = runtime
        self.settings = settings or load_zonos3_settings()
        self.label = self.settings.backend_label
        self.max_workers = max(1, min(32, int(self.settings.max_streams or 16)))
        self.process: subprocess.Popen | None = None
        if not self.settings.is_remote and sys.platform.startswith("linux"):
            self._active_backend: str = self._effective_local_backend(lambda _m: None)
            if self._active_backend == BACKEND_VLLM_OMNI:
                self.label = "vLLM-Omni"
        else:
            self._active_backend = self.settings.backend
        self._vllm_model_dir: Path | None = None
        self._remote_model_id: str | None = None
        self._remote_is_vllm_omni: bool | None = None
        self._vllm_audio_rep_penalty_patched: bool = True
        self._local_bpe_tokenizer: tuple[Any, int] | None = None
        self._local_bpe_tokenizer_checked: bool = False
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._ref_b64_cache: dict[str, str] = {}
        self._registered_voices: dict[str, tuple[str, str]] = {}
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    @property
    def take_engine_id(self) -> str:
        if self._active_backend == BACKEND_ZONOS3_SERVE:
            return f"zonos3_serve:{self.settings.precision}"
        return f"{self._active_backend}:zonos3_small"

    @property
    def data_dir(self) -> Path:
        base = Path(os.getenv("H3_ZONOS3_DATA") or self.runtime.comfy_dir.parent / "zonos3-serving")
        base.mkdir(parents=True, exist_ok=True)
        return base

    @property
    def media_dir(self) -> Path:
        folder = self.data_dir / "media"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def voices_dir(self) -> Path:
        folder = self.data_dir / "voices"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def cache_dir(self) -> Path:
        folder = Path(os.getenv("H3_ZONOS3_CACHE") or self.data_dir / "cache")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def cute_cache_dir(self) -> Path:
        folder = Path(os.getenv("QUACK_CACHE_DIR") or self.cache_dir / "cute")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def venv_dir(self) -> Path:
        raw = os.getenv("H3_ZONOS3_VENV")
        if raw:
            return Path(raw).resolve()
        return (self.runtime.script_dir / ".venvs" / "zonos3-serve").resolve()

    @property
    def vllm_venv_dir(self) -> Path:
        return omni_worker.shared_vllm_omni_venv(
            self.runtime.script_dir,
            primary_env="H3_VLLM_OMNI_VENV",
            fallback_env="H3_ZONOS3_VLLM_VENV",
        ).resolve()

    @property
    def uses_vllm_omni(self) -> bool:
        if self._active_backend == BACKEND_VLLM_OMNI:
            return True
        if self._active_backend == BACKEND_REMOTE and self._remote_is_vllm_omni is True:
            return True
        return False

    @property
    def effective_model_id(self) -> str:
        if self.settings.is_remote and self._remote_model_id:
            return self._remote_model_id
        if self.uses_vllm_omni:
            return ZONOS3_HF_REPO
        if not self.settings.is_remote:
            return self.settings.native_artifact
        return self.settings.model_id

    @property
    def base_url(self) -> str:
        return self.settings.resolved_url

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def stage_reference(self, path: str | Path) -> Path:
        """Stage a reference voice clip as a clean `[1.05 s, 30.0 s]` WAV accepted by both backends.

        Both `zonos3-serve` (`MIN_REFERENCE_SECONDS = 1.0`) and `vLLM-Omni`
        (`_REF_AUDIO_MIN_DURATION = 1.0`, `_REF_AUDIO_MAX_DURATION = 30.0`) reject out-of-range
        clips with HTTP 400; `vLLM-Omni`'s `soundfile` loader also cannot decode AAC/M4A/WebM
        data URIs directly. Existing `.wav` clips already in `[1.05 s, 30.0 s]` copy straight through.
        """
        src = Path(path)
        if not src.is_file():
            raise H3Error(f"Reference audio clip not found: {src}")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
        is_wav = src.suffix.lower() == ".wav"
        dur = self._probe_audio_duration(src) if is_wav else 0.0
        dest = self.media_dir / f"{digest}.wav"
        if dest.is_file():
            return dest
        if is_wav and 1.05 <= dur <= 30.0:
            shutil.copyfile(src, dest)
            return dest
        try:
            import numpy as np
            from h3_app.audio import pcm as audio_pcm

            samples = audio_pcm.load_audio_file(src, ZONOS3_AUDIO_RATE, stereo=False)
            if samples.size > 0:
                max_samples = int(30.0 * ZONOS3_AUDIO_RATE)
                min_samples = int(1.05 * ZONOS3_AUDIO_RATE)
                if len(samples) > max_samples:
                    samples = audio_pcm.apply_edge_fade(
                        samples[:max_samples], ZONOS3_AUDIO_RATE, 0.015, head=False, tail=True
                    )
                elif len(samples) < min_samples:
                    pad_total = min_samples - len(samples)
                    pad_head = min(int(0.10 * ZONOS3_AUDIO_RATE), pad_total // 2)
                    pad_tail = pad_total - pad_head
                    samples = np.concatenate([
                        np.zeros(pad_head, dtype=np.float32),
                        audio_pcm.apply_edge_fade(samples, ZONOS3_AUDIO_RATE, 0.008),
                        np.zeros(pad_tail, dtype=np.float32),
                    ])
                audio_pcm.write_wav(samples, ZONOS3_AUDIO_RATE, dest)
                return dest
        except Exception:
            pass
        fallback = self.media_dir / f"{digest}{src.suffix.lower() or '.wav'}"
        if not fallback.is_file():
            shutil.copyfile(src, fallback)
        return fallback

    def _encode_audio_data_uri(self, path: Path | str) -> str:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        cache_key = f"{p.resolve()}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
        with self._cache_lock:
            cached = self._ref_b64_cache.get(cache_key)
        if cached is not None:
            return cached
        raw = p.read_bytes()
        ext = p.suffix.lower()
        mime = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".opus": "audio/opus",
            ".m4a": "audio/mp4",
        }.get(ext, "audio/wav")
        uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._cache_lock:
            if len(self._ref_b64_cache) > 64:
                self._ref_b64_cache.clear()
            self._ref_b64_cache[cache_key] = uri
        return uri

    def _encode_audio_b64_and_format(self, path: Path | str) -> tuple[str, str]:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        fmt = p.suffix.lower().lstrip(".") or "wav"
        if fmt not in {"wav", "mp3", "flac", "ogg", "opus", "m4a", "aac"}:
            fmt = "wav"
        return base64.b64encode(p.read_bytes()).decode("ascii"), fmt

    def healthy(self) -> bool:
        headers = self._auth_headers()
        try:
            resp = self._session.get(f"{self.base_url}/health", headers=headers, timeout=3.0)
            if resp.status_code == 200:
                return True
            resp2 = self._session.get(f"{self.base_url}/v1/models", headers=headers, timeout=3.0)
            return resp2.status_code == 200
        except requests.RequestException:
            return False

    def _sync_remote_model_id(self) -> None:
        """Align `effective_model_id` and remote protocol (`vLLM-Omni` vs `zonos3-serve`) from `/v1/models`."""
        try:
            resp = self._session.get(f"{self.base_url}/v1/models", headers=self._auth_headers(), timeout=3.0)
            if resp.status_code != 200:
                return
            entries = [item for item in (resp.json().get("data") or []) if isinstance(item, dict)]
            ids = [str(item["id"]).strip() for item in entries if str(item.get("id") or "").strip()]
            if ids:
                preferred = ZONOS3_HF_REPO if self.uses_vllm_omni else self.settings.model_id
                if preferred not in ids:
                    self._remote_model_id = ids[0]
                else:
                    self._remote_model_id = preferred
            if self._active_backend == BACKEND_REMOTE and entries:
                owners = {str(item.get("owned_by") or "").strip().lower() for item in entries}
                if "vllm" in owners and "zyphra" not in owners:
                    self._remote_is_vllm_omni = True
                    self.label = "Remote (vLLM-Omni)"
                elif "zyphra" in owners:
                    self._remote_is_vllm_omni = False
                    self.label = "Remote (zonos3-serve)"
        except (requests.RequestException, ValueError, TypeError):
            pass

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _ensure_venv(self, progress: Callable[[str], None]) -> Path:
        return worker_env.prepare_venv(
            self.venv_dir,
            self.data_dir / "install.log",
            name="zonos3_serve",
            label="ZONOS3-Small (CuTe DSL)",
            fingerprint=zonos3_fingerprint(),
            ready_marker=ZONOS3_READY_MARKER,
            install_commands=zonos3_install_commands,
            timeout=2400,
            env=worker_env.compiler_env(),
            report=progress,
        )

    def _schedule_venv_bytecode_warmup(self, python: Path) -> None:
        """Compile missing `.pyc` files once in the background for older venvs so cold reboots import fast."""
        marker = self.venv_dir / ".h3-pyc-ready"
        lib_dir = self.venv_dir / "lib"
        if marker.is_file() or not python.is_file() or not lib_dir.is_dir():
            return

        def _compile_bg() -> None:
            try:
                jobs = max(1, min(8, os.cpu_count() or 4))
                subprocess.run(
                    [str(python), "-m", "compileall", "-q", "-j", str(jobs), str(lib_dir)],
                    env=worker_env.worker_env(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=300,
                    check=False,
                )
                marker.write_text("ok\n", encoding="utf-8")
            except OSError:
                pass

        threading.Thread(target=_compile_bg, name="zonos3-pyc-warm", daemon=True).start()

    def _ensure_vllm_venv(self, progress: Callable[[str], None]) -> Path:
        ref = vllm_omni_ref()
        return worker_env.prepare_venv(
            self.vllm_venv_dir,
            self.data_dir / "vllm_install.log",
            name="vllm_omni",
            label="vLLM-Omni (ZONOS3-Small / Haru)",
            fingerprint=vllm_omni_fingerprint(ref),
            ready_marker=VLLM_OMNI_READY_MARKER,
            install_commands=lambda v, uv: vllm_omni_install_commands(v, uv, omni_ref=ref),
            timeout=2400,
            env={**worker_env.compiler_env(), "VLLM_OMNI_TARGET_DEVICE": "cuda"},
            report=progress,
        )

    @staticmethod
    def _is_prequantized_checkpoint(model_dir: Path) -> bool:
        cfg_path = model_dir / "config.json"
        if not cfg_path.is_file():
            return False
        try:
            import json as _json

            cfg = _json.loads(cfg_path.read_text(encoding="utf-8"))
            return bool(cfg.get("quantization_config"))
        except Exception:
            return False

    def _ensure_vllm_prequant_backbone_patch(self, python: Path, progress: Callable[[str], None]) -> None:
        """Idempotently teach vllm-omni's Zonos3SmallBackbone.load_weights() to load pre-quantized
        compressed-tensors NVFP4A16 MoE weights (`w13_weight_packed`/`scale`/`global_scale`, `w2_*`)."""
        patch_script = r'''
import pathlib, vllm_omni
p = pathlib.Path(vllm_omni.__file__).resolve().parent / "model_executor" / "models" / "zonos3_small" / "backbone.py"
txt = p.read_text(encoding="utf-8")
marker = "# H3_PREQUANT_NVFP4_LOADER"
if marker not in txt:
    anchor = '            if name.endswith(".mlp.experts.gate_up_proj"):'
    hook = (
        f"            {marker}\n"
        "            if '.mlp.experts.w13_weight' in name or '.mlp.experts.w2_weight' in name:\n"
        "                target_name = name\n"
        "                if target_name not in params_dict:\n"
        "                    target_name = name.replace('.mlp.experts.', '.mlp.experts.routed_experts.')\n"
        "                if target_name in params_dict:\n"
        "                    param = params_dict[target_name]\n"
        "                    param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))\n"
        "                    loaded.add(target_name)\n"
        "                    continue\n"
        + anchor
    )
    if anchor in txt:
        p.write_text(txt.replace(anchor, hook, 1), encoding="utf-8")
        print("patched")
'''
        try:
            out = subprocess.check_output(
                [str(python), "-c", patch_script],
                env=worker_env.worker_env(),
                text=True,
                timeout=30,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out == "patched":
                progress("Patched vLLM-Omni Zonos3SmallBackbone for pre-quantized NVFP4A16 weights.")
        except (OSError, subprocess.SubprocessError):
            pass

    @staticmethod
    def _apply_vllm_official_sampling_patch_to_root(omni_root: Path) -> tuple[bool, bool]:
        """Idempotently add Zyphra's official 96-frame × 6-codebook `repetition_penalty` to vLLM-Omni.

        Returns ``(supported, newly_patched)`` where ``supported`` is True when all 4 files have
        `repetition_penalty` wired end-to-end and ``newly_patched`` is True when at least one file
        was modified during this call.
        """
        marker = "# H3_ZONOS3_OFFICIAL_AUDIO_SAMPLING_V1"
        adapter_p = omni_root / "entrypoints" / "openai" / "tts_adapters" / "zonos3_small.py"
        sampling_p = omni_root / "model_executor" / "models" / "zonos3_small" / "sampling.py"
        model_p = omni_root / "model_executor" / "models" / "zonos3_small" / "zonos3_model.py"
        state_p = omni_root / "model_executor" / "models" / "zonos3_small" / "model_state.py"
        if not all(p.is_file() for p in (adapter_p, sampling_p, model_p, state_p)):
            return (False, False)

        adapter_txt = adapter_p.read_text(encoding="utf-8")
        sampling_txt = sampling_p.read_text(encoding="utf-8")
        model_txt = model_p.read_text(encoding="utf-8")
        state_txt = state_p.read_text(encoding="utf-8")

        if all(marker in t for t in (adapter_txt, sampling_txt, model_txt, state_txt)):
            return (True, False)
        if '"repetition_penalty"' in adapter_txt and marker not in adapter_txt:
            return (True, False)

        new_adapter = adapter_txt
        if marker not in new_adapter:
            a1 = '        if top_k is not None and (type(top_k) is not int or top_k < -1 or top_k == 0):\n            return "extra_params.top_k must be -1 or a positive integer"'
            r1 = (
                a1
                + f"\n        {marker}\n"
                + '        rep_pen = extra.get("repetition_penalty")\n'
                + "        if rep_pen is not None and (\n"
                + "            isinstance(rep_pen, bool) or not isinstance(rep_pen, (int, float)) or not math.isfinite(rep_pen) or float(rep_pen) <= 0.0\n"
                + "        ):\n"
                + '            return "extra_params.repetition_penalty must be a finite number > 0"'
            )
            a2 = '        for key in ("temperature", "top_p", "top_k"):'
            r2 = '        for key in ("temperature", "top_p", "top_k", "repetition_penalty"):'
            if a1 not in new_adapter or a2 not in new_adapter:
                return (False, False)
            new_adapter = new_adapter.replace(a1, r1, 1).replace(a2, r2, 1)

        new_sampling = sampling_txt
        if marker not in new_sampling:
            s1 = "    softcap: float = LOGIT_SOFTCAP,\n    use_gumbel: bool = False,\n) -> torch.Tensor:"
            sr1 = (
                "    softcap: float = LOGIT_SOFTCAP,\n"
                "    use_gumbel: bool = False,\n"
                "    recent_codes: torch.Tensor | None = None,\n"
                "    repetition_penalty: torch.Tensor | None = None,\n"
                ") -> torch.Tensor:"
            )
            s2 = "    logits[:, :, AUDIO_EOS_TOKEN_ID] = torch.where(allow_eoa, eoa_col, torch.full_like(eoa_col, float(\"-inf\")))"
            sr2 = (
                s2
                + f"\n    {marker}\n"
                + "    if recent_codes is not None and repetition_penalty is not None:\n"
                + "        win = recent_codes.transpose(1, 2)\n"
                + "        valid_recent = (win >= 0) & (win < AUDIO_EOS_TOKEN_ID)\n"
                + "        safe_idx = torch.where(valid_recent, win, AUDIO_PAD_TOKEN_ID)\n"
                + "        seen = torch.zeros((bsz, 6, AUDIO_VOCAB_SIZE), dtype=torch.bool, device=logits.device)\n"
                + "        seen.scatter_(2, safe_idx, True)\n"
                + "        seen[:, :, AUDIO_EOS_TOKEN_ID:] = False\n"
                + "        pen = repetition_penalty.clamp(min=1e-6)[:, None, None]\n"
                + "        cb6 = logits[:, :6, :]\n"
                + "        logits[:, :6, :] = torch.where(seen, torch.where(cb6 > 0, cb6 / pen, cb6 * pen), cb6)"
            )
            if s1 not in new_sampling or s2 not in new_sampling:
                return (False, False)
            new_sampling = new_sampling.replace(s1, sr1, 1).replace(s2, sr2, 1)

        new_model = model_txt
        if marker not in new_model:
            m1 = "        self.slot_top_p = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)"
            mr1 = (
                m1
                + f"\n        {marker}\n"
                + "        self.slot_rep_penalty = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)\n"
                + "        self.slot_recent_codes = torch.full((max_num_seqs + 1, 96, 6), -1, dtype=torch.int64, device=device)"
            )
            m2 = (
                "                softcap=self.config.final_logit_softcapping,\n"
                "                use_gumbel=use_gumbel,\n"
                "            )\n"
                "            buf.sampled_audio[:n_sample].copy_(audio_codes)"
            )
            mr2 = (
                "                softcap=self.config.final_logit_softcapping,\n"
                "                use_gumbel=use_gumbel,\n"
                "                recent_codes=buf.slot_recent_codes[s_slots],\n"
                "                repetition_penalty=buf.slot_rep_penalty[s_slots],\n"
                "            )\n"
                "            buf.sampled_audio[:n_sample].copy_(audio_codes)\n"
                "            rec_row = steps % 96\n"
                "            cur_rec = buf.slot_recent_codes[s_slots, rec_row]\n"
                "            new_rec = torch.where(audio_codes[:, :6] < AUDIO_EOS_TOKEN_ID, audio_codes[:, :6], -1)\n"
                "            buf.slot_recent_codes[s_slots, rec_row] = torch.where((active & is_audio)[:, None], new_rec, cur_rec)"
            )
            if m1 not in new_model or m2 not in new_model:
                return (False, False)
            new_model = new_model.replace(m1, mr1, 1).replace(m2, mr2, 1)

        new_state = state_txt
        if marker not in new_state:
            st1 = (
                '        top_p = float(info.get("top_p", getattr(params, "top_p", 1.0) if params else 1.0))\n'
                '        raw_seed = info.get("seed", getattr(params, "seed", None) if params else None)\n'
                "        seed = int(raw_seed) if raw_seed is not None else secrets.randbits(31)\n"
                "        self._tracks_by_slot[req_index].unfiltered_sampling = (top_k <= 0) and (top_p >= 1.0)\n"
                "\n"
                "        buf = self.step_buffers\n"
                "        buf.slot_temperature[req_index] = temperature\n"
                "        buf.slot_top_k[req_index] = top_k\n"
                "        buf.slot_top_p[req_index] = top_p"
            )
            str1 = (
                '        top_p = float(info.get("top_p", getattr(params, "top_p", 1.0) if params else 1.0))\n'
                f"        {marker}\n"
                '        rep_penalty = float(info.get("repetition_penalty", getattr(params, "repetition_penalty", 1.0) if params else 1.0))\n'
                '        raw_seed = info.get("seed", getattr(params, "seed", None) if params else None)\n'
                "        seed = int(raw_seed) if raw_seed is not None else secrets.randbits(31)\n"
                "        self._tracks_by_slot[req_index].unfiltered_sampling = (top_k <= 0) and (top_p >= 1.0) and (abs(rep_penalty - 1.0) < 1e-6)\n"
                "\n"
                "        buf = self.step_buffers\n"
                "        buf.slot_temperature[req_index] = temperature\n"
                "        buf.slot_top_k[req_index] = top_k\n"
                "        buf.slot_top_p[req_index] = top_p\n"
                "        buf.slot_rep_penalty[req_index] = rep_penalty\n"
                "        buf.slot_recent_codes[req_index].fill_(-1)"
            )
            if st1 not in new_state:
                return (False, False)
            new_state = new_state.replace(st1, str1, 1)

        adapter_p.write_text(new_adapter, encoding="utf-8")
        sampling_p.write_text(new_sampling, encoding="utf-8")
        model_p.write_text(new_model, encoding="utf-8")
        state_p.write_text(new_state, encoding="utf-8")
        return (True, True)

    def _ensure_vllm_official_sampling_patch(self, python: Path, progress: Callable[[str], None]) -> bool:
        """Ensure vLLM-Omni implements Zyphra's official 96-frame × 6-codebook audio `repetition_penalty`.

        Returns True when files in the venv were newly modified (so any pre-patch running worker should restart).
        """
        if not python.is_file():
            return False
        probe = "import pathlib, vllm_omni; print(pathlib.Path(vllm_omni.__file__).resolve().parent)"
        try:
            omni_dir = subprocess.check_output(
                [str(python), "-c", probe],
                env=worker_env.worker_env(),
                text=True,
                timeout=30,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return False
        if not omni_dir:
            return False
        supported, newly_patched = self._apply_vllm_official_sampling_patch_to_root(Path(omni_dir))
        self._vllm_audio_rep_penalty_patched = supported
        if newly_patched:
            progress("Patched vLLM-Omni ZONOS3-Small with official 96-frame × 6-codebook audio repetition_penalty.")
        return newly_patched

    @staticmethod
    def _recommended_gpu_util(
        *,
        prequantized: bool,
        base_util: float = 0.92,
        scale: float = 1.0,
    ) -> float:
        """Compute a safe Stage-0 `gpu_memory_utilization` across GPU sizes and hosts.

        - Pre-quantized NVFP4A16 targets ~58 GiB (40.3 GiB weights + ~18 GiB KV cache).
        - Non-prequantized 1-GPU (online INT8) starts from `base_util` (default 0.92).
        Both are capped below current free VRAM minus Stage-1 headroom (~7 GiB) so Stage-1
        (ZAC-1 codec decoder) + CUDA context never OOM on 80–192 GiB GPUs.
        """
        override = os.getenv("H3_ZONOS3_GPU_MEM_UTIL", "").strip()
        if override:
            try:
                return round(max(0.30, min(0.95, float(override) * scale)), 2)
            except ValueError:
                pass
        stage1_reserve_gib = 7.0
        try:
            mem = gpu_memory()
        except Exception:
            mem = None
        if mem is not None and len(mem) >= 2 and mem[1] > 0:
            free_gib = mem[0] / 1024.0
            total_gib = mem[1] / 1024.0
            desired = (58.0 / total_gib) if prequantized else float(base_util)
            max_safe = max(0.45, (free_gib - stage1_reserve_gib) / total_gib)
            cap = 0.88 if prequantized else 0.92
            util = max(0.35, min(cap, desired, max_safe)) * scale
            return round(max(0.35, min(cap, util)), 2)
        fallback = 0.62 if prequantized else float(base_util)
        return round(max(0.35, min(0.92, fallback * scale)), 2)

    @staticmethod
    def _recommended_prequant_gpu_util() -> str:
        return f"{Zonos3Server._recommended_gpu_util(prequantized=True):.2f}"

    @staticmethod
    def _vllm_mps_requested() -> bool:
        return os.getenv("H3_ZONOS3_CUDA_MPS", "").strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _extract_startup_root_cause(lines: list[str] | deque[str]) -> str:
        """Extract the earliest concrete worker/CUDA error before generic orchestrator wrappers."""
        ignore_tokens = (
            "orchestrator initialization failed",
            "engine core initialization failed",
            "localreplicastartuperror",
            "exited before ready",
            "failed to close private mps server",
            "past_key_values` is part of",
        )
        error_tokens = (
            "runtimeerror:",
            "valueerror:",
            "assertionerror:",
            "modulenotfounderror:",
            "importerror:",
            "outofmemoryerror:",
            "cuda out of memory",
            "error 805:",
            "cudaerror",
            "unsupported toolchain",
            "ptx",
            "not enough memory",
            "no available memory for the cache blocks",
        )
        hits: list[str] = []
        for line in lines:
            low = line.lower()
            if any(tok in low for tok in ignore_tokens):
                continue
            if any(tok in low for tok in error_tokens):
                if line not in hits:
                    hits.append(line)
                if len(hits) >= 3:
                    break
        return "\n".join(hits)

    @staticmethod
    def _vllm_startup_fallback_plan(
        log_text: str,
        *,
        prequantized: bool,
        current_moe: str,
        current_eager: bool,
        current_gpu_scale: float,
    ) -> tuple[str, dict[str, Any]] | None:
        """Classify recoverable vLLM-Omni Stage-0 startup crashes into a universal safe-mode retry."""
        low = log_text.lower()
        if "error 805" in low or "mps client failed to connect" in low or "nvidia-cuda-mps-control" in low:
            return ("CUDA MPS is unsupported in this environment; retrying with cuda_mps=false", {"force_disable_mps": True})
        if prequantized and current_moe != "emulation" and any(
            tok in low for tok in ("humming", "fused_moe", "marlin", "cutlass", "b12x", "moe_backend")
        ):
            return (
                f"MoE backend '{current_moe}' failed during startup; retrying with portable Triton NVFP4 emulation",
                {"moe_backend_override": "emulation"},
            )
        if any(
            tok in low
            for tok in ("outofmemoryerror", "cuda out of memory", "not enough memory", "no available memory for the cache blocks")
        ) and (not current_eager or current_gpu_scale > 0.89):
            return (
                "Stage-0 hit GPU OOM during startup; retrying with enforce_eager=true and reduced VRAM budget",
                {"enforce_eager": True, "gpu_util_scale": 0.88},
            )
        if not current_eager and any(
            tok in low
            for tok in ("_vllm_fa2_c", "flash_attn", "unsupported toolchain", "ptx", "cudagraph", "torch.compile", "inductor")
        ):
            return (
                "CUDA kernel/graph compilation failed during startup; retrying with TRITON_ATTN + enforce_eager=true",
                {"attn_backend_override": "TRITON_ATTN", "enforce_eager": True},
            )
        return None

    def _resolve_vllm_deploy_config(
        self,
        python: Path,
        *,
        prequantized: bool = False,
        enforce_eager: bool = False,
        moe_backend_override: str | None = None,
        attn_backend_override: str | None = None,
        gpu_util_scale: float = 1.0,
        force_disable_mps: bool = False,
    ) -> str | None:
        devices = [d.strip() for d in str(self.settings.devices or "0").split(",") if d.strip()]
        is_multi_gpu = len(devices) >= 2 or self.settings.precision == PRECISION_BF16
        preferred = "zonos3_small.yaml" if is_multi_gpu else "zonos3_small_1gpu.yaml"
        probe = (
            "import importlib.util, json, pathlib, vllm_omni; "
            f"d = pathlib.Path(vllm_omni.__file__).resolve().parent / 'deploy'; "
            f"p = d / {preferred!r}; "
            "cfg = str(p if p.is_file() else (d / 'zonos3_small_1gpu.yaml' if (d / 'zonos3_small_1gpu.yaml').is_file() else '')); "
            "has_humming = importlib.util.find_spec('humming') is not None; "
            "print(json.dumps({'cfg': cfg, 'has_humming': has_humming}))"
        )
        has_humming = True
        try:
            raw_probe = subprocess.check_output(
                [str(python), "-c", probe],
                env=worker_env.worker_env(),
                text=True,
                timeout=30,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None
        if not raw_probe:
            return None
        if raw_probe.startswith("{"):
            try:
                import json as _json

                parsed = _json.loads(raw_probe)
                out = str(parsed.get("cfg") or "").strip()
                has_humming = bool(parsed.get("has_humming", True))
            except Exception:
                out = raw_probe
        else:
            out = raw_probe
        if not out:
            return None

        # Private CUDA MPS (`cuda_mps: true` in upstream `zonos3_small_1gpu.yaml`) fails with
        # `Error 805: MPS client failed to connect` inside container/gVisor runtimes (e.g. Modal,
        # Docker without `--ipc=host`) where `nvidia-cuda-mps-control` exists on PATH. Disable it
        # by default unless explicitly opted in via `H3_ZONOS3_CUDA_MPS=1`.
        enable_mps = self._vllm_mps_requested() and not force_disable_mps
        env_moe = os.getenv("H3_ZONOS3_NVFP4_MOE_BACKEND", "").strip()
        default_moe = "humming" if has_humming else "emulation"
        moe_backend = (moe_backend_override or env_moe or default_moe).strip() or default_moe
        attn_backend = (
            attn_backend_override
            if attn_backend_override is not None
            else os.getenv("H3_ZONOS3_ATTN_BACKEND", "TRITON_ATTN").strip()
        )

        try:
            data = yaml.safe_load(Path(out).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return out
        if not isinstance(data, dict):
            return out

        modified = False
        platforms = data.get("platforms")
        if isinstance(platforms, dict):
            cuda_plat = platforms.get("cuda")
            if isinstance(cuda_plat, dict) and cuda_plat.get("cuda_mps") is True and not enable_mps:
                cuda_plat["cuda_mps"] = False
                modified = True

        stages = data.get("stages")
        stage0 = stages[0] if isinstance(stages, list) and stages and isinstance(stages[0], dict) else None
        if stage0 is not None:
            if not is_multi_gpu:
                base_util = float(stage0.get("gpu_memory_utilization") or 0.92)
                new_util = self._recommended_gpu_util(
                    prequantized=prequantized,
                    base_util=base_util,
                    scale=gpu_util_scale,
                )
                if abs(new_util - base_util) >= 0.005:
                    stage0["gpu_memory_utilization"] = new_util
                    modified = True

            if prequantized:
                if "quantization" in stage0:
                    stage0.pop("quantization", None)
                    modified = True
                if moe_backend == "auto":
                    stage0.pop("moe_backend", None)
                else:
                    stage0["moe_backend"] = moe_backend
                modified = True
                if attn_backend:
                    attn_cfg = stage0.get("attention_config")
                    if not isinstance(attn_cfg, dict):
                        attn_cfg = {}
                    attn_cfg["backend"] = attn_backend
                    stage0["attention_config"] = attn_cfg
                    modified = True
            elif attn_backend_override:
                attn_cfg = stage0.get("attention_config")
                if not isinstance(attn_cfg, dict):
                    attn_cfg = {}
                attn_cfg["backend"] = attn_backend_override
                stage0["attention_config"] = attn_cfg
                modified = True

            if enforce_eager:
                stage0["enforce_eager"] = True
                stage0.pop("compilation_config", None)
                modified = True

        if not modified:
            return out

        suffix = "prequant" if prequantized else Path(out).stem
        if enforce_eager:
            suffix += "_eager"
        if moe_backend_override:
            suffix += f"_{moe_backend_override}"
        custom_cfg = self.data_dir / f"zonos3_small_{suffix}_resolved.yaml"
        try:
            custom_cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            return str(custom_cfg)
        except OSError:
            return out

    def _effective_local_backend(self, progress: Callable[[str], None]) -> str:
        if self.settings.backend == BACKEND_VLLM_OMNI:
            return BACKEND_VLLM_OMNI
        cap = detect_gpu_compute_cap()
        if supports_sm120_native(cap, self.settings.precision, self.settings.devices):
            return BACKEND_ZONOS3_SERVE
        if cap is not None and cap != (9, 0):
            progress(f"Using vLLM-Omni for sm_{cap[0]}{cap[1]} with {self.settings.precision} "
                     f"on devices {self.settings.devices}.")
            return BACKEND_VLLM_OMNI
        return BACKEND_ZONOS3_SERVE

    def ensure_ready(
        self,
        free_gpu,
        progress: Callable[[str], None] = lambda _msg: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        del warmup
        with self._lock:
            if self.settings.is_remote:
                if not self.settings.url:
                    raise H3Error(
                        "Configure a ZONOS3-Small endpoint URL in System settings "
                        "(or switch backend to Native zonos3-serve / vLLM-Omni on a Linux GPU host)."
                    )
                progress(f"Checking ZONOS3-Small endpoint ({self.base_url})")
                if not self.healthy():
                    raise H3Error(f"ZONOS3-Small endpoint is not reachable at {self.base_url}.")
                self._sync_remote_model_id()
                return

            if is_cpu_only():
                raise H3Error(CPU_ONLY_MESSAGE)
            if not sys.platform.startswith("linux"):
                raise H3Error(
                    "Local ZONOS3-Small serving requires Linux x86-64 with an 80–96 GB GPU. "
                    "Set a Remote URL / Zyphra Cloud API endpoint in System settings to use ZONOS3-Small here."
                )

            target_backend = self._effective_local_backend(progress)
            self._active_backend = target_backend
            self.label = "vLLM-Omni" if target_backend == BACKEND_VLLM_OMNI else f"zonos3-serve ({self.settings.precision})"

            if target_backend == BACKEND_VLLM_OMNI:
                existing_vllm_py = self.vllm_venv_dir / "bin" / "python"
                if existing_vllm_py.is_file():
                    newly_patched = self._ensure_vllm_official_sampling_patch(existing_vllm_py, progress)
                    if newly_patched and self.running():
                        progress("Restarting vLLM-Omni worker to activate official ZONOS3-Small audio sampling…")
                        proc = self.process
                        self.process = None
                        if proc is not None and proc.poll() is None:
                            try:
                                if hasattr(os, "killpg"):
                                    os.killpg(proc.pid, signal.SIGTERM)
                                else:
                                    proc.terminate()
                                proc.wait(timeout=35.0)
                            except Exception:
                                try:
                                    if hasattr(os, "killpg"):
                                        os.killpg(proc.pid, signal.SIGKILL)
                                    else:
                                        proc.kill()
                                    proc.wait(timeout=5.0)
                                except Exception:
                                    pass

            if self.running() and self.healthy():
                return

            with self._cache_lock:
                self._registered_voices.clear()

            if evict:
                progress("Freeing GPU memory for ZONOS3-Small…")
                from h3_app.drama3.serving.server import reclaim_audio_tools, stop_all
                from .s2pro import stop_s2pro_server

                stop_all()
                stop_s2pro_server()
                reclaim_audio_tools()
                if callable(free_gpu):
                    free_gpu()

            def _emit(msg: str) -> None:
                print(f"[zonos3] {msg}", flush=True)
                progress(msg)

            env = worker_env.worker_env()
            env["PYTHONUNBUFFERED"] = "1"
            if hf_token:
                env["HF_TOKEN"] = hf_token
                env["HUGGING_FACE_HUB_TOKEN"] = hf_token
            env["ZONOS3_CACHE"] = str(self.cache_dir)
            env["QUACK_CACHE_DIR"] = str(self.cute_cache_dir)

            vllm_python: Path | None = None
            vllm_model_dir: Path | None = None
            vllm_prequant = False
            vllm_stage_init_timeout = max(300, int(os.getenv("H3_ZONOS3_STAGE_INIT_TIMEOUT", "1800") or "1800"))
            vllm_overrides: dict[str, Any] = {}
            max_attempts = 2 if target_backend == BACKEND_VLLM_OMNI else 1

            if target_backend == BACKEND_VLLM_OMNI:
                vllm_python = self._ensure_vllm_venv(_emit)
                self._ensure_vllm_official_sampling_patch(vllm_python, _emit)
                vllm_model_dir, codec_dir = ensure_zonos3_vllm_weights_local(
                    self.runtime,
                    self.settings.resolved_vllm_model_id,
                    hf_token=hf_token,
                    progress=_emit,
                    ram=True,
                )
                self._vllm_model_dir = vllm_model_dir
                self._local_bpe_tokenizer_checked = False
                env["ZONOS3_CODEC_PATH"] = str(codec_dir)
                # Both model_dir and codec_dir are already materialized locally; prevent vLLM from
                # ever re-downloading duplicate shards into ~/.cache/huggingface/hub/blobs.
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                env["TRITON_CACHE_DIR"] = str(self.cache_dir / "triton")
                env["TORCHINDUCTOR_CACHE_DIR"] = str(self.cache_dir / "torchinductor")
                env["VLLM_CACHE_ROOT"] = str(self.cache_dir / "vllm")
                env["FLASHINFER_WORKSPACE_BASE"] = str(self.cache_dir / "flashinfer")
                if self.settings.devices:
                    env["CUDA_VISIBLE_DEVICES"] = str(self.settings.devices)
                if not self._vllm_mps_requested():
                    env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
                    env.pop("CUDA_MPS_LOG_DIRECTORY", None)
                vllm_prequant = self._is_prequantized_checkpoint(vllm_model_dir)
                if vllm_prequant:
                    self._ensure_vllm_prequant_backbone_patch(vllm_python, _emit)
                log_path = self.data_dir / "zonos3_vllm_omni.log"
            else:
                from .zonos3_native import resolve_cached_native_dir

                python = self._ensure_venv(_emit)
                model_artifact = self.settings.native_artifact
                cap = detect_gpu_compute_cap()
                is_sm120 = supports_sm120_native(cap, self.settings.precision, self.settings.devices)
                entry_script = "zonos3_sm120.py" if is_sm120 else "zonos3_native.py"
                entry = [str(Path(__file__).with_name(entry_script).resolve())]
                if is_sm120:
                    env["QUACK_CACHE_DIR"] = str(self.cute_cache_dir / "sm120")
                    env["TRITON_CACHE_DIR"] = str(self.cache_dir / "triton-sm120")
                    cuda_cache_dir = self.cache_dir / "cuda-sm120"
                else:
                    env["TRITON_CACHE_DIR"] = str(self.cache_dir / "triton")
                    cuda_cache_dir = self.cache_dir / "cuda"
                cuda_cache_dir.mkdir(parents=True, exist_ok=True)
                env["CUDA_CACHE_PATH"] = str(cuda_cache_dir)
                env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
                env["TORCHINDUCTOR_CACHE_DIR"] = str(self.cache_dir / "torchinductor")
                # Keep native Hub downloads on persistent storage when HF_HOME points to ephemeral /tmp (e.g. Modal).
                hf_home_raw = str(env.get("HF_HOME") or "").strip()
                if (
                    hf_home_raw.startswith("/tmp")
                    and not str(env.get("HUGGINGFACE_HUB_CACHE") or env.get("HF_HUB_CACHE") or "").strip()
                    and resolve_cached_native_dir(model_artifact, self.settings.precision) is None
                ):
                    persistent_hf = self.cache_dir / "hf_hub"
                    persistent_hf.mkdir(parents=True, exist_ok=True)
                    env["HF_HUB_CACHE"] = str(persistent_hf)
                cmd = [
                    str(python),
                    *entry,
                    "--artifact",
                    model_artifact,
                    "--precision",
                    self.settings.precision,
                    "--devices",
                    self.settings.devices or "0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.settings.port),
                    "--voices-dir",
                    str(self.voices_dir),
                    "--max-streams",
                    str(self.settings.max_streams),
                    "--kv-pages",
                    str(self.settings.kv_pages),
                    "--model-id",
                    model_artifact,
                ]
                log_path = self.data_dir / "zonos3_serve.log"
                _emit(
                    f"Starting ZONOS3-Small ({self.settings.precision}) on port {self.settings.port}… "
                    f"({_vram_disk_summary(self.data_dir)})"
                )

            startup_budget = max(900.0, float(vllm_stage_init_timeout) + 120.0)
            for attempt in range(max_attempts):
                if target_backend == BACKEND_VLLM_OMNI:
                    assert vllm_python is not None and vllm_model_dir is not None
                    if vllm_overrides.get("force_disable_mps"):
                        env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
                        env.pop("CUDA_MPS_LOG_DIRECTORY", None)
                    deploy_cfg = self._resolve_vllm_deploy_config(
                        vllm_python,
                        prequantized=vllm_prequant,
                        **vllm_overrides,
                    )
                    cmd = [
                        str(vllm_python),
                        "-m",
                        "vllm.entrypoints.cli.main",
                        "serve",
                        str(vllm_model_dir),
                        "--served-model-name",
                        ZONOS3_HF_REPO,
                        "--omni",
                        "--stage-init-timeout",
                        str(vllm_stage_init_timeout),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(self.settings.port),
                    ]
                    if deploy_cfg:
                        cmd.extend(["--deploy-config", deploy_cfg])
                    _emit(
                        f"Starting ZONOS3-Small via vLLM-Omni ({Path(deploy_cfg).name if deploy_cfg else 'default'}) "
                        f"on port {self.settings.port}… ({_vram_disk_summary(self.data_dir)})"
                    )

                self.process = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                )

                attempt_lines: deque[str] = deque(maxlen=600)
                tail_lines: deque[str] = deque(maxlen=40)
                last_status: list[str] = [""]
                stream_lock = threading.Lock()

                def _pump_logs(proc: subprocess.Popen, path: Path) -> None:
                    stream = getattr(proc, "stdout", None)
                    if stream is None:
                        return
                    try:
                        with path.open("a", encoding="utf-8", errors="replace") as fp:
                            for raw_line in stream:
                                fp.write(raw_line)
                                fp.flush()
                                cleaned = _clean_log_line(raw_line)
                                if cleaned:
                                    print(f"[zonos3] {cleaned}", flush=True)
                                    with stream_lock:
                                        attempt_lines.append(cleaned)
                                        tail_lines.append(cleaned)
                                        last_status[0] = cleaned
                    except OSError:
                        pass

                pump_thread = threading.Thread(target=_pump_logs, args=(self.process, log_path), daemon=True)
                pump_thread.start()

                deadline = time.monotonic() + startup_budget
                last_report_at = 0.0
                last_reported_msg = ""
                retry_needed = False
                while time.monotonic() < deadline:
                    check_cancelled()
                    if self.process.poll() is not None:
                        pump_thread.join(timeout=1.5)
                        with stream_lock:
                            captured = list(attempt_lines)
                            tail = "\n".join(tail_lines)
                        if not tail:
                            try:
                                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1600:]
                            except OSError:
                                pass
                        if target_backend == BACKEND_VLLM_OMNI and attempt + 1 < max_attempts:
                            current_moe = str(
                                vllm_overrides.get("moe_backend_override")
                                or os.getenv("H3_ZONOS3_NVFP4_MOE_BACKEND", "humming")
                            )
                            plan = self._vllm_startup_fallback_plan(
                                "\n".join(captured) or tail,
                                prequantized=vllm_prequant,
                                current_moe=current_moe,
                                current_eager=bool(vllm_overrides.get("enforce_eager")),
                                current_gpu_scale=float(vllm_overrides.get("gpu_util_scale", 1.0)),
                            )
                            if plan is not None:
                                reason, next_overrides = plan
                                _emit(f"vLLM-Omni startup failed ({reason})…")
                                vllm_overrides.update(next_overrides)
                                self.process = None
                                retry_needed = True
                                break
                        root_cause = self._extract_startup_root_cause(captured)
                        cause_block = f"Root cause:\n{root_cause}\n\n" if root_cause else ""
                        raise H3Error(
                            f"{self.label} exited with code {self.process.returncode}.\n"
                            f"{cause_block}Tail of {log_path}:\n{tail}"
                        )
                    if self.healthy():
                        if target_backend == BACKEND_ZONOS3_SERVE:
                            self._schedule_venv_bytecode_warmup(self.venv_dir / "bin" / "python")
                        persist_caches()
                        _emit(f"ZONOS3-Small ({self.label}) ready · {_vram_disk_summary(self.data_dir)}")
                        return
                    now = time.monotonic()
                    if now - last_report_at >= 2.5:
                        with stream_lock:
                            snippet = last_status[0][:140]
                        stats = _vram_disk_summary(self.data_dir)
                        msg = f"Loading ZONOS3-Small ({self.label})"
                        if stats:
                            msg += f" · {stats}"
                        if snippet:
                            msg += f" · {snippet}"
                        if msg != last_reported_msg:
                            progress(msg)
                            last_reported_msg = msg
                        last_report_at = now
                    time.sleep(0.2)
                if retry_needed:
                    continue
                self.stop()
                raise H3Error(f"Timed out waiting for ZONOS3-Small ({self.label}) to become healthy at {self.base_url}.")

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            with self._cache_lock:
                self._registered_voices.clear()
            if proc is None or proc.poll() is not None:
                return
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=35.0)
            except Exception:
                try:
                    if hasattr(os, "killpg"):
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass

    def _begin_request(self) -> None:
        with self._active_lock:
            self._active_requests += 1

    def _end_request(self) -> None:
        with self._active_lock:
            self._active_requests = max(0, self._active_requests - 1)

    def register_voice(
        self,
        reference: Path | str,
        transcript: str = "",
    ) -> str | None:
        """Register a reference voice on `zonos3-serve` so repeated lines reuse cached encodings."""
        if self.uses_vllm_omni or self._active_backend == BACKEND_SGLANG_OMNI:
            return None
        path = Path(reference)
        if not path.is_file():
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        tx_hash = hashlib.sha256(str(transcript or "").encode("utf-8")).hexdigest()[:8]
        voice_name = f"h3_{digest}_{tx_hash}"
        with self._cache_lock:
            if voice_name in self._registered_voices:
                return voice_name
        try:
            with path.open("rb") as fp:
                files = {"audio_sample": (path.name, fp, "audio/wav")}
                data = {"name": voice_name, "consent": "yes"}
                if transcript:
                    data["ref_text"] = transcript
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/voices",
                    headers=self._auth_headers(),
                    files=files,
                    data=data,
                    timeout=60.0,
                )
            if resp.status_code in (200, 201, 409):
                with self._cache_lock:
                    self._registered_voices[voice_name] = (str(path), str(transcript or ""))
                return voice_name
        except requests.RequestException:
            pass
        return None

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict[str, Any],
    ) -> dict[str, Any]:
        from h3_app.audio.zonos3_script import has_zonos3_pause_tags, prepare_zonos3_speech_text

        language = normalize_zonos3_language(sampling.get("language"))
        raw_pauses = bool(sampling.get("pauses"))
        cleaned_input = prepare_zonos3_speech_text(
            str(text),
            language_code=language,
            pauses=raw_pauses,
            apply_textnorm=self.uses_vllm_omni,
        ) or str(text).strip()
        effective_pauses = raw_pauses or has_zonos3_pause_tags(cleaned_input)
        instructions = str(sampling.get("instructions") or "").strip()[:4096]

        if self.uses_vllm_omni:
            # Official `zonos3/prompt.py` (`tts`) & `make_prompt_goldens.py` (`tts_refs`):
            # single-speaker TTS/Voice Clone passes `<user> text` directly without `[speaker:1]`
            # (prepending `[speaker:1]` in `AudioOnce` conflicts with `pauses=True` training layout).
            body: dict[str, Any] = {
                "model": self.effective_model_id,
                "input": cleaned_input,
                "response_format": "wav",
                "stream": False,
                "max_new_tokens": int(max_new_tokens),
            }
            seed = sampling.get("seed")
            if seed is not None and int(seed) >= 0:
                body["seed"] = int(seed)
            if self._vllm_audio_rep_penalty_patched:
                # Official Zyphra ZONOS3-Small `AUDIO_DEFAULT` (`generation_config.json` & `zonos3/sampling.py`):
                # temperature=0.75, top_p=0.69, top_k=80, repetition_penalty=2.4 (96-frame × 6-codebook window).
                extra: dict[str, Any] = {
                    "temperature": float(sampling.get("temperature", ZONOS3_DEFAULT_TEMPERATURE)),
                    "top_p": float(sampling.get("top_p", ZONOS3_DEFAULT_TOP_P)),
                    "top_k": int(sampling.get("top_k", ZONOS3_DEFAULT_TOP_K)),
                    "repetition_penalty": float(sampling.get("repetition_penalty", ZONOS3_DEFAULT_REPETITION_PENALTY)),
                }
            else:
                # Safe fallback if connected to an unpatched vLLM-Omni runtime without audio repetition_penalty.
                extra = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                }
            if instructions:
                # `vLLM-Omni` root `request.instructions` enforces `_TTS_MAX_INSTRUCTIONS_LENGTH = 500`,
                # whereas `Zonos3SmallTTSAdapter.build` reads `request.instructions or extra.get("instructions")`.
                if len(instructions) <= 500:
                    body["instructions"] = instructions
                else:
                    extra["instructions"] = instructions
            if effective_pauses:
                extra["pauses"] = True
            body["extra_params"] = extra
            if reference is not None:
                body["ref_audio"] = self._encode_audio_data_uri(reference)
                if transcript:
                    body["ref_text"] = str(transcript)
            return body

        body = {
            "model": self.effective_model_id,
            "input": cleaned_input[:4096],
            "response_format": "wav",
            "stream": False,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(sampling.get("temperature", 0.75)),
            "top_p": float(sampling.get("top_p", 0.69)),
            "top_k": int(sampling.get("top_k", 80)),
            "repetition_penalty": float(sampling.get("repetition_penalty", 2.4)),
        }
        seed = sampling.get("seed")
        if seed is not None and int(seed) >= 0:
            body["seed"] = int(seed)
        if instructions:
            body["instructions"] = instructions
        if language:
            body["language"] = language
        if effective_pauses:
            body["pauses"] = True
        max_cfg_twins = 3 if self.settings.is_remote else max(0, int(self.max_workers) - 1)
        added_twins = 0
        for cfg_key in ("reference_cfg", "instruction_cfg", "tag_cfg"):
            if added_twins >= max_cfg_twins:
                break
            val = sampling.get(cfg_key)
            if val is not None:
                fval = float(val)
                if fval > 1.0:
                    body[cfg_key] = max(1.0, min(5.0, fval))
                    added_twins += 1
        if reference is not None:
            voice_name = self.register_voice(reference, str(transcript or ""))
            if voice_name:
                body["voice"] = voice_name
            else:
                body["ref_audio"] = self._encode_audio_data_uri(reference)
                if transcript:
                    body["ref_text"] = str(transcript)
        else:
            body["voice"] = "default"
        return body

    def speech(self, payload: dict[str, Any]) -> bytes:
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            req_timeout = max(120.0, float(getattr(self.runtime, "request_timeout", 300.0)))
            resp = self._session.post(
                f"{self.base_url}/v1/audio/speech",
                headers=headers,
                json=payload,
                timeout=req_timeout,
            )
            voice_id = str(payload.get("voice") or "")
            if (
                resp.status_code in (400, 404)
                and voice_id.startswith("h3_")
                and ("not registered" in resp.text.lower() or "voice" in resp.text.lower())
            ):
                # Recover transparently if `zonos3-serve` restarted and dropped in-memory/temp voices.
                with self._cache_lock:
                    cached_ref = self._registered_voices.pop(voice_id, None)
                if cached_ref is not None:
                    ref_path_str, ref_tx = (
                        cached_ref if isinstance(cached_ref, tuple) else (str(cached_ref), "")
                    )
                    ref_path = Path(ref_path_str)
                    if ref_path.is_file():
                        retry_payload = dict(payload)
                        retry_payload.pop("voice", None)
                        re_registered = self.register_voice(ref_path, ref_tx)
                        if re_registered:
                            retry_payload["voice"] = re_registered
                        else:
                            retry_payload["ref_audio"] = self._encode_audio_data_uri(ref_path)
                            if ref_tx:
                                retry_payload["ref_text"] = ref_tx
                        resp = self._session.post(
                            f"{self.base_url}/v1/audio/speech",
                            headers=headers,
                            json=retry_payload,
                            timeout=req_timeout,
                        )
            if resp.status_code >= 400:
                detail = resp.text[:400].strip()
                raise SpeechRequestError(
                    f"ZONOS3-Small speech failed (HTTP {resp.status_code}): {detail}",
                    resp.status_code,
                    no_audio=True,
                )
            if not resp.content or len(resp.content) <= 44:
                raise SpeechRequestError("ZONOS3-Small returned empty audio.", 502, no_audio=True)
            if payload.get("response_format", "wav") == "wav" and resp.content[:4] != b"RIFF":
                raise SpeechRequestError(
                    f"ZONOS3-Small returned non-WAV audio payload ({resp.content[:80]!r}).",
                    502,
                    no_audio=True,
                )
            return resp.content
        except requests.RequestException as exc:
            raise SpeechRequestError(f"ZONOS3-Small request error: {exc}", 503, no_audio=True) from exc
        finally:
            self._end_request()

    @staticmethod
    def _split_asr_windows(samples, sr: int, window_seconds: float = ZONOS3_TRANSCRIBE_WINDOW_SECONDS) -> list[tuple[int, int]]:
        """Match official `zonos3/engine.py` `_split_windows`: <= 300 s cut at lowest-energy 0.5 s in last 30 s."""
        import numpy as np

        n = int(len(samples))
        win = max(1, int(window_seconds * sr))
        tail = min(win, max(1, int(30.0 * sr)))
        hop = max(1, int(0.5 * sr))
        out: list[tuple[int, int]] = []
        a = 0
        while n - a > win:
            lo = a + win - tail
            seg = samples[lo:a + win]
            k = len(seg) // hop
            if k >= 1:
                energy = np.mean(seg[: k * hop].reshape(k, hop) ** 2, axis=1)
                cut = lo + int(np.argmin(energy)) * hop + hop // 2
            else:
                cut = a + win
            out.append((a, cut))
            a = cut
        out.append((a, n))
        return out

    @staticmethod
    def _probe_audio_duration(path: Path) -> float:
        """Return audio duration in seconds across WAV and compressed formats without failing on mocks."""
        import wave

        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    if sr > 0:
                        return wf.getnframes() / float(sr)
            except Exception:
                pass
        try:
            from h3_app.audio import pcm as audio_pcm

            samples = audio_pcm.load_audio_file(path, 16000, stereo=False)
            if samples.size > 0:
                return float(len(samples)) / 16000.0
        except Exception:
            pass
        return 0.0

    def _estimate_text_tokens(self, text: str) -> int:
        """Estimate SuperBPE token count conservatively so `<system><asr>` never exceeds 256 tokens."""
        s = str(text or "")
        if not s:
            return 0
        tok_entry = self._get_local_bpe_tokenizer()
        if tok_entry is not None:
            tk, _offset = tok_entry
            try:
                return len(tk.encode(s, add_special_tokens=False).ids)
            except Exception:
                pass
        # SuperBPE (~40,960 vocab): ~1 token per 3.5 ASCII chars, ~1.25 tokens per CJK/non-ASCII char
        ascii_chars = sum(1 for ch in s if ord(ch) < 128)
        wide_chars = len(s) - ascii_chars
        return int(ascii_chars // 3 + wide_chars * 1.35 + 3)

    def _cap_asr_instructions(self, instructions: str, *, speaker_labels: bool) -> str:
        """Bound custom ASR instructions within official `zonos3/prompt.py` `INSTRUCTION_TOKENS = 256`."""
        cleaned = " ".join(str(instructions or "").split()).strip()
        if not cleaned:
            return ""
        reserved = (self._estimate_text_tokens(" " + ZONOS3_SPEAKER_LABEL_INSTRUCTION) if speaker_labels else 0) + 16
        budget = max(32, ZONOS3_ASR_INSTRUCTION_TOKENS - reserved)
        if self._estimate_text_tokens(" " + cleaned) <= budget:
            return cleaned
        lo, hi = 0, len(cleaned)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = cleaned[:mid].rstrip()
            if self._estimate_text_tokens(" " + cand) <= budget:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    def _recent_context_tail(self, text: str, *, used_tokens: int = 0) -> str:
        """Match official `zonos3/prompt.py` `_recent_words`: longest trailing plain context fitting `INSTRUCTION_TOKENS`."""
        from h3_app.audio.zonos3_script import strip_speech_tags

        plain = strip_speech_tags(str(text or ""))
        cleaned = " ".join(plain.split()).strip()
        if not cleaned:
            return ""
        wrapper_tokens = self._estimate_text_tokens(" " + ZONOS3_EARLIER_INSTRUCTION.format(context=""))
        budget = ZONOS3_ASR_INSTRUCTION_TOKENS - int(used_tokens) - wrapper_tokens - 6
        if budget < 8:
            return ""
        # Bound initial candidate window tightly before binary searching word/CJK boundaries
        if len(cleaned) > budget * 4:
            cleaned = cleaned[-(budget * 4) :]
            if " " in cleaned and ord(cleaned[0]) < 128:
                cleaned = cleaned.split(" ", 1)[1]
        if self._estimate_text_tokens(cleaned) <= budget:
            return cleaned
        cuts = [
            i
            for i in range(len(cleaned))
            if not cleaned[i].isspace()
            and (i == 0 or cleaned[i - 1].isspace() or ord(cleaned[i]) >= 0x3000 or ord(cleaned[i - 1]) >= 0x3000)
        ]
        lo, hi = 0, len(cuts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._estimate_text_tokens(cleaned[cuts[mid] :]) <= budget:
                hi = mid
            else:
                lo = mid + 1
        return cleaned[cuts[lo] :].strip() if lo < len(cuts) else ""

    def _transcribe_vllm_windowed(
        self,
        path: Path,
        *,
        duration: float,
        speaker_labels: bool,
        pauses: bool,
        instructions: str,
        prompt: str,
        temperature: float,
        connect_timeout: float | None = None,
    ) -> str | None:
        """Window recordings > 300 s on vLLM-Omni (matching `zonos3/engine.py` `_transcribe_long`).

        Returns ``None`` when the clip fits in a single <= 300 s window.
        """
        import tempfile
        from h3_app.audio import pcm as audio_pcm

        if duration <= ZONOS3_TRANSCRIBE_WINDOW_SECONDS:
            return None

        samples = audio_pcm.load_audio_file(path, ZONOS3_AUDIO_RATE, stereo=False)
        windows = self._split_asr_windows(samples, ZONOS3_AUDIO_RATE)
        if len(windows) <= 1:
            return None

        base_parts: list[str] = []
        if speaker_labels:
            base_parts.append(ZONOS3_SPEAKER_LABEL_INSTRUCTION)
        if instructions.strip():
            base_parts.append(instructions.strip())
        base_tokens = sum(self._estimate_text_tokens(" " + p) for p in base_parts)

        pieces: list[str] = []
        context_so_far = str(prompt or "").strip()
        with tempfile.TemporaryDirectory(prefix="zonos3-asr-win-") as tmp:
            tmp_dir = Path(tmp)
            for idx, (a, b) in enumerate(windows):
                check_cancelled()
                chunk_wav = tmp_dir / f"win_{idx:03d}.wav"
                audio_pcm.write_wav(samples[a:b], ZONOS3_AUDIO_RATE, chunk_wav)
                sys_parts = list(base_parts)
                tail_ctx = self._recent_context_tail(context_so_far, used_tokens=base_tokens)
                if tail_ctx:
                    sys_parts.append(ZONOS3_EARLIER_INSTRUCTION.format(context=tail_ctx))
                part = _normalize_vllm_asr_specials(
                    self.chat_audio(
                        chunk_wav,
                        "",
                        system=" ".join(sys_parts),
                        max_tokens=_asr_max_tokens((b - a) / float(ZONOS3_AUDIO_RATE), descriptive=bool(instructions.strip())),
                        temperature=temperature,
                        task="asr",
                        pauses=pauses,
                        skip_special_tokens=False,
                        connect_timeout=connect_timeout,
                    )
                )
                if part:
                    pieces.append(part)
                    context_so_far = f"{context_so_far} {part}".strip()
        return " ".join(pieces).strip()

    def transcribe(
        self,
        audio_path: Path | str,
        *,
        speaker_labels: bool = False,
        pauses: bool = False,
        instructions: str = "",
        prompt: str = "",
        temperature: float = 0.0,
        connect_timeout: float | None = None,
    ) -> str:
        """Transcribe audio via `/v1/audio/transcriptions` (`zonos3-serve`) or `/v1/chat/completions` (`vllm_omni`)."""
        from h3_app.audio.zonos3_script import trim_repetition_loop

        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        if speaker_labels and pauses:
            pauses = False  # Official `zonos3/prompt.py`: `pauses` and `speaker_labels` cannot be combined
        capped_instructions = self._cap_asr_instructions(instructions, speaker_labels=speaker_labels)
        if self.uses_vllm_omni:
            duration = self._probe_audio_duration(path)
            windowed = self._transcribe_vllm_windowed(
                path,
                duration=duration,
                speaker_labels=speaker_labels,
                pauses=pauses,
                instructions=capped_instructions,
                prompt=prompt,
                temperature=temperature,
                connect_timeout=connect_timeout,
            )
            if windowed is not None:
                return trim_repetition_loop(windowed)
            # Match official `zonos3/prompt.py` `asr()`: all instructions (speaker labels,
            # custom instructions, earlier context) go in the system turn; the user turn
            # carries only the audio (`<system><asr>[<pauses>] ... <user><audio> ctx`).
            # Pass `skip_special_tokens=False` because `⟨speaker:k⟩` and `⟨pause:k⟩` are
            # marked `special=True` in `tokenizer.json` and vLLM strips them by default!
            sys_parts: list[str] = []
            if speaker_labels:
                sys_parts.append(ZONOS3_SPEAKER_LABEL_INSTRUCTION)
            if capped_instructions:
                sys_parts.append(capped_instructions)
            base_tokens = sum(self._estimate_text_tokens(" " + p) for p in sys_parts)
            tail_ctx = self._recent_context_tail(prompt, used_tokens=base_tokens)
            if tail_ctx:
                sys_parts.append(ZONOS3_EARLIER_INSTRUCTION.format(context=tail_ctx))
            raw_out = self.chat_audio(
                path,
                "",
                system=" ".join(sys_parts),
                max_tokens=_asr_max_tokens(duration or 30.0, descriptive=bool(capped_instructions)),
                temperature=temperature,
                task="asr",
                pauses=pauses,
                skip_special_tokens=False,
                connect_timeout=connect_timeout,
            )
            return trim_repetition_loop(_normalize_vllm_asr_specials(raw_out))
        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "temperature": str(float(temperature)),
        }
        if speaker_labels:
            data["speaker_labels"] = "true"
        elif pauses:
            data["pauses"] = "true"
        if capped_instructions:
            data["instructions"] = capped_instructions
        if prompt.strip():
            base_tokens = (
                (self._estimate_text_tokens(" " + ZONOS3_SPEAKER_LABEL_INSTRUCTION) if speaker_labels else 0)
                + (self._estimate_text_tokens(" " + capped_instructions) if capped_instructions else 0)
            )
            capped_prompt = self._recent_context_tail(prompt, used_tokens=base_tokens)
            if capped_prompt:
                data["prompt"] = capped_prompt

        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=req_timeout,
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small transcription failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return trim_repetition_loop(str(payload.get("text") or "").strip())
            return trim_repetition_loop(resp.text.strip())
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small transcription error: {exc}") from exc
        finally:
            self._end_request()

    def _translate_single_window(
        self,
        path: Path,
        *,
        target: str,
        duration: float,
        temperature: float,
    ) -> str:
        from h3_app.audio.zonos3_script import trim_repetition_loop

        if self.uses_vllm_omni:
            # Match official `zonos3/prompt.py` `translate()`: `task="asr"` with system
            # instruction `"Translate the speech into {language}."` and duration-scaled `max_tokens`.
            raw = self.chat_audio(
                path,
                "",
                system=ZONOS3_TRANSLATE_INSTRUCTION.format(language=target),
                max_tokens=_asr_max_tokens(duration or 30.0, descriptive=False),
                temperature=temperature,
                task="asr",
            )
            return trim_repetition_loop(raw)
        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "language": target,
            "temperature": str(float(temperature)),
        }
        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/translations",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0))),
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small translation failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return trim_repetition_loop(str(payload.get("text") or "").strip())
            return trim_repetition_loop(resp.text.strip())
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small translation error: {exc}") from exc
        finally:
            self._end_request()

    def translate(
        self,
        audio_path: Path | str,
        *,
        language: str = "English",
        temperature: float = 0.0,
    ) -> str:
        """Translate speech into any of 195 languages via `/v1/audio/translations` or `/v1/chat/completions`.

        Automatically windows recordings > 300 s (matching ZONOS3-Small's 300 s ASR training window,
        since upstream `zonos3/engine.py:translate` does not window long recordings).
        """
        import tempfile
        from h3_app.audio import pcm as audio_pcm

        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        target = str(language or "English").strip() or "English"
        duration = self._probe_audio_duration(path)
        if duration > ZONOS3_TRANSCRIBE_WINDOW_SECONDS:
            samples = audio_pcm.load_audio_file(path, ZONOS3_AUDIO_RATE, stereo=False)
            windows = self._split_asr_windows(samples, ZONOS3_AUDIO_RATE)
            if len(windows) > 1:
                pieces: list[str] = []
                with tempfile.TemporaryDirectory(prefix="zonos3-tr-win-") as tmp:
                    tmp_dir = Path(tmp)
                    for idx, (a, b) in enumerate(windows):
                        check_cancelled()
                        chunk_wav = tmp_dir / f"tr_win_{idx:03d}.wav"
                        audio_pcm.write_wav(samples[a:b], ZONOS3_AUDIO_RATE, chunk_wav)
                        win_dur = (b - a) / float(ZONOS3_AUDIO_RATE)
                        part = self._translate_single_window(
                            chunk_wav,
                            target=target,
                            duration=win_dur,
                            temperature=temperature,
                        )
                        if part:
                            pieces.append(part)
                return " ".join(pieces).strip()
        return self._translate_single_window(path, target=target, duration=duration, temperature=temperature)

    def _get_local_bpe_tokenizer(self) -> tuple[Any, int] | None:
        """Load an already-materialized local `tokenizer.json` for lossless `token_ids` decoding (never downloads)."""
        if self._local_bpe_tokenizer_checked:
            return self._local_bpe_tokenizer
        self._local_bpe_tokenizer_checked = True
        candidates: list[Path] = []
        if self._vllm_model_dir is not None:
            candidates.append(self._vllm_model_dir / "tokenizer.json")
        configured_path = Path(str(self.settings.model_id or "").strip())
        if configured_path.is_dir():
            candidates.append(configured_path / "tokenizer.json")
        try:
            root = zonos3_models_root(self.runtime)
            if root.is_dir():
                for child in sorted(root.iterdir()):
                    if child.is_dir() and child.name != "zac1_hf":
                        candidates.append(child / "tokenizer.json")
        except Exception:
            pass
        for tok_path in candidates:
            if tok_path.is_file():
                try:
                    from tokenizers import Tokenizer

                    tk = Tokenizer.from_file(str(tok_path))
                    if not hasattr(tk, "token_to_id") and hasattr(tk, "compile"):
                        tk = tk.compile()
                    bos_id = tk.token_to_id("<|zonos_bos|>")
                    bpe_offset = 0 if bos_id == 2 else 4
                    self._local_bpe_tokenizer = (tk, bpe_offset)
                    return self._local_bpe_tokenizer
                except Exception:
                    continue
        return None

    def _decode_vllm_token_ids(self, token_ids: list[int] | tuple[int, ...]) -> str | None:
        """Decode raw Stage-0 integer `token_ids` matching official `Zonos3TextTokenizer.decode`.

        Preserves `[speaker:k]` (`40975..40990`), `[backchannel:speaker:k]` (`40996..41011`),
        and `[pause:x]` (`41012..41021`) directly from integer IDs while batch-decoding contiguous
        BPE spans (`4..40963`) so multi-byte CJK UTF-8 sequences never split across special tokens.
        """
        tok_entry = self._get_local_bpe_tokenizer()
        if tok_entry is None:
            return None
        tk, bpe_offset = tok_entry
        parts: list[str] = []
        bpe_buf: list[int] = []

        def _flush() -> None:
            if not bpe_buf:
                return
            raw = [i - bpe_offset for i in bpe_buf] if bpe_offset else list(bpe_buf)
            parts.append(tk.decode(raw, skip_special_tokens=False))
            bpe_buf.clear()

        for tok in token_ids:
            tid = int(tok)
            if tid in (3, 40967):  # EOS_TOKEN_ID, END_TOKEN_ID
                break
            if 40975 <= tid <= 40990:
                _flush()
                parts.append(f" [speaker:{tid - 40974}] ")
            elif 40996 <= tid <= 41011:
                _flush()
                parts.append(f" [backchannel:speaker:{tid - 40995}] ")
            elif 41012 <= tid <= 41021:
                _flush()
                val = f"{_ZONOS3_PAUSE_EDGES[tid - 41012]:g}"
                parts.append(f" [pause:{val}] ")
            elif 4 <= tid < 40964:
                bpe_buf.append(tid)
        _flush()
        return re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()

    def chat_audio(
        self,
        audio_path: Path | str,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.0,
        task: str = "chat",
        pauses: bool = False,
        skip_special_tokens: bool | None = None,
        connect_timeout: float | None = None,
    ) -> str:
        """Call `POST /v1/chat/completions` with audio input for freeform audio QA/analysis, ASR, or structured JSON."""
        messages: list[dict[str, Any]] = []
        if system.strip() and (self.uses_vllm_omni or task == "chat"):
            messages.append({"role": "system", "content": system.strip()})
        if self.uses_vllm_omni:
            audio_part: dict[str, Any] = {
                "type": "audio_url",
                "audio_url": {"url": self._encode_audio_data_uri(audio_path)},
            }
        else:
            b64, fmt = self._encode_audio_b64_and_format(audio_path)
            audio_part = {"type": "input_audio", "input_audio": {"format": fmt, "data": b64}}
        user_content: list[dict[str, Any]] = [audio_part]
        if str(prompt or "").strip():
            user_content.append({"type": "text", "text": str(prompt).strip()})
        messages.append({"role": "user", "content": user_content})
        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if self.uses_vllm_omni:
            body["modalities"] = ["text"]
            body["return_token_ids"] = True
            # Match official `zonos3/sampling.py` `TEXT_DEFAULT` (`top_p=1.0, top_k=0/-1, repetition_penalty=1.0`)
            # so `generation_config.json` audio defaults (`0.69 / 80 / 2.4`) never disable Stage-0 fused Triton text sampling.
            stage0_sp: dict[str, Any] = {
                "temperature": float(temperature),
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "max_tokens": int(max_tokens),
            }
            if skip_special_tokens is not None:
                body["skip_special_tokens"] = bool(skip_special_tokens)
                stage0_sp["skip_special_tokens"] = bool(skip_special_tokens)
            body["sampling_params_list"] = [stage0_sp]
            ct_kwargs: dict[str, Any] = {}
            if task and task != "chat":
                ct_kwargs["task"] = task
            if pauses and task in ("asr", "tts"):
                ct_kwargs["pauses"] = True
            if ct_kwargs:
                body["chat_template_kwargs"] = ct_kwargs
        elif task and task != "chat":
            body["task"] = task

        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=req_timeout,
            )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small audio chat failed (HTTP {resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            choices = payload.get("choices") or []
            if not choices:
                return ""
            choice0 = choices[0]
            if self.uses_vllm_omni:
                raw_tids = choice0.get("token_ids")
                if isinstance(raw_tids, list) and raw_tids:
                    decoded = self._decode_vllm_token_ids(raw_tids)
                    if decoded is not None:
                        return decoded
            msg = choice0.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text") or "") for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small audio chat error: {exc}") from exc
        finally:
            self._end_request()

    def chat_text(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.0,
        connect_timeout: float | None = None,
    ) -> str:
        """Call text-only `POST /v1/chat/completions` on ZONOS3-Small (e.g. translating diarized ASR transcripts)."""
        messages: list[dict[str, Any]] = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": str(prompt or "").strip()})
        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if self.uses_vllm_omni:
            body["modalities"] = ["text"]
            body["sampling_params_list"] = [
                {
                    "temperature": float(temperature),
                    "top_p": 1.0,
                    "top_k": -1,
                    "repetition_penalty": 1.0,
                    "max_tokens": int(max_tokens),
                }
            ]
        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=req_timeout,
            )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small text chat failed (HTTP {resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            choices = payload.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text") or "") for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small text chat error: {exc}") from exc
        finally:
            self._end_request()


_SHARED_LOCK = threading.Lock()
_SHARED_SERVER: Zonos3Server | None = None


def shared_zonos3_server(runtime, settings: Zonos3ServingSettings | None = None) -> Zonos3Server:
    global _SHARED_SERVER
    cfg = settings or load_zonos3_settings()
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None and _SHARED_SERVER.settings == cfg:
            return _SHARED_SERVER
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
        _SHARED_SERVER = Zonos3Server(runtime, cfg)
        return _SHARED_SERVER


def stop_zonos3_server() -> None:
    global _SHARED_SERVER
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
            _SHARED_SERVER = None


def release_zonos3_for_job(job_family: str | None = None) -> None:
    """Stop local `zonos3-serve` when another GPU job family needs VRAM (no-op for remote endpoints)."""
    if job_family and job_family in COEXISTING_FAMILIES:
        return
    with _SHARED_LOCK:
        srv = _SHARED_SERVER
    if srv is None or srv.settings.is_remote:
        return
    if srv.running():
        srv.stop()


atexit.register(stop_zonos3_server)


__all__ = [
    "COEXISTING_FAMILIES",
    "ZONOS3_AUDIO_RATE",
    "ZONOS3_DEFAULT_REPETITION_PENALTY",
    "ZONOS3_DEFAULT_TEMPERATURE",
    "ZONOS3_DEFAULT_TOP_K",
    "ZONOS3_DEFAULT_TOP_P",
    "ZONOS3_FRAME_RATE",
    "ZONOS3_STUDIO_INSTRUCTION",
    "ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION",
    "Zonos3Server",
    "ensure_zonos3_studio_instruction",
    "format_zonos3_voice_design_instructions",
    "normalize_zonos3_language",
    "release_zonos3_for_job",
    "shared_zonos3_server",
    "stop_zonos3_server",
    "zonos3_frame_budget",
    "zonos3_preset_sampling",
    "zonos3_preset_temperature",
    "zonos3_sampling_params",
]
