"""Managed AmphionLive-1.0 (`amphion_live`) dual-stem full-duplex serving on unified `h3-serve`."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
import websocket

from h3_app import gpu_runtime
from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from .schema import (
    AMPHION_DEFAULT_MODEL,
    AMPHION_DEFAULT_PORT,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    SAMPLE_RATE_NATIVE,
    clamp,
    parse_beat_at_s,
)
from .speakers import detect_language_code, rms

AMPHION_INPUT_SR = 16000
AMPHION_OUTPUT_SR = 48000
AMPHION_FRAME_MS = 80
AMPHION_STAGE_INIT_TIMEOUT_S = int(os.getenv("H3_PODCAST_AMPHION_STARTUP_TIMEOUT", "900") or "900")
AMPHION_COMPLETE_MARKER = ".h3-complete"
AMPHION_VOICE_MIN_S = 1.5
AMPHION_VOICE_MAX_S = 10.0  # safely under AmphionLive's 12 s voice_clone limit and gateway payload cap
AMPHION_VOICE_MIN_RMS = 0.008  # safely above voice_clone.py's 0.005 silence floor
AMPHION_MAX_INSTRUCTIONS_CHARS = 11500
AMPHION_MAX_SLOTS_RANGE = (4096, 262144)
AMPHION_DEFAULT_MAX_SLOTS = 16384
AMPHION_MODEL_MAX_SLOTS: dict[str, int] = {
    "9b": 262144,   # Qwen3.5-9B hybrid (max_position_embeddings=262144)
    "4b": 32768,    # Qwen3-4B dense (max_position_embeddings=40960)
    "1.7b": 32768,  # Qwen3-1.7B dense (max_position_embeddings=40960)
    "0.6b": 32768,  # Qwen3-0.6B dense (max_position_embeddings=40960)
}
# Per-slot BF16 KV cache bytes per session row: 2 * full_attn_layers * kv_heads * head_dim * 2 bytes.
AMPHION_KV_BYTES_PER_SLOT: dict[str, int] = {
    "9b": 8 * 2 * 4 * 256 * 2,     # 32 KiB/slot (only 8 of 32 layers are full-attention)
    "4b": 36 * 2 * 8 * 128 * 2,    # 144 KiB/slot
    "1.7b": 28 * 2 * 8 * 128 * 2,  # 112 KiB/slot
    "0.6b": 28 * 2 * 8 * 128 * 2,  # 112 KiB/slot
}
AMPHION_ENCODER_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
AMPHION_ENCODER_FILE = "nemotron-3.5-asr-streaming-0.6b.nemo"
AMPHION_TALKER_REPO = "AmphionLive/AmphionLive-1.0-Talker"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_AMPHION_PREFILL_LOCK = threading.Lock()
_ACTIVE_PAIRS_LOCK = threading.Lock()
_ACTIVE_PAIRS_COUNT = 0
_ACTIVE_AMPHION_H3_SERVE_URL: str | None = None


def _set_active_amphion_h3_serve_url(url: str | None) -> None:
    global _ACTIVE_AMPHION_H3_SERVE_URL
    _ACTIVE_AMPHION_H3_SERVE_URL = url

# (HF repo_id, persistent local folder name, typical BF16 peak GPU VRAM in GiB)
AMPHION_CHECKPOINTS: dict[str, tuple[str, str, float]] = {
    "9b": ("AmphionLive/AmphionLive-1.0-9B", "amphionlive_9b", 28.4),
    "4b": ("AmphionLive/AmphionLive-1.0-4B", "amphionlive_4b", 19.9),
    "1.7b": ("AmphionLive/AmphionLive-1.0-1.7B", "amphionlive_1_7b", 15.2),
    "0.6b": ("AmphionLive/AmphionLive-1.0-0.6B", "amphionlive_0_6b", 13.1),
}

AMPHION_MODEL_PRESETS: tuple[dict[str, str], ...] = (
    {"id": "AmphionLive/AmphionLive-1.0-9B", "label": "AmphionLive-1.0 9B (1 GPU · ~28 GiB BF16 / ~26 GiB NF4)"},
    {"id": "AmphionLive/AmphionLive-1.0-4B", "label": "AmphionLive-1.0 4B (1 GPU · ~20 GiB BF16 / ~18 GiB NF4)"},
    {"id": "AmphionLive/AmphionLive-1.0-1.7B", "label": "AmphionLive-1.0 1.7B (1 GPU · ~15 GiB BF16 / ~13 GiB NF4)"},
    {"id": "AmphionLive/AmphionLive-1.0-0.6B", "label": "AmphionLive-1.0 0.6B (1 GPU · ~13 GiB · lightweight)"},
)

_COHOST_PREAMBLE: dict[str, str] = {
    "en": (
        "You are a human podcast co-host in a live studio conversation with your co-host. "
        "You are not an AI assistant—speak naturally in character without reading stage directions, labels, or markdown."
    ),
    "zh": (
        "你是一位正在录音棚里与搭档对谈的播客主持人。"
        "你不是 AI 助手——请直接以主持人身份自然口语对谈，不要念出舞台提示、编号或 Markdown 符号。"
    ),
    "ja": (
        "あなたはスタジオで相方と対談するポッドキャストの共同ホストです。"
        "AIアシスタントではありません。箇条書きやト書きを読み上げず、自然に会話してください。"
    ),
    "ko": (
        "당신은 스튜디오에서 파트너와 대화를 나누는 팟캐스트 공동 호스트입니다. "
        "AI 어시스턴트가 아니므로 지문이나 번호를 읽지 말고 자연스럽게 대화하세요."
    ),
}

_KICKOFF_CUES: dict[str, str] = {
    "en": "Speak now in character as {name} talking to {partner}.",
    "zh": "请以{name}的身份直接开口和{partner}对话。",
    "ja": "{name}として{partner}へ話しかけてください。",
    "ko": "{name} 역할로 {partner}에게 말을 걸며 시작하세요.",
}


def amphion_models_root(models_root: Path | None = None) -> Path:
    """Return the persistent directory holding downloaded AmphionLive checkpoints and Talker/encoder assets."""
    configured = os.getenv("H3_PODCAST_AMPHION_MODELS", "").strip()
    if configured:
        return Path(configured)
    base = Path(models_root) if models_root is not None else Path("models")
    return base / "amphionlive_serving"


def resolve_amphion_checkpoint_key(model_path_or_key: str | None = None) -> str | None:
    """Resolve an AmphionLive checkpoint alias or HF repo ID to an `AMPHION_CHECKPOINTS` key."""
    raw = str(
        model_path_or_key
        if model_path_or_key is not None
        else os.getenv("H3_PODCAST_AMPHION_MODEL", AMPHION_DEFAULT_MODEL)
    ).strip()
    if not raw:
        return "9b"
    low = raw.lower()
    if low in AMPHION_CHECKPOINTS:
        return low
    for key, (repo_id, _folder, _gb) in AMPHION_CHECKPOINTS.items():
        if low == repo_id.lower() or low.endswith(f"-{key}") or low.endswith(f"_{key}"):
            return key
    return None


def amphion_model_max_slots(model_path: str | None = None) -> int:
    """Maximum supported power-of-two Thinker `--max-slots` for the chosen AmphionLive checkpoint."""
    key = resolve_amphion_checkpoint_key(model_path)
    if key in AMPHION_MODEL_MAX_SLOTS:
        return AMPHION_MODEL_MAX_SLOTS[key]
    return AMPHION_MAX_SLOTS_RANGE[1]


def amphion_gpu_max_slots(
    model_path: str | None = None,
    *,
    gpu_total_gib: float | None = None,
) -> int:
    """Maximum safe local Thinker `--max-slots` given model architecture and GPU VRAM tier."""
    model_cap = amphion_model_max_slots(model_path)
    if gpu_total_gib is None:
        return min(model_cap, 65536)
    if gpu_total_gib >= 175.0:
        gpu_cap = 262144
    elif gpu_total_gib >= 130.0:
        gpu_cap = 131072
    elif gpu_total_gib >= 75.0:
        gpu_cap = 65536
    elif gpu_total_gib >= 40.0:
        gpu_cap = 32768
    else:
        gpu_cap = 16384
    return min(model_cap, gpu_cap)


def estimated_amphion_vram_gib(
    model_path: str,
    *,
    talker_quant: str = "none",
    max_slots: int = AMPHION_DEFAULT_MAX_SLOTS,
    max_sessions: int = 8,
) -> float:
    """Estimated peak GPU VRAM in GiB for AmphionLive serving, including Thinker KV cache scaling."""
    key = resolve_amphion_checkpoint_key(model_path)
    base = float(AMPHION_CHECKPOINTS[key][2]) if key in AMPHION_CHECKPOINTS else 28.4
    if str(talker_quant or "").strip().lower() == "nf4":
        base = max(10.0, base - 1.9)
    extra_slots = max(0, int(max_slots or AMPHION_DEFAULT_MAX_SLOTS) - AMPHION_DEFAULT_MAX_SLOTS)
    if extra_slots > 0:
        kv_per_slot = AMPHION_KV_BYTES_PER_SLOT.get(key or "9b", AMPHION_KV_BYTES_PER_SLOT["9b"])
        extra_kv_gib = (extra_slots * kv_per_slot * max(2, int(max_sessions))) / float(1024 ** 3)
        base += extra_kv_gib
    return round(base, 1)


def effective_amphion_max_slots(
    requested: int | None = None,
    *,
    model_path: str | None = None,
    gpu_total_gib: float | None = None,
    remote: bool = False,
) -> int:
    """Resolve effective AmphionLive Thinker `--max-slots` (bounded by model native ctx and local GPU)."""
    raw = int(requested or AMPHION_DEFAULT_MAX_SLOTS)
    model_cap = amphion_model_max_slots(model_path)
    cap = model_cap if remote else amphion_gpu_max_slots(model_path, gpu_total_gib=gpu_total_gib)
    return max(AMPHION_MAX_SLOTS_RANGE[0], min(cap, raw))


def ensure_amphion_checkpoint_local(
    model_path_or_key: str,
    models_root: Path,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> Path:
    """Ensure the AmphionLive Thinker checkpoint exists locally for unified `h3-serve`."""
    root = amphion_models_root(models_root)
    raw = str(model_path_or_key or AMPHION_DEFAULT_MODEL).strip()
    local_candidate = Path(raw)
    if local_candidate.is_dir():
        return local_candidate.resolve()
    key = resolve_amphion_checkpoint_key(raw)
    if key is not None:
        repo_id, folder, est_gb = AMPHION_CHECKPOINTS[key]
    else:
        repo_id = raw
        folder = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "amphionlive_custom"
        est_gb = 18.0
    return _download_hf_snapshot(
        repo_id,
        root / folder,
        size_gb=max(1.5, est_gb * 0.65),
        token=token,
        log=log,
        ram=ram,
    )


def _download_hf_snapshot(
    repo_id: str,
    target: Path,
    *,
    allow_patterns: list[str] | None = None,
    size_gb: float = 4.0,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> Path:
    from h3_models import hub_snapshot_bytes, ram_directory

    marker = target / AMPHION_COMPLETE_MARKER
    if marker.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file():
            return target
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        size = hub_snapshot_bytes(repo_id, None, token) or int(size_gb * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            target.mkdir(parents=True, exist_ok=True)
            log(f"[amphion-serving] Downloading {repo_id} (~{size_gb:.1f} GB, first use only).")
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "local_dir": str(target),
                "token": token or None,
            }
            if allow_patterns:
                kwargs["allow_patterns"] = allow_patterns
            snapshot_download(**kwargs)
            marker.write_text(f"{repo_id}\n", encoding="utf-8")
    return target


def ensure_amphion_encoder_local(
    models_root: Path,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> Path:
    """Ensure the Nemotron-3.5-ASR-0.6B streaming encoder + RNNT tokenizer exist locally for `h3-serve`."""
    root = amphion_models_root(models_root)
    target = _download_hf_snapshot(
        AMPHION_ENCODER_REPO,
        root / "nemotron-3.5-asr-streaming-0.6b",
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
        size_gb=1.2,
        token=token,
        log=log,
        ram=ram,
    )
    # Backfill `tokenizer.json` (~300 KB) on existing installs cached before RNNT ASR support was added.
    if not (target / "tokenizer.json").is_file():
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=AMPHION_ENCODER_REPO,
                filename="tokenizer.json",
                local_dir=str(target),
                token=token or None,
            )
        except Exception:
            pass
    return target


def amphion_http_base_url(endpoint_url: str, port: int) -> str:
    """Convert a configured HTTP(S) or WS(S) endpoint URL to an HTTP(S) base URL for health probes."""
    raw = str(endpoint_url or "").strip()
    if not raw:
        if _ACTIVE_AMPHION_H3_SERVE_URL:
            return _ACTIVE_AMPHION_H3_SERVE_URL
        return f"http://127.0.0.1:{int(port)}"
    parsed = urlsplit(raw)
    http_scheme = "https" if parsed.scheme in {"https", "wss"} else "http"
    return urlunsplit((http_scheme, parsed.netloc, "", "", "")).rstrip("/")


def amphion_ws_urls(endpoint_url: str, port: int) -> tuple[str, ...]:
    """Resolve ordered candidate WebSocket URLs for unified `h3-serve` or a remote AmphionLive server."""
    raw = str(endpoint_url or "").strip()
    if not raw:
        if _ACTIVE_AMPHION_H3_SERVE_URL:
            parsed = urlsplit(_ACTIVE_AMPHION_H3_SERVE_URL)
            ws_scheme = "wss" if parsed.scheme == "https" else "ws"
            root = urlunsplit((ws_scheme, parsed.netloc, "", "", ""))
            return (f"{root}/ws/amphionlive", f"{root}/v1/realtime?model=amphion-live")
        return (f"ws://127.0.0.1:{int(port)}", f"ws://127.0.0.1:{int(port)}/ws/amphionlive")
    parsed = urlsplit(raw)
    ws_scheme = "wss" if parsed.scheme in {"https", "wss"} else "ws"
    path = parsed.path.rstrip("/")
    query = parsed.query
    exact = urlunsplit((ws_scheme, parsed.netloc, path, query, ""))
    root = urlunsplit((ws_scheme, parsed.netloc, "", "", ""))
    candidates: list[str] = [exact]
    if not path:
        candidates.append(f"{root}/ws/amphionlive")
    elif path != "/ws/amphionlive":
        candidates.append(root)
        candidates.append(f"{root}/ws/amphionlive")
    return tuple(dict.fromkeys(candidates))


def wav_b64_to_amphion_voice_sample(ref_wav_b64: str) -> str:
    """Convert H3's 24 kHz mono WAV base64 into AmphionLive's 16 kHz mono PCM16 LE `voice_sample` base64.

    Enforces AmphionLive's `voice_clone.py` constraints (`1.5–12.0 s`, `RMS >= 0.005`) so speaker
    preset cloning never fails validation on long references or quiet recordings.
    """
    raw_b64 = str(ref_wav_b64 or "").strip()
    if not raw_b64:
        return ""
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    wav_bytes = base64.b64decode(raw_b64)
    samples, rate = pcm.decode_wav(wav_bytes, keep_channels=False)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return ""
    if int(rate) != AMPHION_INPUT_SR:
        arr = pcm.resample_audio(arr, int(rate), AMPHION_INPUT_SR)

    # Strip dead leading/trailing silence while keeping clean speech onset/offset.
    if len(arr) > int(0.4 * AMPHION_INPUT_SR):
        silent = pcm.silent_frames(arr, AMPHION_INPUT_SR, below_peak_db=34.0)
        voiced = np.flatnonzero(~silent)
        if len(voiced) > 0:
            flen = max(1, int(round(pcm.FRAME_SECONDS * AMPHION_INPUT_SR)))
            start = max(0, (int(voiced[0]) - 2) * flen)
            end = min(len(arr), (int(voiced[-1]) + 3) * flen)
            if end - start >= int(0.5 * AMPHION_INPUT_SR):
                arr = arr[start:end]

    max_samples = int(round(AMPHION_VOICE_MAX_S * AMPHION_INPUT_SR))
    if len(arr) > max_samples:
        arr = arr[:max_samples]

    min_samples = int(round(AMPHION_VOICE_MIN_S * AMPHION_INPUT_SR))
    if len(arr) < min_samples:
        # Repeat/pad short reference cleanly so it satisfies AmphionLive's 1.5 s minimum.
        reps = int(math.ceil(min_samples / max(1, len(arr))))
        arr = np.tile(arr, reps)[:min_samples]

    level = rms(arr)
    if level < 1e-5:
        return ""
    if level < AMPHION_VOICE_MIN_RMS:
        gain = min(20.0, (AMPHION_VOICE_MIN_RMS * 2.5) / max(level, 1e-6))
        arr = np.clip(arr * gain, -0.95, 0.95).astype(np.float32)

    arr = pcm.apply_edge_fade(arr, AMPHION_INPUT_SR, seconds=0.012, head=True, tail=True)
    pcm16 = np.rint(np.clip(arr, -1.0, 32767.0 / 32768.0) * 32768.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def compile_amphion_instructions(card: dict[str, Any], *, speak_first: bool = False) -> tuple[str, str]:
    """Compile an H3 podcast render card into AmphionLive `instructions` + `prompt_language` (`en`|`zh`)."""
    del speak_first  # turn ownership is already encoded cleanly in the compiled H3 render card
    raw_instructions = str(
        card.get("instructions") or f"{card.get('persona', '')}\n{card.get('situation', '')}"
    ).strip()
    lang = str(card.get("language") or "").strip().lower()
    if not lang:
        lang = detect_language_code(raw_instructions)
    preamble = _COHOST_PREAMBLE.get(lang, _COHOST_PREAMBLE["en"])
    full = "\n\n".join(p for p in (preamble, raw_instructions) if p).strip()
    if len(full) > AMPHION_MAX_INSTRUCTIONS_CHARS:
        full = full[:AMPHION_MAX_INSTRUCTIONS_CHARS].rstrip()
    prompt_language = "zh" if lang == "zh" else "en"
    return full, prompt_language


def _kickoff_text(card: dict[str, Any], lang: str) -> str:
    name = str(card.get("name") or "Host A").strip()
    partner = str(card.get("partner") or card.get("partner_name") or "your co-host").strip()
    tpl = _KICKOFF_CUES.get(lang, _KICKOFF_CUES["en"])
    return tpl.format(name=name, partner=partner)


def format_amphion_beat_injection(
    beat: dict[str, Any],
    *,
    speaker_name: str,
    partner_name: str,
    language: str = "en",
) -> str:
    """Format one guided beat as a concise in-character `input.text` trigger (`respond=True`)."""
    text = str(beat.get("text") or "").strip()
    cue = str(beat.get("cue") or "").strip()
    body = f"({cue}) {text}".strip() if (cue and text) else (text or cue)
    if not body:
        return ""
    who = str(speaker_name or "Host").strip()
    other = str(partner_name or "your co-host").strip()
    lang = str(language or "en").strip().lower()
    if lang == "zh":
        return f"由{who}对{other}自然聊起：{body}"
    if lang == "ja":
        return f"{who}として{other}へ自然に話しかけてください：{body}"
    if lang == "ko":
        return f"{who} 역할로 {other}에게 자연스럽게 이야기하세요: {body}"
    return f"Speak now as {who} to {other}: {body}"


def amphion_beat0_uses_kickoff(beats: list[dict[str, Any]] | None) -> bool:
    """Return True when Beat 0 should fire at `t = 0` via the opening kickoff `input.text`."""
    valid = [b for b in (beats or []) if isinstance(b, dict) and str(b.get("text") or b.get("cue") or "").strip()]
    if not valid:
        return False
    at0 = parse_beat_at_s(valid[0].get("at_s"))
    return at0 is None or float(at0) <= 0.0


def schedule_amphion_beats(
    beats: list[dict[str, Any]] | None,
    target_duration_s: float,
) -> list[tuple[float, int, dict[str, Any]]]:
    """Compute `(trigger_s, beat_index, beat)` timestamps for AmphionLive timed beat injection.

    - Any beat carrying an explicit non-negative `at_s` fires at that exact second.
    - Unset beats interpolate smoothly between their nearest anchored neighbors (starting at `0.0 s`
      and ending at `target_duration_s`). When no beat sets `at_s`, this reduces to even spacing
      `target_duration_s * (i / N)` (e.g. `0 s, 30 s, 60 s, 90 s` for 4 beats on 120 s).
    - Beat 0 fires immediately at `t = 0` via the session kickoff `input.text` unless Beat 0 has an
      explicit `at_s > 0`, in which case Beat 0 is included in the returned mid-call schedule.
    """
    valid = [b for b in (beats or []) if isinstance(b, dict) and str(b.get("text") or b.get("cue") or "").strip()]
    n = len(valid)
    dur = max(10.0, float(target_duration_s or 0.0))
    if n == 0:
        return []

    raw_times: list[float | None] = [
        (float(v) if v is not None else None)
        for v in (parse_beat_at_s(b.get("at_s")) for b in valid)
    ]
    beat0_is_kickoff = raw_times[0] is None or raw_times[0] <= 0.0
    times: list[float | None] = list(raw_times)
    if times[0] is None:
        times[0] = 0.0

    # Interpolate any contiguous runs of unset (`None`) timestamps among indices 1..n-1.
    i = 1
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        start = i
        while i < n and times[i] is None:
            i += 1
        end = i - 1
        prev_t = float(times[start - 1] or 0.0)
        if i < n and times[i] is not None:
            next_t = float(times[i])
            span_slots = i - (start - 1)
        else:
            next_t = max(dur, prev_t)
            span_slots = n - (start - 1)
        for j in range(start, end + 1):
            frac = (j - (start - 1)) / float(span_slots)
            times[j] = prev_t + (next_t - prev_t) * frac

    start_idx = 1 if beat0_is_kickoff else 0
    out: list[tuple[float, int, dict[str, Any]]] = []
    for idx in range(start_idx, n):
        trigger_s = round(float(times[idx] or 0.0), 2)
        out.append((trigger_s, idx, valid[idx]))
    out.sort(key=lambda item: (item[0], item[1]))
    return out


def schedule_amphion_live_beats(
    beats: list[dict[str, Any]] | None,
    *,
    default_interval_s: float = 22.0,
    start_offset_s: float = 0.0,
) -> list[tuple[float, int, dict[str, Any]]]:
    """Compute `(trigger_s, beat_index, beat)` timestamps for AmphionLive Live Studio sessions.

    - Explicit `at_s` values fire at `start_offset_s + at_s`.
    - Unset beats space forward by `default_interval_s` from the previous scheduled beat.
    - Beat 0 fires immediately at `start_offset_s` via kickoff/pivot unless it sets `at_s > 0`.
    """
    valid = [b for b in (beats or []) if isinstance(b, dict) and str(b.get("text") or b.get("cue") or "").strip()]
    if not valid:
        return []
    interval = max(1.0, float(default_interval_s or 22.0))
    offset = max(0.0, float(start_offset_s or 0.0))
    at0 = parse_beat_at_s(valid[0].get("at_s"))
    beat0_is_kickoff = at0 is None or float(at0) <= 0.0
    prev_t = offset
    out: list[tuple[float, int, dict[str, Any]]] = []
    start_idx = 1 if beat0_is_kickoff else 0
    for idx in range(start_idx, len(valid)):
        explicit = parse_beat_at_s(valid[idx].get("at_s"))
        if explicit is not None:
            trigger_s = round(offset + float(explicit), 2)
        else:
            trigger_s = round(prev_t + interval, 2)
        prev_t = trigger_s
        out.append((trigger_s, idx, valid[idx]))
    out.sort(key=lambda item: (item[0], item[1]))
    return out


# Calibrated to AmphionLive-1.0 V4.3 null-state yield head (`decode_presets.py` v4.1) for dual-host cross-wiring.
# Key invariants from upstream `engine.py`:
#   - `force_reply_after` MUST exceed the ~1.15 s cross-wire round-trip (playout prime + Talker delay + bias_window[0]),
#     otherwise a host self-triggers in silence before its partner's voice arrives and repeats its own last turn verbatim.
#   - `replay_barge_in=False` prevents yielded hosts from re-hearing old frames and restarting the exact same sentence.
#   - Moderate `start_pad_bias` avoids opening duplicate replies in silence while still keeping handoffs snappy.
AMPHION_INTERACTION_PROFILES: dict[str, dict[str, Any]] = {
    "low": {
        "yield_threshold": 0.025,
        "yield_window": 3,
        "min_user_speech_frames": 5,
        "yield_speech_grace_frames": 3,
        "bias_window": [8, 36],
        "start_pad_bias": -1.3,
        "force_reply_after": 2.2,
    },
    "mid": {
        "yield_threshold": 0.012,
        "yield_window": 3,
        "min_user_speech_frames": 4,
        "yield_speech_grace_frames": 3,
        "bias_window": [6, 36],
        "start_pad_bias": -1.45,
        "force_reply_after": 1.9,
    },
    "high": {
        "yield_threshold": 0.006,
        "yield_window": 3,
        "min_user_speech_frames": 3,
        "yield_speech_grace_frames": 3,
        "bias_window": [4, 34],
        "start_pad_bias": -1.75,
        "force_reply_after": 1.6,
    },
}


def amphion_decode_overrides(
    *,
    guidance_scale: float = 1.7,
    speak_first: bool = True,
    eop_bias: float | None = None,
    temperature_delta: float = 0.0,
    backchannel_level: str = "mid",
) -> dict[str, Any]:
    """Translate H3 podcast pacing & backchannel controls into AmphionLive V4.3 `decode` overrides."""
    lvl = str(backchannel_level or "mid").strip().lower()
    prof = AMPHION_INTERACTION_PROFILES.get(lvl) or AMPHION_INTERACTION_PROFILES["mid"]
    g = clamp(float(guidance_scale), *GUIDANCE_RANGE)
    # Higher guidance / positive eop_bias gently lowers pad bias so the host jumps in briskly,
    # while keeping a floor of -1.15 so Take #4 ("Patient pace") never stalls into dead air.
    eop = float(eop_bias) if eop_bias is not None else 0.05
    g_shift = (g - 1.7) * 0.8
    temp_shift = float(temperature_delta) * 1.0
    start_pad_bias = round(clamp(float(prof["start_pad_bias"]) - (eop - 0.05) * 1.5 - g_shift + temp_shift, -2.5, -1.15), 2)
    # In AmphionLive (`batched_engine.py`), `opening_pad_bias` is only active inside `bias_window` AFTER
    # the other host speaks (never at t=0). Keep it brisk for the opener and gently negative for the listener.
    if speak_first:
        opening_pad_bias = round(clamp(start_pad_bias - 0.5, -2.8, -1.5), 2)
    else:
        opening_pad_bias = round(clamp(start_pad_bias + 0.25, -1.5, -0.9), 2)
    return {
        "start_pad_bias": start_pad_bias,
        "opening_pad_bias": opening_pad_bias,
        "bias_window": list(prof["bias_window"]),
        "yield_threshold": float(prof["yield_threshold"]),
        "yield_window": int(prof["yield_window"]),
        "min_user_speech_frames": int(prof["min_user_speech_frames"]),
        "yield_speech_grace_frames": int(prof["yield_speech_grace_frames"]),
        "force_reply_after": float(prof["force_reply_after"]),
        "replay_barge_in": False,
    }


def _resample_48k_to_24k(samples: np.ndarray, src_rate: int = AMPHION_OUTPUT_SR) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr
    if int(src_rate) == SAMPLE_RATE_NATIVE:
        return arr
    return pcm.resample_audio(arr, int(src_rate), SAMPLE_RATE_NATIVE)


def _resample_24k_to_16k_exact(frame_24k: np.ndarray, target_len: int) -> bytes:
    """Resample one 24 kHz float32 tick frame to exact `target_len` 16 kHz mono PCM16 LE bytes."""
    arr = np.asarray(frame_24k, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return np.zeros(target_len, dtype="<i2").tobytes()
    out = pcm.resample_audio(arr, SAMPLE_RATE_NATIVE, AMPHION_INPUT_SR)
    if len(out) < target_len:
        out = np.pad(out, (0, target_len - len(out)))
    elif len(out) > target_len:
        out = out[:target_len]
    pcm16 = np.rint(np.clip(out, -1.0, 32767.0 / 32768.0) * 32768.0).astype("<i2")
    return pcm16.tobytes()


# Dots.TTS emits 160 ms patches (3840 samples @ 24 kHz) while H3 ticks pop 133.3 ms (3200 samples).
# Priming >= 200 ms (4800 samples, i.e. 2 patches) before draining an active reply prevents popping
# partial 640-sample remnants and zero-padding 106 ms silence holes right into the middle of words.
_AUDIO_PRIME_SAMPLES = 4800


_CAPTION_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？…])\s+")


def _split_caption_clauses(full_text: str) -> list[str]:
    text = str(full_text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _CAPTION_SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts if len(parts) > 1 else [text]


class AmphionSessionStream:
    """Async reader + buffered 24 kHz audio/text consumer for one AmphionLive WebSocket session."""

    def __init__(
        self,
        ws: websocket.WebSocket,
        *,
        label: str,
        input_sr: int = AMPHION_INPUT_SR,
        output_sr: int = AMPHION_OUTPUT_SR,
    ) -> None:
        self.ws = ws
        self.label = label
        self.input_sr = int(input_sr or AMPHION_INPUT_SR)
        self.output_sr = int(output_sr or AMPHION_OUTPUT_SR)
        self._lock = threading.Lock()
        self._audio_chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self._text_parts: list[str] = []
        self._caption_clauses: deque[str] = deque()
        self._caption_tick_stride = 1
        self._caption_ticks_until_next = 0
        self._user_text_parts: list[str] = []
        self._turn_seq = 0
        self._latest_turn_text = ""
        self._prepared_turn_seq = 0
        self._latest_prepared_text = ""
        self._in_reply = False
        self._playout_primed = False
        self._yield_count = 0
        self._continued_count = 0
        self._suppressed_repeat = False
        self._last_stats: dict[str, Any] = {}
        self._error: str | None = None
        self._closed = False
        self._stop = threading.Event()
        self._ready_event = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, name=f"amphion-rx-{label}", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        can_timeout = hasattr(self.ws, "settimeout")
        if can_timeout:
            try:
                self.ws.settimeout(0.35)
            except Exception:
                pass
        try:
            while not self._stop.is_set():
                try:
                    raw = self.ws.recv()
                except (websocket.WebSocketTimeoutException, TimeoutError):
                    continue
                except Exception as exc:
                    if not self._stop.is_set():
                        with self._lock:
                            if self._error is None:
                                self._error = f"AmphionLive WebSocket error ({self.label}): {exc}"
                            self._closed = True
                            self._in_reply = False
                        self._ready_event.set()
                    return
                if not raw:
                    with self._lock:
                        self._closed = True
                        self._in_reply = False
                    self._ready_event.set()
                    return
                if isinstance(raw, (bytes, bytearray, memoryview)):
                    buf = bytes(raw)
                    even = len(buf) - (len(buf) % 2)
                    if even <= 0:
                        continue
                    pcm_f = np.frombuffer(buf[:even], dtype="<i2").astype(np.float32) / 32768.0
                    audio_24k = _resample_48k_to_24k(pcm_f, self.output_sr)
                    with self._lock:
                        self._audio_chunks.append(audio_24k)
                        self._buffered_samples += len(audio_24k)
                    self._ready_event.set()
                    continue
                try:
                    ev = json.loads(raw)
                except Exception:
                    continue
                etype = str(ev.get("type") or "")
                if etype == "error":
                    code = str(ev.get("code") or "")
                    if code == "session_update_invalid":
                        continue
                    msg = str(ev.get("message") or ev.get("error") or ev)
                    with self._lock:
                        self._error = f"AmphionLive error ({self.label}): {msg}"
                        self._closed = True
                        self._in_reply = False
                    self._ready_event.set()
                    return
                with self._lock:
                    if etype == "reply.prepared":
                        prep_txt = str(ev.get("text") or "").strip()
                        if prep_txt:
                            self._prepared_turn_seq = self._turn_seq + 1
                            self._latest_prepared_text = prep_txt
                    elif etype == "reply.started":
                        self._in_reply = True
                        self._turn_seq += 1
                        started_txt = str(ev.get("text") or "").strip()
                        self._latest_turn_text = started_txt
                        self._caption_clauses.clear()
                        self._caption_ticks_until_next = 0
                    elif etype == "reply.text":
                        delta = str(ev.get("delta") or "")
                        if delta:
                            self._text_parts.append(delta)
                            if not self._latest_turn_text:
                                self._latest_turn_text = delta.strip()
                            elif delta.strip() not in self._latest_turn_text:
                                self._latest_turn_text = f"{self._latest_turn_text} {delta.strip()}".strip()
                    elif etype == "user.text":
                        if ev.get("final") and ev.get("text"):
                            u_txt = str(ev.get("text") or "").strip()
                            if u_txt:
                                self._user_text_parts.append(u_txt)
                    elif etype == "reply.done":
                        self._in_reply = False
                        done_txt = str(ev.get("text") or "").strip()
                        if done_txt and not self._latest_turn_text:
                            self._latest_turn_text = done_txt
                        if ev.get("audio_suppressed") == "repeat":
                            self._suppressed_repeat = True
                    elif etype == "yield":
                        # Barge-in: drop any unplayed queued audio and unspoken future caption clauses.
                        self._audio_chunks.clear()
                        self._buffered_samples = 0
                        self._text_parts.clear()
                        self._caption_clauses.clear()
                        self._caption_ticks_until_next = 0
                        self._playout_primed = False
                        self._in_reply = False
                        self._yield_count += 1
                    elif etype == "session.continued":
                        self._continued_count += 1
                    elif etype == "stats":
                        self._last_stats = ev
                if etype in {"reply.prepared", "reply.started", "reply.text", "reply.done", "yield", "user.text"}:
                    self._ready_event.set()
        finally:
            with self._lock:
                self._closed = True
                self._in_reply = False
            self._ready_event.set()

    def raise_if_error(self) -> None:
        with self._lock:
            err = self._error
        if err:
            raise H3Error(err)

    def has_activity(self) -> bool:
        with self._lock:
            return self._buffered_samples > 0 or bool(self._text_parts) or self._in_reply

    def current_turn_seq(self) -> int:
        with self._lock:
            return self._turn_seq

    def has_primed_audio_or_done(self, min_turn_seq: int = 1) -> bool:
        with self._lock:
            if self._error is not None or self._closed:
                return True
            if self._turn_seq < min_turn_seq:
                return False
            if self._buffered_samples >= _AUDIO_PRIME_SAMPLES:
                return True
            if not self._in_reply:
                return True
            return False

    def needs_wait_for_tick(self, n_samples: int = FRAME_SAMPLES) -> bool:
        """True when an active server reply is still buffering audio for the next tick."""
        with self._lock:
            if self._error is not None or self._closed or not self._in_reply:
                return False
            need = n_samples if self._playout_primed else max(n_samples, _AUDIO_PRIME_SAMPLES)
            return self._buffered_samples < need

    def is_speaking(self) -> bool:
        """True while a reply is streaming or buffered audio samples are still playing out."""
        with self._lock:
            return not self._closed and (self._in_reply or self._buffered_samples > 0)

    def is_in_reply(self) -> bool:
        with self._lock:
            return self._in_reply and not self._closed

    def latest_prepared_info(self) -> tuple[int, str]:
        """Return ``(prepared_turn_seq, prepared_text)`` emitted right after Thinker finishes."""
        with self._lock:
            return self._prepared_turn_seq, self._latest_prepared_text

    def latest_turn_info(self) -> tuple[int, str]:
        """Return ``(turn_seq, full_turn_text)`` for cross-host dialogue relay."""
        with self._lock:
            return self._turn_seq, self._latest_turn_text

    def stats_snapshot(self) -> tuple[int, float]:
        """Return ``(backlog_frames, frame_ms_p50)`` from the latest server ``stats`` event."""
        with self._lock:
            st = self._last_stats
        if not st:
            return 0, 0.0
        try:
            backlog = max(0, int(st.get("backlog_frames") or 0))
        except (TypeError, ValueError):
            backlog = 0
        try:
            f_ms = max(0.0, float(st.get("frame_ms_p50") or 0.0))
        except (TypeError, ValueError):
            f_ms = 0.0
        return backlog, f_ms

    def wait_activity(self, timeout_s: float) -> bool:
        self._ready_event.clear()
        if self.has_activity():
            return True
        return self._ready_event.wait(timeout=max(0.0, float(timeout_s)))

    def wait_primed_or_done(
        self,
        timeout_s: float,
        *,
        min_turn_seq: int = 1,
        on_wait: Callable[[], None] | None = None,
    ) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            check_cancelled()
            self.raise_if_error()
            if on_wait is not None:
                on_wait()
            self._ready_event.clear()
            if self.has_primed_audio_or_done(min_turn_seq=min_turn_seq):
                return True
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return self.has_primed_audio_or_done(min_turn_seq=min_turn_seq)
            self._ready_event.wait(timeout=min(0.05, rem))

    def wait_ready_for_tick(
        self,
        n_samples: int = FRAME_SAMPLES,
        timeout_s: float = 60.0,
        *,
        on_wait: Callable[[], None] | None = None,
    ) -> bool:
        """Wait until an active reply has enough buffered samples to pop a full tick (or finishes)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            check_cancelled()
            self.raise_if_error()
            if on_wait is not None:
                on_wait()
            self._ready_event.clear()
            if not self.needs_wait_for_tick(n_samples):
                return True
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return not self.needs_wait_for_tick(n_samples)
            self._ready_event.wait(timeout=min(0.05, rem))

    def pop_tick(self, n_samples: int = FRAME_SAMPLES) -> tuple[np.ndarray, str, dict[str, Any]]:
        """Pop exact `n_samples` @ 24 kHz (or zeros if silent), audio-aligned transcript deltas, and metadata.

        While a reply is actively streaming (`_in_reply`), primes at least `_AUDIO_PRIME_SAMPLES` (200 ms)
        before starting playout and NEVER zero-pads a partial `< n_samples` remnant mid-word; partial tails
        are flushed cleanly with a 6 ms cosine fade-out once `reply.done` arrives. Transcript deltas are
        released only once audio playout actually begins (or if a turn finished with zero audio), pacing
        multi-sentence turns naturally across playout ticks so text never dumps 1-2s ahead of speech.
        """
        self.raise_if_error()
        with self._lock:
            user_text = " ".join(self._user_text_parts).strip()
            self._user_text_parts.clear()
            yields = self._yield_count
            self._yield_count = 0
            continued = self._continued_count
            self._continued_count = 0
            suppressed_repeat = self._suppressed_repeat
            self._suppressed_repeat = False
            in_reply = self._in_reply and not self._closed

            can_pop = False
            if self._buffered_samples > 0:
                if in_reply:
                    if not self._playout_primed and self._buffered_samples >= _AUDIO_PRIME_SAMPLES:
                        self._playout_primed = True
                    # Only pop a complete tick during an active reply so 160 ms patches never get
                    # chopped into 640-sample shards + 106 ms silence holes.
                    if self._playout_primed and self._buffered_samples >= n_samples:
                        can_pop = True
                else:
                    # Reply finished (`reply.done`) or non-reply stream: drain everything including final tail.
                    can_pop = True

            if not can_pop:
                frame = np.zeros(n_samples, dtype=np.float32)
                is_pad = True
                if not in_reply and self._buffered_samples == 0:
                    self._playout_primed = False
            else:
                need = n_samples
                parts: list[np.ndarray] = []
                while need > 0 and self._audio_chunks:
                    head = self._audio_chunks[0]
                    if len(head) <= need:
                        parts.append(self._audio_chunks.popleft())
                        need -= len(head)
                    else:
                        parts.append(head[:need])
                        self._audio_chunks[0] = head[need:]
                        need = 0
                out = np.concatenate(parts) if len(parts) > 1 else parts[0]
                self._buffered_samples = max(0, self._buffered_samples - len(out))
                if len(out) < n_samples:
                    # Final tail after `reply.done`: apply a tiny 6 ms fade-out before zero padding.
                    fade_n = min(len(out), max(1, int(round(0.006 * SAMPLE_RATE_NATIVE))))
                    out = out.copy()
                    out[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
                    out = np.pad(out, (0, n_samples - len(out)))
                    self._playout_primed = False
                elif not in_reply and self._buffered_samples == 0:
                    self._playout_primed = False
                frame = out.astype(np.float32, copy=False)
                is_pad = False

            # Synchronize text emission with actual audio playout (never emit text on pre-prime silent ticks).
            text = ""
            if not is_pad:
                if self._text_parts:
                    joined = "".join(self._text_parts)
                    self._text_parts.clear()
                    # Multi-sentence block delivered upfront (`h3-serve`): pace sentence-by-sentence over audio!
                    clauses = _split_caption_clauses(joined)
                    if len(clauses) > 1 and (in_reply or self._buffered_samples >= n_samples):
                        for idx_c, clause in enumerate(clauses):
                            sep = " " if idx_c > 0 and not clause[:1].isspace() else ""
                            self._caption_clauses.append(f"{sep}{clause}")
                        rem_ticks = (self._buffered_samples + max(1, n_samples) - 1) // max(1, n_samples)
                        est_ticks = max(len(clauses), rem_ticks + (6 if in_reply else 1))
                        self._caption_tick_stride = max(1, min(14, est_ticks // max(1, len(clauses))))
                    else:
                        self._caption_clauses.append(joined)
                        self._caption_tick_stride = 1
                if not in_reply and self._buffered_samples == 0:
                    if self._caption_clauses:
                        text = "".join(self._caption_clauses)
                        self._caption_clauses.clear()
                        self._caption_ticks_until_next = 0
                elif self._caption_clauses:
                    if self._caption_ticks_until_next <= 0:
                        text = self._caption_clauses.popleft()
                        self._caption_ticks_until_next = self._caption_tick_stride - 1
                    else:
                        self._caption_ticks_until_next -= 1
            elif not in_reply and self._buffered_samples == 0:
                # Text-only turn with zero audio frames: flush everything cleanly on turn completion.
                rem_parts: list[str] = []
                if self._caption_clauses:
                    rem_parts.extend(self._caption_clauses)
                    self._caption_clauses.clear()
                if self._text_parts:
                    rem_parts.extend(self._text_parts)
                    self._text_parts.clear()
                text = "".join(rem_parts)
                self._caption_ticks_until_next = 0

            meta: dict[str, Any] = {
                "is_pad": is_pad,
                "speaking": bool(in_reply or not is_pad),
                "in_reply": in_reply,
                "yields": yields,
                "continued": continued,
                "suppressed_repeat": suppressed_repeat,
                "buffered_samples": self._buffered_samples,
            }
            if user_text:
                meta["user_text"] = user_text
            if self._last_stats:
                meta["stats"] = dict(self._last_stats)
            return frame, text, meta

    def send_audio_24k(self, frame_24k: np.ndarray, target_samples_16k: int) -> None:
        self.raise_if_error()
        payload = _resample_24k_to_16k_exact(frame_24k, target_samples_16k)
        send_bin = getattr(self.ws, "send_binary", None)
        if callable(send_bin):
            send_bin(payload)
        else:
            self.ws.send(payload, opcode=websocket.ABNF.OPCODE_BINARY)

    def send_text_input(
        self,
        text: str,
        *,
        role: str = "user",
        respond: bool = False,
        prefetch: bool = False,
    ) -> None:
        self.raise_if_error()
        clean = str(text or "").strip()
        if not clean:
            return
        payload: dict[str, Any] = {
            "type": "input.text",
            "role": "tool" if role == "tool" else "user",
            "text": clean,
        }
        if role == "user" and respond:
            payload["respond"] = True
        elif role == "user" and prefetch:
            payload["prefetch"] = True
        self.ws.send(json.dumps(payload, ensure_ascii=False))

    def send_turn_handoff(self) -> None:
        self.raise_if_error()
        self.ws.send(json.dumps({"type": "turn.handoff"}))

    def close(self) -> None:
        self._stop.set()
        self._ready_event.set()
        try:
            self.ws.send(json.dumps({"type": "session.end"}))
        except Exception:
            pass
        try:
            self.ws.close()
        except Exception:
            pass
        if self._reader.is_alive():
            self._reader.join(timeout=1.5)


def open_amphion_ws(ws_urls: tuple[str, ...], *, timeout: float = 60.0) -> websocket.WebSocket:
    last_error: Exception | None = None
    for url in ws_urls:
        try:
            return websocket.create_connection(url, timeout=timeout)
        except Exception as exc:
            last_error = exc
    joined = ", ".join(ws_urls)
    raise H3Error(f"Could not connect to AmphionLive WebSocket ({joined}): {last_error}")


def wait_session_ready(ws: websocket.WebSocket, *, label: str, timeout: float = 90.0) -> dict[str, Any]:
    orig_timeout = ws.gettimeout() if hasattr(ws, "gettimeout") else None
    deadline = time.monotonic() + max(5.0, float(timeout))
    can_timeout = hasattr(ws, "settimeout")
    try:
        while True:
            check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise H3Error(f"Timed out waiting for session.ready from AmphionLive ({label}).")
            if can_timeout:
                try:
                    ws.settimeout(min(1.5, max(0.2, remaining)))
                except Exception:
                    pass
            try:
                raw = ws.recv()
            except (websocket.WebSocketTimeoutException, TimeoutError):
                continue
            if not raw:
                raise H3Error(f"AmphionLive WebSocket closed before session.ready ({label}).")
            if isinstance(raw, (bytes, bytearray)):
                continue
            event = json.loads(raw)
            etype = str(event.get("type") or "")
            if etype == "error":
                msg = str(event.get("message") or event.get("error") or event)
                raise H3Error(f"AmphionLive session error ({label}): {msg}")
            if etype == "session.ready":
                return event
    finally:
        if can_timeout and orig_timeout is not None:
            try:
                ws.settimeout(orig_timeout)
            except Exception:
                pass


def _default_step_pace_s(*, realtime: bool = True) -> float:
    raw = os.getenv("H3_PODCAST_AMPHION_STEP_PACE_S", "").strip()
    if raw:
        try:
            return max(0.0, min(0.5, float(raw)))
        except ValueError:
            pass
    if realtime:
        return FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
    # Offline single-chapter renders target ~1.65x real-time and scale smoothly down to 1x per chapter
    # at 3-4x parallel concurrency (still 3-4x aggregate episode speed without tripping pause_backlog=3).
    return 0.080


def _active_pair_count() -> int:
    with _ACTIVE_PAIRS_LOCK:
        return max(1, _ACTIVE_PAIRS_COUNT)


def _handoff_gap_ticks(backchannel_level: str | None) -> int:
    lvl = str(backchannel_level or "mid").strip().lower()
    if lvl == "high":
        return 1
    if lvl == "low":
        return 3
    return 2


class AmphionDuplexPair:
    """Paired cross-wired AmphionLive WebSocket sessions exposing the same `DuplexTick` API as `HaruDuplexPair`."""

    # Exact 24 kHz -> 16 kHz sample schedule across 3 ticks: 2133 + 2133 + 2134 = 6400 = 5 × 80 ms frames (zero drift).
    _TICK_SAMPLES_16K = (2133, 2133, 2134)

    def __init__(
        self,
        stream_a: AmphionSessionStream,
        stream_b: AmphionSessionStream,
        *,
        label_prefix: str = "host",
        step_pace_s: float | None = None,
        pace_realtime: bool = False,
        h3_serve_managed: bool = False,
        name_a: str = "Host A",
        name_b: str = "Host B",
        backchannel_a: str = "mid",
        backchannel_b: str = "mid",
        initial_speaker: str = "host_a",
    ) -> None:
        global _ACTIVE_PAIRS_COUNT
        self._stream_a: AmphionSessionStream | None = stream_a
        self._stream_b: AmphionSessionStream | None = stream_b
        self._label_prefix = label_prefix
        self._pace_realtime = bool(pace_realtime)
        self._explicit_pace = step_pace_s is not None or bool(os.getenv("H3_PODCAST_AMPHION_STEP_PACE_S", "").strip())
        self._step_pace_s = (
            _default_step_pace_s(realtime=self._pace_realtime)
            if step_pace_s is None
            else max(0.0, float(step_pace_s))
        )
        self._h3_serve_managed = bool(h3_serve_managed)
        self._offline_h3_serve = bool(
            self._h3_serve_managed
            and not self._pace_realtime
            and (not self._explicit_pace or self._step_pace_s <= 0.0)
        )
        self._name_a = str(name_a or "Host A").strip() or "Host A"
        self._name_b = str(name_b or "Host B").strip() or "Host B"
        self._gap_ticks_a = _handoff_gap_ticks(backchannel_a)
        self._gap_ticks_b = _handoff_gap_ticks(backchannel_b)
        self._relayed_turn_a = 0
        self._relayed_turn_b = 0
        self._active_speaker: str = "host_b" if initial_speaker == "host_b" else "host_a"
        self._post_turn_quiet_ticks = 0
        self._handoff_sent_key: tuple[str, int] | None = None
        self._deferred_inject: tuple[str, str] | None = None
        self._tick_idx = 0
        self._next_step_wall = time.monotonic()
        self._counted = True
        with _ACTIVE_PAIRS_LOCK:
            _ACTIVE_PAIRS_COUNT += 1

    def _adaptive_step_delay_s(self, *, active_pairs: int | None = None) -> float:
        """Compute per-tick pacing in offline fast mode without starving Dots.TTS under parallel load."""
        # Local h3-serve duplex coordinates turns via explicit JSON handoffs & event-driven waits,
        # so offline rendering never needs artificial wall-clock sleep pacing.
        if self._offline_h3_serve:
            return 0.0
        if self._step_pace_s <= 0.0:
            return 0.0
        if self._pace_realtime or self._explicit_pace:
            return self._step_pace_s
        assert self._stream_a is not None and self._stream_b is not None
        rt_period = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
        pairs = _active_pair_count() if active_pairs is None else max(1, int(active_pairs))
        # Scale base pace by concurrent pairs so 4x parallel chapters (8 sessions) don't slam Talker.
        if pairs >= 3:
            floor = rt_period
        elif pairs == 2:
            floor = 0.105
        else:
            floor = self._step_pace_s
        bl_a, fms_a = self._stream_a.stats_snapshot()
        bl_b, fms_b = self._stream_b.stats_snapshot()
        backlog = max(bl_a, bl_b)
        frame_ms = max(fms_a, fms_b)
        if frame_ms > 0.0:
            base = max(floor, min(rt_period, (frame_ms / 1000.0) * 2.1))
        else:
            base = floor
        if backlog >= 2:
            base = min(0.25, base + 0.025 * float(backlog - 1))
        return base

    @classmethod
    def open(
        cls,
        config: Any,
        *,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        ref_a_b64: str,
        ref_b_b64: str,
        guidance_scale: float,
        speak_first_a: bool,
        temperature: float = 0.7,
        top_k: int = 25,
        top_p: float = 1.0,
        seed_a: int | None = None,
        seed_b: int | None = None,
        eop_bias_a: float | None = None,
        eop_bias_b: float | None = None,
        timeout: float = 120.0,
        label_prefix: str = "host",
        serialize_prefill: bool = True,
        step_pace_s: float | None = None,
        pace_realtime: bool = False,
        kickoff_text_override: str = "",
    ) -> tuple["AmphionDuplexPair", Any]:
        from .haru_serving import DuplexTick  # shared tick dataclass

        del top_k, top_p, seed_a, seed_b  # AmphionLive Thinker decoding is controlled via `decode` overrides

        ws_urls = amphion_ws_urls(getattr(config, "endpoint_url", ""), getattr(config, "port", AMPHION_DEFAULT_PORT))
        temp_delta = float(temperature) - 0.80

        def _open_and_prefill() -> tuple["AmphionDuplexPair", DuplexTick]:
            ws_a = open_amphion_ws(ws_urls, timeout=timeout)
            try:
                ws_b = open_amphion_ws(ws_urls, timeout=timeout)
            except Exception:
                ws_a.close()
                raise

            instr_a, lang_a = compile_amphion_instructions(card_a, speak_first=speak_first_a)
            instr_b, lang_b = compile_amphion_instructions(card_b, speak_first=not speak_first_a)
            voice_a = wav_b64_to_amphion_voice_sample(ref_a_b64)
            voice_b = wav_b64_to_amphion_voice_sample(ref_b_b64)

            start_a: dict[str, Any] = {
                "type": "session.start",
                "mode": "qa",
                "base_prompt": False,
                "instructions": instr_a,
                "prompt_language": lang_a,
                "greeting": False,
                "decode": amphion_decode_overrides(
                    guidance_scale=guidance_scale,
                    speak_first=speak_first_a,
                    eop_bias=eop_bias_a,
                    temperature_delta=temp_delta,
                    backchannel_level=str(card_a.get("backchannel_level") or "mid"),
                ),
            }
            if voice_a:
                start_a["voice_sample"] = voice_a

            start_b: dict[str, Any] = {
                "type": "session.start",
                "mode": "qa",
                "base_prompt": False,
                "instructions": instr_b,
                "prompt_language": lang_b,
                "greeting": False,
                "decode": amphion_decode_overrides(
                    guidance_scale=guidance_scale,
                    speak_first=not speak_first_a,
                    eop_bias=eop_bias_b,
                    temperature_delta=temp_delta,
                    backchannel_level=str(card_b.get("backchannel_level") or "mid"),
                ),
            }
            if voice_b:
                start_b["voice_sample"] = voice_b

            try:
                ws_a.send(json.dumps(start_a, ensure_ascii=False))
                ws_b.send(json.dumps(start_b, ensure_ascii=False))
                ready_a = wait_session_ready(ws_a, label=f"{label_prefix}_a", timeout=timeout)
                ready_b = wait_session_ready(ws_b, label=f"{label_prefix}_b", timeout=timeout)
            except Exception:
                for sock in (ws_a, ws_b):
                    try:
                        sock.close()
                    except Exception:
                        pass
                raise

            name_a = str(card_a.get("name") or "Host A").strip() or "Host A"
            name_b = str(card_b.get("name") or "Host B").strip() or "Host B"
            bc_a = str(card_a.get("backchannel_level") or "mid")
            bc_b = str(card_b.get("backchannel_level") or "mid")
            h3_serve_managed = (
                str(ready_a.get("engine") or "") == "h3_serve"
                and str(ready_b.get("engine") or "") == "h3_serve"
            )
            env_pace = bool(os.getenv("H3_PODCAST_AMPHION_STEP_PACE_S", "").strip())
            offline_h3_serve = bool(
                h3_serve_managed
                and not pace_realtime
                and (
                    (step_pace_s is None and not env_pace)
                    or (step_pace_s is not None and float(step_pace_s) <= 0.0)
                )
            )
            if h3_serve_managed:
                try:
                    ws_a.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "duplex_managed": True,
                                "offline": offline_h3_serve,
                                "speaker_name": name_a,
                                "partner_name": name_b,
                            },
                            ensure_ascii=False,
                        )
                    )
                    ws_b.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "duplex_managed": True,
                                "offline": offline_h3_serve,
                                "speaker_name": name_b,
                                "partner_name": name_a,
                            },
                            ensure_ascii=False,
                        )
                    )
                except Exception:
                    for sock in (ws_a, ws_b):
                        try:
                            sock.close()
                        except Exception:
                            pass
                    raise

            stream_a = AmphionSessionStream(
                ws_a,
                label=f"{label_prefix}_a",
                input_sr=int(ready_a.get("input_sample_rate") or AMPHION_INPUT_SR),
                output_sr=int(ready_a.get("output_sample_rate") or AMPHION_OUTPUT_SR),
            )
            stream_b = AmphionSessionStream(
                ws_b,
                label=f"{label_prefix}_b",
                input_sr=int(ready_b.get("input_sample_rate") or AMPHION_INPUT_SR),
                output_sr=int(ready_b.get("output_sample_rate") or AMPHION_OUTPUT_SR),
            )
            pair = cls(
                stream_a,
                stream_b,
                label_prefix=label_prefix,
                step_pace_s=step_pace_s,
                pace_realtime=pace_realtime,
                h3_serve_managed=h3_serve_managed,
                name_a=name_a,
                name_b=name_b,
                backchannel_a=bc_a,
                backchannel_b=bc_b,
                initial_speaker="host_a" if speak_first_a else "host_b",
            )
            return pair, stream_a, stream_b, h3_serve_managed, (lang_a if speak_first_a else lang_b)

        def _kickoff_and_frame0(
            pair: "AmphionDuplexPair",
            stream_a: AmphionSessionStream,
            stream_b: AmphionSessionStream,
            h3_serve_managed: bool,
            lead_lang_fallback: str,
        ) -> tuple["AmphionDuplexPair", DuplexTick]:
            try:
                # Kick off the lead host via `input.text` with `respond=True` so it opens on the first quiet frame.
                lead_stream = stream_a if speak_first_a else stream_b
                lead_card = card_a if speak_first_a else card_b
                lead_lang = str(lead_card.get("language") or lead_lang_fallback)
                kickoff_cue = str(kickoff_text_override or "").strip() or _kickoff_text(lead_card, lead_lang)
                lead_stream.send_text_input(kickoff_cue, role="user", respond=True)

                # Feed a brief 320 ms silence prime (2 Nemotron chunks) for legacy servers.
                # Local h3-serve duplex_managed discards incoming binary PCM, so skip resampling/sending.
                silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                if not h3_serve_managed:
                    stream_a.send_audio_24k(silence, 2560)
                    stream_b.send_audio_24k(silence, 2560)
                if pair._step_pace_s > 0 or h3_serve_managed:
                    wait_cap = (
                        min(60.0, max(5.0, float(timeout) * 0.5))
                        if pair._offline_h3_serve
                        else min(8.0 if h3_serve_managed else 4.0, max(0.8, float(timeout) * 0.12))
                    )
                    deadline = time.monotonic() + wait_cap
                    while time.monotonic() < deadline:
                        if h3_serve_managed:
                            pair._relay_prepared_replies()
                            if lead_stream.has_primed_audio_or_done(min_turn_seq=1):
                                break
                        elif lead_stream.has_activity():
                            break
                        check_cancelled()
                        stream_a.raise_if_error()
                        stream_b.raise_if_error()
                        lead_stream.wait_activity(0.06)
                        if not h3_serve_managed and not lead_stream.has_activity():
                            stream_a.send_audio_24k(silence, 1280)
                            stream_b.send_audio_24k(silence, 1280)

                pair._next_step_wall = time.monotonic()
                tick0 = pair.step(silence, silence, tick_label="frame 0")
                return pair, tick0
            except Exception:
                pair.close()
                raise

        if serialize_prefill:
            with _AMPHION_PREFILL_LOCK:
                check_cancelled()
                pair, stream_a, stream_b, h3_serve_managed, lead_lang_fb = _open_and_prefill()
                if not h3_serve_managed:
                    return _kickoff_and_frame0(pair, stream_a, stream_b, h3_serve_managed, lead_lang_fb)
            # For local h3-serve, release the handshake lock before Turn 1 synthesis so parallel
            # chapters can open concurrently and batch their Turn 1 S2-Pro requests together.
            return _kickoff_and_frame0(pair, stream_a, stream_b, h3_serve_managed, lead_lang_fb)
        pair, stream_a, stream_b, h3_serve_managed, lead_lang_fb = _open_and_prefill()
        return _kickoff_and_frame0(pair, stream_a, stream_b, h3_serve_managed, lead_lang_fb)

    def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
        """Inject a live text cue into Host A or Host B without closing the AmphionLive session."""
        if self._stream_a is None or self._stream_b is None:
            raise H3Error("AmphionLive duplex WebSocket pair is closed.")
        target = self._stream_a if role == "host_a" else self._stream_b
        other = self._stream_b if role == "host_a" else self._stream_a
        clean = str(text or "").strip()
        if not clean:
            return
        if not self._h3_serve_managed or not respond:
            target.send_text_input(clean, role="user", respond=respond)
            return
        # Under unified h3-serve duplex coordination, never force a second host to talk simultaneously
        # over a host who is currently mid-sentence.
        if not target.is_speaking() and not other.is_speaking():
            self._deferred_inject = None
            self._active_speaker = "host_a" if role == "host_a" else "host_b"
            self._post_turn_quiet_ticks = 0
            prev_seq = target.current_turn_seq()
            target.send_text_input(clean, role="user", respond=True)
            wait_s = 60.0 if self._offline_h3_serve else (0.25 if self._step_pace_s > 0 else 2.0)
            target.wait_primed_or_done(
                wait_s,
                min_turn_seq=prev_seq + 1,
                on_wait=self._relay_prepared_replies,
            )
            return
        if other.is_speaking() and not target.is_speaking():
            # Prefetch `target`'s beat-guided response right now while `other` finishes speaking!
            target.send_text_input(clean, role="user", respond=False, prefetch=True)
            self._deferred_inject = ("host_a" if role == "host_a" else "host_b", "")
            return
        # Same host is still speaking: hold cue until their current sentence finishes draining.
        self._deferred_inject = ("host_a" if role == "host_a" else "host_b", clean)

    def is_in_reply(self, role: str) -> bool:
        """True while Host A or Host B has an active Thinker/Talker reply in flight."""
        target = self._stream_a if role == "host_a" else self._stream_b
        return bool(target is not None and target.is_speaking())

    def _relay_prepared_replies(self) -> None:
        """Forward newly prepared Thinker replies immediately to the partner with `prefetch=True`."""
        if not self._h3_serve_managed or self._stream_a is None or self._stream_b is None:
            return
        pseq_a, ptxt_a = self._stream_a.latest_prepared_info()
        if pseq_a > self._relayed_turn_a and ptxt_a:
            self._relayed_turn_a = pseq_a
            self._stream_b.send_text_input(
                f"{self._name_a}: {ptxt_a}",
                role="user",
                respond=False,
                prefetch=True,
            )
        pseq_b, ptxt_b = self._stream_b.latest_prepared_info()
        if pseq_b > self._relayed_turn_b and ptxt_b:
            self._relayed_turn_b = pseq_b
            self._stream_a.send_text_input(
                f"{self._name_b}: {ptxt_b}",
                role="user",
                respond=False,
                prefetch=True,
            )

    def _coordinate_h3_serve_dialogue(self, msg_a: dict[str, Any], msg_b: dict[str, Any]) -> None:
        """Relay each host's spoken line to their co-host for background prefetch and trigger clean turn handoffs."""
        assert self._stream_a is not None and self._stream_b is not None
        self._relay_prepared_replies()
        a_voiced = not bool(msg_a.get("is_pad", True))
        b_voiced = not bool(msg_b.get("is_pad", True))

        # 1) As soon as Host A or Host B begins speaking a new turn, relay their full utterance text to
        #    their co-host with `prefetch=True` (fallback if `reply.prepared` was not emitted).
        if a_voiced:
            self._active_speaker = "host_a"
            self._post_turn_quiet_ticks = 0
            seq_a, turn_txt_a = self._stream_a.latest_turn_info()
            if seq_a > self._relayed_turn_a and turn_txt_a:
                self._relayed_turn_a = seq_a
                self._stream_b.send_text_input(
                    f"{self._name_a}: {turn_txt_a}",
                    role="user",
                    respond=False,
                    prefetch=True,
                )
        if b_voiced:
            self._active_speaker = "host_b"
            self._post_turn_quiet_ticks = 0
            seq_b, turn_txt_b = self._stream_b.latest_turn_info()
            if seq_b > self._relayed_turn_b and turn_txt_b:
                self._relayed_turn_b = seq_b
                self._stream_a.send_text_input(
                    f"{self._name_b}: {turn_txt_b}",
                    role="user",
                    respond=False,
                    prefetch=True,
                )

        # 2) Never trigger a handoff while either host still has audio playing or streaming.
        if a_voiced or b_voiced or self._stream_a.is_speaking() or self._stream_b.is_speaking():
            return

        self._post_turn_quiet_ticks += 1
        wait_budget = 60.0 if self._offline_h3_serve else (0.25 if self._step_pace_s > 0 else 2.5)

        # 3) Fire any beat/pivot cue that was deferred while a host was mid-sentence.
        if self._deferred_inject is not None:
            inj_role, inj_text = self._deferred_inject
            self._deferred_inject = None
            inj_stream = self._stream_a if inj_role == "host_a" else self._stream_b
            self._active_speaker = inj_role
            self._post_turn_quiet_ticks = 0
            prev_seq = inj_stream.current_turn_seq()
            if inj_text:
                inj_stream.send_text_input(inj_text, role="user", respond=True)
            else:
                inj_stream.send_turn_handoff()
            inj_stream.wait_primed_or_done(
                wait_budget,
                min_turn_seq=prev_seq + 1,
                on_wait=self._relay_prepared_replies,
            )
            return

        # 4) Natural conversational turn handoff from the host who just finished to their partner.
        next_role = "host_b" if self._active_speaker == "host_a" else "host_a"
        next_stream = self._stream_b if next_role == "host_b" else self._stream_a
        gap_ticks = self._gap_ticks_b if next_role == "host_b" else self._gap_ticks_a
        completed_seq = self._relayed_turn_a if self._active_speaker == "host_a" else self._relayed_turn_b
        handoff_key = (self._active_speaker, completed_seq)

        if self._post_turn_quiet_ticks >= gap_ticks and self._handoff_sent_key != handoff_key:
            self._handoff_sent_key = handoff_key
            self._active_speaker = next_role
            self._post_turn_quiet_ticks = 0
            prev_seq = next_stream.current_turn_seq()
            next_stream.send_turn_handoff()
            next_stream.wait_primed_or_done(
                wait_budget,
                min_turn_seq=prev_seq + 1,
                on_wait=self._relay_prepared_replies,
            )
        elif self._post_turn_quiet_ticks >= gap_ticks + 16:
            # Recovery nudge if a turn ever returned empty so conversation never stalls in dead air.
            self._post_turn_quiet_ticks = 0
            prev_seq = next_stream.current_turn_seq()
            next_stream.send_turn_handoff()
            next_stream.wait_primed_or_done(
                wait_budget,
                min_turn_seq=prev_seq + 1,
                on_wait=self._relay_prepared_replies,
            )

    def step(self, feed_a: np.ndarray, feed_b: np.ndarray, *, tick_label: str = "tick") -> Any:
        from .haru_serving import DuplexTick

        del tick_label
        if self._stream_a is None or self._stream_b is None:
            raise H3Error("AmphionLive duplex WebSocket pair is closed.")
        check_cancelled()
        n16 = self._TICK_SAMPLES_16K[self._tick_idx % 3]
        self._tick_idx += 1
        # Local h3-serve duplex_managed ignores incoming binary PCM; avoid wasted resampling/WS I/O.
        if not self._h3_serve_managed:
            self._stream_a.send_audio_24k(feed_a, n16)
            self._stream_b.send_audio_24k(feed_b, n16)

        delay_s = self._adaptive_step_delay_s()
        if delay_s > 0.0:
            now = time.monotonic()
            self._next_step_wall = max(now - delay_s, self._next_step_wall) + delay_s
            while True:
                check_cancelled()
                self._stream_a.raise_if_error()
                self._stream_b.raise_if_error()
                rem = self._next_step_wall - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(0.025, rem))
        elif self._offline_h3_serve:
            self._relay_prepared_replies()
            # Event-driven wait: block only while an active reply is still streaming audio for this tick,
            # preventing zero-pad silence holes without any artificial wall-clock sleep.
            for st in (self._stream_a, self._stream_b):
                if st.needs_wait_for_tick(FRAME_SAMPLES):
                    st.wait_ready_for_tick(
                        FRAME_SAMPLES,
                        timeout_s=60.0,
                        on_wait=self._relay_prepared_replies,
                    )

        out_a, txt_a, msg_a = self._stream_a.pop_tick(FRAME_SAMPLES)
        out_b, txt_b, msg_b = self._stream_b.pop_tick(FRAME_SAMPLES)
        if self._h3_serve_managed:
            self._coordinate_h3_serve_dialogue(msg_a, msg_b)
        return DuplexTick(frame_a=out_a, frame_b=out_b, text_a=txt_a, text_b=txt_b, msg_a=msg_a, msg_b=msg_b)

    def close(self) -> None:
        global _ACTIVE_PAIRS_COUNT
        if getattr(self, "_counted", False):
            self._counted = False
            with _ACTIVE_PAIRS_LOCK:
                _ACTIVE_PAIRS_COUNT = max(0, _ACTIVE_PAIRS_COUNT - 1)
        sa, sb = self._stream_a, self._stream_b
        self._stream_a = None
        self._stream_b = None
        for stream in (sa, sb):
            if stream is not None:
                stream.close()

    def __enter__(self) -> "AmphionDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class ManagedAmphionServer:
    """Manages local AmphionLive-1.0 on unified `h3-serve` or connects to a remote AmphionLive server."""

    def __init__(self, runtime: RuntimeConfig, config: Any) -> None:
        self.runtime = runtime
        self.config = config
        self.process: Any = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self.sleeping = False
        self._sleep_enabled = False
        self._h3_serve_url: str | None = None

    def running(self) -> bool:
        if self._h3_serve_url is not None:
            return not self.sleeping and self.healthy(timeout=1.0)
        return self.process is not None and self.process.poll() is None

    def healthy(self, timeout: float = 2.0) -> bool:
        if not self.config.endpoint_url:
            if not self._h3_serve_url:
                return False
            try:
                resp = requests.get(f"{self._h3_serve_url}/v1/models", timeout=timeout)
                if resp.status_code != 200:
                    return False
                data = resp.json()
                entries = data.get("data") if isinstance(data, dict) else None
                if not isinstance(entries, list):
                    return False
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    if item.get("kind") == "amphion_live" or item.get("id") == self.config.model_path:
                        state = str(item.get("state") or "").lower()
                        if state in {"sleeping", "unloaded"} or item.get("sleeping") is True:
                            return False
                        return True
                return False
            except Exception:
                return False
        http_base = amphion_http_base_url(self.config.endpoint_url, self.config.port)
        for path in ("/health", "/healthz", "/status"):
            try:
                resp = requests.get(f"{http_base}{path}", timeout=timeout)
                if resp.status_code == 200:
                    if path == "/status":
                        try:
                            data = resp.json()
                            if isinstance(data, dict) and data.get("ready") is False:
                                return False
                        except Exception:
                            pass
                    return True
            except requests.RequestException:
                continue
        return False

    def last_log_line(self) -> str:
        return ""

    def log_tail(self, lines: int = 25) -> str:
        del lines
        return "(managed by unified h3-serve)"

    def startup_error_excerpt(self, lines: int = 60) -> str:
        return self.log_tail(lines)

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        *,
        hf_token: str | None = None,
        report: Callable[[str], None] = lambda _m: None,
        evict_others: bool = True,
    ) -> None:
        """Ensure AmphionLive is warm in unified `h3-serve` (or reachable remotely)."""
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.sleeping:
            if self._h3_serve_url is not None or self.config.endpoint_url:
                if self.wake(report=report):
                    return
                if self.config.endpoint_url:
                    raise H3Error(f"Could not wake remote AmphionLive server at {self.config.endpoint_url}.")
                self.stop()
            else:
                self.sleeping = False

        if self.healthy():
            self.sleeping = False
            return

        if self.config.endpoint_url:
            raise H3Error(
                f"Remote AmphionLive server is not reachable at {self.config.endpoint_url}. "
                "Start the AmphionLive server (or clear Endpoint URL to run managed local AmphionLive on h3-serve) and retry."
            )

        with self._lock:
            if self.healthy():
                return

            from h3_app.serve.client import shared_h3_serve

            ckpt_dir = ensure_amphion_checkpoint_local(
                self.config.model_path,
                self.runtime.comfy_dir / "models",
                token=hf_token,
                log=report,
            )
            enc_dir = ensure_amphion_encoder_local(
                self.runtime.comfy_dir / "models",
                token=hf_token,
                log=report,
            )
            max_sessions = max(4, int(os.getenv("H3_PODCAST_AMPHION_MAX_SESSIONS", "8") or "8"))
            est_mib = estimated_amphion_vram_gib(
                self.config.model_path,
                max_slots=self.config.max_model_len,
                max_sessions=max_sessions,
            ) * 1024.0
            mgr = shared_h3_serve(self.runtime)
            report(f"Loading {self.config.model_path} into unified h3-serve…")
            mgr.ensure_model_ready(
                model_id=self.config.model_path,
                kind="amphion_live",
                model_path=ckpt_dir,
                estimated_footprint_mib=est_mib,
                options={
                    "max_sessions": max_sessions,
                    "encoder_path": str(enc_dir),
                },
                free_gpu=(free_gpu if evict_others else None),
                progress=report,
                require_triton=False,
            )
            # Ensure co-resident S2-Pro TTS is warm in h3-serve for voice-cloned 48 kHz audio output.
            try:
                from h3_app.audio.serving import s2pro as s2pro_serving

                report("Loading co-resident S2-Pro TTS in unified h3-serve for AmphionLive voice output…")
                s2pro_serving.shared_s2pro_server(self.runtime).ensure_ready(
                    free_gpu, progress=report, hf_token=hf_token, evict=False
                )
            except Exception as exc:
                print(f"[podcast:amphion] Co-resident S2-Pro warm-up skipped: {exc}", flush=True)
            self._h3_serve_url = mgr.base_url
            _set_active_amphion_h3_serve_url(mgr.base_url)
            self.sleeping = False
            self._sleep_enabled = getattr(self.config, "sleep_mode", "auto") == "auto"
            gpu_runtime.persist_caches()

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        """Offload AmphionLive weights to pinned host RAM via `h3-serve` `/sleep` (<0.5s wake)."""
        from . import haru_serving

        with self._lock:
            if self.sleeping:
                return True
            if self._h3_serve_url is not None and not self.config.endpoint_url:
                from h3_app.serve.client import shared_h3_serve

                mgr = shared_h3_serve(self.runtime)
                if getattr(self.config, "sleep_mode", "auto") == "auto" and self._sleep_enabled:
                    if not mgr.sleep_model(self.config.model_path):
                        return False
                    self.sleeping = True
                    haru_serving._invalidate_health_cache(self._h3_serve_url)
                    report("AmphionLive weights offloaded to pinned host RAM (h3-serve <0.5s wake)")
                    return True
                self.stop()
                report("Unloaded AmphionLive from h3-serve and freed VRAM (weights stay cached on disk)")
                return True
            if self.config.endpoint_url and getattr(self.config, "sleep_mode", "auto") != "off":
                try:
                    base = amphion_http_base_url(self.config.endpoint_url, self.config.port)
                    resp = requests.post(
                        f"{base}/sleep",
                        json={"model": self.config.model_path, "level": 1},
                        timeout=180.0,
                    )
                    if resp.ok:
                        self.sleeping = True
                        haru_serving._invalidate_health_cache(base)
                        report("Remote AmphionLive server offloaded to host RAM (sleep mode)")
                        return True
                except requests.RequestException:
                    pass
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        from . import haru_serving

        with self._lock:
            if self._h3_serve_url is not None:
                from h3_app.serve.client import shared_h3_serve

                if not shared_h3_serve(self.runtime).wake_model(self.config.model_path):
                    return False
                self.sleeping = False
                haru_serving._invalidate_health_cache(self._h3_serve_url)
                report("Woke AmphionLive from pinned host RAM in h3-serve")
                return True
            if self.config.endpoint_url:
                try:
                    base = amphion_http_base_url(self.config.endpoint_url, self.config.port)
                    resp = requests.post(
                        f"{base}/wake_up",
                        json={"model": self.config.model_path},
                        timeout=180.0,
                    )
                    if resp.ok:
                        self.sleeping = False
                        haru_serving._invalidate_health_cache(base)
                        report("Woke remote AmphionLive server from host RAM")
                        return True
                except requests.RequestException:
                    pass
            return False

    def stop(self) -> None:
        from . import haru_serving

        with self._lock:
            if self._h3_serve_url is not None:
                old_url = self._h3_serve_url
                self._h3_serve_url = None
                if _ACTIVE_AMPHION_H3_SERVE_URL == old_url:
                    _set_active_amphion_h3_serve_url(None)
                self.sleeping = False
                self._sleep_enabled = False
                haru_serving._invalidate_health_cache(old_url)
                try:
                    from h3_app.serve.client import shared_h3_serve

                    shared_h3_serve(self.runtime).unload_model(self.config.model_path)
                except Exception:
                    pass
                return
            self.process = None
            self.sleeping = False
            self._sleep_enabled = False
            haru_serving._invalidate_health_cache(self.config.base_url)
