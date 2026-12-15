"""Managed Fish Audio Realtime1-Mini (`fish_realtime1_mini`) dual-host podcast serving.

Composes the open-weight Fish Audio Realtime1-Mini collection on the shared SGLang-Omni
environment:
  - Thinker (`fishaudio/realtime1-mini-thinker`, 35B-A3B speech-in -> text-out audio
    reasoning model over OpenAI-compatible `/v1/chat/completions` with `input_audio`)
  - ATD checkpoint (`fishaudio/realtime1-mini-atd`, supplies Thinker's causal audio
    encoder frontend and optional streaming turn detection)
  - S2-Pro (`fishaudio/s2-pro`, 4.5B Dual-AR streaming TTS over `/v1/audio/speech` with
    per-host zero-shot voice cloning and native `[tag]` delivery cues)

`FishRealtimeDuplexPair` implements the exact `DuplexTick` interface (`open`, `step`,
`inject_text`, `is_in_reply`, `close`) shared with `HaruDuplexPair` and
`AmphionDuplexPair`, so both Podcast Chapter Rendering and Live Studio work seamlessly
with isolated zero-bleed 24 kHz stems, live transcripts, timed beats, and virtual hosts.
"""

from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit
import wave

import numpy as np
import requests
from requests.adapters import HTTPAdapter
import yaml

from h3_app import audio_tools, gpu_runtime
from h3_app.audio import pcm
from h3_app.audio.serving import s2pro as s2pro_serving
from h3_app.config import RuntimeConfig
from h3_app.drama3.serving import environment as sglang_env
from h3_app.drama3.serving.server import ANSI, CUDA_CACHE_MAXSIZE_BYTES
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only
from h3_requirements import (
    FISH_REALTIME_ATD_HF_REPO,
    FISH_REALTIME_ATD_HF_REVISION,
    FISH_REALTIME_THINKER_HF_REPO,
    FISH_REALTIME_THINKER_HF_REVISION,
)

from .schema import (
    FISH_REALTIME_CONTEXT_RANGE,
    FISH_REALTIME_DEFAULT_CONTEXT,
    FISH_REALTIME_DEFAULT_MODEL,
    FISH_REALTIME_DEFAULT_PORT,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    SAMPLE_RATE_NATIVE,
    clamp,
    normalize_fish_context_tokens,
)
from .speakers import detect_language_code, rms

FISH_REALTIME_BACKEND = "fish_realtime1_mini"
FISH_THINKER_INPUT_SR = 16000
FISH_THINKER_MAX_AUDIO_S = 110.0  # safely under SGLang-Omni FishFrontend's 120 s utterance cap
FISH_THINKER_CONTEXT_RANGE = FISH_REALTIME_CONTEXT_RANGE
FISH_THINKER_DEFAULT_CONTEXT = FISH_REALTIME_DEFAULT_CONTEXT
FISH_REALTIME_STAGE_INIT_TIMEOUT_S = int(os.getenv("H3_PODCAST_FISH_STARTUP_TIMEOUT", "1200") or "1200")
FISH_COMPLETE_MARKER = ".h3-complete"
FISH_MAX_INSTRUCTIONS_CHARS = 10000
FISH_DEFAULT_MAX_HISTORY_TURNS = 12
FISH_DEFAULT_MAX_TOKENS = 384

_STARTUP_POLL_SECONDS = 1.0
_UNSPEAKABLE_TAGS = ("think", "tool", "function", "parameter")
_SPEAKER_PREFIX_RE = re.compile(r"^\s*(?:host\s*[ab]|speaker\s*\d+|assistant)\s*[:：]\s*", re.IGNORECASE)
_MD_DECORATION_RE = re.compile(r"[*_`#]+")

FISH_REALTIME_MODEL_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": FISH_REALTIME_THINKER_HF_REPO,
        "label": "Fish Audio Realtime1-Mini (Thinker 35B-A3B + S2-Pro + ATD · ~90 GiB BF16)",
    },
)

FISH_REALTIME_CONTEXT_OPTIONS: tuple[dict[str, Any], ...] = (
    {"tokens": 8192, "label": "8K (~5 min audio · compact)"},
    {"tokens": 16384, "label": "16K (~10 min audio · default)"},
    {"tokens": 32768, "label": "32K (~20 min audio · 96 GB / RTX PRO 6000 peak)"},
    {"tokens": 65536, "label": "64K (~40 min audio · H200 / B200 / B300)"},
    {"tokens": 131072, "label": "128K (~80 min audio · H200 / B200 / B300)"},
)

_COHOST_PREAMBLE: dict[str, str] = {
    "en": (
        "You are a human podcast co-host in a live studio conversation with your co-host. "
        "You hear your co-host's voice directly. Speak naturally in character in 1–3 crisp, lively "
        "spoken sentences per turn—no markdown, no bullet points, no speaker name prefixes, and no "
        "stage directions outside Fish Audio inline cues like [chuckle], [laughing], or [sigh] used sparingly."
    ),
    "zh": (
        "你是一位正在录音棚里与搭档对谈的播客主持人，你能直接听到搭档的声音。"
        "请保持自然口语对谈，每次回复控制在 1–3 句干脆生动的口语，不要输出 Markdown、编号、角色名前缀或舞台说明；"
        "需要时可极少量使用 Fish Audio 语气标签如 [chuckle]、[laughing]、[sigh]。"
    ),
    "ja": (
        "あなたはスタジオで相方と対談するポッドキャストの共同ホストで、相方の声を直接聞いています。"
        "1ターン1〜3文の自然な話し言葉でテンポよく応答してください。Markdownや話者名プレフィックスは書かないでください。"
    ),
    "ko": (
        "당신은 스튜디오에서 파트너와 대화를 나누는 팟캐스트 공동 호스트이며 상대의 목소리를 직접 듣고 있습니다. "
        "한 턴에 1–3문장의 자연스러운 구어체로 생동감 있게 말하고 마크다운이나 화자 이름 접두사는 쓰지 마세요."
    ),
}

_KICKOFF_CUES: dict[str, str] = {
    "en": "Start the podcast conversation right now in character as {name} speaking directly to {partner}.",
    "zh": "请现在以{name}的身份直接开口对{partner}开启播客对谈。",
    "ja": "{name}として今すぐ{partner}へ話しかけてポッドキャストを始めてください。",
    "ko": "지금 바로 {name} 역할로 {partner}에게 말을 걸며 팟캐스트 대화를 시작하세요.",
}


def fish_realtime_models_root(models_root: Path | None = None) -> Path:
    """Return persistent directory holding Fish Realtime1-Mini Thinker & ATD checkpoints."""
    configured = os.getenv("H3_PODCAST_FISH_MODELS", "").strip()
    if configured:
        return Path(configured)
    base = Path(models_root) if models_root is not None else Path("models")
    return base / "fish_realtime_serving"


def fish_gpu_peak_context_tokens(
    gpu_total_gib: float | None = None,
    *,
    gpu_count: int = 1,
    profile: str | None = None,
) -> int:
    """Return the highest safe local Fish Thinker context window for this GPU topology.

    Thinker's `qwen35moe` backbone uses 30 linear Gated DeltaNet layers and only 10
    full-attention GQA layers (~20 KiB KV/token), so 32K context uses only ~0.65 GiB
    of KV cache and fits comfortably alongside S2-Pro on a 96 GB RTX PRO 6000.
    """
    if int(gpu_count) >= 2:
        return FISH_THINKER_CONTEXT_RANGE[1]
    if gpu_total_gib is not None:
        if float(gpu_total_gib) >= 130.0:
            return FISH_THINKER_CONTEXT_RANGE[1]
        if float(gpu_total_gib) >= 90.0:
            return 32768
        return 16384
    prof = str(profile or gpu_profile() or "default").strip().lower()
    if prof in {"h200", "b200", "b300"}:
        return FISH_THINKER_CONTEXT_RANGE[1]
    if prof == "default":
        return 32768
    return 16384


def effective_fish_context_tokens(
    requested: int | None = None,
    *,
    gpu_total_gib: float | None = None,
    gpu_count: int = 1,
    remote: bool = False,
) -> int:
    """Resolve Thinker `context_length` clamped to `[4096, 131072]` and the local GPU peak."""
    env_raw = os.getenv("H3_PODCAST_FISH_CONTEXT_LEN", "").strip()
    val = normalize_fish_context_tokens(env_raw if env_raw else requested, default=FISH_THINKER_DEFAULT_CONTEXT)
    if remote:
        return val
    cap = fish_gpu_peak_context_tokens(gpu_total_gib, gpu_count=gpu_count)
    return max(FISH_THINKER_CONTEXT_RANGE[0], min(cap, val))


def estimated_fish_vram_gib(
    *,
    gpu_count: int = 1,
    context_tokens: int = FISH_THINKER_DEFAULT_CONTEXT,
) -> float:
    """Estimated GPU VRAM in GiB for Fish Realtime1-Mini Thinker (~68 GiB) + co-located S2-Pro (~18 GiB)."""
    base = 88.0 if int(gpu_count) <= 1 else 68.0
    # 10 full-attention GQA layers (~20 KiB/token -> ~0.65 GiB per 32K tokens).
    extra_ctx = max(0, int(context_tokens) - FISH_THINKER_DEFAULT_CONTEXT)
    base += (extra_ctx / 32768.0) * 1.0
    return round(base, 1)


def fish_http_base_url(endpoint_url: str, port: int = FISH_REALTIME_DEFAULT_PORT) -> str:
    """Normalize a configured Thinker HTTP(S)/WS(S) endpoint URL into an HTTP(S) base URL."""
    raw = str(endpoint_url or "").strip()
    if not raw:
        return f"http://127.0.0.1:{int(port)}"
    parsed = urlsplit(raw)
    scheme = "https" if parsed.scheme in {"https", "wss"} else "http"
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((scheme, parsed.netloc, path, "", "")).rstrip("/")


def _detect_gpu_topology() -> list[float]:
    """Return total VRAM (GiB) per visible CUDA GPU via `nvidia-smi`, or `[]` if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        totals = [round(float(line.strip()) / 1024.0, 1) for line in out.splitlines() if line.strip()]
        if totals:
            return totals
    except Exception:
        pass
    mem = gpu_runtime.gpu_memory()
    if mem is not None:
        return [round(mem[1] / 1024.0, 1)]
    return []


def select_fish_gpu_layout(gpu_vram_gib: list[float]) -> dict[str, Any]:
    """Select Option A (single GPU co-located) or Option B (2+ GPUs split) memory placement."""
    env_thinker_gpu = os.getenv("H3_PODCAST_FISH_THINKER_GPU", "").strip()
    env_tts_gpu = os.getenv("H3_PODCAST_FISH_TTS_GPU", "").strip()
    env_thinker_mem = os.getenv("H3_PODCAST_FISH_THINKER_MEM_FRACTION", "").strip()

    multi_gpu = len(gpu_vram_gib) >= 2
    thinker_gpu = int(env_thinker_gpu) if env_thinker_gpu.isdigit() else 0
    tts_gpu = int(env_tts_gpu) if env_tts_gpu.isdigit() else (1 if multi_gpu else 0)
    colocated = thinker_gpu == tts_gpu

    total_thinker_gib = (
        gpu_vram_gib[thinker_gpu]
        if 0 <= thinker_gpu < len(gpu_vram_gib)
        else (gpu_vram_gib[0] if gpu_vram_gib else 141.0)
    )
    if env_thinker_mem:
        try:
            thinker_mem_frac = round(max(0.30, min(0.94, float(env_thinker_mem))), 3)
        except ValueError:
            thinker_mem_frac = 0.55 if colocated else 0.88
    elif colocated:
        # Leave ~25–30 GiB on the shared GPU for co-located S2-Pro.
        thinker_mem_frac = round(max(0.45, min(0.75, 78.0 / max(80.0, total_thinker_gib))), 3)
    else:
        thinker_mem_frac = round(max(0.50, min(0.90, 78.0 / max(80.0, total_thinker_gib))), 3)

    return {
        "thinker_gpu": thinker_gpu,
        "tts_gpu": tts_gpu,
        "colocated": colocated,
        "thinker_mem_fraction": thinker_mem_frac,
    }


def _download_hf_repo(
    repo_id: str,
    revision: str | None,
    target: Path,
    *,
    size_gb: float,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> Path:
    from h3_models import hub_snapshot_bytes, ram_directory

    marker = target / FISH_COMPLETE_MARKER
    expected = revision or repo_id
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == expected:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == expected:
            return target
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        size = hub_snapshot_bytes(repo_id, revision, token) or int(size_gb * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            target.mkdir(parents=True, exist_ok=True)
            rev_label = f"@{revision[:12]}" if revision else ""
            log(f"[fish-realtime] Downloading {repo_id}{rev_label} (~{size_gb:.1f} GB, first use only).")
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "local_dir": str(target),
                "token": token or None,
            }
            if revision:
                kwargs["revision"] = revision
            snapshot_download(**kwargs)
            marker.write_text(expected, encoding="utf-8")
    return target


def ensure_fish_realtime_assets_local(
    model_path: str,
    models_root: Path,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> tuple[Path, Path]:
    """Ensure Realtime1-Mini Thinker and companion ATD checkpoints exist locally.

    Returns ``(thinker_dir, atd_dir)``. Both are required by SGLang-Omni's `FishFrontend`.
    """
    root = fish_realtime_models_root(models_root)
    raw = str(model_path or FISH_REALTIME_DEFAULT_MODEL).strip()
    local_candidate = Path(raw)
    if local_candidate.is_dir():
        thinker_dir = local_candidate.resolve()
    else:
        is_default = raw.lower() in {FISH_REALTIME_THINKER_HF_REPO.lower(), "realtime1-mini", "realtime1-mini-thinker"}
        repo_id = FISH_REALTIME_THINKER_HF_REPO if is_default else raw
        rev = FISH_REALTIME_THINKER_HF_REVISION if is_default else None
        folder = (
            f"{FISH_REALTIME_THINKER_HF_REPO.replace('/', '--')}--{FISH_REALTIME_THINKER_HF_REVISION[:12]}"
            if is_default
            else (re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "fish_thinker_custom")
        )
        thinker_dir = _download_hf_repo(
            repo_id,
            rev,
            root / folder,
            size_gb=72.0,
            token=token,
            log=log,
            ram=ram,
        )

    atd_override = os.getenv("H3_PODCAST_FISH_ATD_PATH", "").strip()
    if atd_override and Path(atd_override).is_dir():
        atd_dir = Path(atd_override).resolve()
    else:
        atd_dir = _download_hf_repo(
            FISH_REALTIME_ATD_HF_REPO,
            FISH_REALTIME_ATD_HF_REVISION,
            root / f"{FISH_REALTIME_ATD_HF_REPO.replace('/', '--')}--{FISH_REALTIME_ATD_HF_REVISION[:12]}",
            size_gb=9.8,
            token=token,
            log=log,
            ram=ram,
        )
    return thinker_dir, atd_dir


def write_fish_thinker_yaml(
    target_yaml: Path,
    *,
    thinker_dir: Path | str,
    atd_dir: Path | str,
    mem_fraction_static: float = 0.55,
    context_length: int = FISH_THINKER_DEFAULT_CONTEXT,
    max_running_requests: int = 4,
    enable_thinking: bool = False,
) -> Path:
    """Write an SGLang-Omni `FishThinkerPipelineConfig` YAML for local Thinker serving."""
    ctx = max(FISH_THINKER_CONTEXT_RANGE[0], min(FISH_THINKER_CONTEXT_RANGE[1], int(context_length)))
    max_reqs = max(1, min(8, int(max_running_requests)))
    payload = {
        "config_cls": "FishThinkerPipelineConfig",
        "model_path": str(Path(thinker_dir).resolve()),
        "stages": {
            "thinker": {
                "factory": {
                    "enable_thinking": bool(enable_thinking),
                    "atd_path": str(Path(atd_dir).resolve()),
                    "trust_checkpoint_code": True,
                },
                "engine": {
                    "mem_fraction_static": round(max(0.30, min(0.94, float(mem_fraction_static))), 3),
                    "context_length": ctx,
                    "max_total_tokens": ctx,
                    "max_running_requests": max_reqs,
                    "max_mamba_cache_size": max(4, max_reqs * 2),
                    "disable_radix_cache": True,
                    "cuda_graph_max_bs_decode": max_reqs,
                },
            }
        },
    }
    target_yaml = Path(target_yaml)
    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    target_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target_yaml


def fish_thinker_serve_command(
    sgl_omni_bin: str | Path,
    *,
    config_yaml: Path | str,
    port: int,
    model_name: str = FISH_REALTIME_THINKER_HF_REPO,
) -> list[str]:
    """Build the SGLang-Omni Fish Thinker `serve` command."""
    return [
        str(sgl_omni_bin),
        "serve",
        "--config",
        str(config_yaml),
        "--thinker.factory.trust_checkpoint_code",
        "true",
        "--model-name",
        str(model_name or FISH_REALTIME_THINKER_HF_REPO),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
    ]


def sanitize_fish_thinker_reply(raw_text: str) -> str:
    """Strip `<think>...</think>` blocks, reserved tokens, and stage markup from Thinker output."""
    text = str(raw_text or "")
    if not text.strip():
        return ""
    if "</think>" in text:
        text = text.rpartition("</think>")[2]
    elif "<think>" in text:
        # Unclosed reasoning trace cut off at max_tokens — never speak raw thought tokens.
        return ""
    lowered = text.lower()
    if "<|" in lowered or any(
        prefix + tag in lowered for prefix in ("<", "</") for tag in _UNSPEAKABLE_TAGS
    ):
        return ""
    text = _SPEAKER_PREFIX_RE.sub("", text)
    text = _MD_DECORATION_RE.sub("", text)
    return " ".join(text.split()).strip()


def compile_fish_realtime_instructions(card: dict[str, Any]) -> str:
    """Compile a Podcast Studio render card into a Fish Realtime1-Mini Thinker system prompt."""
    raw_instructions = str(
        card.get("instructions") or f"{card.get('persona', '')}\n{card.get('situation', '')}"
    ).strip()
    # FishFrontend refuses `<|` inside any chat message; scrub any accidental special markers.
    raw_instructions = raw_instructions.replace("<|", "").replace("|>", "")
    lang = str(card.get("language") or "").strip().lower()
    if not lang:
        lang = detect_language_code(raw_instructions)
    preamble = _COHOST_PREAMBLE.get(lang, _COHOST_PREAMBLE["en"])
    full = "\n\n".join(part for part in (preamble, raw_instructions) if part).strip()
    if len(full) > FISH_MAX_INSTRUCTIONS_CHARS:
        full = full[:FISH_MAX_INSTRUCTIONS_CHARS].rstrip()
    return full


def _kickoff_text(card: dict[str, Any], lang: str) -> str:
    name = str(card.get("name") or "Host A").strip()
    partner = str(card.get("partner") or card.get("partner_name") or "your co-host").strip()
    tpl = _KICKOFF_CUES.get(lang, _KICKOFF_CUES["en"])
    return tpl.format(name=name, partner=partner)


def pcm24k_to_wav16k_b64(samples_24k: np.ndarray, *, max_seconds: float = FISH_THINKER_MAX_AUDIO_S) -> str:
    """Resample 24 kHz mono float32 audio to 16 kHz mono PCM16 WAV base64 for Fish Thinker."""
    arr = np.asarray(samples_24k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return ""
    out_16k = pcm.resample_audio(arr, SAMPLE_RATE_NATIVE, FISH_THINKER_INPUT_SR)
    max_samples = int(round(max(1.0, float(max_seconds)) * FISH_THINKER_INPUT_SR))
    if out_16k.size > max_samples:
        out_16k = out_16k[-max_samples:]
    # Trim leading/trailing silence so Thinker's causal audio encoder stays concise.
    if out_16k.size > int(0.4 * FISH_THINKER_INPUT_SR):
        silent = pcm.silent_frames(out_16k, FISH_THINKER_INPUT_SR, below_peak_db=36.0)
        voiced = np.flatnonzero(~silent)
        if voiced.size > 0:
            flen = max(1, int(round(pcm.FRAME_SECONDS * FISH_THINKER_INPUT_SR)))
            start = max(0, (int(voiced[0]) - 2) * flen)
            end = min(out_16k.size, (int(voiced[-1]) + 3) * flen)
            if end - start >= int(0.16 * FISH_THINKER_INPUT_SR):
                out_16k = out_16k[start:end]
    pcm16 = np.rint(np.clip(out_16k, -1.0, 32767.0 / 32768.0) * 32768.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(FISH_THINKER_INPUT_SR)
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _stage_ref_wav_b64(ref_b64: str, target_dir: Path, prefix: str) -> Path | None:
    """Decode a base64 WAV/PCM reference into a content-hashed local WAV file for S2-Pro."""
    raw_b64 = str(ref_b64 or "").strip()
    if not raw_b64:
        return None
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(raw_b64)
    if not raw_bytes:
        return None
    digest = hashlib.sha256(raw_bytes).hexdigest()[:20]
    dest = Path(target_dir) / "references" / f"{prefix}_{digest}.wav"
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if raw_bytes[:4] == b"RIFF":
            dest.write_bytes(raw_bytes)
        else:
            even = len(raw_bytes) - (len(raw_bytes) % 2)
            samples = np.frombuffer(raw_bytes[:even], dtype="<i2").astype(np.float32) / 32768.0
            pcm.write_wav(samples, SAMPLE_RATE_NATIVE, dest)
    return dest


@dataclass
class _TurnOutput:
    role: str
    text: str
    audio_24k: np.ndarray
    audio_16k_wav_b64: str
    user_msg: dict[str, Any] | None = None
    used_cue_count: int = 0
    gen: int = 0


class _FishHostState:
    """Per-host Thinker history, voice reference, and pending director cues."""

    def __init__(
        self,
        *,
        role: str,
        name: str,
        partner_name: str,
        language: str,
        system_prompt: str,
        ref_path: Path | None,
        ref_transcript: str,
        backchannel_level: str,
        max_history_turns: int = FISH_DEFAULT_MAX_HISTORY_TURNS,
    ) -> None:
        self.role = role
        self.name = name
        self.partner_name = partner_name
        self.language = language
        self.system_prompt = system_prompt
        self.ref_path = ref_path
        self.ref_transcript = ref_transcript
        self.backchannel_level = backchannel_level
        self.history: deque[tuple[dict[str, Any], str]] = deque(maxlen=max(2, int(max_history_turns)))
        self.pending_cues: deque[str] = deque()

    def build_messages(
        self,
        *,
        partner_wav_b64: str = "",
        kickoff_text: str = "",
        cues: tuple[str, ...] = (),
        history_snapshot: list[tuple[dict[str, Any], str]] | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        history_items = self.history if history_snapshot is None else history_snapshot
        for user_msg, asst_reply in history_items:
            messages.append(user_msg)
            if asst_reply:
                messages.append({"role": "assistant", "content": asst_reply})

        cue_parts: list[str] = []
        if kickoff_text:
            cue_parts.append(kickoff_text)
        cue_parts.extend(cues)
        cue_text = " ".join(part.strip() for part in cue_parts if part.strip()).replace("<|", "").replace("|>", "")

        parts: list[dict[str, Any]] = []
        if partner_wav_b64:
            parts.append({"type": "input_audio", "input_audio": {"format": "wav", "data": partner_wav_b64}})
        if cue_text:
            if partner_wav_b64:
                parts.append({"type": "text", "text": f"[Director cue: {cue_text}]"})
            else:
                parts.append({"type": "text", "text": cue_text})
        if not parts:
            parts.append({"type": "text", "text": _kickoff_text({"name": self.name, "partner": self.partner_name}, self.language)})

        user_msg: dict[str, Any] = {"role": "user", "content": parts if partner_wav_b64 else parts[0]["text"]}
        messages.append(user_msg)
        return messages

    def record_turn(self, user_msg: dict[str, Any], reply_text: str) -> None:
        self.history.append((user_msg, reply_text))


class FishRealtimeDuplexPair:
    """Cross-wired Fish Realtime1-Mini Thinker + S2-Pro dual-host pair exposing `DuplexTick`."""

    def __init__(
        self,
        *,
        thinker_base_url: str,
        thinker_model: str,
        s2pro_server: s2pro_serving.S2ProServer,
        host_a: _FishHostState,
        host_b: _FishHostState,
        temperature: float = 0.65,
        tts_temperature: float = 0.8,
        tts_top_p: float = 0.8,
        tts_top_k: int = 30,
        pace_realtime: bool = False,
        temp_ref_dir: Path | None = None,
    ) -> None:
        self.thinker_base_url = thinker_base_url.rstrip("/")
        self.thinker_model = thinker_model or FISH_REALTIME_THINKER_HF_REPO
        self.s2pro = s2pro_server
        self._hosts: dict[str, _FishHostState] = {"host_a": host_a, "host_b": host_b}
        self.temperature = round(clamp(float(temperature), 0.1, 1.4), 2)
        self.tts_sampling: dict[str, Any] = {
            "temperature": round(clamp(float(tts_temperature), 0.3, 1.3), 2),
            "top_p": round(clamp(float(tts_top_p), 0.5, 1.0), 2),
            "top_k": s2pro_serving.clamp_s2pro_top_k(tts_top_k),
            "repetition_penalty": s2pro_serving.S2PRO_DEFAULT_REPETITION_PENALTY,
        }
        self._pace_realtime = bool(pace_realtime)
        self._temp_ref_dir = temp_ref_dir
        self._http = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self._http.mount("http://", adapter)
        self._http.mount("https://", adapter)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="fish-rt-turn")
        self._lock = threading.Lock()
        self._closed = False
        self._buffers: dict[str, deque[np.ndarray]] = {"host_a": deque(), "host_b": deque()}
        self._buffered_samples: dict[str, int] = {"host_a": 0, "host_b": 0}
        self._pending_text: dict[str, list[str]] = {"host_a": [], "host_b": []}
        self._active_role: str | None = None
        self._next_future: Future[_TurnOutput] | None = None
        self._next_role: str | None = None
        self._next_partner_wav_b64: str = ""
        self._prefetch_gen: int = 0
        self._gap_ticks_left = 0
        self._next_step_wall = time.monotonic()

    def _is_stale_prefetch(self, gen: int | None) -> bool:
        if gen is None:
            return False
        with self._lock:
            return self._closed or gen != self._prefetch_gen

    def _generate_turn(
        self,
        role: str,
        *,
        partner_wav_b64: str = "",
        kickoff_text: str = "",
        gen: int | None = None,
    ) -> _TurnOutput:
        host = self._hosts[role]
        with self._lock:
            if gen is not None and (self._closed or gen != self._prefetch_gen):
                return _TurnOutput(role=role, text="", audio_24k=np.zeros(0, dtype=np.float32), audio_16k_wav_b64="", gen=gen)
            cues = tuple(host.pending_cues)
            history_snapshot = list(host.history)
        messages = host.build_messages(
            partner_wav_b64=partner_wav_b64,
            kickoff_text=kickoff_text,
            cues=cues,
            history_snapshot=history_snapshot,
        )
        user_msg = messages[-1]

        resp = self._http.post(
            f"{self.thinker_base_url}/v1/chat/completions",
            json={
                "model": self.thinker_model,
                "messages": messages,
                "stream": False,
                "max_tokens": FISH_DEFAULT_MAX_TOKENS,
                "temperature": self.temperature,
            },
            timeout=120.0,
        )
        if not resp.ok:
            raise H3Error(f"Fish Realtime1-Mini Thinker failed (HTTP {resp.status_code}): {resp.text[:400]}")
        if self._is_stale_prefetch(gen):
            return _TurnOutput(role=role, text="", audio_24k=np.zeros(0, dtype=np.float32), audio_16k_wav_b64="", gen=int(gen or 0))
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        raw_content = str((choice.get("message") or {}).get("content") or "")
        spoken = sanitize_fish_thinker_reply(raw_content)
        if not spoken:
            # Retry once with a clean textual nudge if Thinker returned an empty/filtered turn.
            retry_msgs = [*messages[:-1], {"role": "user", "content": _kickoff_text({"name": host.name, "partner": host.partner_name}, host.language)}]
            resp2 = self._http.post(
                f"{self.thinker_base_url}/v1/chat/completions",
                json={
                    "model": self.thinker_model,
                    "messages": retry_msgs,
                    "stream": False,
                    "max_tokens": FISH_DEFAULT_MAX_TOKENS,
                    "temperature": min(1.0, self.temperature + 0.15),
                },
                timeout=120.0,
            )
            if resp2.ok:
                choice2 = (resp2.json().get("choices") or [{}])[0]
                spoken = sanitize_fish_thinker_reply(str((choice2.get("message") or {}).get("content") or ""))
        if not spoken or self._is_stale_prefetch(gen):
            return _TurnOutput(role=role, text="", audio_24k=np.zeros(0, dtype=np.float32), audio_16k_wav_b64="", gen=int(gen or 0))

        tts_payload = self.s2pro.payload(
            text=spoken,
            reference=host.ref_path,
            transcript=host.ref_transcript,
            max_new_tokens=min(s2pro_serving.S2PRO_MAX_NEW_TOKENS, max(256, int(len(spoken) * 6))),
            sampling=self.tts_sampling,
        )
        wav_bytes = self.s2pro.speech(tts_payload)
        if self._is_stale_prefetch(gen):
            return _TurnOutput(role=role, text="", audio_24k=np.zeros(0, dtype=np.float32), audio_16k_wav_b64="", gen=int(gen or 0))
        samples, rate = pcm.decode_wav(wav_bytes, keep_channels=False)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if int(rate) != SAMPLE_RATE_NATIVE and arr.size > 0:
            arr = pcm.resample_audio(arr, int(rate), SAMPLE_RATE_NATIVE)
        if arr.size > 0:
            arr = pcm.apply_edge_fade(arr, SAMPLE_RATE_NATIVE, seconds=0.008, head=True, tail=True)
        wav_16k_b64 = pcm24k_to_wav16k_b64(arr) if arr.size > 0 else ""
        return _TurnOutput(
            role=role,
            text=spoken,
            audio_24k=arr,
            audio_16k_wav_b64=wav_16k_b64,
            user_msg=user_msg,
            used_cue_count=len(cues),
            gen=int(gen or 0),
        )

    def _submit_prefetch_locked(self, role: str, partner_wav_b64: str) -> None:
        """Start or replace the background prefetch for `role` (caller holds `self._lock`)."""
        if self._closed:
            return
        if self._next_future is not None:
            self._next_future.cancel()
        self._prefetch_gen += 1
        gen = self._prefetch_gen
        self._next_role = role
        self._next_partner_wav_b64 = partner_wav_b64
        self._next_future = self._pool.submit(
            self._generate_turn,
            role,
            partner_wav_b64=partner_wav_b64,
            gen=gen,
        )

    def _enqueue_turn_output(self, out: _TurnOutput) -> None:
        other = "host_b" if out.role == "host_a" else "host_a"
        with self._lock:
            host = self._hosts[out.role]
            if out.user_msg is not None and out.text:
                host.record_turn(out.user_msg, out.text)
            for _ in range(min(out.used_cue_count, len(host.pending_cues))):
                host.pending_cues.popleft()
            if out.audio_24k.size > 0:
                self._buffers[out.role].append(out.audio_24k)
                self._buffered_samples[out.role] += int(out.audio_24k.size)
            if out.text:
                self._pending_text[out.role].append(out.text)
            self._active_role = out.role
            # Immediately prefetch the partner's reply in the background while `out.role` plays out.
            self._submit_prefetch_locked(other, out.audio_16k_wav_b64)

    def _gap_ticks_for(self, role: str) -> int:
        lvl = str(self._hosts[role].backchannel_level or "mid").strip().lower()
        if lvl == "high":
            return 1
        if lvl == "low":
            return 3
        return 2

    def _pop_frame(self, role: str, n_samples: int = FRAME_SAMPLES) -> tuple[np.ndarray, bool]:
        buf = self._buffers[role]
        if self._buffered_samples[role] <= 0 or not buf:
            return np.zeros(n_samples, dtype=np.float32), True
        need = n_samples
        parts: list[np.ndarray] = []
        while need > 0 and buf:
            head = buf[0]
            if head.size <= need:
                parts.append(buf.popleft())
                need -= int(head.size)
            else:
                parts.append(head[:need])
                buf[0] = head[need:]
                need = 0
        out = np.concatenate(parts) if len(parts) > 1 else parts[0]
        self._buffered_samples[role] = max(0, self._buffered_samples[role] - int(out.size))
        if out.size < n_samples:
            fade_n = min(int(out.size), max(1, int(round(0.006 * SAMPLE_RATE_NATIVE))))
            out = out.copy()
            out[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            out = np.pad(out, (0, n_samples - int(out.size)))
        return out.astype(np.float32, copy=False), False

    @classmethod
    def open(
        cls,
        config: Any,
        *,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        ref_a_b64: str,
        ref_b_b64: str,
        guidance_scale: float = 1.7,
        speak_first_a: bool = True,
        temperature: float = 0.7,
        top_k: int = 30,
        top_p: float = 0.85,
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
        s2pro_server: s2pro_serving.S2ProServer | None = None,
    ) -> tuple["FishRealtimeDuplexPair", Any]:
        del seed_a, seed_b, eop_bias_a, eop_bias_b, timeout, label_prefix, serialize_prefill, step_pace_s

        if s2pro_server is None:
            s2pro_server = _active_s2pro_server()
            if s2pro_server is None:
                raise H3Error("Fish Audio S2-Pro TTS server is not initialized for Fish Realtime1-Mini.")

        thinker_url = fish_http_base_url(
            getattr(config, "endpoint_url", ""),
            getattr(config, "port", FISH_REALTIME_DEFAULT_PORT),
        )
        thinker_model = str(getattr(config, "model_path", "") or FISH_REALTIME_THINKER_HF_REPO).strip()
        if Path(thinker_model).is_dir():
            thinker_model = FISH_REALTIME_THINKER_HF_REPO

        ref_root = s2pro_server.settings.media_dir
        temp_ref_dir: Path | None = None
        if not ref_root:
            temp_ref_dir = Path(tempfile.mkdtemp(prefix="fish-rt-refs-"))
            ref_root = temp_ref_dir
        ref_a = _stage_ref_wav_b64(ref_a_b64, ref_root, "host_a")
        ref_b = _stage_ref_wav_b64(ref_b_b64, ref_root, "host_b")

        lang_a = str(card_a.get("language") or "en").strip().lower()
        lang_b = str(card_b.get("language") or lang_a or "en").strip().lower()
        ctx_len = normalize_fish_context_tokens(getattr(config, "max_model_len", FISH_THINKER_DEFAULT_CONTEXT))
        history_turns = max(FISH_DEFAULT_MAX_HISTORY_TURNS, min(48, ctx_len // 1024))
        host_a = _FishHostState(
            role="host_a",
            name=str(card_a.get("name") or "Host A").strip(),
            partner_name=str(card_a.get("partner") or card_b.get("name") or "Host B").strip(),
            language=lang_a,
            system_prompt=compile_fish_realtime_instructions(card_a),
            ref_path=ref_a,
            ref_transcript=str(card_a.get("reference_transcript") or "").strip(),
            backchannel_level=str(card_a.get("backchannel_level") or "mid"),
            max_history_turns=history_turns,
        )
        host_b = _FishHostState(
            role="host_b",
            name=str(card_b.get("name") or "Host B").strip(),
            partner_name=str(card_b.get("partner") or card_a.get("name") or "Host A").strip(),
            language=lang_b,
            system_prompt=compile_fish_realtime_instructions(card_b),
            ref_path=ref_b,
            ref_transcript=str(card_b.get("reference_transcript") or "").strip(),
            backchannel_level=str(card_b.get("backchannel_level") or "mid"),
            max_history_turns=history_turns,
        )

        # Map guidance_scale gently to Thinker temperature (0.60-0.75) while keeping S2-Pro natural.
        g = clamp(float(guidance_scale), *GUIDANCE_RANGE)
        thinker_temp = round(clamp(0.65 - (g - 1.7) * 0.25 + (float(temperature) - 0.78) * 0.5, 0.4, 1.0), 2)
        pair = cls(
            thinker_base_url=thinker_url,
            thinker_model=thinker_model,
            s2pro_server=s2pro_server,
            host_a=host_a,
            host_b=host_b,
            temperature=thinker_temp,
            tts_temperature=0.8,
            tts_top_p=min(0.95, max(0.7, float(top_p))),
            tts_top_k=s2pro_serving.clamp_s2pro_top_k(top_k),
            pace_realtime=pace_realtime,
            temp_ref_dir=temp_ref_dir,
        )
        try:
            lead_role = "host_a" if speak_first_a else "host_b"
            lead_card = card_a if speak_first_a else card_b
            lead_lang = lang_a if speak_first_a else lang_b
            kickoff = str(kickoff_text_override or "").strip() or _kickoff_text(lead_card, lead_lang)
            first_out = pair._generate_turn(lead_role, kickoff_text=kickoff)
            pair._enqueue_turn_output(first_out)
            pair._next_step_wall = time.monotonic()
            silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            tick0 = pair.step(silence, silence, tick_label="frame 0")
            return pair, tick0
        except Exception:
            pair.close()
            raise

    def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
        """Queue a live beat or director cue for `role` on their next Thinker turn.

        If `role`'s upcoming turn is already prefetched in the background while their
        partner is speaking, invalidate that stale prefetch and regenerate it with the
        new cue so timed beats and live director nudges take effect immediately.
        """
        del respond
        clean = str(text or "").strip()
        if not clean:
            return
        key = "host_b" if role == "host_b" else "host_a"
        with self._lock:
            self._hosts[key].pending_cues.append(clean)
            if not self._closed and self._next_role == key and self._next_future is not None:
                self._submit_prefetch_locked(key, self._next_partner_wav_b64)

    def is_in_reply(self, role: str) -> bool:
        key = "host_b" if role == "host_b" else "host_a"
        with self._lock:
            return self._buffered_samples[key] > 0

    def step(self, feed_a: np.ndarray, feed_b: np.ndarray, *, tick_label: str = "tick") -> Any:
        from .haru_serving import DuplexTick

        del feed_a, feed_b, tick_label
        if self._closed:
            raise H3Error("Fish Realtime1-Mini duplex pair is closed.")
        check_cancelled()

        if self._pace_realtime:
            period = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
            now = time.monotonic()
            self._next_step_wall = max(now - period, self._next_step_wall) + period
            while True:
                check_cancelled()
                rem = self._next_step_wall - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(0.025, rem))

        # When both buffers are drained, wait for the latest prefetched host turn (after a brief natural gap).
        if self._buffered_samples["host_a"] == 0 and self._buffered_samples["host_b"] == 0:
            if self._gap_ticks_left > 0:
                self._gap_ticks_left -= 1
            else:
                while True:
                    with self._lock:
                        fut = self._next_future
                        expected_gen = self._prefetch_gen
                    if fut is None:
                        break
                    while not fut.done():
                        check_cancelled()
                        with self._lock:
                            if self._next_future is not fut:
                                break
                        time.sleep(0.02)
                    with self._lock:
                        if self._next_future is not fut:
                            continue
                        self._next_future = None
                    turn_out = fut.result()
                    if turn_out.gen != expected_gen:
                        continue
                    if turn_out.audio_24k.size > 0 or turn_out.text:
                        self._enqueue_turn_output(turn_out)
                        self._gap_ticks_left = self._gap_ticks_for(turn_out.role)
                    break

        frame_a, pad_a = self._pop_frame("host_a", FRAME_SAMPLES)
        frame_b, pad_b = self._pop_frame("host_b", FRAME_SAMPLES)
        txt_a = " ".join(self._pending_text["host_a"]).strip()
        txt_b = " ".join(self._pending_text["host_b"]).strip()
        self._pending_text["host_a"].clear()
        self._pending_text["host_b"].clear()

        msg_a = {"is_pad": pad_a, "speaking": not pad_a, "buffered_samples": self._buffered_samples["host_a"]}
        msg_b = {"is_pad": pad_b, "speaking": not pad_b, "buffered_samples": self._buffered_samples["host_b"]}
        return DuplexTick(frame_a=frame_a, frame_b=frame_b, text_a=txt_a, text_b=txt_b, msg_a=msg_a, msg_b=msg_b)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._prefetch_gen += 1
            if self._next_future is not None:
                self._next_future.cancel()
                self._next_future = None
        self._pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._http.close()
        except Exception:
            pass
        if self._temp_ref_dir is not None:
            shutil.rmtree(self._temp_ref_dir, ignore_errors=True)
            self._temp_ref_dir = None

    def __enter__(self) -> "FishRealtimeDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


_ACTIVE_S2PRO_LOCK = threading.Lock()
_ACTIVE_S2PRO: s2pro_serving.S2ProServer | None = None


def _active_s2pro_server() -> s2pro_serving.S2ProServer | None:
    with _ACTIVE_S2PRO_LOCK:
        return _ACTIVE_S2PRO


def _set_active_s2pro_server(server: s2pro_serving.S2ProServer | None) -> None:
    global _ACTIVE_S2PRO
    with _ACTIVE_S2PRO_LOCK:
        _ACTIVE_S2PRO = server


def _wait_process_group_gone(pgid: int, *, grace_s: float = 10.0, kill_wait_s: float = 5.0) -> None:
    if os.name != "posix" or pgid <= 0:
        return
    deadline = time.monotonic() + max(0.0, float(grace_s))
    while True:
        try:
            os.killpg(pgid, 0)
        except OSError:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.15)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        return
    kill_deadline = time.monotonic() + max(0.0, float(kill_wait_s))
    while time.monotonic() < kill_deadline:
        try:
            os.killpg(pgid, 0)
        except OSError:
            return
        time.sleep(0.15)


def _wait_local_port_closed(port: int, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.15):
                pass
        except OSError:
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.15)


class ManagedFishRealtimeServer:
    """Manages local Fish Realtime1-Mini Thinker + S2-Pro on SGLang-Omni (or connects remotely)."""

    def __init__(self, runtime: RuntimeConfig, config: Any) -> None:
        self.runtime = runtime
        self.config = config
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self.sleeping = False
        self._sleep_enabled = False
        self.s2pro_server: s2pro_serving.S2ProServer | None = None

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _thinker_healthy(self, timeout: float = 2.0) -> bool:
        base = fish_http_base_url(self.config.endpoint_url, self.config.port)
        for path in ("/v1/models", "/health"):
            try:
                if requests.get(f"{base}{path}", timeout=timeout).ok:
                    return True
            except requests.RequestException:
                continue
        return False

    def healthy(self, timeout: float = 2.0) -> bool:
        if not self._thinker_healthy(timeout=timeout):
            return False
        if self.s2pro_server is not None:
            return self.s2pro_server.healthy(timeout=timeout)
        return True

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = ANSI.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

    def last_log_line(self) -> str:
        tail = self.log_tail(1)
        return "" if tail in {"(empty log)", "(no log)"} else tail[-180:]

    def startup_error_excerpt(self, lines: int = 60) -> str:
        return self.log_tail(lines)

    def _thinker_env(self, venv: Path, *, gpu_id: int, context_tokens: int) -> dict[str, str]:
        env = sglang_env.install_env(venv)
        cache_dir = (self.runtime.comfy_dir.parent / "fish-realtime-serving" / "cache").resolve()
        profile = gpu_profile()
        if profile != "default":
            cache_dir = cache_dir / profile
        for sub in ("torchinductor", "triton", "cuda", "flashinfer", "xdg"):
            (cache_dir / sub).mkdir(parents=True, exist_ok=True)
        compat_dir = str(s2pro_serving.S2PRO_COMPAT_DIR)
        existing_pp = env.get("PYTHONPATH", "").strip()
        env.update(
            HF_HUB_OFFLINE="1",
            H3_S2PRO_SM_COMPAT="1",
            H3_FISH_THINKER_MAX_CONTEXT=str(int(context_tokens)),
            PYTHONPATH=f"{compat_dir}{os.pathsep}{existing_pp}" if existing_pp else compat_dir,
            CUDA_VISIBLE_DEVICES=str(int(gpu_id)),
            TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "torchinductor"),
            TRITON_CACHE_DIR=str(cache_dir / "triton"),
            CUDA_CACHE_PATH=str(cache_dir / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            FLASHINFER_WORKSPACE_BASE=str(cache_dir / "flashinfer"),
            XDG_CACHE_HOME=str(cache_dir / "xdg"),
        )
        return env

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        *,
        hf_token: str | None = None,
        report: Callable[[str], None] = lambda _m: None,
        evict_others: bool = True,
    ) -> None:
        """Ensure Fish Realtime1-Mini Thinker and S2-Pro TTS are warm and reachable."""
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        with self._lock:
            gpus = _detect_gpu_topology()
            layout = select_fish_gpu_layout(gpus)
            if self.s2pro_server is None:
                s2_cfg = s2pro_serving.S2ProSettings.from_environment(
                    self.runtime,
                    colocated=bool(layout["colocated"] and not self.config.endpoint_url),
                    cuda_device=(layout["tts_gpu"] if not self.config.endpoint_url and len(gpus) >= 2 else None),
                )
                self.s2pro_server = s2pro_serving.shared_s2pro_server(self.runtime, s2_cfg)
                _set_active_s2pro_server(self.s2pro_server)

            if self.config.endpoint_url:
                if not self._thinker_healthy():
                    raise H3Error(
                        f"Remote Fish Realtime1-Mini Thinker is not reachable at {self.config.endpoint_url}. "
                        "Start the Thinker server (or clear Endpoint URL to run managed local Fish Realtime1-Mini on Linux) and retry."
                    )
                self.s2pro_server.ensure_ready(free_gpu, progress=report, hf_token=hf_token, evict=evict_others)
                self.sleeping = False
                return

            if self.running() and self.healthy():
                self.sleeping = False
                return

            if os.name != "posix":
                raise H3Error(
                    f"Managed local fish_realtime1_mini requires Linux; configure a remote Thinker URL "
                    f"(e.g. http://host:{FISH_REALTIME_DEFAULT_PORT}) to render from this host."
                )

            if evict_others:
                report("Freeing VRAM from ComfyUI, Voice Design, Drama 3, and Breeze-TTS-2 before loading Fish Realtime1-Mini")
                free_gpu()
                audio_tools.stop()
                from h3_app.audio.serving import omni_client as breeze_omni
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()
                breeze_omni.release_breeze_for_job("podcast_haru")

            report("Preparing shared SGLang-Omni environment for Fish Realtime1-Mini")
            venv = sglang_env.default_venv(self.runtime.script_dir)
            sglang_env.prepare(venv)

            thinker_dir, atd_dir = ensure_fish_realtime_assets_local(
                self.config.model_path,
                self.runtime.comfy_dir / "models",
                token=hf_token,
                log=report,
            )

            logs_dir = (self.runtime.output_dir / "podcast_serving").resolve()
            logs_dir.mkdir(parents=True, exist_ok=True)
            enable_thinking = os.getenv("H3_PODCAST_FISH_ENABLE_THINKING", "").strip().lower() in {"1", "true", "yes"}
            ctx_tokens = effective_fish_context_tokens(
                getattr(self.config, "max_model_len", FISH_THINKER_DEFAULT_CONTEXT),
                gpu_total_gib=(gpus[layout["thinker_gpu"]] if 0 <= layout["thinker_gpu"] < len(gpus) else (gpus[0] if gpus else None)),
                gpu_count=max(1, len(gpus)),
                remote=False,
            )
            max_reqs = max(2, min(8, int(os.getenv("H3_PODCAST_FISH_MAX_REQS", "4") or "4")))
            thinker_yaml = write_fish_thinker_yaml(
                logs_dir / f"fish-thinker-{self.config.port}.yaml",
                thinker_dir=thinker_dir,
                atd_dir=atd_dir,
                mem_fraction_static=layout["thinker_mem_fraction"],
                context_length=ctx_tokens,
                max_running_requests=max_reqs,
                enable_thinking=enable_thinking,
            )

            if not self.running() or not self._thinker_healthy():
                if self.process is not None:
                    self._stop_thinker()
                self.log_path = logs_dir / f"fish-thinker-{time.strftime('%Y%m%d-%H%M%S')}.log"
                self._log = self.log_path.open("ab", buffering=0)
                cmd = fish_thinker_serve_command(
                    sglang_env.executable(venv, "sgl-omni"),
                    config_yaml=thinker_yaml,
                    port=self.config.port,
                    model_name=FISH_REALTIME_THINKER_HF_REPO,
                )
                env = self._thinker_env(venv, gpu_id=layout["thinker_gpu"], context_tokens=ctx_tokens)
                print(f"[podcast:fish-rt] Launching Thinker: {' '.join(cmd)}", flush=True)
                report(f"Starting Fish Realtime1-Mini Thinker on port {self.config.port}…")
                self.process = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                started = time.monotonic()
                deadline = started + max(180.0, float(FISH_REALTIME_STAGE_INIT_TIMEOUT_S))
                while time.monotonic() < deadline:
                    check_cancelled()
                    if self.process.poll() is not None:
                        raise H3Error(
                            f"Fish Realtime1-Mini Thinker exited early (code {self.process.returncode}).\n"
                            f"Log ({self.log_path}):\n{self.startup_error_excerpt(60)}"
                        )
                    if self._thinker_healthy(timeout=1.5):
                        elapsed = time.monotonic() - started
                        report(f"Fish Realtime1-Mini Thinker ready after {elapsed:.0f}s")
                        break
                    elapsed = time.monotonic() - started
                    latest = self.last_log_line()
                    report(
                        f"Starting Fish Realtime1-Mini Thinker ({elapsed:.0f}s): {latest}"
                        if latest
                        else f"Starting Fish Realtime1-Mini Thinker ({elapsed:.0f}s)…"
                    )
                    time.sleep(_STARTUP_POLL_SECONDS)
                else:
                    self._stop_thinker()
                    raise H3Error(f"Timed out waiting for Fish Realtime1-Mini Thinker.\n{self.log_tail(30)}")

            # Now start/reuse S2-Pro TTS (evict=False so Thinker stays resident).
            report("Starting Fish Audio S2-Pro TTS for Fish Realtime1-Mini…")
            self.s2pro_server.ensure_ready(free_gpu, progress=report, hf_token=hf_token, evict=False)
            self.sleeping = False
            gpu_runtime.persist_caches()

    def _stop_thinker(self) -> None:
        proc = self.process
        self.process = None
        if proc is not None:
            pgid = proc.pid if (os.name == "posix" and isinstance(proc.pid, int) and proc.pid > 0) else None
            if proc.poll() is None:
                try:
                    if pgid is not None:
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            if pgid is not None:
                _wait_process_group_gone(pgid)
            if not self.config.endpoint_url:
                _wait_local_port_closed(self.config.port, timeout_s=5.0)
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        with self._lock:
            was_running = self.running() or (self.s2pro_server is not None and self.s2pro_server.running())
            self.stop()
            if was_running:
                report("Stopped managed Fish Realtime1-Mini servers and freed VRAM (weights stay cached on disk)")
                return True
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        del report
        return False

    def stop(self) -> None:
        with self._lock:
            self.sleeping = False
            self._stop_thinker()
            if self.s2pro_server is not None:
                self.s2pro_server.stop()
                if _active_s2pro_server() is self.s2pro_server:
                    _set_active_s2pro_server(None)
                self.s2pro_server = None
