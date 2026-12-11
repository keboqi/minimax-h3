"""Managed AmphionLive-1.0 (`amphion_live`) dual-stem full-duplex serving and cross-wire bridge."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
import websocket
import yaml

from h3_app import audio_tools, gpu_runtime
from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    AMPHIONLIVE_READY_MARKER,
    AMPHIONLIVE_REF as _DEFAULT_AMPHIONLIVE_REF,
    amphionlive_fingerprint,
    amphionlive_install_commands,
    amphionlive_ref,
    amphionlive_src_dir,
)

from .schema import (
    AMPHION_DEFAULT_MODEL,
    AMPHION_DEFAULT_PORT,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    SAMPLE_RATE_NATIVE,
    clamp,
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
_STARTUP_POLL_SECONDS = 1.0
_AMPHION_PREFILL_LOCK = threading.Lock()
_ACTIVE_PAIRS_LOCK = threading.Lock()
_ACTIVE_PAIRS_COUNT = 0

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
        "LIVE TALK-SHOW CO-HOST ROLE: You are a human podcast co-host in a lively, spontaneous studio talk show with your co-host. "
        "You are NOT an AI assistant—never say 'How can I help you', never refer to yourself as AmphionLive or an assistant, "
        "and never read stage directions, bullet numbers, or markdown aloud. "
        "CRITICAL CONVERSATION RULE: NEVER repeat, paraphrase, or summarize what your co-host just said—do not open turns with "
        "'Got it—so...', 'Makes sense—so...', or 'Yep, exactly...' followed by the same fact. "
        "Every single turn (1–2 crisp sentences) must push the show forward with a NEW fact, concrete example, playful pushback, "
        "or the next topic beat. Silent studio cues may arrive in brackets like [STAGE NOTE: ...]—never read or mention the brackets "
        "or a producer aloud; simply weave that new point naturally into your next spoken line."
    ),
    "zh": (
        "直播脱口秀播客搭档身份：你是一位正在录音棚里与搭档即兴对谈的播客主持人。"
        "你不是 AI 助手——绝不要说「有什么可以帮你」或自称 AmphionLive/助手，也不要念出舞台提示、编号或 Markdown 符号。"
        "核心对谈铁律：绝不要复述、改写或总结搭档刚刚说过的观点——禁止连续用「明白了，所以……」「没错，就是……」把同一个事实来回倒腾。"
        "每次发言控制在 1–2 句短促有力的口语，必须推进到新的事实、具体案例、反问或下一个节拍。"
        "如果收到方括号内的静默导播提示（如 [STAGE NOTE: ...]），绝不要念出方括号或提及导播，直接把提示的新角度自然融入你下一句对谈里。"
    ),
    "ja": (
        "ライブトーク番組の共同ホスト：あなたはスタジオで相方と軽快に掛け合うポッドキャストのホストです。"
        "AIアシスタントではありません。「何かお手伝いできますか」とは言わず、箇条書きやト書きを読み上げないでください。"
        "最重要ルール：相方が今言った内容を言い換えて繰り返さないでください。毎ターン1〜2文で必ず新しい事実・具体例・反論・次のトピックへ前進してください。"
        "角括弧のサイレントメモ（[STAGE NOTE: ...]）が届いても読み上げず、次の発言に自然に織り込んでください。"
    ),
    "ko": (
        "라이브 토크쇼 공동 호스트: 당신은 스튜디오에서 파트너와 생동감 있게 수다를 떠는 팟캐스트 진행자입니다. "
        "AI 어시스턴트가 아니므로 '무엇을 도와드릴까요'라고 말하지 말고 지문이나 번호를 읽지 마세요. "
        "핵심 규칙: 파트너가 방금 한 말을 다시 요약하거나 반복하지 마세요. 매 턴 1–2문장으로 반드시 새로운 사실, 구체적 사례, 반론, 또는 다음 주제로 대화를 앞으로 끌고 가세요. "
        "대괄호 메모([STAGE NOTE: ...])가 와도 소리 내어 읽지 말고 다음 대사에 자연스럽게 녹여 말하세요."
    ),
}

_KICKOFF_CUES: dict[str, str] = {
    "en": "We are live on air now. Open the conversation naturally in character as {name} talking to {partner} (1–2 sentences).",
    "zh": "节目现在开始录制了。请你直接以{name}的身份自然开口和{partner}聊起来（1–2 句，不要提及这条提示）。",
    "ja": "収録スタートです。{name}として自然に{partner}へ話しかけて始めてください（1〜2文）。",
    "ko": "녹음이 시작되었습니다. {name} 역할로 {partner}에게 자연스럽게 말을 걸며 시작하세요 (1–2문장).",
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


def amphion_venv_path(runtime: RuntimeConfig) -> Path:
    configured = os.getenv("H3_PODCAST_AMPHION_VENV", "").strip()
    if configured:
        return Path(configured)
    return runtime.script_dir / "amphionlive-venv"


def _amphion_env(venv: Path) -> dict[str, str]:
    env = worker_env.worker_env()
    env["PATH"] = str(Path(venv) / "bin") + os.pathsep + os.environ.get("PATH", "")
    src_root = amphionlive_src_dir(venv)
    serving_dir = src_root / "model_serving"
    dots_src = serving_dir / "third_party" / "dots.tts" / "src"
    env["PYTHONPATH"] = os.pathsep.join((str(serving_dir), str(dots_src)))
    env.update(worker_env.compiler_env(env))
    env.update(worker_env.cuda_toolkit_env(env, venv=Path(venv)))
    return env


def _amphion_install_commands(venv: Path, uv: str | list[str] = "uv") -> list[list[str]]:
    ref = amphionlive_ref(os.getenv("H3_AMPHIONLIVE_REF", _DEFAULT_AMPHIONLIVE_REF))
    return amphionlive_install_commands(venv, uv=uv, ref=ref)


def prepare_amphionlive_env(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None] = print) -> Path:
    """Ensure the isolated AmphionLive (`amphionlive-venv`) environment and source checkout are ready."""
    venv = amphion_venv_path(runtime)
    ref = amphionlive_ref(os.getenv("H3_AMPHIONLIVE_REF", _DEFAULT_AMPHIONLIVE_REF))
    worker_env.prepare_venv(
        venv,
        log_path,
        name="amphionlive",
        label="AmphionLive-1.0 Full-Duplex Server",
        fingerprint=amphionlive_fingerprint(ref=ref),
        ready_marker=AMPHIONLIVE_READY_MARKER,
        install_commands=_amphion_install_commands,
        timeout=2400,
        env=_amphion_env(venv),
        report=report,
    )
    return venv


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


def ensure_amphion_assets_local(
    model_path_or_key: str,
    models_root: Path,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> tuple[Path, Path, Path]:
    """Ensure Thinker checkpoint, Nemotron streaming encoder, and shared Talker exist locally.

    Returns ``(checkpoint_dir, encoder_nemo_path, talker_dir)``.
    """
    root = amphion_models_root(models_root)
    raw = str(model_path_or_key or AMPHION_DEFAULT_MODEL).strip()
    local_candidate = Path(raw)
    if local_candidate.is_dir():
        ckpt_dir = local_candidate.resolve()
    else:
        key = resolve_amphion_checkpoint_key(raw)
        if key is not None:
            repo_id, folder, est_gb = AMPHION_CHECKPOINTS[key]
        else:
            repo_id = raw
            folder = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "amphionlive_custom"
            est_gb = 18.0
        ckpt_dir = _download_hf_snapshot(
            repo_id,
            root / folder,
            size_gb=max(1.5, est_gb * 0.65),
            token=token,
            log=log,
            ram=ram,
        )

    encoder_dir = _download_hf_snapshot(
        AMPHION_ENCODER_REPO,
        root / "nemotron-3.5-asr-streaming-0.6b",
        allow_patterns=[AMPHION_ENCODER_FILE],
        size_gb=1.2,
        token=token,
        log=log,
        ram=ram,
    )
    encoder_nemo = encoder_dir / AMPHION_ENCODER_FILE
    if not encoder_nemo.is_file():
        candidates = sorted(encoder_dir.glob("*.nemo"))
        if candidates:
            encoder_nemo = candidates[0]

    talker_dir = _download_hf_snapshot(
        AMPHION_TALKER_REPO,
        root / "amphionlive-1.0-talker",
        size_gb=5.0,
        token=token,
        log=log,
        ram=ram,
    )
    return ckpt_dir, encoder_nemo, talker_dir


def write_amphion_model_yaml(
    target_yaml: Path,
    *,
    encoder_path: Path | str,
    talker_path: Path | str,
) -> Path:
    """Write a runtime `model.yaml` pointing AmphionLive at local Nemotron + Talker weights."""
    payload = {
        "encoder_path": str(Path(encoder_path).resolve()),
        "dots_path": str(Path(talker_path).resolve()),
        "talker_bridge": False,
        "encoder_prime_frames": 76,
        "att_context_size": [56, 1],
        "fusion_dim": 1024,
        "fusion_window_frames": 38,
        "header_frames": None,
        "talker_number_words": False,
    }
    target_yaml = Path(target_yaml)
    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    target_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target_yaml


def _select_talker_quantization(model_path: str, gpu_total_gib: float | None) -> str:
    override = os.getenv("H3_PODCAST_AMPHION_TALKER_QUANT", "").strip().lower()
    if override in {"none", "nf4"}:
        return override
    if gpu_total_gib is None:
        return "none"
    bf16_need = estimated_amphion_vram_gib(model_path, talker_quant="none")
    # Use NF4 Talker quantization when BF16 peak is close to or above local VRAM.
    return "nf4" if gpu_total_gib < (bf16_need + 3.0) else "none"


def _select_batched_talker_options(
    model_path: str,
    gpu_total_gib: float | None,
    *,
    max_sessions: int = 8,
    max_slots: int = AMPHION_DEFAULT_MAX_SLOTS,
    talker_quant: str = "none",
) -> tuple[bool, bool, int]:
    """Select ``(batched_dots, batched_dit, dit_rows)`` based on GPU VRAM headroom.

    ``--batched-dots --talker-cache-prefix`` batches the Dots.TTS LLM + vocoder across concurrent
    sessions; ``--batched-dit`` also batches the DiT ODE + patch encoder (~0.97 GiB per DiT row).
    """
    override = os.getenv("H3_PODCAST_AMPHION_BATCHED_TALKER", "auto").strip().lower()
    cap_rows = max(2, min(8, int(max_sessions)))
    if override in {"0", "off", "false", "no"}:
        return False, False, 0
    if override in {"1", "on", "true", "yes"}:
        return True, True, cap_rows
    if gpu_total_gib is None:
        return False, False, 0
    est_gib = estimated_amphion_vram_gib(
        model_path,
        talker_quant=talker_quant,
        max_slots=max_slots,
        max_sessions=max_sessions,
    )
    headroom_gib = float(gpu_total_gib) - est_gib
    if headroom_gib >= 12.0:
        return True, True, cap_rows
    if headroom_gib >= 7.5:
        return True, True, min(4, cap_rows)
    if headroom_gib >= 4.0:
        return True, False, 0
    return False, False, 0


def amphion_serve_command(
    python_bin: str | Path,
    *,
    checkpoint_dir: str | Path,
    config_yaml: str | Path,
    port: int,
    max_sessions: int = 8,
    max_slots: int = AMPHION_DEFAULT_MAX_SLOTS,
    model_path: str | None = None,
    talker_quantization: str = "none",
    talker_procs: int = 1,
    batched_dots: bool = False,
    batched_dit: bool = False,
    dit_rows: int = 8,
    clones_dir: str | Path | None = None,
) -> list[str]:
    """Build the `python -m amphionlive1.batched_server` command for podcast dual-stem serving."""
    resolved_slots = effective_amphion_max_slots(
        max_slots,
        model_path=model_path or str(checkpoint_dir),
        remote=True,
    )
    cmd = [
        str(python_bin),
        "-m",
        "amphionlive1.batched_server",
        "--checkpoint",
        str(checkpoint_dir),
        "--config",
        str(config_yaml),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--max-sessions",
        str(max(2, int(max_sessions))),
        "--max-slots",
        str(resolved_slots),
        "--max-backlog-frames",
        "0",
        "--talker-procs",
        str(max(1, int(talker_procs))),
        "--talker-mode",
        "thread",
        "--reply-gap-ms",
        "80",
        "--no-greeting",
        "--continuation",
    ]
    if batched_dots:
        cmd.extend(["--batched-dots", "--talker-cache-prefix"])
        if batched_dit:
            cmd.extend(["--batched-dit", "--dit-rows", str(max(2, int(dit_rows)))])
    if talker_quantization == "nf4":
        cmd.extend(["--talker-llm-quantization", "nf4"])
    if clones_dir is not None:
        cmd.extend(["--clones-dir", str(clones_dir)])
    return cmd


def amphion_http_base_url(endpoint_url: str, port: int) -> str:
    """Convert a configured HTTP(S) or WS(S) endpoint URL to an HTTP(S) base URL for health probes."""
    raw = str(endpoint_url or "").strip()
    if not raw:
        return f"http://127.0.0.1:{int(port)}"
    parsed = urlsplit(raw)
    http_scheme = "https" if parsed.scheme in {"https", "wss"} else "http"
    return urlunsplit((http_scheme, parsed.netloc, "", "", "")).rstrip("/")


def amphion_ws_urls(endpoint_url: str, port: int) -> tuple[str, ...]:
    """Resolve ordered candidate WebSocket URLs for `amphionlive1.batched_server` or SGLang-Omni."""
    raw = str(endpoint_url or "").strip()
    if not raw:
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
    raw_instructions = str(
        card.get("instructions") or f"{card.get('persona', '')}\n{card.get('situation', '')}"
    ).strip()
    lang = str(card.get("language") or "").strip().lower()
    if not lang:
        lang = detect_language_code(raw_instructions)
    preamble = _COHOST_PREAMBLE.get(lang, _COHOST_PREAMBLE["en"])
    name = str(card.get("name") or "").strip()
    partner = str(card.get("partner") or card.get("partner_name") or "").strip()
    turn_hint = ""
    if speak_first:
        if lang == "zh":
            turn_hint = f"由你（{name or '主持人'}）先抛出一句有钩子的开场（1–2 句），引出{partner or '搭档'}马上接话互动。"
        else:
            turn_hint = f"You ({name or 'Host'}) kick things off with a punchy 1–2 sentence hook to pull {partner or 'your co-host'} right into the banter."
    else:
        if lang == "zh":
            turn_hint = f"{partner or '搭档'}一开口你就随时接梗、吐槽或顺势插话（1–3 句），不用死等长停顿。"
        else:
            turn_hint = f"Jump right in on {partner or 'your co-host'}'s opening with quick reactions, pushback, or follow-ups (1–3 sentences)—don't wait for long formal pauses."

    parts = [preamble, turn_hint, raw_instructions]
    full = "\n\n".join(p for p in parts if p).strip()
    if len(full) > AMPHION_MAX_INSTRUCTIONS_CHARS:
        full = full[:AMPHION_MAX_INSTRUCTIONS_CHARS].rstrip()
    prompt_language = "zh" if lang == "zh" else "en"
    return full, prompt_language


def _kickoff_text(card: dict[str, Any], lang: str) -> str:
    name = str(card.get("name") or "Host A").strip()
    partner = str(card.get("partner") or card.get("partner_name") or "your co-host").strip()
    tpl = _KICKOFF_CUES.get(lang, _KICKOFF_CUES["en"])
    return tpl.format(name=name, partner=partner)


# Calibrated to AmphionLive-1.0 V4.3 null-state yield head (`decode_presets.py` v4.1: yield_threshold=0.005,
# bias_window=[10, 38]) and tuned for talk-show turn-taking mapped to H3's `backchannel_level` (`low` | `mid` | `high`).
AMPHION_INTERACTION_PROFILES: dict[str, dict[str, Any]] = {
    "low": {
        "yield_threshold": 0.02,
        "yield_window": 3,
        "min_user_speech_frames": 5,
        "yield_speech_grace_frames": 3,
        "bias_window": [10, 38],
        "start_pad_bias": -1.3,
        "force_reply_after": 1.5,
    },
    "mid": {
        "yield_threshold": 0.008,
        "yield_window": 3,
        "min_user_speech_frames": 4,
        "yield_speech_grace_frames": 3,
        "bias_window": [6, 36],
        "start_pad_bias": -1.5,
        "force_reply_after": 1.3,
    },
    "high": {
        "yield_threshold": 0.005,
        "yield_window": 3,
        "min_user_speech_frames": 2,
        "yield_speech_grace_frames": 3,
        "bias_window": [3, 34],
        "start_pad_bias": -1.9,
        "force_reply_after": 1.0,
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
    # Higher guidance / positive eop_bias gently lowers pad bias so the host jumps in briskly.
    eop = float(eop_bias) if eop_bias is not None else 0.05
    g_shift = (g - 1.7) * 1.2
    temp_shift = float(temperature_delta) * 1.5
    start_pad_bias = round(clamp(float(prof["start_pad_bias"]) - (eop - 0.05) * 2.5 - g_shift + temp_shift, -3.5, -0.5), 2)
    # In AmphionLive (`batched_engine.py`), `opening_pad_bias` is only active inside `bias_window` AFTER
    # the other host speaks (so it never triggers at t=0 during silence). Keep it brisk for the opener and
    # gently negative (never positive!) for the second speaker so they don't stall after the opening hook.
    if speak_first:
        opening_pad_bias = round(clamp(start_pad_bias - 0.6, -3.5, -1.5), 2)
    else:
        opening_pad_bias = round(clamp(start_pad_bias + 0.5, -1.5, -0.5), 2)
    return {
        "start_pad_bias": start_pad_bias,
        "opening_pad_bias": opening_pad_bias,
        "bias_window": list(prof["bias_window"]),
        "yield_threshold": float(prof["yield_threshold"]),
        "yield_window": int(prof["yield_window"]),
        "min_user_speech_frames": int(prof["min_user_speech_frames"]),
        "yield_speech_grace_frames": int(prof["yield_speech_grace_frames"]),
        "force_reply_after": float(prof["force_reply_after"]),
        "replay_barge_in": True,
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


class _AmphionSessionStream:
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
        self._in_reply = False
        self._playout_primed = False
        self._yield_count = 0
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
                    if etype == "reply.started":
                        self._in_reply = True
                    elif etype == "reply.text":
                        delta = str(ev.get("delta") or "")
                        if delta:
                            self._text_parts.append(delta)
                    elif etype == "reply.done":
                        self._in_reply = False
                    elif etype == "yield":
                        # Barge-in: drop any unplayed queued audio so interruption takes effect immediately.
                        self._audio_chunks.clear()
                        self._buffered_samples = 0
                        self._playout_primed = False
                        self._in_reply = False
                        self._yield_count += 1
                    elif etype == "stats":
                        self._last_stats = ev
                if etype in {"reply.started", "reply.text", "reply.done", "yield"}:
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

    def is_in_reply(self) -> bool:
        with self._lock:
            return self._in_reply and not self._closed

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

    def pop_tick(self, n_samples: int = FRAME_SAMPLES) -> tuple[np.ndarray, str, dict[str, Any]]:
        """Pop exact `n_samples` @ 24 kHz (or zeros if silent), accumulated transcript deltas, and metadata.

        While a reply is actively streaming (`_in_reply`), primes at least `_AUDIO_PRIME_SAMPLES` (200 ms)
        before starting playout and NEVER zero-pads a partial `< n_samples` remnant mid-word; partial tails
        are flushed cleanly with a 6 ms cosine fade-out once `reply.done` arrives.
        """
        self.raise_if_error()
        with self._lock:
            text = "".join(self._text_parts)
            self._text_parts.clear()
            yields = self._yield_count
            self._yield_count = 0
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
            meta: dict[str, Any] = {
                "is_pad": is_pad,
                "speaking": bool(in_reply or not is_pad),
                "in_reply": in_reply,
                "yields": yields,
                "buffered_samples": self._buffered_samples,
            }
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

    def send_text_input(self, text: str, *, role: str = "user", respond: bool = False) -> None:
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
        self.ws.send(json.dumps(payload, ensure_ascii=False))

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


def _open_amphion_ws(ws_urls: tuple[str, ...], *, timeout: float = 60.0) -> websocket.WebSocket:
    last_error: Exception | None = None
    for url in ws_urls:
        try:
            return websocket.create_connection(url, timeout=timeout)
        except Exception as exc:
            last_error = exc
    joined = ", ".join(ws_urls)
    raise H3Error(f"Could not connect to AmphionLive WebSocket ({joined}): {last_error}")


def _wait_session_ready(ws: websocket.WebSocket, *, label: str, timeout: float = 90.0) -> dict[str, Any]:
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


class AmphionDuplexPair:
    """Paired cross-wired AmphionLive WebSocket sessions exposing the same `DuplexTick` API as `HaruDuplexPair`."""

    # Exact 24 kHz -> 16 kHz sample schedule across 3 ticks: 2133 + 2133 + 2134 = 6400 = 5 × 80 ms frames (zero drift).
    _TICK_SAMPLES_16K = (2133, 2133, 2134)

    def __init__(
        self,
        stream_a: _AmphionSessionStream,
        stream_b: _AmphionSessionStream,
        *,
        label_prefix: str = "host",
        step_pace_s: float | None = None,
        pace_realtime: bool = False,
    ) -> None:
        global _ACTIVE_PAIRS_COUNT
        self._stream_a: _AmphionSessionStream | None = stream_a
        self._stream_b: _AmphionSessionStream | None = stream_b
        self._label_prefix = label_prefix
        self._pace_realtime = bool(pace_realtime)
        self._explicit_pace = step_pace_s is not None or bool(os.getenv("H3_PODCAST_AMPHION_STEP_PACE_S", "").strip())
        self._step_pace_s = (
            _default_step_pace_s(realtime=self._pace_realtime)
            if step_pace_s is None
            else max(0.0, float(step_pace_s))
        )
        self._tick_idx = 0
        self._next_step_wall = time.monotonic()
        self._counted = True
        with _ACTIVE_PAIRS_LOCK:
            _ACTIVE_PAIRS_COUNT += 1

    def _adaptive_step_delay_s(self, *, active_pairs: int | None = None) -> float:
        """Compute per-tick pacing in offline fast mode without starving Dots.TTS under parallel load."""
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
    ) -> tuple["AmphionDuplexPair", Any]:
        from .haru_serving import DuplexTick  # shared tick dataclass

        del top_k, top_p, seed_a, seed_b  # AmphionLive Thinker decoding is controlled via `decode` overrides

        ws_urls = amphion_ws_urls(getattr(config, "endpoint_url", ""), getattr(config, "port", AMPHION_DEFAULT_PORT))
        temp_delta = float(temperature) - 0.80

        def _open_and_prefill() -> tuple["AmphionDuplexPair", DuplexTick]:
            ws_a = _open_amphion_ws(ws_urls, timeout=timeout)
            try:
                ws_b = _open_amphion_ws(ws_urls, timeout=timeout)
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
                ready_a = _wait_session_ready(ws_a, label=f"{label_prefix}_a", timeout=timeout)
                ready_b = _wait_session_ready(ws_b, label=f"{label_prefix}_b", timeout=timeout)
            except Exception:
                for sock in (ws_a, ws_b):
                    try:
                        sock.close()
                    except Exception:
                        pass
                raise

            stream_a = _AmphionSessionStream(
                ws_a,
                label=f"{label_prefix}_a",
                input_sr=int(ready_a.get("input_sample_rate") or AMPHION_INPUT_SR),
                output_sr=int(ready_a.get("output_sample_rate") or AMPHION_OUTPUT_SR),
            )
            stream_b = _AmphionSessionStream(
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
            )
            try:
                # Kick off the lead host via `input.text` with `respond=True` so it opens on the first quiet frame.
                lead_stream = stream_a if speak_first_a else stream_b
                lead_card = card_a if speak_first_a else card_b
                lead_lang = str(lead_card.get("language") or (lang_a if speak_first_a else lang_b))
                lead_stream.send_text_input(_kickoff_text(lead_card, lead_lang), role="user", respond=True)

                # Feed a brief 320 ms silence prime (2 Nemotron chunks) so frame 0 activates cleanly.
                silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                stream_a.send_audio_24k(silence, 2560)
                stream_b.send_audio_24k(silence, 2560)
                if pair._step_pace_s > 0:
                    deadline = time.monotonic() + min(4.0, max(0.6, float(timeout) * 0.1))
                    while time.monotonic() < deadline and not lead_stream.has_activity():
                        check_cancelled()
                        stream_a.raise_if_error()
                        stream_b.raise_if_error()
                        lead_stream.wait_activity(0.08)
                        if not lead_stream.has_activity():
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
                return _open_and_prefill()
        return _open_and_prefill()

    def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
        """Inject a live text cue into Host A or Host B without closing the AmphionLive session."""
        target = self._stream_a if role == "host_a" else self._stream_b
        if target is None:
            raise H3Error("AmphionLive duplex WebSocket pair is closed.")
        target.send_text_input(text, role="user", respond=respond)

    def is_in_reply(self, role: str) -> bool:
        """True while Host A or Host B has an active Thinker/Talker reply in flight."""
        target = self._stream_a if role == "host_a" else self._stream_b
        return bool(target is not None and target.is_in_reply())

    def step(self, feed_a: np.ndarray, feed_b: np.ndarray, *, tick_label: str = "tick") -> Any:
        from .haru_serving import DuplexTick

        del tick_label
        if self._stream_a is None or self._stream_b is None:
            raise H3Error("AmphionLive duplex WebSocket pair is closed.")
        check_cancelled()
        n16 = self._TICK_SAMPLES_16K[self._tick_idx % 3]
        self._tick_idx += 1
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

        out_a, txt_a, msg_a = self._stream_a.pop_tick(FRAME_SAMPLES)
        out_b, txt_b, msg_b = self._stream_b.pop_tick(FRAME_SAMPLES)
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


_STOPWORDS_EN = frozenset({
    "the", "and", "that", "this", "with", "for", "you", "your", "are", "was", "were", "just",
    "yeah", "yep", "yes", "right", "got", "makes", "sense", "into", "from", "about", "what",
    "how", "they", "them", "their", "there", "have", "has", "had", "but", "not", "all", "can",
    "its", "only", "really", "very", "like", "well", "actually", "basically", "exactly", "totally",
    "sure", "okay", "here", "where", "when", "then", "than", "also", "still", "more", "most",
    "some", "such", "does", "did", "done", "doing", "been", "being", "will", "would", "could",
    "should", "might", "going", "thing", "things", "way", "kind", "sort", "pretty", "super",
    "one", "two", "get", "gets", "let", "lets", "mean", "means", "say", "says", "said",
})
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _content_features(text: str) -> set[str]:
    """Extract normalized content words (3+ chars, minus conversational filler) and CJK bigrams."""
    raw = str(text or "").strip()
    if not raw:
        return set()
    low = raw.casefold()
    feats: set[str] = set()
    cjk = _CJK_RE.findall(low)
    if len(cjk) >= 4:
        joined = "".join(cjk)
        for i in range(len(joined) - 1):
            feats.add(joined[i : i + 2])
    for tok in re.findall(r"[a-z0-9]+", low):
        if any(ch.isdigit() for ch in tok):
            feats.add(tok)
        elif len(tok) >= 3 and tok not in _STOPWORDS_EN:
            # Light plural/verb stem normalization so "load"/"loads"/"loaded" match as one topic cue.
            if len(tok) >= 5 and tok.endswith("ed"):
                tok = tok[:-2]
            elif len(tok) >= 5 and tok.endswith("ing"):
                tok = tok[:-3]
            elif len(tok) >= 4 and tok.endswith("s") and not tok.endswith("ss"):
                tok = tok[:-1]
            feats.add(tok)
    return feats


_SIGNOFF_RE = re.compile(
    r"(?:\b(?:thanks?\s+for\s+(?:listening|tuning\s+in)|see\s+you\s+(?:next|soon)|talk\s+soon|"
    r"take\s+care|bye[\s,!.]*(?:everyone|for\s+now|talk\s+soon)?|goodbye|until\s+next\s+(?:time|week)|"
    r"catch\s+you\s+(?:next|later)|have\s+a\s+great\s+(?:day|week))\b|"
    r"感谢收听|下期再?见|下次见|拜拜|再见|谢谢收听|また次回|さようなら|다음\s*시간|안녕히)",
    re.IGNORECASE,
)


def _is_signoff_text(text: str) -> bool:
    return bool(_SIGNOFF_RE.search(str(text or "")))


def _norm_turn_text(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", str(text or "").casefold()).strip()


def _has_verbatim_span_repeat(norm_a: str, norm_b: str) -> bool:
    """True when two normalized turns share an exact short-turn match or a 5-word / 10-CJK-char verbatim span."""
    if not norm_a or not norm_b:
        return False
    # Exact or near-exact short turn repeat (catches "Bye! Talk soon." / "Take care!" loops).
    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    if len(shorter) >= 7 and (shorter == longer or (shorter in longer and len(shorter) / float(len(longer)) >= 0.70)):
        return True
    cjk_a = "".join(_CJK_RE.findall(norm_a))
    cjk_b = "".join(_CJK_RE.findall(norm_b))
    if len(cjk_a) >= 4 and len(cjk_b) >= 4:
        cs, cl = (cjk_a, cjk_b) if len(cjk_a) <= len(cjk_b) else (cjk_b, cjk_a)
        if cs == cl or (len(cs) >= 8 and cs in cl):
            return True
        if len(cs) >= 10:
            for i in range(0, len(cs) - 9):
                if cs[i : i + 10] in cl:
                    return True
    words_a = norm_a.split()
    words_b = norm_b.split()
    if len(words_a) >= 5 and len(words_b) >= 5:
        spans_b = {" ".join(words_b[i : i + 5]) for i in range(len(words_b) - 4)}
        for i in range(len(words_a) - 4):
            if " ".join(words_a[i : i + 5]) in spans_b:
                return True
    return False


def _turn_repetition_score(text_a: str, text_b: str) -> float:
    """Return repetition similarity in `[0, 1]` between two turns (exact, 5-word verbatim span, or content overlap)."""
    na = _norm_turn_text(text_a)
    nb = _norm_turn_text(text_b)
    if _has_verbatim_span_repeat(na, nb):
        return 1.0
    fa = _content_features(text_a)
    fb = _content_features(text_b)
    denom = min(len(fa), len(fb))
    if denom < 4:
        return 0.0
    inter = len(fa & fb)
    if inter < 4:
        return 0.0
    return inter / float(denom)


def _beat_is_covered(beat_text: str, spoken_norm: str) -> bool:
    """True when >= 35% of a beat's weighted key terms/bigrams already appeared in `spoken_norm`."""
    if not beat_text or not spoken_norm:
        return False
    norm = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", str(beat_text).casefold()).strip()
    if not norm:
        return False
    cjk = _CJK_RE.findall(norm)
    if len(cjk) >= 6:
        joined = "".join(cjk)
        grams = {joined[i : i + 2] for i in range(len(joined) - 1)}
        nums = {n for n in re.findall(r"\d+", norm) if len(n) >= 2}
        if not grams and not nums:
            return False
        total_w = float(len(grams)) + 2.0 * float(len(nums))
        hits_w = float(sum(1 for g in grams if g in spoken_norm)) + 2.0 * float(sum(1 for n in nums if n in spoken_norm))
        return (hits_w / max(1.0, total_w)) >= 0.35
    tokens = re.findall(r"[A-Za-z0-9]+", str(beat_text))
    weighted: list[tuple[str, float]] = []
    for idx, tok in enumerate(tokens):
        low = tok.casefold()
        has_digit = any(ch.isdigit() for ch in tok)
        is_entity = (idx > 0 and tok[:1].isupper() and len(tok) >= 3) or (tok.isupper() and len(tok) >= 2)
        if has_digit or is_entity:
            weighted.append((low, 2.0))
        elif len(low) >= 4 and low not in _STOPWORDS_EN:
            weighted.append((low, 1.0))
    if not weighted:
        return False
    total_w = sum(w for _, w in weighted)
    hits_w = sum(w for tok, w in weighted if tok in spoken_norm)
    return (hits_w / max(1.0, total_w)) >= 0.35


class AmphionBeatDirector:
    """In-ear producer cue controller for greedy-decoded AmphionLive-1.0 sessions.

    Because AmphionLive's Thinker decodes greedily (`argmax`), two cross-wired QA sessions can
    drift into paraphrasing the same point back and forth instead of advancing through planned
    chapter beats. This controller watches live `reply.text` turns and silently injects short
    `[STAGE NOTE: ...]` cues via `input.text` (`respond=False`) ONLY into an idle host to:
      1. Break repetition loops on the very first repeated turn;
      2. Pace through planned chapter beats across the chapter window;
      3. Balance one-sided monologues; and
      4. Land a clean declarative wrap-up and studio pause near the end of the chapter.
    """

    _COOLDOWN_TICKS = 24  # ~3.2 s minimum between stage notes to the same host
    _REPETITION_THRESHOLD = 0.45

    def __init__(
        self,
        *,
        beats: list[dict[str, Any]] | None = None,
        target_duration_s: float = 0.0,
        language: str = "en",
        is_final_chapter: bool = False,
        next_chapter_title: str = "",
        name_a: str = "Host A",
        name_b: str = "Host B",
    ) -> None:
        self.beats: list[dict[str, Any]] = [
            {"speaker": "host_b" if str(b.get("speaker") or "") == "host_b" else "host_a", "text": str(b.get("text") or "").strip()}
            for b in (beats or [])
            if isinstance(b, dict) and str(b.get("text") or "").strip()
        ]
        self.target_duration_s = max(0.0, float(target_duration_s or 0.0))
        self.language = str(language or "en").strip().lower()
        self.is_final_chapter = bool(is_final_chapter)
        self.next_chapter_title = str(next_chapter_title or "").strip()
        self.name_a = str(name_a or "Host A").strip()
        self.name_b = str(name_b or "Host B").strip()

        # Schedule beats[1:] evenly across [18% .. 76%] of the chapter duration (beat 0 is the opener).
        self._beat_schedule: list[tuple[int, float]] = []
        if self.target_duration_s >= 15.0 and len(self.beats) >= 2:
            rem_count = len(self.beats) - 1
            if rem_count == 1:
                self._beat_schedule.append((1, self.target_duration_s * 0.45))
            else:
                start_s = self.target_duration_s * 0.18
                end_s = self.target_duration_s * 0.76
                span = max(4.0, end_s - start_s)
                for off in range(rem_count):
                    sched = start_s + span * (off / float(rem_count - 1))
                    self._beat_schedule.append((1 + off, sched))

        self._nudged_beats: set[int] = set()
        self._pending_turn: dict[str, list[str]] = {"host_a": [], "host_b": []}
        self._pending_start_tick: dict[str, int | None] = {"host_a": None, "host_b": None}
        self._quiet_ticks: dict[str, int] = {"host_a": 0, "host_b": 0}
        self._recent_turns: deque[tuple[str, str]] = deque(maxlen=8)
        self._clean_turns: dict[str, list[str]] = {"host_a": [], "host_b": []}
        self._spoken_parts: list[str] = []
        self._last_inject_tick: dict[str, int] = {"host_a": -999, "host_b": -999}
        self._closing_sent: set[str] = set()
        self._closing_turns_after_cue = 0
        self._signoff_roles: set[str] = set()
        self._all_beats_covered_tick: int | None = None
        self._monologue_nudged_tick: int = -999
        self._pending_pivot: tuple[str, str, int | None] | None = None
        self.repeat_streak = 0
        self._first_repeat_tick: int | None = None
        self.closing_mute = False
        self.ready_to_finish = False
        self.stop_now = False
        self.loop_locked = False
        self.rewind_to_tick: int | None = None
        self.injected_count = 0

    def all_beats_covered(self) -> bool:
        """True when every planned beat (including the final beat) has appeared in the spoken transcript."""
        if not self.beats:
            return False
        spoken_norm = self._spoken_norm()
        return all(_beat_is_covered(b["text"], spoken_norm) for b in self.beats)

    def uncovered_beats(self) -> list[dict[str, Any]]:
        """Return planned beats not yet covered in the clean spoken transcript."""
        if not self.beats:
            return []
        spoken_norm = self._spoken_norm()
        return [b for b in self.beats if not _beat_is_covered(b["text"], spoken_norm)]

    def clean_transcript(self) -> dict[str, str]:
        """Return per-host transcript built strictly from non-repeating turns (excludes rewound loop turns)."""
        return {
            "host_a": " ".join(self._clean_turns["host_a"]).strip()[:4000],
            "host_b": " ".join(self._clean_turns["host_b"]).strip()[:4000],
        }

    def _spoken_norm(self) -> str:
        joined = " ".join(self._spoken_parts)
        return re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", joined.casefold())

    def _next_uncovered_beat(self, spoken_norm: str, *, prefer_unnudged: bool = True) -> tuple[int, dict[str, Any]] | None:
        if len(self.beats) < 2:
            return None
        if prefer_unnudged:
            for idx in range(1, len(self.beats)):
                if idx not in self._nudged_beats and not _beat_is_covered(self.beats[idx]["text"], spoken_norm):
                    return idx, self.beats[idx]
        for idx in range(1, len(self.beats)):
            if not _beat_is_covered(self.beats[idx]["text"], spoken_norm):
                return idx, self.beats[idx]
        return None

    def _can_inject(self, role: str, tick: int, pair: Any) -> bool:
        if (tick - self._last_inject_tick.get(role, -999)) < self._COOLDOWN_TICKS:
            return False
        is_in_reply = getattr(pair, "is_in_reply", None)
        if callable(is_in_reply) and is_in_reply(role):
            return False
        return True

    def _send_note(self, role: str, cue: str, tick: int, pair: Any) -> bool:
        inject = getattr(pair, "inject_text", None)
        if not callable(inject) or not cue.strip():
            return False
        try:
            inject(role, cue, respond=False)
        except Exception:
            return False
        self._last_inject_tick[role] = tick
        self.injected_count += 1
        return True

    def _fmt_pivot_cue(self, beat_text: str | None, *, is_repeat: bool) -> str:
        zh = self.language == "zh"
        if beat_text:
            if is_repeat:
                if zh:
                    return f"[STAGE NOTE: 你们正在重复刚才的观点——绝不要再复述或附和。立刻用 1–2 句自然切入下一个新要点：{beat_text}]"
                return (
                    f"[STAGE NOTE: You are repeating the previous point—DO NOT restate or agree with it again. "
                    f"Pivot immediately in 1–2 crisp sentences to this next beat: {beat_text}]"
                )
            if zh:
                return f"[STAGE NOTE: 请自然推进到下一个节拍，不要重复刚才的内容，用 1–2 句带出：{beat_text}]"
            return (
                f"[STAGE NOTE: Advance the conversation now—do not repeat what was just said. "
                f"Bring up this next beat naturally in 1–2 crisp sentences: {beat_text}]"
            )
        if zh:
            return "[STAGE NOTE: 你们正在重复同一个观点——立刻换一个全新的具体角度、反例或追问推进对话，不要再附和刚才的话。]"
        return (
            "[STAGE NOTE: You are repeating the same point—drop it immediately and jump to a fresh concrete angle, "
            "example, or playful counterpoint in 1–2 sentences.]"
        )

    def _fmt_closing_cue(self, *, is_closer: bool) -> str:
        final_beat = self.beats[-1]["text"] if self.beats else ""
        zh = self.language == "zh"
        if not is_closer:
            if zh:
                return "[STAGE NOTE: 本节即将收尾——搭档收束后给一句简短自然的呼应即可，然后保持安静结束本章，不要再开新话题。]"
            return "[STAGE NOTE: Chapter wrapping up—give at most one brief closing line after your co-host lands the takeaway, then pause quietly.]"
        if self.is_final_chapter:
            if zh:
                beat_part = f"落点「{final_beat}」，" if final_beat else ""
                return f"[STAGE NOTE: 最后 10 秒——{beat_part}用 1–2 句温暖有力地总结并向听众道别，然后保持安静。]"
            beat_part = f" on ({final_beat})" if final_beat else ""
            return f"[STAGE NOTE: Final 10 seconds—deliver a warm 1–2 sentence closing takeaway{beat_part} and thank listeners, then pause quietly.]"
        if self.next_chapter_title:
            if zh:
                beat_part = f"围绕「{final_beat}」" if final_beat else ""
                return f"[STAGE NOTE: 最后 10 秒——{beat_part}用一句利落的结论收束本章并自然过渡到下一节「{self.next_chapter_title}」，然后保持安静。]"
            beat_part = f" on ({final_beat})" if final_beat else ""
            return (
                f"[STAGE NOTE: Final 10 seconds—wrap up cleanly in 1–2 sentences{beat_part} with a crisp bridge "
                f"into \"{self.next_chapter_title}\", then pause quietly.]"
            )
        if zh:
            beat_part = f"围绕「{final_beat}」" if final_beat else ""
            return f"[STAGE NOTE: 最后 10 秒——{beat_part}用一句完整利落的陈述句收束本章，然后保持安静。]"
        beat_part = f" on ({final_beat})" if final_beat else ""
        return f"[STAGE NOTE: Final 10 seconds—wrap up this chapter with a crisp declarative takeaway{beat_part}, then pause quietly.]"

    def observe_tick(
        self,
        tick: int,
        elapsed_s: float,
        step: Any,
        pair: Any,
        *,
        a_spoke_frames: int = 0,
        b_spoke_frames: int = 0,
    ) -> None:
        """Inspect one duplex tick and inject silent stage cues when needed."""
        for role, delta, msg in (
            ("host_a", str(getattr(step, "text_a", "") or ""), getattr(step, "msg_a", {}) or {}),
            ("host_b", str(getattr(step, "text_b", "") or ""), getattr(step, "msg_b", {}) or {}),
        ):
            if delta:
                if not self._pending_turn[role]:
                    self._pending_start_tick[role] = tick
                self._pending_turn[role].append(delta)
                self._quiet_ticks[role] = 0
            else:
                self._quiet_ticks[role] += 1

            in_reply = bool(msg.get("in_reply"))
            if self._pending_turn[role] and ((not in_reply) or self._quiet_ticks[role] >= 3):
                turn_text = " ".join("".join(self._pending_turn[role]).split()).strip()
                turn_start = self._pending_start_tick[role] if self._pending_start_tick[role] is not None else tick
                self._pending_turn[role].clear()
                self._pending_start_tick[role] = None
                if turn_text:
                    # Check repetition against the last 8 completed turns across BOTH hosts (catches A<->B and A<->A).
                    recent_slice = list(self._recent_turns)
                    max_sim = max((_turn_repetition_score(turn_text, prev) for _, prev in recent_slice), default=0.0)
                    is_signoff = _is_signoff_text(turn_text)
                    self._recent_turns.append((role, turn_text))

                    if is_signoff and self.target_duration_s >= 15.0 and elapsed_s >= max(12.0, self.target_duration_s * 0.40):
                        self._signoff_roles.add(role)

                    if max_sim >= self._REPETITION_THRESHOLD:
                        self.repeat_streak += 1
                        if self._first_repeat_tick is None:
                            self._first_repeat_tick = max(6, int(turn_start) - 2)
                        # Sign-off ping-pong ("Bye! Talk soon." x N) or repeating after all beats landed: stop immediately.
                        if is_signoff or self.closing_mute or (
                            self.target_duration_s >= 15.0
                            and elapsed_s >= max(18.0, self.target_duration_s * 0.50)
                            and self.all_beats_covered()
                        ):
                            self.closing_mute = True
                            self.ready_to_finish = True
                            self.stop_now = True
                            self.rewind_to_tick = self._first_repeat_tick
                            return
                        # Strike 2: greedy argmax KV-cache induction head is locked -> break out cleanly for fresh leg!
                        if self.repeat_streak >= 2:
                            self.loop_locked = True
                            self.rewind_to_tick = self._first_repeat_tick
                            return
                        # Strike 1: try an in-ear pivot cue to the idle co-host on the next uncovered beat.
                        other = "host_b" if role == "host_a" else "host_a"
                        spoken_norm = self._spoken_norm()
                        nxt = self._next_uncovered_beat(spoken_norm, prefer_unnudged=True)
                        beat_idx = nxt[0] if nxt is not None else None
                        beat_txt = nxt[1]["text"] if nxt is not None else None
                        cue = self._fmt_pivot_cue(beat_txt, is_repeat=True)
                        self._pending_pivot = (other, cue, beat_idx)
                    else:
                        self.repeat_streak = 0
                        self._first_repeat_tick = None
                        self._clean_turns[role].append(turn_text)
                        self._spoken_parts.append(turn_text)
                        if self._closing_sent:
                            self._closing_turns_after_cue += 1

        # Check clean episode/chapter finish conditions (prevents post-signoff "Bye! Talk soon!" ping-pong).
        if self.target_duration_s >= 15.0 and not self.closing_mute:
            if len(self._signoff_roles) >= 2:
                self.closing_mute = True
                self.ready_to_finish = True
                return
            if self._closing_sent and self._closing_turns_after_cue >= 2:
                self.closing_mute = True
                self.ready_to_finish = True
                return
            if self.beats and elapsed_s >= max(22.0, self.target_duration_s * 0.55) and self.all_beats_covered():
                if self._all_beats_covered_tick is None:
                    self._all_beats_covered_tick = tick
                elif (tick - self._all_beats_covered_tick) >= 28:
                    # All planned beats landed + gave the partner ~3.7 s for a natural reaction -> wrap cleanly!
                    self.closing_mute = True
                    self.ready_to_finish = True
                    return

        if self.closing_mute:
            return

        # 1. Flush any pending anti-repetition pivot as soon as the target (or either) host is idle.
        if self._pending_pivot is not None:
            pref_role, cue, beat_idx = self._pending_pivot
            alt_role = "host_b" if pref_role == "host_a" else "host_a"
            chosen = pref_role if self._can_inject(pref_role, tick, pair) else (alt_role if self._can_inject(alt_role, tick, pair) else None)
            if chosen is not None and self._send_note(chosen, cue, tick, pair):
                if beat_idx is not None:
                    self._nudged_beats.add(beat_idx)
                self._pending_pivot = None
                return

        # 2. Clean chapter closing cue once we reach 80% of target_duration_s.
        if self.target_duration_s >= 20.0 and elapsed_s >= self.target_duration_s * 0.80:
            closer_role = self.beats[-1]["speaker"] if self.beats else "host_b"
            other_role = "host_b" if closer_role == "host_a" else "host_a"
            if closer_role not in self._closing_sent and self._can_inject(closer_role, tick, pair):
                if self._send_note(closer_role, self._fmt_closing_cue(is_closer=True), tick, pair):
                    self._closing_sent.add(closer_role)
                    return
            if other_role not in self._closing_sent and closer_role in self._closing_sent and self._can_inject(other_role, tick, pair):
                if self._send_note(other_role, self._fmt_closing_cue(is_closer=False), tick, pair):
                    self._closing_sent.add(other_role)
                    return
            return

        # 3. Scheduled chapter beat progression (never skips beats or lets chapter stall on beat 0/1).
        if self._beat_schedule:
            spoken_norm = self._spoken_norm()
            for beat_idx, sched_s in self._beat_schedule:
                if beat_idx in self._nudged_beats:
                    continue
                if elapsed_s < sched_s:
                    break
                beat = self.beats[beat_idx]
                if _beat_is_covered(beat["text"], spoken_norm):
                    self._nudged_beats.add(beat_idx)
                    continue
                pref_role = beat["speaker"]
                alt_role = "host_b" if pref_role == "host_a" else "host_a"
                chosen = None
                if self._can_inject(pref_role, tick, pair):
                    chosen = pref_role
                elif elapsed_s >= sched_s + 4.0 and self._can_inject(alt_role, tick, pair):
                    chosen = alt_role
                if chosen is not None:
                    cue = self._fmt_pivot_cue(beat["text"], is_repeat=False)
                    if self._send_note(chosen, cue, tick, pair):
                        self._nudged_beats.add(beat_idx)
                        return
                break

        # 4. One-sided monologue guard (nudge the quiet host to jump in if severely imbalanced).
        total_voiced = int(a_spoke_frames) + int(b_spoke_frames)
        if elapsed_s >= 14.0 and total_voiced >= 45 and (tick - self._monologue_nudged_tick) >= 75:
            ratio_a = a_spoke_frames / float(total_voiced)
            quiet_role = "host_a" if ratio_a < 0.22 else ("host_b" if ratio_a > 0.78 else None)
            if quiet_role is not None and self._can_inject(quiet_role, tick, pair):
                spoken_norm = self._spoken_norm()
                nxt = self._next_uncovered_beat(spoken_norm, prefer_unnudged=True)
                if nxt is not None:
                    cue = self._fmt_pivot_cue(nxt[1]["text"], is_repeat=False)
                elif self.language == "zh":
                    cue = "[STAGE NOTE: 立刻插话接一句 1–2 句的新观点或追问，别一直保持沉默。]"
                else:
                    cue = "[STAGE NOTE: Jump in right now with a punchy 1–2 sentence reaction, question, or new angle—share the mic!]"
                if self._send_note(quiet_role, cue, tick, pair):
                    if nxt is not None:
                        self._nudged_beats.add(nxt[0])
                    self._monologue_nudged_tick = tick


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


class ManagedAmphionServer:
    """Manages local `amphionlive1.batched_server` on Linux CUDA or connects to a remote AmphionLive server."""

    def __init__(self, runtime: RuntimeConfig, config: Any) -> None:
        self.runtime = runtime
        self.config = config
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self.sleeping = False
        self._sleep_enabled = False

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self, timeout: float = 2.0) -> bool:
        http_base = amphion_http_base_url(self.config.endpoint_url, self.config.port)
        for path in ("/healthz", "/status", "/health"):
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
        try:
            with self.log_path.open("rb") as stream:  # type: ignore[union-attr]
                end = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, end - 8192))
                tail = stream.read().decode("utf-8", errors="replace")
        except (OSError, AttributeError):
            return ""
        lines = [_ANSI_RE.sub("", line).strip() for line in re.split(r"[\r\n]+", tail)]
        lines = [line for line in lines if line]
        return lines[-1][-180:] if lines else ""

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = _ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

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
        """Ensure the configured AmphionLive server is warm and reachable, evicting other GPU workers first."""
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.healthy():
            self.sleeping = False
            return

        if self.config.endpoint_url:
            raise H3Error(
                f"Remote AmphionLive server is not reachable at {self.config.endpoint_url}. "
                "Start the AmphionLive server (or clear Endpoint URL to run managed local AmphionLive on Linux) and retry."
            )

        with self._lock:
            if self.healthy():
                return
            if os.name != "posix":
                raise H3Error(
                    f"Managed local amphion_live requires Linux; configure a remote AmphionLive URL "
                    f"(e.g. ws://host:{AMPHION_DEFAULT_PORT}) to render from this host."
                )

            if evict_others:
                report("Freeing VRAM from ComfyUI, Voice Design, Drama 3, and Breeze-TTS-2 before loading AmphionLive")
                free_gpu()
                audio_tools.stop()
                from h3_app.audio.serving import omni_client as breeze_omni
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()
                breeze_omni.release_breeze_for_job("podcast_haru")

            logs_dir = (self.runtime.output_dir / "podcast_serving").resolve()
            logs_dir.mkdir(parents=True, exist_ok=True)
            setup_log = logs_dir / f"amphionlive-setup-{time.strftime('%Y%m%d-%H%M%S')}.log"
            report("Preparing AmphionLive-1.0 environment")
            venv = prepare_amphionlive_env(self.runtime, setup_log, report=report)
            python_bin = venv / "bin" / "python"
            if not python_bin.is_file():
                raise H3Error(f"AmphionLive Python interpreter not found at {python_bin}.")

            ckpt_dir, encoder_nemo, talker_dir = ensure_amphion_assets_local(
                self.config.model_path,
                self.runtime.comfy_dir / "models",
                token=hf_token,
                log=report,
            )
            config_yaml = write_amphion_model_yaml(
                logs_dir / f"amphionlive-model-{self.config.port}.yaml",
                encoder_path=encoder_nemo,
                talker_path=talker_dir,
            )
            clones_dir = logs_dir / "voice-clones"
            clones_dir.mkdir(parents=True, exist_ok=True)

            mem = gpu_runtime.gpu_memory()
            gpu_total_gib = round(mem[1] / 1024.0, 1) if mem else None
            talker_quant = _select_talker_quantization(self.config.model_path, gpu_total_gib)
            max_sessions = max(4, int(os.getenv("H3_PODCAST_AMPHION_MAX_SESSIONS", "8") or "8"))
            batched_dots, batched_dit, dit_rows = _select_batched_talker_options(
                self.config.model_path,
                gpu_total_gib,
                max_sessions=max_sessions,
                max_slots=self.config.max_model_len,
                talker_quant=talker_quant,
            )
            cmd = amphion_serve_command(
                python_bin,
                checkpoint_dir=ckpt_dir,
                config_yaml=config_yaml,
                port=self.config.port,
                max_sessions=max_sessions,
                max_slots=self.config.max_model_len,
                model_path=self.config.model_path,
                talker_quantization=talker_quant,
                batched_dots=batched_dots,
                batched_dit=batched_dit,
                dit_rows=dit_rows,
                clones_dir=clones_dir,
            )

            env = _amphion_env(venv)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            if hf_token:
                env["HF_TOKEN"] = hf_token

            self.log_path = logs_dir / f"amphionlive-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("ab", buffering=0)
            serving_cwd = amphionlive_src_dir(venv) / "model_serving"

            model_label = self.config.model_path.rsplit("/", 1)[-1] or "AmphionLive"
            print(f"[podcast:amphion] Launching: {' '.join(cmd)}", flush=True)
            print(f"[podcast:amphion] Server log: {self.log_path}", flush=True)
            report(f"Starting amphion_live {model_label} on port {self.config.port}…")
            self.process = subprocess.Popen(
                cmd,
                cwd=str(serving_cwd) if serving_cwd.is_dir() else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            started = time.monotonic()
            last_console_report = 0.0
            deadline = started + max(300.0, float(AMPHION_STAGE_INIT_TIMEOUT_S))
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    tail = self.startup_error_excerpt(60)
                    raise H3Error(
                        f"amphion_live {model_label} server exited early (code {self.process.returncode}).\n"
                        f"Log ({self.log_path}):\n{tail}"
                    )
                if self.healthy(timeout=1.5):
                    self.sleeping = False
                    gpu_runtime.persist_caches()
                    elapsed = time.monotonic() - started
                    print(
                        f"[podcast:amphion] {model_label} ready after {elapsed:.0f}s at ws://127.0.0.1:{self.config.port}",
                        flush=True,
                    )
                    report(f"amphion_live {model_label} ready after {elapsed:.0f}s")
                    return
                elapsed = time.monotonic() - started
                latest = self.last_log_line()
                msg = (
                    f"Starting amphion_live {model_label} ({elapsed:.0f}s): {latest}"
                    if latest
                    else f"Starting amphion_live {model_label} ({elapsed:.0f}s)…"
                )
                report(msg)
                if elapsed - last_console_report >= 15.0:
                    print(f"[podcast:amphion] {msg}", flush=True)
                    last_console_report = elapsed
                time.sleep(_STARTUP_POLL_SECONDS)

            self.stop()
            raise H3Error(f"Timed out waiting for amphion_live {model_label} server.\n{self.log_tail(30)}")

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        """AmphionLive has no Level-1 sleep mode; stop the managed server cleanly to reclaim VRAM."""
        with self._lock:
            if self.running():
                self.stop()
                report("Stopped managed amphion_live server and freed VRAM (weights stay cached on disk)")
                return True
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        del report
        return False

    def stop(self) -> None:
        from . import haru_serving

        with self._lock:
            proc = self.process
            self.process = None
            self.sleeping = False
            haru_serving._invalidate_health_cache(self.config.base_url)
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
                    _wait_process_group_gone(pgid, grace_s=10.0, kill_wait_s=5.0)
                if not self.config.endpoint_url:
                    _wait_local_port_closed(self.config.port, timeout_s=5.0)
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None
