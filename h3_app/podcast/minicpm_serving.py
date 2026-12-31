"""Managed MiniCPM-o 5.5 (`minicpm_o`) omni full-duplex serving on unified `h3-serve`.

Connects Podcast Studio (batch chapters + Live Studio) and Virtual Hosts (1-on-1
interactive audio + 1 FPS vision + runtime beats) to our native zero-ONNX PyTorch
`MiniCPMOmniRunner` hosted in unified `h3-serve`.

Default checkpoint: ``Xylolabs/MiniCPM-o-5_5-NVFP4`` (ModelOpt mixed NVFP4 + FP8,
~25.5 GB on disk / ~30 GiB VRAM, includes `assets/token2wav_causal_vocoder/`).
Also supports ``prithivMLmods/MiniCPM-o-5_5-NVFP4``, ``tuevuong/MiniCPM-o-5.5-NVFP4``,
and BF16 ``openbmb/MiniCPM-o-5_5``.
"""

from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np
import requests

from h3_app import gpu_runtime
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from .schema import (
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    MINICPM_CONTEXT_RANGE,
    MINICPM_DEFAULT_CONTEXT,
    MINICPM_DEFAULT_MODEL,
    MINICPM_DEFAULT_PORT,
    SAMPLE_RATE_NATIVE,
    clamp,
    normalize_minicpm_context_tokens,
)

MINICPM_BACKEND = "minicpm_o"
MINICPM_INPUT_SR = 16000
MINICPM_OUTPUT_SR = 24000
MINICPM_FIRST_UNIT_SAMPLES_16K = 16480     # 1030 ms aligned to hop=160
MINICPM_UNIT_SAMPLES_16K = 16000           # 1000 ms


def resample_audio_np(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1-D or 2-D ``(C, T)`` float32 audio without requiring PyTorch."""
    arr = np.asarray(audio, dtype=np.float32)
    if src_sr == dst_sr or arr.size == 0:
        return arr
    from scipy.signal import resample_poly

    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    if arr.ndim == 1:
        return resample_poly(arr, up, down).astype(np.float32, copy=False)
    channels = [resample_poly(arr[c], up, down).astype(np.float32, copy=False) for c in range(arr.shape[0])]
    return np.stack(channels, axis=0)

MINICPM_NVFP4_XYLOLABS_REPO = "Xylolabs/MiniCPM-o-5_5-NVFP4"
MINICPM_NVFP4_PRITHIV_REPO = "prithivMLmods/MiniCPM-o-5_5-NVFP4"
MINICPM_NVFP4_TUEVUONG_REPO = "tuevuong/MiniCPM-o-5.5-NVFP4"
MINICPM_BF16_REPO = "openbmb/MiniCPM-o-5_5"

MINICPM_MODEL_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": MINICPM_NVFP4_XYLOLABS_REPO,
        "label": "MiniCPM-o 5.5 NVFP4 · Xylolabs Mixed (1 GPU · ~30 GiB · Vision + Audio · Recommended)",
    },
    {
        "id": MINICPM_NVFP4_PRITHIV_REPO,
        "label": "MiniCPM-o 5.5 NVFP4 · prithivMLmods (1 GPU · ~30 GiB · Vision + Audio)",
    },
    {
        "id": MINICPM_NVFP4_TUEVUONG_REPO,
        "label": "MiniCPM-o 5.5 NVFP4 · tuevuong (1 GPU · ~30 GiB · Vision + Audio)",
    },
    {
        "id": MINICPM_BF16_REPO,
        "label": "MiniCPM-o 5.5 BF16 · Official (96 GB+ GPU · ~76 GiB · Vision + Audio)",
    },
)

MINICPM_CONTEXT_OPTIONS: tuple[dict[str, Any], ...] = (
    {"tokens": 8192, "label": "8K tokens (~3 min omni · compact)"},
    {"tokens": 16384, "label": "16K tokens (~6 min omni · default)"},
    {"tokens": 32768, "label": "32K tokens (~12 min omni · 48–96 GB GPU)"},
    {"tokens": 65536, "label": "64K tokens (~24 min omni · H200 / B200 / B300)"},
)

_ACTIVE_MINICPM_H3_SERVE_URL: str | None = None
_MINICPM_URL_LOCK = threading.Lock()


def _set_active_minicpm_h3_serve_url(url: str | None) -> None:
    global _ACTIVE_MINICPM_H3_SERVE_URL
    with _MINICPM_URL_LOCK:
        _ACTIVE_MINICPM_H3_SERVE_URL = url.rstrip("/") if url else None


def active_minicpm_h3_serve_url() -> str | None:
    with _MINICPM_URL_LOCK:
        return _ACTIVE_MINICPM_H3_SERVE_URL


def is_nvfp4_minicpm_model(model_path: str | None) -> bool:
    low = str(model_path or MINICPM_DEFAULT_MODEL).strip().lower()
    return "nvfp4" in low or "fp4" in low


def estimated_minicpm_vram_gib(
    model_path: str | None = None,
    *,
    context_tokens: int = MINICPM_DEFAULT_CONTEXT,
    max_sessions: int = 4,
) -> float:
    base = 29.5 if is_nvfp4_minicpm_model(model_path) else 76.0
    # 10 full-attention layers * 2 KV heads * 256 head_dim * 2 (K+V) * 2 bytes = ~20 KiB/tok/session
    kv_gib = (max(4096, int(context_tokens)) * max(1, int(max_sessions)) * 20480.0) / float(1024**3)
    return round(base + kv_gib, 1)


def minicpm_gpu_peak_context_tokens(gpu_total_gib: float | None = None) -> int:
    if gpu_total_gib is None:
        mem = gpu_runtime.gpu_memory()
        gpu_total_gib = (mem[1] / 1024.0) if mem else None
    if not gpu_total_gib:
        return 32768
    if gpu_total_gib >= 130.0:
        return 65536
    if gpu_total_gib >= 44.0:
        return 32768
    return 16384


def effective_minicpm_context_tokens(
    requested: Any,
    *,
    gpu_total_gib: float | None = None,
    remote: bool = False,
) -> int:
    val = normalize_minicpm_context_tokens(requested, default=MINICPM_DEFAULT_CONTEXT)
    if remote:
        return val
    peak = minicpm_gpu_peak_context_tokens(gpu_total_gib)
    return max(MINICPM_CONTEXT_RANGE[0], min(peak, val))


def minicpm_models_root(models_root: Path | None = None) -> Path:
    if models_root is not None:
        return Path(models_root) / "minicpm_o_serving"
    env_dir = os.getenv("H3_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "minicpm_o_serving"
    return Path.cwd() / "h3" / "ComfyUI" / "models" / "minicpm_o_serving"


def _has_complete_minicpm_dir(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    if not (folder / "config.json").is_file():
        return False
    has_weights = (
        (folder / "model.safetensors").is_file()
        or (folder / "model.safetensors.index.json").is_file()
        or any(folder.glob("*.safetensors"))
    )
    has_vocoder = (
        (folder / "assets" / "token2wav_causal_vocoder" / "flow.pt").is_file()
        or (folder / "assets" / "token2wav" / "flow.pt").is_file()
    )
    return bool(has_weights and has_vocoder)


def ensure_minicpm_checkpoint_local(
    model_path: str | None = None,
    models_root: Path | None = None,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Resolve a local MiniCPM-o 5.5 checkpoint dir or download it from Hugging Face."""
    raw = str(model_path or MINICPM_DEFAULT_MODEL).strip() or MINICPM_DEFAULT_MODEL
    direct = Path(raw).expanduser()
    if _has_complete_minicpm_dir(direct):
        return direct.resolve()

    root = minicpm_models_root(models_root)
    slug = raw.replace("/", "--")
    target = root / slug
    marker = target / ".h3-complete"
    if marker.is_file() and _has_complete_minicpm_dir(target):
        return target.resolve()

    if "/" not in raw:
        raise H3Error(f"MiniCPM-o 5.5 checkpoint directory not found or incomplete: {raw}")

    root.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {raw} (including Token2wav vocoder assets)…")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=raw,
        local_dir=str(target),
        token=token or os.getenv("HF_TOKEN") or None,
    )
    if not _has_complete_minicpm_dir(target):
        raise H3Error(
            f"Downloaded {raw} into {target}, but MiniCPM-o 5.5 weights or "
            "assets/token2wav_causal_vocoder/flow.pt are missing."
        )
    marker.write_text("ok\n", encoding="utf-8")
    return target.resolve()


def minicpm_http_base_url(endpoint_url: str, port: int = MINICPM_DEFAULT_PORT) -> str:
    raw = str(endpoint_url or "").strip()
    if raw:
        parsed = urlsplit(raw)
        if parsed.scheme in {"ws", "wss"}:
            scheme = "https" if parsed.scheme == "wss" else "http"
            return urlunsplit((scheme, parsed.netloc, parsed.path, "", "")).rstrip("/")
        return raw.rstrip("/")
    active = active_minicpm_h3_serve_url()
    if active:
        return active
    return f"http://127.0.0.1:{int(port or MINICPM_DEFAULT_PORT)}"


def minicpm_ws_urls(endpoint_url: str, port: int = MINICPM_DEFAULT_PORT, model_path: str = "") -> tuple[str, ...]:
    base = minicpm_http_base_url(endpoint_url, port)
    parsed = urlsplit(base)
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    root = urlunsplit((ws_scheme, parsed.netloc, "", "", ""))
    q = f"?model={quote(model_path, safe='')}" if model_path else ""
    return (f"{root}/v1/realtime{q}", f"{root}/ws/minicpmo{q}")


# =============================================================================
# Prompt Compilation & Kickoff Formatting
# =============================================================================


def compile_minicpm_instructions(card: dict[str, Any]) -> str:
    """Compile a concise, expressive full-duplex system prompt from a Podcast Studio host card."""
    name = str(card.get("name") or "Host").strip()
    partner = str(card.get("partner") or card.get("partner_name") or "your co-host").strip()
    style = str(card.get("speaking_style") or card.get("style") or "").strip()
    topic = str(card.get("topic") or card.get("chapter_topic") or "").strip()
    context = str(card.get("context") or card.get("scene_brief") or card.get("notes") or "").strip()
    lang = str(card.get("language") or "en").strip().lower()

    parts = [
        f"You are {name}, co-hosting a lively, natural full-duplex spoken podcast with {partner}.",
    ]
    if style:
        parts.append(f"Persona & speaking style: {style}")
    if topic:
        parts.append(f"Current episode topic: {topic}")
    if context:
        parts.append(f"Context & direction: {context}")
    if lang == "zh":
        parts.append("请全程使用自然口语化的中文交流，像真实播客主播一样短句互动，不要念稿，不要输出舞台指令。")
    elif lang == "ja":
        parts.append("自然な日本語の会話調で話してください。台本読みやト書きは禁止です。")
    elif lang == "ko":
        parts.append("자연스러운 한국어 구어체로 대화하세요. 지문이나 괄호 연출을 읽지 마세요.")
    else:
        parts.append(
            "Speak naturally in crisp, conversational turns (1–3 sentences per turn), react spontaneously to "
            f"{partner}, and never read stage directions or bracketed tags aloud."
        )
    parts.append(
        "Listen attentively when the other speaker is talking; respond naturally when they pause or finish a thought."
    )
    return "\n".join(parts)


def format_minicpm_beat_cue(
    beat: dict[str, Any],
    *,
    speaker_name: str,
    partner_name: str,
    language: str = "en",
) -> str:
    text = str(beat.get("text") or "").strip()
    cue = str(beat.get("cue") or "").strip()
    body = f"({cue}) {text}".strip() if (cue and text) else (text or cue)
    if not body:
        return ""
    lang = str(language or "en").strip().lower()
    if lang == "zh":
        return f"[导播提示：请{speaker_name}自然地向{partner_name}聊起：{body}]"
    return f"[Director cue for {speaker_name} to bring up naturally with {partner_name}: {body}]"


# =============================================================================
# Sync WebSocket Client (`MiniCPMSessionStream`)
# =============================================================================


def _open_ws(urls: tuple[str, ...], *, timeout: float = 60.0):
    import websocket

    last_err: Exception | None = None
    for url in urls:
        try:
            ws = websocket.create_connection(url, timeout=timeout)
            return ws
        except Exception as exc:
            last_err = exc
    raise H3Error(f"Could not connect to MiniCPM-o WebSocket ({urls}): {last_err}")


class MiniCPMSessionStream:
    """Synchronous WebSocket wrapper over one `MiniCPMOmniRunner` full-duplex session."""

    def __init__(self, ws: Any, *, label: str = "minicpm") -> None:
        self._ws = ws
        self.label = label
        self._lock = threading.Lock()
        self.closed = False
        self.in_reply = False
        self.unit_index = 0
        self._queued_texts: list[str] = []
        self._queued_frames: list[str] = []

    @classmethod
    def open(
        cls,
        ws_urls: tuple[str, ...],
        *,
        instructions: str,
        ref_audio_b64: str = "",
        speak_threshold: float = 0.3,
        force_listen_count: int = 0,
        temperature: float = 0.7,
        top_k: int = 100,
        top_p: float = 0.8,
        tts_temperature: float = 0.8,
        max_new_speak_tokens: int = 20,
        max_slice_nums: int = 1,
        label: str = "minicpm",
        timeout: float = 120.0,
    ) -> "MiniCPMSessionStream":
        ws = _open_ws(ws_urls, timeout=timeout)
        try:
            # Expect session.created
            created = json.loads(ws.recv())
            if created.get("type") == "error":
                raise H3Error(f"MiniCPM-o session creation failed: {created}")
            start_payload: dict[str, Any] = {
                "type": "session.start",
                "instructions": instructions,
                "speak_threshold": float(speak_threshold),
                "force_listen_count": int(force_listen_count),
                "temperature": float(temperature),
                "top_k": int(top_k),
                "top_p": float(top_p),
                "tts_temperature": float(tts_temperature),
                "max_new_speak_tokens": int(max_new_speak_tokens),
                "max_slice_nums": int(max_slice_nums),
                "generate_audio": True,
            }
            if ref_audio_b64:
                start_payload["ref_audio_b64"] = ref_audio_b64
            ws.send(json.dumps(start_payload, ensure_ascii=False))
            while True:
                msg = json.loads(ws.recv())
                mtype = msg.get("type")
                if mtype == "session.updated":
                    break
                if mtype == "error":
                    raise H3Error(f"MiniCPM-o session.start error: {msg}")
        except Exception:
            try:
                ws.close()
            except Exception:
                pass
            raise
        return cls(ws, label=label)

    def queue_text(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean:
            with self._lock:
                self._queued_texts.append(clean)

    def queue_video_frame(self, jpeg_b64: str) -> None:
        clean = str(jpeg_b64 or "").strip()
        if clean:
            with self._lock:
                self._queued_frames.append(clean)
                if len(self._queued_frames) > 2:
                    self._queued_frames = self._queued_frames[-2:]

    def step_unit(
        self,
        audio_16k: np.ndarray | None,
        *,
        frames: list[str] | None = None,
        text_list: list[str] | None = None,
        force_listen: bool | None = None,
        speak_threshold: float | None = None,
    ) -> tuple[np.ndarray, str, dict[str, Any]]:
        if self.closed or self._ws is None:
            raise H3Error(f"MiniCPM-o session '{self.label}' is closed.")

        with self._lock:
            all_texts = list(self._queued_texts)
            self._queued_texts.clear()
            if text_list:
                all_texts.extend(str(x) for x in text_list if str(x).strip())
            all_frames = list(self._queued_frames)
            self._queued_frames.clear()
            if frames:
                all_frames.extend(frames)

            payload: dict[str, Any] = {"type": "unit.step", "sample_rate": MINICPM_INPUT_SR}
            if audio_16k is not None and len(audio_16k) > 0:
                pcm16 = (np.clip(np.asarray(audio_16k, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
                payload["audio"] = base64.b64encode(pcm16.tobytes()).decode("ascii")
            if all_frames:
                payload["frames"] = all_frames
            if all_texts:
                payload["text_list"] = all_texts
            if force_listen is not None:
                payload["force_listen"] = bool(force_listen)
            if speak_threshold is not None:
                payload["speak_threshold"] = float(speak_threshold)

            self._ws.send(json.dumps(payload, ensure_ascii=False))
            audio_chunks: list[np.ndarray] = []
            text_parts: list[str] = []
            unit_meta: dict[str, Any] = {}
            while True:
                msg = json.loads(self._ws.recv())
                mtype = msg.get("type")
                if mtype == "response.output_audio.delta":
                    b64 = msg.get("delta") or ""
                    if b64:
                        arr = np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(np.float32) / 32768.0
                        audio_chunks.append(arr)
                elif mtype == "response.output_audio_transcript.delta":
                    delta = str(msg.get("delta") or "")
                    if delta:
                        text_parts.append(delta)
                elif mtype == "unit.done":
                    unit_meta = msg
                    if not audio_chunks and msg.get("audio_b64"):
                        arr = np.frombuffer(base64.b64decode(msg["audio_b64"]), dtype="<i2").astype(np.float32) / 32768.0
                        audio_chunks.append(arr)
                    break
                elif mtype == "error":
                    raise H3Error(f"MiniCPM-o unit.step failed ({self.label}): {msg}")

        self.unit_index = int(unit_meta.get("unit_index") or (self.unit_index + 1))
        is_listen = bool(unit_meta.get("is_listen", True))
        end_of_turn = bool(unit_meta.get("end_of_turn", False))
        self.in_reply = (not is_listen) and (not end_of_turn)
        wav = np.concatenate(audio_chunks, axis=0) if audio_chunks else np.zeros(0, dtype=np.float32)
        txt = "".join(text_parts) if text_parts else str(unit_meta.get("text") or "")
        return wav, txt, unit_meta

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                ws.send(json.dumps({"type": "session.close"}))
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass


# =============================================================================
# Dual-Host Podcast Bridge (`MiniCPMDuplexPair`)
# =============================================================================


class MiniCPMDuplexPair:
    """Cross-wired dual-host full-duplex bridge implementing H3's `DuplexTick` interface."""

    def __init__(
        self,
        stream_a: MiniCPMSessionStream,
        stream_b: MiniCPMSessionStream,
        *,
        speak_first_a: bool = True,
        backchannel_a: str = "mid",
        backchannel_b: str = "mid",
        pace_realtime: bool = False,
        step_pace_s: float | None = None,
    ) -> None:
        self._stream_a: MiniCPMSessionStream | None = stream_a
        self._stream_b: MiniCPMSessionStream | None = stream_b
        self._speak_first_a = bool(speak_first_a)
        self._bc_a = str(backchannel_a or "mid").strip().lower()
        self._bc_b = str(backchannel_b or "mid").strip().lower()
        self._pace_realtime = bool(pace_realtime)
        # LiveSimulatorRunner paces its own 7.5 Hz loop; only sleep inside step() when explicitly requested.
        self._step_pace_s = max(0.0, float(step_pace_s)) if step_pace_s is not None else 0.0
        self._next_wall = time.monotonic()

        self._in_a_16k = np.zeros(0, dtype=np.float32)
        self._in_b_16k = np.zeros(0, dtype=np.float32)
        self._out_a = np.zeros(0, dtype=np.float32)
        self._out_b = np.zeros(0, dtype=np.float32)
        self._text_q_a: deque[str] = deque()
        self._text_q_b: deque[str] = deque()
        self._last_txt_a: str = ""
        self._last_txt_b: str = ""
        self._unit_count = 0
        self._silent_units = 0
        self._last_a_speaking = False
        self._last_b_speaking = False
        self._last_unit_wav_a = np.zeros(MINICPM_OUTPUT_SR, dtype=np.float32)
        self._last_unit_wav_b = np.zeros(MINICPM_OUTPUT_SR, dtype=np.float32)
        self._io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="minicpm-io")
        self._prefetch_pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="minicpm-prefetch")
            if self._pace_realtime
            else None
        )
        self._prefetch_fut: Future[tuple[np.ndarray, str, dict[str, Any], np.ndarray, str, dict[str, Any]]] | None = None

    @staticmethod
    def _overlap_threshold(bc_level: str) -> float:
        if bc_level == "low":
            return 0.58
        if bc_level == "high":
            return 0.28
        return 0.42

    @classmethod
    def open(
        cls,
        config: Any,
        *,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        ref_a_b64: str = "",
        ref_b_b64: str = "",
        speak_first_a: bool = True,
        guidance_scale: float = 1.7,
        temperature_delta: float = 0.0,
        kickoff_text_override: str = "",
        pace_realtime: bool = False,
        step_pace_s: float | None = None,
        label_prefix: str = "minicpm",
        timeout: float = 120.0,
        **_extra: Any,
    ) -> tuple["MiniCPMDuplexPair", Any]:
        from .haru_serving import DuplexTick

        ws_urls = minicpm_ws_urls(
            getattr(config, "endpoint_url", ""),
            getattr(config, "port", MINICPM_DEFAULT_PORT),
            getattr(config, "model_path", MINICPM_DEFAULT_MODEL),
        )
        g = clamp(float(guidance_scale), *GUIDANCE_RANGE)
        temp = round(clamp(0.74 - (g - 1.7) * 0.1 + float(temperature_delta), 0.55, 0.95), 2)

        stream_a = MiniCPMSessionStream.open(
            ws_urls,
            instructions=compile_minicpm_instructions(card_a),
            ref_audio_b64=ref_a_b64,
            speak_threshold=0.25 if speak_first_a else 0.35,
            force_listen_count=0 if speak_first_a else 1,
            temperature=temp,
            label=f"{label_prefix}_a",
            timeout=timeout,
        )
        try:
            stream_b = MiniCPMSessionStream.open(
                ws_urls,
                instructions=compile_minicpm_instructions(card_b),
                ref_audio_b64=ref_b_b64,
                speak_threshold=0.35 if speak_first_a else 0.25,
                force_listen_count=1 if speak_first_a else 0,
                temperature=temp,
                label=f"{label_prefix}_b",
                timeout=timeout,
            )
        except Exception:
            stream_a.close()
            raise

        pair = cls(
            stream_a,
            stream_b,
            speak_first_a=speak_first_a,
            backchannel_a=str(card_a.get("backchannel_level") or "mid"),
            backchannel_b=str(card_b.get("backchannel_level") or "mid"),
            pace_realtime=pace_realtime,
            step_pace_s=step_pace_s,
        )
        lead_stream = stream_a if speak_first_a else stream_b
        lead_card = card_a if speak_first_a else card_b
        lead_name = str(lead_card.get("name") or ("Host A" if speak_first_a else "Host B")).strip()
        partner_name = str(lead_card.get("partner") or lead_card.get("partner_name") or "your co-host").strip()
        kickoff = str(kickoff_text_override or "").strip() or (
            f"[Start the podcast now as {lead_name}, opening the conversation naturally with {partner_name}.]"
        )
        lead_stream.queue_text(kickoff)

        # Prime unit 0 with 1.03 s quiet studio room tone so the opener begins cleanly on tick 0
        pair._run_duplex_unit(
            np.zeros(MINICPM_FIRST_UNIT_SAMPLES_16K, dtype=np.float32),
            np.zeros(MINICPM_FIRST_UNIT_SAMPLES_16K, dtype=np.float32),
        )
        if pace_realtime:
            pair._schedule_prefetch()
        silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        tick0 = pair.step(silence, silence, tick_label="frame 0")
        if not isinstance(tick0, DuplexTick):
            tick0 = DuplexTick(*tick0)
        return pair, tick0

    def _next_unit_controls(self) -> tuple[bool | None, float, bool | None, float]:
        if self._unit_count == 0:
            th_a = 0.05 if self._speak_first_a else 0.90
            th_b = 0.90 if self._speak_first_a else 0.05
            return (not self._speak_first_a), th_a, self._speak_first_a, th_b
        if self._silent_units >= 1:
            return None, 0.14, None, 0.14
        th_a = self._overlap_threshold(self._bc_a) if self._last_b_speaking else 0.28
        th_b = self._overlap_threshold(self._bc_b) if self._last_a_speaking else 0.28
        return None, th_a, None, th_b

    def _dispatch_unit(
        self,
        in_a_16k: np.ndarray,
        in_b_16k: np.ndarray,
        *,
        fl_a: bool | None,
        th_a: float,
        fl_b: bool | None,
        th_b: float,
    ) -> tuple[np.ndarray, str, dict[str, Any], np.ndarray, str, dict[str, Any]]:
        stream_a = self._stream_a
        stream_b = self._stream_b
        if stream_a is None or stream_b is None:
            raise H3Error("MiniCPM-o duplex pair is closed.")
        # Dispatch both WebSocket requests concurrently so JSON/base64/STFT CPU work overlaps across hosts.
        fut_a = self._io_pool.submit(stream_a.step_unit, in_a_16k, force_listen=fl_a, speak_threshold=th_a)
        fut_b = self._io_pool.submit(stream_b.step_unit, in_b_16k, force_listen=fl_b, speak_threshold=th_b)
        wav_a, txt_a, meta_a = fut_a.result()
        wav_b, txt_b, meta_b = fut_b.result()
        return wav_a, txt_a, meta_a, wav_b, txt_b, meta_b

    def _commit_unit(
        self,
        wav_a: np.ndarray,
        txt_a: str,
        meta_a: dict[str, Any],
        wav_b: np.ndarray,
        txt_b: str,
        meta_b: dict[str, Any],
    ) -> None:
        a_spoken = not bool(meta_a.get("is_listen", True))
        b_spoken = not bool(meta_b.get("is_listen", True))
        self._last_a_speaking = a_spoken and not bool(meta_a.get("end_of_turn", False))
        self._last_b_speaking = b_spoken and not bool(meta_b.get("end_of_turn", False))
        if not a_spoken and not b_spoken:
            self._silent_units += 1
        else:
            self._silent_units = 0

        # Ensure at least ~1.0s of 24kHz audio per unit so 7.5 Hz ticks stay synchronized
        if wav_a.size == 0:
            wav_a = np.zeros(MINICPM_OUTPUT_SR, dtype=np.float32)
        if wav_b.size == 0:
            wav_b = np.zeros(MINICPM_OUTPUT_SR, dtype=np.float32)
        self._last_unit_wav_a = wav_a
        self._last_unit_wav_b = wav_b
        self._out_a = np.concatenate([self._out_a, wav_a]) if self._out_a.size else wav_a.copy()
        self._out_b = np.concatenate([self._out_b, wav_b]) if self._out_b.size else wav_b.copy()
        if txt_a:
            if (
                self._last_txt_a
                and not self._last_txt_a[-1].isspace()
                and not txt_a[0].isspace()
                and self._last_txt_a[-1] in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.!?;:,)]}\"'"
                and txt_a[0].isascii()
                and txt_a[0].isalnum()
            ):
                txt_a = " " + txt_a
            self._last_txt_a = txt_a
            self._text_q_a.append(txt_a)
        if txt_b:
            if (
                self._last_txt_b
                and not self._last_txt_b[-1].isspace()
                and not txt_b[0].isspace()
                and self._last_txt_b[-1] in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.!?;:,)]}\"'"
                and txt_b[0].isascii()
                and txt_b[0].isalnum()
            ):
                txt_b = " " + txt_b
            self._last_txt_b = txt_b
            self._text_q_b.append(txt_b)
        self._unit_count += 1

    def _run_duplex_unit(self, in_a_16k: np.ndarray, in_b_16k: np.ndarray) -> None:
        fl_a, th_a, fl_b, th_b = self._next_unit_controls()
        res = self._dispatch_unit(in_a_16k, in_b_16k, fl_a=fl_a, th_a=th_a, fl_b=fl_b, th_b=th_b)
        self._commit_unit(*res)

    def _schedule_prefetch(self) -> None:
        """Prefetch the next 1 s duplex unit in the background while the current 1 s streams out at 7.5 Hz."""
        if self._prefetch_pool is None or self._prefetch_fut is not None:
            return
        if self._stream_a is None or self._stream_b is None:
            return
        need = MINICPM_UNIT_SAMPLES_16K
        # Cross-wire: Host A hears Host B's last unit output; Host B hears Host A's last unit output.
        in_a = resample_audio_np(self._last_unit_wav_b, SAMPLE_RATE_NATIVE, MINICPM_INPUT_SR)[:need]
        in_b = resample_audio_np(self._last_unit_wav_a, SAMPLE_RATE_NATIVE, MINICPM_INPUT_SR)[:need]
        if in_a.size < need:
            in_a = np.pad(in_a, (0, need - in_a.size))
        if in_b.size < need:
            in_b = np.pad(in_b, (0, need - in_b.size))
        fl_a, th_a, fl_b, th_b = self._next_unit_controls()
        self._prefetch_fut = self._prefetch_pool.submit(
            self._dispatch_unit, in_a, in_b, fl_a=fl_a, th_a=th_a, fl_b=fl_b, th_b=th_b
        )

    def step(
        self,
        in_a_24k: np.ndarray,
        in_b_24k: np.ndarray,
        *,
        tick_label: str = "tick",
    ):
        del tick_label
        from .haru_serving import DuplexTick

        if self._stream_a is None or self._stream_b is None:
            raise H3Error("MiniCPM-o duplex pair is closed.")

        if self._step_pace_s > 0.0:
            now = time.monotonic()
            if now < self._next_wall:
                time.sleep(self._next_wall - now)
            self._next_wall += self._step_pace_s
            if time.monotonic() - self._next_wall > 1.0:
                self._next_wall = time.monotonic()

        if self._prefetch_pool is not None:
            # In real-time mode, consume the background-prefetched unit only when the output buffer is low.
            if self._out_a.size < FRAME_SAMPLES or self._out_b.size < FRAME_SAMPLES:
                if self._prefetch_fut is None:
                    self._schedule_prefetch()
                fut = self._prefetch_fut
                self._prefetch_fut = None
                assert fut is not None
                self._commit_unit(*fut.result())
                self._schedule_prefetch()
        else:
            # Resample 24 kHz partner frames to 16 kHz and accumulate until 1 unit (1000 ms) is ready
            a16 = resample_audio_np(np.asarray(in_a_24k, dtype=np.float32), SAMPLE_RATE_NATIVE, MINICPM_INPUT_SR)
            b16 = resample_audio_np(np.asarray(in_b_24k, dtype=np.float32), SAMPLE_RATE_NATIVE, MINICPM_INPUT_SR)
            self._in_a_16k = np.concatenate([self._in_a_16k, a16]) if self._in_a_16k.size else a16
            self._in_b_16k = np.concatenate([self._in_b_16k, b16]) if self._in_b_16k.size else b16

            need = MINICPM_FIRST_UNIT_SAMPLES_16K if self._unit_count == 0 else MINICPM_UNIT_SAMPLES_16K
            if self._out_a.size < FRAME_SAMPLES or self._out_b.size < FRAME_SAMPLES or (
                self._in_a_16k.size >= need and self._in_b_16k.size >= need
            ):
                chunk_a = self._in_a_16k[:need]
                chunk_b = self._in_b_16k[:need]
                self._in_a_16k = self._in_a_16k[len(chunk_a):]
                self._in_b_16k = self._in_b_16k[len(chunk_b):]
                if chunk_a.size < need:
                    chunk_a = np.pad(chunk_a, (0, need - chunk_a.size))
                if chunk_b.size < need:
                    chunk_b = np.pad(chunk_b, (0, need - chunk_b.size))
                self._run_duplex_unit(chunk_a, chunk_b)

        def _pop_frame(buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if buf.size >= FRAME_SAMPLES:
                return buf[:FRAME_SAMPLES].copy(), buf[FRAME_SAMPLES:]
            out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            if buf.size > 0:
                out[: buf.size] = buf
            return out, np.zeros(0, dtype=np.float32)

        frame_a, self._out_a = _pop_frame(self._out_a)
        frame_b, self._out_b = _pop_frame(self._out_b)
        txt_a = self._text_q_a.popleft() if self._text_q_a else ""
        txt_b = self._text_q_b.popleft() if self._text_q_b else ""

        a_voiced = float(np.sqrt(np.mean(frame_a * frame_a))) > 0.004
        b_voiced = float(np.sqrt(np.mean(frame_b * frame_b))) > 0.004
        return DuplexTick(
            frame_a=frame_a,
            frame_b=frame_b,
            text_a=txt_a,
            text_b=txt_b,
            msg_a={"is_pad": not a_voiced, "speaking": a_voiced},
            msg_b={"is_pad": not b_voiced, "speaking": b_voiced},
        )

    def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
        del respond
        target = self._stream_a if role == "host_a" else self._stream_b
        if target is not None:
            target.queue_text(text)

    def send_video_frame(self, role: str, jpeg_b64: str) -> None:
        target = self._stream_a if role == "host_a" else self._stream_b
        if target is not None:
            target.queue_video_frame(jpeg_b64)

    def is_in_reply(self, role: str) -> bool:
        target = self._stream_a if role == "host_a" else self._stream_b
        return bool(target is not None and target.in_reply)

    def close(self) -> None:
        fut = self._prefetch_fut
        self._prefetch_fut = None
        if fut is not None:
            fut.cancel()
        for attr in ("_stream_a", "_stream_b"):
            st = getattr(self, attr, None)
            setattr(self, attr, None)
            if st is not None:
                st.close()
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=False, cancel_futures=True)
            self._prefetch_pool = None
        self._io_pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "MiniCPMDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# =============================================================================
# Managed Server Lifecycle (`ManagedMiniCPMServer` via unified `h3-serve`)
# =============================================================================


class ManagedMiniCPMServer:
    """Manages MiniCPM-o 5.5 inside unified `h3-serve` (or connects to a remote endpoint)."""

    def __init__(self, runtime: RuntimeConfig, config: Any) -> None:
        self.runtime = runtime
        self.config = config
        self.process = None
        self.log_path: Path | None = None
        self.sleeping = False
        self._sleep_enabled = False
        self._h3_serve_url: str | None = None
        self._lock = threading.RLock()

    def running(self) -> bool:
        return self._h3_serve_url is not None

    def healthy(self, timeout: float = 1.0) -> bool:
        if self.sleeping:
            return False
        base = minicpm_http_base_url(self.config.endpoint_url, self.config.port)
        try:
            resp = requests.get(f"{base}/v1/models", timeout=timeout)
            if resp.ok:
                data = resp.json().get("data") or []
                want = str(self.config.model_path or MINICPM_DEFAULT_MODEL).strip()
                for item in data:
                    if item.get("kind") == "minicpm_o" or item.get("id") == want:
                        return True
            resp2 = requests.get(f"{base}/health", timeout=timeout)
            return bool(resp2.ok and self.config.endpoint_url)
        except Exception:
            return False

    def last_log_line(self) -> str:
        return ""

    def log_tail(self, lines: int = 25) -> str:
        if self.log_path is not None:
            try:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                cleaned = [ln for ln in text.splitlines() if ln.strip()]
                if cleaned:
                    return "\n".join(cleaned[-lines:])
            except OSError:
                pass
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
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.sleeping:
            if self._h3_serve_url is not None or self.config.endpoint_url:
                if self.wake(report=report):
                    return
                if self.config.endpoint_url:
                    raise H3Error(f"Could not wake remote MiniCPM-o server at {self.config.endpoint_url}.")
                self.stop()
            else:
                self.sleeping = False

        if self.healthy():
            self.sleeping = False
            return

        if self.config.endpoint_url:
            raise H3Error(
                f"Remote MiniCPM-o 5.5 server is not reachable at {self.config.endpoint_url}. "
                "Start the server (or clear Endpoint URL to run managed local MiniCPM-o 5.5 on h3-serve) and retry."
            )

        with self._lock:
            if self.healthy():
                return
            from h3_app.serve.client import shared_h3_serve

            model_id = str(self.config.model_path or MINICPM_DEFAULT_MODEL).strip() or MINICPM_DEFAULT_MODEL
            ckpt_dir = ensure_minicpm_checkpoint_local(
                model_id,
                self.runtime.comfy_dir / "models",
                token=hf_token,
                log=report,
            )
            max_sessions = max(4, int(os.getenv("H3_PODCAST_MINICPM_MAX_SESSIONS", "4") or "4"))
            max_seq_len = effective_minicpm_context_tokens(self.config.max_model_len)
            est_mib = estimated_minicpm_vram_gib(
                model_id,
                context_tokens=max_seq_len,
                max_sessions=max_sessions,
            ) * 1024.0
            mgr = shared_h3_serve(self.runtime)
            report(f"Loading {model_id} (Vision + Audio + Token2wav) into unified h3-serve…")
            mgr.ensure_model_ready(
                model_id=model_id,
                kind="minicpm_o",
                model_path=ckpt_dir,
                estimated_footprint_mib=est_mib,
                options={
                    "max_sessions": max_sessions,
                    "max_seq_len": max_seq_len,
                    "load_vision": True,
                    "load_tts": True,
                },
                free_gpu=(free_gpu if evict_others else None),
                progress=report,
                require_triton=False,
            )
            self._h3_serve_url = mgr.base_url
            self.log_path = getattr(mgr, "log_path", None)
            _set_active_minicpm_h3_serve_url(mgr.base_url)
            self.sleeping = False
            self._sleep_enabled = getattr(self.config, "sleep_mode", "auto") == "auto"
            gpu_runtime.persist_caches()

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        from . import haru_serving

        with self._lock:
            if self.sleeping:
                return True
            model_id = str(self.config.model_path or MINICPM_DEFAULT_MODEL).strip() or MINICPM_DEFAULT_MODEL
            if self._h3_serve_url is not None and not self.config.endpoint_url:
                from h3_app.serve.client import shared_h3_serve

                mgr = shared_h3_serve(self.runtime)
                if getattr(self.config, "sleep_mode", "auto") == "auto" and self._sleep_enabled:
                    if not mgr.sleep_model(model_id):
                        return False
                    self.sleeping = True
                    haru_serving._invalidate_health_cache(self._h3_serve_url)
                    report("MiniCPM-o 5.5 weights offloaded to pinned host RAM (h3-serve <0.5s wake)")
                    return True
                self.stop()
                report("Unloaded MiniCPM-o 5.5 from h3-serve and freed VRAM (weights stay cached on disk)")
                return True
            if self.config.endpoint_url and getattr(self.config, "sleep_mode", "auto") != "off":
                try:
                    base = minicpm_http_base_url(self.config.endpoint_url, self.config.port)
                    resp = requests.post(f"{base}/sleep", json={"model": model_id, "level": 1}, timeout=180.0)
                    if resp.ok:
                        self.sleeping = True
                        haru_serving._invalidate_health_cache(base)
                        report("Remote MiniCPM-o 5.5 server offloaded to host RAM (sleep mode)")
                        return True
                except requests.RequestException:
                    pass
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        from . import haru_serving

        with self._lock:
            model_id = str(self.config.model_path or MINICPM_DEFAULT_MODEL).strip() or MINICPM_DEFAULT_MODEL
            if self._h3_serve_url is not None:
                from h3_app.serve.client import shared_h3_serve

                if not shared_h3_serve(self.runtime).wake_model(model_id):
                    return False
                self.sleeping = False
                haru_serving._invalidate_health_cache(self._h3_serve_url)
                report("Woke MiniCPM-o 5.5 from pinned host RAM in h3-serve")
                return True
            if self.config.endpoint_url:
                try:
                    base = minicpm_http_base_url(self.config.endpoint_url, self.config.port)
                    resp = requests.post(f"{base}/wake_up", json={"model": model_id}, timeout=180.0)
                    if resp.ok:
                        self.sleeping = False
                        haru_serving._invalidate_health_cache(base)
                        report("Woke remote MiniCPM-o 5.5 server from host RAM")
                        return True
                except requests.RequestException:
                    pass
            return False

    def stop(self) -> None:
        from . import haru_serving

        with self._lock:
            model_id = str(self.config.model_path or MINICPM_DEFAULT_MODEL).strip() or MINICPM_DEFAULT_MODEL
            if self._h3_serve_url is not None:
                old_url = self._h3_serve_url
                self._h3_serve_url = None
                if active_minicpm_h3_serve_url() == old_url:
                    _set_active_minicpm_h3_serve_url(None)
                self.sleeping = False
                self._sleep_enabled = False
                haru_serving._invalidate_health_cache(old_url)
                try:
                    from h3_app.serve.client import shared_h3_serve

                    shared_h3_serve(self.runtime).unload_model(model_id)
                except Exception:
                    pass
                return
            self.sleeping = False
            self._sleep_enabled = False
            haru_serving._invalidate_health_cache(minicpm_http_base_url(self.config.endpoint_url, self.config.port))


__all__ = [
    "MINICPM_BACKEND",
    "MINICPM_BF16_REPO",
    "MINICPM_CONTEXT_OPTIONS",
    "MINICPM_DEFAULT_CONTEXT",
    "MINICPM_DEFAULT_MODEL",
    "MINICPM_DEFAULT_PORT",
    "MINICPM_INPUT_SR",
    "MINICPM_MODEL_PRESETS",
    "MINICPM_NVFP4_PRITHIV_REPO",
    "MINICPM_NVFP4_TUEVUONG_REPO",
    "MINICPM_NVFP4_XYLOLABS_REPO",
    "MINICPM_OUTPUT_SR",
    "ManagedMiniCPMServer",
    "MiniCPMDuplexPair",
    "MiniCPMSessionStream",
    "active_minicpm_h3_serve_url",
    "compile_minicpm_instructions",
    "effective_minicpm_context_tokens",
    "ensure_minicpm_checkpoint_local",
    "estimated_minicpm_vram_gib",
    "format_minicpm_beat_cue",
    "is_nvfp4_minicpm_model",
    "minicpm_gpu_peak_context_tokens",
    "minicpm_http_base_url",
    "minicpm_models_root",
    "minicpm_ws_urls",
]
