"""Cloud Gemini Live (`gemini-live-1` & `gemini-live-duplex-1`) realtime serving.

Provides:
  - ``ManagedGeminiLiveServer``: zero-GPU cloud lifecycle shim compatible with
    ``haru_serving.shared_haru_server`` and VRAM status probes.
  - ``GeminiLiveStream``: thread-safe WebSocket client supporting both:
      * ``gemini_live`` (``gemini-live-1``) over ``BidiGenerateContent``
        (turn-based live audio + 1 FPS vision + mid-session text cues / beats).
      * ``gemini_live_duplex`` (``gemini-live-duplex-1``) over the Live
        Interactions API (``/v1beta/interactions/live`` full-duplex audio +
        1 FPS vision on a continuous timeline).
  - ``GeminiLiveDuplexPair``: dual-host cross-wired pair implementing the exact
    ``DuplexTick`` interface (``open``, ``step``, ``inject_text``, ``is_in_reply``,
    ``close``) shared with ``HaruDuplexPair``, ``AmphionDuplexPair``, and
    ``FishRealtimeDuplexPair`` for Podcast Studio chapters and Live Studio.
"""

from __future__ import annotations

import base64
from collections import deque
import json
import math
import os
import re
import select
import struct
import threading
import time
from typing import Any, Callable
from urllib.parse import urlencode

import numpy as np
import websocket

from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.llm import gemini as gemini_llm

from .schema import (
    FRAME_SAMPLES,
    SAMPLE_RATE_NATIVE,
)
from .speakers import rms

GEMINI_LIVE_BACKEND = "gemini_live"
GEMINI_LIVE_DUPLEX_BACKEND = "gemini_live_duplex"
GEMINI_LIVE_BACKENDS = frozenset({GEMINI_LIVE_BACKEND, GEMINI_LIVE_DUPLEX_BACKEND})

GEMINI_LIVE_DEFAULT_MODEL = "gemini-live-1"
GEMINI_LIVE_DUPLEX_DEFAULT_MODEL = "gemini-live-duplex-1"

GEMINI_BIDI_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
GEMINI_INTERACTIONS_WS_URL = (
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
)

GEMINI_INPUT_SR = 16000
GEMINI_OUTPUT_SR = 24000
GEMINI_MAX_INSTRUCTIONS_CHARS = 8000

GEMINI_LIVE_MODEL_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": GEMINI_LIVE_DEFAULT_MODEL,
        "label": "Gemini Live 1 (Cloud · 70+ langs · Runtime Beats · 1 FPS Vision)",
    },
)

GEMINI_LIVE_DUPLEX_MODEL_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": GEMINI_LIVE_DUPLEX_DEFAULT_MODEL,
        "label": "Gemini Live Duplex 1 (Cloud · Full-Duplex Audio + 1 FPS Vision)",
    },
)

GEMINI_LIVE_VOICES: tuple[dict[str, str], ...] = (
    {"id": "Puck", "label": "Puck · Male · Upbeat, lively (Middle)", "gender": "male", "style": "Upbeat, lively", "pitch": "Middle"},
    {"id": "Kore", "label": "Kore · Female · Firm, strong (Middle)", "gender": "female", "style": "Firm, strong", "pitch": "Middle"},
    {"id": "Charon", "label": "Charon · Male · Informative, calm & professional (Lower)", "gender": "male", "style": "Informative, calm & professional", "pitch": "Lower"},
    {"id": "Aoede", "label": "Aoede · Female · Breezy, relaxed & natural (Middle)", "gender": "female", "style": "Breezy, relaxed & natural", "pitch": "Middle"},
    {"id": "Fenrir", "label": "Fenrir · Male · Excitable, passionate & energetic (Lower-mid)", "gender": "male", "style": "Excitable, passionate & energetic", "pitch": "Lower-middle"},
    {"id": "Leda", "label": "Leda · Female · Youthful, energetic (Higher)", "gender": "female", "style": "Youthful, energetic", "pitch": "Higher"},
    {"id": "Orus", "label": "Orus · Male · Firm, calm & grounded (Lower-mid)", "gender": "male", "style": "Firm, calm & grounded", "pitch": "Lower-middle"},
    {"id": "Zephyr", "label": "Zephyr · Female · Bright, clear (Higher)", "gender": "female", "style": "Bright, clear", "pitch": "Higher"},
    {"id": "Fola", "label": "Fola · Default en-US Live preset", "gender": "default", "style": "Standard default en-US Live preset", "pitch": ""},
)
GEMINI_LIVE_VOICE_IDS: frozenset[str] = frozenset(v["id"] for v in GEMINI_LIVE_VOICES)

_FEMALE_HINT_RE = re.compile(r"\b(female|woman|girl|soprano|alto|feminine|she|her)\b|女", re.IGNORECASE)
_MALE_HINT_RE = re.compile(r"\b(male|man|boy|baritone|tenor|bass|masculine|he|him)\b|男", re.IGNORECASE)


def is_gemini_live_backend(backend: str | None) -> bool:
    return str(backend or "").strip() in GEMINI_LIVE_BACKENDS


def protocol_for_backend(backend: str | None, model_path: str | None = None) -> str:
    """Return ``'interactions'`` for ``gemini_live_duplex`` / ``gemini-live-duplex-1``, else ``'bidi'``."""
    bk = str(backend or "").strip()
    mdl = str(model_path or "").strip().lower()
    if bk == GEMINI_LIVE_DUPLEX_BACKEND or "duplex" in mdl:
        return "interactions"
    return "bidi"


def normalize_gemini_live_model(model_path: str | None, *, backend: str = GEMINI_LIVE_BACKEND) -> str:
    raw = str(model_path or "").strip()
    if raw.startswith("models/"):
        raw = raw[len("models/"):]
    if raw:
        return raw
    return (
        GEMINI_LIVE_DUPLEX_DEFAULT_MODEL
        if backend == GEMINI_LIVE_DUPLEX_BACKEND
        else GEMINI_LIVE_DEFAULT_MODEL
    )


def resolve_gemini_voice(
    voice_hint: str | None = None,
    *,
    gender_hint: str | None = None,
    role: str = "host_a",
    avoid: str = "",
) -> str:
    """Resolve a valid Gemini Live prebuilt voice name from an explicit voice key, gender hint, or role."""
    clean = str(voice_hint or "").strip()
    if clean.lower().startswith("gemini:"):
        clean = clean.split(":", 1)[1].strip()
    for v in GEMINI_LIVE_VOICES:
        if v["id"].lower() == clean.lower():
            return v["id"]

    g = str(gender_hint or "").strip()
    prefer_female = bool(_FEMALE_HINT_RE.search(g))
    prefer_male = bool(_MALE_HINT_RE.search(g)) and not prefer_female
    if not prefer_female and not prefer_male:
        prefer_female = role == "host_b"
        prefer_male = role != "host_b"

    candidates = [
        v["id"]
        for v in GEMINI_LIVE_VOICES
        if (v["gender"] == "female" if prefer_female else v["gender"] == "male")
    ]
    for cid in candidates:
        if cid.lower() != str(avoid or "").strip().lower():
            return cid
    return "Kore" if role == "host_b" else "Puck"


def resolve_gemini_live_api_key(model: str | None = None) -> str:
    """Resolve Gemini API key (System session key -> GEMINI_FREE_API_KEY -> GEMINI_API_KEY)."""
    return gemini_llm.api_key(model=model or GEMINI_LIVE_DEFAULT_MODEL)


def has_gemini_live_api_key(model: str | None = None) -> bool:
    return bool(gemini_llm.resolve_key(model=model or GEMINI_LIVE_DEFAULT_MODEL))


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr == dst_sr:
        return arr
    out_len = max(1, int(round(arr.size * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, arr).astype(np.float32, copy=False)


def float24k_to_pcm16_16k_b64(frame_24k: np.ndarray) -> str:
    """Resample 24 kHz mono float32 frame to 16 kHz PCM16 LE base64 for Gemini Live input."""
    s16k = _resample_linear(frame_24k, SAMPLE_RATE_NATIVE, GEMINI_INPUT_SR)
    clipped = np.clip(s16k, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def pcm16_b64_to_float24k(b64_data: str, *, src_sr: int = GEMINI_OUTPUT_SR) -> np.ndarray:
    if not b64_data:
        return np.zeros(0, dtype=np.float32)
    raw = base64.b64decode(b64_data)
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if src_sr != SAMPLE_RATE_NATIVE:
        arr = _resample_linear(arr, src_sr, SAMPLE_RATE_NATIVE)
    return arr


def _parse_pcm_sample_rate(mime_type: str, default: int = GEMINI_OUTPUT_SR) -> int:
    m = re.search(r"rate=(\d+)", str(mime_type or ""), re.IGNORECASE)
    if m:
        try:
            sr = int(m.group(1))
            if 8000 <= sr <= 48000:
                return sr
        except ValueError:
            pass
    return default


def compile_card_to_gemini_instructions(
    card: dict[str, Any],
    *,
    role: str = "host_a",
    duplex_mode: bool = False,
) -> str:
    """Compile a Podcast render card into concise system instructions for Gemini Live."""
    name = str(card.get("speaker_name") or ("Host A" if role == "host_a" else "Host B")).strip()
    partner = str(card.get("partner_name") or ("Host B" if role == "host_a" else "Host A")).strip()
    lang = str(card.get("language") or "en").strip()
    style = str(card.get("speaking_style") or card.get("persona") or "").strip()
    relationship = str(card.get("relationship") or "").strip()
    situation = str(card.get("situation") or "").strip()
    first = bool(card.get("is_first_speaker", role == "host_a"))

    parts: list[str] = [
        f"You are {name}, co-hosting a live spoken podcast with {partner}.",
        f"Speak naturally in {lang} in 1 to 3 crisp, lively conversational sentences per turn. "
        "Never read stage directions aloud, never say speaker labels, and leave natural space for your co-host.",
    ]
    if duplex_mode:
        parts.append(
            "This is a continuous full-duplex conversation: listen actively, react with brief natural "
            "backchannels when appropriate, and keep exchanges brisk and engaging."
        )
    else:
        parts.append(
            "You may receive silent [Director Cue] messages mid-show—weave them naturally into your "
            "next spoken turn without acknowledging the cue."
        )
    if style:
        parts.append(f"Persona & Speaking Style:\n{style}")
    if relationship:
        parts.append(f"Dynamic with {partner}:\n{relationship}")
    if situation:
        parts.append(f"Episode Context & Beats:\n{situation}")
    if first:
        parts.append(f"You open the conversation directly to {partner}.")
    else:
        parts.append(f"Wait for {partner} to speak first, then react directly.")

    full = "\n\n".join(p for p in parts if p.strip()).strip()
    return full[:GEMINI_MAX_INSTRUCTIONS_CHARS]


# ---------------------------------------------------------------------------
# Managed Cloud Server Shim (compatible with shared_haru_server)
# ---------------------------------------------------------------------------


class ManagedGeminiLiveServer:
    """Zero-GPU cloud lifecycle shim for ``gemini_live`` and ``gemini_live_duplex``."""

    def __init__(self, runtime: Any, config: Any) -> None:
        self.runtime = runtime
        self.config = config
        self.log_path = None
        self.sleeping = False

    def running(self) -> bool:
        return self.healthy()

    def healthy(self, timeout: float = 1.0) -> bool:
        del timeout
        if str(getattr(self.config, "endpoint_url", "") or "").strip():
            return True
        return has_gemini_live_api_key(getattr(self.config, "model_path", None))

    def ensure_ready(
        self,
        free_gpu_fn: Callable[[], None] | None = None,
        *,
        hf_token: str = "",
        report: Callable[[str], None] = lambda _m: None,
    ) -> None:
        del free_gpu_fn, hf_token
        model = normalize_gemini_live_model(
            getattr(self.config, "model_path", ""),
            backend=getattr(self.config, "backend", GEMINI_LIVE_BACKEND),
        )
        if not str(getattr(self.config, "endpoint_url", "") or "").strip():
            resolve_gemini_live_api_key(model)
        report(f"Gemini Live ({model}) cloud API ready.")

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        del report
        return False

    def stop(self) -> None:
        pass

    def log_tail(self, lines: int = 10) -> str:
        del lines
        return "(cloud API)"


# ---------------------------------------------------------------------------
# Low-level WebSocket Stream (BidiGenerateContent & Live Interactions API)
# ---------------------------------------------------------------------------


def _build_bidi_ws_url(endpoint_url: str, api_key: str) -> str:
    base = str(endpoint_url or "").strip() or GEMINI_BIDI_WS_URL
    if "key=" in base or not api_key:
        return base
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}{urlencode({'key': api_key})}"


def _build_interactions_ws_url(endpoint_url: str) -> str:
    return str(endpoint_url or "").strip() or GEMINI_INTERACTIONS_WS_URL


class GeminiLiveStream:
    """Thread-safe WebSocket stream for a single Gemini Live session (``bidi`` or ``interactions``)."""

    def __init__(
        self,
        ws: Any,
        *,
        protocol: str,
        model: str,
        voice_name: str,
        label: str = "gemini_live",
    ) -> None:
        self._ws = ws
        self.protocol = protocol
        self.model = model
        self.voice_name = voice_name
        self._label = label

        self._lock = threading.Lock()
        self._tx_cond = threading.Condition()
        self._tx_queue: deque[str] = deque()
        self._has_real_sock = getattr(ws, "sock", None) is not None and hasattr(ws, "recv_data_frame")
        self._closed = False
        self._error: str | None = None

        self._audio_chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self._pending_host_text: list[str] = []
        self._pending_user_text: list[str] = []
        self._in_reply = False
        self._barge_in_pending = False
        self._requires_reconnection = False

        self._reader = threading.Thread(target=self._io_loop, name=f"gemini-live-io-{label}", daemon=True)
        self._reader.start()

    @classmethod
    def open(
        cls,
        *,
        backend: str = GEMINI_LIVE_BACKEND,
        model_path: str = "",
        endpoint_url: str = "",
        instructions: str = "",
        voice_name: str = "Puck",
        temperature: float = 0.8,
        timeout: float = 30.0,
        label: str = "gemini_live",
    ) -> "GeminiLiveStream":
        model = normalize_gemini_live_model(model_path, backend=backend)
        proto = protocol_for_backend(backend, model)
        key = "" if endpoint_url.strip() else resolve_gemini_live_api_key(model)

        if proto == "interactions":
            url = _build_interactions_ws_url(endpoint_url)
            headers = [f"x-goog-api-key: {key}"] if key else []
            ws = websocket.create_connection(url, header=headers, timeout=timeout)
            ws.settimeout(0.5)
            create_payload: dict[str, Any] = {
                "event_type": "interaction.create",
                "model": model,
                "store": False,
                "system_instruction": instructions,
                "generation_config": {
                    "speech_config": {
                        "voice": {
                            "prebuilt_voice_config": {
                                "voice_name": voice_name,
                            }
                        }
                    },
                    "audio_config": {
                        "input_stream": f"audio/pcm;rate={GEMINI_INPUT_SR}",
                    },
                },
            }
            ws.send(json.dumps(create_payload))
            return cls(ws, protocol=proto, model=model, voice_name=voice_name, label=label)

        # Standard BidiGenerateContent protocol for gemini-live-1
        url = _build_bidi_ws_url(endpoint_url, key)
        ws = websocket.create_connection(url, timeout=timeout)
        setup_payload: dict[str, Any] = {
            "setup": {
                "model": f"models/{model}",
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "temperature": float(temperature),
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {
                                "voiceName": voice_name,
                            }
                        }
                    },
                },
                "systemInstruction": {
                    "parts": [{"text": instructions}],
                },
                "outputAudioTranscription": {},
                "inputAudioTranscription": {},
                "contextWindowCompression": {
                    "slidingWindow": {},
                },
            }
        }
        ws.send(json.dumps(setup_payload))
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            raw = ws.recv()
            if not raw:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if "error" in msg:
                ws.close()
                err = msg["error"]
                detail = err.get("message") if isinstance(err, dict) else str(err)
                raise H3Error(f"Gemini Live setup failed: {detail}")
            if "setupComplete" in msg or "setup_complete" in msg:
                break
        ws.settimeout(0.5)
        return cls(ws, protocol=proto, model=model, voice_name=voice_name, label=label)

    def _send_json(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload)
        if not self._has_real_sock:
            with self._tx_cond:
                if self._closed or self._ws is None:
                    raise H3Error(f"Gemini Live stream ({self._label}) is closed.")
                self._ws.send(raw)
            return
        with self._tx_cond:
            if self._closed or self._ws is None:
                raise H3Error(f"Gemini Live stream ({self._label}) is closed.")
            self._tx_queue.append(raw)
            self._tx_cond.notify()

    @staticmethod
    def _decode_close_frame(data: bytes) -> tuple[int, str]:
        if len(data) >= 2:
            code = int(struct.unpack("!H", data[:2])[0])
            reason = data[2:].decode("utf-8", errors="replace").strip()
            return code, reason
        return 0, ""

    def _drain_tx(self, ws: Any) -> bool:
        """Send all queued outgoing frames on the single I/O thread so SSL sockets are never accessed concurrently."""
        while True:
            with self._tx_cond:
                if not self._tx_queue:
                    return True
                raw = self._tx_queue.popleft()
            try:
                ws.send(raw)
            except Exception as exc:
                with self._lock:
                    if not self._closed and not self._error:
                        self._error = f"Gemini Live send error: {exc}"
                return False

    def _io_loop(self) -> None:
        """Single-threaded I/O loop owning both sends and receives on the underlying SSL WebSocket."""
        ws = self._ws
        if ws is None:
            return
        has_real_sock = getattr(ws, "sock", None) is not None and hasattr(ws, "recv_data_frame")
        if has_real_sock:
            try:
                ws.settimeout(0.05)
            except Exception:
                pass
        while not self._closed:
            ws = self._ws
            if ws is None:
                break
            if not self._drain_tx(ws):
                break

            if has_real_sock:
                sock = getattr(ws, "sock", None)
                if sock is None:
                    break
                # Wait briefly for incoming data, or wake immediately if tx_queue has frames.
                has_pending = getattr(sock, "pending", lambda: 0)() > 0
                if not has_pending:
                    try:
                        readable, _, _ = select.select([sock], [], [], 0.015)
                    except Exception:
                        readable = []
                    if not readable:
                        continue
                try:
                    op, frame = ws.recv_data_frame(control_frame=True)
                except websocket.WebSocketTimeoutException:
                    continue
                except websocket.WebSocketConnectionClosedException as exc:
                    with self._lock:
                        if not self._closed and not self._error:
                            msg = str(exc).strip() or "connection closed"
                            self._error = f"Gemini Live disconnected: {msg}"
                    break
                except Exception as exc:
                    with self._lock:
                        if not self._closed and not self._error:
                            self._error = f"Gemini Live read error: {exc}"
                    break

                if op == websocket.ABNF.OPCODE_PING:
                    try:
                        ws.pong(frame.data)
                    except Exception:
                        pass
                    continue
                if op == websocket.ABNF.OPCODE_PONG:
                    continue
                if op == websocket.ABNF.OPCODE_CLOSE:
                    code, reason = self._decode_close_frame(frame.data or b"")
                    with self._lock:
                        if not self._closed and not self._error:
                            detail = f"code {code}" + (f": {reason}" if reason else "")
                            hint = (
                                " (Free-tier TPM/RPD or concurrent session limit reached)"
                                if code == 1011 or "quota" in reason.lower() or "exhausted" in reason.lower()
                                else ""
                            )
                            self._error = f"Gemini Live closed by server ({detail}){hint}"
                    break
                raw: Any = frame.data
            else:
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except websocket.WebSocketConnectionClosedException as exc:
                    with self._lock:
                        if not self._closed and not self._error:
                            self._error = f"Gemini Live disconnected: {str(exc).strip() or 'connection closed'}"
                    break
                except Exception as exc:
                    with self._lock:
                        if not self._closed and not self._error:
                            self._error = f"Gemini Live read error: {exc}"
                    break

            if not raw:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            self._handle_server_message(msg)

    def _handle_server_message(self, msg: dict[str, Any]) -> None:
        if not isinstance(msg, dict):
            return
        if "error" in msg:
            err = msg["error"]
            detail = err.get("message") if isinstance(err, dict) else str(err)
            with self._lock:
                self._error = f"Gemini Live error: {detail}"
            return

        if self.protocol == "interactions":
            ev = str(msg.get("event_type") or msg.get("type") or "").strip()
            if ev == "output.audio.append":
                b64 = str(msg.get("data") or msg.get("audio") or "")
                sr = _parse_pcm_sample_rate(str(msg.get("mime_type") or ""), GEMINI_OUTPUT_SR)
                arr = pcm16_b64_to_float24k(b64, src_sr=sr)
                if arr.size:
                    with self._lock:
                        self._audio_chunks.append(arr)
                        self._buffered_samples += int(arr.size)
                        self._in_reply = True
            elif ev in {"output.transcript.delta", "output.text.delta"}:
                delta = str(msg.get("delta") or msg.get("text") or "")
                role = str(msg.get("role") or "model").lower()
                if delta:
                    with self._lock:
                        if role == "user":
                            self._pending_user_text.append(delta)
                        else:
                            self._pending_host_text.append(delta)
            elif ev == "input.transcript.delta":
                delta = str(msg.get("delta") or msg.get("text") or "")
                if delta:
                    with self._lock:
                        self._pending_user_text.append(delta)
            elif ev == "output.interrupted":
                with self._lock:
                    self._audio_chunks.clear()
                    self._buffered_samples = 0
                    self._in_reply = False
                    self._barge_in_pending = True
            elif ev in {"output.turn.complete", "output.audio.done"}:
                with self._lock:
                    self._in_reply = False
            elif ev == "interaction.requires_reconnection":
                with self._lock:
                    self._requires_reconnection = True
            elif ev in {"error", "interaction.error"}:
                detail = str(msg.get("message") or msg.get("error") or msg)
                with self._lock:
                    self._error = f"Gemini Live Duplex error: {detail}"
            return

        # BidiGenerateContent serverContent handling
        if "goAway" in msg or "go_away" in msg:
            with self._lock:
                self._requires_reconnection = True
        sc = msg.get("serverContent") or msg.get("server_content")
        if not isinstance(sc, dict):
            return
        if sc.get("interrupted"):
            with self._lock:
                self._audio_chunks.clear()
                self._buffered_samples = 0
                self._in_reply = False
                self._barge_in_pending = True

        out_tr = sc.get("outputTranscription") or sc.get("output_transcription")
        if isinstance(out_tr, dict):
            txt = str(out_tr.get("text") or "")
            if txt:
                with self._lock:
                    self._pending_host_text.append(txt)

        in_tr = sc.get("inputTranscription") or sc.get("input_transcription")
        if isinstance(in_tr, dict):
            txt = str(in_tr.get("text") or "")
            if txt:
                with self._lock:
                    self._pending_user_text.append(txt)

        model_turn = sc.get("modelTurn") or sc.get("model_turn")
        if isinstance(model_turn, dict):
            for part in model_turn.get("parts") or ():
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict):
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
                    if "audio" in mime.lower() or not mime:
                        arr = pcm16_b64_to_float24k(
                            str(inline.get("data") or ""),
                            src_sr=_parse_pcm_sample_rate(mime, GEMINI_OUTPUT_SR),
                        )
                        if arr.size:
                            with self._lock:
                                self._audio_chunks.append(arr)
                                self._buffered_samples += int(arr.size)
                                self._in_reply = True

        if sc.get("turnComplete") or sc.get("turn_complete") or sc.get("generationComplete"):
            with self._lock:
                self._in_reply = False

    def send_audio_24k(self, frame_24k: np.ndarray) -> None:
        b64 = float24k_to_pcm16_16k_b64(frame_24k)
        if self.protocol == "interactions":
            self._send_json({"event_type": "input.audio.append", "data": b64})
            return
        self._send_json({
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": f"audio/pcm;rate={GEMINI_INPUT_SR}",
                        "data": b64,
                    }
                ]
            }
        })

    def send_video_frame(self, jpeg_b64: str, *, mime_type: str = "image/jpeg") -> None:
        clean = str(jpeg_b64 or "").strip()
        if not clean:
            return
        if clean.startswith("data:") and "," in clean:
            clean = clean.split(",", 1)[1].strip()
        mime = str(mime_type or "image/jpeg").strip() or "image/jpeg"
        if self.protocol == "interactions":
            self._send_json({
                "event_type": "input.video.append",
                "mime_type": mime,
                "data": clean,
            })
            return
        self._send_json({
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": mime,
                        "data": clean,
                    }
                ]
            }
        })

    def send_text(self, text: str, *, respond: bool = True) -> bool:
        clean = str(text or "").strip()
        if not clean:
            return False
        if self.protocol == "interactions":
            return False
        self._send_json({
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": clean}]}],
                "turnComplete": bool(respond),
            }
        })
        return True

    def signal_turn_end(self) -> None:
        if self.protocol == "interactions":
            return
        try:
            self._send_json({"realtimeInput": {"audioStreamEnd": True}})
        except Exception:
            pass

    def is_in_reply(self) -> bool:
        with self._lock:
            return bool(self._in_reply or self._buffered_samples > 0)

    def _pop_audio_locked(self, n_samples: int) -> tuple[np.ndarray, bool]:
        if self._buffered_samples <= 0:
            return np.zeros(n_samples, dtype=np.float32), True
        parts: list[np.ndarray] = []
        need = n_samples
        while need > 0 and self._audio_chunks:
            head = self._audio_chunks[0]
            if head.size <= need:
                parts.append(self._audio_chunks.popleft())
                need -= int(head.size)
            else:
                parts.append(head[:need])
                self._audio_chunks[0] = head[need:]
                need = 0
        out = np.concatenate(parts) if len(parts) > 1 else parts[0]
        self._buffered_samples = max(0, self._buffered_samples - int(out.size))
        if out.size < n_samples:
            fade_n = min(int(out.size), max(1, int(round(0.006 * SAMPLE_RATE_NATIVE))))
            out = out.copy()
            out[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            out = np.pad(out, (0, n_samples - int(out.size)))
        return out.astype(np.float32, copy=False), False

    def pop_tick(self, n_samples: int = FRAME_SAMPLES) -> dict[str, Any]:
        with self._lock:
            if self._error:
                err = self._error
                self._error = None
                raise H3Error(err)
            frame, is_pad = self._pop_audio_locked(n_samples)
            host_txt = "".join(self._pending_host_text)
            self._pending_host_text.clear()
            user_txt = "".join(self._pending_user_text)
            self._pending_user_text.clear()
            barge_in = self._barge_in_pending
            self._barge_in_pending = False
            needs_reconnect = self._requires_reconnection
            speaking = (not is_pad) or self._in_reply
            buffered = self._buffered_samples
        return {
            "frame": frame,
            "is_pad": is_pad,
            "speaking": speaking,
            "text": host_txt,
            "user_text": user_txt,
            "barge_in": barge_in,
            "requires_reconnection": needs_reconnect,
            "buffered_samples": buffered,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._audio_chunks.clear()
            self._buffered_samples = 0
        with self._tx_cond:
            self._tx_queue.clear()
            self._tx_cond.notify_all()
        if self._reader.is_alive() and threading.current_thread() is not self._reader:
            self._reader.join(timeout=1.0)
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                if self.protocol == "interactions":
                    ws.send(json.dumps({"event_type": "interaction.complete"}))
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Podcast Dual-Host Pair (`GeminiLiveDuplexPair`)
# ---------------------------------------------------------------------------


class GeminiLiveDuplexPair:
    """Dual-host cross-wired Gemini Live pair implementing Podcast's ``DuplexTick`` interface."""

    def __init__(
        self,
        stream_a: GeminiLiveStream,
        stream_b: GeminiLiveStream,
        *,
        protocol: str,
        step_pace_s: float = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE),
    ) -> None:
        self._stream_a = stream_a
        self._stream_b = stream_b
        self._protocol = protocol
        self._step_pace_s = max(0.0, float(step_pace_s))
        self._closed = False
        self._last_step_t = 0.0
        self._last_speaker = ""
        self._trail_a = 0
        self._trail_b = 0
        self._idle_ticks_a = 0
        self._idle_ticks_b = 0
        self._cue_lock = threading.Lock()
        self._pending_cues: dict[str, deque[tuple[str, bool]]] = {
            "host_a": deque(),
            "host_b": deque(),
        }

    @classmethod
    def open(
        cls,
        config: Any,
        *,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        ref_a_b64: str = "",
        ref_b_b64: str = "",
        guidance_scale: float = 1.7,
        speak_first_a: bool = True,
        temperature: float = 0.80,
        top_k: int = 40,
        top_p: float = 0.92,
        seed_a: int | None = None,
        seed_b: int | None = None,
        eop_bias_a: float = 0.0,
        eop_bias_b: float = 0.0,
        timeout: float = 60.0,
        label_prefix: str = "gemini",
        kickoff_text_override: str = "",
        pace_realtime: bool = True,
        step_pace_s: float | None = None,
        **_extra: Any,
    ) -> tuple["GeminiLiveDuplexPair", Any]:
        from .haru_serving import DuplexTick

        del ref_a_b64, ref_b_b64, guidance_scale, top_k, top_p, seed_a, seed_b, eop_bias_a, eop_bias_b
        backend = str(getattr(config, "backend", GEMINI_LIVE_BACKEND) or GEMINI_LIVE_BACKEND)
        model = normalize_gemini_live_model(getattr(config, "model_path", ""), backend=backend)
        proto = protocol_for_backend(backend, model)
        endpoint = str(getattr(config, "endpoint_url", "") or "").strip()

        voice_a = resolve_gemini_voice(
            card_a.get("gemini_voice") or card_a.get("voice_name"),
            gender_hint=card_a.get("gender") or card_a.get("speaking_style"),
            role="host_a",
        )
        voice_b = resolve_gemini_voice(
            card_b.get("gemini_voice") or card_b.get("voice_name"),
            gender_hint=card_b.get("gender") or card_b.get("speaking_style"),
            role="host_b",
            avoid=voice_a,
        )

        inst_a = compile_card_to_gemini_instructions(
            {**card_a, "is_first_speaker": bool(speak_first_a)},
            role="host_a",
            duplex_mode=(proto == "interactions"),
        )
        inst_b = compile_card_to_gemini_instructions(
            {**card_b, "is_first_speaker": not bool(speak_first_a)},
            role="host_b",
            duplex_mode=(proto == "interactions"),
        )

        stream_a = GeminiLiveStream.open(
            backend=backend,
            model_path=model,
            endpoint_url=endpoint,
            instructions=inst_a,
            voice_name=voice_a,
            temperature=temperature,
            timeout=timeout,
            label=f"{label_prefix}_a",
        )
        try:
            stream_b = GeminiLiveStream.open(
                backend=backend,
                model_path=model,
                endpoint_url=endpoint,
                instructions=inst_b,
                voice_name=voice_b,
                temperature=temperature,
                timeout=timeout,
                label=f"{label_prefix}_b",
            )
        except Exception:
            stream_a.close()
            raise

        default_pace = (FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)) if pace_realtime else 0.08
        pair = cls(
            stream_a,
            stream_b,
            protocol=proto,
            step_pace_s=default_pace if step_pace_s is None else float(step_pace_s),
        )
        try:
            if proto == "bidi":
                opener = stream_a if speak_first_a else stream_b
                kickoff = str(kickoff_text_override or "").strip() or (
                    "Start the podcast right now with your natural opening line (1–2 crisp sentences), "
                    "then leave space for your co-host."
                )
                opener.send_text(kickoff, respond=True)
            else:
                # Interactions API full-duplex: send initial silence tick to start timeline.
                zero = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                stream_a.send_audio_24k(zero)
                stream_b.send_audio_24k(zero)
            tick0 = DuplexTick(
                frame_a=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                frame_b=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                text_a="",
                text_b="",
                msg_a={"speaking": False, "is_pad": True, "voice": voice_a},
                msg_b={"speaking": False, "is_pad": True, "voice": voice_b},
            )
            return pair, tick0
        except Exception:
            pair.close()
            raise

    def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
        if self._closed:
            raise H3Error("Gemini Live duplex pair is closed.")
        if self._protocol == "interactions":
            raise H3Error(
                "Mid-session text/beat injection is not supported on gemini-live-duplex-1. "
                "Use gemini-live-1 for timed live beats."
            )
        clean = str(text or "").strip()
        if not clean:
            return
        key = "host_b" if role == "host_b" else "host_a"
        a_busy = self._stream_a.is_in_reply()
        b_busy = self._stream_b.is_in_reply()
        # Never send `turnComplete=True` while either host is mid-utterance — on Gemini Live
        # that immediately interrupts and truncates the active speech.
        if not a_busy and not b_busy:
            target = self._stream_b if key == "host_b" else self._stream_a
            target.send_text(clean, respond=bool(respond))
            return
        # If the partner is speaking and the target host is listening, inject silently (`turnComplete=False`)
        # so the target weaves the beat naturally into its upcoming reply without cutting anyone off.
        target_busy = b_busy if key == "host_b" else a_busy
        if not target_busy:
            target = self._stream_b if key == "host_b" else self._stream_a
            target.send_text(clean, respond=False)
            return
        # Target host is currently speaking: queue until its turn finishes so we never chop mid-sentence.
        with self._cue_lock:
            self._pending_cues[key].append((clean, bool(respond)))

    def _flush_pending_cues(self, a_busy: bool, b_busy: bool) -> None:
        if self._protocol == "interactions":
            return
        for key, target_busy, partner_busy, stream in (
            ("host_a", a_busy, b_busy, self._stream_a),
            ("host_b", b_busy, a_busy, self._stream_b),
        ):
            if target_busy:
                continue
            with self._cue_lock:
                if not self._pending_cues[key]:
                    continue
                cue_text, want_respond = self._pending_cues[key].popleft()
            # Only trigger an immediate turn (`turnComplete=True`) on a clean mutual pause;
            # if the partner is speaking, attach silently (`turnComplete=False`) for the next turn.
            stream.send_text(cue_text, respond=(want_respond and not partner_busy))

    def is_in_reply(self, role: str) -> bool:
        target = self._stream_b if role == "host_b" else self._stream_a
        return target.is_in_reply()

    def step(self, feed_a: np.ndarray, feed_b: np.ndarray, *, tick_label: str = "tick") -> Any:
        from .haru_serving import DuplexTick

        del tick_label
        if self._closed:
            raise H3Error("Gemini Live duplex pair is closed.")
        check_cancelled()

        if self._step_pace_s > 0.0 and self._last_step_t > 0.0:
            rem = self._step_pace_s - (time.monotonic() - self._last_step_t)
            if rem > 0.0:
                time.sleep(min(rem, self._step_pace_s))
        self._last_step_t = time.monotonic()

        # Cross-feed audio: Host A hears feed_a (Host B's output), Host B hears feed_b (Host A's output).
        # On turn-based bidi (`gemini-live-1`):
        #   - Mute incoming feed while a host is actively speaking (prevents VAD self-interruption loops).
        #   - Stream partner speech + a 12-tick (~1.6 s) silence tail so VAD cleanly detects turn end,
        #     then pause pure-silence uploads (with periodic keepalive) to stay comfortably within 65k TPM.
        a_busy = self._stream_a.is_in_reply()
        b_busy = self._stream_b.is_in_reply()
        self._flush_pending_cues(a_busy, b_busy)
        zero = np.zeros(FRAME_SAMPLES, dtype=np.float32)

        if self._protocol == "interactions":
            self._stream_a.send_audio_24k(feed_a)
            self._stream_b.send_audio_24k(feed_b)
        else:
            in_a = zero if a_busy else feed_a
            in_b = zero if b_busy else feed_b
            voiced_a = rms(in_a) >= 0.008
            voiced_b = rms(in_b) >= 0.008

            if voiced_a:
                self._trail_a = 12
                self._idle_ticks_a = 0
                self._stream_a.send_audio_24k(in_a)
            elif self._trail_a > 0:
                self._trail_a -= 1
                self._idle_ticks_a = 0
                self._stream_a.send_audio_24k(zero)
            else:
                self._idle_ticks_a += 1
                if self._idle_ticks_a >= 100:  # ~13 s keepalive (well under 120 s timeout)
                    self._idle_ticks_a = 0
                    self._stream_a.send_audio_24k(zero)

            if voiced_b:
                self._trail_b = 12
                self._idle_ticks_b = 0
                self._stream_b.send_audio_24k(in_b)
            elif self._trail_b > 0:
                self._trail_b -= 1
                self._idle_ticks_b = 0
                self._stream_b.send_audio_24k(zero)
            else:
                self._idle_ticks_b += 1
                if self._idle_ticks_b >= 100:
                    self._idle_ticks_b = 0
                    self._stream_b.send_audio_24k(zero)

        tick_a = self._stream_a.pop_tick(FRAME_SAMPLES)
        tick_b = self._stream_b.pop_tick(FRAME_SAMPLES)

        if rms(tick_a["frame"]) >= 0.012:
            self._last_speaker = "host_a"
        elif rms(tick_b["frame"]) >= 0.012:
            self._last_speaker = "host_b"

        return DuplexTick(
            frame_a=tick_a["frame"],
            frame_b=tick_b["frame"],
            text_a=tick_a["text"],
            text_b=tick_b["text"],
            msg_a={
                "speaking": tick_a["speaking"],
                "is_pad": tick_a["is_pad"],
                "barge_in": tick_a["barge_in"],
            },
            msg_b={
                "speaking": tick_b["speaking"],
                "is_pad": tick_b["is_pad"],
                "barge_in": tick_b["barge_in"],
            },
        )

    def close(self) -> None:
        self._closed = True
        try:
            self._stream_a.close()
        finally:
            self._stream_b.close()

    def __enter__(self) -> "GeminiLiveDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
