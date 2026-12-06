"""Real-time two-speaker Haru Conversation Simulator with live runtime persona/topic hot-pivoting."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

from . import haru_serving
from .schema import (
    ANCHOR_SECONDS,
    DEFAULT_GUIDANCE_SCALE,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    PodcastStore,
    SAMPLE_RATE_NATIVE,
    normalize_language_code,
    normalize_scene,
    resolve_project_file,
)
from .speakers import (
    compile_render_card,
    detect_language_code,
    resolve_preset_audio,
    resolve_project_language,
)

LIVE_CROSSFADE_MS = 30
LIVE_MAX_DURATION_S = 7200  # 2-hour safety cap (KV cache rolls over seamlessly before max_model_len)
LIVE_RING_FRAMES = 45  # ~6.0 s rolling audio ring for hot-pivot & rollover vocal continuity
LIVE_TRANSCRIPT_HISTORY = 12  # recent utterance fragments injected on hot-pivot & rollover
LIVE_FRAME_PERIOD_S = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)  # 0.13333 s (7.5 Hz)
LIVE_MP3_BITRATE_KBPS = 96
# Proactively roll over KV sessions before stock max_model_len (32,768 tokens ≈ 72 min at 7.5 Hz).
# Reactive recovery in run() also handles smaller custom/legacy max_model_len servers seamlessly.
LIVE_ROLLOVER_SOFT_TICKS = 22500  # ~50.0 min: roll over on the next natural pause
LIVE_ROLLOVER_HARD_TICKS = 24750  # ~55.0 min: force seamless rollover with ~8,000 tokens headroom


def _float_to_pcm16_b64(frame: np.ndarray) -> str:
    clipped = np.clip(np.asarray(frame, dtype=np.float32).reshape(-1), -1.0, 1.0)
    raw = (clipped * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(raw).decode("ascii")


def _equal_power_pan(pan: float) -> tuple[float, float]:
    """Return `(left_gain, right_gain)` for a pan position in `[-1.0, 1.0]`."""
    clamped = max(-1.0, min(1.0, float(pan)))
    theta = (clamped + 1.0) * (math.pi / 4.0)
    return math.cos(theta), math.sin(theta)


class LiveMp3Encoder:
    """Persistent low-latency FFmpeg (`libmp3lame`) pipe encoding stereo 24 kHz PCM16 into continuous MP3 frames."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE_NATIVE,
        bitrate_kbps: int = LIVE_MP3_BITRATE_KBPS,
        on_chunk: Callable[[bytes], None],
    ) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise FileNotFoundError("ffmpeg executable not found on PATH.")
        self.sample_rate = int(sample_rate)
        self.bitrate_kbps = max(48, min(192, int(bitrate_kbps)))
        self._on_chunk = on_chunk
        self._closed = False
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-fflags",
                "+nobuffer",
                "-f",
                "s16le",
                "-ar",
                str(self.sample_rate),
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                f"{self.bitrate_kbps}k",
                "-reservoir",
                "0",
                "-write_xing",
                "0",
                "-id3v2_version",
                "0",
                "-flush_packets",
                "1",
                "-avioflags",
                "direct",
                "-f",
                "mp3",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._reader = threading.Thread(target=self._read_loop, name="podcast-live-mp3", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            return
        try:
            while True:
                data = stdout.read(2048)
                if not data:
                    break
                self._on_chunk(data)
        except Exception:
            pass
        finally:
            try:
                stdout.close()
            except Exception:
                pass

    def write_stereo_float(self, left: np.ndarray, right: np.ndarray) -> None:
        with self._lock:
            if self._closed or self._proc.stdin is None:
                return
            l_arr = np.asarray(left, dtype=np.float32).reshape(-1)
            r_arr = np.asarray(right, dtype=np.float32).reshape(-1)
            n = max(len(l_arr), len(r_arr))
            if n == 0:
                return
            if len(l_arr) < n:
                l_arr = np.pad(l_arr, (0, n - len(l_arr)))
            if len(r_arr) < n:
                r_arr = np.pad(r_arr, (0, n - len(r_arr)))
            stereo = np.empty((n, 2), dtype=np.float32)
            stereo[:, 0] = np.clip(l_arr, -1.0, 1.0)
            stereo[:, 1] = np.clip(r_arr, -1.0, 1.0)
            pcm16 = (stereo * 32767.0).astype("<i2").tobytes()
            try:
                self._proc.stdin.write(pcm16)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._closed = True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            stdin = self._proc.stdin
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        self._reader.join(timeout=2.0)


def _build_live_ref_b64(
    preset_wav: Path,
    tail_frames: list[np.ndarray],
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> str:
    """Build `[<=20 s Shared Preset Anchor] + [<=3.5 s live voiced tail]` as base64 PCM16 WAV for seamless hot-pivots."""
    raw_anchor, sr = pcm.decode_wav(preset_wav.read_bytes(), keep_channels=False)
    if sr != SAMPLE_RATE_NATIVE:
        raw_anchor = pcm.resample_audio(raw_anchor, sr, SAMPLE_RATE_NATIVE)
    anchor = np.asarray(raw_anchor, dtype=np.float32).reshape(-1)
    max_anchor = int(round(anchor_seconds * SAMPLE_RATE_NATIVE))
    if len(anchor) > max_anchor:
        anchor = anchor[:max_anchor]

    parts = [anchor]
    if tail_frames:
        recent = np.concatenate(tail_frames)
        # Only splice recent audio if it carries clear speech so silence never degrades voice conditioning.
        if len(recent) >= SAMPLE_RATE_NATIVE and float(np.sqrt(np.mean(recent ** 2))) >= haru_serving.PAD_RMS_THRESHOLD:
            tail_len = int(round(tail_seconds * SAMPLE_RATE_NATIVE))
            tail = recent[-tail_len:] if len(recent) > tail_len else recent
            gap = np.zeros(int(0.02 * SAMPLE_RATE_NATIVE), dtype=np.float32)
            parts.extend([gap, tail])

    chained = np.concatenate(parts) if len(parts) > 1 else parts[0]
    with tempfile.TemporaryDirectory(prefix="podcast-live-ref-") as tmp:
        out_wav = pcm.write_wav(chained, SAMPLE_RATE_NATIVE, Path(tmp) / "ref.wav")
        return base64.b64encode(out_wav.read_bytes()).decode("ascii")


@dataclass
class LiveDirection:
    topic: str = ""
    background: str = ""
    persona_a: str = ""
    persona_b: str = ""
    twist: str = ""
    language: str = ""  # "" / "auto" or explicit Haru language code ("en", "zh", ...)
    first_speaker: str = "host_a"  # "host_a" | "host_b"
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback: "LiveDirection | None" = None) -> "LiveDirection":
        base = fallback or cls()
        first = str(data.get("first_speaker") or base.first_speaker).strip().lower()
        if first not in {"host_a", "host_b"}:
            first = base.first_speaker
        raw_cfg = data.get("guidance_scale")
        cfg = float(raw_cfg) if raw_cfg is not None else base.guidance_scale
        cfg = max(GUIDANCE_RANGE[0], min(GUIDANCE_RANGE[1], cfg))
        raw_lang = data.get("language") if "language" in data else base.language
        lang = normalize_language_code(raw_lang, allow_auto=False, allow_inherit=True)
        return cls(
            topic=str(data.get("topic") if "topic" in data else base.topic).strip(),
            background=str(data.get("background") if "background" in data else base.background).strip(),
            persona_a=str(data.get("persona_a") if "persona_a" in data else base.persona_a).strip(),
            persona_b=str(data.get("persona_b") if "persona_b" in data else base.persona_b).strip(),
            twist=str(data.get("twist") if "twist" in data else "").strip(),
            language=lang,
            first_speaker=first,
            guidance_scale=round(cfg, 2),
        )


@dataclass
class LiveTakeRecord:
    project_id: str
    title: str
    direction: LiveDirection
    frames_a: list[np.ndarray] = field(default_factory=list)
    frames_b: list[np.ndarray] = field(default_factory=list)
    transcript_log: list[dict[str, Any]] = field(default_factory=list)
    pivots: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return len(self.frames_a) * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)


class LiveSimulatorRunner:
    """Runs two cross-wired `haru_vllm` sessions in real time with seamless runtime hot-pivoting."""

    def __init__(
        self,
        project: dict[str, Any],
        runtime: RuntimeConfig,
        initial: LiveDirection,
        *,
        on_event: Callable[[dict[str, Any]], None],
        on_audio_chunk: Callable[[bytes], None] | None = None,
        audio_mode: str = "mp3",
        bitrate_kbps: int = LIVE_MP3_BITRATE_KBPS,
        vol_a: float = 1.0,
        vol_b: float = 1.0,
        mute_a: bool = False,
        mute_b: bool = False,
    ) -> None:
        self.project = project
        self.runtime = runtime
        self.direction = initial
        self.on_event = on_event
        self.on_audio_chunk = on_audio_chunk
        self.session_id = uuid.uuid4().hex[:12]
        self.requested_audio_mode = "pcm16" if str(audio_mode).lower() == "pcm16" else "mp3"
        self.bitrate_kbps = max(48, min(192, int(bitrate_kbps)))

        self.config = haru_serving.HaruServerConfig.from_project(project)
        self.host_a_cfg = dict(project["speakers"]["host_a"])
        self.host_b_cfg = dict(project["speakers"]["host_b"])
        self.preset_a_path = resolve_preset_audio(self.host_a_cfg.get("preset_id") or "", runtime)
        self.preset_b_path = resolve_preset_audio(self.host_b_cfg.get("preset_id") or "", runtime)

        self.pan_a = float(self.host_a_cfg.get("pan", -0.2))
        self.pan_b = float(self.host_b_cfg.get("pan", 0.2))
        self._mix_lock = threading.Lock()
        self.vol_a = max(0.0, min(2.0, float(vol_a)))
        self.vol_b = max(0.0, min(2.0, float(vol_b)))
        self.mute_a = bool(mute_a)
        self.mute_b = bool(mute_b)

        self._sub_lock = threading.Lock()
        self._mp3_subs: set[queue.Queue[bytes | None]] = set()
        self._mp3_eof = False

        self.stop_event = threading.Event()
        self.pivot_queue: queue.Queue[tuple[LiveDirection, bool]] = queue.Queue()
        self.ring_a: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self.ring_b: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self.recent_utterances: deque[tuple[str, str]] = deque(maxlen=LIVE_TRANSCRIPT_HISTORY)
        self._buf_a = ""
        self._buf_b = ""
        self._active_lang = ""

        self.record = LiveTakeRecord(
            project_id=project["project_id"],
            title=initial.topic or project.get("title") or "Live Conversation",
            direction=initial,
        )
        self._lock = threading.Lock()
        self._ws_a = None
        self._ws_b = None

    def update_mix(
        self,
        *,
        vol_a: float | None = None,
        vol_b: float | None = None,
        mute_a: bool | None = None,
        mute_b: bool | None = None,
    ) -> None:
        with self._mix_lock:
            if vol_a is not None:
                self.vol_a = max(0.0, min(2.0, float(vol_a)))
            if vol_b is not None:
                self.vol_b = max(0.0, min(2.0, float(vol_b)))
            if mute_a is not None:
                self.mute_a = bool(mute_a)
            if mute_b is not None:
                self.mute_b = bool(mute_b)

    def _mix_stereo(self, out_a: np.ndarray, out_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._mix_lock:
            ga = 0.0 if self.mute_a else self.vol_a
            gb = 0.0 if self.mute_b else self.vol_b
        la, ra = _equal_power_pan(self.pan_a)
        lb, rb = _equal_power_pan(self.pan_b)
        n = max(len(out_a), len(out_b))
        a = out_a if len(out_a) == n else np.pad(out_a, (0, n - len(out_a)))
        b = out_b if len(out_b) == n else np.pad(out_b, (0, n - len(out_b)))
        left = np.clip(a * (ga * la) + b * (gb * lb), -1.0, 1.0)
        right = np.clip(a * (ga * ra) + b * (gb * rb), -1.0, 1.0)
        return left, right

    def subscribe_mp3(self) -> queue.Queue[bytes | None]:
        q: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        with self._sub_lock:
            if self._mp3_eof:
                q.put_nowait(None)
            else:
                self._mp3_subs.add(q)
        return q

    def unsubscribe_mp3(self, q: queue.Queue[bytes | None]) -> None:
        with self._sub_lock:
            self._mp3_subs.discard(q)

    def _broadcast_mp3(self, chunk: bytes | None) -> None:
        if chunk is not None and self.on_audio_chunk is not None:
            try:
                self.on_audio_chunk(chunk)
            except Exception:
                pass
        with self._sub_lock:
            if chunk is None:
                self._mp3_eof = True
            subs = list(self._mp3_subs)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(chunk)
            except queue.Full:
                pass

    def request_pivot(self, patch: dict[str, Any], *, immediate: bool = False) -> None:
        with self._lock:
            next_dir = LiveDirection.from_dict(patch, fallback=self.direction)
        self.pivot_queue.put((next_dir, bool(immediate)))

    def stop(self) -> None:
        self.stop_event.set()

    def _flush_utterances(self) -> None:
        name_a = self.host_a_cfg.get("name") or "Alex"
        name_b = self.host_b_cfg.get("name") or "Maya"
        if self._buf_a.strip():
            self.recent_utterances.append((name_a, self._buf_a.strip()[-200:]))
            self._buf_a = ""
        if self._buf_b.strip():
            self.recent_utterances.append((name_b, self._buf_b.strip()[-200:]))
            self._buf_b = ""

    def _recent_context_block(self, lang: str) -> str:
        self._flush_utterances()
        if not self.recent_utterances:
            return ""
        lines = [f"{who}: {txt}" for who, txt in list(self.recent_utterances)[-6:]]
        joined = " / ".join(lines)
        if lang == "zh":
            return f"刚才你们刚刚聊到：{joined}。请顺着刚才的话题自然衔接并回应最新变化。"
        return f"Just moments ago in this conversation: {joined}. React naturally from where you just left off."

    def _resolve_direction_language(self, direction: LiveDirection) -> str:
        if direction.language in PODCAST_LANGUAGE_CODES:
            return direction.language
        probe = f"{direction.topic}\n{direction.background}\n{direction.twist}\n{direction.persona_a}\n{direction.persona_b}"
        proj_explicit = normalize_language_code(self.project.get("language"), allow_auto=True)
        if proj_explicit in PODCAST_LANGUAGE_CODES:
            return proj_explicit
        return detect_language_code(probe) if probe.strip() else resolve_project_language(self.project)

    @staticmethod
    def _language_switch_cue(lang: str) -> str:
        cues = {
            "en": "Starting right now, switch completely to natural English to continue the conversation. Do not speak the previous language.",
            "zh": "从现在开始，请立刻完全切换为自然流畅的中文继续刚才的对话，不要再使用之前的语言。",
            "ja": "今すぐ自然な日本語に完全に切り替えて、先ほどの会話を続けてください。前の言語は使わないでください。",
            "ko": "지금부터 자연스러운 한국어로 완전히 전환해서 방금 대화를 이어가세요. 이전 언어는 사용하지 마세요.",
            "es": "A partir de este momento, cambia completamente al español natural para continuar la conversación.",
            "fr": "À partir de maintenant, passez entièrement au français naturel pour poursuivre la conversation.",
            "de": "Wechsle ab sofort vollständig in natürliches Deutsch, um das Gespräch fortzusetzen.",
            "pt": "A partir de agora, mude completamente para o português natural para continuar a conversa.",
            "ru": "Прямо сейчас полностью перейдите на естественный русский язык, чтобы продолжить разговор.",
        }
        return cues.get(lang, cues["en"])

    def _compile_pair_cards(
        self,
        direction: LiveDirection,
        *,
        include_recent: bool,
        lang_changed: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        lang = self._resolve_direction_language(direction)

        cfg_a = {**self.host_a_cfg}
        cfg_b = {**self.host_b_cfg}
        if direction.persona_a:
            cfg_a["speaking_style"] = direction.persona_a
        if direction.persona_b:
            cfg_b["speaking_style"] = direction.persona_b

        name_a = cfg_a.get("name") or "Alex"
        name_b = cfg_b.get("name") or "Maya"

        recent_block = self._recent_context_block(lang) if include_recent else ""
        sit_parts: list[str] = []
        if lang_changed:
            sit_parts.append(self._language_switch_cue(lang))
        if direction.topic:
            sit_parts.append(f"当前主题：{direction.topic}" if lang == "zh" else f"Topic: {direction.topic}")
        if direction.background:
            sit_parts.append(f"背景信息：{direction.background}" if lang == "zh" else f"Background: {direction.background}")
        if recent_block:
            sit_parts.append(recent_block)
        if direction.twist:
            sit_parts.append(
                f"刚刚发生的新变化/导演提示：{direction.twist}"
                if lang == "zh"
                else f"New development right now: {direction.twist}"
            )
        shared_situation = "\n".join(sit_parts).strip()

        card_a = compile_render_card(
            cfg_a,
            partner_name=name_b,
            situation=shared_situation,
            is_first_speaker=(direction.first_speaker == "host_a"),
            language=lang,
        )
        card_b = compile_render_card(
            cfg_b,
            partner_name=name_a,
            situation=shared_situation,
            is_first_speaker=(direction.first_speaker == "host_b"),
            language=lang,
        )
        return card_a, card_b, lang

    def _close_pair(self) -> None:
        for sock in (self._ws_a, self._ws_b):
            if sock is not None:
                try:
                    sock.send(json.dumps({"type": "session.close"}))
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
        self._ws_a = None
        self._ws_b = None

    def _open_pair(
        self,
        direction: LiveDirection,
        *,
        is_pivot: bool,
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        """Open (or hot-swap) two cross-wired `haru_vllm` sessions and return frame 0 audio + text."""
        next_lang = self._resolve_direction_language(direction)
        lang_changed = bool(is_pivot and self._active_lang and next_lang != self._active_lang)
        card_a, card_b, resolved_lang = self._compile_pair_cards(
            direction, include_recent=is_pivot, lang_changed=lang_changed
        )
        self._active_lang = resolved_lang
        # On a runtime language switch, drop the old-language 3.5 s audio tail so it doesn't pull Haru back.
        use_tail = is_pivot and not lang_changed
        ref_a_b64 = _build_live_ref_b64(self.preset_a_path, list(self.ring_a) if use_tail else [])
        ref_b_b64 = _build_live_ref_b64(self.preset_b_path, list(self.ring_b) if use_tail else [])

        self._close_pair()
        ws_a = haru_serving._open_duplex_ws(self.config, timeout=90.0)
        try:
            ws_b = haru_serving._open_duplex_ws(self.config, timeout=90.0)
        except Exception:
            ws_a.close()
            raise
        self._ws_a, self._ws_b = ws_a, ws_b

        speak_first_a = direction.first_speaker == "host_a"
        speak_first_b = not speak_first_a
        ws_a.send(json.dumps(haru_serving._vllm_session_update_payload(
            card_a, ref_a_b64, guidance_scale=direction.guidance_scale, speak_first=speak_first_a,
        )))
        ws_b.send(json.dumps(haru_serving._vllm_session_update_payload(
            card_b, ref_b_b64, guidance_scale=direction.guidance_scale, speak_first=speak_first_b,
        )))
        haru_serving._ws_read_until(ws_a, {"session.created", "session.updated"}, label="live_host_a")
        haru_serving._ws_read_until(ws_b, {"session.created", "session.updated"}, label="live_host_b")

        audio_types = {"response.output_audio.delta", "response.audio.delta", "output_audio_frame"}
        silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        ws_a.send(haru_serving._vllm_append_payload(silence))
        ws_b.send(haru_serving._vllm_append_payload(silence))
        msg_a0, txt_a0 = haru_serving._ws_read_audio_tick(ws_a, audio_types, label="live_a frame 0")
        msg_b0, txt_b0 = haru_serving._ws_read_audio_tick(ws_b, audio_types, label="live_b frame 0")
        out_a = haru_serving._pcm16_b64_to_float(str(msg_a0.get("delta") or msg_a0.get("audio") or ""))
        out_b = haru_serving._pcm16_b64_to_float(str(msg_b0.get("delta") or msg_b0.get("audio") or ""))
        return out_a, out_b, txt_a0, txt_b0

    @staticmethod
    def _apply_crossfade(prev_frame: np.ndarray | None, next_frame: np.ndarray) -> np.ndarray:
        if prev_frame is None or len(prev_frame) == 0:
            return next_frame
        n = min(len(prev_frame), len(next_frame), int(round(LIVE_CROSSFADE_MS * SAMPLE_RATE_NATIVE / 1000.0)))
        if n <= 1:
            return next_frame
        out = next_frame.copy()
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
        out[:n] = prev_frame[-n:] * (1.0 - fade) + next_frame[:n] * fade
        return out

    def run(
        self,
        *,
        pace_realtime: bool = True,
        max_ticks: int | None = None,
        rollover_soft_ticks: int = LIVE_ROLLOVER_SOFT_TICKS,
        rollover_hard_ticks: int = LIVE_ROLLOVER_HARD_TICKS,
    ) -> LiveTakeRecord:
        """Main synchronous 7.5 Hz live loop (intended to run in a worker thread)."""
        audio_types = {"response.output_audio.delta", "response.audio.delta", "output_audio_frame"}
        cap_ticks = max_ticks if max_ticks is not None else int(LIVE_MAX_DURATION_S / LIVE_FRAME_PERIOD_S)
        soft_rollover = max(2, int(rollover_soft_ticks))
        hard_rollover = max(soft_rollover, int(rollover_hard_ticks))
        encoder: LiveMp3Encoder | None = None
        actual_format = "pcm16"
        if self.requested_audio_mode == "mp3":
            try:
                encoder = LiveMp3Encoder(
                    sample_rate=SAMPLE_RATE_NATIVE,
                    bitrate_kbps=self.bitrate_kbps,
                    on_chunk=self._broadcast_mp3,
                )
                actual_format = "mp3"
            except Exception as exc:
                print(f"[podcast:live] FFmpeg MP3 encoder unavailable, falling back to PCM16: {exc}", flush=True)
                encoder = None
                actual_format = "pcm16"

        def _emit_frame(tick_idx: int, elapsed: float, fa: np.ndarray, fb: np.ndarray, ta: str, tb: str, ra: float, rb: float) -> None:
            ev: dict[str, Any] = {
                "type": "frame",
                "tick": tick_idx,
                "elapsed_s": elapsed,
                "text_a": ta,
                "text_b": tb,
                "rms_a": round(ra, 4),
                "rms_b": round(rb, 4),
            }
            if encoder is not None:
                left, right = self._mix_stereo(fa, fb)
                encoder.write_stereo_float(left, right)
            else:
                ev["audio_a"] = _float_to_pcm16_b64(fa)
                ev["audio_b"] = _float_to_pcm16_b64(fb)
            self.on_event(ev)

        try:
            self.on_event({"type": "status", "status": "Connecting live dual Haru sessions…"})
            last_a, last_b, txt_a, txt_b = self._open_pair(self.direction, is_pivot=False)
            self.on_event({
                "type": "ready",
                "session_id": self.session_id,
                "host_a": self.host_a_cfg.get("name") or "Alex",
                "host_b": self.host_b_cfg.get("name") or "Maya",
                "sample_rate": SAMPLE_RATE_NATIVE,
                "frame_samples": FRAME_SAMPLES,
                "audio_format": actual_format,
                "bitrate_kbps": self.bitrate_kbps if actual_format == "mp3" else 0,
                "stream_url": (
                    f"/podcast/api/live/stream.mp3?id={self.project['project_id']}&sid={self.session_id}"
                    if actual_format == "mp3"
                    else ""
                ),
            })

            pending_pivot: tuple[LiveDirection, bool, int] | None = None
            tick = 0
            session_ticks = 0
            consecutive_ctx_rollovers = 0
            next_wall = time.monotonic()

            def _swap_session(cand_dir: LiveDirection, *, cur_tick: int, cur_elapsed: float, is_auto_rollover: bool) -> tuple[np.ndarray, np.ndarray]:
                if not is_auto_rollover:
                    with self._lock:
                        self.direction = cand_dir
                    next_lang = self._resolve_direction_language(cand_dir)
                    self.on_event({
                        "type": "pivoting",
                        "elapsed_s": cur_elapsed,
                        "language": next_lang,
                        "topic": cand_dir.topic,
                        "twist": cand_dir.twist,
                    })
                new_a, new_b, p_txt_a, p_txt_b = self._open_pair(cand_dir, is_pivot=True)
                new_a = self._apply_crossfade(last_a, new_a)
                new_b = self._apply_crossfade(last_b, new_b)
                if is_auto_rollover:
                    print(
                        f"[podcast:live] Rolled over live KV sessions seamlessly at {cur_elapsed:.1f}s (tick {cur_tick})",
                        flush=True,
                    )
                    self.on_event({
                        "type": "rollover",
                        "tick": cur_tick,
                        "elapsed_s": cur_elapsed,
                        "language": self._active_lang,
                    })
                else:
                    pivot_meta = {
                        "tick": cur_tick,
                        "elapsed_s": cur_elapsed,
                        "language": self._active_lang,
                        "topic": cand_dir.topic,
                        "background": cand_dir.background,
                        "twist": cand_dir.twist,
                        "first_speaker": cand_dir.first_speaker,
                    }
                    self.record.pivots.append(pivot_meta)
                    self.on_event({"type": "pivoted", **pivot_meta})

                self.ring_a.append(new_a)
                self.ring_b.append(new_b)
                self.record.frames_a.append(new_a)
                self.record.frames_b.append(new_b)
                if p_txt_a or p_txt_b:
                    self.record.transcript_log.append({
                        "tick": cur_tick,
                        "elapsed_s": round((cur_tick + 1) * LIVE_FRAME_PERIOD_S, 2),
                        "text_a": p_txt_a,
                        "text_b": p_txt_b,
                    })
                _emit_frame(
                    cur_tick,
                    round((cur_tick + 1) * LIVE_FRAME_PERIOD_S, 2),
                    new_a,
                    new_b,
                    p_txt_a,
                    p_txt_b,
                    float(np.sqrt(np.mean(new_a ** 2))),
                    float(np.sqrt(np.mean(new_b ** 2))),
                )
                return new_a, new_b

            while not self.stop_event.is_set() and tick < cap_ticks:
                if tick > 0:
                    assert self._ws_a is not None and self._ws_b is not None
                    try:
                        self._ws_a.send(haru_serving._vllm_append_payload(last_b))
                        self._ws_b.send(haru_serving._vllm_append_payload(last_a))
                        msg_a, txt_a = haru_serving._ws_read_audio_tick(self._ws_a, audio_types, label=f"live_a {tick}")
                        msg_b, txt_b = haru_serving._ws_read_audio_tick(self._ws_b, audio_types, label=f"live_b {tick}")
                        out_a = haru_serving._pcm16_b64_to_float(str(msg_a.get("delta") or msg_a.get("audio") or ""))
                        out_b = haru_serving._pcm16_b64_to_float(str(msg_b.get("delta") or msg_b.get("audio") or ""))
                        consecutive_ctx_rollovers = 0
                    except H3Error as exc:
                        err_low = str(exc).lower()
                        if ("context_length_exceeded" in err_low or "max_model_len" in err_low) and consecutive_ctx_rollovers < 2:
                            consecutive_ctx_rollovers += 1
                            with self._lock:
                                cur_dir = self.direction
                            last_a, last_b = _swap_session(
                                cur_dir,
                                cur_tick=tick,
                                cur_elapsed=round(tick * LIVE_FRAME_PERIOD_S, 2),
                                is_auto_rollover=True,
                            )
                            tick += 1
                            session_ticks = 1
                            next_wall = time.monotonic()
                            continue
                        raise
                else:
                    out_a, out_b = last_a, last_b

                rms_a = float(np.sqrt(np.mean(out_a ** 2)))
                rms_b = float(np.sqrt(np.mean(out_b ** 2)))
                if txt_a:
                    self._buf_a += txt_a
                elif rms_a < haru_serving.PAD_RMS_THRESHOLD and self._buf_a.strip():
                    self._flush_utterances()
                if txt_b:
                    self._buf_b += txt_b
                elif rms_b < haru_serving.PAD_RMS_THRESHOLD and self._buf_b.strip():
                    self._flush_utterances()

                self.ring_a.append(out_a)
                self.ring_b.append(out_b)
                self.record.frames_a.append(out_a)
                self.record.frames_b.append(out_b)
                elapsed_s = round((tick + 1) * LIVE_FRAME_PERIOD_S, 2)
                if txt_a or txt_b:
                    self.record.transcript_log.append({
                        "tick": tick,
                        "elapsed_s": elapsed_s,
                        "text_a": txt_a,
                        "text_b": txt_b,
                    })

                _emit_frame(tick, elapsed_s, out_a, out_b, txt_a, txt_b, rms_a, rms_b)

                last_a, last_b = out_a, out_b
                tick += 1
                session_ticks += 1

                # Drain any queued runtime direction update (keep latest if user clicked multiple times).
                while not self.pivot_queue.empty():
                    try:
                        cand_dir, imm = self.pivot_queue.get_nowait()
                        pending_pivot = (cand_dir, imm, tick)
                    except queue.Empty:
                        break

                both_quiet = (
                    not txt_a.strip()
                    and not txt_b.strip()
                    and rms_a < haru_serving.PAD_RMS_THRESHOLD
                    and rms_b < haru_serving.PAD_RMS_THRESHOLD
                )

                if pending_pivot is not None:
                    cand_dir, imm, requested_at = pending_pivot
                    waited_ticks = tick - requested_at
                    # Pivot on the next brief natural pause, or after at most ~1.3 s (10 ticks), or immediately.
                    if imm or both_quiet or waited_ticks >= 10:
                        pending_pivot = None
                        last_a, last_b = _swap_session(
                            cand_dir,
                            cur_tick=tick,
                            cur_elapsed=elapsed_s,
                            is_auto_rollover=False,
                        )
                        tick += 1
                        session_ticks = 1
                        next_wall = time.monotonic()
                        continue
                elif tick < cap_ticks and (
                    session_ticks >= hard_rollover or (session_ticks >= soft_rollover and both_quiet)
                ):
                    with self._lock:
                        cur_dir = self.direction
                    last_a, last_b = _swap_session(
                        cur_dir,
                        cur_tick=tick,
                        cur_elapsed=elapsed_s,
                        is_auto_rollover=True,
                    )
                    tick += 1
                    session_ticks = 1
                    next_wall = time.monotonic()
                    continue

                if pace_realtime:
                    next_wall += LIVE_FRAME_PERIOD_S
                    delay = next_wall - time.monotonic()
                    if delay > 0:
                        self.stop_event.wait(delay)
                    elif delay < -1.0:
                        next_wall = time.monotonic()

            return self.record
        finally:
            self._close_pair()
            if encoder is not None:
                encoder.close()
            self._broadcast_mp3(None)


def save_live_take_to_project(
    store: PodcastStore,
    project_id: str,
    record: LiveTakeRecord,
    *,
    chapter_title: str = "",
) -> dict[str, Any]:
    """Persist a recorded Live Simulator conversation as a new dual-stem chapter in `podcast_project.json`."""
    if not record.frames_a or not record.frames_b:
        raise H3Error("No live audio frames were recorded yet.")

    raw_a = np.concatenate(record.frames_a)
    raw_b = np.concatenate(record.frames_b)
    stem_a, stem_b = haru_serving.apply_boundary_pad_and_fade(raw_a, raw_b, fade_ms=FADE_MS)
    pdir = store.project_dir(project_id)

    added_scene_id = ""

    def mutate(proj: dict[str, Any]) -> None:
        nonlocal added_scene_id
        existing_ids = {sc["scene_id"] for sc in proj.get("scenes") or []}
        idx = len(proj.get("scenes") or []) + 1
        while f"sc_{idx:02d}" in existing_ids:
            idx += 1
        sid = f"sc_{idx:02d}"
        added_scene_id = sid

        title = " ".join(str(chapter_title or record.direction.topic or f"Live Session {idx}").split())[:120]
        sit_parts = [p for p in (record.direction.topic, record.direction.background, record.direction.twist) if p]
        situation = "\n".join(sit_parts) or "Live improvised podcast conversation."
        dur_s = max(20, min(300, int(round(len(stem_a) / float(SAMPLE_RATE_NATIVE)))))

        # Build concise outline summary from live transcript deltas if available.
        a_text = "".join(item.get("text_a") or "" for item in record.transcript_log).strip()
        b_text = "".join(item.get("text_b") or "" for item in record.transcript_log).strip()
        outline: list[dict[str, str]] = []
        if a_text:
            outline.append({"speaker": "host_a", "text": a_text[:300]})
        if b_text:
            outline.append({"speaker": "host_b", "text": b_text[:300]})

        scene = normalize_scene(
            {
                "scene_id": sid,
                "order": len(proj.get("scenes") or []),
                "title": title,
                "language": record.direction.language,
                "target_duration_s": dur_s,
                "duration_samples": int(len(stem_a)),
                "first_speaker": record.direction.first_speaker,
                "guidance_scale": record.direction.guidance_scale,
                "display_script": outline,
                "haru_cues": {
                    "situation_a": situation,
                    "situation_b": situation,
                },
            },
            len(proj.get("scenes") or []),
        )
        pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, scene["stems"]["host_a_wav"]))
        pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, scene["stems"]["host_b_wav"]))
        proj.setdefault("scenes", []).append(scene)

    updated = store.edit(project_id, mutate)
    return {
        "scene_id": added_scene_id,
        "duration_s": round(len(stem_a) / float(SAMPLE_RATE_NATIVE), 2),
        "project": updated,
    }


# ---------------------------------------------------------------------------
# Persistent Live Studio Scenario Preset Store (CRUD + Built-In Defaults)
# ---------------------------------------------------------------------------

_SCENARIO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SCENARIO_LOCKS: dict[Path, threading.RLock] = {}
_SCENARIO_LOCKS_GUARD = threading.Lock()


def _scenario_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _SCENARIO_LOCKS_GUARD:
        lock = _SCENARIO_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _SCENARIO_LOCKS[resolved] = lock
        return lock


DEFAULT_LIVE_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "scenario_id": "ai_coders",
        "name": "Tech Debate: Will AI Replace Programmers?",
        "language": "en",
        "topic": "Will AI agents replace software engineers or turn everyone into a 10x systems architect?",
        "background": (
            "Both hosts have watched coding agents go from autocomplete to multi-file autonomous workflows over the past two years. "
            "Real engineers still spend huge time debugging architecture, edge cases, and product requirements, yet boilerplate code now writes itself in seconds."
        ),
        "persona_a": (
            "Optimistic, slightly mischievous tech founder who believes traditional hand-typed coding will feel like assembly language within five years. "
            "Loves bold predictions and playfully pokes at cautious engineers."
        ),
        "persona_b": (
            "Battle-scarred principal systems engineer who has debugged too many 3 AM production outages to buy pure hype. "
            "Sharp, witty, grounded in real failure stories, yet genuinely excited about better tooling."
        ),
        "twist": "",
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "first_contact",
        "name": "Late-Night Sci-Fi: Mysterious Signal from Europa",
        "language": "en",
        "topic": "Late-night reaction to a mysterious repeating narrowband radio signal detected beneath Europa's ice shell",
        "background": (
            "Two science podcasters are recording an emergency midnight episode right after an observatory leaked a clean mathematical pulse sequence "
            "coming from Jupiter's moon Europa. Nobody knows yet whether it is a strange geophysical resonance, a forgotten probe, or something intelligent."
        ),
        "persona_a": (
            "Wonder-struck space enthusiast who immediately jumps to wild sci-fi possibilities, thinks about what humanity should reply, "
            "and gets carried away with excitement."
        ),
        "persona_b": (
            "Dry-humored astrophysicist who keeps pulling the conversation back to Occam's razor and natural explanations—"
            "even though you can hear she is secretly thrilled too."
        ),
        "twist": "",
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "startup_pitch",
        "name": "Comedy: Absurd Startup Pitch Meeting",
        "language": "en",
        "topic": "An absurdly over-engineered Silicon Valley startup pitch for 'AI-Powered Smart Toast'",
        "background": (
            "Host A is pitching a $40 million Series A round for a Wi-Fi-connected toaster that uses computer vision and cloud subscriptions "
            "to brown bread to each user's biometric mood. Host B is a skeptical venture partner trying not to laugh while asking basic business questions."
        ),
        "persona_a": (
            "Hyper-confident startup founder who speaks in grand buzzwords about 'disrupting morning carbs' "
            "and treats every ridiculous flaw as a revolutionary feature."
        ),
        "persona_b": (
            "Deadpan, razor-sharp investor who asks painfully practical questions, cracks up at the pricing tier, "
            "and keeps trying to figure out if this is a prank."
        ),
        "twist": "",
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "zh_ai_creators",
        "name": "中文圆桌：AI 会取代人类创作者吗？",
        "language": "zh",
        "topic": "当大模型能实时聊天、写歌、拍短片，人类创作者真正的护城河还剩什么？",
        "background": (
            "两位中文科技与文化播客主理人正在深夜对谈。最近一年，实时语音、视频和音乐生成模型爆发式进步，"
            "独立创作者用一台电脑就能做出过去整个团队的作品，但内容同质化和审美疲劳也越来越明显。"
        ),
        "persona_a": (
            "温和而敏锐的文化观察者，语速沉稳，喜欢从电影、播客和真实生活体验出发，"
            "关心作品里的‘人味’和情绪共鸣，经常抛出让人停下来思考的反问。"
        ),
        "persona_b": (
            "思维跳跃、风趣直接的 AI 产品设计师，语速偏快爱开玩笑，认为工具越强越能释放普通人的脑洞，"
            "喜欢用身边的真实案例和冷幽默反驳悲观论调。"
        ),
        "twist": "",
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
)


def normalize_live_scenario(raw: dict[str, Any], *, fallback_id: str | None = None) -> dict[str, Any]:
    raw_id = str(raw.get("scenario_id") or fallback_id or f"scn_{uuid.uuid4().hex[:8]}").strip()
    scenario_id = raw_id if _SCENARIO_ID_RE.match(raw_id) else f"scn_{uuid.uuid4().hex[:8]}"
    topic = str(raw.get("topic") or "").strip()[:400]
    name = " ".join(str(raw.get("name") or topic or "Untitled Scenario").split())[:120] or "Untitled Scenario"
    first = str(raw.get("first_speaker") or "host_a").strip().lower()
    if first not in {"host_a", "host_b"}:
        first = "host_a"
    raw_cfg = raw.get("guidance_scale")
    try:
        cfg = float(raw_cfg) if raw_cfg is not None else DEFAULT_GUIDANCE_SCALE
    except (TypeError, ValueError):
        cfg = DEFAULT_GUIDANCE_SCALE
    cfg = round(max(GUIDANCE_RANGE[0], min(GUIDANCE_RANGE[1], cfg)), 2)
    lang = normalize_language_code(raw.get("language"), allow_auto=False, allow_inherit=True)
    return {
        "scenario_id": scenario_id,
        "name": name,
        "language": lang,
        "topic": topic,
        "background": str(raw.get("background") or "").strip()[:3000],
        "persona_a": str(raw.get("persona_a") or "").strip()[:1500],
        "persona_b": str(raw.get("persona_b") or "").strip()[:1500],
        "twist": str(raw.get("twist") or "").strip()[:500],
        "first_speaker": first,
        "guidance_scale": cfg,
        "builtin": bool(raw.get("builtin", False)),
        "updated_at": str(raw.get("updated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
    }


class LiveScenarioStore:
    """Thread-safe JSON persistence for Live Studio scenarios at `<podcasts_dir>/live_scenarios.json`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.file_path = self.root_dir / "live_scenarios.json"
        self._lock = _scenario_lock(self.file_path)

    @classmethod
    def for_runtime(cls, runtime: RuntimeConfig) -> "LiveScenarioStore":
        return cls(PodcastStore.for_runtime(runtime).root)

    def _write_unlocked(self, items: list[dict[str, Any]]) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.file_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"scenarios": items}, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.file_path)

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.file_path.is_file():
            seeded = [normalize_live_scenario(item) for item in DEFAULT_LIVE_SCENARIOS]
            self._write_unlocked(seeded)
            return seeded
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            seeded = [normalize_live_scenario(item) for item in DEFAULT_LIVE_SCENARIOS]
            self._write_unlocked(seeded)
            return seeded
        raw_list = data.get("scenarios") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            norm = normalize_live_scenario(entry)
            if norm["scenario_id"] in seen:
                norm["scenario_id"] = f"scn_{uuid.uuid4().hex[:8]}"
            seen.add(norm["scenario_id"])
            out.append(norm)
        return out

    def list_scenarios(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked()

    def get(self, scenario_id: str) -> dict[str, Any]:
        with self._lock:
            for item in self._read_unlocked():
                if item["scenario_id"] == scenario_id:
                    return item
        raise H3Error(f'Live scenario "{scenario_id}" was not found.')

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self._read_unlocked()
            existing_ids = {item["scenario_id"] for item in items}
            norm = normalize_live_scenario({**payload, "builtin": False})
            if norm["scenario_id"] in existing_ids:
                norm["scenario_id"] = f"scn_{uuid.uuid4().hex[:8]}"
            norm["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            items.insert(0, norm)
            self._write_unlocked(items)
            return norm

    def update(self, scenario_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self._read_unlocked()
            for idx, item in enumerate(items):
                if item["scenario_id"] == scenario_id:
                    merged = {**item, **patch, "scenario_id": scenario_id}
                    norm = normalize_live_scenario(merged, fallback_id=scenario_id)
                    norm["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    items[idx] = norm
                    self._write_unlocked(items)
                    return norm
        raise H3Error(f'Live scenario "{scenario_id}" was not found.')

    def delete(self, scenario_id: str) -> None:
        with self._lock:
            items = self._read_unlocked()
            kept = [item for item in items if item["scenario_id"] != scenario_id]
            if len(kept) == len(items):
                raise H3Error(f'Live scenario "{scenario_id}" was not found.')
            self._write_unlocked(kept)

    def reset_defaults(self) -> list[dict[str, Any]]:
        with self._lock:
            items = self._read_unlocked()
            by_id = {item["scenario_id"]: item for item in items}
            restored: list[dict[str, Any]] = []
            for default in DEFAULT_LIVE_SCENARIOS:
                sid = default["scenario_id"]
                by_id[sid] = normalize_live_scenario(default, fallback_id=sid)
            # Keep user custom scenarios first, followed by built-in defaults in canonical order.
            default_ids = {d["scenario_id"] for d in DEFAULT_LIVE_SCENARIOS}
            custom = [item for item in items if item["scenario_id"] not in default_ids]
            restored.extend(custom)
            for default in DEFAULT_LIVE_SCENARIOS:
                restored.append(by_id[default["scenario_id"]])
            self._write_unlocked(restored)
            return restored
