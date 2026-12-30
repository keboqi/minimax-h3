"""Interactive 1-on-1 realtime voice conversation engine for 2D Virtual Hosts.

Wires all Podcast Studio realtime backends (`haru_vllm`, `haru_llama`, `amphion_live`,
`fish_realtime1_mini`) into a single-host interactive full-duplex session driven by the
user's live microphone (and/or typed chat), selected voice preset, persona preset, and
runtime beats (when supported by the active backend).
"""

from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import uuid

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from h3_app.audio import pcm
from h3_app.audio.serving import s2pro as s2pro_serving
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.podcast.live_mic import LiveMicBuffer
from h3_app.podcast import amphion_serving, fish_realtime_serving, gemini_live_serving, haru_serving, minicpm_serving
from h3_app.podcast.live import (
    LIVE_ANCHOR_SECONDS,
    LIVE_FRAME_PERIOD_S,
    LIVE_MAX_DURATION_S,
    LIVE_RING_FRAMES,
    build_live_ref_b64,
    float_to_pcm16_b64,
    live_rollover_ticks_for_context,
)
from h3_app.podcast.schema import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_SERVING_BACKEND,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    SAMPLE_RATE_NATIVE,
    SERVING_BACKENDS,
    TIMED_BEAT_BACKENDS,
    backend_supports_vision as _schema_backend_supports_vision,
    clamp,
    default_model_for_backend,
    default_port_for_backend,
    is_cloud_serving_backend,
    normalize_language_code,
    parse_beat_at_s,
)
from h3_app.podcast.speakers import (
    compile_render_card,
    detect_language_code,
    resolve_preset_audio,
    resolve_preset_transcript,
    rms,
)
from h3_app.virtual_hosts import store as virtual_host_store
from h3_app.virtual_hosts.personas import normalize_persona_beats

VH_LIVE_TEMPERATURE = 0.78
VH_LIVE_TOP_K = 40
VH_LIVE_TOP_P = 0.92
VH_VAD_SPEECH_RMS = 0.015
VH_VAD_MIN_SPEECH_TICKS = 2  # ~267 ms voiced speech to trigger a turn / barge-in
VH_VAD_SILENCE_END_TICKS = 5  # ~667 ms pause ends an auto-VAD user utterance
VH_VAD_PTT_SILENCE_TICKS = 14  # safety flush if PTT end wasn't received

VIRTUAL_HOST_LIVE_BACKENDS: tuple[dict[str, Any], ...] = (
    {
        "id": "amphion_live",
        "label": "AmphionLive-1.0 (Full-Duplex · Runtime Beats)",
        "short": "AmphionLive",
        "default_port": default_port_for_backend("amphion_live"),
        "default_model": default_model_for_backend("amphion_live"),
        "supports_runtime_beats": True,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": False,
        "is_cloud": False,
        "requires_voice_preset": False,
    },
    {
        "id": "fish_realtime1_mini",
        "label": "Fish Audio Realtime1-Mini (Thinker + S2-Pro · Runtime Beats)",
        "short": "Fish Realtime1-Mini",
        "default_port": default_port_for_backend("fish_realtime1_mini"),
        "default_model": default_model_for_backend("fish_realtime1_mini"),
        "supports_runtime_beats": True,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": False,
        "is_cloud": False,
        "requires_voice_preset": False,
    },
    {
        "id": "minicpm_o",
        "label": "MiniCPM-o 5.5 NVFP4 (Local GPU · See + Listen + Speak · Runtime Beats)",
        "short": "MiniCPM-o 5.5",
        "default_port": default_port_for_backend("minicpm_o"),
        "default_model": default_model_for_backend("minicpm_o"),
        "supports_runtime_beats": True,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": True,
        "is_cloud": False,
        "requires_voice_preset": False,
    },
    {
        "id": "gemini_live",
        "label": "Gemini Live 1 (Cloud · See + Listen + Speak · Runtime Beats)",
        "short": "Gemini Live 1",
        "default_port": default_port_for_backend("gemini_live"),
        "default_model": default_model_for_backend("gemini_live"),
        "supports_runtime_beats": True,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": True,
        "is_cloud": True,
        "requires_voice_preset": False,
    },
    {
        "id": "gemini_live_duplex",
        "label": "Gemini Live Duplex 1 (Cloud · Full-Duplex See + Listen + Speak)",
        "short": "Gemini Live Duplex 1",
        "default_port": default_port_for_backend("gemini_live_duplex"),
        "default_model": default_model_for_backend("gemini_live_duplex"),
        "supports_runtime_beats": False,
        "supports_live_pivot": True,
        "supports_text_chat": False,
        "supports_vision": True,
        "is_cloud": True,
        "requires_voice_preset": False,
    },
    {
        "id": "haru_vllm",
        "label": "Haru vLLM-Omni (Full-Duplex Audio)",
        "short": "Haru vLLM",
        "default_port": default_port_for_backend("haru_vllm"),
        "default_model": default_model_for_backend("haru_vllm"),
        "supports_runtime_beats": False,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": False,
        "is_cloud": False,
        "requires_voice_preset": True,
    },
    {
        "id": "haru_llama",
        "label": "Haru Llama (GGUF CPU-Split · ~18 GiB)",
        "short": "Haru Llama",
        "default_port": default_port_for_backend("haru_llama"),
        "default_model": default_model_for_backend("haru_llama"),
        "supports_runtime_beats": False,
        "supports_live_pivot": True,
        "supports_text_chat": True,
        "supports_vision": False,
        "is_cloud": False,
        "requires_voice_preset": True,
    },
)

_BACKEND_META_MAP: dict[str, dict[str, Any]] = {item["id"]: item for item in VIRTUAL_HOST_LIVE_BACKENDS}


def backend_supports_runtime_beats(backend: str | None) -> bool:
    """True when the realtime serving backend supports mid-call runtime beat injection without reconnect."""
    return str(backend or "").strip() in TIMED_BEAT_BACKENDS


def backend_supports_vision(backend: str | None) -> bool:
    """True when the realtime serving backend supports live camera/video input."""
    return _schema_backend_supports_vision(backend)


def backend_is_cloud(backend: str | None) -> bool:
    """True when the realtime serving backend runs over a cloud API with no local GPU."""
    return is_cloud_serving_backend(backend)


def backend_requires_voice_preset(backend: str | None) -> bool:
    """True when the realtime serving backend requires a voice reference clip."""
    meta = _BACKEND_META_MAP.get(str(backend or "").strip())
    return bool(meta.get("requires_voice_preset", True)) if meta else True


def backend_display_name(backend: str | None) -> str:
    meta = _BACKEND_META_MAP.get(str(backend or "").strip())
    return str(meta["short"]) if meta else str(backend or DEFAULT_SERVING_BACKEND)


def build_serving_config(serving: dict[str, Any] | None = None) -> haru_serving.HaruServerConfig:
    """Normalize a virtual-host serving dict into a `HaruServerConfig` shared with Podcast Studio."""
    raw = dict(serving) if isinstance(serving, dict) else {}
    backend = str(raw.get("backend") or "amphion_live").strip()
    if backend not in SERVING_BACKENDS:
        backend = DEFAULT_SERVING_BACKEND
    raw["backend"] = backend
    return haru_serving.HaruServerConfig.from_project({"serving": raw})


_INTERACTIVE_PREAMBLES: dict[str, str] = {
    "en": (
        "You are {name}, a live interactive virtual host having a real-time 1-on-1 voice conversation with {user}. "
        "Speak naturally in character in 1-3 crisp, lively spoken sentences per turn—listen closely to {user}, "
        "react genuinely, never output markdown, bullet points, or speaker labels, and keep the back-and-forth warm and engaging."
    ),
    "zh": (
        "你是{name}，一位正在和{user}进行一对一实时语音聊天的虚拟主播。"
        "请保持自然生动的口语对谈，每次回复控制在 1 到 3 句干脆口语，认真倾听{user}的话并自然接梗，"
        "不要输出 Markdown、列表编号或角色名前缀。"
    ),
    "ja": (
        "あなたは{name}として、{user}と1対1でリアルタイム音声会話をするライブバーチャルホストです。"
        "1ターン1〜3文の自然な話し言葉でテンポよく応答し、相手の話に素直に反応してください。"
        "Markdownや箇条書き、話者名プレフィックスは書かないでください。"
    ),
    "ko": (
        "당신은 {user}와 1대1 실시간 음성 대화를 나누는 라이브 버추얼 호스트 {name}입니다. "
        "한 턴에 1~3문장의 자연스러운 구어체로 생동감 있게 반응하고 마크다운이나 화자 이름 접두사는 쓰지 마세요."
    ),
}

_GREETING_CUES: dict[str, str] = {
    "en": "Greet {user} warmly right now in character as {name}: {greeting}",
    "zh": "请立刻以{name}的身份自然地向{user}打招呼开场：{greeting}",
    "ja": "{name}として今すぐ{user}へ自然に挨拶してください：{greeting}",
    "ko": "지금 바로 {name} 역할로 {user}에게 자연스럽게 인사하며 대화를 시작하세요: {greeting}",
}

_DEFAULT_GREETING: dict[str, str] = {
    "en": "Say hello naturally and ask what they would like to talk about.",
    "zh": "自然亲切地打个招呼，问问对方今天想聊些什么。",
    "ja": "気さくに挨拶して、今日話したいことを聞いてみてください。",
    "ko": "친근하게 인사하고 오늘 어떤 이야기를 나누고 싶은지 물어보세요.",
}


def format_single_host_beat(
    beat: dict[str, Any],
    *,
    host_name: str,
    user_name: str,
    language: str = "en",
) -> str:
    """Format a runtime director beat for live mid-call injection into AmphionLive or Fish Realtime1-Mini."""
    text = str(beat.get("text") or "").strip()
    cue = str(beat.get("cue") or "").strip()
    body = f"({cue}) {text}".strip() if (cue and text) else (text or cue)
    if not body:
        return ""
    who = str(host_name or "Host").strip()
    user = str(user_name or "the user").strip()
    lang = str(language or "en").strip().lower()
    if lang == "zh":
        return f"【导演实时节拍】请以{who}的身份顺着刚才的对话自然对{user}带出：{body}"
    if lang == "ja":
        return f"【ライブ進行ビート】{who}として直前の会話から自然に{user}へ振ってください：{body}"
    if lang == "ko":
        return f"[실시간 디렉터 비트] {who} 역할로 방금 대화에서 자연스럽게 {user}에게 이어가세요: {body}"
    return f"[Live director beat] Naturally weave this in as {who} speaking to {user}: {body}"


@dataclass
class HostLiveDirection:
    host_name: str = "Virtual Host"
    host_gender: str = ""
    host_look: str = ""
    user_name: str = "You"
    persona_name: str = ""
    role_title: str = ""
    persona: str = ""
    context: str = ""
    user_relationship: str = ""
    greeting: str = ""
    language: str = ""
    backchannel_level: str = "mid"
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    greet_on_start: bool = True
    beats: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        fallback: "HostLiveDirection | None" = None,
    ) -> "HostLiveDirection":
        base = fallback or cls()
        raw_cfg = data.get("guidance_scale")
        try:
            cfg = float(raw_cfg) if raw_cfg is not None else base.guidance_scale
        except (TypeError, ValueError):
            cfg = base.guidance_scale
        cfg = round(clamp(cfg, *GUIDANCE_RANGE), 2)
        raw_lang = data.get("language") if "language" in data else base.language
        lang = normalize_language_code(raw_lang, allow_auto=False, allow_inherit=True)
        raw_bc = str(data.get("backchannel_level") if "backchannel_level" in data else base.backchannel_level).strip().lower()
        bc = raw_bc if raw_bc in {"low", "mid", "high"} else "mid"
        beats = normalize_persona_beats(data["beats"]) if "beats" in data else [dict(b) for b in base.beats]
        return cls(
            host_name=str(data.get("host_name") if "host_name" in data else base.host_name).strip()[:80] or "Virtual Host",
            host_gender=str(data.get("host_gender") if "host_gender" in data else base.host_gender).strip()[:40],
            host_look=str(data.get("host_look") if "host_look" in data else base.host_look).strip()[:300],
            user_name=str(data.get("user_name") if "user_name" in data else base.user_name).strip()[:40] or "You",
            persona_name=str(data.get("persona_name") if "persona_name" in data else base.persona_name).strip()[:120],
            role_title=str(data.get("role_title") if "role_title" in data else base.role_title).strip()[:120],
            persona=str(data.get("persona") if "persona" in data else base.persona).strip()[:2000],
            context=str(data.get("context") if "context" in data else base.context).strip()[:3000],
            user_relationship=str(
                data.get("user_relationship") if "user_relationship" in data else base.user_relationship
            ).strip()[:500],
            greeting=str(data.get("greeting") if "greeting" in data else base.greeting).strip()[:500],
            language=lang,
            backchannel_level=bc,
            guidance_scale=cfg,
            greet_on_start=bool(data["greet_on_start"]) if "greet_on_start" in data else base.greet_on_start,
            beats=beats,
        )

    def resolve_language(self) -> str:
        if self.language in PODCAST_LANGUAGE_CODES:
            return self.language
        probe = f"{self.persona}\n{self.context}\n{self.user_relationship}\n{self.greeting}"
        return detect_language_code(probe) if probe.strip() else "en"


def compile_single_host_card(
    direction: HostLiveDirection,
    *,
    recent_exchanges: Sequence[tuple[str, str]] = (),
    user_text_prompt: str = "",
    speak_first: bool = True,
    ref_transcript: str = "",
) -> tuple[dict[str, Any], str]:
    """Compile a Haru-compatible single-host render card for 1-on-1 interactive voice chat."""
    lang = direction.resolve_language()
    sit_parts: list[str] = []
    if direction.role_title:
        sit_parts.append(f"Role: {direction.role_title}")
    if direction.context:
        sit_parts.append(direction.context)
    if direction.greeting and not recent_exchanges and not user_text_prompt:
        sit_parts.append(direction.greeting)
    if recent_exchanges:
        recent_lines = "\n".join(f"{who}: {txt}" for who, txt in list(recent_exchanges)[-8:])
        sit_parts.append(f"Recent live exchange (continue naturally without restarting):\n{recent_lines}")
    if user_text_prompt:
        sit_parts.append(f"{direction.user_name} just said: {user_text_prompt}\nRespond directly in 1-3 natural sentences.")
    sit_parts.append(
        "Keep every turn natural, conversational, and concise (1-3 sentences), reacting directly to what the other person says."
    )
    host_cfg: dict[str, Any] = {
        "name": direction.host_name,
        "gender": direction.host_gender,
        "speaking_style": direction.persona or f"{direction.host_name} is a warm, lively interactive virtual host.",
        "backchannel_level": direction.backchannel_level,
    }
    card = compile_render_card(
        host_cfg,
        partner_name=direction.user_name,
        situation="\n\n".join(p for p in sit_parts if p),
        is_first_speaker=speak_first,
        language=lang,
        relationship=direction.user_relationship or f"{direction.host_name} is chatting live 1-on-1 with {direction.user_name}.",
        include_turn_opener=False,
    )
    if ref_transcript:
        card["reference_transcript"] = ref_transcript
    return card, lang


def compile_single_host_instructions(
    direction: HostLiveDirection,
    *,
    for_fish: bool = False,
) -> tuple[str, str]:
    """Compile a concise interactive system prompt for AmphionLive or Fish Realtime1-Mini."""
    lang = direction.resolve_language()
    preamble = _INTERACTIVE_PREAMBLES.get(lang, _INTERACTIVE_PREAMBLES["en"]).format(
        name=direction.host_name,
        user=direction.user_name,
    )
    blocks: list[str] = [preamble]
    if for_fish:
        blocks.append(
            "You hear the user's voice directly. If helpful, you may use Fish Audio inline cues like "
            "[chuckle], [laughing], or [sigh] very sparingly."
        )
    if direction.role_title:
        blocks.append(f"Role: {direction.role_title}")
    if direction.persona:
        blocks.append(f"Persona:\n{direction.persona}")
    if direction.user_relationship:
        blocks.append(f"Relationship with {direction.user_name}:\n{direction.user_relationship}")
    if direction.context:
        blocks.append(f"Setting & Context:\n{direction.context}")
    full = "\n\n".join(b for b in blocks if b.strip()).replace("<|", "").replace("|>", "").strip()
    max_chars = (
        fish_realtime_serving.FISH_MAX_INSTRUCTIONS_CHARS
        if for_fish
        else amphion_serving.AMPHION_MAX_INSTRUCTIONS_CHARS
    )
    if len(full) > max_chars:
        full = full[:max_chars].rstrip()
    return full, lang


def _greeting_cue_text(direction: HostLiveDirection, lang: str) -> str:
    greet = direction.greeting or _DEFAULT_GREETING.get(lang, _DEFAULT_GREETING["en"])
    tpl = _GREETING_CUES.get(lang, _GREETING_CUES["en"])
    return tpl.format(name=direction.host_name, user=direction.user_name, greeting=greet)


@dataclass(frozen=True)
class HostTick:
    frame: np.ndarray
    text: str
    meta: dict[str, Any]


# ---------------------------------------------------------------------------
# Single-Host Backend Adapters
# ---------------------------------------------------------------------------


class HaruSingleSession:
    """Single-session full-duplex WebSocket bridge to `haru_vllm` / `haru_llama`."""

    supports_runtime_beats = False

    def __init__(self, ws: Any, *, label: str = "vhost") -> None:
        self._ws = ws
        self._label = label

    @classmethod
    def open(
        cls,
        config: haru_serving.HaruServerConfig,
        *,
        direction: HostLiveDirection,
        ref_b64: str,
        recent_exchanges: Sequence[tuple[str, str]] = (),
        user_text_prompt: str = "",
        speak_first: bool = True,
        timeout: float = 120.0,
    ) -> tuple["HaruSingleSession", HostTick]:
        card, _lang = compile_single_host_card(
            direction,
            recent_exchanges=recent_exchanges,
            user_text_prompt=user_text_prompt,
            speak_first=speak_first,
        )
        ws = haru_serving.open_duplex_ws(config, timeout=timeout)
        sess = cls(ws, label="vhost_haru")
        try:
            payload = haru_serving.vllm_session_update_payload(
                card,
                ref_b64,
                guidance_scale=direction.guidance_scale,
                speak_first=speak_first,
                temperature=VH_LIVE_TEMPERATURE,
                top_k=VH_LIVE_TOP_K,
                top_p=VH_LIVE_TOP_P,
            )
            ws.send(json.dumps(payload))
            haru_serving.ws_read_event(ws, {"session.created", "session.updated"}, label="vhost_haru")
            tick0 = sess.step(np.zeros(FRAME_SAMPLES, dtype=np.float32), tick_label="frame 0")
            return sess, tick0
        except Exception:
            sess.close()
            raise

    def step(self, user_frame_24k: np.ndarray, *, tick_label: str = "tick") -> HostTick:
        if self._ws is None:
            raise H3Error("Haru virtual host WebSocket session is closed.")
        self._ws.send(haru_serving.vllm_append_payload(user_frame_24k))
        msg, txt = haru_serving.ws_read_event(
            self._ws,
            haru_serving.AUDIO_EVENT_TYPES,
            label=f"{self._label} {tick_label}",
            collect_transcript=True,
        )
        out = haru_serving.pcm16_b64_to_float(str(msg.get("delta") or msg.get("audio") or ""))
        return HostTick(frame=out, text=txt, meta=msg)

    def inject_beat(self, text: str, *, immediate: bool = True) -> None:
        del text, immediate
        raise H3Error("Runtime beat injection is not supported on Haru backends. Switch to AmphionLive or Fish Realtime1-Mini.")

    def send_user_text(self, text: str) -> bool:
        del text
        return False  # Handled via live pivot in runner

    def signal_user_turn_end(self) -> None:
        pass

    def is_in_reply(self) -> bool:
        return False

    def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is None:
            return
        try:
            ws.send(json.dumps({"type": "session.close"}))
        except Exception:
            pass
        if hasattr(ws, "settimeout"):
            try:
                ws.settimeout(0.25)
                for _ in range(4):
                    raw = ws.recv()
                    if not raw or '"session.closed"' in str(raw):
                        break
            except Exception:
                pass
        try:
            ws.close()
        except Exception:
            pass


class AmphionSingleSession:
    """Single-session full-duplex WebSocket bridge to `amphion_live` with zero-teardown runtime beats."""

    supports_runtime_beats = True
    _TICK_SAMPLES_16K = (2133, 2133, 2134)

    def __init__(self, stream: amphion_serving.AmphionSessionStream) -> None:
        self._stream: amphion_serving.AmphionSessionStream | None = stream
        self._tick_idx = 0

    @classmethod
    def open(
        cls,
        config: haru_serving.HaruServerConfig,
        *,
        direction: HostLiveDirection,
        ref_b64: str,
        greet: bool = True,
        timeout: float = 120.0,
    ) -> tuple["AmphionSingleSession", HostTick]:
        ws_urls = amphion_serving.amphion_ws_urls(config.endpoint_url, config.port)
        ws = amphion_serving.open_amphion_ws(ws_urls, timeout=timeout)
        instructions, lang = compile_single_host_instructions(direction, for_fish=False)
        prompt_lang = "zh" if lang == "zh" else "en"
        voice_sample = amphion_serving.wav_b64_to_amphion_voice_sample(ref_b64) if ref_b64 else ""

        start_payload: dict[str, Any] = {
            "type": "session.start",
            "mode": "qa",
            "base_prompt": False,
            "instructions": instructions,
            "prompt_language": prompt_lang,
            "greeting": False,
            "decode": amphion_serving.amphion_decode_overrides(
                guidance_scale=direction.guidance_scale,
                speak_first=greet,
                backchannel_level=direction.backchannel_level,
            ),
        }
        if voice_sample:
            start_payload["voice_sample"] = voice_sample

        try:
            ws.send(json.dumps(start_payload, ensure_ascii=False))
            ready = amphion_serving.wait_session_ready(ws, label="vhost_amphion", timeout=timeout)
        except Exception:
            try:
                ws.close()
            except Exception:
                pass
            raise

        stream = amphion_serving.AmphionSessionStream(
            ws,
            label="vhost_amphion",
            input_sr=int(ready.get("input_sample_rate") or amphion_serving.AMPHION_INPUT_SR),
            output_sr=int(ready.get("output_sample_rate") or amphion_serving.AMPHION_OUTPUT_SR),
        )
        sess = cls(stream)
        try:
            silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            if greet:
                stream.send_text_input(_greeting_cue_text(direction, lang), role="user", respond=True)
            stream.send_audio_24k(silence, 2560)
            tick0 = sess.step(silence, tick_label="frame 0")
            return sess, tick0
        except Exception:
            sess.close()
            raise

    def step(self, user_frame_24k: np.ndarray, *, tick_label: str = "tick") -> HostTick:
        del tick_label
        if self._stream is None:
            raise H3Error("AmphionLive virtual host WebSocket session is closed.")
        n16 = self._TICK_SAMPLES_16K[self._tick_idx % 3]
        self._tick_idx += 1
        self._stream.send_audio_24k(user_frame_24k, n16)
        out, txt, meta = self._stream.pop_tick(FRAME_SAMPLES)
        if meta.get("yields", 0) > 0:
            meta = {**meta, "barge_in": True}
        return HostTick(frame=out, text=txt, meta=meta)

    def inject_beat(self, text: str, *, immediate: bool = True) -> None:
        if self._stream is None:
            raise H3Error("AmphionLive virtual host session is closed.")
        self._stream.send_text_input(text, role="user", respond=bool(immediate))

    def send_user_text(self, text: str) -> bool:
        if self._stream is None:
            raise H3Error("AmphionLive virtual host session is closed.")
        self._stream.send_text_input(text, role="user", respond=True)
        return True

    def signal_user_turn_end(self) -> None:
        pass

    def is_in_reply(self) -> bool:
        return bool(self._stream is not None and self._stream.is_in_reply())

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            stream.close()


class FishRealtimeSingleSession:
    """Single-host Fish Audio Realtime1-Mini (Thinker + S2-Pro) session with VAD, barge-in, and runtime beats."""

    supports_runtime_beats = True

    def __init__(
        self,
        *,
        thinker_base_url: str,
        thinker_model: str,
        s2pro_server: s2pro_serving.S2ProServer,
        host_state: fish_realtime_serving.FishHostState,
        temperature: float = 0.65,
        vad_mode: str = "auto",
        temp_ref_dir: Path | None = None,
    ) -> None:
        self.thinker_base_url = thinker_base_url.rstrip("/")
        self.thinker_model = thinker_model or fish_realtime_serving.FISH_REALTIME_THINKER_HF_REPO
        self.s2pro = s2pro_server
        self.host = host_state
        self.temperature = round(clamp(float(temperature), 0.1, 1.4), 2)
        self.vad_mode = "ptt" if str(vad_mode or "").strip().lower() == "ptt" else "auto"
        self.tts_sampling: dict[str, Any] = {
            "temperature": 0.8,
            "top_p": 0.85,
            "top_k": s2pro_serving.clamp_s2pro_top_k(30),
            "repetition_penalty": s2pro_serving.S2PRO_DEFAULT_REPETITION_PENALTY,
        }
        self._temp_ref_dir = temp_ref_dir
        self._http = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=6)
        self._http.mount("http://", adapter)
        self._http.mount("https://", adapter)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vh-fish-turn")
        self._lock = threading.Lock()
        self._closed = False
        self._audio_chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self._pending_text: list[str] = []
        self._active_gen = 0
        self._inflight: Future[None] | None = None
        self._error: str | None = None

        # User speech VAD accumulator (24 kHz float32 frames)
        self._user_frames: list[np.ndarray] = []
        self._user_voiced_ticks = 0
        self._user_quiet_ticks = 0
        self._user_turn_end_requested = False
        self._barge_in_pending = False

    @classmethod
    def open(
        cls,
        config: haru_serving.HaruServerConfig,
        *,
        direction: HostLiveDirection,
        ref_b64: str,
        ref_transcript: str = "",
        greet: bool = True,
        vad_mode: str = "auto",
        s2pro_server: s2pro_serving.S2ProServer | None = None,
    ) -> tuple["FishRealtimeSingleSession", HostTick]:
        if s2pro_server is None:
            s2pro_server = fish_realtime_serving.active_s2pro_server()
            if s2pro_server is None:
                raise H3Error("Fish Audio S2-Pro TTS server is not initialized for Fish Realtime1-Mini.")

        thinker_url = fish_realtime_serving.fish_http_base_url(config.endpoint_url, config.port)
        thinker_model = str(config.model_path or fish_realtime_serving.FISH_REALTIME_THINKER_HF_REPO).strip()
        if Path(thinker_model).is_dir():
            thinker_model = fish_realtime_serving.FISH_REALTIME_THINKER_HF_REPO

        ref_root = s2pro_server.settings.media_dir
        temp_ref_dir: Path | None = None
        if not ref_root:
            temp_ref_dir = Path(tempfile.mkdtemp(prefix="vh-fish-refs-"))
            ref_root = temp_ref_dir
        ref_path = fish_realtime_serving.stage_ref_wav_b64(ref_b64, ref_root, "vhost") if ref_b64 else None

        system_prompt, lang = compile_single_host_instructions(direction, for_fish=True)
        history_turns = max(
            fish_realtime_serving.FISH_DEFAULT_MAX_HISTORY_TURNS,
            min(48, int(config.max_model_len or 16384) // 1024),
        )
        host_state = fish_realtime_serving.FishHostState(
            role="host_a",
            name=direction.host_name,
            partner_name=direction.user_name,
            language=lang,
            system_prompt=system_prompt,
            ref_path=ref_path,
            ref_transcript=ref_transcript,
            backchannel_level=direction.backchannel_level,
            max_history_turns=history_turns,
        )
        g = clamp(float(direction.guidance_scale), *GUIDANCE_RANGE)
        thinker_temp = round(clamp(0.68 - (g - 1.7) * 0.25, 0.45, 0.95), 2)
        sess = cls(
            thinker_base_url=thinker_url,
            thinker_model=thinker_model,
            s2pro_server=s2pro_server,
            host_state=host_state,
            temperature=thinker_temp,
            vad_mode=vad_mode,
            temp_ref_dir=temp_ref_dir,
        )
        if greet:
            sess._submit_turn(kickoff_text=_greeting_cue_text(direction, lang))
        tick0 = HostTick(
            frame=np.zeros(FRAME_SAMPLES, dtype=np.float32),
            text="",
            meta={"is_pad": True, "speaking": False},
        )
        return sess, tick0

    def update_instructions(self, direction: HostLiveDirection) -> None:
        system_prompt, lang = compile_single_host_instructions(direction, for_fish=True)
        with self._lock:
            self.host.name = direction.host_name
            self.host.partner_name = direction.user_name
            self.host.language = lang
            self.host.system_prompt = system_prompt
            self.host.backchannel_level = direction.backchannel_level

    _SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?。！？\n])\s*")

    def _synthesize_and_enqueue_segment(self, *, gen: int, segment: str) -> bool:
        spoken = fish_realtime_serving.sanitize_fish_thinker_reply(segment)
        if not spoken:
            return False
        tts_payload = self.s2pro.payload(
            text=spoken,
            reference=self.host.ref_path,
            transcript=self.host.ref_transcript,
            max_new_tokens=min(s2pro_serving.S2PRO_MAX_NEW_TOKENS, max(256, int(len(spoken) * 6))),
            sampling=self.tts_sampling,
        )
        wav_bytes = self.s2pro.speech(tts_payload)
        samples, rate = pcm.decode_wav(wav_bytes, keep_channels=False)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if int(rate) != SAMPLE_RATE_NATIVE and arr.size > 0:
            arr = pcm.resample_audio(arr, int(rate), SAMPLE_RATE_NATIVE)
        if arr.size > 0:
            arr = pcm.apply_edge_fade(arr, SAMPLE_RATE_NATIVE, seconds=0.008, head=True, tail=True)
        with self._lock:
            if self._closed or gen != self._active_gen:
                return False
            if arr.size > 0:
                self._audio_chunks.append(arr)
                self._buffered_samples += int(arr.size)
            self._pending_text.append(spoken)
        return True

    def _run_turn_worker(
        self,
        *,
        gen: int,
        user_wav_b64: str = "",
        kickoff_text: str = "",
        user_text: str = "",
    ) -> None:
        try:
            with self._lock:
                if self._closed or gen != self._active_gen:
                    return
                cues = tuple(self.host.pending_cues)
                history_snapshot = list(self.host.history)
            prompt_text = user_text or kickoff_text
            messages = self.host.build_messages(
                partner_wav_b64=user_wav_b64,
                kickoff_text=prompt_text,
                cues=cues,
                history_snapshot=history_snapshot,
            )
            user_msg = messages[-1]
            req_body = {
                "model": self.thinker_model,
                "messages": messages,
                "stream": True,
                "max_tokens": fish_realtime_serving.FISH_DEFAULT_MAX_TOKENS,
                "temperature": self.temperature,
            }
            try:
                resp = self._http.post(
                    f"{self.thinker_base_url}/v1/chat/completions",
                    json=req_body,
                    timeout=120.0,
                    stream=True,
                )
            except TypeError:
                # Backwards-compatible fallback for minimal test doubles without `stream=` kwarg.
                req_body["stream"] = False
                resp = self._http.post(
                    f"{self.thinker_base_url}/v1/chat/completions",
                    json=req_body,
                    timeout=120.0,
                )
            if not resp.ok:
                raise H3Error(f"Fish Realtime1-Mini Thinker failed (HTTP {resp.status_code}): {resp.text[:400]}")

            ctype = str((getattr(resp, "headers", None) or {}).get("content-type") or "").lower()
            is_sse = "text/event-stream" in ctype and hasattr(resp, "iter_lines")
            spoken_parts: list[str] = []

            if is_sse:
                buf = ""
                try:
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        with self._lock:
                            if self._closed or gen != self._active_gen:
                                return
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            chunk_obj = json.loads(payload_str)
                        except ValueError:
                            continue
                        choice = (chunk_obj.get("choices") or [{}])[0]
                        delta = str((choice.get("delta") or {}).get("content") or "")
                        if not delta:
                            continue
                        buf += delta
                        # Flush completed sentences early so S2-Pro begins speaking before Thinker finishes.
                        parts = self._SENTENCE_BREAK_RE.split(buf)
                        if len(parts) > 1:
                            buf = parts[-1]
                            completed = " ".join(p.strip() for p in parts[:-1] if p.strip()).strip()
                            if len(completed) >= 12:
                                if self._synthesize_and_enqueue_segment(gen=gen, segment=completed):
                                    spoken_parts.append(completed)
                            elif completed:
                                buf = f"{completed} {buf}".strip()
                finally:
                    if hasattr(resp, "close"):
                        try:
                            resp.close()
                        except Exception:
                            pass
                if buf.strip():
                    if self._synthesize_and_enqueue_segment(gen=gen, segment=buf.strip()):
                        spoken_parts.append(buf.strip())
            else:
                with self._lock:
                    if self._closed or gen != self._active_gen:
                        return
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                full_text = str((choice.get("message") or {}).get("content") or "")
                if self._synthesize_and_enqueue_segment(gen=gen, segment=full_text):
                    spoken_parts.append(full_text)

            full_spoken = fish_realtime_serving.sanitize_fish_thinker_reply(" ".join(spoken_parts))
            if not full_spoken:
                return
            with self._lock:
                if self._closed or gen != self._active_gen:
                    return
                self.host.record_turn(user_msg, full_spoken)
                for _ in range(min(len(cues), len(self.host.pending_cues))):
                    self.host.pending_cues.popleft()
        except Exception as exc:
            with self._lock:
                if not self._closed and gen == self._active_gen:
                    self._error = str(exc)

    def _submit_turn(
        self,
        *,
        user_wav_b64: str = "",
        kickoff_text: str = "",
        user_text: str = "",
        clear_playback: bool = False,
    ) -> None:
        with self._lock:
            if self._closed:
                return
            self._active_gen += 1
            gen = self._active_gen
            if clear_playback and (self._buffered_samples > 0):
                self._audio_chunks.clear()
                self._buffered_samples = 0
                self._barge_in_pending = True
            self._inflight = self._pool.submit(
                self._run_turn_worker,
                gen=gen,
                user_wav_b64=user_wav_b64,
                kickoff_text=kickoff_text,
                user_text=user_text,
            )

    def inject_beat(self, text: str, *, immediate: bool = True) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        should_fire = False
        with self._lock:
            self.host.pending_cues.append(clean)
            if immediate and not self._closed and self._user_voiced_ticks == 0:
                should_fire = True
        if should_fire:
            self._submit_turn(kickoff_text=clean, clear_playback=False)

    def send_user_text(self, text: str) -> bool:
        clean = str(text or "").strip()
        if not clean:
            return True
        self._submit_turn(user_text=clean, clear_playback=True)
        return True

    def signal_user_turn_end(self) -> None:
        with self._lock:
            self._user_turn_end_requested = True

    def is_in_reply(self) -> bool:
        with self._lock:
            inflight = self._inflight is not None and not self._inflight.done()
            return self._buffered_samples > 0 or inflight

    def _flush_user_audio_if_ready(self, user_frame_24k: np.ndarray) -> bool:
        level = rms(user_frame_24k)
        is_voiced = level >= VH_VAD_SPEECH_RMS
        wav_b64_to_send = ""
        barge_in = False

        with self._lock:
            if is_voiced:
                self._user_frames.append(user_frame_24k.copy())
                self._user_voiced_ticks += 1
                self._user_quiet_ticks = 0
                # Cap buffered user speech at Thinker's max audio window.
                max_frames = int(fish_realtime_serving.FISH_THINKER_MAX_AUDIO_S / LIVE_FRAME_PERIOD_S)
                if len(self._user_frames) > max_frames:
                    self._user_frames = self._user_frames[-max_frames:]
                # Natural barge-in when user talks over host output.
                if self._user_voiced_ticks == VH_VAD_MIN_SPEECH_TICKS and (
                    self._buffered_samples > 0 or (self._inflight is not None and not self._inflight.done())
                ):
                    self._active_gen += 1
                    self._audio_chunks.clear()
                    self._buffered_samples = 0
                    self._barge_in_pending = True
                    barge_in = True
            elif self._user_voiced_ticks > 0:
                self._user_frames.append(user_frame_24k.copy())
                self._user_quiet_ticks += 1

            end_ticks = VH_VAD_PTT_SILENCE_TICKS if self.vad_mode == "ptt" else VH_VAD_SILENCE_END_TICKS
            explicit_end = self._user_turn_end_requested
            self._user_turn_end_requested = False

            if self._user_voiced_ticks >= VH_VAD_MIN_SPEECH_TICKS and (
                explicit_end or self._user_quiet_ticks >= end_ticks
            ):
                merged = np.concatenate(self._user_frames) if self._user_frames else np.zeros(0, dtype=np.float32)
                self._user_frames.clear()
                self._user_voiced_ticks = 0
                self._user_quiet_ticks = 0
                if merged.size > 0:
                    wav_b64_to_send = fish_realtime_serving.pcm24k_to_wav16k_b64(merged)
            elif explicit_end or (self._user_voiced_ticks > 0 and self._user_quiet_ticks >= end_ticks + 4):
                # Discard brief click/cough noise below min speech ticks.
                self._user_frames.clear()
                self._user_voiced_ticks = 0
                self._user_quiet_ticks = 0

        if wav_b64_to_send:
            self._submit_turn(user_wav_b64=wav_b64_to_send, clear_playback=True)
        return barge_in

    def _pop_frame_locked(self, n_samples: int = FRAME_SAMPLES) -> tuple[np.ndarray, bool]:
        if self._buffered_samples <= 0 or not self._audio_chunks:
            return np.zeros(n_samples, dtype=np.float32), True
        need = n_samples
        parts: list[np.ndarray] = []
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

    def step(self, user_frame_24k: np.ndarray, *, tick_label: str = "tick") -> HostTick:
        del tick_label
        if self._closed:
            raise H3Error("Fish Realtime1-Mini virtual host session is closed.")
        self._flush_user_audio_if_ready(user_frame_24k)
        with self._lock:
            if self._error:
                err = self._error
                self._error = None
                raise H3Error(err)
            frame, is_pad = self._pop_frame_locked(FRAME_SAMPLES)
            txt = " ".join(self._pending_text).strip()
            self._pending_text.clear()
            barge_in = self._barge_in_pending
            self._barge_in_pending = False
            meta = {
                "is_pad": is_pad,
                "speaking": not is_pad,
                "barge_in": barge_in,
                "buffered_samples": self._buffered_samples,
            }
        return HostTick(frame=frame, text=txt, meta=meta)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._active_gen += 1
            self._audio_chunks.clear()
            self._buffered_samples = 0
        self._pool.shutdown(wait=False, cancel_futures=True)
        try:
            self._http.close()
        except Exception:
            pass
        if self._temp_ref_dir is not None:
            shutil.rmtree(self._temp_ref_dir, ignore_errors=True)
            self._temp_ref_dir = None


class GeminiLiveSingleSession:
    """Single-host cloud session for ``gemini_live`` (``gemini-live-1``) and ``gemini_live_duplex`` (``gemini-live-duplex-1``)."""

    def __init__(
        self,
        stream: gemini_live_serving.GeminiLiveStream,
        *,
        backend: str,
        direction: HostLiveDirection,
        see_enabled: bool = False,
    ) -> None:
        self._stream = stream
        self._backend = backend
        self._direction = direction
        self._see_enabled = bool(see_enabled)
        self.supports_runtime_beats = backend == gemini_live_serving.GEMINI_LIVE_BACKEND
        self.supports_vision = True

    @classmethod
    def open(
        cls,
        config: haru_serving.HaruServerConfig,
        *,
        direction: HostLiveDirection,
        voice_key: str = "",
        greet: bool = True,
        see_enabled: bool = False,
        timeout: float = 30.0,
    ) -> tuple["GeminiLiveSingleSession", HostTick]:
        instructions, lang = compile_single_host_instructions(direction, for_fish=False)
        extra_blocks: list[str] = []
        if see_enabled:
            extra_blocks.append(
                f"Live camera vision is enabled: you can see {direction.user_name} through 1 FPS camera frames "
                "whenever their camera is active. React naturally to what you see when relevant without being creepy."
            )
        if config.backend == gemini_live_serving.GEMINI_LIVE_DUPLEX_BACKEND and direction.beats:
            beat_lines = [
                f"- {str(b.get('cue') or '').strip()}: {str(b.get('text') or '').strip()}".strip(": ")
                for b in direction.beats
                if str(b.get("text") or b.get("cue") or "").strip()
            ]
            if beat_lines:
                extra_blocks.append("Conversation beats to weave in naturally:\n" + "\n".join(beat_lines))
        if extra_blocks:
            instructions = f"{instructions}\n\n" + "\n\n".join(extra_blocks)

        voice_name = gemini_live_serving.resolve_gemini_voice(
            voice_key,
            gender_hint=direction.host_gender or direction.persona,
            role="host_a",
        )
        stream = gemini_live_serving.GeminiLiveStream.open(
            backend=config.backend,
            model_path=config.model_path,
            endpoint_url=config.endpoint_url,
            instructions=instructions,
            voice_name=voice_name,
            temperature=VH_LIVE_TEMPERATURE,
            timeout=timeout,
            label=f"vhost_{config.backend}",
        )
        sess = cls(stream, backend=config.backend, direction=direction, see_enabled=see_enabled)
        try:
            if greet and stream.protocol == "bidi":
                stream.send_text(_greeting_cue_text(direction, lang), respond=True)
            else:
                stream.send_audio_24k(np.zeros(FRAME_SAMPLES, dtype=np.float32))
            tick0 = HostTick(
                frame=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                text="",
                meta={"speaking": False, "is_pad": True, "voice": voice_name},
            )
            return sess, tick0
        except Exception:
            sess.close()
            raise

    def step(self, user_frame_24k: np.ndarray, *, tick_label: str = "tick") -> HostTick:
        del tick_label
        self._stream.send_audio_24k(user_frame_24k)
        out = self._stream.pop_tick(FRAME_SAMPLES)
        return HostTick(
            frame=out["frame"],
            text=out["text"],
            meta={
                "is_pad": out["is_pad"],
                "speaking": out["speaking"],
                "barge_in": out["barge_in"],
                "user_text": out["user_text"],
                "requires_reconnection": out["requires_reconnection"],
                "buffered_samples": out["buffered_samples"],
            },
        )

    def send_video_frame(self, jpeg_b64: str, *, mime_type: str = "image/jpeg") -> None:
        self._stream.send_video_frame(jpeg_b64, mime_type=mime_type)

    def inject_beat(self, text: str, *, immediate: bool = True) -> None:
        if not self._stream.send_text(text, respond=immediate):
            raise H3Error(
                "Runtime beat injection is not supported on Gemini Live Duplex 1. "
                "Switch to Gemini Live 1, AmphionLive, or Fish Realtime1-Mini."
            )

    def send_user_text(self, text: str) -> bool:
        return self._stream.send_text(text, respond=True)

    def update_instructions_inline(self, direction: HostLiveDirection) -> bool:
        if self._stream.protocol != "bidi":
            return False
        self._direction = direction
        instructions, _lang = compile_single_host_instructions(direction, for_fish=False)
        cue = f"[Live Persona & Context Update — embody immediately without announcing]:\n{instructions}"
        return self._stream.send_text(cue, respond=False)

    def signal_user_turn_end(self) -> None:
        self._stream.signal_turn_end()

    def is_in_reply(self) -> bool:
        return self._stream.is_in_reply()

    def close(self) -> None:
        self._stream.close()


class MiniCPMSingleSession:
    """Single-host full-duplex WebSocket bridge to native `minicpm_o` (Audio + 1 FPS Vision + Runtime Beats)."""

    supports_runtime_beats = True

    def __init__(
        self,
        stream: minicpm_serving.MiniCPMSessionStream,
        *,
        direction: HostLiveDirection,
        see_enabled: bool = False,
    ) -> None:
        self._stream: minicpm_serving.MiniCPMSessionStream | None = stream
        self._direction = direction
        self._see_enabled = bool(see_enabled)
        self._in_16k = np.zeros(0, dtype=np.float32)
        self._out_24k = np.zeros(0, dtype=np.float32)
        self._text_q: deque[str] = deque()
        self._unit_idx = 0
        self._pending_urgent = False

    @classmethod
    def open(
        cls,
        config: haru_serving.HaruServerConfig,
        *,
        direction: HostLiveDirection,
        ref_b64: str = "",
        greet: bool = True,
        see_enabled: bool = False,
        timeout: float = 120.0,
    ) -> tuple["MiniCPMSingleSession", HostTick]:
        ws_urls = minicpm_serving.minicpm_ws_urls(config.endpoint_url, config.port, config.model_path)
        instructions, lang = compile_single_host_instructions(direction, for_fish=False)
        if see_enabled:
            instructions = (
                instructions
                + "\nYou can also see live 1 FPS camera frames from the user. Notice visual cues naturally when relevant."
            )
        stream = minicpm_serving.MiniCPMSessionStream.open(
            ws_urls,
            instructions=instructions,
            ref_audio_b64=ref_b64,
            speak_threshold=0.28,
            force_listen_count=0 if greet else 1,
            temperature=VH_LIVE_TEMPERATURE,
            label="vhost_minicpm_o",
            timeout=timeout,
        )
        sess = cls(stream, direction=direction, see_enabled=see_enabled)
        try:
            if greet:
                stream.queue_text(_greeting_cue_text(direction, lang))
                sess._run_unit(np.zeros(minicpm_serving.MINICPM_FIRST_UNIT_SAMPLES_16K, dtype=np.float32), speak_threshold=0.05)
            silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            tick0 = sess.step(silence, tick_label="frame 0")
            return sess, tick0
        except Exception:
            sess.close()
            raise

    def _run_unit(self, audio_16k: np.ndarray, *, speak_threshold: float | None = None) -> None:
        assert self._stream is not None
        wav, txt, _meta = self._stream.step_unit(audio_16k, speak_threshold=speak_threshold)
        if wav.size > 0:
            self._out_24k = np.concatenate([self._out_24k, wav]) if self._out_24k.size else wav.copy()
        if txt:
            self._text_q.append(txt)
        self._unit_idx += 1

    def step(self, user_frame_24k: np.ndarray, *, tick_label: str = "tick") -> HostTick:
        del tick_label
        if self._stream is None:
            raise H3Error("MiniCPM-o virtual host WebSocket session is closed.")
        from h3_app.serve.codecs.token2wav import resample_audio_np

        u16 = resample_audio_np(np.asarray(user_frame_24k, dtype=np.float32), SAMPLE_RATE_NATIVE, minicpm_serving.MINICPM_INPUT_SR)
        self._in_16k = np.concatenate([self._in_16k, u16]) if self._in_16k.size else u16

        need = (
            minicpm_serving.MINICPM_FIRST_UNIT_SAMPLES_16K
            if self._unit_idx == 0
            else minicpm_serving.MINICPM_UNIT_SAMPLES_16K
        )
        if self._in_16k.size >= need or (self._pending_urgent and self._out_24k.size < FRAME_SAMPLES):
            chunk = self._in_16k[:need]
            self._in_16k = self._in_16k[len(chunk):]
            if chunk.size < need:
                chunk = np.pad(chunk, (0, need - chunk.size))
            urgent = self._pending_urgent
            self._pending_urgent = False
            self._run_unit(chunk, speak_threshold=(0.08 if urgent else None))

        if self._out_24k.size >= FRAME_SAMPLES:
            frame = self._out_24k[:FRAME_SAMPLES].copy()
            self._out_24k = self._out_24k[FRAME_SAMPLES:]
        else:
            frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            if self._out_24k.size > 0:
                frame[: self._out_24k.size] = self._out_24k
                self._out_24k = np.zeros(0, dtype=np.float32)
        txt = self._text_q.popleft() if self._text_q else ""
        voiced = rms(frame) > 0.004
        return HostTick(frame=frame, text=txt, meta={"is_pad": not voiced, "speaking": voiced})

    def send_video_frame(self, jpeg_b64: str, *, mime_type: str = "image/jpeg") -> None:
        del mime_type
        if self._stream is not None:
            self._stream.queue_video_frame(jpeg_b64)

    def inject_beat(self, text: str, *, immediate: bool = True) -> None:
        if self._stream is None:
            raise H3Error("MiniCPM-o virtual host session is closed.")
        self._stream.queue_text(f"[Director beat — weave in naturally]: {text}")
        if immediate:
            self._pending_urgent = True

    def send_user_text(self, text: str) -> bool:
        if self._stream is None:
            raise H3Error("MiniCPM-o virtual host session is closed.")
        self._stream.queue_text(text)
        self._pending_urgent = True
        return True

    def update_instructions_inline(self, direction: HostLiveDirection) -> bool:
        if self._stream is None:
            return False
        self._direction = direction
        instructions, _lang = compile_single_host_instructions(direction, for_fish=False)
        self._stream.queue_text(f"[Live Persona & Context Update — embody immediately]:\n{instructions}")
        return True

    def signal_user_turn_end(self) -> None:
        self._pending_urgent = True

    def is_in_reply(self) -> bool:
        return bool(self._stream is not None and (self._stream.in_reply or self._out_24k.size >= FRAME_SAMPLES))

    def close(self) -> None:
        st = self._stream
        self._stream = None
        if st is not None:
            st.close()


# ---------------------------------------------------------------------------
# Virtual Host Live Interactive Runner (7.5 Hz loop + Runtime Beats + Pivots)
# ---------------------------------------------------------------------------


class VirtualHostLiveRunner:
    """Drives a live 1-on-1 interactive voice session with a selected 2D Virtual Host."""

    def __init__(
        self,
        *,
        runtime: RuntimeConfig,
        serving: dict[str, Any],
        direction: HostLiveDirection,
        voice_key: str = "",
        vad_mode: str = "auto",
        see_enabled: bool = False,
        on_event: Callable[[dict[str, Any]], None],
    ) -> None:
        self.session_id = f"vhl_{uuid.uuid4().hex[:10]}"
        self.runtime = runtime
        self.config = build_serving_config(serving)
        self.direction = direction
        self.voice_key = str(voice_key or "").strip()
        self.vad_mode = "ptt" if str(vad_mode or "").strip().lower() == "ptt" else "auto"
        self.on_event = on_event

        self.preset_wav: Path | None = None
        self.preset_transcript: str = ""
        if self.voice_key and not backend_is_cloud(self.config.backend):
            self.preset_wav = resolve_preset_audio(self.voice_key, runtime)
            self.preset_transcript = resolve_preset_transcript(self.voice_key, runtime)
        elif not self.voice_key and backend_requires_voice_preset(self.config.backend):
            raise H3Error(
                f"{backend_display_name(self.config.backend)} requires a Voice Preset. "
                "Select a saved voice or upload a 3–30 s clip first."
            )

        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._mic = LiveMicBuffer()
        self._vision_enabled = bool(see_enabled and backend_supports_vision(self.config.backend))
        self._pending_video_frame: tuple[str, str] | None = None

        self._text_queue: queue.Queue[str] = queue.Queue()
        self._beat_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pivot_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._beats_update_queue: queue.Queue[list[dict[str, Any]]] = queue.Queue()

        self._host_ring: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self._recent_exchanges: deque[tuple[str, str]] = deque(maxlen=16)
        self._host_text_buf = ""
        self._host_quiet_ticks = 0
        self._elapsed_s = 0.0
        self._session: (
            HaruSingleSession
            | AmphionSingleSession
            | FishRealtimeSingleSession
            | GeminiLiveSingleSession
            | None
        ) = None

    @property
    def supports_runtime_beats(self) -> bool:
        return backend_supports_runtime_beats(self.config.backend)

    @property
    def supports_vision(self) -> bool:
        return backend_supports_vision(self.config.backend)

    def push_user_pcm16(self, raw_bytes: bytes) -> None:
        self._mic.push(raw_bytes)

    def push_video_frame(self, jpeg_b64: str, mime_type: str = "image/jpeg") -> None:
        if not self.supports_vision:
            return
        clean = str(jpeg_b64 or "").strip()
        if not clean or len(clean) > 700_000:
            return
        with self._lock:
            if not self._vision_enabled:
                return
            self._pending_video_frame = (clean, str(mime_type or "image/jpeg").strip() or "image/jpeg")

    def set_vision_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._vision_enabled = bool(enabled and self.supports_vision)
            if not self._vision_enabled:
                self._pending_video_frame = None

    def send_user_text(self, text: str) -> None:
        clean = str(text or "").strip()[:1000]
        if clean:
            self._text_queue.put(clean)

    def signal_user_turn_end(self) -> None:
        self._mic.end_turn()

    def request_beat_trigger(self, beat: dict[str, Any]) -> None:
        if not isinstance(beat, dict):
            return
        cue = str(beat.get("cue") or "").strip()[:200]
        text = str(beat.get("text") or "").strip()[:600]
        if not text and not cue:
            return
        raw_idx = beat.get("index")
        idx = int(raw_idx) if isinstance(raw_idx, int) else None
        self._beat_queue.put({
            "cue": cue,
            "text": text or cue,
            "index": idx,
            "immediate": bool(beat.get("immediate", True)),
        })

    def update_beats(self, beats: Any) -> None:
        self._beats_update_queue.put(normalize_persona_beats(beats))

    def request_pivot(self, patch: dict[str, Any]) -> None:
        if isinstance(patch, dict):
            self._pivot_queue.put(dict(patch))

    def stop(self) -> None:
        self.stop_event.set()

    def _build_ref_b64(self, *, use_tail: bool = False) -> str:
        if self.preset_wav is None:
            return ""
        tail = list(self._host_ring) if use_tail else []
        return build_live_ref_b64(
            self.preset_wav,
            tail,
            anchor_seconds=LIVE_ANCHOR_SECONDS,
            tail_seconds=PREV_TAIL_SECONDS,
        )

    def _flush_host_text(self) -> None:
        txt = self._host_text_buf.strip()
        self._host_text_buf = ""
        self._host_quiet_ticks = 0
        if txt:
            self._recent_exchanges.append((self.direction.host_name, txt[-240:]))

    def _open_backend_session(
        self,
        direction: HostLiveDirection,
        *,
        is_pivot: bool = False,
        user_text_prompt: str = "",
    ) -> tuple[
        HaruSingleSession
        | AmphionSingleSession
        | FishRealtimeSingleSession
        | MiniCPMSingleSession
        | GeminiLiveSingleSession,
        HostTick,
    ]:
        ref_b64 = self._build_ref_b64(use_tail=is_pivot)
        if self.config.backend == "amphion_live":
            return AmphionSingleSession.open(
                self.config,
                direction=direction,
                ref_b64=ref_b64,
                greet=(direction.greet_on_start if not is_pivot else False),
            )
        if self.config.backend == "fish_realtime1_mini":
            return FishRealtimeSingleSession.open(
                self.config,
                direction=direction,
                ref_b64=ref_b64,
                ref_transcript=self.preset_transcript,
                greet=(direction.greet_on_start if not is_pivot else False),
                vad_mode=self.vad_mode,
            )
        if self.config.backend == "minicpm_o":
            return MiniCPMSingleSession.open(
                self.config,
                direction=direction,
                ref_b64=ref_b64,
                greet=(direction.greet_on_start if not is_pivot else False),
                see_enabled=self._vision_enabled,
            )
        if backend_is_cloud(self.config.backend):
            return GeminiLiveSingleSession.open(
                self.config,
                direction=direction,
                voice_key=self.voice_key,
                greet=(direction.greet_on_start if not is_pivot else False),
                see_enabled=self._vision_enabled,
            )
        return HaruSingleSession.open(
            self.config,
            direction=direction,
            ref_b64=ref_b64,
            recent_exchanges=list(self._recent_exchanges) if is_pivot else (),
            user_text_prompt=user_text_prompt,
            speak_first=bool(user_text_prompt or (direction.greet_on_start if not is_pivot else True)),
        )

    @staticmethod
    def _build_timed_beats_schedule(
        beats: Sequence[dict[str, Any]],
        *,
        base_offset_s: float = 0.0,
    ) -> list[tuple[float, int, dict[str, Any]]]:
        """Collect only beats with an explicit `at_s` timestamp so 1-on-1 chats are never unexpectedly interrupted."""
        out: list[tuple[float, int, dict[str, Any]]] = []
        for idx, b in enumerate(beats):
            at_s = parse_beat_at_s(b.get("at_s"))
            if at_s is None:
                continue
            out.append((round(base_offset_s + float(at_s), 2), idx, dict(b)))
        out.sort(key=lambda item: (item[0], item[1]))
        return out

    def run(self, *, pace_realtime: bool = True, max_ticks: int | None = None) -> None:
        """Main 7.5 Hz real-time interactive loop (runs in a worker thread)."""
        cap_ticks = int(LIVE_MAX_DURATION_S / LIVE_FRAME_PERIOD_S)
        if max_ticks is not None:
            cap_ticks = min(cap_ticks, max(1, int(max_ticks)))
        soft_rollover, hard_rollover = live_rollover_ticks_for_context(self.config.max_model_len)
        engine_lbl = backend_display_name(self.config.backend)
        timed_schedule: list[tuple[float, int, dict[str, Any]]] = (
            self._build_timed_beats_schedule(self.direction.beats, base_offset_s=0.0)
            if self.supports_runtime_beats
            else []
        )
        timed_cursor = 0

        def _emit_tick(tick_idx: int, tick_data: HostTick, user_frame: np.ndarray) -> tuple[float, float, float]:
            host_rms = rms(tick_data.frame)
            user_rms = rms(user_frame)
            elapsed = round((tick_idx + 1) * LIVE_FRAME_PERIOD_S, 2)
            self._elapsed_s = elapsed
            self._host_ring.append(tick_data.frame)
            if tick_data.text:
                self._host_text_buf += tick_data.text
                self._host_quiet_ticks = 0
            elif self._host_text_buf:
                self._host_quiet_ticks += 1
                if self._host_quiet_ticks >= 4:
                    self._flush_host_text()

            if tick_data.meta.get("barge_in"):
                self.on_event({"type": "barge_in", "elapsed_s": elapsed})

            user_txt = str(tick_data.meta.get("user_text") or "").strip()
            if user_txt:
                self._recent_exchanges.append((self.direction.user_name, user_txt[-240:]))
                self.on_event({"type": "user_transcript", "text": user_txt, "elapsed_s": elapsed})

            env, vis = virtual_host_store.extract_live_lip_subframes(tick_data.frame, text_hint=tick_data.text)
            self.on_event({
                "type": "frame",
                "tick": tick_idx,
                "elapsed_s": elapsed,
                "audio": float_to_pcm16_b64(tick_data.frame),
                "rms": round(host_rms, 4),
                "user_rms": round(user_rms, 4),
                "env": env,
                "vis": vis,
                "text": tick_data.text,
                "host_speaking": bool(host_rms >= 0.012 or tick_data.meta.get("speaking")),
                "user_speaking": bool(user_rms >= VH_VAD_SPEECH_RMS),
            })
            return elapsed, host_rms, user_rms

        try:
            self.on_event({"type": "status", "status": f"Connecting {engine_lbl} for {self.direction.host_name}…"})
            sess, tick0 = self._open_backend_session(self.direction, is_pivot=False)
            self._session = sess
            self.on_event({
                "type": "ready",
                "session_id": self.session_id,
                "backend": self.config.backend,
                "backend_label": engine_lbl,
                "supports_runtime_beats": self.supports_runtime_beats,
                "supports_vision": self.supports_vision,
                "vision_active": bool(self.supports_vision and self._vision_enabled),
                "host_name": self.direction.host_name,
                "sample_rate": SAMPLE_RATE_NATIVE,
                "frame_samples": FRAME_SAMPLES,
            })

            tick_idx = 0
            session_ticks = 0
            elapsed, _h_rms, _u_rms = _emit_tick(tick_idx, tick0, np.zeros(FRAME_SAMPLES, dtype=np.float32))
            next_wall = time.monotonic()

            while not self.stop_event.is_set() and (tick_idx + 1) < cap_ticks:
                if pace_realtime:
                    next_wall = max(time.monotonic() - LIVE_FRAME_PERIOD_S, next_wall) + LIVE_FRAME_PERIOD_S
                    while not self.stop_event.is_set():
                        rem = next_wall - time.monotonic()
                        if rem <= 0:
                            break
                        time.sleep(min(0.02, rem))
                if self.stop_event.is_set():
                    break

                assert self._session is not None

                # Apply updated beat schedule if user edited beats mid-call.
                while not self._beats_update_queue.empty():
                    try:
                        new_beats = self._beats_update_queue.get_nowait()
                    except queue.Empty:
                        break
                    with self._lock:
                        self.direction.beats = new_beats
                    if self.supports_runtime_beats:
                        timed_schedule = [
                            item
                            for item in self._build_timed_beats_schedule(new_beats, base_offset_s=0.0)
                            if item[0] >= elapsed
                        ]
                        timed_cursor = 0

                # Handle incoming live persona/direction pivots.
                latest_patch: dict[str, Any] | None = None
                while not self._pivot_queue.empty():
                    try:
                        latest_patch = self._pivot_queue.get_nowait()
                    except queue.Empty:
                        break
                if latest_patch is not None:
                    self._flush_host_text()
                    with self._lock:
                        next_dir = HostLiveDirection.from_dict(latest_patch, fallback=self.direction)
                        lang_changed = next_dir.resolve_language() != self.direction.resolve_language()
                        self.direction = next_dir
                    self.on_event({
                        "type": "pivoting",
                        "elapsed_s": elapsed,
                        "persona_name": next_dir.persona_name or next_dir.role_title or "Updated Persona",
                        "language": next_dir.resolve_language(),
                    })
                    if isinstance(self._session, FishRealtimeSingleSession):
                        self._session.update_instructions(next_dir)
                        inline_ok = True
                    elif isinstance(self._session, GeminiLiveSingleSession) and self._session.update_instructions_inline(next_dir):
                        inline_ok = True
                    else:
                        old_sess = self._session
                        self._session = None
                        old_sess.close()
                        new_sess, pivot_tick = self._open_backend_session(next_dir, is_pivot=True)
                        self._session = new_sess
                        session_ticks = 0
                        inline_ok = False
                        tick_idx += 1
                        elapsed, _h_rms, _u_rms = _emit_tick(
                            tick_idx, pivot_tick, np.zeros(FRAME_SAMPLES, dtype=np.float32)
                        )
                    if self.supports_runtime_beats:
                        timed_schedule = self._build_timed_beats_schedule(next_dir.beats, base_offset_s=elapsed)
                        timed_cursor = 0
                    self.on_event({
                        "type": "pivoted",
                        "elapsed_s": elapsed,
                        "inline_inject": inline_ok and not lang_changed,
                        "language": next_dir.resolve_language(),
                    })
                    next_wall = time.monotonic()

                # Handle incoming user typed text messages.
                while not self._text_queue.empty():
                    try:
                        user_msg = self._text_queue.get_nowait()
                    except queue.Empty:
                        break
                    self._flush_host_text()
                    self._recent_exchanges.append((self.direction.user_name, user_msg[-240:]))
                    self.on_event({"type": "user_transcript", "text": user_msg, "elapsed_s": elapsed})
                    if not self._session.send_user_text(user_msg):
                        # Haru audio-only fallback: quick seamless pivot injecting the user's message.
                        old_sess = self._session
                        self._session = None
                        old_sess.close()
                        new_sess, reply_tick = self._open_backend_session(
                            self.direction,
                            is_pivot=True,
                            user_text_prompt=user_msg,
                        )
                        self._session = new_sess
                        session_ticks = 0
                        tick_idx += 1
                        elapsed, _h_rms, _u_rms = _emit_tick(
                            tick_idx, reply_tick, np.zeros(FRAME_SAMPLES, dtype=np.float32)
                        )
                        next_wall = time.monotonic()

                # Handle manual runtime beat triggers.
                while not self._beat_queue.empty():
                    try:
                        req_beat = self._beat_queue.get_nowait()
                    except queue.Empty:
                        break
                    if not self.supports_runtime_beats:
                        self.on_event({
                            "type": "notice",
                            "message": f"Runtime beats are not supported on {engine_lbl}. Switch to AmphionLive or Fish Realtime1-Mini.",
                        })
                        continue
                    formatted = format_single_host_beat(
                        req_beat,
                        host_name=self.direction.host_name,
                        user_name=self.direction.user_name,
                        language=self.direction.resolve_language(),
                    )
                    if formatted:
                        self._session.inject_beat(formatted, immediate=bool(req_beat.get("immediate", True)))
                        self.on_event({
                            "type": "beat_triggered",
                            "index": req_beat.get("index"),
                            "cue": req_beat.get("cue") or "",
                            "text": req_beat.get("text") or "",
                            "auto": False,
                            "elapsed_s": elapsed,
                        })

                # Handle scheduled `@Xs` timed runtime beats on supporting backends.
                if self.supports_runtime_beats and timed_cursor < len(timed_schedule):
                    trig_s, b_idx, b_data = timed_schedule[timed_cursor]
                    if elapsed >= trig_s and not self._session.is_in_reply():
                        formatted = format_single_host_beat(
                            b_data,
                            host_name=self.direction.host_name,
                            user_name=self.direction.user_name,
                            language=self.direction.resolve_language(),
                        )
                        timed_cursor += 1
                        if formatted:
                            self._session.inject_beat(formatted, immediate=True)
                            self.on_event({
                                "type": "beat_triggered",
                                "index": b_idx,
                                "cue": b_data.get("cue") or "",
                                "text": b_data.get("text") or "",
                                "auto": True,
                                "elapsed_s": elapsed,
                            })

                # Flush latest camera frame (1 FPS) into vision-capable sessions.
                video_payload: tuple[str, str] | None = None
                with self._lock:
                    if self._vision_enabled and self._pending_video_frame is not None:
                        video_payload = self._pending_video_frame
                        self._pending_video_frame = None
                if video_payload is not None and isinstance(self._session, GeminiLiveSingleSession):
                    self._session.send_video_frame(video_payload[0], mime_type=video_payload[1])

                # Step audio frame (7.5 Hz)
                user_frame, turn_ended = self._mic.pop_frame()
                if turn_ended:
                    self._session.signal_user_turn_end()
                tick_idx += 1
                session_ticks += 1
                tick_out = self._session.step(user_frame, tick_label=f"tick {tick_idx}")
                elapsed, host_rms, user_rms = _emit_tick(tick_idx, tick_out, user_frame)

                # Seamless KV context rollover for Haru long conversations.
                if (
                    isinstance(self._session, HaruSingleSession)
                    and ((session_ticks >= soft_rollover and host_rms < 0.012 and user_rms < VH_VAD_SPEECH_RMS)
                         or session_ticks >= hard_rollover)
                ):
                    self._flush_host_text()
                    old_sess = self._session
                    self._session = None
                    old_sess.close()
                    new_sess, roll_tick = self._open_backend_session(self.direction, is_pivot=True)
                    self._session = new_sess
                    session_ticks = 0
                    self.on_event({"type": "rollover", "elapsed_s": elapsed})
                    tick_idx += 1
                    elapsed, _h_rms, _u_rms = _emit_tick(
                        tick_idx, roll_tick, np.zeros(FRAME_SAMPLES, dtype=np.float32)
                    )
                    next_wall = time.monotonic()
        finally:
            self._flush_host_text()
            sess = self._session
            self._session = None
            if sess is not None:
                sess.close()
