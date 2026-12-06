"""Shared speaker preset binding, 24 kHz mono silence-trimmed conditioning, and Haru render_card builder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Callable
import wave

import numpy as np

from h3_app import audio_tools
from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.audio import voice_design as shared_voice_design
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

from .schema import (
    ANCHOR_SECONDS,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    SAMPLE_RATE_NATIVE,
    normalize_language_code,
)

MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 180.0  # 3 minutes
MIN_TAIL_VOICED_SECONDS = 1.0
TAIL_VOICED_RMS = 0.012

# Exact trained character-card templates from higurashi-ai/Haru (`haru/haru/assets/card_templates.json`).
# Using non-standard headers causes Haru to stay silent or drift off-topic.
HARU_CARD_TEMPLATES: dict[str, dict[str, Any]] = {
    "en": {
        "lead": "You are the person described below, talking with the other person by voice.",
        "headers": {
            "persona": "[Your Persona]",
            "name": "[Your Name]",
            "gender": "[Your Gender]",
            "backchannel": "[Your Backchannels]",
            "other_name": "[The Other Person's Name]",
            "relationship": "[Relationship]",
            "situation": "[Situation]",
        },
        "gender": {"female": "female", "male": "male"},
        "backchannel": {"low": "sparse", "mid": "moderate", "high": "frequent"},
        "relationship_default": "{name} and {partner} are friendly co-hosts recording a conversational podcast together.",
        "persona_fallback": "{name} is an engaging, articulate podcast co-host who reacts naturally and keeps the conversation flowing.",
        "language_rule": "Language rule: Speak strictly in natural English throughout the entire conversation. Do not switch to another language.",
        "key_points_prefix": "Key points you want to bring up naturally: ",
    },
    "zh": {
        "lead": "你是下面描述的人物，正在和对方进行语音对话。",
        "headers": {
            "persona": "【你的人物设定】",
            "name": "【你的名字】",
            "gender": "【你的性别】",
            "backchannel": "【你的附和】",
            "other_name": "【对方的名字】",
            "relationship": "【关系】",
            "situation": "【情境】",
        },
        "gender": {"female": "女性", "male": "男性"},
        "backchannel": {"low": "少", "mid": "适量", "high": "多"},
        "relationship_default": "{name}和{partner}是默契的播客搭档，正在一起录制对谈节目。",
        "persona_fallback": "{name}是一位思路清晰、表达自然的播客主持人，善于倾听并接住搭档的话题。",
        "language_rule": "语言要求：全程只使用自然流畅的中文对话，不要夹杂或切换到英文或其他语言。",
        "key_points_prefix": "你这一段重点想聊的内容：",
    },
    "ja": {
        "lead": "あなたは以下の人物として、相手と音声で会話します。",
        "headers": {
            "persona": "【あなたの人物設定】",
            "name": "【あなたの名前】",
            "gender": "【あなたの性別】",
            "backchannel": "【あなたの相づち】",
            "other_name": "【相手の名前】",
            "relationship": "【関係性】",
            "situation": "【状況】",
        },
        "gender": {"female": "女性", "male": "男性"},
        "backchannel": {"low": "少なめ", "mid": "普通", "high": "多め"},
        "relationship_default": "{name}と{partner}はポッドキャストの共同ホストです。",
        "persona_fallback": "{name}は自然なテンポで会話を楽しむポッドキャストのホストです。",
        "language_rule": "言語ルール：会話全体を通して自然な日本語のみで話してください。他の言語に切り替えないでください。",
        "key_points_prefix": "自然に話したいポイント：",
    },
    "ko": {
        "lead": "당신은 아래에 설명된 인물이며, 상대방과 음성으로 대화합니다.",
        "headers": {
            "persona": "[당신의 인물 설정]",
            "name": "[당신의 이름]",
            "gender": "[당신의 성별]",
            "backchannel": "[당신의 맞장구]",
            "other_name": "[상대방의 이름]",
            "relationship": "[관계]",
            "situation": "[상황]",
        },
        "gender": {"female": "여성", "male": "남성"},
        "backchannel": {"low": "적음", "mid": "보통", "high": "많음"},
        "relationship_default": "{name}와 {partner}는 함께 팟캐스트를 진행하는 공동 호스트입니다.",
        "persona_fallback": "{name}는 자연스럽게 대화를 이끌고 공감하는 팟캐스트 진행자입니다.",
        "language_rule": "언어 규칙: 대화 전체를 자연스러운 한국어로만 진행하세요. 다른 언어로 전환하지 마세요.",
        "key_points_prefix": "자연스럽게 이야기하고 싶은 핵심 내용: ",
    },
    "es": {
        "lead": "Eres la persona descrita a continuación y conversas de viva voz con la otra persona.",
        "headers": {
            "persona": "[Tu perfil]",
            "name": "[Tu nombre]",
            "gender": "[Tu género]",
            "backchannel": "[Tus respuestas breves]",
            "other_name": "[Nombre de la otra persona]",
            "relationship": "[Relación]",
            "situation": "[Situación]",
        },
        "gender": {"female": "mujer", "male": "hombre"},
        "backchannel": {"low": "pocas", "mid": "moderadas", "high": "muchas"},
        "relationship_default": "{name} y {partner} son copresentadores de un pódcast conversacional.",
        "persona_fallback": "{name} es un presentador de pódcast cercano y expresivo que conversa con naturalidad.",
        "language_rule": "Regla de idioma: Habla únicamente en español natural durante toda la conversación. No cambies de idioma.",
        "key_points_prefix": "Puntos clave que quieres comentar con naturalidad: ",
    },
    "fr": {
        "lead": "Vous êtes la personne décrite ci-dessous et vous parlez de vive voix avec l'autre personne.",
        "headers": {
            "persona": "[Votre profil]",
            "name": "[Votre nom]",
            "gender": "[Votre genre]",
            "backchannel": "[Vos réactions d'écoute]",
            "other_name": "[Nom de l'autre personne]",
            "relationship": "[Relation]",
            "situation": "[Situation]",
        },
        "gender": {"female": "femme", "male": "homme"},
        "backchannel": {"low": "peu", "mid": "modérées", "high": "fréquentes"},
        "relationship_default": "{name} et {partner} coaniment un podcast conversationnel ensemble.",
        "persona_fallback": "{name} est un animateur de podcast chaleureux et vif qui réagit naturellement.",
        "language_rule": "Règle de langue : Parlez uniquement en français naturel tout au long de la conversation. Ne changez pas de langue.",
        "key_points_prefix": "Points clés à aborder naturellement : ",
    },
    "de": {
        "lead": "Du bist die unten beschriebene Person und sprichst mit der anderen Person.",
        "headers": {
            "persona": "[Deine Persona]",
            "name": "[Dein Name]",
            "gender": "[Dein Geschlecht]",
            "backchannel": "[Deine kurzen Rückmeldungen]",
            "other_name": "[Name der anderen Person]",
            "relationship": "[Beziehung]",
            "situation": "[Situation]",
        },
        "gender": {"female": "weiblich", "male": "männlich"},
        "backchannel": {"low": "wenige", "mid": "mittel", "high": "häufig"},
        "relationship_default": "{name} und {partner} moderieren gemeinsam einen lockeren Podcast.",
        "persona_fallback": "{name} ist ein lebendiger, aufmerksamer Podcast-Moderator mit natürlichem Gesprächsstil.",
        "language_rule": "Sprachregel: Sprich während des gesamten Gesprächs ausschließlich natürliches Deutsch. Wechsle nicht die Sprache.",
        "key_points_prefix": "Punkte, die du natürlich einbringen möchtest: ",
    },
    "pt": {
        "lead": "Você é a pessoa descrita abaixo e conversa por voz com a outra pessoa.",
        "headers": {
            "persona": "[Seu perfil]",
            "name": "[Seu nome]",
            "gender": "[Seu gênero]",
            "backchannel": "[Suas respostas curtas]",
            "other_name": "[Nome da outra pessoa]",
            "relationship": "[Relação]",
            "situation": "[Situação]",
        },
        "gender": {"female": "mulher", "male": "homem"},
        "backchannel": {"low": "poucas", "mid": "moderadas", "high": "muitas"},
        "relationship_default": "{name} e {partner} apresentam juntos um podcast descontraído.",
        "persona_fallback": "{name} é um apresentador de podcast expressivo que conversa com naturalidade.",
        "language_rule": "Regra de idioma: Fale exclusivamente em português natural durante toda a conversa. Não mude de idioma.",
        "key_points_prefix": "Pontos principais que você quer trazer naturalmente: ",
    },
    "ru": {
        "lead": "Вы — человек, описанный ниже, и разговариваете вслух с собеседником.",
        "headers": {
            "persona": "[Ваш образ]",
            "name": "[Ваше имя]",
            "gender": "[Ваш пол]",
            "backchannel": "[Ваши короткие реплики]",
            "other_name": "[Имя собеседника]",
            "relationship": "[Отношения]",
            "situation": "[Ситуация]",
        },
        "gender": {"female": "женщина", "male": "мужчина"},
        "backchannel": {"low": "мало", "mid": "умеренно", "high": "много"},
        "relationship_default": "{name} и {partner} — соведущие разговорного подкаста.",
        "persona_fallback": "{name} — живой и внимательный ведущий подкаста, говорящий естественно и увлечённо.",
        "language_rule": "Языковое правило: Говорите исключительно на естественном русском языке на протяжении всей беседы. Не переключайтесь на другие языки.",
        "key_points_prefix": "Ключевые мысли, которые стоит естественно обсудить: ",
    },
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_FEMALE_RE = re.compile(r"\b(?:female|woman|girl|soprano|alto|mezzo|she|her)\b|女", re.IGNORECASE)
_MALE_RE = re.compile(r"\b(?:male|man|boy|baritone|tenor|bass|he|him)\b|男", re.IGNORECASE)
_AUTO_PLACEHOLDER_RE = re.compile(r"^Reference voice sample for .+ \(24 kHz mono\)\.$")

_LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ru": "Russian",
}


def rms(samples: np.ndarray) -> float:
    """Root-mean-square amplitude of a float sample array (0.0 when empty)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def equal_power_gains(pan: float) -> tuple[float, float]:
    """Return `(left_gain, right_gain)` under constant-power pan law for `pan` in `[-1.0, 1.0]`."""
    clamped = max(-1.0, min(1.0, float(pan)))
    theta = (clamped + 1.0) * (math.pi / 4.0)
    return math.cos(theta), math.sin(theta)


def detect_language_code(text: str) -> str:
    """Detect primary Haru language code (`en`, `zh`, `ja`, `ko`, `ru`, ...) from spoken/script text."""
    s = str(text or "").strip()
    if not s:
        return "en"
    kana = len(_KANA_RE.findall(s))
    hangul = len(_HANGUL_RE.findall(s))
    cyrillic = len(_CYRILLIC_RE.findall(s))
    cjk = len(_CJK_RE.findall(s))
    latin = len(_LATIN_RE.findall(s))
    if kana >= 2:
        return "ja"
    if hangul >= 2:
        return "ko"
    if cyrillic >= 3 and cyrillic >= latin:
        return "ru"
    if cjk >= 3 and cjk * 2 >= latin:
        return "zh"
    return "en"


def voice_design_language_for_code(code: str) -> str:
    """Map a Haru language code (`en`, `zh`, ...) to its Voice Design language name (`English`, `Chinese`, ...)."""
    norm = normalize_language_code(code, allow_auto=True)
    return _LANGUAGE_NAMES.get(norm, "Auto")


def voice_design_language_for_text(preview_text: str, requested: str = "Auto", *, project_language: str = "") -> str:
    """Resolve `Auto` to an explicit Voice Design language using explicit project language or `preview_text`."""
    req = str(requested or "Auto").strip()
    if req and req.lower() != "auto":
        return req
    proj_norm = normalize_language_code(project_language, allow_auto=True)
    if proj_norm in PODCAST_LANGUAGE_CODES:
        return _LANGUAGE_NAMES.get(proj_norm, "Auto")
    code = detect_language_code(preview_text)
    return _LANGUAGE_NAMES.get(code, "Auto")


def detect_project_language(project: dict[str, Any]) -> str:
    """Detect the dominant spoken language from a podcast project's text (ignoring explicit override)."""
    chunks: list[str] = []
    for sc in project.get("scenes") or []:
        for turn in sc.get("display_script") or []:
            txt = str(turn.get("text") or "").strip()
            if txt:
                chunks.append(txt)
        cues = sc.get("haru_cues") or {}
        for k in ("situation_a", "situation_b"):
            txt = str(cues.get(k) or "").strip()
            if txt:
                chunks.append(txt)
    if not chunks:
        chunks.append(str(project.get("topic_or_draft") or ""))
        chunks.append(str(project.get("title") or ""))
    return detect_language_code("\n".join(chunks))


def resolve_project_language(project: dict[str, Any]) -> str:
    """Return the project's explicit Haru language code (`en`, `zh`, ...), or auto-detected fallback."""
    explicit = normalize_language_code(project.get("language"), allow_auto=True)
    if explicit in PODCAST_LANGUAGE_CODES:
        return explicit
    return detect_project_language(project)


def resolve_scene_language(project: dict[str, Any], scene: dict[str, Any] | None) -> str:
    """Return a scene's explicit Haru language override, else the project's resolved language."""
    if isinstance(scene, dict):
        scene_lang = normalize_language_code(scene.get("language"), allow_auto=False, allow_inherit=True)
        if scene_lang in PODCAST_LANGUAGE_CODES:
            return scene_lang
    return resolve_project_language(project)


def _preset_language_code(transcript: str) -> str:
    txt = str(transcript or "").strip()
    if not txt or _AUTO_PLACEHOLDER_RE.match(txt):
        return ""
    return detect_language_code(txt)


def check_language_mismatches(project: dict[str, Any], runtime: RuntimeConfig) -> list[str]:
    """Warn if a bound speaker preset's language disagrees with the episode's or a chapter's target language."""
    proj_lang = resolve_project_language(project)
    scene_overrides = {
        resolve_scene_language(project, sc)
        for sc in (project.get("scenes") or [])
        if normalize_language_code(sc.get("language"), allow_auto=False, allow_inherit=True) in PODCAST_LANGUAGE_CODES
    }
    target_langs = [proj_lang, *sorted(scene_overrides - {proj_lang})]
    warnings: list[str] = []
    for role, label in (("host_a", "Host A"), ("host_b", "Host B")):
        spk = (project.get("speakers") or {}).get(role) or {}
        pkey = str(spk.get("preset_id") or "").strip()
        if not pkey:
            continue
        try:
            preset = shared_speakers.load_speaker(pkey, runtime)
        except Exception:
            continue
        preset_lang = _preset_language_code(preset.transcript)
        if not preset_lang:
            continue
        for target_lang in target_langs:
            if preset_lang != target_lang:
                p_name = _LANGUAGE_NAMES.get(preset_lang, preset_lang)
                t_name = _LANGUAGE_NAMES.get(target_lang, target_lang)
                warnings.append(
                    f"{label} ({preset.name}) uses a {p_name} voice clip, "
                    f"but the target podcast language is {t_name}. "
                    f"Haru's reference audio strongly drives spoken language — bind or synthesize a {t_name} voice "
                    f"in Step 2, or switch the Language setting to {p_name} to prevent random language switching."
                )
    return warnings


@dataclass(frozen=True)
class PreparedReference:
    wav_path: Path
    original_seconds: float
    trimmed_seconds: float
    lead_trimmed_s: float
    trail_trimmed_s: float
    sample_rate: int = SAMPLE_RATE_NATIVE
    channels: int = 1


def load_mono_24k(source: str | Path) -> np.ndarray:
    """Decode any supported audio clip into float32 mono at 24 kHz without relying on ffmpeg for plain WAV."""
    src = Path(source)
    if src.suffix.lower() == ".wav":
        try:
            samples, rate = pcm.decode_wav(src.read_bytes(), keep_channels=False)
            if rate != SAMPLE_RATE_NATIVE:
                samples = pcm.resample_audio(samples, rate, SAMPLE_RATE_NATIVE)
            return np.asarray(samples, dtype=np.float32).reshape(-1)
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="podcast-ref-") as tmp:
        wav_24k = pcm.extract_mono_wav(src, Path(tmp) / "mono_24k.wav", sample_rate=SAMPLE_RATE_NATIVE)
        samples, _rate = pcm.decode_wav(wav_24k.read_bytes(), keep_channels=False)
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def prepare_haru_reference(source_path: str | Path, target_wav: str | Path) -> PreparedReference:
    """Auto-strip leading/trailing silence, enforce 3 s–3 min single-speaker duration, and write 24 kHz mono WAV."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Reference audio file not found: {src}")

    samples = load_mono_24k(src)
    orig_sec = len(samples) / float(SAMPLE_RATE_NATIVE)
    if len(samples) == 0:
        raise H3Error("The uploaded reference clip contains no audio.")

    silent = pcm.silent_frames(samples, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
    frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
    voiced_indices = np.flatnonzero(~silent)
    if len(voiced_indices) == 0:
        raise H3Error("The reference clip is silent after noise gating; provide clear speech (3 s–3 min).")

    pad_frames = max(1, int(round(0.06 / pcm.FRAME_SECONDS)))
    start_frame = max(0, int(voiced_indices[0]) - pad_frames)
    end_frame = min(len(silent), int(voiced_indices[-1]) + 1 + pad_frames)

    start_sample = start_frame * frame_len
    end_sample = min(len(samples), end_frame * frame_len)
    trimmed = samples[start_sample:end_sample]

    lead_trimmed = start_sample / float(SAMPLE_RATE_NATIVE)
    trail_trimmed = max(0.0, (len(samples) - end_sample) / float(SAMPLE_RATE_NATIVE))
    trimmed_sec = len(trimmed) / float(SAMPLE_RATE_NATIVE)

    if trimmed_sec < MIN_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too short after trimming silence ({trimmed_sec:.2f} s). "
            f"Haru requires between {MIN_REFERENCE_SECONDS:.0f} s and 3 minutes of clean single-speaker audio."
        )
    if trimmed_sec > MAX_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too long ({trimmed_sec:.1f} s). "
            "Haru reference streams must be between 3 seconds and 3 minutes."
        )

    out_path = pcm.write_wav(trimmed, SAMPLE_RATE_NATIVE, Path(target_wav))
    return PreparedReference(
        wav_path=out_path,
        original_seconds=round(orig_sec, 3),
        trimmed_seconds=round(trimmed_sec, 3),
        lead_trimmed_s=round(lead_trimmed, 3),
        trail_trimmed_s=round(trail_trimmed, 3),
        sample_rate=SAMPLE_RATE_NATIVE,
        channels=1,
    )


def chain_reference_samples(
    preset_wav: str | Path,
    prev_samples: np.ndarray | None,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> np.ndarray:
    """Build `[<=20 s Shared Preset Anchor] + [<=3.5 s voiced tail]` float32 24 kHz mono samples."""
    anchor_samples = load_mono_24k(preset_wav)
    max_anchor = int(round(anchor_seconds * SAMPLE_RATE_NATIVE))
    if len(anchor_samples) > max_anchor:
        anchor_samples = anchor_samples[:max_anchor]

    parts = [anchor_samples]
    if prev_samples is not None and len(prev_samples) > 0:
        arr = np.asarray(prev_samples, dtype=np.float32).reshape(-1)
        # Only splice the tail when it carries clear voiced speech (>= 1.0 s),
        # so a silent or noisy take never poisons downstream voice conditioning.
        silent = pcm.silent_frames(arr, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
        voiced = np.flatnonzero(~silent)
        voiced_sec = len(voiced) * pcm.FRAME_SECONDS
        if len(voiced) > 0 and voiced_sec >= MIN_TAIL_VOICED_SECONDS:
            frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
            voiced_end = min(len(arr), (int(voiced[-1]) + 3) * frame_len)
            trimmed_prev = arr[:voiced_end]
            tail_len = int(round(tail_seconds * SAMPLE_RATE_NATIVE))
            tail = trimmed_prev[-tail_len:] if len(trimmed_prev) > tail_len else trimmed_prev
            if len(tail) > 0 and rms(tail) >= TAIL_VOICED_RMS:
                # Tiny 20 ms room-tone splice between preset anchor and previous tail.
                gap = np.zeros(int(0.02 * SAMPLE_RATE_NATIVE), dtype=np.float32)
                parts.extend([gap, tail])

    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def build_scene_reference_chain(
    preset_wav: str | Path,
    prev_scene_wav: str | Path | None,
    target_wav: str | Path,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> Path:
    """Build `[<=20 s Shared Preset Anchor] + [3.5 s tail of Scene k-1]` at 24 kHz mono for ripple-safe continuity."""
    prev_samples = load_mono_24k(prev_scene_wav) if prev_scene_wav is not None and Path(prev_scene_wav).is_file() else None
    chained = chain_reference_samples(
        preset_wav,
        prev_samples,
        anchor_seconds=anchor_seconds,
        tail_seconds=tail_seconds,
    )
    return pcm.write_wav(chained, SAMPLE_RATE_NATIVE, Path(target_wav))


def list_shared_presets(runtime: RuntimeConfig) -> list[dict[str, Any]]:
    """Read the repository's existing speaker preset store shared across Drama 3, Soundstage, and Podcast."""
    out: list[dict[str, Any]] = []
    for group in shared_speakers.list_groups(runtime):
        for preset in shared_speakers.list_speakers(runtime, group):
            dur = _probe_duration_seconds(preset.audio)
            out.append({
                "key": preset.key,
                "name": preset.name,
                "group": preset.group,
                "description": preset.description,
                "transcript": preset.transcript,
                "language": _preset_language_code(preset.transcript),
                "duration_s": round(dur, 2) if dur is not None else None,
                "valid_for_haru": dur is not None and MIN_REFERENCE_SECONDS <= dur <= MAX_REFERENCE_SECONDS,
            })
    return out


def _probe_duration_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                return (wf.getnframes() / float(rate)) if rate else None
        except Exception:
            pass
    try:
        samples = load_mono_24k(path)
        return len(samples) / float(SAMPLE_RATE_NATIVE)
    except Exception:
        return None


def save_uploaded_preset(
    name: str,
    upload_path: str | Path,
    runtime: RuntimeConfig,
    *,
    transcript: str = "",
    description: str = "",
    group: str = "Podcast",
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Validate, trim silence, resample to 24 kHz mono, and save into the shared speaker preset registry."""
    with tempfile.TemporaryDirectory(prefix="podcast-upload-") as tmp:
        prepared = prepare_haru_reference(upload_path, Path(tmp) / "reference_24k.wav")
        effective_transcript = str(transcript or "").strip() or (
            f"Reference voice sample for {name} ({prepared.trimmed_seconds:.1f}s, 24 kHz mono)."
        )
        preset = shared_speakers.save_speaker(
            name=name,
            audio=prepared.wav_path,
            transcript=effective_transcript,
            runtime=runtime,
            description=description,
            group=group,
        )
    return preset, prepared


def design_and_save_preset(
    name: str,
    description: str,
    preview_text: str,
    runtime: RuntimeConfig,
    *,
    engine: str = shared_voice_design.ENGINE_QWEN,
    language: str = "Auto",
    group: str = "Podcast",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    unload_after: bool = True,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Synthesize a voice via the repo's Voice Design engine, save into shared presets, and unload worker VRAM."""
    resolved_lang = voice_design_language_for_text(preview_text, language)
    try:
        candidates = shared_voice_design.design_voice_candidates(
            description=description,
            preview_text=preview_text,
            runtime=runtime,
            engine=engine,
            language=resolved_lang,
            count=1,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        best = next((c for c in candidates if c.audio_path is not None and c.audio_path.is_file()), None)
        if best is None:
            err = next((c.error for c in candidates if c.error), "Voice Design returned no audio.")
            raise H3Error(err)
        preset, prepared = save_uploaded_preset(
            name=name,
            upload_path=best.audio_path,
            runtime=runtime,
            transcript=best.transcript or preview_text,
            description=description,
            group=group,
        )
        return preset, prepared
    finally:
        # Step 2 VRAM lifecycle: unload Voice Design worker once preset WAV(s) are cached to disk.
        if unload_after:
            audio_tools.stop()


def resolve_preset_audio(preset_key: str, runtime: RuntimeConfig) -> Path:
    """Resolve a shared preset key to its audio file path on disk."""
    if not str(preset_key or "").strip():
        raise H3Error("Bind a speaker preset for both Host A and Host B before rendering.")
    preset = shared_speakers.load_speaker(preset_key, runtime)
    return preset.audio


def _infer_haru_gender_key(host_cfg: dict[str, Any]) -> str:
    probe = f"{host_cfg.get('voice_description') or ''} {host_cfg.get('gender') or ''} {host_cfg.get('speaking_style') or ''}"
    if _FEMALE_RE.search(probe):
        return "female"
    if _MALE_RE.search(probe):
        return "male"
    return ""


def _infer_backchannel_level(backchannels: list[str]) -> str:
    n = len(backchannels or [])
    if n == 0:
        return "low"
    if n >= 4:
        return "high"
    return "mid"


def compile_render_card(
    host_cfg: dict[str, Any],
    *,
    partner_name: str,
    situation: str,
    is_first_speaker: bool,
    director_tweak: str = "",
    language: str = "",
    key_lines: list[str] | None = None,
) -> dict[str, Any]:
    """Build Haru's official trained character card matching `haru/assets/card_templates.json`."""
    name = str(host_cfg.get("name") or "Host").strip()
    style = str(host_cfg.get("speaking_style") or "").strip()
    backchannels = [str(b).strip() for b in (host_cfg.get("backchannels") or []) if str(b).strip()]

    lang = language if language in HARU_CARD_TEMPLATES else detect_language_code(
        f"{situation}\n{' '.join(key_lines or [])}\n{style}"
    )
    tmpl = HARU_CARD_TEMPLATES.get(lang, HARU_CARD_TEMPLATES["en"])
    headers = tmpl["headers"]

    # Persona: natural description in the matching language (avoid mixing foreign-script default persona text).
    script_mismatch = (
        (lang == "zh" and not _CJK_RE.search(style))
        or (lang == "ja" and not (_KANA_RE.search(style) or _CJK_RE.search(style)))
        or (lang == "ko" and not _HANGUL_RE.search(style))
        or (lang == "ru" and not _CYRILLIC_RE.search(style))
    )
    if not style or script_mismatch:
        persona = tmpl["persona_fallback"].format(name=name)
    else:
        persona = style

    gender_key = _infer_haru_gender_key(host_cfg)
    gender_val = tmpl["gender"].get(gender_key, "")
    bc_key = _infer_backchannel_level(backchannels)
    bc_val = tmpl["backchannel"].get(bc_key, tmpl["backchannel"]["mid"])
    relationship = tmpl["relationship_default"].format(name=name, partner=partner_name)

    # Situation: pure natural conversational brief + explicit native-language lock so Haru stays strictly on-language.
    sit_parts: list[str] = [tmpl["language_rule"]]
    if situation.strip():
        sit_parts.append(situation.strip())
    clean_lines = [ln.strip() for ln in (key_lines or []) if ln.strip()]
    if clean_lines:
        sit_parts.append(tmpl["key_points_prefix"] + " ".join(clean_lines))
    if director_tweak.strip():
        sit_parts.append(director_tweak.strip())
    situation_text = "\n".join(sit_parts).strip()

    card_lines = [tmpl["lead"]]
    for field_key, val in (
        ("persona", persona),
        ("name", name),
        ("gender", gender_val),
        ("backchannel", bc_val),
        ("other_name", partner_name),
        ("relationship", relationship),
        ("situation", situation_text),
    ):
        if val:
            card_lines.extend([headers[field_key], val])
    instructions = "\n".join(card_lines)

    return {
        "name": name,
        "partner": partner_name,
        "language": lang,
        "persona": persona,
        "situation": situation_text,
        "instructions": instructions,
        "is_first_speaker": is_first_speaker,
        "backchannels": backchannels,
    }
