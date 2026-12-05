"""Azure MAI-Transcribe-2.5 cloud transcription with speaker diarization and word timestamps."""

from __future__ import annotations

from collections import Counter
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping

import requests

from h3_app.errors import H3Error
from h3_app.gpt_image import read_dotenv
from h3_app.jobs import check_cancelled

from . import nemotron, segments as segment_tools

MODEL = "MAI-Transcribe-2.5"
API_VERSION = "2025-10-15"
DEFAULT_ENDPOINT = "https://eastus.api.cognitive.microsoft.com"
API_KEY_ENV = "MAISPEECH_API_KEY"
ENDPOINT_ENV = "MAISPEECH_ENDPOINT"
TRANSCRIBE_PATH = "/speechtotext/transcriptions:transcribe"

# Azure Fast Transcription REST limits.
MAX_SECONDS = 2 * 3600
MAX_BYTES = 250 * 1024 * 1024
REQUEST_TIMEOUT = 1800
MAX_ATTEMPTS = 3
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
END_SLACK = 2.0
ACTIVITY_GAP = nemotron.ACTIVITY_GAP

_STANDALONE_PUNCT = re.compile(r"^[,.;:!?%)\]}，。？！；：、…—–]+$")
_LOCALE_CODE_RE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z]{2,4})*$")

SOURCE_LANGUAGE_LOCALES: dict[str, str] = {
    "english": "en-US",
    "chinese": "zh-CN",
    "cantonese": "yue-CN",
    "japanese": "ja-JP",
    "korean": "ko-KR",
    "french": "fr-FR",
    "german": "de-DE",
    "spanish": "es-ES",
    "portuguese": "pt-BR",
    "italian": "it-IT",
    "russian": "ru-RU",
    "arabic": "ar-SA",
    "hindi": "hi-IN",
    "indonesian": "id-ID",
    "thai": "th-TH",
    "vietnamese": "vi-VN",
    "turkish": "tr-TR",
    "malay": "ms-MY",
    "dutch": "nl-NL",
}

LOCALE_TO_LANGUAGE: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "zh-sg": "Chinese",
    "zh-hk": "Cantonese",
    "yue": "Cantonese",
    "yue-cn": "Cantonese",
    "yue-hk": "Cantonese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "id": "Indonesian",
    "th": "Thai",
    "vi": "Vietnamese",
    "tr": "Turkish",
    "ms": "Malay",
    "nl": "Dutch",
}


def _env_value(
    name: str,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve ``name`` (upper or lower case) from ``env`` / ``os.environ``, falling back to ``.env``."""
    source = os.environ if env is None else env
    for candidate in (name, name.lower(), name.upper()):
        if candidate in source:
            value = str(source[candidate] or "").strip()
            if value:
                return value
    if env is not None and dotenv_path is None:
        return ""
    return read_dotenv(dotenv_path).get(name.upper(), "").strip()


def resolve_api_key(
    explicit: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Return the configured Azure MAI Speech API key, or empty string when unset."""
    cleaned = str(explicit or "").strip()
    if cleaned:
        return cleaned
    return _env_value(API_KEY_ENV, env=env, dotenv_path=dotenv_path)


def api_key(
    explicit: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve the MAI Speech API key or raise an actionable error."""
    key = resolve_api_key(explicit, env=env, dotenv_path=dotenv_path)
    if not key:
        raise H3Error(
            "MAI Transcribe 2.5 requires maispeech_api_key (or MAISPEECH_API_KEY) in .env, "
            "the server environment, or Colab/Modal secrets."
        )
    return key


def available(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> bool:
    """Whether an Azure MAI Speech API key is currently configured."""
    return bool(resolve_api_key("", env=env, dotenv_path=dotenv_path))


def endpoint(
    explicit: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Normalized Azure Speech endpoint base URL (defaults to East US)."""
    raw = str(explicit or "").strip() or _env_value(ENDPOINT_ENV, env=env, dotenv_path=dotenv_path) or DEFAULT_ENDPOINT
    cleaned = raw.split("?", 1)[0].strip().rstrip("/")
    lowered = cleaned.lower()
    if lowered.endswith(TRANSCRIBE_PATH):
        cleaned = cleaned[: -len(TRANSCRIBE_PATH)].rstrip("/")
    return cleaned or DEFAULT_ENDPOINT


def transcribe_url(
    explicit_endpoint: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Full Azure Speech fast transcription URL for MAI-Transcribe-2.5."""
    base = endpoint(explicit_endpoint, env=env, dotenv_path=dotenv_path)
    return f"{base}{TRANSCRIBE_PATH}?api-version={API_VERSION}"


def locale_for_language(language: str) -> str:
    """Map a UI source-language name (or BCP-47 code) to an Azure locale; empty for auto-detect."""
    cleaned = str(language or "").strip()
    if not cleaned or cleaned.lower() in {"auto", "auto-detect"}:
        return ""
    mapped = SOURCE_LANGUAGE_LOCALES.get(cleaned.lower())
    if mapped:
        return mapped
    if _LOCALE_CODE_RE.fullmatch(cleaned):
        return cleaned
    return ""


def language_for_locale(locale: str) -> str:
    """Map a returned Azure locale code (e.g. ``'en'`` or ``'zh-CN'``) to a display language name."""
    cleaned = str(locale or "").strip().lower()
    if not cleaned:
        return ""
    if cleaned in LOCALE_TO_LANGUAGE:
        return LOCALE_TO_LANGUAGE[cleaned]
    primary = cleaned.split("-", 1)[0]
    return LOCALE_TO_LANGUAGE.get(primary, "")


def build_definition(source_language: str = "") -> dict[str, Any]:
    """Build the Azure Fast Transcription ``definition`` JSON for MAI-Transcribe-2.5."""
    definition: dict[str, Any] = {
        "enhancedMode": {
            "enabled": True,
            "model": MODEL,
            "modelOptions": {
                "timestamps": "word",
            },
        },
        "diarization": {
            "enabled": True,
        },
    }
    locale = locale_for_language(source_language)
    if locale:
        definition["locales"] = [locale]
    return definition


def _finite_ms(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("invalid millisecond timestamp")
    return number


def _speaker_offset(phrases: list[Any]) -> int:
    """MAI-Transcribe-2.5 numbers speakers from 0; shift numeric IDs by +1 when 0 appears."""
    for phrase in phrases:
        if not isinstance(phrase, dict):
            continue
        raw = phrase.get("speaker")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and int(raw) == 0:
            return 1
    return 0


def _speaker_for(value: Any, *, zero_based_offset: int, fallback: str) -> str:
    if value is None or isinstance(value, bool):
        return fallback
    if isinstance(value, (int, float)):
        number = int(value) + zero_based_offset
        return segment_tools.speaker_id(max(1, number))
    return segment_tools.speaker_id(value)


def _clamp_span(start: float, end: float, duration: float) -> tuple[float, float]:
    if end < start:
        end = start
    if duration > 0:
        if start > duration + END_SLACK or end > duration + END_SLACK:
            raise H3Error(
                f"MAI Transcribe 2.5 timed speech at {start:.2f}–{end:.2f}s, outside the {duration:.1f}s recording."
            )
        start = min(start, duration)
        end = min(end, duration)
        if end < start:
            end = start
    return round(start, 3), round(end, 3)


def _intervals(spans: list[tuple[float, float]], gap: float = ACTIVITY_GAP) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [[round(start, 3), round(end, 3)] for start, end in merged]


def parse_reply(reply: dict[str, Any], duration: float = 0.0) -> dict[str, Any]:
    """Parse an Azure Fast Transcription JSON response into Dubbing transcript structures.

    Returns ``{"segments", "words", "activity", "speakers", "language"}``.
    """
    if not isinstance(reply, dict):
        raise H3Error("MAI Transcribe 2.5 returned an unreadable response.")
    phrases = reply.get("phrases")
    if not isinstance(phrases, list):
        raise H3Error("MAI Transcribe 2.5 returned no phrases.")

    reported_duration = duration
    if not reported_duration and isinstance(reply.get("durationMilliseconds"), (int, float)):
        try:
            reported_duration = _finite_ms(reply["durationMilliseconds"]) / 1000.0
        except ValueError:
            reported_duration = 0.0

    offset = _speaker_offset(phrases)
    words: list[dict[str, Any]] = []
    phrase_only_segments: list[dict[str, Any]] = []
    activity_spans: dict[str, list[tuple[float, float]]] = {}
    locale_weights: Counter[str] = Counter()
    last_speaker = segment_tools.DEFAULT_SPEAKER

    for phrase in phrases:
        if not isinstance(phrase, dict):
            continue
        speaker = _speaker_for(phrase.get("speaker"), zero_based_offset=offset, fallback=last_speaker)
        last_speaker = speaker

        phrase_text = str(phrase.get("text") or "").strip()
        phrase_locale = str(phrase.get("locale") or "").strip()
        if phrase_locale:
            locale_weights[phrase_locale] += max(1, len(phrase_text))

        raw_words = phrase.get("words")
        phrase_words_added = 0
        if isinstance(raw_words, list) and raw_words:
            for raw_word in raw_words:
                if not isinstance(raw_word, dict):
                    continue
                token = str(raw_word.get("text") or "").strip()
                if not token:
                    continue
                try:
                    w_start = _finite_ms(raw_word["offsetMilliseconds"]) / 1000.0
                    w_dur = _finite_ms(raw_word.get("durationMilliseconds", 0)) / 1000.0
                except (KeyError, TypeError, ValueError) as exc:
                    raise H3Error(
                        f"MAI Transcribe 2.5 returned an unreadable word timestamp: {str(raw_word)[:120]}."
                    ) from exc
                start, end = _clamp_span(w_start, w_start + w_dur, reported_duration)

                # Chinese/CJK replies often emit zero-duration punctuation as separate tokens.
                # Attach standalone closing punctuation to the preceding word of the same speaker
                # so sentence-end splitting and native word-by-word timing stay clean.
                if (
                    words
                    and words[-1]["speaker"] == speaker
                    and _STANDALONE_PUNCT.fullmatch(token)
                ):
                    words[-1]["text"] += token
                    words[-1]["end"] = max(words[-1]["end"], end)
                    phrase_words_added += 1
                    continue

                words.append({"text": token, "start": start, "end": end, "speaker": speaker})
                activity_spans.setdefault(speaker, []).append((start, max(end, start + 0.001)))
                phrase_words_added += 1

        if phrase_words_added == 0 and phrase_text:
            try:
                p_start = _finite_ms(phrase["offsetMilliseconds"]) / 1000.0
                p_dur = _finite_ms(phrase.get("durationMilliseconds", 0)) / 1000.0
            except (KeyError, TypeError, ValueError):
                continue
            start, end = _clamp_span(p_start, p_start + p_dur, reported_duration)
            phrase_only_segments.append({
                "start": start,
                "end": max(end, round(start + segment_tools.MIN_SEGMENT_SECONDS, 3)),
                "speaker": speaker,
                "source": phrase_text,
            })
            activity_spans.setdefault(speaker, []).append((start, max(end, start + segment_tools.MIN_SEGMENT_SECONDS)))

    lines = nemotron.word_lines(words) if words else []
    if phrase_only_segments:
        lines = segment_tools.normalize([*lines, *phrase_only_segments])

    if not lines:
        raise H3Error("No speech was found in this source.")

    for line in lines:
        activity_spans.setdefault(line["speaker"], []).append((line["start"], line["end"]))

    activity = {speaker: _intervals(spans) for speaker, spans in activity_spans.items()}
    speakers = {speaker: "" for speaker in dict.fromkeys(line["speaker"] for line in lines)}
    dominant_locale = locale_weights.most_common(1)[0][0] if locale_weights else ""
    language = language_for_locale(dominant_locale)

    return {
        "segments": lines,
        "words": words,
        "activity": activity,
        "speakers": speakers,
        "language": language,
    }


def _error_detail(response: requests.Response, secret: str) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error") if isinstance(payload.get("error"), dict) else payload
            code = str(err.get("code") or "").strip()
            msg = str(err.get("message") or "").strip()
            detail = f"{code}: {msg}" if code and msg else (msg or code)
    except ValueError:
        detail = (response.text or "").strip()[:300]
    if secret and secret in detail:
        detail = detail.replace(secret, "[redacted]")
    return detail[:300]


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        header = str(response.headers.get("Retry-After") or "").strip()
        if header:
            try:
                return max(0.5, min(30.0, float(header)))
            except ValueError:
                pass
    return min(15.0, float(2 ** attempt))


def _audio_content_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("audio/"):
        return guessed
    return {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".m4a": "audio/mp4",
    }.get(path.suffix.lower(), "application/octet-stream")


def transcribe(
    audio: Path,
    *,
    duration: float = 0.0,
    source_language: str = "",
    api_key_override: str = "",
    endpoint_override: str = "",
    timeout: float = REQUEST_TIMEOUT,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` with Azure MAI-Transcribe-2.5 (speaker diarization + word timestamps)."""
    audio_path = Path(audio)
    if not audio_path.is_file():
        raise H3Error(f"Audio file not found for MAI Transcribe 2.5: {audio_path.name}")
    if duration > MAX_SECONDS:
        raise H3Error(
            f"MAI Transcribe 2.5 transcribes up to {MAX_SECONDS // 3600} hours at once; "
            f"this source runs {duration / 60:.0f} minutes. Trim the source or analyze it in parts."
        )
    size = audio_path.stat().st_size
    if size > MAX_BYTES:
        raise H3Error(
            f"Prepared audio is {size / 2**20:.1f} MB, above Azure's {MAX_BYTES // 2**20} MB fast transcription limit."
        )

    key = api_key(api_key_override, env=env, dotenv_path=dotenv_path)
    url = transcribe_url(endpoint_override, env=env, dotenv_path=dotenv_path)
    definition = build_definition(source_language)
    content_type = _audio_content_type(audio_path)

    last_error: str = ""
    for attempt in range(MAX_ATTEMPTS):
        check_cancelled()
        try:
            with audio_path.open("rb") as handle:
                response = requests.post(
                    url,
                    headers={
                        "Ocp-Apim-Subscription-Key": key,
                        "Accept": "application/json",
                    },
                    files={
                        "definition": (None, json.dumps(definition, ensure_ascii=False), "application/json"),
                        "audio": (audio_path.name, handle, content_type),
                    },
                    timeout=timeout,
                )
        except requests.RequestException as exc:
            detail = str(exc)
            if key and key in detail:
                detail = detail.replace(key, "[redacted]")
            last_error = f"Could not reach Azure MAI Transcribe 2.5: {detail[:300]}"
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(_retry_delay(None, attempt))
                continue
            raise H3Error(last_error) from exc

        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise H3Error("MAI Transcribe 2.5 returned invalid JSON.") from exc
            return parse_reply(payload, duration=duration)

        detail = _error_detail(response, key)
        if response.status_code in {401, 403}:
            raise H3Error(
                "Azure MAI Transcribe 2.5 rejected the API key. Check maispeech_api_key "
                f"and the Azure Speech region.{f' ({detail})' if detail else ''}"
            )
        if response.status_code == 413:
            raise H3Error(
                f"Azure MAI Transcribe 2.5 rejected the audio as too large.{f' ({detail})' if detail else ''}"
            )
        last_error = f"Azure MAI Transcribe 2.5 failed (HTTP {response.status_code}){f': {detail}' if detail else ''}."
        if response.status_code in RETRY_STATUSES and attempt + 1 < MAX_ATTEMPTS:
            time.sleep(_retry_delay(response, attempt))
            continue
        raise H3Error(last_error)

    raise H3Error(last_error or "Azure MAI Transcribe 2.5 failed.")
