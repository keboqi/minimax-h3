"""Google Gemini Transcribe 1 (`gemini-transcribe-1`) cloud transcription via the Interactions API.

Supports Free (`GEMINI_FREE_API_KEY`, up to 1 hour) and Paid (`GEMINI_API_KEY` or System session key,
up to 8 hours) tiers with speaker diarization and word-level timestamps.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping

import requests

from h3_app.catalog import GEMINI_API_ROOT
from h3_app.errors import H3Error
from h3_app.gpt_image import read_dotenv
from h3_app.jobs import check_cancelled
from h3_app.llm import gemini as llm_gemini

from . import mai_transcribe, nemotron, segments as segment_tools

MODEL = "gemini-transcribe-1"
INTERACTIONS_PATH = "/v1beta/interactions"

TIER_FREE = "free"
TIER_PAID = "paid"
TIERS = (TIER_FREE, TIER_PAID)
DEFAULT_TIER = TIER_FREE

FREE_KEY_ENV = llm_gemini.FREE_KEY_ENV  # "GEMINI_FREE_API_KEY"
PAID_KEY_ENV = "GEMINI_API_KEY"

# Duration limits per tier:
# - Free tier: 100,000 TPM (~25 audio tokens/sec -> 1 hour = 90,000 audio tokens).
# - Paid tier: up to 8 hours continuous audio per request (1,000,000 TPM).
MAX_SECONDS_FREE = 60 * 60
MAX_SECONDS_PAID = 8 * 3600
TIER_MAX_SECONDS: dict[str, int] = {
    TIER_FREE: MAX_SECONDS_FREE,
    TIER_PAID: MAX_SECONDS_PAID,
}
# Google documents native multi-speaker diarization (up to 8 speakers) for clips up to 15 minutes.
DIARIZATION_MAX_SECONDS = 15 * 60

REQUEST_TIMEOUT = 1800
MAX_ATTEMPTS = 3
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
END_SLACK = 2.0
ACTIVITY_GAP = nemotron.ACTIVITY_GAP

_STANDALONE_PUNCT = re.compile(r"^[,.;:!?%)\]}，。？！；：、…—–]+$")
_SPEAKER_NUM_RE = re.compile(r"(?:spk[_:\-\s]*|speaker[_:\-\s]*)(\d+)$", re.IGNORECASE)
_OFFSET_SECONDS_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)s?$", re.IGNORECASE)


def normalize_tier(raw: Any, default: str = DEFAULT_TIER) -> str:
    """Normalize a tier name to ``'free'`` or ``'paid'``."""
    cleaned = str(raw or "").strip().lower()
    if cleaned in TIERS:
        return cleaned
    return default if default in TIERS else DEFAULT_TIER


def max_seconds(tier: str = DEFAULT_TIER) -> int:
    """Maximum audio duration in seconds supported for ``tier``."""
    return TIER_MAX_SECONDS[normalize_tier(tier)]


def duration_label(tier: str = DEFAULT_TIER) -> str:
    """Human-readable maximum duration for ``tier``."""
    hours = max_seconds(tier) // 3600
    return f"{hours} hour" if hours == 1 else f"{hours} hours"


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
    tier: str = DEFAULT_TIER,
    explicit: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve the API key for ``tier`` without cross-falling back between Free and Paid keys.

    - ``free``: explicit override -> ``GEMINI_FREE_API_KEY`` (env / ``.env``).
    - ``paid``: explicit override -> System session key (when using process env) -> ``GEMINI_API_KEY`` (env / ``.env``).
    """
    cleaned = str(explicit or "").strip()
    if cleaned:
        return cleaned
    resolved_tier = normalize_tier(tier)
    if resolved_tier == TIER_FREE:
        return _env_value(FREE_KEY_ENV, env=env, dotenv_path=dotenv_path)
    if env is None:
        session = llm_gemini.session_key()
        if session:
            return session
    return _env_value(PAID_KEY_ENV, env=env, dotenv_path=dotenv_path)


def api_key(
    tier: str = DEFAULT_TIER,
    explicit: str = "",
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve the API key for ``tier`` or raise an actionable error."""
    resolved_tier = normalize_tier(tier)
    key = resolve_api_key(resolved_tier, explicit, env=env, dotenv_path=dotenv_path)
    if not key:
        if resolved_tier == TIER_FREE:
            raise H3Error(
                "Gemini Transcribe 1 (Free tier) requires GEMINI_FREE_API_KEY in .env, "
                "the server environment, or Colab/Modal secrets (or switch to Paid tier)."
            )
        raise H3Error(
            "Gemini Transcribe 1 (Paid tier) requires GEMINI_API_KEY in .env, "
            "the server environment, or a temporary Gemini key in System (or switch to Free tier)."
        )
    return key


def available(
    tier: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> bool:
    """Whether a Gemini Transcribe 1 key is configured for ``tier`` (or either tier when ``None``)."""
    if tier is not None:
        return bool(resolve_api_key(tier, "", env=env, dotenv_path=dotenv_path))
    return any(bool(resolve_api_key(t, "", env=env, dotenv_path=dotenv_path)) for t in TIERS)


def tier_status(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, Any]:
    """UI metadata describing Free and Paid tier key status and duration limits."""
    free_ok = available(TIER_FREE, env=env, dotenv_path=dotenv_path)
    paid_ok = available(TIER_PAID, env=env, dotenv_path=dotenv_path)
    default_tier = TIER_FREE if free_ok or not paid_ok else TIER_PAID
    return {
        "model": MODEL,
        "free_configured": free_ok,
        "paid_configured": paid_ok,
        "default_tier": default_tier,
        "diarization_max_seconds": DIARIZATION_MAX_SECONDS,
        "tiers": [
            {
                "key": TIER_FREE,
                "label": f"Free ({FREE_KEY_ENV} · up to {duration_label(TIER_FREE)})",
                "short_label": f"Free · up to {duration_label(TIER_FREE)}",
                "env_var": FREE_KEY_ENV,
                "max_seconds": MAX_SECONDS_FREE,
                "configured": free_ok,
            },
            {
                "key": TIER_PAID,
                "label": f"Paid ({PAID_KEY_ENV} · up to {duration_label(TIER_PAID)})",
                "short_label": f"Paid · up to {duration_label(TIER_PAID)}",
                "env_var": PAID_KEY_ENV,
                "max_seconds": MAX_SECONDS_PAID,
                "configured": paid_ok,
            },
        ],
    }


def interactions_url() -> str:
    """Full Gemini Interactions API URL."""
    return f"{GEMINI_API_ROOT}{INTERACTIONS_PATH}"


def build_request(
    file_uri: str,
    mime_type: str,
    *,
    source_language: str = "",
    diarize: bool = True,
    word_timestamps: bool = True,
) -> dict[str, Any]:
    """Build the ``/v1beta/interactions`` JSON body for ``gemini-transcribe-1``."""
    mode: dict[str, Any] = {"type": "verbatim"}
    if diarize:
        mode["diarization_mode"] = "speaker"
    if word_timestamps:
        mode["timestamp_granularities"] = ["word"]
    transcription_config: dict[str, Any] = {"mode": mode}
    locale = mai_transcribe.locale_for_language(source_language)
    if locale:
        transcription_config["language_codes"] = [locale]
    return {
        "model": MODEL,
        "input": [
            {
                "type": "audio",
                "uri": file_uri,
                "mime_type": mime_type,
            }
        ],
        "generation_config": {
            "transcription_config": transcription_config,
        },
    }


def _parse_offset_seconds(value: Any) -> float:
    """Parse a Gemini duration offset such as ``'10.5s'``, ``'10.500s'``, or numeric seconds."""
    if isinstance(value, bool) or value is None:
        raise ValueError("missing timestamp offset")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        match = _OFFSET_SECONDS_RE.fullmatch(text)
        if not match:
            raise ValueError(f"invalid offset {text!r}")
        number = float(match.group(1))
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"negative or non-finite offset {number!r}")
    return number


def _speaker_number(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    match = _SPEAKER_NUM_RE.fullmatch(text)
    if match:
        return int(match.group(1))
    return None


def _speaker_offset(annotations: list[dict[str, Any]]) -> int:
    """Shift numeric speaker IDs by +1 when 0 appears (e.g. ``spk_0`` / ``spk:0`` -> ``speaker1``)."""
    for item in annotations:
        num = _speaker_number(
            item.get("speaker")
            if "speaker" in item
            else (item.get("speaker_label") or item.get("speakerLabel") or item.get("speakerTag"))
        )
        if num == 0:
            return 1
    return 0


def _speaker_for(value: Any, *, zero_based_offset: int, fallback: str) -> str:
    if value is None or isinstance(value, bool):
        return fallback
    num = _speaker_number(value)
    if num is not None:
        return segment_tools.speaker_id(max(1, num + zero_based_offset))
    text = str(value).strip()
    return segment_tools.speaker_id(text) if text else fallback


def _clamp_span(start: float, end: float, duration: float) -> tuple[float, float]:
    if end < start:
        end = start
    if duration > 0:
        if start > duration + END_SLACK or end > duration + END_SLACK:
            raise H3Error(
                f"Gemini Transcribe 1 timed speech at {start:.2f}–{end:.2f}s, outside the {duration:.1f}s recording."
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


def _collect_content_items(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect content dicts from ``outputs`` and/or ``steps[].content`` in an Interactions reply."""
    items: list[dict[str, Any]] = []
    outputs = reply.get("outputs")
    if isinstance(outputs, list):
        for entry in outputs:
            if isinstance(entry, dict):
                items.append(entry)
    steps = reply.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            content = step.get("content")
            if isinstance(content, list):
                for entry in content:
                    if isinstance(entry, dict):
                        items.append(entry)
            elif isinstance(content, dict):
                items.append(content)
    return items


def _extract_word_annotations(content_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for item in content_items:
        annotations = item.get("annotations")
        if not isinstance(annotations, list):
            continue
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            ann_type = str(ann.get("type") or "").strip().lower()
            has_offsets = any(k in ann for k in ("start_offset", "startOffset", "start_time", "startTime"))
            if ann_type == "word_info" or (not ann_type and has_offsets):
                found.append(ann)
    return found


def _extract_plain_text(reply: dict[str, Any], content_items: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in content_items:
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    if parts:
        return "\n".join(parts).strip()
    output_text = reply.get("output_text") or reply.get("outputText")
    return str(output_text or "").strip()


def parse_reply(reply: dict[str, Any], duration: float = 0.0) -> dict[str, Any]:
    """Parse a Gemini Interactions API transcription response into Dubbing transcript structures.

    Returns ``{"segments", "words", "activity", "speakers", "language"}``.
    """
    if not isinstance(reply, dict):
        raise H3Error("Gemini Transcribe 1 returned an unreadable response.")

    content_items = _collect_content_items(reply)
    raw_annotations = _extract_word_annotations(content_items)
    locale_weights: Counter[str] = Counter()
    words: list[dict[str, Any]] = []
    activity_spans: dict[str, list[tuple[float, float]]] = {}

    if raw_annotations:
        offset = _speaker_offset(raw_annotations)
        last_speaker = segment_tools.DEFAULT_SPEAKER
        for ann in raw_annotations:
            token = str(ann.get("text") if ann.get("text") is not None else (ann.get("word") or "")).strip()
            if not token:
                continue
            raw_speaker = (
                ann.get("speaker")
                if "speaker" in ann
                else (ann.get("speaker_label") or ann.get("speakerLabel") or ann.get("speakerTag"))
            )
            speaker = _speaker_for(raw_speaker, zero_based_offset=offset, fallback=last_speaker)
            last_speaker = speaker

            raw_locale = str(ann.get("language_code") or ann.get("languageCode") or ann.get("locale") or "").strip()
            if raw_locale:
                locale_weights[raw_locale] += max(1, len(token))

            raw_start = (
                ann.get("start_offset")
                if "start_offset" in ann
                else (ann.get("startOffset") if "startOffset" in ann else ann.get("start_time", ann.get("startTime")))
            )
            raw_end = (
                ann.get("end_offset")
                if "end_offset" in ann
                else (ann.get("endOffset") if "endOffset" in ann else ann.get("end_time", ann.get("endTime")))
            )
            try:
                w_start = _parse_offset_seconds(raw_start)
                w_end = _parse_offset_seconds(raw_end) if raw_end is not None else w_start
            except ValueError as exc:
                raise H3Error(
                    f"Gemini Transcribe 1 returned an unreadable word timestamp: {str(ann)[:120]}."
                ) from exc
            start, end = _clamp_span(w_start, w_end, duration)

            if (
                words
                and words[-1]["speaker"] == speaker
                and _STANDALONE_PUNCT.fullmatch(token)
            ):
                words[-1]["text"] += token
                words[-1]["end"] = max(words[-1]["end"], end)
                continue

            words.append({"text": token, "start": start, "end": end, "speaker": speaker})
            activity_spans.setdefault(speaker, []).append((start, max(end, start + 0.001)))

    lines = nemotron.word_lines(words) if words else []
    if not lines:
        plain = _extract_plain_text(reply, content_items)
        if plain:
            end_sec = round(max(float(duration or 0.0), segment_tools.MIN_SEGMENT_SECONDS), 3)
            lines = segment_tools.normalize([{
                "start": 0.0,
                "end": end_sec,
                "speaker": segment_tools.DEFAULT_SPEAKER,
                "source": plain,
            }])

    if not lines:
        raise H3Error("No speech was found in this source.")

    for line in lines:
        activity_spans.setdefault(line["speaker"], []).append((line["start"], line["end"]))

    activity = {speaker: _intervals(spans) for speaker, spans in activity_spans.items()}
    speakers = {speaker: "" for speaker in dict.fromkeys(line["speaker"] for line in lines)}
    dominant_locale = locale_weights.most_common(1)[0][0] if locale_weights else ""
    language = mai_transcribe.language_for_locale(dominant_locale)

    return {
        "segments": lines,
        "words": words,
        "activity": activity,
        "speakers": speakers,
        "language": language,
    }


def _redact(text: str, secret: str) -> str:
    cleaned = str(text or "")
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[redacted]")
    return re.sub(r"AIza[A-Za-z0-9_-]{8,}", "[redacted]", cleaned)


def _error_detail(response: requests.Response, secret: str) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error") if isinstance(payload.get("error"), dict) else payload
            code = str(err.get("code") or err.get("status") or "").strip()
            msg = str(err.get("message") or "").strip()
            detail = f"{code}: {msg}" if code and msg else (msg or code)
    except ValueError:
        detail = (response.text or "").strip()[:300]
    return _redact(detail, secret)[:300]


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        header = str(response.headers.get("Retry-After") or "").strip()
        if header:
            try:
                return max(0.5, min(30.0, float(header)))
            except ValueError:
                pass
    return min(15.0, float(2 ** attempt))


def _post_interaction(
    session: llm_gemini.Session,
    body: dict[str, Any],
    *,
    key: str,
    timeout: float,
) -> requests.Response:
    url = interactions_url()
    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        check_cancelled()
        try:
            response = session.http.post(
                url,
                headers={
                    "x-goog-api-key": key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=body,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            last_error = f"Could not reach Gemini Transcribe 1: {_redact(str(exc), key)[:300]}"
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(_retry_delay(None, attempt))
                continue
            raise H3Error(last_error) from exc

        if response.status_code == 200 or response.status_code not in RETRY_STATUSES or attempt + 1 >= MAX_ATTEMPTS:
            return response
        time.sleep(_retry_delay(response, attempt))

    raise H3Error(last_error or "Gemini Transcribe 1 request failed.")


def transcribe(
    audio: Path,
    *,
    tier: str = DEFAULT_TIER,
    duration: float = 0.0,
    source_language: str = "",
    diarize: bool = True,
    word_timestamps: bool = True,
    api_key_override: str = "",
    timeout: float = REQUEST_TIMEOUT,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` with Google ``gemini-transcribe-1`` via the Interactions API."""
    audio_path = Path(audio)
    if not audio_path.is_file():
        raise H3Error(f"Audio file not found for Gemini Transcribe 1: {audio_path.name}")

    resolved_tier = normalize_tier(tier)
    limit = max_seconds(resolved_tier)
    if duration > limit:
        if resolved_tier == TIER_FREE:
            raise H3Error(
                f"Gemini Transcribe 1 (Free tier) supports up to {duration_label(TIER_FREE)} at once; "
                f"this source runs {duration / 60:.0f} minutes. Switch to Paid tier (up to "
                f"{duration_label(TIER_PAID)}) or trim the source."
            )
        raise H3Error(
            f"Gemini Transcribe 1 (Paid tier) transcribes up to {duration_label(TIER_PAID)} at once; "
            f"this source runs {duration / 60:.0f} minutes. Trim the source or analyze it in parts."
        )

    key = api_key(resolved_tier, api_key_override, env=env, dotenv_path=dotenv_path)

    with llm_gemini.Session(key) as session:
        check_cancelled()
        file_info = session.wait_until_active(session.upload(audio_path))
        file_uri = str(file_info["uri"])
        mime_type = str(file_info.get("mimeType") or llm_gemini.media_type(audio_path))

        body = build_request(
            file_uri,
            mime_type,
            source_language=source_language,
            diarize=diarize,
            word_timestamps=word_timestamps,
        )
        response = _post_interaction(session, body, key=key, timeout=timeout)

        # Speaker diarization is documented for recordings under 15 minutes. If the API rejects
        # diarization on a longer recording with HTTP 400, retry once without diarization.
        if response.status_code == 400 and diarize and duration > DIARIZATION_MAX_SECONDS:
            fallback_body = build_request(
                file_uri,
                mime_type,
                source_language=source_language,
                diarize=False,
                word_timestamps=word_timestamps,
            )
            retry_resp = _post_interaction(session, fallback_body, key=key, timeout=timeout)
            if retry_resp.status_code == 200:
                response = retry_resp

    if response.status_code == 200:
        try:
            payload = response.json()
        except ValueError as exc:
            raise H3Error("Gemini Transcribe 1 returned invalid JSON.") from exc
        return parse_reply(payload, duration=duration)

    detail = _error_detail(response, key)
    if response.status_code in {401, 403}:
        env_var = FREE_KEY_ENV if resolved_tier == TIER_FREE else PAID_KEY_ENV
        raise H3Error(
            f"Gemini Transcribe 1 ({resolved_tier.title()} tier) rejected the API key. "
            f"Check {env_var}.{f' ({detail})' if detail else ''}"
        )
    if response.status_code == 429:
        hint = " Switch to Paid tier for higher quota." if resolved_tier == TIER_FREE else ""
        raise H3Error(
            f"Gemini Transcribe 1 ({resolved_tier.title()} tier) rate limit exceeded."
            f"{hint}{f' ({detail})' if detail else ''}"
        )
    raise H3Error(
        f"Gemini Transcribe 1 failed (HTTP {response.status_code}){f': {detail}' if detail else ''}."
    )
