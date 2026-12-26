"""Pieces every step of the Soundstage page shares: runs, jobs, files, saved fields and tab answers."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from typing import Any

from pydantic import ConfigDict, ValidationError, create_model

from h3_app.burned_subtitles import word_pieces
from h3_app.errors import H3Error
from h3_app.soundstage.speech_service import DEFAULT_SPEECH_ENGINE

from ..page_routes import (
    IMMUTABLE_MEDIA_CACHE as IMMUTABLE_MEDIA_CACHE,
    REVALIDATE_MEDIA_CACHE as REVALIDATE_MEDIA_CACHE,
    SKIP as SKIP,
    PageRun as PageRun,
    conditional_response as conditional_response,
    file_response as file_response,
    file_version as file_version,
    found as found,
    not_found as not_found,
    run_job as run_job,
    value as value,
    writer_service as writer_service,
)
from .result_view import timeline_data


def proposal_token(proposal: dict) -> str:
    """Identify one result, including proposals saved before explicit IDs existed."""
    return proposal.get("id") or hashlib.sha256(
        json.dumps(proposal, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def check_proposal(proposal: dict, expected) -> None:
    if not isinstance(expected, str) or expected != proposal_token(proposal):
        raise H3Error("The saved result changed. Review it again before applying.")


# The Speak step's defaults, for a project saved before a field existed.
SPEECH_DEFAULTS = {
    "temperature": 2.0, "top_p": 1.0, "top_k": 30, "max_frames": 8192, "parallel": 16, "retries": 0, "speech_takes": 1,
    "word_timing": True, "script_mode": "Basic", "text": "", "title": "",
    "tts_engine": DEFAULT_SPEECH_ENGINE,
    "zonos3_reference_cfg": 1.0,
    "zonos3_instruction_cfg": 1.0,
    "zonos3_tag_cfg": 1.0,
}


def speech_value(data: dict, key: str):
    """A saved Speak setting, or its default when the project has none."""
    current = data.get(key)
    return SPEECH_DEFAULTS.get(key) if current is None else current


@lru_cache(maxsize=32)
def patch_model(fields: tuple):
    return create_model("SoundstagePatch", __config__=ConfigDict(strict=True, allow_inf_nan=False),
                        **{key: (kind, None) for key, kind in fields})


def apply_fields(data: dict, body: dict, fields: dict, ranges: dict | None = None,
                 choices: dict | None = None) -> None:
    """Copy each of ``fields`` that ``body`` sends into ``data`` as its kind, kept inside ``ranges`` (low, high, ...)."""
    try:
        values = patch_model(tuple(fields.items())).model_validate(body).model_dump(exclude_unset=True)
    except ValidationError as exc:
        issue = exc.errors()[0]
        raise H3Error(f"Invalid {issue['loc'][0]}: {issue['msg']}") from exc
    for key, current in values.items():
        kind = fields[key]
        if choices and key in choices and current not in choices[key]:
            raise H3Error(f"Unknown {key} choice.")
        data[key] = current
        if ranges and key in ranges:
            low, high = ranges[key][:2]
            data[key] = kind(min(high, max(low, data[key])))


def timeline_payload(settings: dict) -> dict:
    """A snapshot's timed lines (with their aligned words), speakers and sounds, as the page draws them."""
    line_takes = []
    line_cues = []
    entries, words, tones, sounds = timeline_data(settings, line_takes=line_takes, line_cues=line_cues)
    lines = []
    for (speaker, text, start, end), line_words, take, cues in zip(entries, words, line_takes, line_cues):
        pieces = word_pieces(text, line_words)
        item: dict[str, Any] = {
            "speaker": speaker, "take": take, "text": text, "start": start, "end": end,
            "words": None if pieces is None else {
                "lead": pieces[0], "items": [{"text": piece, "start": s, "end": e}
                                             for piece, s, e in pieces[1]]},
        }
        if cues:
            item["cues"] = cues
        lines.append(item)
    raw_sounds = [s for s in (settings.get("sounds") or ()) if isinstance(s, dict) and s.get("start") is not None]
    sound_items = []
    for index, (name, loop, start, end) in enumerate(sounds):
        raw = raw_sounds[index] if index < len(raw_sounds) else {}
        desc = str(raw.get("description") or "").strip()
        vol = raw.get("volume")
        item: dict[str, Any] = {"name": name, "loop": loop, "start": start, "end": end}
        if desc and desc != name:
            item["description"] = desc
        if isinstance(vol, (int, float)) and not isinstance(vol, bool):
            item["volume"] = round(float(vol), 3)
        sound_items.append(item)
    return {
        "duration": float(settings.get("duration") or 0),
        "speakers": [{"name": name, "tone": tone, "pan": pan} for name, (tone, pan) in tones.items()],
        "lines": lines,
        "sounds": sound_items,
    }
