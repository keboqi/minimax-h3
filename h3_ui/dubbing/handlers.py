"""Dubbing and Media download handlers, built from explicit runtime services.

The application constructs one :class:`DubbingHandlers`; handlers read the services on
each call, so tests can construct their own with fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

import gradio as gr

from h3_app import video_download
from h3_app.audio.pcm import encode_wav
from h3_app.dubbing import gemini as dub_gemini, pipeline, segments as segment_tools, session as sessions, shares
from h3_app.dubbing.lip_sync import (
    REPORT_FILE,
    assemble_lip_sync_from_takes,
    detect_lip_sync_plan,
    load_lip_sync_plan,
    render_dub_lip_sync,
    render_lip_sync_shots,
    validate_lip_sync_engine,
    validate_lip_sync_options,
)
from h3_app.dubbing.results import load_result, player_folder
from h3_app.errors import H3Error
from h3_app.generation.services import GenerationServices
from h3_app.jobs import JobCancelled, record_failure
from h3_gpu import supports_local_assist

from . import presenters
from .share import share_path
from ..result_views import dub_html, panel_update

LIBRARY_LIMIT = 200
_UNSET = object()
_DOWNLOAD_STOPS: dict[str, set[threading.Event]] = {}
_DOWNLOAD_LOCK = threading.Lock()


@dataclass(frozen=True)
class DubbingServices:
    runtime_config: Callable[[], Any]
    free_gpu: Callable[[], None] | None
    # (mode) -> newest-first managed media paths for "Video" or "Audio".
    list_media: Callable[[str], list]
    gpu: bool = True
    generation_services: Callable[[], GenerationServices] | None = None


_VALID_HOST_RE = re.compile(r"^[A-Za-z0-9._:\-\[\]]+$")


def _clean_origin(proto_raw: str | None, host_raw: str | None, fallback_scheme: str = "http") -> str:
    host = str(host_raw or "").split(",")[0].strip()
    if not host or not _VALID_HOST_RE.fullmatch(host):
        return ""
    proto = str(proto_raw or "").split(",")[0].strip().lower()
    if proto not in ("http", "https"):
        proto = fallback_scheme if fallback_scheme in ("http", "https") else "http"
    return f"{proto}://{host}"


def _origin(request) -> str:
    """This app's address as the browser sees it, so a link can be copied elsewhere."""
    headers = getattr(request, "headers", None) or {}
    host = headers.get("x-forwarded-host") or headers.get("host")
    return _clean_origin(headers.get("x-forwarded-proto"), host, "http")


def _line_key(index: int, line: dict) -> dict:
    """What names a line across saves: its place, start, speaker and original text (two speakers
    can say the same words at the same time)."""
    return {"index": index, "start": line["start"], "speaker": line["speaker"], "source": line["source"]}


def _find_line(lines: list[dict], key) -> int | None:
    """The index of the line ``key`` names, preferring its old place when several match; None if gone."""
    if not isinstance(key, dict) or key.get("start") is None:
        return None
    start, source = round(float(key["start"]), 3), str(key.get("source") or "").strip()
    speaker = key.get("speaker")
    found = [index for index, line in enumerate(lines)
             if round(float(line["start"]), 3) == start and str(line["source"]).strip() == source
             and (speaker is None or line["speaker"] == speaker)]
    if not found:
        return None
    return key.get("index") if key.get("index") in found else found[0]


def _require_revision(board, lines: list[dict]) -> None:
    """Refuse a position-based action drawn from lines that have since changed (when it says which)."""
    revision = board.get("rev") if isinstance(board, dict) else None
    if revision and revision != presenters.lines_revision(lines):
        raise H3Error("The lines changed since this view was drawn; check them and try again.")


def _spaceless(char: str) -> bool:
    """CJK, kana, Thai and similar scripts that join words without spaces."""
    code = ord(char)
    return (0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF
            or 0xFF00 <= code <= 0xFFEF or 0x0E00 <= code <= 0x0EFF or 0x20000 <= code <= 0x3FFFF)


def _dominant_speaker(group: list[dict]) -> str:
    """The speaker heard longest across a group of lines (first speaker wins ties)."""
    heard: dict[str, float] = {}
    for line in group:
        heard[line["speaker"]] = heard.get(line["speaker"], 0.0) + max(0.0, float(line["end"]) - float(line["start"]))
    return max(heard, key=heard.get)


def _merged(group: list[dict]) -> dict:
    """Neighbouring lines of one speaker as one line: their span, texts joined, dubbed if any was."""
    merged = {
        **group[0],
        "start": min(line["start"] for line in group),
        "end": max(line["end"] for line in group),
        "source": _join_text(line["source"] for line in group),
        "translation": _join_text(line["translation"] for line in group),
        "dub": any(line.get("dub", True) for line in group),
    }
    for key in ("drama3_text", "voice"):
        merged.pop(key, None)
    voices = [line.get("voice") for line in group if isinstance(line.get("voice"), dict)]
    if voices and all(v == voices[0] for v in voices):
        merged["voice"] = dict(voices[0])
    if any(line.get("drama3_text") for line in group):
        merged["drama3_text"] = _join_text(line.get("drama3_text") or line["translation"] for line in group)
    return merged


def _join_text(texts) -> str:
    """Join line texts, with a space only between scripts that use spaces."""
    joined = ""
    for text in (str(text or "").strip() for text in texts):
        if not text:
            continue
        if joined and not (_spaceless(joined[-1]) or _spaceless(text[0])):
            joined += " "
        joined += text
    return joined


class DubbingHandlers:
    """Every Dubbing and Media download handler, bound to one set of services."""

    def __init__(self, services: DubbingServices):
        self.services = services

    def _runtime(self):
        return self.services.runtime_config()

    def _hf_token(self):
        from h3_models import resolve_hf_token

        return resolve_hf_token()

    def _has_local_dub_tools(self) -> bool:
        return bool(self.services.gpu or supports_local_assist("dub_tools"))

    def _pipeline_capability(self, transcription: str) -> str | None:
        if transcription == pipeline.PIPELINE_LOCAL:
            return "dub_tools"
        if transcription == pipeline.PIPELINE_COHERE:
            return "cohere_transcribe"
        if transcription == pipeline.PIPELINE_MOSS:
            return "moss_asr"
        if transcription == pipeline.PIPELINE_NEMOTRON:
            return "nemotron_asr"
        return None

    def _gpu(self, run, *, capability: str | None = None):
        """Shared keyword arguments for pipeline steps."""
        allowed = bool(self.services.gpu) or (
            capability is not None and supports_local_assist(capability)
        )
        if not allowed:
            raise H3Error("Open this project in Studio to transcribe, translate or generate audio.")
        return run(runtime=self._runtime(), free_gpu=self.services.free_gpu, hf_token=self._hf_token())

    def _cloud(self, run, *, without_gpu: bool, capability: str | None = None):
        """A step Workshop may run too when ``without_gpu``: it then only reaches ffmpeg and Gemini."""
        if self.services.gpu or (capability is not None and supports_local_assist(capability)) or not without_gpu:
            return self._gpu(run, capability=capability)
        return run(runtime=self._runtime(), free_gpu=None, hf_token=None)

    def _failed(self, exc: BaseException) -> str:
        if isinstance(exc, JobCancelled):
            raise exc
        record_failure(exc)
        return f"**Error:** {exc}"

    def library_choices(self, current=None):
        """Media videos and audio, newest first, as (label, path) choices; a still-listed pick stays chosen."""
        choices = []
        for mode in ("Video", "Audio"):
            try:
                paths = self.services.list_media(mode)
            except Exception:
                paths = []
            choices += [(f"{mode} · {Path(path).name}", str(path)) for path in paths[:LIBRARY_LIMIT]]
        return gr.update(choices=choices, value=current if current in {path for _label, path in choices} else None)

    # -- Source -------------------------------------------------------------

    def recent_sessions(self):
        """Analyzed sessions to reopen, most recent first."""
        return presenters.recent_value(self._runtime())

    def open_recent(self, recent):
        """Outputs: as :meth:`open_session`, for the session chosen in the earlier-sessions list."""
        recent = recent if isinstance(recent, dict) else {}
        listed, chosen = recent.get("sessions") or [], recent.get("chosen")
        if not isinstance(chosen, int) or not 0 <= chosen < len(listed):
            return self.open_session(None)
        return self.open_session(listed[chosen]["id"])

    def source_card(self, source, library=None):
        """The picked file: an upload wins over a Media pick."""
        return presenters.source_card(source or library)

    def analysis_plan(self, separate, separator_model, reuse, transcription, translate, translator,
                      target_language):
        return presenters.plan_html(self._plan_steps(separate, separator_model, reuse, transcription, translate,
                                                     translator, target_language))

    def _plan_steps(self, separate, separator_model, reuse, transcription, translate, translator, target_language,
                    *, drama3_tags=True, diarize_speakers=True, diarization_backend="nemotron",
                    separate_overlaps=False, match_voices=False):
        return presenters.plan_steps(
            separate=bool(separate), separator_model=str(separator_model or ""), reuse=bool(reuse),
            transcription=str(transcription or pipeline.DEFAULT_TRANSCRIPTION), translate=bool(translate),
            translator=str(translator or pipeline.TRANSLATOR_HYMT),
            target_language=str(target_language or "").strip(), cloud_only=not self._has_local_dub_tools(),
            drama3_tags=bool(drama3_tags), diarize_speakers=bool(diarize_speakers),
            diarization_backend=str(diarization_backend or "nemotron"),
            separate_overlaps=bool(separate_overlaps), match_voices=bool(match_voices))

    def options_label(self, separate, separator_model, reuse, transcription, aligner, merge_gap):
        return gr.update(label=presenters.options_label(
            separate=bool(separate), separator_model=str(separator_model or ""), reuse=bool(reuse),
            transcription=str(transcription or ""), aligner=bool(aligner), merge_gap=float(merge_gap or 0)))

    # -- Review lines -------------------------------------------------------

    def _session(self, session_id) -> sessions.Session | None:
        try:
            return sessions.load(self._runtime(), session_id) if session_id else None
        except H3Error:
            return None

    def summary(self, session: sessions.Session) -> str:
        """One line on what the next dub will voice."""
        return presenters.summary_html(session) if session.segments else "No lines yet."

    def board_for(self, session_id, board=None):
        session = self._session(session_id)
        return presenters.board_value(session, board) if session is not None else presenters.empty_board()

    def _inspector(self, session: sessions.Session | None, board) -> tuple:
        """The focused line in the inspector, its key, and the line numbers the line actions use.

        Outputs: heading, start, end, speaker, original, translation, dub, fit, line numbers, key.
        The key names the line the inspector shows, so its saves reach that line even after
        the board's focus has moved on or the lines were re-sorted.
        """
        focus = presenters.board_focus(board)
        lines = session.segments if session is not None else []
        if focus is None or not 0 <= focus < len(lines):
            return (presenters.inspector_heading(session, None), "", "", gr.update(choices=[], value=None), "", "",
                    True, "", "", None)
        line = lines[focus]
        speakers = pipeline.session_speakers(session)
        return (presenters.inspector_heading(session, focus), segment_tools.format_time(line["start"]),
                segment_tools.format_time(line["end"]),
                gr.update(choices=[(presenters.speaker_label(s), s) for s in speakers], value=line["speaker"]),
                line["source"], line["translation"], bool(line.get("dub", True)), presenters.fit_note(line),
                presenters.line_numbers(presenters.board_picks(board) or [focus]), _line_key(focus, line))

    def focus_line(self, session_id, board):
        """Outputs: as :meth:`_inspector`."""
        return self._inspector(self._session(session_id), board)

    def step_line(self, session_id, board, step: int):
        """The board with its focus moved to the previous or next line."""
        session = self._session(session_id)
        if session is None:
            return gr.skip()
        focus = presenters.board_focus(board)
        return presenters.board_value(session, board, focus=0 if focus is None else focus + step)

    def pick_lines(self, board):
        """The picked lines, or the focused one, as the line actions' numbers."""
        picks = presenters.board_picks(board)
        focus = presenters.board_focus(board)
        return presenters.line_numbers(picks or ([focus] if focus is not None else []))

    def _mutate_lines(self, session_id, board, change, *, with_session: bool = False):
        """Apply ``change`` to the saved lines in one disk read under the session lock.

        Returns ``(session, focus, error_status, meta)``.
        """
        if not str(session_id or "").strip():
            return None, None, "Analyze a source first; edits apply to an analyzed session.", {}
        target_holder: list[Any] = [None]
        meta: dict[str, Any] = {}
        try:
            def mutate(latest: sessions.Session) -> None:
                prev_segments = latest.segments
                meta["prev_count"] = len(prev_segments)
                meta["prev_speakers"] = list(dict.fromkeys(s["speaker"] for s in prev_segments))
                lines = [dict(line) for line in prev_segments]
                target_holder[0] = change(lines, latest, meta) if with_session else change(lines)
                pipeline.apply_same_language_rule(latest, lines)
                latest.segments = lines
                meta["new_speakers"] = list(dict.fromkeys(s["speaker"] for s in latest.segments))

            session = sessions.modify_by_id(self._runtime(), str(session_id), mutate)
        except H3Error as exc:
            msg = str(exc)
            if "Analyze a source first" in msg or "no longer available" in msg:
                return None, None, "Analyze a source first; edits apply to an analyzed session.", {}
            return None, None, f"**Not saved:** {exc}", {}
        except ValueError as exc:
            return None, None, f"**Not saved:** {exc}", {}
        target = target_holder[0]
        # Saving sorts the lines by time: follow the changed line to its new place.
        raw_focus = presenters.board_focus(board) if target is None else _find_line(session.segments, target)
        count = len(session.segments)
        if count:
            focus = min(max(int(raw_focus), 0), count - 1) if isinstance(raw_focus, (int, float)) else 0
        else:
            focus = None
        return session, focus, "", meta

    def _change_lines(self, session_id, board, change, *, with_session: bool = False):
        """Apply ``change(lines)`` to the saved lines under the session lock; returns focus target or None."""
        session, focus, status, _meta = self._mutate_lines(session_id, board, change, with_session=with_session)
        if session is None:
            return None, None, status
        return session, presenters.board_value(session, board, focus=focus), ""

    def save_focused(self, session_id, key, board, start, end, speaker, original, translation, dub,
                     drama3_text=None, *,
                     voice=_UNSET, _fast: bool = False):
        """Save the inspector's fields to the line it shows, found by ``key``.

        Outputs: board, table rows, inspector heading, fit, status, key.
        """
        begin, finish = segment_tools.parse_time(start), segment_tools.parse_time(end)
        needs_enhance = drama3_text is not None

        def change(lines, latest, meta):
            index = _find_line(lines, key)
            if index is None:
                raise H3Error("That line has changed; click it on the board again.")
            if begin is None or finish is None:
                raise H3Error("Start and end need times such as 01:13.5.")
            if not str(original or "").strip() and not str(translation or "").strip():
                raise H3Error("A line needs its original text or a translation.")
            old_speaker = lines[index]["speaker"]
            new_speaker = segment_tools.speaker_id(speaker)
            meta["old_index"] = index
            meta["speaker_changed"] = new_speaker != old_speaker
            new_translation = str(translation or "").strip()
            translation_changed = new_translation != lines[index]["translation"]
            lines[index].update(start=begin, end=max(finish, begin + segment_tools.MIN_SEGMENT_SECONDS),
                                speaker=new_speaker, source=str(original or "").strip(),
                                translation=new_translation, dub=bool(dub))
            if translation_changed and not needs_enhance:
                lines[index].pop("drama3_text", None)
            elif needs_enhance:
                from h3_app.dubbing import enhance as dub_enhance

                if drama3_text is not None:
                    cleaned_d3 = dub_enhance.clean_drama3_text(drama3_text, plain_fallback=new_translation)
                    if cleaned_d3:
                        lines[index]["drama3_text"] = cleaned_d3
                    else:
                        lines[index].pop("drama3_text", None)
            if voice is not _UNSET:
                self._apply_line_voice(lines[index], latest, voice)
            return lines[index]

        if _fast:
            session, focus, status, meta = self._mutate_lines(session_id, board, change, with_session=True)
            return session, focus, status, meta

        session, value, status = self._change_lines(session_id, board, change, with_session=True)
        if session is None:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), status, gr.skip()
        focus = value["focus"]
        line = session.segments[focus]
        # The viewer may have clicked another line while this saved; only a line that moved
        # takes the focus with it.
        value["keepFocus"] = focus == key.get("index")
        return (value, segment_tools.to_rows(session.segments), presenters.inspector_heading(session, focus),
                presenters.fit_note(line), "", _line_key(focus, line))

    def _apply_line_voice(self, segment: dict, latest: sessions.Session, voice: Any) -> None:
        if not voice:
            segment.pop("voice", None)
            return
        norm_voice = segment_tools.normalize_line_voice(voice)
        if norm_voice is None:
            raise H3Error("Choose a valid voice from the Voice Library or upload an audio clip.")
        if norm_voice["kind"] == "library":
            from h3_app.audio.speakers import load_speaker

            preset = load_speaker(norm_voice["key"], self._runtime())
            norm_voice["label"] = (
                f"{preset.group} / {preset.name}" if preset.group != "Global" else preset.name
            )
        elif norm_voice["kind"] == "upload":
            allowed_root = (latest.root / segment_tools.LINE_VOICE_DIR).resolve()
            candidate = (latest.root / norm_voice["file"]).resolve()
            if not candidate.is_relative_to(allowed_root) or not candidate.is_file():
                raise H3Error("That uploaded voice clip is no longer available; upload it again.")
        segment["voice"] = norm_voice

    def set_line_voice(self, session_id, key, voice, *, _fast: bool = True):
        """Set or clear a line's priority voice override without modifying its text or timestamps."""
        board = {"session": session_id, "focus": key.get("index") if isinstance(key, dict) else None}

        def change(lines, latest, meta):
            index = _find_line(lines, key)
            if index is None:
                raise H3Error("That line has changed; click it on the board again.")
            meta["old_index"] = index
            meta["speaker_changed"] = False
            self._apply_line_voice(lines[index], latest, voice)
            return lines[index]

        return self._edit_lines(session_id, board, change, "", _fast=_fast, with_session=True)

    def _edit_lines(self, session_id, board, change, done: str, *, _fast: bool = False, with_session: bool = False):
        """Outputs: board, table rows, status. The inspector follows the board's focus afterwards."""
        if _fast:
            session, focus, status, meta = self._mutate_lines(session_id, board, change, with_session=with_session)
            return session, focus, (status or done), meta
        session, value, status = self._change_lines(session_id, board, change, with_session=with_session)
        if session is None:
            return gr.skip(), gr.skip(), status
        return value, segment_tools.to_rows(session.segments), done

    def toggle_dub(self, session_id, board, *, _fast: bool = False):
        """A Dub switch on the board; it focuses that line. Outputs: board, table rows, status."""
        changed = board.get("changed") if isinstance(board, dict) else None
        index = changed.get("line") if isinstance(changed, dict) else None

        def change(lines, _latest, meta):
            _require_revision(board, lines)
            if not isinstance(index, int) or not 0 <= index < len(lines):
                raise H3Error("That line is no longer there.")
            meta["old_index"] = index
            meta["speaker_changed"] = False
            lines[index]["dub"] = bool(changed.get("dub"))
            return lines[index]

        return self._edit_lines(session_id, board, change, "", _fast=_fast, with_session=True)

    def add_line(self, session_id, board, *, _fast: bool = False, custom: dict | None = None):
        """A new line after the focused one, filling the gap before the next line. Outputs: board, rows, status."""
        focus = presenters.board_focus(board)

        def change(lines):
            _require_revision(board, lines)
            if custom is not None:
                begin = segment_tools.parse_time(custom.get("start"))
                finish = segment_tools.parse_time(custom.get("end"))
                source = str(custom.get("original") or "").strip()
                translation = str(custom.get("translation") or "").strip()
                if begin is None or finish is None:
                    raise H3Error("Start and end need times such as 01:13.5.")
                if not source and not translation:
                    raise H3Error("A line needs its original text or a translation.")
                line = {
                    "start": round(begin, 3),
                    "end": round(max(finish, begin + segment_tools.MIN_SEGMENT_SECONDS), 3),
                    "speaker": segment_tools.speaker_id(custom.get("speaker")),
                    "source": source,
                    "translation": translation,
                    "dub": bool(custom.get("dub", True)),
                }
                if custom.get("drama3_text"):
                    from h3_app.dubbing import enhance as dub_enhance

                    cleaned_d3 = dub_enhance.clean_drama3_text(custom["drama3_text"], plain_fallback=translation)
                    if cleaned_d3:
                        line["drama3_text"] = cleaned_d3
                lines.append(line)
                return line
            after = lines[focus] if focus is not None and 0 <= focus < len(lines) else None
            start = round(after["end"] + 0.05, 3) if after else 0.0
            later = [line["start"] for line in lines if line["start"] > start]
            end = round(min(later) - 0.05, 3) if later and min(later) - 0.05 > start + 0.5 else start + 1.5
            speaker = after["speaker"] if after else segment_tools.DEFAULT_SPEAKER
            line = {"start": start, "end": end, "speaker": speaker, "source": "…", "translation": "", "dub": True}
            lines.append(line)
            return line

        done = "" if custom is not None else "Added a line: type its original text and translation."
        return self._edit_lines(session_id, board, change, done, _fast=_fast)

    def delete_line(self, session_id, board, *, _fast: bool = False):
        """Remove the focused line. Outputs: board, table rows, status."""
        focus = presenters.board_focus(board)

        def change(lines):
            _require_revision(board, lines)
            if focus is None or not 0 <= focus < len(lines):
                raise H3Error("Pick a line on the board first.")
            if len(lines) == 1:
                raise H3Error("A session keeps at least one line.")
            lines.pop(focus)
            return None

        return self._edit_lines(session_id, board, change, "Line deleted.", _fast=_fast)

    def merge_lines(self, session_id, board, picked, *, relabel=False, _fast: bool = False):
        """Combine consecutive picked lines into one. Outputs: board, rows, status.

        When ``relabel`` is True (manual combine across mislabelled speakers), lines with
        different speaker labels may be combined and keep the speaker heard longest.
        """
        numbers = sorted({int(n) for n in picked or [] if isinstance(n, int) and not isinstance(n, bool)})

        def change(lines):
            _require_revision(board, lines)
            if len(numbers) < 2:
                raise H3Error("Pick two or more lines in a row to combine.")
            if numbers[0] < 0 or numbers[-1] >= len(lines):
                raise H3Error("Those lines have changed; pick them again.")
            if numbers != list(range(numbers[0], numbers[-1] + 1)):
                raise H3Error("Only lines next to each other can be combined.")
            group = lines[numbers[0]:numbers[-1] + 1]
            if not relabel and len({line["speaker"] for line in group}) > 1:
                raise H3Error("Only lines of one speaker can be combined.")
            merged = _merged(group)
            if relabel:
                merged["speaker"] = _dominant_speaker(group)
            lines[numbers[0]:numbers[-1] + 1] = [merged]
            return merged

        return self._edit_lines(session_id, board, change, f"Combined {len(numbers)} lines into one.", _fast=_fast)

    def merge_groups(self, session_id, board, groups, relabel=False, *, _fast: bool = False):
        """Combine several runs of neighbouring lines at once. Outputs: board, rows, status.

        Each group is a list of line numbers next to each other; groups may not overlap. They
        are combined last first, so the numbers of the earlier groups still hold. Lines of more
        than one speaker are combined only with ``relabel`` (groups confirmed by context, where
        the speaker separation may be wrong); the combined line takes the speaker heard longest.
        """
        runs = []
        for group in groups if isinstance(groups, list) else []:
            numbers = sorted({int(n) for n in group or [] if isinstance(n, int) and not isinstance(n, bool)})
            if len(numbers) >= 2:
                runs.append(numbers)

        def change(lines):
            _require_revision(board, lines)
            if not runs:
                raise H3Error("Pick two or more lines in a row to combine.")
            seen = set()
            for numbers in runs:
                if numbers[0] < 0 or numbers[-1] >= len(lines):
                    raise H3Error("Those lines have changed; detect them again.")
                if numbers != list(range(numbers[0], numbers[-1] + 1)):
                    raise H3Error("Only lines next to each other can be combined.")
                if seen & set(numbers):
                    raise H3Error("Two groups share a line; detect them again.")
                seen |= set(numbers)
                if not relabel and len({lines[n]["speaker"] for n in numbers}) > 1:
                    raise H3Error(f"Lines {numbers[0] + 1}–{numbers[-1] + 1} have more than one speaker.")
            first = None
            for numbers in sorted(runs, reverse=True):
                group = lines[numbers[0]:numbers[-1] + 1]
                merged = _merged(group)
                merged["speaker"] = _dominant_speaker(group)
                lines[numbers[0]:numbers[-1] + 1] = [merged]
                first = merged
            return first

        count = sum(len(numbers) for numbers in runs)
        return self._edit_lines(session_id, board, change,
                                f"Combined {count} lines into {len(runs)}." if runs else "", _fast=_fast)

    def split_line(self, session_id, board, *, translation_split: int | None = None,
                   original_split: int | None = None, _fast: bool = False):
        """Split the focused line into two consecutive lines. Outputs: board, rows, status."""
        focus = presenters.board_focus(board)

        def _split_text(text: str, pos: int | None) -> tuple[str, str]:
            raw = str(text or "")
            if not raw.strip():
                return "", ""
            if isinstance(pos, int) and 0 < pos < len(raw):
                left, right = raw[:pos].strip(), raw[pos:].strip()
                if left and right:
                    return left, right
            stripped = raw.strip()
            if len(stripped) < 2:
                return stripped, ""
            mid = len(stripped) // 2
            best = None
            best_dist = len(stripped)
            for match in re.finditer(r"(?<=[.!?;,，。！？；、])\s*|\s+", stripped):
                cut = match.end()
                if 0 < cut < len(stripped) and stripped[:cut].strip() and stripped[cut:].strip():
                    dist = abs(cut - mid)
                    if dist < best_dist:
                        best_dist, best = dist, cut
            if best is None:
                best = mid
            return stripped[:best].strip(), stripped[best:].strip()

        def change(lines):
            _require_revision(board, lines)
            if focus is None or not 0 <= focus < len(lines):
                raise H3Error("Pick a line on the board first.")
            line = lines[focus]
            span = float(line["end"]) - float(line["start"])
            if span < segment_tools.MIN_SEGMENT_SECONDS * 2 + 0.02:
                raise H3Error("This line is too short to split further.")
            src_a, src_b = _split_text(line.get("source", ""), original_split)
            trn_a, trn_b = _split_text(line.get("translation", ""), translation_split)
            if not src_b and not trn_b:
                raise H3Error("Place the cursor inside the text or add more words before splitting.")
            ref_a, ref_b = (trn_a, trn_b) if (trn_a and trn_b) else (src_a, src_b)
            ratio = len(ref_a) / max(1, len(ref_a) + len(ref_b)) if (ref_a and ref_b) else 0.5
            ratio = min(0.85, max(0.15, ratio))
            cut = round(float(line["start"]) + span * ratio, 3)
            cut = max(round(float(line["start"]) + segment_tools.MIN_SEGMENT_SECONDS, 3),
                      min(round(float(line["end"]) - segment_tools.MIN_SEGMENT_SECONDS, 3), cut))
            first = {
                "start": line["start"], "end": cut, "speaker": line["speaker"],
                "source": src_a or line.get("source", ""), "translation": trn_a, "dub": bool(line.get("dub", True)),
                **({"voice": dict(line["voice"])} if isinstance(line.get("voice"), dict) else {}),
            }
            second = {
                "start": cut, "end": line["end"], "speaker": line["speaker"],
                "source": src_b or "…", "translation": trn_b, "dub": bool(line.get("dub", True)),
                **({"voice": dict(line["voice"])} if isinstance(line.get("voice"), dict) else {}),
            }
            lines[focus:focus + 1] = [first, second]
            return first

        return self._edit_lines(session_id, board, change, "Split line into two.", _fast=_fast)

    def restore_lines(self, session_id, board, snapshot_lines: list[dict], *, _fast: bool = False):
        """Restore a saved line snapshot under revision check for Undo / Redo."""
        if not isinstance(snapshot_lines, list) or not snapshot_lines:
            raise H3Error("Nothing to restore.")

        def change(lines):
            _require_revision(board, lines)
            normalized = segment_tools.normalize(snapshot_lines)
            if not normalized:
                raise H3Error("Snapshot has no valid lines.")
            lines[:] = normalized
            return None

        return self._edit_lines(session_id, board, change, "", _fast=_fast)

    def assign_speaker_lines(self, session_id, board, picked, speaker, *, _fast: bool = True):
        """Assign ``speaker`` to every picked line index in one atomic revision-checked edit."""
        numbers = sorted({int(n) for n in picked or [] if isinstance(n, int) and not isinstance(n, bool)})
        new_spk = segment_tools.speaker_id(speaker)

        def change(lines, latest, meta):
            _require_revision(board, lines)
            if not numbers:
                raise H3Error("Pick one or more lines first.")
            if numbers[0] < 0 or numbers[-1] >= len(lines):
                raise H3Error("Those lines have changed; pick them again.")
            changed_any = False
            for idx in numbers:
                if lines[idx]["speaker"] != new_spk:
                    lines[idx]["speaker"] = new_spk
                    changed_any = True
            if changed_any or new_spk != segment_tools.DEFAULT_SPEAKER:
                latest.data["custom_speakers"] = True
            meta["speaker_changed"] = changed_any
            return lines[numbers[0]]

        label = presenters.speaker_label(new_spk)
        return self._edit_lines(
            session_id, board, change,
            f"Assigned {len(numbers)} line(s) to {label}.",
            _fast=_fast, with_session=True,
        )

    def rename_speaker_global(self, session_id, board, from_speaker: str, to_speaker: str, *, _fast: bool = True):
        """Rename (or merge) ``from_speaker`` to ``to_speaker`` across all lines and speaker settings."""
        src_spk = str(from_speaker or "").strip()
        dst_spk = segment_tools.speaker_id(to_speaker)
        if not src_spk or not str(to_speaker or "").strip():
            raise H3Error("Enter both the speaker to rename and the new speaker name.")
        if src_spk == dst_spk:
            raise H3Error("The new speaker name is the same as the current one.")
        count_holder = [0]
        merged_holder = [False]

        def change(lines, latest, meta):
            _require_revision(board, lines)
            existing = {line["speaker"] for line in lines}
            if src_spk not in existing:
                raise H3Error("That speaker is no longer in this session.")
            merged_holder[0] = dst_spk in existing
            count = 0
            for line in lines:
                if line["speaker"] == src_spk:
                    line["speaker"] = dst_spk
                    count += 1
            count_holder[0] = count
            latest.data["custom_speakers"] = True
            meta["speaker_changed"] = True
            spk_cfg = latest.data.get("speaker_settings")
            if isinstance(spk_cfg, dict) and src_spk in spk_cfg:
                prev_entry = spk_cfg.pop(src_spk)
                if dst_spk not in spk_cfg:
                    spk_cfg[dst_spk] = prev_entry
            spk_desc = latest.data.get("speakers")
            if isinstance(spk_desc, dict) and src_spk in spk_desc:
                prev_desc = spk_desc.pop(src_spk)
                if dst_spk not in spk_desc and prev_desc:
                    spk_desc[dst_spk] = prev_desc
            return None

        session, focus, status, meta = self._mutate_lines(session_id, board, change, with_session=True)
        if session is not None and not status:
            verb = "Merged" if merged_holder[0] else "Renamed"
            status = (
                f"{verb} {presenters.speaker_label(src_spk)} → {presenters.speaker_label(dst_spk)} "
                f"across {count_holder[0]} line(s)."
            )
        return session, focus, status, meta

    def replace_in_lines(
        self,
        session_id,
        board,
        find_text: str,
        replace_text: str,
        *,
        field: str = "translation",
        case_sensitive: bool = False,
        picked: list[int] | None = None,
        _fast: bool = True,
    ):
        """Find & replace text across ``translation``, ``original``, or ``both`` in all or picked lines."""
        needle = str(find_text or "")
        if not needle:
            raise H3Error("Enter text to find first.")
        replacement = str(replace_text if replace_text is not None else "")
        if field not in {"translation", "original", "both"}:
            raise H3Error("Choose where to replace: translation, original, or both.")
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(re.escape(needle), flags)
        picked_set = (
            {int(n) for n in picked if isinstance(n, int) and not isinstance(n, bool)}
            if picked else None
        )
        stats = [0, 0]  # [replacements, lines_touched]

        def change(lines, _latest, _meta):
            _require_revision(board, lines)
            first_hit = None
            for idx, line in enumerate(lines):
                if picked_set is not None and idx not in picked_set:
                    continue
                touched = False
                if field in {"original", "both"} and line.get("source"):
                    new_src, n_src = pattern.subn(replacement, line["source"])
                    if n_src and new_src.strip():
                        line["source"] = new_src.strip()
                        stats[0] += n_src
                        touched = True
                if field in {"translation", "both"} and line.get("translation"):
                    new_trn, n_trn = pattern.subn(replacement, line["translation"])
                    if n_trn:
                        cleaned = new_trn.strip()
                        if cleaned != line["translation"]:
                            line["translation"] = cleaned
                            line.pop("drama3_text", None)
                            stats[0] += n_trn
                            touched = True
                if touched:
                    stats[1] += 1
                    if first_hit is None:
                        first_hit = line
            if stats[0] == 0:
                raise H3Error(f'No matches found for "{needle}".')
            return first_hit

        session, focus, status, meta = self._mutate_lines(session_id, board, change, with_session=True)
        if session is not None and not status:
            status = f"Replaced {stats[0]} occurrence(s) across {stats[1]} line(s)."
        return session, focus, status, meta

    def apply_imported_lines(
        self,
        session_id,
        board,
        imported_segments: list[dict],
        *,
        mode: str = "replace",
        _fast: bool = True,
    ):
        """Import parsed subtitle segments into an existing session (replace all lines or match translations)."""
        cleaned = segment_tools.normalize(imported_segments)
        if not cleaned:
            raise H3Error("The uploaded subtitle file has no timed lines.")
        matched_count = [0]

        def change(lines, latest, meta):
            _require_revision(board, lines)
            if mode == "translations":
                # Match 1-to-1 when cue counts match; otherwise match each existing line to best overlapping cue.
                if len(cleaned) == len(lines):
                    for idx, src_cue in enumerate(cleaned):
                        trn = (src_cue.get("translation") or src_cue.get("source") or "").strip()
                        if trn and trn != lines[idx]["translation"]:
                            lines[idx]["translation"] = trn
                            lines[idx].pop("drama3_text", None)
                            matched_count[0] += 1
                else:
                    for line in lines:
                        l_start, l_end = float(line["start"]), float(line["end"])
                        best_cue = None
                        best_score = -1e9
                        for cue in cleaned:
                            c_start, c_end = float(cue["start"]), float(cue["end"])
                            overlap = min(l_end, c_end) - max(l_start, c_start)
                            dist = abs(((l_start + l_end) - (c_start + c_end)) * 0.5)
                            score = overlap * 4.0 - dist
                            if (overlap > 0.05 or dist < 1.2) and score > best_score:
                                best_score = score
                                best_cue = cue
                        if best_cue is not None:
                            trn = (best_cue.get("translation") or best_cue.get("source") or "").strip()
                            if trn and trn != line["translation"]:
                                line["translation"] = trn
                                line.pop("drama3_text", None)
                                matched_count[0] += 1
                if matched_count[0] == 0:
                    raise H3Error("No matching lines or updated translations found in the imported file.")
                return lines[0] if lines else None
            speakers_set = {seg["speaker"] for seg in cleaned}
            if len(speakers_set) > 1 or any(s != segment_tools.DEFAULT_SPEAKER for s in speakers_set):
                meta["speaker_changed"] = True
                latest.data["custom_speakers"] = True
            lines[:] = cleaned
            matched_count[0] = len(cleaned)
            return lines[0] if lines else None

        session, focus, status, meta = self._mutate_lines(session_id, board, change, with_session=True)
        if session is not None and not status:
            status = (
                f"Applied imported translations to {matched_count[0]} line(s)."
                if mode == "translations"
                else f"Imported {matched_count[0]} subtitle line(s)."
            )
        return session, focus, status, meta

    def save_lines(self, session_id, rows, *, _fast: bool = False):
        """Save the table's rows as the session's lines (runs on every edit).

        Outputs: line rows, status. Saving sorts lines by time and drops empty ones; when
        that changes the order or numbering of the finished rows, the table is redrawn so
        the line numbers used by the line actions match what is saved. A row still being
        filled in (no times or text yet) stays in the editor until it is complete.
        """
        if not str(session_id or "").strip():
            msg = "Analyze a source first; edits apply to an analyzed session."
            return (None, msg, [], {}) if _fast else (gr.skip(), msg)
        rows = segment_tools.table_rows(rows)
        parsed_pairs: list[tuple[int | None, dict, str | None]] = []
        unfinished_rows: list = []
        finished_rows: list = []
        has_d3 = False
        for row in rows:
            seg = segment_tools.row_segment(row)
            if seg is not None:
                finished_rows.append(row)
                orig_num = row[0] if row and isinstance(row[0], int) and not isinstance(row[0], bool) else None
                raw_d3 = str(row[7] or "") if isinstance(row, (list, tuple)) and len(row) > 7 else None
                if raw_d3 is not None:
                    has_d3 = True
                parsed_pairs.append((orig_num - 1 if orig_num and orig_num >= 1 else None, seg, raw_d3))
            elif row and row[0] is None:
                unfinished_rows.append(row)

        meta: dict[str, Any] = {}
        try:
            def mutate(latest: sessions.Session) -> None:
                dub_enhance = None
                if has_d3:
                    from h3_app.dubbing import enhance as dub_enhance

                prev_segs = latest.segments
                meta["prev_speakers"] = list(dict.fromkeys(s["speaker"] for s in prev_segs))
                existing_by_sig = {
                    (round(float(seg["start"]), 3), seg["speaker"], seg["source"], seg["translation"]): {
                        k: seg[k] for k in ("drama3_text", "voice") if seg.get(k)
                    }
                    for seg in prev_segs
                }
                next_lines = []
                for prev_idx, base_seg, raw_d3 in parsed_pairs:
                    item = dict(base_seg)
                    sig = (round(float(item["start"]), 3), item["speaker"], item["source"], item["translation"])
                    enh = existing_by_sig.get(sig)
                    if enh is None and prev_idx is not None and 0 <= prev_idx < len(prev_segs):
                        old = prev_segs[prev_idx]
                        if old.get("translation") == item["translation"]:
                            enh = {k: old[k] for k in ("drama3_text", "voice") if old.get(k)}
                        else:
                            if old.get("voice"):
                                enh = {"voice": old["voice"]}
                            if raw_d3 == old.get("drama3_text"):
                                raw_d3 = None
                    if enh:
                        item.update(enh)
                    if raw_d3 is not None and dub_enhance is not None:
                        cleaned_d3 = dub_enhance.clean_drama3_text(raw_d3, plain_fallback=item["translation"])
                        if cleaned_d3:
                            item["drama3_text"] = cleaned_d3
                        else:
                            item.pop("drama3_text", None)
                    next_lines.append(item)
                pipeline.apply_same_language_rule(latest, next_lines)
                latest.segments = next_lines
                meta["new_speakers"] = list(dict.fromkeys(s["speaker"] for s in latest.segments))

            session = sessions.modify_by_id(self._runtime(), str(session_id), mutate)
        except H3Error as exc:
            msg = str(exc)
            err = "Analyze a source first; edits apply to an analyzed session." if ("Analyze a source first" in msg or "no longer available" in msg) else f"**Not saved:** {exc}"
            return (None, err, [], {}) if _fast else (gr.skip(), err)
        except ValueError as exc:
            err = f"**Not saved:** {exc}"
            return (None, err, [], {}) if _fast else (gr.skip(), err)

        if _fast:
            note = (f" · {len(unfinished_rows)} unfinished row(s) not saved yet: each needs a start, an end and text"
                    if unfinished_rows else "")
            return session, note, unfinished_rows, meta

        saved = segment_tools.to_rows(session.segments)

        def layout(table):
            return [(row[0] if row else None, segment_tools.parse_time(row[1]) if len(row) > 1 else None)
                    for row in table]

        redraw = layout(finished_rows) != layout(saved)
        unfinished = 0 if redraw else len(rows) - len(finished_rows)
        note = (f" · {unfinished} unfinished row(s) not saved yet: each needs a start, an end and text"
                if unfinished else "")
        return (saved if redraw else gr.skip()), self.summary(session) + note

    def open_session(self, session_id):
        """Outputs: session id, board, table rows, status, target language."""
        if not session_id:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        try:
            session = sessions.load(self._runtime(), session_id)
        except H3Error as exc:
            return gr.skip(), gr.skip(), gr.skip(), f"**Error:** {exc}", gr.skip()
        return (session.id, presenters.board_value(session), segment_tools.to_rows(session.segments),
                f"Opened **{session.data.get('name') or 'the session'}** with {len(session.segments)} line(s).",
                session.data.get("target_language") or gr.skip())

    # -- Dub ----------------------------------------------------------------

    def _voice_choices(self):
        """The original voice, then every saved Drama 3 speaker."""
        from h3_app.audio import speakers as soundstage_speakers

        choices = [("Cloned from the original", pipeline.ORIGINAL_VOICE)]
        for entry in soundstage_speakers.speaker_names(self._runtime()):
            choices.append(entry if isinstance(entry, tuple) else (entry, entry))
        return choices

    def speakers(self, session_id):
        """Outputs: speakers panel, speaker cards. Shown only when the transcription told speakers apart."""
        session = self._session(session_id)
        if session is None or not pipeline.speaker_settings_available(session):
            return gr.update(visible=False), gr.skip()
        return gr.update(visible=True), presenters.speakers_value(session, self._voice_choices())

    def save_speaker(self, session_id, cards):
        """Save the changed card's voice and volume for the next preview and dub. Outputs: status."""
        session = self._session(session_id)
        cards = cards if isinstance(cards, dict) else {}
        index = cards.get("changed")
        entries = cards.get("speakers") or []
        if session is None or not isinstance(index, int) or not 0 <= index < len(entries):
            return gr.skip()
        speakers = pipeline.session_speakers(session)
        if index >= len(speakers):
            return "**Not saved:** the speakers changed; open the Dub step again."
        entry = entries[index]
        try:
            pipeline.set_speaker(self._runtime(), session.id, speakers[index], voice=str(entry.get("voice") or ""),
                                 volume=float(entry.get("volume", 100)))
        except (H3Error, TypeError, ValueError) as exc:
            return f"**Not saved:** {exc}"
        return ""

    def voice_default(self, session_id, project_settings=None):
        """Outputs: Clone from, set to the session's transcription default."""
        session = self._session(session_id)
        if isinstance(project_settings, dict) and project_settings.get("session") == session_id:
            return project_settings.get("voice_mode", gr.skip())
        return gr.skip() if session is None else pipeline.default_voice_mode(session.data.get("pipeline"))

    def readiness(self, session_id):
        return presenters.readiness_html(self._session(session_id))

    def clear_results(self, session_id=None, project_settings=None):
        """A new session makes the previous one's line picks, preview and dub stale.

        Outputs: line controls, result files/status, export source/button/file/status.
        """
        regenerate = (project_settings.get("regenerate", "") if isinstance(project_settings, dict)
                      and project_settings.get("session") == session_id else "")
        return ("", "", None, regenerate, gr.update(value="", visible=False), gr.update(value=None, visible=True), None,
                None, "", None, gr.update(interactive=False), None, "")

    def session_source(self, session_id):
        session = self._session(session_id)
        return str(session.path("source")) if session else gr.skip()

    def project_selection(self, project, session_id):
        """Advance browser context only when the backend attached this completed analysis."""
        if not project:
            return None
        from h3_app.dubbing import projects

        try:
            _, session = projects.load(self._runtime(), project["name"])
        except H3Error:
            return None
        return {"name": project["name"], "session": session_id} if session.id == session_id else None

    def restore_result(self, session_id):
        """Reopen the latest completed dub without invoking any models."""
        from h3_app.dubbing.results import load_result

        session = self._session(session_id)
        output = session.data.get("last_output") if session else None
        result = load_result(output) if output else None
        if result is None:
            return (gr.skip(),) * 9
        picture = result.video or result.lip_sync
        video = str(picture) if picture else None
        translated = result.translated_subtitles
        export = {"video": video, "subtitles": str(translated)} if video and translated else None
        return (panel_update(dub_html(result.player, scope="dub")) if result.player else gr.update(visible=False),
                gr.update(value=video, visible=bool(video)), str(result.audio) if result.audio else None,
                [str(p) for p in result.subtitles], "Opened the latest saved dub.", export,
                gr.update(interactive=bool(export)), None, "")

    def analyze_source(self, source, library, separate, separator_model, transcription, source_language,
                       target_language, translate, translator, aligner, merge_gap, gemini_model, api_key, notes,
                       reuse=True, refine_timestamps=True, translation_context=False, project=None,
                       manual_reply="", style=pipeline.DEFAULT_STYLE, rewrite=False, shorten_lines=False,
                       readings=False, moss_backend="", moss_model="", drama3_tags=True,
                       cohere_transcript_mode="verbatim", cohere_vad=True,
                       diarize_speakers=True, separate_overlaps=False, match_voices=False,
                       voice_group="", identity_scope="", min_speakers=0, max_speakers=0,
                       diarization_backend="nemotron", gemini_transcribe_tier="free"):
        """Outputs: session id, board, table rows, status, plan. The plan marks the step running."""
        chosen = source or library
        steps = self._plan_steps(separate, separator_model, reuse, transcription, translate, translator,
                                 target_language, drama3_tags=drama3_tags,
                                 diarize_speakers=diarize_speakers, diarization_backend=diarization_backend,
                                 separate_overlaps=separate_overlaps, match_voices=match_voices)
        active = None
        try:
            if not chosen:
                raise H3Error("Upload a video or audio file, or pick one from Media.")
            resolved_scope = str(identity_scope or "").strip() or (
                str(project["name"]).strip() if isinstance(project, dict) and project.get("name") else ""
            )
            request = pipeline.AnalyzeRequest(
                str(chosen), transcription, str(target_language or "").strip(), source_language, bool(translate),
                translator, bool(separate), separator_model, bool(aligner), float(merge_gap), gemini_model,
                str(api_key or ""), True, str(notes or ""), bool(reuse), bool(refine_timestamps),
                bool(translation_context), str(manual_reply or ""), not self._has_local_dub_tools(), str(style or ""),
                bool(rewrite), shorten_lines=bool(shorten_lines), readings=bool(readings), moss_backend=moss_backend,
                moss_model=moss_model, drama3_tags=bool(drama3_tags),
                cohere_transcript_mode=str(cohere_transcript_mode or "verbatim"),
                cohere_vad=bool(cohere_vad),
                diarize_speakers=bool(diarize_speakers),
                diarization_backend=str(diarization_backend or "nemotron"),
                separate_overlaps=bool(separate_overlaps),
                match_voices=bool(match_voices),
                voice_group=str(voice_group or "").strip(),
                identity_scope=resolved_scope,
                min_speakers=max(0, int(min_speakers or 0)),
                max_speakers=max(0, int(max_speakers or 0)),
                gemini_transcribe_tier=str(gemini_transcribe_tier or "free"))
            pipe_cap = self._pipeline_capability(transcription)
            for update in self._cloud(lambda **kw: pipeline.analyze(request, **kw),
                                      without_gpu=transcription in pipeline.CLOUD_PIPELINES,
                                      capability=pipe_cap or ("dub_tools" if self._has_local_dub_tools() else None)):
                if isinstance(update, pipeline.Analysis):
                    session = update.session
                    message = update.message
                    if project:
                        from h3_app.dubbing import projects

                        try:
                            attached = projects.attach(
                                self._runtime(), project["name"], session.id,
                                expected_session=project["session"], expected_generation=project.get("generation"),
                            )
                        except OSError as exc:
                            record_failure(exc)
                            message += f" Project could not be updated: {exc}. Save project to keep these lines."
                        else:
                            if not attached:
                                message += " Project changed during analysis; Save project to keep these lines."
                    yield (session.id, presenters.board_value(session), segment_tools.to_rows(session.segments),
                           message, presenters.plan_html(steps, finished=True))
                else:
                    active = presenters.step_for_status(update) or active
                    yield gr.skip(), gr.skip(), gr.skip(), update, presenters.plan_html(steps, active=active)
        except Exception as exc:
            yield gr.skip(), gr.skip(), gr.skip(), self._failed(exc), presenters.plan_html(steps)

    def translate_lines(self, session_id, board, target_language, translator, gemini_model, api_key, notes,
                        translation_context=False, style=pipeline.DEFAULT_STYLE, rewrite=False, shorten_lines=False,
                        readings=False):
        """Translate the picked lines again; with none picked, fill the untranslated ones.

        In the same language, Copy puts the lines back to what was said and Rewrite rewrites them.

        Outputs: board, table rows, line status.
        """
        try:
            session = sessions.load(self._runtime(), session_id)
            indices = [index for index in presenters.board_picks(board) if index < len(session.segments)] or None
            request = pipeline.AnalyzeRequest("", target_language=str(target_language or "").strip(),
                                              translator=translator, gemini_model=gemini_model,
                                              api_key=str(api_key or ""), notes=str(notes or ""),
                                              translation_context=bool(translation_context),
                                              style=str(style or ""), rewrite=bool(rewrite),
                                              shorten_lines=bool(shorten_lines), readings=bool(readings))
            for update in self._cloud(lambda **kw: pipeline.retranslate(session_id, indices, request, **kw),
                                      without_gpu=translator == pipeline.TRANSLATOR_GEMINI,
                                      capability="dub_tools" if translator != pipeline.TRANSLATOR_GEMINI else None):
                if isinstance(update, pipeline.Analysis):
                    yield (presenters.board_value(update.session, board),
                           segment_tools.to_rows(update.session.segments), update.message)
                else:
                    yield gr.skip(), gr.skip(), update
        except Exception as exc:
            yield gr.skip(), gr.skip(), self._failed(exc)

    def refine_lines(self, session_id, board, target_language="", gemini_model="", api_key="", notes="",
                     style=pipeline.DEFAULT_STYLE, shorten_lines=False, readings=False, drama3_tags=False):
        """Refine existing translations/rewrites using the configured LLM.

        Outputs: board, table rows, line status.
        """
        try:
            session = sessions.load(self._runtime(), session_id)
            indices = [index for index in presenters.board_picks(board) if index < len(session.segments)] or None
            request = pipeline.AnalyzeRequest(
                "",
                target_language=str(target_language or "").strip(),
                translator=pipeline.TRANSLATOR_GEMINI,
                gemini_model=gemini_model,
                api_key=str(api_key or ""),
                notes=str(notes or ""),
                style=str(style or ""),
                shorten_lines=bool(shorten_lines),
                readings=bool(readings),
                drama3_tags=bool(drama3_tags),
            )
            for update in self._cloud(
                lambda **kw: pipeline.refine_translations(session_id, indices, request, **kw),
                without_gpu=True,
            ):
                if isinstance(update, pipeline.Analysis):
                    yield (presenters.board_value(update.session, board),
                           segment_tools.to_rows(update.session.segments), update.message)
                else:
                    yield gr.skip(), gr.skip(), update
        except Exception as exc:
            yield gr.skip(), gr.skip(), self._failed(exc)

    def shorten_lines(self, session_id, board, target_language="", gemini_model="", api_key="", notes="",
                      style=pipeline.DEFAULT_STYLE, readings=False):
        """Shorten overly long translations/rewrites to fit each line's speaking slot."""
        try:
            session = sessions.load(self._runtime(), session_id)
            indices = [index for index in presenters.board_picks(board) if index < len(session.segments)] or None
            request = pipeline.AnalyzeRequest(
                "",
                target_language=str(target_language or "").strip(),
                translator=pipeline.TRANSLATOR_GEMINI,
                gemini_model=gemini_model,
                api_key=str(api_key or ""),
                notes=str(notes or ""),
                style=str(style or ""),
                shorten_lines=True,
                readings=bool(readings),
                drama3_tags=False,
            )
            for update in self._cloud(
                lambda **kw: pipeline.shorten_to_fit(session_id, indices, request, **kw),
                without_gpu=True,
            ):
                if isinstance(update, pipeline.Analysis):
                    yield (presenters.board_value(update.session, board),
                           segment_tools.to_rows(update.session.segments), update.message)
                else:
                    yield gr.skip(), gr.skip(), update
        except Exception as exc:
            yield gr.skip(), gr.skip(), self._failed(exc)

    def enhance_lines(self, session_id, board, target="drama3", gemini_model="", api_key="",
                      refine_translations=False, style=pipeline.DEFAULT_STYLE, notes="",
                      shorten_lines=False, readings=False):
        """Auto-enhance plain translations with Drama 3 speech tags (shared with ZONOS3-Small).

        Outputs: board, table rows, line status.
        """
        from h3_app.dubbing import enhance as dub_enhance

        try:
            session = sessions.load(self._runtime(), session_id)
            indices = [index for index in presenters.board_picks(board) if index < len(session.segments)] or None
            for update in self._cloud(
                lambda **kw: dub_enhance.enhance_session_lines(
                    session_id,
                    indices,
                    target=str(target or "drama3"),
                    gemini_model=str(gemini_model or ""),
                    api_key=str(api_key or ""),
                    refine_translations=bool(refine_translations),
                    style=str(style or ""),
                    notes=str(notes or ""),
                    shorten_lines=bool(shorten_lines),
                    readings=bool(readings),
                    runtime=kw["runtime"],
                ),
                without_gpu=True,
            ):
                if isinstance(update, tuple):
                    updated_session, message = update
                    yield (presenters.board_value(updated_session, board),
                           segment_tools.to_rows(updated_session.segments), message)
                else:
                    yield gr.skip(), gr.skip(), update
        except Exception as exc:
            yield gr.skip(), gr.skip(), self._failed(exc)

    # -- Chat models, by hand -------------------------------------------------

    def source_prompt(self, target_language, translate, notes, style=pipeline.DEFAULT_STYLE, shorten_lines=False,
                      readings=False, drama3_tags=True):
        """The prompt to send a chat model with audio or video."""
        target = str(target_language or "").strip()
        if translate and not target:
            raise gr.Error("Choose the language to dub into.")
        return dub_gemini.transcribe_prompt(target_language=target, translate=bool(translate),
                                            ignore_non_speech=True, notes=str(notes or ""),
                                            style=pipeline.style_text(style), shorten=bool(shorten_lines),
                                            readings=bool(readings), accept_video=True,
                                            drama3_tags=bool(drama3_tags))

    def prepare_speech(self, source, library, separate, separator_model, reuse, target_language):
        """Outputs: audio file, status. Studio attaches the vocals; Workshop the soundtrack, or stems it has."""
        yield None, "Preparing the audio…"
        try:
            chosen = source or library
            if not chosen:
                raise H3Error("Upload a video or audio file, or pick one from Media.")
            request = pipeline.AnalyzeRequest(
                str(chosen), pipeline.PIPELINE_MANUAL, str(target_language or "").strip(), separate=bool(separate),
                separator_model=separator_model, reuse=bool(reuse), cloud_only=not self._has_local_dub_tools())
            for update in self._cloud(lambda **kw: pipeline.prepare_speech(request, **kw),
                                      without_gpu=True,
                                      capability="dub_tools" if self._has_local_dub_tools() else None):
                if isinstance(update, Path):
                    # Sessions are private: copy into a pruned workspace staging folder for download.
                    prepared_root = sessions.sessions_dir(self._runtime()).parent / "dubbing-prepared"
                    prepared_root.mkdir(parents=True, exist_ok=True)
                    cutoff = time.time() - 86400
                    for entry in prepared_root.iterdir():
                        try:
                            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                                shutil.rmtree(entry, ignore_errors=True)
                        except OSError:
                            continue
                    slot = prepared_root / uuid.uuid4().hex
                    slot.mkdir(parents=True, exist_ok=True)
                    copy = slot / f"{Path(chosen).stem}-speech.mp3"
                    shutil.copy2(update, copy)
                    yield str(copy), "Attach this audio in the chat with the prompt."
                else:
                    yield gr.skip(), update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def lines_prompt(self, session_id, board, target_language, notes, style=pipeline.DEFAULT_STYLE, shorten_lines=False,
                     readings=False, mode="translate", drama3_tags=False):
        """Outputs: hidden prompt, the record of its lines, line status. Picked lines, else every line."""
        try:
            session = sessions.load(self._runtime(), session_id)
            picked = [index for index in presenters.board_picks(board) if index < len(session.segments)] or None
            prompt, request = pipeline.translation_request(
                session,
                picked,
                target_language,
                notes,
                style,
                shorten=bool(shorten_lines),
                readings=bool(readings),
                mode=str(mode or "translate"),
                drama3_tags=bool(drama3_tags),
            )
        except H3Error as exc:
            raise gr.Error(str(exc)) from exc
        count = len(request["lines"])
        req_mode = request.get("mode", "translate")
        tags_note = " with Drama 3 tags" if request.get("drama3_tags") and req_mode != "enhance" else ""
        if req_mode == "enhance":
            status = f"Copied a Drama 3 enhancement prompt for {count} line(s)."
        elif req_mode == "refine":
            status = f"Copied a refine prompt for {count} line(s) into {request['target']}{tags_note}."
        else:
            status = f"Copied a prompt for {count} line(s) into {request['target']}{tags_note}."
        return prompt, request, status

    def apply_lines_reply(self, session_id, request, reply, board):
        """Outputs: board, table rows, line status."""
        try:
            update = pipeline.apply_translation_reply(session_id, request, reply, runtime=self._runtime())
        except H3Error as exc:
            return gr.skip(), gr.skip(), f"**Not saved:** {exc}"
        return (presenters.board_value(update.session, board), segment_tools.to_rows(update.session.segments),
                update.message)

    # -- Generation ---------------------------------------------------------

    def _dub_request(self, session_id, voice_mode, preset, timing, max_speed, parallel, speech_volume=100,
                     background_volume=100, keep_original=True, regenerate="", word_timing=True, tts_engine=pipeline.DEFAULT_TTS_ENGINE,
                     fallback_failed_takes=False, fill_empty_with_original=False, denoise_references=False, speech_takes=0):
        session = sessions.load(self._runtime(), session_id)
        fresh = tuple(segment_tools.parse_line_numbers(regenerate, len(session.segments)))
        return pipeline.DubRequest(
            session_id, voice_mode=voice_mode, preset=preset, timing=timing, parallel=int(parallel),
            max_speed=float(max_speed), speech_volume=float(speech_volume),
            background_volume=float(background_volume), keep_original_track=bool(keep_original),
            regenerate=fresh, word_timing=bool(word_timing), tts_engine=str(tts_engine or pipeline.DEFAULT_TTS_ENGINE),
            fallback_failed_takes=bool(fallback_failed_takes),
            fill_empty_with_original=bool(fill_empty_with_original),
            denoise_references=bool(denoise_references), speech_takes=int(speech_takes))

    def _preview(self, session_id, line_numbers, voice_mode, preset, timing, max_speed, parallel, *, fresh: bool,
                 tts_engine=pipeline.DEFAULT_TTS_ENGINE, denoise_references=False, speech_takes=0):
        # Remove the previous player's audio immediately, including on failure.
        yield None, "Generating a fresh translated preview…" if fresh else "Preparing a saved translated take…"
        try:
            session = sessions.load(self._runtime(), session_id)
            indices = segment_tools.parse_line_numbers(line_numbers, len(session.segments))
            if not indices:
                raise H3Error("Click a line in the table, or enter its number, to preview it.")
            request = self._dub_request(session_id, voice_mode, preset, timing, max_speed, parallel,
                                   regenerate=",".join(str(index + 1) for index in indices) if fresh else "",
                                   tts_engine=tts_engine, denoise_references=denoise_references, speech_takes=speech_takes)
            selected = indices if fresh else indices[:1]
            for index in selected:
                for update in self._gpu(lambda **kw: pipeline.preview_line(request, index, **kw)):
                    if isinstance(update, pipeline.LinePreview):
                        # Keep the first selected line in the player while regenerating the others.
                        # Gradio peak-normalizes float arrays, undoing the speaker's volume setting.
                        audio = encode_wav(update.samples, update.rate) if index == selected[0] else gr.skip()
                        yield audio, update.message
                    else:
                        yield gr.skip(), update
            if len(selected) > 1:
                yield gr.skip(), f"Generated fresh takes for {len(selected)} lines. Preview plays line {selected[0] + 1}."
        except Exception as exc:
            yield None, self._failed(exc)

    def listen_original(self, session_id, line_numbers):
        """Outputs: original audio player, line status. Reads the first selected line without a GPU job."""
        try:
            runtime = self._runtime()
            session = sessions.load(runtime, session_id)
            indices = segment_tools.parse_line_numbers(line_numbers, len(session.segments))
            if not indices:
                raise H3Error("Select a line to listen to its original audio.")
            clip = pipeline.original_line(session_id, indices[0], runtime=runtime)
            return gr.update(value=encode_wav(clip.samples, clip.rate), label=clip.message), clip.message
        except Exception as exc:
            return gr.skip(), self._failed(exc)

    def preview_line(self, session_id, line_numbers, voice_mode, preset, timing, max_speed, parallel,
                     tts_engine=pipeline.DEFAULT_TTS_ENGINE, denoise_references=False, speech_takes=0):
        """Preview the selected line's fitted audio from its saved take; only a line without one is voiced."""
        yield from self._preview(session_id, line_numbers, voice_mode, preset, timing, max_speed, parallel,
                                 fresh=False, tts_engine=tts_engine, denoise_references=denoise_references, speech_takes=speech_takes)

    def preview_new_take(self, session_id, line_numbers, voice_mode, preset, timing, max_speed, parallel,
                         tts_engine=pipeline.DEFAULT_TTS_ENGINE, denoise_references=False, speech_takes=0):
        """Generate fresh takes of every listed line and preview the first; the dub uses the saved takes."""
        yield from self._preview(session_id, line_numbers, voice_mode, preset, timing, max_speed, parallel,
                                 fresh=True, tts_engine=tts_engine, denoise_references=denoise_references, speech_takes=speech_takes)

    def generate_dub(self, session_id, voice_mode, preset, timing, max_speed, parallel, speech_volume, background_volume,
                     keep_original, regenerate, word_timing=True, tts_engine=pipeline.DEFAULT_TTS_ENGINE, fallback_failed_takes=False,
                     fill_empty_with_original=False, denoise_references=False, speech_takes=0):
        """Outputs: player, files, status, and a frozen export source for this result."""
        yield (gr.update(value="", visible=False), gr.update(value=None, visible=False), None, None,
               "Generating dub…", None,
               gr.update(interactive=False), None, "")
        try:
            request = self._dub_request(session_id, voice_mode, preset, timing, max_speed, parallel, speech_volume,
                                   background_volume, keep_original, regenerate, word_timing, tts_engine=tts_engine,
                                   fallback_failed_takes=fallback_failed_takes,
                                   fill_empty_with_original=fill_empty_with_original,
                                   denoise_references=denoise_references, speech_takes=speech_takes)
            for update in self._gpu(lambda **kw: pipeline.dub(request, **kw)):
                if isinstance(update, pipeline.Dub):
                    video = str(update.video) if update.video else None
                    shown = panel_update(dub_html(update.player, scope="dub"))
                    export = ({"video": video, "subtitles": str(update.subtitles[0])}
                              if video and update.subtitles and not update.subtitles[0].name.endswith(".original.srt")
                              else None)
                    yield (shown, gr.update(value=video, visible=video is not None), str(update.audio),
                           [str(path) for path in update.subtitles], update.message, export,
                           gr.update(interactive=export is not None), None, "")
                else:
                    yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), update, *([gr.skip()] * 4)
        except Exception as exc:
            message = self._failed(exc)
            failure = ('<div class="h3-dub-take-warning" role="alert"><strong>Dub generation failed.</strong> '
                       + escape(str(exc)) + '</div>')
            yield gr.update(value=failure, visible=True), gr.skip(), gr.skip(), gr.skip(), message, *([gr.skip()] * 4)

    def align_words(self, session_id):
        """Refresh the latest dub's player after generating or repairing word alignment."""
        try:
            for update in self._gpu(lambda **kw: pipeline.align_dub_words(session_id, **kw), capability="dub_tools"):
                if isinstance(update, pipeline.WordAlignment):
                    yield panel_update(dub_html(update.player, scope="dub")), update.message
                else:
                    yield gr.skip(), update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def remix_gaps(self, session_id, fill_empty_with_original):
        """Toggle filling empty gaps with original vocals on CPU (works in both Studio and Workshop)."""
        try:
            for update in pipeline.remix_dub_gaps(session_id, bool(fill_empty_with_original), runtime=self._runtime()):
                if isinstance(update, pipeline.Dub):
                    yield panel_update(dub_html(update.player, scope="dub")), update.message
                else:
                    yield gr.skip(), update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def remix_mix(self, session_id, speech_volume=None, background_volume=None, fill_empty_with_original=None):
        """Adjust dub voice/background volume and/or empty gap filling on CPU without regenerating voices."""
        try:
            for update in pipeline.remix_dub_mix(
                session_id,
                speech_volume=speech_volume,
                background_volume=background_volume,
                fill_empty_with_original=fill_empty_with_original,
                runtime=self._runtime(),
            ):
                if isinstance(update, pipeline.Dub):
                    yield panel_update(dub_html(update.player, scope="dub")), update.message
                else:
                    yield gr.skip(), update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def _lip_sync_dub(self, session_id, expected_video=None):
        """Return (session, dub_video) for lip-sync operations, validating the video hasn't changed."""
        session = self._session(session_id)
        output = session.data.get("last_output") if session else None
        result = load_result(output) if output else None
        dub = result.video if result else None
        if dub is None or not dub.is_file():
            raise H3Error("Generate a video dub first.")
        if expected_video is not None and str(dub) != expected_video:
            raise H3Error("The dub changed. Open Lip Sync again to review the current video.")
        return session, dub

    @staticmethod
    def _lip_sync_render_options(
        *,
        engine=None,
        strength=None,
        feather=None,
        bbox_shift=None,
        inference_steps=None,
        guidance_scale=None,
        tbdub_mode=None,
        min_face_size=None,
        max_face_size=None,
        refinement: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = validate_lip_sync_options(
            bbox_shift=bbox_shift,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            tbdub_mode=tbdub_mode,
        )
        if engine is not None:
            extra["engine"] = validate_lip_sync_engine(engine)
        if strength is not None:
            extra["strength"] = max(0.2, min(1.0, float(strength)))
        if feather is not None:
            extra["feather"] = max(0, min(32, int(feather)))
        if min_face_size is not None:
            extra["min_face_size"] = min_face_size
        if max_face_size is not None:
            extra["max_face_size"] = max_face_size
        if refinement is not None:
            extra["refinement"] = refinement
        return extra

    def detect_lip_sync(self, session_id, force_rescan=False, expected_video=None, *, gemini_api_key=None):
        """Stage 1 only: detect shot cuts, track faces, and align speakers without rendering H3."""
        try:
            if not self.services.gpu or self.services.generation_services is None:
                raise H3Error("Face and speaker detection runs in Studio.")
            session, dub = self._lip_sync_dub(session_id, expected_video)
            services = self.services.generation_services() if self.services.generation_services is not None else None
            for update in detect_lip_sync_plan(
                dub=dub,
                services=services,
                visual_speakers=(session.data.get("transcript") or {}).get("visual_speakers"),
                source_video=session.path("source") if session.data.get("video") else None,
                gemini_api_key=gemini_api_key, force_rescan=bool(force_rescan),
            ):
                if isinstance(update, dict):
                    yield None, (
                        f"Detected {len(update.get('shots') or ())} shot(s) "
                        f"({update.get('windows_count', 0)} lip-sync window(s), backend: {update.get('backend', 'none')})."
                    )
                else:
                    yield None, update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def lip_sync_video(self, session_id, manual_overrides=None, strength=None, feather=None,
                       expected_video=None, reviewed_revision=None, *,
                       min_face_size=None, max_face_size=None, gemini_api_key=None,
                       engine=None, bbox_shift=None, inference_steps=None, guidance_scale=None,
                       tbdub_mode=None, refinement: dict[str, Any] | None = None):
        """Run automatic one-click lip sync on the session's latest completed video dub."""
        try:
            if self.services.generation_services is None:
                raise H3Error("Lip sync runs in Studio.")
            session, dub = self._lip_sync_dub(session_id, expected_video)
            reviewed_plan = None
            if reviewed_revision is not None:
                reviewed_plan = load_lip_sync_plan(dub)
                if reviewed_plan is None or reviewed_plan["revision"] != reviewed_revision:
                    raise H3Error("The lip-sync plan changed. Review the updated face assignments.")
            extra = self._lip_sync_render_options(
                engine=engine, strength=strength, feather=feather,
                bbox_shift=bbox_shift, inference_steps=inference_steps, guidance_scale=guidance_scale,
                tbdub_mode=tbdub_mode, min_face_size=min_face_size, max_face_size=max_face_size,
                refinement=refinement,
            )
            if isinstance(manual_overrides, list):
                manual_overrides = {(shot, speaker): track_id for shot, speaker, track_id in manual_overrides}
            for update in render_dub_lip_sync(
                dub=dub,
                services=self.services.generation_services(),
                manual_overrides=manual_overrides,
                visual_speakers=(session.data.get("transcript") or {}).get("visual_speakers"),
                source_video=session.path("source") if session.data.get("video") else None,
                gemini_api_key=gemini_api_key, reviewed_plan=reviewed_plan,
                runtime=self._runtime(), free_gpu=self.services.free_gpu, hf_token=self._hf_token(),
                **extra,
            ):
                if isinstance(update, Path):
                    failed_count = 0
                    report_path = player_folder(dub) / REPORT_FILE
                    if report_path.is_file():
                        try:
                            failed_count = len(json.loads(report_path.read_text(encoding="utf-8")).get("failed_windows") or ())
                        except (OSError, ValueError):
                            failed_count = 0
                    if failed_count:
                        yield str(update), (
                            f"Lip-synced video ready ({failed_count} window(s) failed and kept original — "
                            "see Lip Sync workspace for details)."
                        )
                    else:
                        yield str(update), "Lip-synced video ready."
                else:
                    yield None, update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def lip_sync_shots(
        self,
        session_id,
        shot_keys,
        strength=None,
        feather=None,
        expected_video=None,
        reviewed_revision=None,
        *,
        fresh=True,
        engine=None,
        bbox_shift=None,
        inference_steps=None,
        guidance_scale=None,
        tbdub_mode=None,
        refinement: dict[str, Any] | None = None,
    ):
        """Render lip-sync takes for only the selected shot(s) without full video assembly."""
        try:
            if self.services.generation_services is None:
                raise H3Error("Lip sync runs in Studio.")
            _, dub = self._lip_sync_dub(session_id, expected_video)
            reviewed_plan = load_lip_sync_plan(dub)
            if reviewed_plan is None or (reviewed_revision is not None and reviewed_plan["revision"] != reviewed_revision):
                raise H3Error("The lip-sync plan changed. Review the updated face assignments.")
            extra = self._lip_sync_render_options(
                engine=engine, strength=strength, feather=feather,
                bbox_shift=bbox_shift, inference_steps=inference_steps, guidance_scale=guidance_scale,
                tbdub_mode=tbdub_mode, refinement=refinement,
            )
            for update in render_lip_sync_shots(
                dub=dub,
                shot_keys=shot_keys,
                services=self.services.generation_services(),
                reviewed_plan=reviewed_plan,
                fresh=bool(fresh),
                runtime=self._runtime(),
                free_gpu=self.services.free_gpu,
                hf_token=self._hf_token(),
                **extra,
            ):
                if isinstance(update, dict):
                    if "shot_key" in update:
                        yield update, None
                        continue
                    rendered = update.get("rendered_shots") or ()
                    failed = update.get("failed_windows") or ()
                    if failed:
                        yield None, (
                            f"Rendered {len(rendered)} shot take(s) ({len(failed)} failed). "
                            "Preview takes before assembling the full video."
                        )
                    else:
                        yield None, (
                            f"Rendered {len(rendered)} shot take(s). "
                            "Preview takes before assembling the full video."
                        )
                else:
                    yield None, update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def lip_sync_assemble(self, session_id, expected_video=None):
        """Assemble or patch the full lip-synced MP4 from each shot's active take (no GPU render)."""
        try:
            _, dub = self._lip_sync_dub(session_id, expected_video)
            for update in assemble_lip_sync_from_takes(dub=dub):
                if isinstance(update, Path):
                    yield str(update), "Lip-synced video assembled from active shot takes."
                else:
                    yield None, update
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    # -- Share ---------------------------------------------------------------

    def _shared_output(self, session_id):
        """The session's finished dub and its title, or None before there is one."""
        session = self._session(session_id)
        output = session.data.get("last_output") if session else None
        return (Path(output), str(session.data.get("name") or "")) if output else None

    def _share_view(self, output, request, status=""):
        """Outputs: link, create button, stop button, status."""
        token = shares.find(self._runtime(), output) if output else None
        return (gr.update(value=_origin(request) + share_path(token) if token else "", visible=token is not None),
                gr.update(interactive=output is not None, visible=token is None), gr.update(visible=token is not None),
                status)

    def share_state(self, session_id, request: gr.Request = None):
        """The opened session's link, if its dub has one."""
        found = self._shared_output(session_id)
        return self._share_view(found[0] if found else None, request)

    def create_share(self, session_id, request: gr.Request = None):
        found = self._shared_output(session_id)
        try:
            if found is None:
                raise H3Error("Generate the dub in Studio first.")
            shares.create(self._runtime(), *found)
        except (H3Error, OSError) as exc:
            return self._share_view(found[0] if found else None, request, f"**Not shared:** {exc}")
        return self._share_view(found[0], request, "Link ready. It lasts until you stop sharing or delete this dub.")

    def stop_share(self, session_id, request: gr.Request = None):
        found = self._shared_output(session_id)
        if found is not None:
            shares.revoke(self._runtime(), found[0])
        return self._share_view(found[0] if found else None, request, "Sharing stopped; the link no longer works.")

    def export_subtitles(self, source):
        """Export the completed dub without regenerating voices or replacing the player."""
        try:
            if not source:
                raise H3Error("Generate a video dub first.")
            mode = source.get("mode") or "translation"
            yield None, f"Exporting video with burned-in {pipeline.SUBTITLE_MODES.get(mode, mode)} subtitles…"
            extra = {"subtitle_options": source["subtitle_options"]} if source.get("subtitle_options") is not None else {}
            path = pipeline.export_subtitled_video(
                source["video"],
                source["subtitles"],
                runtime=self._runtime(),
                mode=mode,
                lip_sync=source.get("lip_sync", False),
                **extra,
            )
            yield str(path), "Export saved to Media."
        except Exception as exc:
            yield gr.skip(), self._failed(exc)

    def _cookie_store(self):
        return video_download.CookieStore(video_download.cookies_dir(self._runtime()))

    def cookie_sites(self) -> str:
        sites = self._cookie_store().sites()
        if not sites:
            return "No saved cookies. Public videos need none."
        return "Saved cookies: " + ", ".join(f"**{site}** ({count})" for site, count in sites.items())

    def cookie_site_choices(self):
        return gr.update(choices=list(self._cookie_store().sites()), value=None)

    def import_curl_cookies(self, curl_text, domain):
        """Outputs: status, saved sites, cURL box (cleared on success)."""
        try:
            site, count = video_download.import_curl(self._cookie_store(), curl_text, domain)
        except H3Error as exc:
            return f"**Not saved:** {exc}", gr.skip(), gr.skip()
        return f"Saved {count} cookie(s) for {site}.", self.cookie_sites(), ""

    def import_cookie_file(self, path, domain):
        """Outputs: status, saved sites."""
        try:
            if not path:
                raise H3Error("Choose a cookies.txt file.")
            site, count = video_download.import_cookie_file(self._cookie_store(), path, domain)
        except (H3Error, OSError) as exc:
            return f"**Not saved:** {exc}", gr.skip()
        return f"Saved {count} cookie(s) for {site}.", self.cookie_sites()

    def delete_cookies(self, domain):
        """Outputs: status, saved sites."""
        try:
            deleted = self._cookie_store().delete(domain) if domain else False
        except H3Error as exc:
            return f"**Not deleted:** {exc}", gr.skip()
        return (f"Deleted the cookies for {domain}." if deleted else "Choose a saved site."), self.cookie_sites()

    def video_info(self, url):
        try:
            return video_download.video_info(url, self._runtime())
        except H3Error as exc:
            return f"**Error:** {exc}"

    def _session_key(self, request) -> str:
        return str(getattr(request, "session_hash", None) or "")

    def stop_downloads(self, request: gr.Request = None) -> str:
        """Interrupt this browser session's downloads at their next progress update."""
        with _DOWNLOAD_LOCK:
            running = list(_DOWNLOAD_STOPS.get(self._session_key(request), ()))
        for stop in running:
            stop.set()
        return "Interrupting the download…" if running else "No download is running."

    def download_video(self, url, quality, request: gr.Request = None):
        """Outputs: status, downloaded path (empty until the file is published).

        Downloads hold no GPU, so they run outside the job queue; ``stop_downloads``
        stops yt-dlp at its next progress update and the staged file is discarded.
        """
        from h3_app.dubbing.pipeline import blocking

        key, stop = self._session_key(request), threading.Event()
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_STOPS.setdefault(key, set()).add(stop)
        try:
            work = blocking("Starting the download", lambda report: video_download.download_video(
                url, quality, self._runtime(), report=report, stopped=stop.is_set))
            while True:
                try:
                    yield next(work), ""
                except StopIteration as done:
                    path = done.value
                    break
            yield f"Downloaded **{path.name}** to Media.", str(path)
        except H3Error as exc:
            yield f"**Error:** {exc}", ""
        finally:
            stop.set()
            with _DOWNLOAD_LOCK:
                flags = _DOWNLOAD_STOPS.get(key, set())
                flags.discard(stop)
                if not flags:
                    _DOWNLOAD_STOPS.pop(key, None)
