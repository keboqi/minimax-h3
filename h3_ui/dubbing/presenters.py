"""What the Dubbing page shows: pure functions from sessions and settings.

The line board, speaker cards and earlier sessions render in the browser from the
values built here. Gradio consumes escaped text and the standalone page consumes plain text. The step
plan, source card and dub readiness are plain HTML.
"""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path
import re
import time

from h3_app.dubbing import pipeline, review_checks, session as sessions
from h3_app.dubbing.segments import DEFAULT_SPEAKER
from h3_app.formatting import plural

# Speakers take name colors in order of first line; the ninth reuses the first.
TONES = 8
SEPARATION = "separate"
TRANSCRIPTION = "transcribe"
TRANSLATION = "translate"


def clock(seconds: float) -> str:
    """``73.25`` → ``1:13.3``; an hour or more → ``1:02:03.0``."""
    tenths = max(0, int(round(float(seconds) * 10)))
    hours, rest = divmod(tenths, 36000)
    minutes, rest = divmod(rest, 600)
    text = f"{minutes:02d}:{rest / 10:04.1f}" if hours else f"{minutes}:{rest / 10:04.1f}"
    return f"{hours}:{text}" if hours else text


def speaker_label(speaker: str) -> str:
    found = re.fullmatch(r"speaker(\d+)", str(speaker or ""))
    return f"Speaker {found.group(1)}" if found else str(speaker or DEFAULT_SPEAKER)


# ---------------------------------------------------------------------------
# Review lines
# ---------------------------------------------------------------------------


def translation_flags(session: sessions.Session) -> list[int]:
    """Lines whose translation needs a look: it reads like an explanation, or a translation check flagged it."""
    return sorted(set(pipeline.translation_issues(session.segments)) | set(review_checks.translation_checks(session)))


def summary_html(session: sessions.Session, long: set[int] | None = None) -> str:
    """One line on the session's lines: how many, who speaks, what is ready and what needs a look."""
    lines = session.segments
    if not lines:
        return "No lines yet."
    long = set(pipeline.long_lines(lines)) if long is None else long
    ready = sum(bool(s["translation"]) and s.get("dub", True) for s in lines)
    untranslated = sum(not s["translation"] for s in lines)
    target = escape(session.data.get("target_language") or "the target language")
    parts = [plural(len(lines), "line"), plural(len({s["speaker"] for s in lines}), "speaker"),
             f"<strong>{ready} ready</strong> to dub into {target}"]
    if untranslated:
        parts.append(f"{untranslated} untranslated")
    issues = translation_flags(session)
    if issues:
        parts.append(f"{plural(len(issues), 'translation')} {'needs' if len(issues) == 1 else 'need'} review")
    failed = pipeline.take_problems(session)
    if failed:
        parts.append(f"{len(failed)} with a failed take")
    rushed = pipeline.timing_problems(session)
    if rushed:
        parts.append(f"{len(rushed)} too long in the last dub")
    if long:
        parts.append(f"{len(long)} may be too long to say in time")
    return " · ".join(parts)


def _line_voice_payload(line: dict) -> tuple[dict | None, str]:
    voice = line.get("voice")
    if not isinstance(voice, dict):
        return None, ""
    kind = voice.get("kind")
    if kind == "library":
        label = str(voice.get("label") or "").strip()
        if not label and voice.get("key"):
            from h3_app.audio.speakers import split_key

            group, name = split_key(voice["key"])
            label = f"{group} / {name}" if group != "Global" else str(name)
        return dict(voice), label or str(voice.get("key") or "")
    if kind == "upload":
        label = str(voice.get("name") or "").strip() or str(voice.get("file") or "").rsplit("/", 1)[-1]
        return dict(voice), label
    return None, ""


def _latest_placed_map(session: sessions.Session) -> dict[tuple[float, str, str], list[float]]:
    """Map ``(start, speaker, translation)`` -> ``[placed_start, placed_end]`` from the latest dub's alignment."""
    import json
    from h3_app.dubbing.results import player_folder

    last_out = session.data.get("last_output")
    if not last_out:
        return {}
    align_path = player_folder(last_out) / "alignment.json"
    if not align_path.is_file():
        return {}
    try:
        saved = json.loads(align_path.read_text(encoding="utf-8"))
        saved_lines = saved.get("lines") or []
        spoken = saved.get("spoken") or {}
    except (OSError, ValueError, TypeError):
        return {}
    mapping: dict[tuple[float, str, str], list[float]] = {}
    for raw_idx, bounds in spoken.items():
        try:
            idx = int(raw_idx)
            if not (0 <= idx < len(saved_lines)) or not isinstance(bounds, (list, tuple)) or len(bounds) < 2:
                continue
            seg = saved_lines[idx]
            key = (round(float(seg["start"]), 3), str(seg.get("speaker") or ""), str(seg.get("translation") or ""))
            mapping[key] = [round(float(bounds[0]), 3), round(float(bounds[1]), 3)]
        except (KeyError, TypeError, ValueError):
            continue
    return mapping


def _build_board_and_readiness(
    session: sessions.Session,
    previous=None,
    *,
    focus: int | None = None,
    picked: list[int] | None = None,
    keep_focus: bool = False,
    plain_text: bool = False,
) -> tuple[dict, dict]:
    """Compute the line board and readiness summary in a single pass over ``session.segments``."""
    from h3_app.drama3.serving.planner import expected_seconds
    from h3_app.dubbing.text import spoken_estimate_text

    lines = session.segments
    duration = float(session.data.get("duration") or 0.0)
    placed_map = _latest_placed_map(session) if plain_text else {}
    previous = previous if isinstance(previous, dict) and previous.get("session") == session.id else {}
    display = str if plain_text else escape
    counts = Counter(s["speaker"] for s in lines)
    index = {speaker: number for number, speaker in enumerate(counts)}
    from h3_app.dubbing.auditions import histories

    history = histories(session)
    failed = pipeline.take_problems(session)
    rushed = pipeline.timing_problems(session)
    checks = review_checks.translation_checks(session)
    suspect = set(pipeline.translation_issues(lines))
    issues = suspect | set(checks)
    tempo_hi = pipeline.TEMPO_WARNING[1]
    long_list: list[int] = []
    voiced = kept = untranslated = drama3_enhanced = voice_overrides = 0
    items = []
    for number, line in enumerate(lines):
        dub = bool(line.get("dub", True))
        translation = line["translation"]
        entry = history.get(pipeline.take_mark(line), {})
        flags = []
        speed: float | None = None
        slot_avail = round(max(float(line["end"]) - float(line["start"]),
                               pipeline.slot_end(lines, number, duration) - float(line["start"])), 3) if plain_text else 0.0
        if not dub:
            kept += 1
            flags.append("off")
        elif not translation:
            untranslated += 1
            flags.append("empty")
        else:
            voiced += 1
            if line.get("drama3_text"):
                drama3_enhanced += 1
            if line.get("voice"):
                voice_overrides += 1
            if number in issues:
                flags.append("translation")
            if number in failed:
                flags.append("failed")
            if number in rushed:
                flags.append("rushed")
            exp = expected_seconds(spoken_estimate_text(line))
            span = float(line["end"]) - float(line["start"])
            if exp > span * tempo_hi:
                long_list.append(number)
                flags.append("long")
            if plain_text:
                speed = round(exp / max(0.05, span), 3)
        spk = line["speaker"]
        spk_idx = index[spk]
        line_voice, voice_label = _line_voice_payload(line)
        item = {
            "s": line["start"], "e": line["end"], "time": f"{clock(line['start'])} – {clock(line['end'])}",
            "speaker": spk_idx, "label": display(speaker_label(spk)),
            "tone": spk_idx % TONES, "source": display(line["source"]),
            "translation": display(translation), "dub": dub, "flags": flags,
            "auditions": [{**row, "active": row["id"] == entry["active"]} for row in entry.get("rows", ())],
            "drama3_text": display(line.get("drama3_text", "")),
            "voice": line_voice,
            "voice_label": display(voice_label),
            "problem": display(failed.get(number, "")),
            "check": display(checks.get(number, "")),
            "timing": display(rushed.get(number, "")),
        }
        if plain_text:
            placed_bounds = placed_map.get((round(float(line["start"]), 3), str(spk), str(translation))) if dub else None
            item.update(
                speakerId=spk,
                edited=not pipeline.unchanged(line),
                fit_speed=speed,
                slot_s=slot_avail,
                placed=placed_bounds,
                fit=_fit_note(line, speed, suspect=number in suspect),
            )
        items.append(item)
    count = len(items)
    focus = previous.get("focus") if focus is None else focus
    if count:
        focus = min(max(int(focus), 0), count - 1) if isinstance(focus, (int, float)) else 0
    else:
        focus = None
    picked = (previous.get("picked") or []) if picked is None else picked
    picked = sorted({int(number) for number in picked if isinstance(number, (int, float)) and 0 <= number < count})
    speakers = [{"k": number, "id": display(speaker), "label": display(speaker_label(speaker)),
                 "tone": number % TONES, "count": counts[speaker]}
                for number, speaker in enumerate(counts)]
    duration = float(session.data.get("duration") or 0.0)
    board = {"session": session.id, "rev": lines_revision(lines), "lines": items, "speakers": speakers,
             "duration": max([duration] + [line["end"] for line in lines]),
             "focus": focus, "picked": picked, "filter": previous.get("filter") or "all", "keepFocus": keep_focus}
    if not plain_text:
        board["summary"] = summary_html(session, set(long_list))
    readiness = {
        "voiced": voiced,
        "kept": kept,
        "untranslated": untranslated,
        "speakers": len(counts),
        "drama3_enhanced": drama3_enhanced,
        "voice_overrides": voice_overrides,
        "failed": sorted(failed),
        "rushed": sorted(rushed),
        "long": long_list,
        "issues": sorted(issues),
    }
    return board, readiness


def board_and_readiness(session: sessions.Session, *, plain_text: bool = True) -> tuple[dict, dict]:
    """The board and readiness payloads computed together in one pass."""
    return _build_board_and_readiness(session, plain_text=plain_text)


def single_line_item(session: sessions.Session, index: int, *, speaker_order: list[str]) -> dict:
    """Build one plain-text board line item in O(1) without scanning every other line."""
    from h3_app.drama3.serving.planner import expected_seconds
    from h3_app.dubbing import text as dub_text, tools_worker

    line = session.segments[index]
    spk = line["speaker"]
    spk_idx = speaker_order.index(spk)
    dub = bool(line.get("dub", True))
    translation = line["translation"]
    flags: list[str] = []
    speed: float | None = None
    problem = ""
    check = ""
    timing = ""
    suspect = False
    if not dub:
        flags.append("off")
    elif not translation:
        flags.append("empty")
    else:
        suspect = tools_worker.invalid_translation(translation, line["source"])
        check = review_checks.stored_checks(session).get(review_checks.check_mark(line), "")
        mark = dub_text.take_mark(line)
        start_s, _spk_s, tr_s = mark
        fail_marks = dub_text.stored_marks(session, dub_text.TAKE_PROBLEMS)
        problem = fail_marks.get(mark) or fail_marks.get((start_s, "", tr_s)) or ""
        rush_marks = dub_text.stored_marks(session, dub_text.TIMING_PROBLEMS)
        timing = rush_marks.get(mark) or rush_marks.get((start_s, "", tr_s)) or ""
        if suspect or check:
            flags.append("translation")
        if problem:
            flags.append("failed")
        if timing:
            flags.append("rushed")
        exp = expected_seconds(dub_text.spoken_estimate_text(line))
        span = float(line["end"]) - float(line["start"])
        if exp > span * pipeline.TEMPO_WARNING[1]:
            flags.append("long")
        speed = round(exp / max(0.05, span), 3)
    line_voice, voice_label = _line_voice_payload(line)
    duration = float(session.data.get("duration") or 0.0)
    slot_avail = round(max(float(line["end"]) - float(line["start"]),
                           pipeline.slot_end(session.segments, index, duration) - float(line["start"])), 3)
    placed_bounds = _latest_placed_map(session).get(
        (round(float(line["start"]), 3), str(spk), str(translation))
    ) if dub else None
    return {
        "s": line["start"], "e": line["end"], "time": f"{clock(line['start'])} – {clock(line['end'])}",
        "speaker": spk_idx, "label": speaker_label(spk),
        "tone": spk_idx % TONES, "source": line["source"],
        "translation": translation, "dub": dub, "flags": flags,
        "drama3_text": line.get("drama3_text", ""),
        "voice": line_voice,
        "voice_label": voice_label,
        "problem": problem,
        "check": check,
        "timing": timing,
        "speakerId": spk,
        "edited": not pipeline.unchanged(line),
        "fit_speed": speed,
        "slot_s": slot_avail,
        "placed": placed_bounds,
        "fit": _fit_note(line, speed, suspect=suspect),
    }


def board_value(session: sessions.Session, previous=None, *, focus: int | None = None,
                picked: list[int] | None = None, keep_focus: bool = False, plain_text: bool = False) -> dict:
    """The line board, with plain text and fit details for the page or escaped text for Gradio.

    The focus, picks and filter carry over from ``previous`` while it shows the same session.
    With ``keep_focus`` the browser keeps whatever line the viewer has focused since
    ``previous`` was sent, so a save that arrives after a click does not move the focus back.
    """
    board, _readiness = _build_board_and_readiness(
        session, previous, focus=focus, picked=picked, keep_focus=keep_focus, plain_text=plain_text,
    )
    return board


def lines_revision(lines: list[dict]) -> str:
    """What line positions mean: changes when a line is added, removed, moved, re-timed or reworded.

    Actions that name lines by position send the revision they were drawn from, so a save that
    re-sorted the lines meanwhile cannot make them act on a different line.
    """
    import hashlib
    import json

    identity = [[line["start"], line["speaker"], line["source"]] for line in lines]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def empty_board() -> dict:
    return {"session": "", "lines": [], "speakers": [], "duration": 0.0, "summary": "", "focus": None,
            "picked": [], "filter": "all", "keepFocus": False}


def board_focus(board) -> int | None:
    focus = board.get("focus") if isinstance(board, dict) else None
    return int(focus) if isinstance(focus, (int, float)) else None


def board_picks(board) -> list[int]:
    picked = board.get("picked") if isinstance(board, dict) else None
    return sorted({int(number) for number in picked or [] if isinstance(number, (int, float))})


def line_numbers(numbers: list[int]) -> str:
    """Zero-based indices as the one-based ranges the line actions read: ``[2, 4, 5, 6]`` → ``"3, 5-7"``."""
    ranges, numbers = [], sorted(set(numbers))
    for number in numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(low + 1) if low == high else f"{low + 1}-{high + 1}" for low, high in ranges)


def fit_note(line: dict) -> str:
    return _fit_note(line, fit_speed(line), suspect=bool(pipeline.translation_issues([line])))


def fit_speed(line: dict) -> float | None:
    """Estimated playback speed factor needed to fit ``line`` in its slot, or None when not dubbed."""
    from h3_app.drama3.serving.planner import expected_seconds
    from h3_app.dubbing.text import spoken_estimate_text

    if not line.get("translation") or not line.get("dub", True):
        return None
    slot = max(0.05, float(line["end"]) - float(line["start"]))
    return round(expected_seconds(spoken_estimate_text(line)) / slot, 3)


def _fit_note(line: dict, speed: float | None, *, suspect: bool) -> str:
    """How the translation fits its line's time, from Drama 3's estimate of spoken length."""
    if speed is None:
        return ("This line keeps its original voice." if line.get("translation")
                else "No translation yet: translate this line to dub it.")
    slot = max(0.05, line["end"] - line["start"])
    if speed > pipeline.TEMPO_WARNING[1]:
        note = (f"**May sound rushed:** the translation needs about {speed:.1f}× speed to fit {slot:.1f} s. "
                "Shorter wording sounds more natural than more speed.")
    elif speed < pipeline.TEMPO_WARNING[0]:
        note = f"**May sound slow:** the translation fills only about {speed:.0%} of its {slot:.1f} s."
    else:
        note = f"Fits its {slot:.1f} s naturally (about {speed:.1f}× speed)."
    if suspect:
        return ("**Review translation:** this text may contain an explanation instead of only the translation. "
                "Edit it or translate again before dubbing.\n\n" + note)
    return note


def inspector_heading(session: sessions.Session | None, focus: int | None) -> str:
    lines = session.segments if session is not None else []
    if focus is None or not 0 <= focus < len(lines):
        return '<div class="h3-dub-inspector-head"><h3>No line chosen</h3><p>Click a line or the timeline.</p></div>'
    line = lines[focus]
    problem = pipeline.take_problems(session).get(focus)
    warning = (f'<p class="h3-dub-take-warning"><strong>Take failed.</strong> {escape(problem.rstrip("."))}. '
               'Use Preview or New take to retry, then generate the dub again.</p>' if problem else '')
    return (f'<div class="h3-dub-inspector-head"><h3>Line {focus + 1} of {len(lines)}</h3>'
            f'<p>{clock(line["start"])} – {clock(line["end"])} · {line["end"] - line["start"]:.1f} s · '
            f'{escape(speaker_label(line["speaker"]))}</p>{warning}</div>')


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


def source_card(path, *, probe=None) -> str:
    """The picked source: its name, kind, length and size."""
    if not path:
        return ('<div class="h3-dub-source-card empty"><p>No source yet. Upload a video or recording, '
                "pick one from Media, or reopen an earlier session.</p></div>")
    source = Path(path)
    kind = "Video" if pipeline.is_video(source) else "Audio"
    details = [kind]
    try:
        size = source.stat().st_size
        details.append(f"{size / 2**20:.1f} MB" if size < 2**30 else f"{size / 2**30:.2f} GB")
    except OSError:
        pass
    if probe is None:
        from h3_app.media_tools import probe_audio_seconds as probe
    try:
        seconds = probe(source)
    except Exception:
        seconds = None
    if seconds:
        details.insert(1, clock(seconds).rsplit(".", 1)[0])
    return (f'<div class="h3-dub-source-card"><span class="h3-dub-source-kind" aria-hidden="true">{kind}</span>'
            f'<div><strong>{escape(source.name)}</strong><p>{" · ".join(details)}</p></div></div>')


def plan_steps(*, separate: bool, separator_model: str, reuse: bool, transcription: str, translate: bool,
               translator: str, target_language: str, cloud_only: bool = False,
               drama3_tags: bool = True, diarize_speakers: bool = True,
               diarization_backend: str = "nemotron",
               separate_overlaps: bool = False, match_voices: bool = False) -> list[tuple[str, str, str]]:
    """The analysis steps as ``(key, title, detail)``; Workshop leaves the GPU's steps to Studio."""
    from h3_app.dubbing import diarization

    steps = []
    if separate:
        steps.append((SEPARATION, "Separate vocals",
                      f"{separator_model} · in Studio, before the first preview or dub" if cloud_only else
                      separator_model + (" · reused when this file was analyzed before" if reuse else "")))
    detail = {pipeline.PIPELINE_LOCAL: "Qwen3-ASR with word timing, on this server",
              pipeline.PIPELINE_COHERE: "Cohere Transcribe 2.0 + OmniVAD with 10 ms word timing, on this server",
              pipeline.PIPELINE_ZONOS3: "ZONOS3-Small speaker separation + Qwen3 word timing, on this server",
              pipeline.PIPELINE_MOSS: "MOSS, telling speakers apart, on this server",
              pipeline.PIPELINE_NEMOTRON: "Nemotron, with speakers, overlaps and word timing, on this server",
              pipeline.PIPELINE_GEMINI: "Gemini, telling speakers apart",
              pipeline.PIPELINE_GEMINI_TRANSCRIBE: "Gemini Transcribe 1 (cloud), with speakers and word timing",
              pipeline.PIPELINE_MAI: "MAI Transcribe 2.5 on Azure, with speakers and word timing",
              pipeline.PIPELINE_MANUAL: "From the pasted reply"}.get(transcription, transcription)
    if diarize_speakers and transcription in {pipeline.PIPELINE_LOCAL, pipeline.PIPELINE_COHERE}:
        engine_name = diarization.backend_label(diarization_backend)
        extras = [f"{engine_name} speakers & overlaps"]
        if separate_overlaps:
            extras.append("SR-CorrNet overlap separation")
        if match_voices:
            extras.append("WeSpeaker voice identity")
        detail += " · " + " + ".join(extras)
    gemini_transcribe = transcription in {pipeline.PIPELINE_GEMINI, pipeline.PIPELINE_MANUAL}
    if drama3_tags and gemini_transcribe and (
            translate or target_language == pipeline.SAME_LANGUAGE):
        detail += " · Drama 3 audio tags"
    steps.append((TRANSCRIPTION, "Transcribe" + (" and translate" if gemini_transcribe
                                                 and translate else ""), detail))
    if translate and transcription != pipeline.PIPELINE_MANUAL:
        target = target_language or "the chosen language"
        hymt = "Hy-MT2 in Studio" if cloud_only else "Hy-MT2 on this server"
        steps.append((TRANSLATION, f"Translate into {target}",
                      "Gemini fills any line it left" if transcription == pipeline.PIPELINE_GEMINI
                      else (hymt if translator == pipeline.TRANSLATOR_HYMT else "Gemini")))
    return steps


def step_for_status(status: str) -> str | None:
    """Which analysis step a status line belongs to."""
    text = str(status or "").lower()
    if "separat" in text or "vocals" in text:
        return SEPARATION
    if "translat" in text and "transcrib" not in text:
        return TRANSLATION
    if any(word in text for word in ("transcrib", "speakers", "speech", "gemini", "align", "pasted",
                                     "pyannote", "wespeaker", "diariz", "overlap")):
        return TRANSCRIPTION
    return None


def plan_html(steps: list[tuple[str, str, str]], *, active: str | None = None, finished: bool = False) -> str:
    """The analysis steps; while it runs, those before ``active`` are done and ``active`` is current."""
    keys = [key for key, _title, _detail in steps]
    current = keys.index(active) if active in keys else (len(keys) if finished else -1)
    items = []
    for number, (key, title, detail) in enumerate(steps):
        state = "done" if number < current else ("current" if number == current else "")
        mark = {"done": "✓", "current": "•"}.get(state, f"{number + 1:02d}")
        items.append(f'<li class="{state}"><span class="h3-dub-plan-mark" aria-hidden="true">{mark}</span>'
                     f'<span><strong>{escape(title)}</strong><span>{escape(detail)}</span></span></li>')
    return f'<ol class="h3-dub-plan" aria-label="Analysis steps">{"".join(items)}</ol>'


def options_label(*, separate: bool, separator_model: str, reuse: bool, transcription: str, aligner: bool,
                  merge_gap: float) -> str:
    """The More options accordion's title: its settings at a glance."""
    parts = [f"Separate vocals · {separator_model.split(' (')[0]}" if separate else "No vocal separation",
             "reuse earlier results" if reuse else "redo earlier results"]
    if transcription == pipeline.PIPELINE_LOCAL:
        parts += ["word timing" if aligner else "no word timing", f"join pauses < {float(merge_gap):.2f} s"]
    elif transcription == pipeline.PIPELINE_COHERE:
        parts += ["OmniVAD + 10 ms word timing", f"join pauses < {float(merge_gap):.2f} s"]
    return "More options: " + ", ".join(parts)


def recent_value(runtime, limit: int = 30) -> dict:
    """Analyzed sessions to reopen, most recent first."""
    found = []
    for data in sessions.recent(runtime, limit):
        lines = data.get("segments") or []
        when = time.strftime("%b %d, %H:%M", time.localtime(data.get("updated") or data.get("created") or 0))
        target = data.get("target_language") or "untranslated"
        speakers = len({line.get("speaker") for line in lines})
        found.append({"id": data["id"], "name": escape(data.get("name") or "Untitled"),
                      "detail": escape(f"{target} · {plural(len(lines), 'line')} · {plural(speakers, 'speaker')}"),
                      "when": escape(when)})
    return {"sessions": found, "chosen": None}


# ---------------------------------------------------------------------------
# Dub
# ---------------------------------------------------------------------------


def speakers_value(session: sessions.Session, voices: list[tuple[str, str]], *, plain_text: bool = False) -> dict:
    """One card per speaker: its line count, description, voice, volume, and clone reference."""
    settings = pipeline.speaker_settings(session)
    described = session.data.get("speakers") or {}
    display = str if plain_text else escape
    lines = session.segments
    counts = Counter(line["speaker"] for line in lines)
    clean_set = pipeline.clean_lines(lines, pipeline.speaker_activity(session)) if lines else set()
    cards = []
    choices = list(voices)
    voice_ids = {key for _label, key in choices}
    for number, (speaker, count) in enumerate(counts.items()):
        entry = settings.get(speaker, {"voice": pipeline.ORIGINAL_VOICE, "volume": 100.0})
        if entry["voice"] and entry["voice"] not in voice_ids:
            voice_ids.add(entry["voice"])
            choices.append((f"{entry['voice']} (no longer saved)", entry["voice"]))
        detail = plural(count, "line") + (f" · {described[speaker]}" if described.get(speaker) else "")
        label = speaker_label(speaker)
        auto_ref = pipeline.speaker_reference(lines, speaker, clean=clean_set)
        pinned_ref = entry.get("ref_line")
        if not (isinstance(pinned_ref, int) and not isinstance(pinned_ref, bool) and 0 <= pinned_ref < len(lines)):
            pinned_ref = None
        active_ref = pinned_ref if pinned_ref is not None else auto_ref
        ref_label = ""
        if active_ref is not None and 0 <= active_ref < len(lines):
            seg = lines[active_ref]
            snippet = str(seg.get("source") or "").strip()
            if len(snippet) > 36:
                snippet = snippet[:35] + "…"
            ref_label = f"Line {active_ref + 1} ({clock(seg['start'])}–{clock(seg['end'])})" + (f" · {snippet}" if snippet else "")
        upload_meta = entry.get("upload") if isinstance(entry.get("upload"), dict) else None
        cards.append({
            "k": number,
            "speakerId": display(speaker),
            "label": display(label),
            "detail": display(detail),
            "tone": number % TONES,
            "initials": display("".join(part[0] for part in label.split()[:2]).upper() or "S"),
            "voice": display(entry["voice"]),
            "volume": entry["volume"],
            "ref_line": pinned_ref,
            "auto_ref_line": auto_ref,
            "ref_label": display(ref_label),
            "upload": upload_meta,
        })
    return {"speakers": cards, "voices": [[display(label), display(key)] for label, key in choices],
            "changed": None}


def readiness_html(session: sessions.Session | None) -> str:
    """What the next dub will do, and the lines worth a look first."""
    if session is None or not session.segments:
        return '<div class="h3-dub-readiness empty"><p>Analyze a source first.</p></div>'
    lines = session.segments
    voiced = sum(bool(s["translation"]) and s.get("dub", True) for s in lines)
    kept = sum(not s.get("dub", True) for s in lines)
    untranslated = sum(not s["translation"] and s.get("dub", True) for s in lines)
    target = escape(session.data.get("target_language") or "the target language")
    rows = [("Lines to dub", f"{voiced} of {len(lines)}"), ("Keep their original voice", str(kept)),
            ("Untranslated (kept as is)", str(untranslated)),
            ("Speakers", str(len({s["speaker"] for s in lines})))]
    facts = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in rows)
    failed = sorted(pipeline.take_problems(session))
    warning = ""
    issues = pipeline.translation_issues(lines)
    if issues:
        warning += (f'<p class="h3-dub-readiness-warning"><strong>Review translations: '
                    f'{line_numbers(issues)}.</strong> These lines may contain explanations. '
                    'Edit them or translate again before dubbing.</p>')
    if failed:
        numbers = line_numbers(failed)
        warning += (f'<p class="h3-dub-readiness-warning"><strong>{plural(len(failed), "line")} with a failed '
                    f"take</strong><span>{'Lines' if len(failed) > 1 else 'Line'} {numbers}: generation failed "
                    "or its take failed an audio check. Use Preview on "
                    f"{'them' if len(failed) > 1 else 'it'} in Review lines, or enter {numbers} under Fresh "
                    "takes for lines, then dub again; the other lines reuse their takes.</span></p>")
    rushed = sorted(pipeline.timing_problems(session))
    if rushed:
        numbers = line_numbers(rushed)
        warning += (f'<p class="h3-dub-readiness-warning"><strong>{plural(len(rushed), "line")} too long in '
                    f"the last dub</strong><span>{'Lines' if len(rushed) > 1 else 'Line'} {numbers} did not "
                    "fit even after Smart timing used the silence around "
                    f"{'them' if len(rushed) > 1 else 'it'} and sped up to Maximum speed-up. Shorten "
                    f"{'their translations' if len(rushed) > 1 else 'its translation'} in Review lines, or "
                    "raise Maximum speed-up.</span></p>")
    long = pipeline.long_lines(lines)
    if long:
        numbers = ", ".join(str(index + 1) for index in long[:12]) + (", …" if len(long) > 12 else "")
        warning += (f'<p class="h3-dub-readiness-warning"><strong>{plural(len(long), "line")} may sound rushed</strong>'
                   f"<span>{'Lines' if len(long) > 1 else 'Line'} {numbers} "
                   f"{'look' if len(long) > 1 else 'looks'} too long for the time. Shorten "
                   f"{'them' if len(long) > 1 else 'it'} in Review lines, or use Natural pace.</span></p>")
    return (f'<div class="h3-dub-readiness"><p>Dubbing into <strong>{target}</strong>. Unchanged lines reuse '
            f"their saved takes.</p><dl>{facts}</dl>{warning}</div>")
