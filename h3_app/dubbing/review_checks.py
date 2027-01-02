"""Review lines helpers: Gemini Decision translation checks and lines worth combining.

Translation checks ask Gemini Decision two yes/no questions per line in batched requests
(does the translation keep the original's meaning, and does it sound like natural speech).
Lines that fail are marked under the line as checked (its start, speaker and both texts),
so editing the original or the translation clears the mark.

Combine suggestions are fixed rules over times, speakers and punctuation; they only
pick lines for the viewer to review, and nothing is combined until the viewer says so.
"""

from __future__ import annotations

import re
from typing import Any

from h3_app.errors import H3Error
from h3_app.llm import decisions

from . import pipeline, session as sessions

# Session key for lines a translation check flagged, filed like failed takes.
TRANSLATION_CHECKS = "translation_checks"
# A line is flagged below these probabilities of "yes".
MEANING_THRESHOLD = 0.5
NATURAL_THRESHOLD = 0.35
PACING_THRESHOLD = 0.35
# Three questions per line: keep batches compact for free & paid RPM/TPM budgets.
LINES_PER_REQUEST = 80


def check_mark(line: dict) -> tuple[float, str, str, str]:
    """What a translation-check mark is filed under: the line as checked, not its position, so
    adding or deleting other lines keeps it and editing this line's start or either text drops it."""
    return (round(float(line["start"]), 3), str(line.get("speaker") or ""), str(line["source"]),
            str(line["translation"]))


def stored_checks(session: sessions.Session) -> dict[tuple[float, str, str, str], str]:
    marks = {}
    stored = session.data.get(TRANSLATION_CHECKS)
    for entry in stored if isinstance(stored, list) else ():
        try:
            marks[check_mark(entry)] = str(entry["reason"])
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return marks


def _save_checks(latest: sessions.Session, marks: dict[tuple[float, str, str, str], str]) -> None:
    latest.data[TRANSLATION_CHECKS] = [
        {"start": start, "speaker": speaker, "source": source, "translation": translation, "reason": reason}
        for (start, speaker, source, translation), reason in marks.items()]


def translation_checks(session: sessions.Session) -> dict[int, str]:
    """The voiced lines a translation check flagged, with why; editing a line's text clears it."""
    marks = stored_checks(session)
    return {index: marks[check_mark(line)] for index, line in enumerate(session.segments)
            if line["translation"] and line.get("dub", True) and check_mark(line) in marks}


def _questions(index: int, line: dict, target: str, same: bool) -> dict[str, dict[str, Any]]:
    duration = max(0.2, float(line["end"]) - float(line["start"]))
    if same:
        meaning = f"For Line {index + 1}, does the rewrite preserve the original meaning, names, numbers and negation?"
        natural = f"For Line {index + 1}, does the rewrite sound like natural spoken dialogue?"
    else:
        meaning = (
            f"For Line {index + 1}, does the {target} translation keep the original meaning, "
            "names, numbers and negation without adding or dropping key facts?"
        )
        natural = (
            f"For Line {index + 1}, does the translation sound like natural spoken {target} dialogue "
            "rather than stiff literal phrasing?"
        )
    pacing = (
        f"For Line {index + 1} ({duration:.1f}s slot), can the target text be spoken comfortably "
        f"within ~{duration:.1f}s at normal conversational speed?"
    )
    return {
        f"meaning_{index}": decisions.yes_no(
            meaning,
            yes="Accurate meaning, names, numbers, and polarity.",
            no="Mistranslation, flipped negation, dropped info, or wrong entity.",
        ),
        f"natural_{index}": decisions.yes_no(
            natural,
            yes="Idiomatically natural spoken dialogue.",
            no="Awkward, overly literal, or robotic wording.",
        ),
        f"pacing_{index}": decisions.yes_no(
            pacing,
            yes="Fits the slot duration naturally without rushing.",
            no="Noticeably too wordy/long or far too sparse for the slot.",
        ),
    }


def _reason(meaning: float | None, natural: float | None, pacing: float | None = None) -> str:
    problems = []
    if meaning is not None and meaning < MEANING_THRESHOLD:
        problems.append(f"the meaning may differ from the original ({round(meaning * 100)}% likely to match)")
    if natural is not None and natural < NATURAL_THRESHOLD:
        problems.append("it may not sound natural when spoken")
    if pacing is not None and pacing < PACING_THRESHOLD:
        problems.append("its length may rush or lag the original slot")
    return ("Translation check: " + "; ".join(problems) + ".") if problems else ""


def check_translations(session_id: str, indices: list[int] | None, *, runtime,
                       api_key: str = "") -> tuple[sessions.Session, str]:
    """Check the chosen lines (all voiced, translated lines without a choice) with Gemini Decision.

    Returns the session as saved and a status line. Marks replace earlier ones for the
    checked lines only.
    """
    from h3_app.audio.phonemes import strip_notes

    key = decisions.key_or_none(api_key)
    if key is None:
        raise H3Error("Translation checks use Gemini Decision: set GEMINI_API_KEY (or GEMINI_FREE_API_KEY) on the server "
                      "or enter a temporary Gemini API key in Analyze.")
    session = sessions.load(runtime, session_id)
    lines = session.segments
    same = pipeline.same_language(session)
    target = session.data.get("target_language") or "the target language"
    chosen = range(len(lines)) if not indices else sorted({i for i in indices if 0 <= i < len(lines)})
    checked = [i for i in chosen if lines[i]["translation"].strip() and lines[i]["source"].strip()
               and lines[i].get("dub", True) and not (same and pipeline.unchanged(lines[i]))]
    if not checked:
        return session, "No translated lines to check."
    header = (
        f"Lines of a video dub from {session.data.get('source_language') or 'the original language'}"
        f"{'' if same else f' into {target}'}. Review each numbered line below."
    )
    verdicts: dict[int, str] = {}
    answered = set()

    def review_batch(first: int):
        batch = checked[first:first + LINES_PER_REQUEST]
        questions = {}
        transcript_lines = [header]
        for index in batch:
            line = lines[index]
            dur = max(0.2, float(line["end"]) - float(line["start"]))
            src = str(line["source"]).strip()
            tgt = strip_notes(str(line["translation"]).strip())
            transcript_lines.append(
                f"Line {index + 1} ({dur:.1f}s, {line.get('speaker') or 'speaker'}): original={src!r} | target={tgt!r}"
            )
            questions.update(_questions(index, line, target, same))
        return batch, decisions.decide(questions, decisions.text("\n".join(transcript_lines)), key=key, timeout=90)

    starts = list(range(0, len(checked), LINES_PER_REQUEST))
    for batch, answers in decisions.iter_batches(review_batch, starts, key=key):
        for index in batch:
            meaning = decisions.yes_probability(answers.get(f"meaning_{index}"))
            natural = decisions.yes_probability(answers.get(f"natural_{index}"))
            pacing = decisions.yes_probability(answers.get(f"pacing_{index}"))
            if meaning is None and natural is None and pacing is None:
                continue
            answered.add(index)
            verdicts[index] = _reason(meaning, natural, pacing)
    marked = {check_mark(lines[i]): reason for i, reason in verdicts.items() if reason}
    cleared = {check_mark(lines[i]) for i in answered}

    def change(latest: sessions.Session) -> None:
        current = {check_mark(line) for line in latest.segments}
        marks = {mark: reason for mark, reason in stored_checks(latest).items()
                 if mark in current and mark not in cleared}
        marks.update({mark: reason for mark, reason in marked.items() if mark in current})
        _save_checks(latest, marks)

    sessions.modify(session, change)
    session = sessions.load(runtime, session_id)
    flagged = sorted(i + 1 for i, reason in verdicts.items() if reason)
    skipped = len(checked) - len(answered)
    status = (f"Checked {len(answered)} line{'s' if len(answered) != 1 else ''}: "
              + (f"{len(flagged)} to review (line {', '.join(map(str, flagged[:20]))}"
                 f"{', …' if len(flagged) > 20 else ''})." if flagged else "none look wrong."))
    if skipped:
        status += f" {skipped} could not be checked."
    return session, status


# Lines worth combining ---------------------------------------------------------------
# Lines this close together, of one speaker, may be one sentence cut in pieces.
COMBINE_GAP = 0.6
# A combined line stays a comfortable subtitle and dub take.
COMBINE_MAX_SECONDS = 8.0
COMBINE_MAX_CHARS = 120
# A line this short is a fragment even when it ends a sentence ("Yes." "Okay.").
SHORT_SECONDS = 1.2
_SENTENCE_END = re.compile(r"[.!?。！？…]['\"”’」』)）]*\s*$")


# By context, Gemini Decision confirms a neighbouring pair at or above this probability.
CONTEXT_THRESHOLD = 0.6


def _text(line: dict) -> str:
    return (line.get("translation") or line.get("source") or "").strip()


def _near(left: dict, right: dict) -> bool:
    """Close enough in time to be one line, both dubbed or both not, and short enough together."""
    return (right["start"] - left["end"] <= COMBINE_GAP
            and bool(left.get("dub", True)) == bool(right.get("dub", True))
            and right["end"] - left["start"] <= COMBINE_MAX_SECONDS
            and len(_text(left)) + len(_text(right)) + 1 <= COMBINE_MAX_CHARS)


def _reads_as_one(left: dict, right: dict) -> bool:
    """The fixed rule: one speaker, and one sentence split across lines or a fragment next to its neighbour."""
    if left["speaker"] != right["speaker"]:
        return False
    short = (left["end"] - left["start"] < SHORT_SECONDS) or (right["end"] - right["start"] < SHORT_SECONDS)
    return short or not _SENTENCE_END.search(left.get("source") or _text(left))


def _chain(lines: list[dict], joined: set[int]) -> list[list[int]]:
    """Groups from joined neighbour pairs (``i`` joins line i and i + 1), cut where a group would grow too long."""
    groups: list[list[int]] = []
    current: list[int] = []
    for index in range(len(lines)):
        if current and index - 1 in joined:
            start, chars = lines[current[0]]["start"], sum(len(_text(lines[i])) + 1 for i in current)
            if (lines[index]["end"] - start <= COMBINE_MAX_SECONDS
                    and chars + len(_text(lines[index])) <= COMBINE_MAX_CHARS):
                current.append(index)
                continue
        if len(current) > 1:
            groups.append(current)
        current = [index]
    if len(current) > 1:
        groups.append(current)
    return groups


def combine_suggestions(lines: list[dict]) -> list[list[int]]:
    """Runs of neighbouring lines that read as one by fixed rules: one speaker, a short gap, a short result.

    Each run has two or more line numbers (0-based), in order; runs never overlap.
    Lines that are not dubbed stay apart from dubbed ones.
    """
    return _chain(lines, {i for i in range(len(lines) - 1)
                          if _near(lines[i], lines[i + 1]) and _reads_as_one(lines[i], lines[i + 1])})


def _pack_lines_context(lines: list[dict], indices: list[int]) -> str:
    shown_indices: set[int] = set()
    for i in indices:
        for num in range(max(0, i - 1), min(len(lines), i + 3)):
            shown_indices.add(num)
    body = [
        "Transcribed lines of a video, in order, with times. Speaker labels come from automatic separation "
        "and may be missing or wrong."
    ]
    for number in sorted(shown_indices):
        line = lines[number]
        speaker = line.get("speaker") or "unknown"
        body.append(
            f"line {number + 1} ({speaker}, {line['start']:.1f}-{line['end']:.1f}s): {(line.get('source') or '').strip()}"
        )
    return "\n".join(body)


def context_suggestions(lines: list[dict], *, key: str) -> tuple[list[list[int]], int]:
    """Groups confirmed by context: every neighbouring pair close in time, whatever its speaker labels,
    is asked of Gemini Decision in one batch, sharing the transcript input.
    """
    candidates = [i for i in range(len(lines) - 1) if _near(lines[i], lines[i + 1])]
    if not candidates:
        return [], 0
    joined = set()

    def review_batch(first: int):
        batch = candidates[first:first + LINES_PER_REQUEST]
        prompt_context = decisions.text(_pack_lines_context(lines, batch))
        questions = {}
        for i in batch:
            spk1 = lines[i].get("speaker") or "unknown"
            spk2 = lines[i + 1].get("speaker") or "unknown"
            gap = max(0.0, float(lines[i + 1]["start"]) - float(lines[i]["end"]))
            questions[f"join_{i}"] = decisions.yes_no(
                f"Should line {i + 1} ({spk1}, followed by {gap:.2f}s gap) and line {i + 2} ({spk2}) be merged "
                "into one subtitle line? Judge by words and flow in the transcript, not unreliable speaker labels.",
                yes="One continuous sentence or thought split across adjacent subtitles.",
                no="Separate utterances, speaker turns, or distinct sentences.",
            )
        return batch, decisions.decide(questions, prompt_context, key=key, timeout=90)

    starts = list(range(0, len(candidates), LINES_PER_REQUEST))
    for batch, answers in decisions.iter_batches(review_batch, starts, key=key):
        for i in batch:
            probability = decisions.yes_probability(answers.get(f"join_{i}"))
            if probability is not None and probability >= CONTEXT_THRESHOLD:
                joined.add(i)
    return _chain(lines, joined), len(candidates)


def detect_combine(session_id: str, *, runtime, context: bool = True,
                   api_key: str = "") -> tuple[list[list[int]], bool, str]:
    """Lines worth combining: by context with Gemini Decision when asked and a key is set, else by the
    fixed rules. Returns the groups, whether context decided them, and a status line."""
    lines = sessions.load(runtime, session_id).segments
    key = decisions.key_or_none(api_key) if context else None
    note = ""
    if key is not None:
        try:
            groups, asked = context_suggestions(lines, key=key)
            found = sum(len(group) for group in groups)
            return groups, True, (f"Checked {asked} neighbouring pair{'s' if asked != 1 else ''} by context: "
                                  + (f"{found} lines in {len(groups)} group{'s' if len(groups) != 1 else ''}."
                                     if groups else "none read as one line."))
        except H3Error as exc:
            note = f" The context check failed ({exc}), so fixed rules were used."
    elif context:
        note = " No Gemini key, so fixed rules were used (they trust the speaker labels)."
    groups = combine_suggestions(lines)
    found = sum(len(group) for group in groups)
    return groups, False, ((f"Picked {found} lines in {len(groups)} group{'s' if len(groups) != 1 else ''}."
                            if groups else "No lines look like they should be combined.") + note)


def detect_non_speech_lines(lines: list[dict], *, key: str = "", api_key: str = "") -> list[dict[str, Any]]:
    """Identify transcribed lines that are singing/lyrics, hallucinations, or sound effects (skip auto-dub)."""
    resolved_key = decisions.key_or_none(key or api_key) or ""
    if not resolved_key or not lines:
        return []

    def review_batch(first: int):
        flagged: list[dict[str, Any]] = []
        batch = lines[first:first + LINES_PER_REQUEST]
        transcript_lines = ["Classify whether each transcribed segment is actual spoken dialogue vs non-speech (music, lyrics, sound effects, ASR hallucination)."]
        questions: dict[str, dict[str, Any]] = {}
        for offset, line in enumerate(batch):
            idx = first + offset
            txt = str(line.get("source") or "").strip()
            if not txt:
                continue
            start_s = float(line.get("start") or 0)
            end_s = float(line.get("end") or 0)
            transcript_lines.append(
                f"Line {idx + 1} ({start_s:.1f}-{end_s:.1f}s): {txt}"
            )
            questions[f"kind_{idx}"] = decisions.choice(
                f"What is Line {idx + 1}?",
                {
                    "dialogue": "Normal spoken dialogue that should be dubbed.",
                    "singing": "Sung lyrics or musical performance best left undubbed.",
                    "sfx_hallucination": "Sound effect description, caption artifact, or ASR hallucination.",
                },
            )
        if not questions:
            return []
        answers = decisions.decide(questions, decisions.text("\n".join(transcript_lines)), key=resolved_key, timeout=60)

        for qk in questions:
            idx = int(qk.split("_", 1)[1])
            picked, prob, _margin, _conf = decisions.choice_result(answers.get(qk))
            if picked in ("singing", "sfx_hallucination") and prob >= 0.6:
                flagged.append({
                    "index": idx,
                    "kind": picked,
                    "probability": round(prob, 3),
                    "reason": f"Detected {picked.replace('_', '/')} ({round(prob * 100)}%)",
                })
        return flagged

    starts = list(range(0, len(lines), LINES_PER_REQUEST))
    flagged = []
    try:
        for batch in decisions.iter_batches(review_batch, starts, key=resolved_key):
            flagged.extend(batch)
    except decisions.DecisionError:
        pass
    return flagged


def audit_drama3_cues(lines: list[dict], *, key: str = "", api_key: str = "") -> list[dict[str, Any]]:
    """Audit Drama 3 enhanced dubbing lines to ensure added cues fit emotion/meaning and follow rules."""
    resolved_key = decisions.key_or_none(key or api_key) or ""
    if not resolved_key or not lines:
        return []
    targets = [(i, l) for i, l in enumerate(lines) if str(l.get("drama3_text") or "").strip()]
    if not targets:
        return []

    def review_batch(first: int):
        issues: list[dict[str, Any]] = []
        batch = targets[first:first + LINES_PER_REQUEST]
        body = ["Audit Drama 3 performance cues against the plain dubbing translation and source text."]
        questions: dict[str, dict[str, Any]] = {}
        for idx, line in batch:
            src = str(line.get("source") or "").strip()
            plain = str(line.get("translation") or "").strip()
            d3 = str(line.get("drama3_text") or "").strip()
            body.append(f"Line {idx + 1}: src={src!r} | plain={plain!r} | drama3={d3!r}")
            questions[f"cue_ok_{idx}"] = decisions.yes_no(
                f"For Line {idx + 1}, are the Drama 3 performance cues faithful to the emotion/meaning and non-disruptive to spoken words?",
                yes="Fitting delivery cues preserving every spoken word cleanly.",
                no="Contradictory emotion, missing/garbled words, or intrusive cue placement.",
            )
        answers = decisions.decide(questions, decisions.text("\n".join(body)), key=resolved_key, timeout=60)

        for idx, _line in batch:
            p = decisions.yes_probability(answers.get(f"cue_ok_{idx}"))
            if p is not None and p < 0.55:
                issues.append({"index": idx, "probability": round(p, 3), "reason": "Drama 3 cue may not fit line emotion or wording"})
        return issues

    starts = list(range(0, len(targets), LINES_PER_REQUEST))
    issues = []
    try:
        for batch in decisions.iter_batches(review_batch, starts, key=resolved_key):
            issues.extend(batch)
    except decisions.DecisionError:
        pass
    return issues
