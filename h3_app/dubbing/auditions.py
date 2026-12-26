"""Per-line dub performances and project-owned choices over the shared WAV store."""
from __future__ import annotations

import re
from uuid import uuid4

from h3_app.audio import decision_qc
from h3_app.drama3.serving import takes
from h3_app.errors import H3Error
from .text import LINE_TAKE_KEYS, _save_marks, stored_marks, take_mark


def histories(session):
    return {take_mark(entry): entry for entry in session.data.get("dub_auditions", ())}


def find(session, index, key, runtime):
    if not 0 <= index < len(session.segments) or not re.fullmatch(r"ss[0-9a-f]{32}", key):
        raise H3Error("Choose a take from the selected line.")
    mark = take_mark(session.segments[index])
    entry = histories(session).get(mark)
    path = takes.takes_root(runtime) / f"{key}.wav"
    if not entry or not any(row["id"] == key for row in entry["rows"]) or not path.is_file():
        raise H3Error("This take is no longer available for this line.")
    return entry, path


def select(session, index, key, runtime):
    entry, _ = find(session, index, key, runtime)
    entry["active"] = key
    marks = stored_marks(session, LINE_TAKE_KEYS)
    marks[take_mark(entry)] = key
    _save_marks(session, LINE_TAKE_KEYS, marks)


def rank(line, candidates, text, store, previous):
    """Score successful performances together and keep the original generation order."""
    valid = [(i, item) for i, item in enumerate(candidates)
             if not item.no_audio and not item.problem and item.samples.size]
    if not valid:
        return candidates[0]
    seg = line.segment
    verdict = decision_qc.evaluate_speech_takes_batch(
        [(item.samples, item.rate) for _, item in valid], text=seg["translation"], direction=text,
        voice_ref=line.reference, score_single=True, target_seconds=float(seg["end"]) - float(seg["start"]))
    scores = {row["take_index"]: row for row in (verdict or {}).get("all", ())}
    winner = verdict["winner_index"] if verdict else 0
    batch = uuid4().hex
    rows = []
    for pos, (index, item) in enumerate(valid):
        key = "ss" + uuid4().hex
        takes.save_take(store, key, item.wav)
        score = scores.get(pos, {})
        rows.append({"id": key, "batch": batch, "number": index + 1, "auto": pos == winner,
                     "score": score.get("score"), "breakdown": score.get("breakdown")})
    active = rows[winner]["id"]
    line.audition = {"start": seg["start"], "speaker": seg["speaker"], "translation": seg["translation"],
                     "base": line.key, "active": active, "rows": rows + previous.get("rows", [])}
    line.key = active
    return valid[winner][1]
