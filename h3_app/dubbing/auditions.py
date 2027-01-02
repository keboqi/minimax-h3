"""Per-line dub performances and project-owned choices over the shared WAV store."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
import contextvars
import re
from uuid import uuid4

from h3_app.audio import decision_qc
from h3_app.drama3.serving import takes
from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.llm import decisions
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


def _score(group, prompts):
    lines, targets = [], []
    for line, valid in group:
        seg = line.segment
        lines.append(([(item.samples, item.rate) for _, item in valid],
                      seg["translation"], prompts[line.index]))
        targets.append((line.reference, float(seg["end"]) - float(seg["start"])))
    return decision_qc.evaluate_speech_lines(lines, dub_targets=targets)


def ranked_batches(batches, lines, count, prompts, store, history):
    """Publish on the caller's thread. None signals that only scoring remains."""
    if not count or not lines:
        yield from batches
        return

    from h3_app.drama3.serving.generate import HEARTBEAT_SECONDS, _request_pool

    remaining = Counter(line.segment["speaker"] for line in lines)
    groups, ready, pending = {}, {}, {}
    sizes = Counter()

    def submit(speaker):
        group = ready.pop(speaker)
        sizes[speaker] = 0
        pending[pool.submit(contextvars.copy_context().run, _score, group, prompts)] = group

    def collect(finished):
        results = []
        for task in finished:
            for (line, valid), verdict in zip(pending.pop(task), task.result(), strict=True):
                check_cancelled()
                previous = history.get(take_mark(line.segment), {})
                try:
                    results.append(_save(line, valid, verdict, store, previous))
                except OSError:
                    # Let the pipeline save just the winner or report a disk error.
                    results.append(valid[verdict["winner_index"] if verdict else 0][1])
        return results

    with _request_pool(min(decisions.media_workers("audio"), len(lines)), "dub-decision") as (pool, _):
        for batch in batches:
            completed = []
            for spoken in batch:
                check_cancelled()
                line, position = spoken.key if count > 1 else (spoken.key, 0)
                candidates = groups.setdefault(line.index, [None] * count)
                candidates[position] = spoken
                if any(item is None for item in candidates):
                    continue
                groups.pop(line.index)
                speaker = line.segment["speaker"]
                remaining[speaker] -= 1
                valid = [(i, item) for i, item in enumerate(candidates)
                         if not item.no_audio and not item.problem and item.samples.size]
                if valid:
                    size = sum(min(len(item.samples), 45 * item.rate) * 2 for _, item in valid)
                    if ready.get(speaker) and sizes[speaker] + size > 6 * 1024 * 1024:
                        submit(speaker)
                    ready.setdefault(speaker, []).append((line, valid))
                    sizes[speaker] += size
                else:
                    completed.append(candidates[0])
                if ready.get(speaker) and (len(ready[speaker]) >= decisions.MEDIA_BATCH_SIZE["audio"] or not remaining[speaker]):
                    submit(speaker)
            completed.extend(collect([task for task in pending if task.done()]))
            yield completed
        for speaker in list(ready):
            submit(speaker)
        while pending:
            check_cancelled()
            yield None
            finished, _ = wait(pending, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
            if finished:
                yield collect(finished)


def _save(line, valid, verdict, store, previous):
    """Keep generation order and the original take numbers even when a candidate failed."""
    seg = line.segment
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
