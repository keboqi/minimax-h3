"""Compare generated takes before publishing a single result per cast slot."""
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from .page_adapter import CastProgress
from .page_common import SKIP


def take_count(data, kind):
    return max(1, min(3, int(data.get(f"{kind}_takes") or 1)))


def select_take(paths, *, description, preview=None, language="", music=False, duration=None):
    from h3_app.audio import decision_qc

    if preview is not None:
        winner, verdict = decision_qc.pick_best_voice_candidate(
            paths, description=description, preview_text=preview, language=language, score_single=True)
    else:
        winner, verdict = decision_qc.pick_best_sfx_take(
            paths, prompt=description, music=music, score_single=True, duration_seconds=duration,
            role_note="Instrumental underscore. Favor a seamless loop that supports dialogue." if music else "")
    index = paths.index(winner)
    scores = [{} for _ in paths]
    if not verdict:
        return index, scores, "Google Decision unavailable. Used the first usable take."
    # Decision returns a ranked list. Map back to generation order, including ties.
    field = "candidate_index" if preview is not None else "variation"
    for row in verdict.get("all", []):
        scores[row[field] - 1] = {"score": row["score"], "breakdown": row.get("breakdown")}
    scores[index]["score"] = verdict["winner"]["score"]
    return index, scores, f"Google Decision picked take {index + 1} of {len(paths)} ({scores[index]['score']}/100)."


def take_records(paths, scores, index, *, transcripts=None, **metadata):
    batch = uuid4().hex
    return tuple({
        "id": uuid4().hex, "batch": batch, "number": i + 1, "score": scores[i].get("score"), "breakdown": scores[i].get("breakdown"),
        "auto": i == index, "audio": str(path), **metadata,
        **({"transcript": transcripts[i]} if transcripts is not None else {}),
    } for i, path in enumerate(paths))


def cast_winner(takes, data):
    kind, slot = takes[0].kind, takes[0].slot
    prefix = f"{kind}_{slot}"
    paths = [take.audio for take in takes]
    index, scores, note = select_take(
        paths, description=data.get(f"{prefix}_description") or "",
        preview=(data.get(f"{prefix}_preview_text") or "") if kind == "voice" else None,
        language=data.get(f"{prefix}_language") or "Auto",
        duration=(data.get(f"{prefix}_duration") or 5) if kind == "sound" else None)
    transcripts = None
    if kind == "voice":
        transcripts = [str(t.transcript or "") if t.transcript is not SKIP else "" for t in takes]
    records = take_records(paths, scores, index, transcripts=transcripts)
    return replace(takes[index], takes=records), note


def public_takes(data, prefix, active):
    current = data.get(f"{prefix}_take_id")
    return [{**{key: row[key] for key in ("id", "batch", "number", "score", "auto")},
             "breakdown": row.get("breakdown"),
             "active": row["id"] == current and bool(active) and row["audio"] == active}
            for row in data.get(f"{prefix}_auditions", [])]


def find_take(data, prefix, take_id, clips):
    for row in data.get(f"{prefix}_auditions", []):
        if row.get("id") == take_id and take_id:
            filename = row.get("audio")
            if filename and Path(filename).name == filename and (clips / filename).is_file():
                return row
            raise H3Error("This take's audio is missing.")
    raise H3Error("This take is no longer available for this slot.")


def audition(generate, counts, data, run):
    total = max(counts.values())
    if total == 1:
        yield from generate(1)
        return

    candidates = {}
    failures = {}
    with TemporaryDirectory(prefix="soundstage-takes-") as folder:
        for number in range(1, total + 1):
            # Gradio repeats earlier audio in later frames, often without its transcript.
            if run.stop_requested:
                raise JobCancelled("Interrupted before generation.")
            seen = set()
            for frame in generate(number):
                for item in frame.slots:
                    key = item.kind, item.slot
                    if number > counts[item.kind]:
                        continue
                    if item.status is not SKIP and item.status:
                        if "failed" in str(item.status).lower():
                            failures[key] = replace(item, audio=SKIP)
                        # Delay recording a failure until all attempts for this slot have failed.
                        run.slots[f"{item.kind}:{item.slot}"] = (
                            str(item.status) if str(item.status).startswith("Skipped")
                            else f"Take {number}/{counts[item.kind]} · {item.status}")
                    if key in seen or not isinstance(item.audio, str) or not item.audio:
                        continue
                    seen.add(key)
                    source = Path(item.audio)
                    if not source.is_file():
                        failures[key] = replace(item, audio=SKIP, status="Generation failed: missing audio.")
                        continue
                    dest = Path(folder) / f"{item.kind}_{item.slot}_{number}{source.suffix}"
                    copyfile(source, dest)
                    candidates.setdefault(key, []).append(replace(item, audio=str(dest)))
                yield CastProgress((), f"Take {number}/{total} · {frame.status or 'Generating…'}")

        summary = ""
        for i, ((kind, slot), takes) in enumerate(candidates.items(), 1):
            if run.stop_requested:
                raise JobCancelled("Interrupted before scoring.")
            yield CastProgress((), f"Google Decision · Scoring takes for {i}/{len(candidates)}…")
            winner, note = cast_winner(takes, data)
            if run.stop_requested:
                raise JobCancelled("Interrupted before saving.")
            summary = f"{kind.title()} generated. {note}".strip()
            yield CastProgress((replace(winner, status=summary),))
        errors = tuple(item for key, item in failures.items() if key not in candidates)
        if len(candidates) != 1:
            summary = f"Generated {len(candidates)} clips."
        if errors:
            summary += f" {len(errors)} failed."
        yield CastProgress(errors, summary)
