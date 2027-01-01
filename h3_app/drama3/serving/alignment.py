"""Cached script alignment on tidied takes, before staging and vocal effects."""

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

from . import audio
from .planner import spoken_text
from .cue_timing import shifted_time

TRAILING_VOICE_CUT_WINDOW_SECONDS = 0.35


def _has_trailing_audible_event(text: str) -> bool:
    """True when ``text`` places an audible non-speech event (e.g. ``[gasps]``, ``[laughs]``) after the last word."""
    import re
    from h3_app.audio.zonos3_script import _AUDIBLE_EVENT_KEYS, _BRACKET_TAG_RE
    from .planner import _outside_markup

    raw = str(text or "")
    spoken = [idx for idx, ch in _outside_markup(raw) if ch.isalnum()]
    if not spoken:
        return True
    tail = raw[spoken[-1] + 1 :]
    for tag in _BRACKET_TAG_RE.findall(tail):
        tokens = re.findall(r"[a-z]+", tag[1:-1].casefold())
        if tokens and ("".join(tokens) in _AUDIBLE_EVENT_KEYS or any(tok in _AUDIBLE_EVENT_KEYS for tok in tokens)):
            return True
    return False


def _voice_gaps(samples, rate):
    """Yield quiet intervals between distinct audible regions, in samples."""
    import numpy as np

    frame = max(1, round(rate * 0.005))
    frames = samples[:len(samples) // frame * frame].reshape(-1, frame)
    if len(frames) < 20:
        return
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    # Allow low background noise, but require a clear dip relative to speech.
    level = np.percentile(rms, 95)
    threshold = min(level * 0.15, max(10 ** (audio.SILENCE_DBFS / 20), np.percentile(rms, 5) * 1.8))
    active = rms > max(0.009, threshold * 2)
    for a, b in audio.frame_runs(rms <= threshold):
        if b - a < 4 or a < 12:
            continue
        # Reject edge padding, isolated clicks, and a sustained vowel decaying into noise.
        if active[max(0, a - 60):a].sum() >= 8 and active[b:b + 60].sum() >= 12:
            yield a * frame, b * frame


def needs_short_clone_alignment(samples, rate, text):
    """Only request extra timing for short clones with a plausible second utterance."""
    from .planner import expected_seconds

    return (rate > 0 and expected_seconds(text) <= 2.5 and not _has_trailing_audible_event(text)
            and next(_voice_gaps(samples, rate), None) is not None)


def trim_aligned_voice(samples, rate, text, last_start, last_end):
    """Keep the complete aligned phrase and fade in the gap before stray speech."""
    import numpy as np

    if (rate <= 0 or not 0 <= last_start <= last_end < len(samples) / rate
            or _has_trailing_audible_event(text)):
        return None
    end = round(last_end * rate)
    # A point timestamp can mark the onset of the last word on very short clips.
    if last_start == last_end:
        end += round(0.06 * rate)
    for start, stop in _voice_gaps(samples, rate):
        if start > end + round(TRAILING_VOICE_CUT_WINDOW_SECONDS * rate):
            break
        start = max(start, end)
        if stop - start < round(0.010 * rate):
            continue
        cut = min(stop, start + round(0.040 * rate))
        trimmed = np.array(samples[:cut], dtype=np.float32, copy=True)
        fade = min(round(audio.EDGE_FADE_SECONDS * rate), cut - start)
        if fade:
            trimmed[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade, dtype=np.float32))
        pad = np.zeros(round(audio.EDGE_PAD_SECONDS * rate), dtype=np.float32)
        return np.concatenate([trimmed, pad])
    return None


def trim_trailing_voice_after_alignment(take, bounds, words, root=None):
    """Trim unaligned trailing speech/random voice after the final aligned word on tidied takes."""
    import numpy as np
    from h3_app.audio.zonos3_script import has_zonos3_pause_tags
    from .renderer import tidied_take_samples

    text = str(getattr(getattr(take, "chunk", None), "text", "") or "")
    flat = [word for line in (words or ()) for word in line]
    if not flat:
        return bounds, words, False
    _, last_start, last_end = flat[-1]
    samples = tidied_take_samples(take)
    rate = int(take.rate)
    trimmed = trim_aligned_voice(samples, rate, text, float(last_start), float(last_end))
    if trimmed is None:
        return bounds, words, False
    lo = round(float(last_end) * rate)
    new_wav = audio.encode_wav(trimmed, rate)
    new_samples, _ = audio.decode_wav(new_wav)
    new_tidied = new_samples if getattr(take, "preserve_waveform", False) else audio.tidy_take(
        new_samples,
        rate,
        shorten_internal_pauses=not has_zonos3_pause_tags(text),
    )
    # Retidying can shift the leading edge or shorten an internal pause. Never
    # reuse timestamps unless the aligned prefix survives PCM quantization.
    # tidy_take reapplies its opening fade even if speech starts at sample zero.
    head = min(round(audio.EDGE_FADE_SECONDS * rate), lo // 2)
    if len(new_tidied) < lo or not np.allclose(new_tidied[head:lo], samples[head:lo], atol=2 / 32768, rtol=0):
        return bounds, words, False
    new_dur = len(new_tidied) / rate
    lines = [spoken_text(line) for line in getattr(take.chunk, "lines", None) or (text,)]
    raw_words = [[{"text": w, "start": min(a, new_dur), "end": min(b, new_dur)} for w, a, b in line] for line in words]
    raw_bounds = [(line[0]["start"], line[-1]["end"]) for line in raw_words]
    try:
        checked = _validate(lines, raw_bounds, raw_words, new_dur)
    except ValueError:
        return bounds, words, False

    take.samples = new_samples
    take.wav = new_wav
    take._tidied_samples = new_tidied
    take._tidied_source_id = id(new_samples)
    if root is not None:
        new_t_wav = audio.encode_wav(new_tidied, rate)
        digest = hashlib.sha256(new_t_wav + json.dumps(lines, ensure_ascii=False).encode()).hexdigest()
        cache = Path(root) / f"{digest}.alignment.json"
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"bounds": raw_bounds, "words": checked}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    new_sample_bounds = [(round(a * rate), min(len(new_tidied), round(b * rate))) for a, b in raw_bounds]
    new_timed = [[(str(w["text"]), float(w["start"]), min(new_dur, float(w["end"]))) for w in line] for line in checked]
    return new_sample_bounds, new_timed, True


def _validate(lines, bounds, words, duration):
    from h3_app.dubbing.tools_worker import ALIGNMENT_TIME_TOLERANCE, aligned_line_words

    if len(bounds) != len(lines) or len(words) != len(lines):
        raise ValueError("Incomplete subtitle alignment")
    previous = 0.0
    for start, end in bounds:
        if not (math.isfinite(start) and math.isfinite(end)
                and previous <= start < duration and start < end <= duration + ALIGNMENT_TIME_TOLERANCE):
            raise ValueError("Subtitle alignment falls outside the take")
        previous = end
    checked = aligned_line_words(lines, [word for line in words for word in line])
    if [len(line) for line in checked] != [len(line) for line in words]:
        raise ValueError("Subtitle words cross a line boundary")
    for (start, end), line in zip(bounds, checked):
        if (not line or line[0]["start"] < start - ALIGNMENT_TIME_TOLERANCE
                or line[-1]["end"] > min(end, duration) + ALIGNMENT_TIME_TOLERANCE):
            raise ValueError("Subtitle words fall outside their line")
        if any(word["start"] >= duration for word in line):
            raise ValueError("Subtitle words fall outside the take")
    return checked


def take_audio_digest(samples, rate, *, tidied=None, text: str = ""):
    if tidied is None:
        from h3_app.audio.zonos3_script import has_zonos3_pause_tags

        prepared = audio.tidy_take(
            samples,
            rate,
            shorten_internal_pauses=not has_zonos3_pause_tags(text),
        )
    else:
        prepared = tidied
    return hashlib.sha256(audio.encode_wav(prepared, rate)).hexdigest()


def saved_alignment(take, chunk):
    """Recover dry take timings from a previous mix, independent of its placement and effects."""
    from .renderer import tidied_take_samples

    try:
        placement = chunk["alignment"]
        lines = [spoken_text(line) for line in take.chunk.lines or (take.chunk.text,)]
        saved = chunk["lines"]
        if (chunk.get("subtitle_timing") != "aligned" or not placement
                or lines != [spoken_text(line["text"]) for line in saved]):
            return None
        samples = tidied_take_samples(take)
        if placement["audio"] != take_audio_digest(take.samples, take.rate, tidied=samples):
            return None
        duration = len(samples) / take.rate
        origin, scale = float(placement["start"]), float(placement["scale"])
        if not math.isfinite(origin) or not math.isfinite(scale) or scale <= 0:
            return None
        holds = sorted((float(at), float(length)) for at, length in placement.get("holds", []))
        if any(not (0 <= at <= duration and 0 <= length < math.inf) for at, length in holds):
            return None

        def dry(timestamp):
            value = (float(timestamp) - origin) / scale
            if not math.isfinite(value) or value < -0.001 / scale:
                raise ValueError("Invalid saved timestamp")
            # Collapse inserted silence in original take order. Mix times are rounded to ms.
            for at, length in holds:
                if value <= at:
                    break
                value = max(at, value - length)
            return max(0.0, value)

        bounds = [(dry(line["start"]), dry(line["end"])) for line in saved]
        words = [[{"text": w["text"], "start": dry(w["start"]), "end": dry(w["end"])}
                  for w in line["words"]] for line in saved]
        checked = _validate(lines, bounds, words, duration)
        return ([(round(a * take.rate), min(len(samples), round(b * take.rate))) for a, b in bounds],
                [[(w["text"], w["start"], min(duration, w["end"])) for w in line] for line in checked])
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None


def _run_aligner(*args, **kwargs):
    """Remixes borrow the GPU only on a cache miss, including worker shutdown."""
    from h3_app.dubbing import tools
    from h3_app.jobs import CURRENT_JOB, JOBS

    job = CURRENT_JOB.get()
    if job is None or job.has_gpu:
        return tools.run(*args, **kwargs)
    with JOBS.maintenance("drama3_words"):
        try:
            return tools.run(*args, **kwargs)
        finally:
            tools.stop()


def align_take(take, root, runtime, *, free_gpu, hf_token=None):
    """(start, end) samples of each script line in the tidied take, and each line's words in seconds."""
    from .renderer import tidied_take_samples

    lines = [spoken_text(line) for line in take.chunk.lines or (take.chunk.text,)]
    samples = tidied_take_samples(take)
    wav = audio.encode_wav(samples, take.rate)
    digest = hashlib.sha256(wav + json.dumps(lines, ensure_ascii=False).encode()).hexdigest()
    cache = Path(root) / f"{digest}.alignment.json"
    duration = len(samples) / take.rate
    try:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        # Alignments cached before word timing hold only the line bounds: align those again.
        bounds, words = cached["bounds"], cached["words"]
        words = _validate(lines, bounds, words, duration)
        try:
            os.utime(cache)
        except OSError:
            pass
    except (OSError, ValueError, TypeError, KeyError):
        with tempfile.TemporaryDirectory(prefix="drama3-align-") as directory:
            source = Path(directory) / "take.wav"
            source.write_bytes(wav)
            reply = _run_aligner("align_lines", {"audio": str(source), "lines": lines}, runtime,
                                 free_gpu=free_gpu, hf_token=hf_token)
        bounds, words = reply["bounds"], reply.get("words") or [[] for _ in lines]
        # Validate before caching: incomplete results must remain retryable.
        words = _validate(lines, bounds, words, duration)
        # Cache identity includes actual audio: regeneration invalidates it even with the same take key.
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"bounds": bounds, "words": words}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    timed = [[(str(word["text"]), float(word["start"]), min(duration, float(word["end"]))) for word in line]
             for line in words]
    return [(round(start * take.rate), min(len(samples), round(end * take.rate))) for start, end in bounds], timed


_default_align_take = align_take


def align_takes(takes, root, runtime, *, free_gpu, hf_token=None, cache_only=False) -> list[tuple[list[tuple[int, int]] | None, list | None, str | None]]:
    """Batch-align multiple tidied takes in a single resident worker call, reusing per-take caches."""
    from h3_app.dubbing.tools_worker import aligned_line_words
    from h3_app.jobs import CURRENT_JOB
    from .renderer import tidied_take_samples

    prepared = []
    results: list[tuple[list[tuple[int, int]] | None, list | None, str | None]] = [(None, None, None)] * len(takes)
    uncached: list[int] = []

    for idx, take in enumerate(takes):
        lines = [spoken_text(line) for line in take.chunk.lines or (take.chunk.text,)]
        samples = tidied_take_samples(take)
        wav = audio.encode_wav(samples, take.rate)
        digest = hashlib.sha256(wav + json.dumps(lines, ensure_ascii=False).encode()).hexdigest()
        cache = Path(root) / f"{digest}.alignment.json"
        duration = len(samples) / take.rate
        prepared.append((take, lines, samples, wav, cache, duration))
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            bounds, words = cached["bounds"], cached["words"]
            words = _validate(lines, bounds, words, duration)
            try:
                os.utime(cache)
            except OSError:
                pass
            timed = [[(str(w["text"]), float(w["start"]), min(duration, float(w["end"]))) for w in line]
                     for line in words]
            sample_bounds = [(round(s * take.rate), min(len(samples), round(e * take.rate))) for s, e in bounds]
            results[idx] = (sample_bounds, timed, None)
        except (OSError, ValueError, TypeError, KeyError):
            uncached.append(idx)

    if not uncached:
        return results
    if cache_only:
        from h3_app.errors import H3Error
        raise H3Error(f"Missing matching word timings for {len(uncached)} take(s). "
                      "Repair word alignment in Studio before remixing in Workshop.")

    job = CURRENT_JOB.get()
    if job is not None:
        job.check()

    if len(uncached) == 1:
        idx = uncached[0]
        try:
            b, w = align_take(takes[idx], root, runtime, free_gpu=free_gpu, hf_token=hf_token)
            results[idx] = (b, w, None)
        except Exception as exc:
            if job is not None:
                job.check()
            results[idx] = (None, None, str(exc))
        return results

    with tempfile.TemporaryDirectory(prefix="drama3-align-batch-") as directory:
        clips = []
        for pos, idx in enumerate(uncached):
            _take, lines, _samples, wav, _cache, duration = prepared[idx]
            source = Path(directory) / f"take_{pos}.wav"
            source.write_bytes(wav)
            clips.append({"audio": str(source), "text": " ".join(lines), "duration": duration})
        reply = _run_aligner("align_words", {"clips": clips}, runtime, free_gpu=free_gpu, hf_token=hf_token)

    reply_words = reply.get("words") or [None] * len(uncached)
    reply_errors = reply.get("errors") or [""] * len(uncached)
    for pos, idx in enumerate(uncached):
        take, lines, samples, _wav, cache, duration = prepared[idx]
        raw_items = reply_words[pos] if pos < len(reply_words) else None
        err = reply_errors[pos] if pos < len(reply_errors) else ""
        if not raw_items:
            results[idx] = (None, None, str(err or "Incomplete subtitle alignment"))
            continue
        try:
            words = aligned_line_words(lines, raw_items)
            bounds = [(line[0]["start"], line[-1]["end"]) for line in words]
            words = _validate(lines, bounds, words, duration)
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"bounds": bounds, "words": words}, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
            timed = [[(str(w["text"]), float(w["start"]), min(duration, float(w["end"]))) for w in line]
                     for line in words]
            sample_bounds = [(round(s * take.rate), min(len(samples), round(e * take.rate))) for s, e in bounds]
            results[idx] = (sample_bounds, timed, None)
        except Exception as exc:
            results[idx] = (None, None, str(exc))
    return results


def repair_result(path, runtime, *, free_gpu, hf_token=None):
    """Repair a result's subtitles using its saved takes and frozen placement, without remixing."""
    from h3_app.errors import H3Error
    from h3_app.jobs import CURRENT_JOB, JobCancelled
    from h3_app.provenance import read_snapshot, write_snapshot
    from h3_app.dubbing.tools_worker import normalized_text
    from . import takes

    path = Path(path)
    snapshot = read_snapshot(path) if path.is_file() else None
    settings = (snapshot or {}).get("settings") or {}
    chunks = settings.get("chunks") or []
    if not chunks:
        raise H3Error("Generate speech first; the result and its settings must still exist.")
    duration = float(settings.get("duration") or 0)
    total = complete = already = 0
    problems = []
    root = takes.takes_root(runtime)

    def has_words(line):
        words = line.get("words") or []
        try:
            text = normalized_text(spoken_text(line["text"]))
            actual = "".join(normalized_text(word["text"]) for word in words)
            previous = float(line["start"]) - .02
            for word in words:
                start, end = float(word["start"]), float(word["end"])
                if not (math.isfinite(start) and math.isfinite(end)
                        and previous <= start <= end <= min(duration, float(line["end"])) + .02):
                    return False
                previous = end
            return bool(actual) and (text == actual or (float(line["end"]) >= duration and text.startswith(actual)))
        except (KeyError, TypeError, ValueError):
            return False

    pending_repair: list[tuple[int, dict, list[dict], dict, SimpleNamespace, int]] = []
    for number, chunk in enumerate(chunks, 1):
        job = CURRENT_JOB.get()
        if job is not None:
            job.check()
        lines = chunk.get("lines") or []
        eligible = [line for line in lines if spoken_text(line.get("text", ""))
                    and float(line.get("start", duration)) < duration]
        total += len(eligible)
        already += sum(has_words(line) for line in eligible)
        if not eligible:
            continue
        if all(has_words(line) for line in eligible):
            complete += len(eligible)
            continue
        try:
            placement = chunk.get("alignment")
            if not placement:
                raise ValueError("Remix once with saved takes to enable repair for this older result")
            saved = takes.load_render_take(root, str(chunk.get("take", "")))
            if saved is None:
                raise ValueError("saved take is missing; generate speech again")
            samples, rate = saved
            if take_audio_digest(samples, rate, text=str(chunk.get("text", ""))) != placement["audio"]:
                raise ValueError("saved take changed since this result; remix first")
            take = SimpleNamespace(samples=samples, rate=rate, chunk=SimpleNamespace(
                lines=tuple(line["text"] for line in lines), text=chunk["text"]))
            pending_repair.append((number, chunk, lines, placement, take, rate))
        except JobCancelled:
            raise
        except Exception as exc:
            problems.append(f"chunk {number}: {exc}")
            complete += sum(has_words(line) for line in eligible)

    if pending_repair:
        use_batch = align_take is _default_align_take and len(pending_repair) > 1
        if use_batch:
            yield (f"Aligning saved speech: {len(pending_repair)} chunk(s) in batch; "
                   "successful timings are reused")
            batch_results = align_takes(
                [item[4] for item in pending_repair],
                root,
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
            )
        else:
            batch_results = None

        for pos, (number, chunk, lines, placement, take, rate) in enumerate(pending_repair):
            job = CURRENT_JOB.get()
            if job is not None:
                job.check()
            eligible = [line for line in lines if spoken_text(line.get("text", ""))
                        and float(line.get("start", duration)) < duration]
            try:
                if batch_results is not None:
                    bounds, words, err = batch_results[pos]
                    if err or bounds is None or words is None:
                        raise ValueError(err or "Incomplete subtitle alignment")
                else:
                    yield f"Aligning saved speech: chunk {number}/{len(chunks)}; successful timings are reused"
                    bounds, words = align_take(take, root, runtime, free_gpu=free_gpu, hf_token=hf_token)
                origin, scale = float(placement["start"]), float(placement["scale"])
                holds = placement.get("holds", [])
                def placed(value, *, end=False):
                    return origin + shifted_time(value, holds, end=end) * scale
                for line, (start, end), timed in zip(lines, bounds, words):
                    line["start"] = round(min(duration, placed(start / rate)), 3)
                    line["end"] = round(min(duration, placed(end / rate, end=True)), 3)
                    line["words"] = [{"text": text, "start": round(placed(a), 3),
                                      "end": round(min(duration, placed(b, end=True)), 3)}
                                     for text, a, b in timed if placed(a) < duration]
                chunk["subtitle_timing"] = "aligned"
            except JobCancelled:
                raise
            except Exception as exc:
                problems.append(f"chunk {number}: {exc}")
            complete += sum(has_words(line) for line in eligible)
    settings["word_timing"] = True
    settings["word_alignment"] = {"aligned": complete, "total": total, "problems": problems}
    repair_job = CURRENT_JOB.get()
    if repair_job is not None:
        settings["word_alignment"]["repair_job_id"] = repair_job.id
    write_snapshot(path, {key: value for key, value in snapshot.items() if key not in {"schema_version", "output"}},
                   record_job=False)
    yield ("No playable subtitle lines were found. Remix from saved takes to generate subtitle timing."
           if not total else f"All word timings generated: {complete}/{total} lines aligned." if complete == total else
           f"Word timings generated: {complete}/{total} lines aligned; {total - complete} still missing. "
           + "; ".join(problems)) + (
               f" Newly aligned this run: {max(0, complete - already)}; already aligned: {already}. "
               "Subtitles have been refreshed; replay the existing result without regenerating speech or remixing."
               if total and complete == total else
               f" Newly aligned this run: {max(0, complete - already)}; already aligned: {already}. "
               "Missing lines still use plain subtitles. Repeating repair may return the same alignment error.")
