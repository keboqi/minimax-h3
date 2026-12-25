"""Unified Word-Level Forced Alignment & Subtitle Exporter (`h3_app/audio/align.py`).

Shared across `/audio/#align`, Soundstage chunk word timing, Dubbing word alignment, and Storyboard subtitles.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Sequence

from h3_app.dubbing import tools as dub_tools
from h3_app.errors import H3Error

from . import pcm
from .zonos3_script import strip_speech_tags


@dataclass(frozen=True)
class WordAlignmentResult:
    duration_seconds: float
    lines: list[dict[str, Any]]
    words: list[dict[str, Any]]
    refined: bool = False


_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:\[\s*speaker\s*[:\s]\s*(\d+)\s*(?::[^\]]*)?\]|(speaker\s*\d+)\s*[:：])\s*",
    re.IGNORECASE,
)


def _parse_alignment_lines(transcript_or_lines: str | Sequence[str]) -> tuple[list[str], list[str]]:
    if isinstance(transcript_or_lines, str):
        raw_lines = [line.strip() for line in transcript_or_lines.splitlines() if line.strip()]
    else:
        raw_lines = [str(line).strip() for line in transcript_or_lines if str(line).strip()]
    cleaned_lines: list[str] = []
    speakers: list[str] = []
    for raw in raw_lines:
        spk = ""
        body = raw
        m = _SPEAKER_PREFIX_RE.match(body)
        if m:
            if m.group(1):
                spk = f"speaker{int(m.group(1))}"
            elif m.group(2):
                num_m = re.search(r"\d+", m.group(2))
                spk = f"speaker{int(num_m.group(0))}" if num_m else m.group(2).strip()
            body = body[m.end() :].strip()
        plain = strip_speech_tags(body)
        if plain:
            cleaned_lines.append(plain)
            speakers.append(spk)
    if not cleaned_lines:
        raise H3Error("Provide non-empty transcript text to align against the audio.")
    return cleaned_lines, speakers


def _clean_alignment_lines(transcript_or_lines: str | Sequence[str]) -> list[str]:
    return _parse_alignment_lines(transcript_or_lines)[0]


def align_audio_words(
    audio_path: str | Path,
    transcript_or_lines: str | Sequence[str],
    runtime,
    *,
    language: str = "",
    refine_boundaries: bool = False,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> WordAlignmentResult:
    """Compute word-level start/end timestamps via Qwen3-ForcedAligner-0.6B (+ optional Desert Ant refinement)."""
    src = Path(audio_path)
    if not src.is_file():
        raise H3Error(f"Audio file not found: {src}")
    report = report or (lambda _message: None)
    language = "" if language.strip().lower() in {"auto", "auto-detect"} else language.strip()
    lines, line_speakers = _parse_alignment_lines(transcript_or_lines)

    with tempfile.TemporaryDirectory(prefix="unified-align-") as tmp:
        wav_path = pcm.extract_mono_wav(src, Path(tmp) / "align_16k.wav", sample_rate=16000)
        samples = pcm.load_audio_file(wav_path, 16000, stereo=False)
        duration = round(len(samples) / 16000.0, 3) if len(samples) else 0.0
        if duration <= 0.0:
            raise H3Error("Audio clip is empty and cannot be aligned.")

        if len(lines) == 1:
            payload: dict[str, Any] = {
                "clips": [{"audio": str(wav_path), "text": lines[0], "duration": duration}],
            }
            if language:
                payload["clips"][0]["language"] = language
            reply = dub_tools.run("align_words", payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report)
            detected_language = (reply.get("languages") or [language])[0]
            errors = reply.get("errors") or []
            word_lists = reply.get("words") or [[]]
            if errors and errors[0]:
                raise H3Error(str(errors[0]))
            spk0 = line_speakers[0] if line_speakers else ""
            words = [
                ({**w, "speaker": spk0} if (spk0 and isinstance(w, dict) and not w.get("speaker")) else w)
                for w in (word_lists[0] or [])
            ]
            entry0: dict[str, Any] = {
                "index": 0,
                "text": lines[0],
                "start": words[0]["start"] if words else 0.0,
                "end": words[-1]["end"] if words else duration,
                "words": words,
            }
            if spk0:
                entry0["speaker"] = spk0
            line_entries = [entry0]
        else:
            reply = dub_tools.run(
                "align_lines",
                {"audio": str(wav_path), "lines": lines, "language": language},
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            detected_language = reply.get("language") or language
            bounds = reply.get("bounds") or []
            per_line_words = reply.get("words") or [[] for _ in lines]
            line_entries = []
            words = []
            for idx, text_line in enumerate(lines):
                spk = line_speakers[idx] if idx < len(line_speakers) else ""
                lw = [
                    ({**w, "speaker": spk} if (spk and isinstance(w, dict) and not w.get("speaker")) else w)
                    for w in (per_line_words[idx] if idx < len(per_line_words) else [])
                ]
                start_t, end_t = bounds[idx] if idx < len(bounds) else (0.0, duration)
                entry: dict[str, Any] = {
                    "index": idx,
                    "text": text_line,
                    "start": round(float(start_t), 3),
                    "end": round(float(end_t), 3),
                    "words": lw,
                }
                if spk:
                    entry["speaker"] = spk
                line_entries.append(entry)
                words.extend(lw)

        did_refine = False
        if refine_boundaries:
            from h3_app.dubbing import refinement, tools_worker

            language_code = refinement.language_code(detected_language)
            if not words or not language_code:
                raise H3Error("Boundary refinement requires word timing in a supported language.")
            groups = [dict(line, lines=[line], language_code=language_code)
                      for line in line_entries if line["words"]]
            root = tools_worker.models_root(dub_tools.models_dir(runtime))
            results = refinement.refine(wav_path, groups, root, timeout=runtime.generation_timeout, report=report)
            try:
                for group, result in zip(groups, results, strict=True):
                    refined_lines, evidence = refinement.apply_group(group, result, duration)
                    spk = str(group.get("speaker") or "")
                    ref_words = [
                        ({**w, "speaker": spk} if (spk and isinstance(w, dict) and not w.get("speaker")) else w)
                        for w in (evidence.get("words") or [])
                    ]
                    updated_line = {**refined_lines[0], "words": ref_words}
                    if spk:
                        updated_line["speaker"] = spk
                    line_entries[group["index"]] = updated_line
            except (ValueError, KeyError, TypeError) as exc:
                raise H3Error(f"Boundary refinement failed: {exc}") from exc
            words = [word for line in line_entries for word in line["words"]]
            did_refine = True

    return WordAlignmentResult(
        duration_seconds=duration,
        lines=line_entries,
        words=words,
        refined=did_refine,
    )


def _vtt_time(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def _srt_time(seconds: float) -> str:
    return _vtt_time(seconds).replace(".", ",")


def _cue_text(cue: dict[str, Any], subtitle_layout: str) -> str:
    original = str(cue.get("text") or "").strip()
    translated = str(cue.get("translation") or "").strip()
    if subtitle_layout == "translated":
        return translated or original
    if subtitle_layout == "bilingual":
        if original and translated:
            return f"{original}\n{translated}"
        return original or translated
    return original


def format_vtt(
    lines: Sequence[dict[str, Any]],
    *,
    include_word_tags: bool = True,
    subtitle_layout: str = "original",
) -> str:
    """Format aligned lines as WebVTT, optionally embedding `<timestamp><c>` word-sync cues."""
    blocks = ["WEBVTT", ""]
    for cue in lines:
        start = float(cue.get("start", 0.0))
        end = max(start + 0.04, float(cue.get("end", start + 0.5)))
        blocks.append(f"{_vtt_time(start)} --> {_vtt_time(end)}")
        words = cue.get("words") or []
        translated = str(cue.get("translation") or "").strip()
        if subtitle_layout == "translated":
            blocks.append(translated or str(cue.get("text") or ""))
        elif include_word_tags and words:
            parts: list[str] = []
            for idx, w in enumerate(words):
                wt = str(w.get("text") or "").strip()
                if not wt:
                    continue
                if idx == 0:
                    parts.append(wt)
                else:
                    parts.append(f"<{_vtt_time(float(w.get('start', start)))}><c> {wt}</c>")
            primary = "".join(parts) if parts else str(cue.get("text") or "")
            blocks.append(f"{primary}\n{translated}" if (subtitle_layout == "bilingual" and translated) else primary)
        else:
            blocks.append(_cue_text(cue, subtitle_layout))
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def format_srt(lines: Sequence[dict[str, Any]], *, subtitle_layout: str = "original") -> str:
    """Format aligned lines as SubRip (`.srt`)."""
    blocks: list[str] = []
    for idx, cue in enumerate(lines, start=1):
        start = float(cue.get("start", 0.0))
        end = max(start + 0.04, float(cue.get("end", start + 0.5)))
        blocks.append(str(idx))
        blocks.append(f"{_srt_time(start)} --> {_srt_time(end)}")
        blocks.append(_cue_text(cue, subtitle_layout))
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def format_subtitle_exports(
    lines: Sequence[dict[str, Any]],
    *,
    include_word_tags: bool = False,
) -> dict[str, dict[str, str]]:
    """Return SRT and WebVTT exports for original, bilingual, and translated layouts."""
    if not lines:
        return {}
    return {
        layout: {
            "srt": format_srt(lines, subtitle_layout=layout),
            "vtt": format_vtt(lines, include_word_tags=include_word_tags, subtitle_layout=layout),
        }
        for layout in ("original", "bilingual", "translated")
    }


def format_alignment_json(result: WordAlignmentResult) -> str:
    return json.dumps(
        {
            "duration_seconds": result.duration_seconds,
            "refined": result.refined,
            "lines": result.lines,
            "words": result.words,
        },
        ensure_ascii=False,
        indent=2,
    )


def _normalize_edited_words(words: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {
            "text": str(w.get("text") or ""),
            "start": round(max(0.0, float(w.get("start") or 0.0)), 3),
            "end": round(max(float(w.get("start") or 0.0) + 0.02, float(w.get("end") or 0.0)), 3),
        }
        for w in words
        if isinstance(w, dict) and str(w.get("text") or "").strip()
    ]


def format_edited_alignment(body: dict[str, Any]) -> dict[str, Any]:
    """Normalize edited cues or flat words and format the downloadable alignment."""
    raw_lines = body.get("lines")
    raw_words = body.get("words")
    lines: list[dict[str, Any]] = []
    if isinstance(raw_lines, list) and raw_lines:
        for item in raw_lines:
            if not isinstance(item, dict):
                continue
            ws = _normalize_edited_words(item.get("words") or [])
            start = ws[0]["start"] if ws else float(item.get("start") or 0.0)
            end = ws[-1]["end"] if ws else max(start + 0.2, float(item.get("end") or start + 0.5))
            entry = {
                "speaker": item.get("speaker") or "",
                "text": str(item.get("text") or " ".join(w["text"] for w in ws)).strip(),
                "start": start,
                "end": end,
                "words": ws,
            }
            if str(item.get("translation") or "").strip():
                entry["translation"] = str(item["translation"]).strip()
            lines.append(entry)
    elif isinstance(raw_words, list) and raw_words:
        ws = _normalize_edited_words(raw_words)
        if ws:
            lines.append({
                "text": " ".join(w["text"] for w in ws),
                "start": ws[0]["start"],
                "end": ws[-1]["end"],
                "words": ws,
            })
    flat_words = [w for ln in lines for w in (ln.get("words") or [])]
    duration = max((float(ln.get("end") or 0.0) for ln in lines), default=float(body.get("duration_seconds") or 0.0))
    aligned = WordAlignmentResult(
        duration_seconds=duration,
        lines=lines,
        words=flat_words,
        refined=bool(body.get("refined", False)),
    )
    return {
        "lines": lines,
        "words": flat_words,
        "vtt": format_vtt(lines, include_word_tags=True) if lines else "",
        "srt": format_srt(lines) if lines else "",
        "json": format_alignment_json(aligned),
        "layout_exports": format_subtitle_exports(lines, include_word_tags=True) if lines else {},
    }
