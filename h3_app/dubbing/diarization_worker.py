"""Standalone entry point: run only with the isolated diarization + WeSpeaker interpreter.

``serve`` keeps NVIDIA Nemotron 3 Diarization (default, open-weight, up to 8 concurrent
speakers), optional Pyannote speaker diarization (gated HF token), and WeSpeaker ResNet34-LM
speaker embeddings (persistent voice identity + registered character matching + overlap stem
attribution) resident in their own isolated venv, separate from ComfyUI, Dub & Translate
tools, and Cohere Transcribe 2.0.

Requests arrive one JSON line at a time on stdin; replies go to the original stdout and
library logs go to stderr. The parent imports this module for constants and pure helpers,
so keep heavy imports inside functions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import math
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any

BACKEND_NEMOTRON = "nemotron"
BACKENDS = (BACKEND_NEMOTRON,)
DEFAULT_BACKEND = BACKEND_NEMOTRON

NEMOTRON_DIARIZATION_MODEL_ID = "nvidia/Nemotron-3-Diarization"
WESPEAKER_MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"
SAMPLE_RATE = 16000
NEMOTRON_FRAME_SECONDS = 0.01
NEMOTRON_OFFLINE_MAX_SECONDS = 180.0
MIN_OVERLAP_SECONDS = 0.15
MIN_TURN_SECONDS = 0.05
MIN_EMBEDDING_SECONDS = 0.5
MAX_SPEAKER_EMBED_SECONDS = 30.0
ACTIVITY_GAP = 0.3
_SPEAKER_INDEX_RE = re.compile(r"(\d+)$")


def models_root(models_dir: str | Path) -> Path:
    return Path(models_dir) / "dubbing"


def normalize_backend(value: str | None) -> str:
    del value
    return BACKEND_NEMOTRON


def nemotron_diarization_model_id(explicit: str = "") -> str:
    return (
        str(explicit or "").strip()
        or os.getenv("H3_NEMOTRON_DIARIZATION_MODEL", "").strip()
        or NEMOTRON_DIARIZATION_MODEL_ID
    )


def diarization_model_id(explicit: str = "", *, backend: str = DEFAULT_BACKEND) -> str:
    del backend
    return nemotron_diarization_model_id(explicit)


def wespeaker_model_id(explicit: str = "") -> str:
    return str(explicit or "").strip() or os.getenv("H3_WESPEAKER_MODEL", "").strip() or WESPEAKER_MODEL_ID


# ---------------------------------------------------------------------------
# Pure timeline helpers (shared with parent and unit tests)
# ---------------------------------------------------------------------------


def merge_intervals(spans: list[tuple[float, float]], gap: float = 0.0) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in spans if float(e) > float(s)):
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [[round(s, 3), round(e, 3)] for s, e in merged]


def normalize_turns(turns: list[dict[str, Any]], *, duration: float = 0.0) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for raw in turns or ():
        if not isinstance(raw, dict):
            continue
        speaker = str(raw.get("speaker") or "").strip()
        if not speaker:
            continue
        try:
            start = float(raw["start"])
            end = float(raw["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        start = max(0.0, start)
        if duration > 0:
            start = min(start, duration)
            end = min(end, duration)
        if end - start < MIN_TURN_SECONDS:
            continue
        cleaned.append({"start": round(start, 3), "end": round(end, 3), "speaker": speaker})
    cleaned.sort(key=lambda item: (item["start"], item["end"], item["speaker"]))
    return cleaned


def detect_overlaps(
    turns: list[dict[str, Any]],
    *,
    min_overlap: float = MIN_OVERLAP_SECONDS,
) -> list[dict[str, Any]]:
    """Detect intervals where >= 2 distinct speakers talk simultaneously."""
    events: dict[float, list[tuple[str, int]]] = defaultdict(list)
    for turn in turns or ():
        start = float(turn["start"])
        end = float(turn["end"])
        speaker = str(turn["speaker"])
        if end <= start or not speaker:
            continue
        events[start].append((speaker, 1))
        events[end].append((speaker, -1))
    if not events:
        return []
    active: Counter[str] = Counter()
    raw_overlaps: list[dict[str, Any]] = []
    points = sorted(events)
    left = points[0]
    for right in points:
        speakers = sorted(spk for spk, count in active.items() if count > 0)
        if len(speakers) >= 2 and right - left > 1e-6:
            if (
                raw_overlaps
                and raw_overlaps[-1]["speakers"] == speakers
                and abs(raw_overlaps[-1]["end"] - left) <= 0.05
            ):
                raw_overlaps[-1]["end"] = right
            else:
                raw_overlaps.append({"start": left, "end": right, "speakers": speakers})
        for speaker, delta in events[right]:
            active[speaker] += delta
        left = right
    return [
        {"start": round(item["start"], 3), "end": round(item["end"], 3), "speakers": item["speakers"]}
        for item in raw_overlaps
        if item["end"] - item["start"] >= min_overlap
    ]


def speaker_activity(
    turns: list[dict[str, Any]],
    *,
    gap: float = ACTIVITY_GAP,
) -> dict[str, list[list[float]]]:
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for turn in turns or ():
        start = float(turn["start"])
        end = float(turn["end"])
        speaker = str(turn["speaker"])
        if end > start and speaker:
            spans[speaker].append((start, end))
    return {speaker: merge_intervals(bounds, gap=gap) for speaker, bounds in spans.items()}


def parse_nemotron_segments(segments: list[dict[str, Any]], *, duration: float = 0.0) -> list[dict[str, Any]]:
    """Normalize ``Nemotron3DiarizationProcessor.extract_speaker_dict`` output into turn dicts."""
    raw_turns: list[dict[str, Any]] = []
    for seg in segments or ():
        if not isinstance(seg, dict):
            continue
        spk_raw = seg.get("Speaker", seg.get("speaker"))
        start_raw = seg.get("Start", seg.get("start"))
        end_raw = seg.get("End", seg.get("end"))
        if spk_raw is None or start_raw is None or end_raw is None:
            continue
        if isinstance(spk_raw, (int, float)) and not isinstance(spk_raw, bool):
            speaker = f"SPEAKER_{int(spk_raw):02d}"
        else:
            text = str(spk_raw).strip()
            match = _SPEAKER_INDEX_RE.search(text)
            speaker = f"SPEAKER_{int(match.group(1)):02d}" if match else text
        raw_turns.append({"start": start_raw, "end": end_raw, "speaker": speaker})
    return normalize_turns(raw_turns, duration=duration)


def _speaker_channel(speaker: str) -> int | None:
    match = _SPEAKER_INDEX_RE.search(str(speaker or "").strip())
    return int(match.group(1)) if match else None


def derive_exclusive_turns_from_logits(
    turns: list[dict[str, Any]],
    logits_2d=None,
    *,
    frame_seconds: float = NEMOTRON_FRAME_SECONDS,
) -> list[dict[str, Any]]:
    """Derive a mutually exclusive timeline, using channel logits to pick the dominant speaker on overlaps."""
    if not turns:
        return []
    if logits_2d is None or frame_seconds <= 0:
        return derive_exclusive_turns(turns)
    try:
        num_frames = len(logits_2d)
        num_channels = len(logits_2d[0]) if num_frames else 0
    except (TypeError, IndexError):
        return derive_exclusive_turns(turns)
    if num_frames == 0 or num_channels == 0:
        return derive_exclusive_turns(turns)

    points = sorted({float(t["start"]) for t in turns} | {float(t["end"]) for t in turns})
    result: list[dict[str, Any]] = []
    for left, right in zip(points, points[1:]):
        if right - left < 1e-4:
            continue
        mid = 0.5 * (left + right)
        covering = [t for t in turns if float(t["start"]) <= mid <= float(t["end"])]
        if not covering:
            continue
        if len(covering) == 1:
            speaker = covering[0]["speaker"]
        else:
            f0 = max(0, min(num_frames - 1, int(round(left / frame_seconds))))
            f1 = max(f0 + 1, min(num_frames, int(round(right / frame_seconds))))
            scored: list[tuple[float, float, str]] = []
            for turn in covering:
                ch = _speaker_channel(turn["speaker"])
                if ch is not None and 0 <= ch < num_channels:
                    vals = [float(logits_2d[idx][ch]) for idx in range(f0, f1)]
                    score = sum(vals) / max(1, len(vals))
                else:
                    score = -1e9
                scored.append((score, -float(turn["start"]), turn["speaker"]))
            speaker = max(scored)[2]
        if result and result[-1]["speaker"] == speaker and abs(result[-1]["end"] - left) <= 0.01:
            result[-1]["end"] = round(right, 3)
        else:
            result.append({"start": round(left, 3), "end": round(right, 3), "speaker": speaker})
    return [t for t in result if t["end"] - t["start"] >= MIN_TURN_SECONDS]


def derive_exclusive_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive a mutually exclusive speaker timeline when Pyannote does not provide one."""
    if not turns:
        return []
    points = sorted({float(t["start"]) for t in turns} | {float(t["end"]) for t in turns})
    result: list[dict[str, Any]] = []
    for left, right in zip(points, points[1:]):
        if right - left < 1e-4:
            continue
        mid = 0.5 * (left + right)
        covering = [t for t in turns if float(t["start"]) <= mid <= float(t["end"])]
        if not covering:
            continue
        # Prefer the turn that started earlier (dominant ongoing speaker), breaking ties by longer span.
        chosen = min(covering, key=lambda t: (float(t["start"]), -(float(t["end"]) - float(t["start"])), t["speaker"]))
        speaker = chosen["speaker"]
        if result and result[-1]["speaker"] == speaker and abs(result[-1]["end"] - left) <= 0.01:
            result[-1]["end"] = round(right, 3)
        else:
            result.append({"start": round(left, 3), "end": round(right, 3), "speaker": speaker})
    return [t for t in result if t["end"] - t["start"] >= MIN_TURN_SECONDS]


def solo_spans_for(
    turns: list[dict[str, Any]],
    speaker: str,
    overlaps: list[dict[str, Any]] | None = None,
    *,
    min_duration: float = MIN_EMBEDDING_SECONDS,
) -> list[tuple[float, float]]:
    """Return clean non-overlapping speech spans for ``speaker``."""
    own = [(float(t["start"]), float(t["end"])) for t in turns if t["speaker"] == speaker and float(t["end"]) > float(t["start"])]
    if not own:
        return []
    merged_own = [(s, e) for s, e in merge_intervals(own, gap=0.05)]
    if overlaps is None:
        overlaps = detect_overlaps(turns, min_overlap=0.02)
    blocked = [(float(o["start"]), float(o["end"])) for o in overlaps if speaker in (o.get("speakers") or ())]
    if not blocked:
        return [(s, e) for s, e in merged_own if e - s >= min_duration]
    clean: list[tuple[float, float]] = []
    for start, end in merged_own:
        pieces = [(start, end)]
        for b_start, b_end in blocked:
            next_pieces: list[tuple[float, float]] = []
            for p_start, p_end in pieces:
                if b_end <= p_start or b_start >= p_end:
                    next_pieces.append((p_start, p_end))
                else:
                    if b_start > p_start:
                        next_pieces.append((p_start, b_start))
                    if b_end < p_end:
                        next_pieces.append((b_end, p_end))
            pieces = next_pieces
        clean.extend(pieces)
    return [(round(s, 3), round(e, 3)) for s, e in clean if e - s >= min_duration]


def _l2_normalize(values: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(float(v) * float(v) for v in values))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return [float(v) / norm for v in values]


def _gated_hint(model_id: str, exc: BaseException) -> str:
    text = str(exc)
    lowered = text.lower()
    if any(tok in lowered for tok in ("401", "403", "gated", "unauthorized", "forbidden", "token", "accept")):
        return (
            f"Could not download {model_id}. Accept the model conditions at "
            f"https://huggingface.co/{model_id} and set HF_TOKEN in System / .env. ({text[:240]})"
        )
    return f"Could not load {model_id}: {text[:300]}"
