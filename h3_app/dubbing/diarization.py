"""Optional Pyannote speaker diarization + WeSpeaker voice identity + overlap separation.

Helps transcribe-only ASR engines (Qwen3-ASR and Cohere Transcribe 2.0) detect who speaks
when, detect overlapping speech, optionally separate overlapping voices with SR-CorrNet +
WeSpeaker stem matching, and maintain persistent voice identity across scenes (including
matching against registered character voices in the shared Voice Library).
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
import json
import logging
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Callable

import numpy as np

from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled, check_cancelled
from h3_app.serve.audio_io import decode_audio_to_mono_16k, encode_pcm16_wav
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

from . import nemotron, segments as segment_tools, tools, tools_worker
from .pcm import FITTED_AUDIO_RATE as RATE, read_slice, write_wav

LOG = logging.getLogger(__name__)
LABEL = "Speaker diarization & WeSpeaker"
FAMILY = tools.FAMILY_ANALYZE
BACKEND_NEMOTRON = "nemotron"
BACKENDS = (BACKEND_NEMOTRON,)
DEFAULT_BACKEND = BACKEND_NEMOTRON
BACKEND_LABELS = {
    BACKEND_NEMOTRON: "Nemotron 3 Diarization",
}
LOAD_HEADROOM_MIB = 3 * 1024
REVISION = 2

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
    """Derive a mutually exclusive speaker timeline when a frame logit matrix is unavailable."""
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


def _gated_hint(model_id: str, exc: BaseException) -> str:
    text = str(exc)
    lowered = text.lower()
    if any(tok in lowered for tok in ("401", "403", "gated", "unauthorized", "forbidden", "token", "accept")):
        return (
            f"Could not download {model_id}. Accept the model conditions at "
            f"https://huggingface.co/{model_id} and set HF_TOKEN in System / .env. ({text[:240]})"
        )
    return f"Could not load {model_id}: {text[:300]}"


def backend_label(value: str | None) -> str:
    return BACKEND_LABELS[normalize_backend(value)]

# Cosine similarity thresholds for WeSpeaker (L2-normalized 256-dim ResNet34-LM embeddings).
DEFAULT_MATCH_THRESHOLD = 0.55
STEM_MATCH_MIN_SIM = 0.35
STEM_MATCH_MARGIN = 0.06
MAX_SNAP_GAP = 0.75
MAX_LINE_CHARS = 90
OVERLAP_CONTEXT = 1.0
OVERLAP_MAX_WINDOW = 8.0
OVERLAP_MIN_WINDOW = 1.0
OVERLAP_WINDOW_BATCH = 3
VOICE_GROUP_ALL = ""
DEFAULT_IDENTITY_SCOPE = "default"

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None
_BANK_LOCK = threading.Lock()
_SAFE_SCOPE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass(frozen=True, order=True)
class OverlapWindow:
    start: float
    end: float
    speakers: tuple[str, ...]
    core_spans: tuple[tuple[float, float], ...]


# ---------------------------------------------------------------------------
# Worker lifecycle
# ---------------------------------------------------------------------------


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_DIARIZATION_LOG_DIR") or runtime.output_dir / "diarization")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def stop() -> bool:
    """Sleep any loaded Nemotron Diarization / WeSpeaker runners in `h3-serve`."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping the diarization runners."""
    if family not in {FAMILY, tools.FAMILY_ANALYZE, "cohere_transcribe"}:
        stop()


def _record_loaded(runtime, model_id: str) -> None:
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import register_local_gpu_worker
    from h3_app.jobs import JOBS

    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)
    register_local_gpu_worker("diarization", stop)
    JOBS.add_gpu_claim_hook(release_for_job)


def _ensure_h3_serve_diar_model(
    mgr,
    runtime,
    *,
    repo_id: str,
    kind: str,
    label: str,
    footprint_mib: float,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> None:
    if mgr.settings.endpoint_url:
        model_path = Path(repo_id)
    else:
        try:
            model_path = tools._resolve_or_download_hf_weights(
                repo_id,
                kind,
                label,
                runtime,
                hf_token=hf_token,
                report=report,
            )
        except Exception as exc:
            raise H3Error(_gated_hint(repo_id, exc)) from exc
    mgr.ensure_model_ready(
        model_id=repo_id,
        kind=kind,
        model_path=model_path,
        estimated_footprint_mib=footprint_mib,
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    _record_loaded(runtime, repo_id)


def _valid_embedding_chunk(samples: np.ndarray) -> np.ndarray | None:
    min_samples = int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE)
    if samples.size < int(0.25 * SAMPLE_RATE):
        return None
    if not np.isfinite(samples).all():
        return None
    if float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) < 1e-4:
        return None
    if samples.size < min_samples:
        samples = np.pad(samples, (0, min_samples - samples.size))
    return samples


def _embed_waveforms_via_h3_serve(
    mgr,
    runtime,
    waveforms: list[np.ndarray],
    *,
    wespeaker_model: str,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[list[float] | None]:
    if not waveforms:
        return []
    _ensure_h3_serve_diar_model(
        mgr,
        runtime,
        repo_id=wespeaker_model,
        kind="wespeaker",
        label=f"WeSpeaker ({wespeaker_model})",
        footprint_mib=0.8 * 1024.0,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    clips_payload = [
        {"audio": base64.b64encode(encode_pcm16_wav(wav, SAMPLE_RATE)).decode("ascii")}
        for wav in waveforms
    ]
    body = tools._post_h3_serve_json(
        mgr,
        "/v1/audio/embeddings",
        {"model": wespeaker_model, "clips": clips_payload, "normalize": True},
        label="WeSpeaker embeddings",
        timeout=runtime.generation_timeout,
    )
    raw_embs = list(body.get("embeddings") or ())
    out: list[list[float] | None] = []
    for vec in raw_embs:
        if isinstance(vec, list) and vec:
            out.append(l2_normalize([float(x) for x in vec]))
        else:
            out.append(None)
    return out


def _extract_speaker_embeddings_via_h3_serve(
    mgr,
    runtime,
    samples: np.ndarray,
    turns: list[dict[str, Any]],
    overlaps: list[dict[str, Any]],
    *,
    wespeaker_model: str,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, list[float]]:
    speakers = list(dict.fromkeys(t["speaker"] for t in turns))
    batch_wavs: list[np.ndarray] = []
    batch_meta: list[tuple[str, float]] = []

    for speaker in speakers:
        spans = solo_spans_for(turns, speaker, overlaps, min_duration=MIN_EMBEDDING_SECONDS)
        if not spans:
            spans = [
                (float(t["start"]), float(t["end"]))
                for t in turns
                if t["speaker"] == speaker and float(t["end"]) - float(t["start"]) >= MIN_EMBEDDING_SECONDS
            ]
        if not spans:
            own = [(float(t["start"]), float(t["end"])) for t in turns if t["speaker"] == speaker]
            if own:
                best = max(own, key=lambda pair: pair[1] - pair[0])
                if best[1] - best[0] >= 0.25:
                    spans = [best]
        spans.sort(key=lambda pair: -(pair[1] - pair[0]))
        budget = MAX_SPEAKER_EMBED_SECONDS
        for start, end in spans:
            if budget <= 0:
                break
            seg_end = min(end, start + budget)
            a = max(0, int(round(start * SAMPLE_RATE)))
            b = min(len(samples), int(round(seg_end * SAMPLE_RATE)))
            raw_len = (b - a) / float(SAMPLE_RATE)
            chunk = _valid_embedding_chunk(samples[a:b])
            if chunk is not None:
                weight = max(0.25, raw_len)
                batch_wavs.append(chunk)
                batch_meta.append((speaker, weight))
                budget -= weight

    if not batch_wavs:
        return {}

    report("Extracting WeSpeaker voice embeddings (h3-serve)")
    raw_vecs = _embed_waveforms_via_h3_serve(
        mgr,
        runtime,
        batch_wavs,
        wespeaker_model=wespeaker_model,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    by_spk: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)
    for (spk, weight), vec in zip(batch_meta, raw_vecs):
        if vec is not None:
            by_spk[spk].append((np.asarray(vec, dtype=np.float32), weight))

    embeddings: dict[str, list[float]] = {}
    for spk, items in by_spk.items():
        total_w = sum(w for _, w in items)
        centroid = sum(v * w for v, w in items) / max(total_w, 1e-6)
        normed = l2_normalize(centroid.tolist())
        if normed is not None:
            embeddings[spk] = normed
    return embeddings


def run(
    op: str,
    payload: dict[str, Any],
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict[str, Any]:
    """Execute `diarize` or `embed_clips` via unified `h3-serve` (`NemotronDiarizationRunner` + `WeSpeakerRunner`)."""
    from h3_app.gpu_runtime import persist_caches
    from h3_app.serve.client import shared_h3_serve

    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("diarization"):
        raise H3Error(CPU_ONLY_MESSAGE)

    mgr = shared_h3_serve(runtime)

    if op == "diarize":
        audio_path = Path(str(payload["audio"]))
        if not audio_path.is_file():
            raise H3Error(f"Audio file not found for diarization: {audio_path}")
        backend = normalize_backend(payload.get("backend"))
        d_model = diarization_model_id(str(payload.get("diarization_model") or ""), backend=backend)
        w_model = wespeaker_model_id(str(payload.get("wespeaker_model") or ""))
        extract_embeddings = bool(payload.get("extract_embeddings", True))

        samples, _sha = decode_audio_to_mono_16k(audio_path.read_bytes())
        duration = float(len(samples)) / float(SAMPLE_RATE)
        if samples.size == 0:
            return {
                "backend": backend,
                "turns": [],
                "exclusive_turns": [],
                "overlaps": [],
                "activity": {},
                "embeddings": {},
                "embedding_model": w_model,
                "diarization_model": d_model,
                "duration": 0.0,
            }

        _ensure_h3_serve_diar_model(
            mgr,
            runtime,
            repo_id=d_model,
            kind="nemotron_diar",
            label=f"Nemotron 3 Diarization ({d_model})",
            footprint_mib=1.5 * 1024.0,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        report(f"Detecting speakers and overlaps with {backend_label(backend)} (h3-serve)")
        diar_body = tools._post_h3_serve_json(
            mgr,
            "/v1/audio/diarize",
            {"model": d_model, **tools._encode_align_audio_field(mgr, audio_path)},
            label="Nemotron 3 Diarization",
            timeout=runtime.generation_timeout,
        )
        turns = normalize_turns(list(diar_body.get("turns") or ()), duration=duration)
        exclusive_turns = normalize_turns(list(diar_body.get("exclusive_turns") or ()), duration=duration)
        if not exclusive_turns and turns:
            exclusive_turns = derive_exclusive_turns(turns)
        overlaps = detect_overlaps(turns)
        activity = speaker_activity(turns)

        embeddings: dict[str, list[float]] = {}
        if extract_embeddings and turns:
            embeddings = _extract_speaker_embeddings_via_h3_serve(
                mgr,
                runtime,
                samples,
                turns,
                overlaps,
                wespeaker_model=w_model,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
        persist_caches()
        return {
            "backend": backend,
            "turns": turns,
            "exclusive_turns": exclusive_turns,
            "overlaps": overlaps,
            "activity": activity,
            "embeddings": embeddings,
            "embedding_model": w_model,
            "diarization_model": d_model,
            "duration": round(duration, 3),
        }

    if op == "embed_clips":
        w_model = wespeaker_model_id(str(payload.get("wespeaker_model") or ""))
        clips = list(payload.get("clips") or ())
        if not clips:
            return {"embeddings": [], "model": w_model}

        valid_wavs: list[np.ndarray] = []
        valid_indices: list[int] = []
        min_full_samples = int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE)
        for idx, clip in enumerate(clips):
            try:
                if isinstance(clip, dict):
                    c_path = Path(str(clip["path"]))
                    start = clip.get("start")
                    end = clip.get("end")
                else:
                    c_path = Path(str(clip))
                    start = end = None
                if not c_path.is_file():
                    continue
                samples, _dur = decode_audio_to_mono_16k(c_path.read_bytes())
                if start is not None or end is not None:
                    a = max(0, int(round(float(start or 0.0) * SAMPLE_RATE)))
                    b = (
                        min(len(samples), int(round(float(end) * SAMPLE_RATE)))
                        if end is not None
                        else len(samples)
                    )
                    samples = samples[a:b]
                if 0 < samples.size < min_full_samples:
                    samples = np.pad(samples, (0, min_full_samples - samples.size))
                if (
                    samples.size >= min_full_samples
                    and np.isfinite(samples).all()
                    and float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) >= 1e-4
                ):
                    valid_wavs.append(samples)
                    valid_indices.append(idx)
            except Exception:
                continue

        out: list[list[float] | None] = [None] * len(clips)
        if valid_wavs:
            report(f"Extracting WeSpeaker embeddings for {len(valid_wavs)} voice clip(s) (h3-serve)")
            vecs = _embed_waveforms_via_h3_serve(
                mgr,
                runtime,
                valid_wavs,
                wespeaker_model=w_model,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            for idx, vec in zip(valid_indices, vecs):
                out[idx] = vec
        persist_caches()
        return {"embeddings": out, "model": w_model}

    raise H3Error(f"Unsupported diarization operation: {op!r}")


def diarize(
    runtime,
    audio: str | Path,
    *,
    backend: str = DEFAULT_BACKEND,
    min_speakers: int = 0,
    max_speakers: int = 0,
    extract_embeddings: bool = True,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict[str, Any]:
    src = Path(audio)
    if not src.is_file():
        raise H3Error(f"Audio file not found for diarization: {src}")
    resolved_backend = normalize_backend(backend)
    return run(
        "diarize",
        {
            "audio": str(src.resolve()),
            "backend": resolved_backend,
            "min_speakers": max(0, int(min_speakers or 0)),
            "max_speakers": max(0, int(max_speakers or 0)),
            "extract_embeddings": bool(extract_embeddings),
        },
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )


def embed_clips(
    runtime,
    clips: list[str | Path | dict[str, Any]],
    *,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict[str, Any]:
    if not clips:
        return {"embeddings": [], "model": wespeaker_model_id()}
    normalized = [
        clip if isinstance(clip, dict) else str(Path(clip).resolve())
        for clip in clips
    ]
    return run(
        "embed_clips",
        {"clips": normalized},
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )


# ---------------------------------------------------------------------------
# Pure math, speaker attribution, and line building
# ---------------------------------------------------------------------------


def cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return -1.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def l2_normalize(vec: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return [float(x) / norm for x in vec]


def optimal_bipartite_match(
    cluster_embeddings: dict[str, list[float]],
    target_embeddings: dict[str, list[float]],
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> dict[str, tuple[str, float]]:
    """Optimal 1-to-1 cosine similarity matching between clusters and targets."""
    clusters = [k for k, v in cluster_embeddings.items() if v]
    targets = [k for k, v in target_embeddings.items() if v]
    if not clusters or not targets:
        return {}
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        matrix = np.zeros((len(clusters), len(targets)), dtype=np.float64)
        for i, ck in enumerate(clusters):
            for j, tk in enumerate(targets):
                matrix[i, j] = cosine_similarity(cluster_embeddings[ck], target_embeddings[tk])
        row_ind, col_ind = linear_sum_assignment(-matrix)
        matched: dict[str, tuple[str, float]] = {}
        for r, c in zip(row_ind, col_ind):
            score = float(matrix[r, c])
            if score >= threshold:
                matched[clusters[r]] = (targets[c], score)
        return matched
    except Exception:
        # Pure-Python greedy fallback sorted by descending similarity.
        pairs = sorted(
            (
                (cosine_similarity(cluster_embeddings[ck], target_embeddings[tk]), ck, tk)
                for ck in clusters
                for tk in targets
            ),
            reverse=True,
        )
        used_c: set[str] = set()
        used_t: set[str] = set()
        matched = {}
        for score, ck, tk in pairs:
            if score < threshold:
                break
            if ck in used_c or tk in used_t:
                continue
            used_c.add(ck)
            used_t.add(tk)
            matched[ck] = (tk, float(score))
        return matched


def canonicalize_diarization(raw: dict[str, Any]) -> dict[str, Any]:
    """Map raw Pyannote labels (SPEAKER_00, ...) to ordered ``speaker1``, ``speaker2``, ..."""
    turns = normalize_turns(list(raw.get("turns") or ()), duration=float(raw.get("duration") or 0.0))
    excl = normalize_turns(list(raw.get("exclusive_turns") or ()), duration=float(raw.get("duration") or 0.0))
    if not excl and turns:
        excl = derive_exclusive_turns(turns)

    raw_order = list(dict.fromkeys(t["speaker"] for t in turns))
    for t in excl:
        if t["speaker"] not in raw_order:
            raw_order.append(t["speaker"])
    label_map = {old: f"speaker{idx}" for idx, old in enumerate(raw_order, 1)}

    mapped_turns = [{**t, "speaker": label_map[t["speaker"]]} for t in turns]
    mapped_excl = [{**t, "speaker": label_map[t["speaker"]]} for t in excl]
    overlaps = detect_overlaps(mapped_turns)
    activity = speaker_activity(mapped_turns)
    raw_embs = raw.get("embeddings") if isinstance(raw.get("embeddings"), dict) else {}
    embeddings = {
        label_map[old]: vec
        for old, vec in raw_embs.items()
        if old in label_map and isinstance(vec, list) and vec
    }
    backend = normalize_backend(raw.get("backend"))
    return {
        "backend": backend,
        "turns": mapped_turns,
        "exclusive_turns": mapped_excl,
        "overlaps": overlaps,
        "activity": activity,
        "embeddings": embeddings,
        "embedding_model": str(raw.get("embedding_model") or wespeaker_model_id()),
        "diarization_model": str(raw.get("diarization_model") or diarization_model_id(backend=backend)),
        "duration": float(raw.get("duration") or 0.0),
    }


def remap_diarization(diar: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """Apply a cluster-to-final-speaker mapping across turns, overlaps, activity, and embeddings."""
    def name(spk: str) -> str:
        return mapping.get(spk, spk)

    turns = [{**t, "speaker": name(t["speaker"])} for t in (diar.get("turns") or ())]
    excl = [{**t, "speaker": name(t["speaker"])} for t in (diar.get("exclusive_turns") or ())]
    overlaps = detect_overlaps(turns)
    activity = speaker_activity(turns)
    embeddings = {}
    for old, vec in (diar.get("embeddings") or {}).items():
        embeddings[name(old)] = vec
    return {
        **diar,
        "turns": turns,
        "exclusive_turns": excl,
        "overlaps": overlaps,
        "activity": activity,
        "embeddings": embeddings,
    }


def _best_speaker_for_span(
    start: float,
    end: float,
    turns: list[dict[str, Any]],
    *,
    max_snap_gap: float = MAX_SNAP_GAP,
) -> str | None:
    if not turns:
        return None
    eff_end = max(end, start + 0.01)
    overlaps: dict[str, float] = defaultdict(float)
    for turn in turns:
        t_start, t_end = float(turn["start"]), float(turn["end"])
        if t_end <= start or t_start >= eff_end:
            continue
        ov = min(eff_end, t_end) - max(start, t_start)
        if ov > 0:
            overlaps[turn["speaker"]] += ov
    if overlaps:
        return max(overlaps.items(), key=lambda item: (item[1], -len(item[0])))[0]

    # Nearest turn within snap tolerance.
    mid = 0.5 * (start + eff_end)
    best_dist = max_snap_gap + 1e-6
    best_spk = None
    for turn in turns:
        t_start, t_end = float(turn["start"]), float(turn["end"])
        dist = 0.0 if t_start <= mid <= t_end else min(abs(mid - t_start), abs(mid - t_end))
        if dist < best_dist:
            best_dist = dist
            best_spk = turn["speaker"]
    return best_spk


def attribute_words(
    words: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    exclusive_turns: list[dict[str, Any]] | None = None,
    *,
    max_snap_gap: float = MAX_SNAP_GAP,
) -> list[dict[str, Any]]:
    """Assign each ASR word timestamp to its Pyannote speaker."""
    if not words:
        return []
    primary = exclusive_turns or turns
    default_speaker = turns[0]["speaker"] if turns else segment_tools.DEFAULT_SPEAKER
    last_speaker = default_speaker
    attributed: list[dict[str, Any]] = []
    for raw in words:
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        start = round(float(raw["start"]), 3)
        end = round(max(start, float(raw["end"])), 3)
        spk = _best_speaker_for_span(start, end, primary, max_snap_gap=0.0)
        if spk is None and primary is not turns:
            spk = _best_speaker_for_span(start, end, turns, max_snap_gap=0.0)
        if spk is None:
            spk = _best_speaker_for_span(start, end, primary, max_snap_gap=max_snap_gap)
        if spk is None and primary is not turns:
            spk = _best_speaker_for_span(start, end, turns, max_snap_gap=max_snap_gap)
        if spk is None:
            spk = last_speaker
        last_speaker = spk
        attributed.append({"text": text, "start": start, "end": end, "speaker": spk})
    return attributed


def attribute_segments(
    segments: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    exclusive_turns: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Fallback speaker attribution when ASR returned segments without word timestamps."""
    primary = exclusive_turns or turns
    default_speaker = turns[0]["speaker"] if turns else segment_tools.DEFAULT_SPEAKER
    last_speaker = default_speaker
    out: list[dict[str, Any]] = []
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        spk = (
            _best_speaker_for_span(start, end, primary, max_snap_gap=0.0)
            or _best_speaker_for_span(start, end, turns, max_snap_gap=MAX_SNAP_GAP)
            or last_speaker
        )
        last_speaker = spk
        out.append({**seg, "speaker": spk})
    return segment_tools.normalize(out)


def _intervening_solo_turn(
    speaker: str,
    prev_end: float,
    next_start: float,
    all_words: list[dict[str, Any]],
) -> bool:
    """Whether another speaker spoke strictly between ``prev_end`` and ``next_start``."""
    if next_start <= prev_end + 0.05:
        return False
    return any(
        w["speaker"] != speaker and w["start"] >= prev_end - 0.05 and w["end"] <= next_start + 0.05
        for w in all_words
    )


def words_to_speaker_lines(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build readable per-speaker lines while preserving simultaneous overlapping speakers."""
    if not words:
        return []
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for word in sorted(words, key=lambda w: (float(w["start"]), float(w["end"]))):
        by_speaker[str(word["speaker"])].append(word)

    lines: list[dict[str, Any]] = []
    for speaker, spk_words in by_speaker.items():
        current: list[dict[str, Any]] = []

        def close() -> None:
            if not current:
                return
            text = nemotron.join_words([w["text"] for w in current])
            if text:
                lines.append({
                    "start": round(float(current[0]["start"]), 3),
                    "end": round(max(float(current[-1]["end"]), float(current[0]["start"]) + segment_tools.MIN_SEGMENT_SECONDS), 3),
                    "speaker": speaker,
                    "source": text,
                })
            current.clear()

        for word in spk_words:
            if current:
                last = current[-1]
                span = float(word["end"]) - float(current[0]["start"])
                gap = float(word["start"]) - float(last["end"])
                prospective = nemotron.join_words([*(w["text"] for w in current), word["text"]])
                if (
                    gap > nemotron.LINE_PAUSE
                    or span > nemotron.LINE_MAX
                    or len(prospective) > MAX_LINE_CHARS
                    or (nemotron.SENTENCE_END.search(last["text"]) and float(last["end"]) - float(current[0]["start"]) >= nemotron.SENTENCE_MIN)
                    or _intervening_solo_turn(speaker, float(last["end"]), float(word["start"]), words)
                ):
                    close()
            current.append(word)
        close()
    return segment_tools.normalize(lines)


# ---------------------------------------------------------------------------
# WeSpeaker voice cache, registered character matching, and persistent bank
# ---------------------------------------------------------------------------


def _workspace_dubbing_dir(runtime) -> Path:
    workspace = os.getenv("H3_WORKSPACE_DIR")
    base = Path(workspace) if workspace else Path(runtime.outputs_dir) / ".h3-workspace"
    folder = base.resolve() / "dubbing"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _embedding_cache_path(runtime) -> Path:
    return _workspace_dubbing_dir(runtime) / "wespeaker-cache.json"


def _identity_bank_dir(runtime) -> Path:
    folder = _workspace_dubbing_dir(runtime) / "voice_identities"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def normalize_scope(scope: str | None) -> str:
    cleaned = _SAFE_SCOPE_RE.sub("-", str(scope or "").strip()).strip(".-").lower()
    return cleaned[:64] or DEFAULT_IDENTITY_SCOPE


def identity_bank_path(runtime, scope: str | None = None) -> Path:
    return _identity_bank_dir(runtime) / f"{normalize_scope(scope)}.json"


def load_identity_bank(runtime, scope: str | None = None) -> dict[str, Any]:
    path = identity_bank_path(runtime, scope)
    if not path.is_file():
        return {
            "scope": normalize_scope(scope),
            "model": wespeaker_model_id(),
            "next_index": 1,
            "identities": {},
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("identities"), dict):
            return {
                "scope": normalize_scope(scope),
                "model": str(data.get("model") or wespeaker_model_id()),
                "next_index": max(1, int(data.get("next_index") or 1)),
                "identities": dict(data["identities"]),
            }
    except (OSError, ValueError, TypeError):
        pass
    return {
        "scope": normalize_scope(scope),
        "model": wespeaker_model_id(),
        "next_index": 1,
        "identities": {},
    }


def save_identity_bank(runtime, bank: dict[str, Any], scope: str | None = None) -> Path:
    path = identity_bank_path(runtime, scope or bank.get("scope"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def clear_identity_bank(runtime, scope: str | None = None) -> bool:
    """Remove all enrolled cross-scene voiceprints for ``scope``."""
    with _BANK_LOCK:
        path = identity_bank_path(runtime, scope)
        if path.is_file():
            path.unlink()
            return True
        return False


def list_identity_scopes(runtime) -> list[dict[str, Any]]:
    folder = _identity_bank_dir(runtime)
    scopes: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            identities = data.get("identities") if isinstance(data, dict) else {}
            scopes.append({
                "scope": path.stem,
                "speakers": len(identities) if isinstance(identities, dict) else 0,
                "model": str(data.get("model") or "") if isinstance(data, dict) else "",
            })
        except (OSError, ValueError, TypeError):
            continue
    return scopes


def _load_embedding_cache(runtime) -> dict[str, dict[str, Any]]:
    path = _embedding_cache_path(runtime)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_embedding_cache(runtime, cache: dict[str, dict[str, Any]]) -> None:
    path = _embedding_cache_path(runtime)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def registered_voice_embeddings(
    runtime,
    *,
    voice_group: str = VOICE_GROUP_ALL,
    embedding_model: str = "",
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict[str, dict[str, Any]]:
    """Return ``{preset.key: {"name", "group", "key", "embedding"}}`` for registered character voices."""
    from h3_app.audio import speakers as voice_lib

    model_id = embedding_model or wespeaker_model_id()
    groups = (
        [voice_group]
        if voice_group and voice_group.lower() != "all"
        else voice_lib.list_groups(runtime)
    )
    presets = []
    for grp in groups:
        try:
            presets.extend(voice_lib.list_speakers(runtime, grp))
        except Exception:
            continue
    if not presets:
        return {}

    cache = _load_embedding_cache(runtime)
    pending_presets = []
    pending_keys = []
    result: dict[str, dict[str, Any]] = {}

    for preset in presets:
        try:
            stat = preset.audio.stat()
        except OSError:
            continue
        cache_key = f"{preset.audio.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{model_id}"
        cached = cache.get(cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("embedding"), list) and cached["embedding"]:
            result[preset.key] = {
                "name": preset.name,
                "group": preset.group,
                "key": preset.key,
                "embedding": cached["embedding"],
            }
        else:
            pending_presets.append(preset)
            pending_keys.append(cache_key)

    if pending_presets:
        reply = embed_clips(
            runtime,
            [p.audio for p in pending_presets],
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        embs = list(reply.get("embeddings") or ())
        updated = False
        for preset, cache_key, vec in zip(pending_presets, pending_keys, embs):
            if isinstance(vec, list) and vec:
                cache[cache_key] = {"embedding": vec, "updated": time.time()}
                result[preset.key] = {
                    "name": preset.name,
                    "group": preset.group,
                    "key": preset.key,
                    "embedding": vec,
                }
                updated = True
        if updated:
            _save_embedding_cache(runtime, cache)

    return result


def resolve_speaker_identities(
    cluster_embeddings: dict[str, list[float]],
    *,
    all_clusters: list[str] | None = None,
    registered_voices: dict[str, dict[str, Any]] | None = None,
    bank: dict[str, Any] | None = None,
    embedding_model: str = "",
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    enroll_unmatched: bool = True,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Match diarized clusters against registered character voices, then the persistent scene bank.

    Returns ``(label_map, descriptions, matched_voices, updated_bank)``.
    """
    model_id = embedding_model or wespeaker_model_id()
    label_map: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    matched_voices: dict[str, dict[str, Any]] = {}
    used_names: set[str] = set()

    # 1. Match against registered character voices from the Voice Library.
    reg = registered_voices or {}
    if reg and cluster_embeddings:
        reg_embs = {key: entry["embedding"] for key, entry in reg.items() if entry.get("embedding")}
        reg_matches = optimal_bipartite_match(cluster_embeddings, reg_embs, threshold=threshold)
        for cluster, (preset_key, score) in reg_matches.items():
            entry = reg[preset_key]
            candidate = segment_tools.speaker_id(entry["name"])
            if candidate in used_names:
                candidate = segment_tools.speaker_id(f"{entry['name']} ({entry['group']})")
            used_names.add(candidate)
            label_map[cluster] = candidate
            pct = int(round(score * 100))
            descriptions[candidate] = f"Matched voice: {entry['name']} ({pct}%)"
            matched_voices[candidate] = {
                "name": entry["name"],
                "preset_key": preset_key,
                "group": entry.get("group", "Global"),
                "score": round(score, 3),
                "source": "registered",
            }

    # 2. Match remaining speakers against persistent cross-scene voicebank.
    updated_bank = None
    if bank is not None:
        updated_bank = {
            "scope": str(bank.get("scope") or DEFAULT_IDENTITY_SCOPE),
            "model": model_id,
            "next_index": max(1, int(bank.get("next_index") or 1)),
            "identities": {
                k: dict(v)
                for k, v in (bank.get("identities") or {}).items()
                if isinstance(v, dict) and isinstance(v.get("embedding"), list)
            },
        }
        same_model = str(bank.get("model") or model_id) == model_id
        remaining = {
            cluster: vec
            for cluster, vec in cluster_embeddings.items()
            if cluster not in label_map and vec
        }
        if same_model and remaining and updated_bank["identities"]:
            bank_embs = {
                spk: entry["embedding"]
                for spk, entry in updated_bank["identities"].items()
                if spk not in used_names and entry.get("embedding")
            }
            bank_matches = optimal_bipartite_match(remaining, bank_embs, threshold=threshold)
            for cluster, (persistent_id, score) in bank_matches.items():
                used_names.add(persistent_id)
                label_map[cluster] = persistent_id
                entry = updated_bank["identities"][persistent_id]
                scenes = int(entry.get("scenes") or 1)
                weight = float(min(scenes, 5))
                old_vec = entry["embedding"]
                new_vec = remaining[cluster]
                if len(old_vec) == len(new_vec):
                    blended = l2_normalize([
                        (float(o) * weight + float(n)) / (weight + 1.0)
                        for o, n in zip(old_vec, new_vec)
                    ])
                    if blended:
                        entry["embedding"] = blended
                entry["scenes"] = scenes + 1
                entry["updated"] = time.time()
                pct = int(round(score * 100))
                descriptions[persistent_id] = f"Persistent voice ({pct}% · {entry['scenes']} scenes)"
                matched_voices[persistent_id] = {
                    "name": persistent_id,
                    "score": round(score, 3),
                    "scenes": entry["scenes"],
                    "source": "persistent",
                }

        # 3. Enroll brand-new speakers into the persistent bank with stable next IDs.
        if enroll_unmatched:
            for cluster, vec in remaining.items():
                if cluster in label_map:
                    continue
                while True:
                    new_id = f"speaker{updated_bank['next_index']}"
                    updated_bank["next_index"] += 1
                    if new_id not in used_names and new_id not in updated_bank["identities"]:
                        break
                used_names.add(new_id)
                label_map[cluster] = new_id
                updated_bank["identities"][new_id] = {
                    "embedding": list(vec),
                    "scenes": 1,
                    "updated": time.time(),
                }
                descriptions[new_id] = "New persistent voice enrolled"

    # 4. Ensure any unembedded cluster cannot collide with an already-assigned target ID.
    fallback_idx = (updated_bank["next_index"] if updated_bank else 1)
    for cluster in all_clusters or list(cluster_embeddings):
        if cluster in label_map:
            continue
        if cluster not in used_names:
            label_map[cluster] = cluster
            used_names.add(cluster)
            continue
        while True:
            candidate = f"speaker{fallback_idx}"
            fallback_idx += 1
            if candidate not in used_names and (updated_bank is None or candidate not in updated_bank["identities"]):
                break
        label_map[cluster] = candidate
        used_names.add(candidate)

    return label_map, descriptions, matched_voices, updated_bank


# ---------------------------------------------------------------------------
# Overlap speech separation (SR-CorrNet + WeSpeaker stem matching + ASR)
# ---------------------------------------------------------------------------


def overlap_windows_for(
    overlaps: list[dict[str, Any]],
    activity: dict[str, list[list[float]]],
    duration: float,
) -> list[OverlapWindow]:
    """Expand Pyannote overlap intervals with clean context without introducing extra speakers."""
    if not overlaps or not math.isfinite(duration) or duration <= 0:
        return []
    grouped: dict[tuple[str, ...], list[tuple[float, float, float, float]]] = defaultdict(list)
    for ov in overlaps:
        speakers = tuple(sorted(set(ov.get("speakers") or ())))
        if len(speakers) not in tools_worker.OVERLAP_MODELS:
            continue
        ov_start, ov_end = float(ov["start"]), float(ov["end"])
        if ov_end - ov_start < MIN_OVERLAP_SECONDS:
            continue
        outsiders = [
            (float(span[0]), float(span[1]))
            for spk, spans in activity.items()
            if spk not in speakers
            for span in spans
        ]
        if any(s < ov_end and e > ov_start for s, e in outsiders):
            continue
        left = max([0.0, ov_start - OVERLAP_CONTEXT, *(min(e, ov_start) for s, e in outsiders if s < ov_start)])
        right = min([duration, ov_end + OVERLAP_CONTEXT, *(max(s, ov_end) for s, e in outsiders if e > ov_end)])
        if right - left >= OVERLAP_MIN_WINDOW:
            grouped[speakers].append((left, right, ov_start, ov_end))

    windows: list[OverlapWindow] = []
    for speakers, entries in grouped.items():
        entries.sort()
        merged_groups: list[tuple[float, float, list[tuple[float, float]]]] = []
        for left, right, c_start, c_end in entries:
            if merged_groups and left <= merged_groups[-1][1] and right - merged_groups[-1][0] <= OVERLAP_MAX_WINDOW:
                prev_l, prev_r, cores = merged_groups[-1]
                cores.append((c_start, c_end))
                merged_groups[-1] = (prev_l, max(prev_r, right), cores)
            else:
                merged_groups.append((left, right, [(c_start, c_end)]))
        for left, right, cores in merged_groups:
            if right - left <= OVERLAP_MAX_WINDOW:
                windows.append(OverlapWindow(round(left, 3), round(right, 3), speakers, tuple(sorted(cores))))
            else:
                # Split long overlap spans into <= OVERLAP_MAX_WINDOW chunks centered on core spans.
                cursor = left
                while cursor < right:
                    stop = min(right, cursor + OVERLAP_MAX_WINDOW)
                    sub_cores = tuple(
                        (max(cursor, cs), min(stop, ce))
                        for cs, ce in cores
                        if ce > cursor and cs < stop
                    )
                    if sub_cores and stop - cursor >= OVERLAP_MIN_WINDOW:
                        windows.append(OverlapWindow(round(cursor, 3), round(stop, 3), speakers, sub_cores))
                    if stop >= right:
                        break
                    cursor = max(cursor + 1.0, stop - 2 * OVERLAP_CONTEXT)
    return sorted(windows)


def match_stems_to_speakers(
    window_speakers: tuple[str, ...],
    speaker_embeddings: dict[str, list[float]],
    stem_embeddings: list[list[float] | None],
    *,
    min_similarity: float = STEM_MATCH_MIN_SIM,
    min_margin: float = STEM_MATCH_MARGIN,
) -> dict[str, int]:
    """Match $N$ anonymous SR-CorrNet stems 1-to-1 to the $N$ speakers using WeSpeaker embeddings."""
    n = len(window_speakers)
    if n < 2 or len(stem_embeddings) != n:
        return {}
    if any(not speaker_embeddings.get(spk) for spk in window_speakers):
        return {}
    if any(not emb for emb in stem_embeddings):
        return {}

    sim = [
        [cosine_similarity(stem_embeddings[i], speaker_embeddings[spk]) for spk in window_speakers]
        for i in range(n)
    ]
    ranked = sorted(
        (sum(sim[stem_idx][spk_idx] for stem_idx, spk_idx in enumerate(order)), order)
        for order in permutations(range(n))
    )
    best_total, best_order = ranked[-1]
    second_total = ranked[-2][0] if len(ranked) >= 2 else -1e9
    if best_total - second_total < min_margin:
        return {}

    assignment: dict[str, int] = {}
    for stem_idx, spk_idx in enumerate(best_order):
        score = sim[stem_idx][spk_idx]
        if score >= min_similarity:
            assignment[window_speakers[spk_idx]] = stem_idx
    return assignment if len(assignment) >= 2 else {}


def _transcribe_separated_stems(
    stem_paths: list[str],
    *,
    asr_engine: str,
    language: str,
    cohere_transcript_mode: str,
    runtime,
    free_gpu,
    hf_token: str | None,
    report: Callable[[str], None],
) -> list[list[dict[str, Any]]]:
    if not stem_paths:
        return []
    if asr_engine == "cohere":
        from . import cohere_transcribe

        out: list[list[dict[str, Any]]] = []
        for path in stem_paths:
            check_cancelled()
            try:
                reply = cohere_transcribe.transcribe(
                    runtime,
                    path,
                    language=language,
                    align_words=True,
                    transcript_mode=cohere_transcript_mode,
                    use_vad=False,
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                    report=report,
                )
                out.append(list(reply.get("words") or ()))
            except JobCancelled:
                raise
            except Exception:
                LOG.exception("Cohere transcription of isolated overlap stem failed")
                out.append([])
        return out

    # Default: Qwen3-ASR + ForcedAligner stem batch.
    reply = tools.run(
        "transcribe_stems",
        {"clips": stem_paths, "language": language},
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    return [list(items or ()) for items in (reply.get("words") or ())]


def separate_and_transcribe_overlaps(
    audio: Path,
    base_words: list[dict[str, Any]],
    diar: dict[str, Any],
    *,
    asr_engine: str,
    language: str,
    cohere_transcript_mode: str = "verbatim",
    runtime,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Separate Pyannote-detected overlap windows via SR-CorrNet + WeSpeaker + ASR.

    Returns ``(merged_words, separated_window_count, total_window_count)``.
    """
    duration = float(diar.get("duration") or 0.0)
    overlaps = list(diar.get("overlaps") or ())
    activity = dict(diar.get("activity") or {})
    embeddings = dict(diar.get("embeddings") or {})

    windows = overlap_windows_for(overlaps, activity, duration)
    eligible = [
        win for win in windows
        if all(embeddings.get(spk) for spk in win.speakers)
    ]
    if not eligible:
        return base_words, 0, len(windows)

    separated_words: list[dict[str, Any]] = []
    replaced_cores: list[tuple[float, float]] = []
    separated_count = 0

    with TemporaryDirectory(prefix="h3-diar-overlap-") as tmp:
        scratch = Path(tmp)
        by_count: dict[int, list[OverlapWindow]] = defaultdict(list)
        for win in eligible:
            by_count[len(win.speakers)].append(win)

        for count, group in sorted(by_count.items()):
            for first in range(0, len(group), OVERLAP_WINDOW_BATCH):
                batch = group[first:first + OVERLAP_WINDOW_BATCH]
                window_files: list[tuple[OverlapWindow, str]] = []
                for idx, win in enumerate(batch):
                    check_cancelled()
                    try:
                        samples = read_slice(audio, win.start, win.end)
                        wav_path = write_wav(samples, RATE, scratch / f"ov-{count}-{first + idx}.wav")
                        window_files.append((win, str(wav_path)))
                    except Exception:
                        LOG.exception("Could not slice audio for overlap separation window")
                if not window_files:
                    continue
                try:
                    report(f"Separating {len(window_files)} overlapping speech window(s) ({count} speakers)")
                    sep_reply = tools.run(
                        "separate_overlap",
                        {"speaker_count": count, "windows": [path for _, path in window_files]},
                        runtime,
                        free_gpu=free_gpu,
                        hf_token=hf_token,
                        report=report,
                    )
                    stems_per_window = list(sep_reply.get("stems") or ())
                except JobCancelled:
                    raise
                except Exception:
                    LOG.exception("SR-CorrNet overlap separation failed; keeping mixed ASR words")
                    continue

                # Batch WeSpeaker embedding extraction across all separated stems in this batch.
                valid_entries: list[tuple[OverlapWindow, list[str]]] = []
                flat_stems: list[str] = []
                for (win, _), stems in zip(window_files, stems_per_window):
                    if stems and len(stems) == count:
                        valid_entries.append((win, list(stems)))
                        flat_stems.extend(stems)
                if not valid_entries:
                    continue

                try:
                    emb_reply = embed_clips(
                        runtime,
                        flat_stems,
                        free_gpu=free_gpu,
                        hf_token=hf_token,
                        report=report,
                    )
                    flat_embs = list(emb_reply.get("embeddings") or ())
                except JobCancelled:
                    raise
                except Exception:
                    LOG.exception("WeSpeaker stem embedding failed; keeping mixed ASR words")
                    continue

                # Match stems to speakers and collect verified stems to transcribe.
                cursor = 0
                to_transcribe: list[tuple[OverlapWindow, str, str]] = []
                matched_windows: set[OverlapWindow] = set()
                for win, stems in valid_entries:
                    win_embs = flat_embs[cursor:cursor + count]
                    cursor += count
                    assignment = match_stems_to_speakers(win.speakers, embeddings, win_embs)
                    if not assignment:
                        continue
                    matched_windows.add(win)
                    for speaker, stem_idx in assignment.items():
                        to_transcribe.append((win, speaker, stems[stem_idx]))

                if not to_transcribe:
                    continue

                try:
                    transcribed = _transcribe_separated_stems(
                        [path for _, _, path in to_transcribe],
                        asr_engine=asr_engine,
                        language=language,
                        cohere_transcript_mode=cohere_transcript_mode,
                        runtime=runtime,
                        free_gpu=free_gpu,
                        hf_token=hf_token,
                        report=report,
                    )
                except JobCancelled:
                    raise
                except Exception:
                    LOG.exception("Transcribing isolated overlap stems failed; keeping mixed ASR words")
                    continue

                win_new_words: dict[OverlapWindow, list[dict[str, Any]]] = defaultdict(list)
                for (win, speaker, _), stem_words in zip(to_transcribe, transcribed):
                    for w in stem_words:
                        text = str(w.get("text") or "").strip()
                        if not text:
                            continue
                        w_start = round(win.start + float(w["start"]), 3)
                        w_end = round(min(win.end, win.start + float(w["end"])), 3)
                        if w_end < w_start:
                            w_end = w_start
                        # Keep separated words that fall within the overlap core (with small margin).
                        if any(w_end > cs - 0.15 and w_start < ce + 0.15 for cs, ce in win.core_spans):
                            win_new_words[win].append({
                                "text": text,
                                "start": w_start,
                                "end": w_end,
                                "speaker": speaker,
                            })

                for win in matched_windows:
                    found_for_win = win_new_words.get(win) or []
                    # Require words from at least 2 speakers to replace the mixed overlap region.
                    if len({w["speaker"] for w in found_for_win}) >= 2:
                        separated_words.extend(found_for_win)
                        replaced_cores.extend(win.core_spans)
                        separated_count += 1

    if not replaced_cores:
        return base_words, 0, len(windows)

    # Remove mixed-audio words whose midpoint falls inside a replaced overlap core.
    kept = [
        w for w in base_words
        if not any(
            cs - 0.05 <= 0.5 * (float(w["start"]) + float(w["end"])) <= ce + 0.05
            for cs, ce in replaced_cores
        )
    ]
    merged = sorted([*kept, *separated_words], key=lambda w: (float(w["start"]), float(w["end"]), str(w["speaker"])))
    return merged, separated_count, len(windows)


# ---------------------------------------------------------------------------
# High-level orchestration for transcribe-only ASR models
# ---------------------------------------------------------------------------


def apply_diarization_and_identity(
    audio: str | Path,
    transcript: dict[str, Any],
    *,
    asr_engine: str,
    language: str = "",
    cohere_transcript_mode: str = "verbatim",
    backend: str = DEFAULT_BACKEND,
    separate_overlaps: bool = False,
    match_voices: bool = False,
    voice_group: str = VOICE_GROUP_ALL,
    identity_scope: str = "",
    min_speakers: int = 0,
    max_speakers: int = 0,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    runtime,
    free_gpu,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict[str, Any]:
    """Run speaker diarization (Nemotron 3 Diarization or Pyannote) + optional WeSpeaker identity & overlap separation.

    Expects ``transcript`` with ``segments`` and optionally ``words`` (from Qwen3-ASR + ForcedAligner
    or Cohere Transcribe 2.0). Returns an updated transcript dict with speaker-attributed
    ``segments``, ``words``, ``activity``, ``overlaps``, ``speakers``, and ``diarization`` metadata.
    """
    audio_path = Path(audio)
    resolved_backend = normalize_backend(backend)
    engine_name = backend_label(resolved_backend)
    need_embeddings = bool(match_voices or separate_overlaps)

    raw_diar = diarize(
        runtime,
        audio_path,
        backend=resolved_backend,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        extract_embeddings=need_embeddings,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    if isinstance(raw_diar, dict) and not raw_diar.get("backend"):
        raw_diar = {**raw_diar, "backend": resolved_backend}
    diar = canonicalize_diarization(raw_diar)
    if not diar["turns"]:
        return {
            **transcript,
            "diarization": {
                "revision": REVISION,
                "engine": resolved_backend,
                "diarization_model": diar["diarization_model"],
                "wespeaker": bool(match_voices),
                "speakers_found": 0,
                "overlaps_found": 0,
                "separated_overlaps": 0,
                "matched_voices": {},
                "summary": f"{engine_name} found no speaker turns; kept original transcript.",
            },
        }

    # Optional WeSpeaker identity resolution (registered character voices + persistent scene bank).
    descriptions: dict[str, str] = {}
    matched_voices: dict[str, dict[str, Any]] = {}
    scope = normalize_scope(identity_scope)
    if match_voices and diar["embeddings"]:
        report("Matching voices against registered characters and persistent identity bank (WeSpeaker)")
        reg = registered_voice_embeddings(
            runtime,
            voice_group=voice_group,
            embedding_model=diar["embedding_model"],
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        with _BANK_LOCK:
            bank = load_identity_bank(runtime, scope)
            label_map, descriptions, matched_voices, updated_bank = resolve_speaker_identities(
                diar["embeddings"],
                all_clusters=list(dict.fromkeys(t["speaker"] for t in diar["turns"])),
                registered_voices=reg,
                bank=bank,
                embedding_model=diar["embedding_model"],
                threshold=match_threshold,
            )
            if updated_bank is not None:
                save_identity_bank(runtime, updated_bank, scope)
        if label_map:
            diar = remap_diarization(diar, label_map)

    raw_words = list(transcript.get("words") or ())
    separated_overlaps = 0
    overlap_windows_total = 0

    if raw_words:
        attributed_words = attribute_words(raw_words, diar["turns"], diar["exclusive_turns"])
        if separate_overlaps and diar["overlaps"]:
            attributed_words, separated_overlaps, overlap_windows_total = separate_and_transcribe_overlaps(
                audio_path,
                attributed_words,
                diar,
                asr_engine=asr_engine,
                language=language or str(transcript.get("language") or ""),
                cohere_transcript_mode=cohere_transcript_mode,
                runtime=runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
        segments = words_to_speaker_lines(attributed_words)
    else:
        attributed_words = []
        segments = attribute_segments(list(transcript.get("segments") or ()), diar["turns"], diar["exclusive_turns"])

    if not segments:
        segments = list(transcript.get("segments") or ())

    speaker_order = list(dict.fromkeys(seg["speaker"] for seg in segments))
    speakers_map = {
        spk: descriptions.get(spk, "")
        for spk in speaker_order
    }

    overlap_count = len(diar["overlaps"])
    reg_matched = sum(1 for v in matched_voices.values() if v.get("source") == "registered")
    pers_matched = sum(1 for v in matched_voices.values() if v.get("source") == "persistent")
    parts = [f"{engine_name} detected {len(speaker_order)} speaker(s)"]
    if overlap_count:
        if separate_overlaps:
            parts.append(f"{overlap_count} overlap(s) ({separated_overlaps}/{overlap_windows_total} separated)")
        else:
            parts.append(f"{overlap_count} overlap(s)")
    if match_voices:
        id_bits = []
        if reg_matched:
            id_bits.append(f"{reg_matched} registered character match(es)")
        if pers_matched:
            id_bits.append(f"{pers_matched} persistent cross-scene match(es)")
        parts.append("WeSpeaker: " + (", ".join(id_bits) if id_bits else f"enrolled in '{scope}'"))
    summary = " · ".join(parts) + "."

    updated = {
        **transcript,
        "segments": segments,
        "speakers": speakers_map,
        "activity": diar["activity"],
        "overlaps": diar["overlaps"],
        "diarization": {
            "revision": REVISION,
            "engine": resolved_backend,
            "diarization_model": diar["diarization_model"],
            "embedding_model": diar["embedding_model"] if need_embeddings else "",
            "wespeaker": bool(match_voices),
            "identity_scope": scope if match_voices else "",
            "voice_group": voice_group if match_voices else "",
            "speakers_found": len(speaker_order),
            "overlaps_found": overlap_count,
            "separated_overlaps": separated_overlaps,
            "overlap_windows": overlap_windows_total,
            "matched_voices": matched_voices,
            "summary": summary,
        },
    }
    if attributed_words:
        updated["words"] = attributed_words
    return updated


__all__ = [
    "BACKEND_LABELS",
    "BACKEND_NEMOTRON",
    "BACKENDS",
    "DEFAULT_BACKEND",
    "DEFAULT_IDENTITY_SCOPE",
    "DEFAULT_MATCH_THRESHOLD",
    "FAMILY",
    "LABEL",
    "OverlapWindow",
    "REVISION",
    "VOICE_GROUP_ALL",
    "apply_diarization_and_identity",
    "attribute_segments",
    "attribute_words",
    "backend_label",
    "canonicalize_diarization",
    "clear_identity_bank",
    "cosine_similarity",
    "diarize",
    "embed_clips",
    "identity_bank_path",
    "list_identity_scopes",
    "load_identity_bank",
    "match_stems_to_speakers",
    "normalize_backend",
    "normalize_scope",
    "optimal_bipartite_match",
    "ACTIVITY_GAP",
    "MAX_SPEAKER_EMBED_SECONDS",
    "MIN_EMBEDDING_SECONDS",
    "MIN_OVERLAP_SECONDS",
    "MIN_TURN_SECONDS",
    "NEMOTRON_DIARIZATION_MODEL_ID",
    "NEMOTRON_FRAME_SECONDS",
    "NEMOTRON_OFFLINE_MAX_SECONDS",
    "SAMPLE_RATE",
    "WESPEAKER_MODEL_ID",
    "derive_exclusive_turns",
    "derive_exclusive_turns_from_logits",
    "detect_overlaps",
    "diarization_model_id",
    "merge_intervals",
    "models_root",
    "nemotron_diarization_model_id",
    "normalize_turns",
    "overlap_windows_for",
    "parse_nemotron_segments",
    "registered_voice_embeddings",
    "solo_spans_for",
    "speaker_activity",
    "wespeaker_model_id",
    "release_for_job",
    "remap_diarization",
    "resolve_speaker_identities",
    "run",
    "save_identity_bank",
    "separate_and_transcribe_overlaps",
    "stop",
    "words_to_speaker_lines",
]
