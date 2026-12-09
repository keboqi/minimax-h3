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
BACKEND_PYANNOTE = "pyannote"
BACKENDS = (BACKEND_NEMOTRON, BACKEND_PYANNOTE)
DEFAULT_BACKEND = BACKEND_NEMOTRON

NEMOTRON_DIARIZATION_MODEL_ID = "nvidia/Nemotron-3-Diarization"
DIARIZATION_MODEL_ID = "pyannote/speaker-diarization-community-1"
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
    cleaned = str(value or DEFAULT_BACKEND).strip().lower()
    if cleaned in {"nemotron", "nemotron3", "nemotron-3", "nemotron-3-diarization", "sortformer"}:
        return BACKEND_NEMOTRON
    if cleaned in {"pyannote", "pyannote-community-1", "community-1"}:
        return BACKEND_PYANNOTE
    return DEFAULT_BACKEND


def nemotron_diarization_model_id(explicit: str = "") -> str:
    return (
        str(explicit or "").strip()
        or os.getenv("H3_NEMOTRON_DIARIZATION_MODEL", "").strip()
        or NEMOTRON_DIARIZATION_MODEL_ID
    )


def diarization_model_id(explicit: str = "", *, backend: str = DEFAULT_BACKEND) -> str:
    if normalize_backend(backend) == BACKEND_NEMOTRON:
        return nemotron_diarization_model_id(explicit)
    return str(explicit or "").strip() or os.getenv("H3_PYANNOTE_DIARIZATION_MODEL", "").strip() or DIARIZATION_MODEL_ID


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


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class Worker:
    def __init__(self, models_dir: Path):
        self.root = models_root(models_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.root / "hf"))
        self.models: dict[str, object] = {}

    @property
    def loaded(self) -> list[str]:
        return sorted(self.models)

    def progress(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)
        report = getattr(self, "_report", None)
        if report is not None:
            report(message)

    @staticmethod
    def torch():
        import torch

        return torch

    def device(self):
        torch = self.torch()
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def unload(self, model: str | None = None) -> None:
        for name in [model] if model else list(self.models):
            self.models.pop(name, None)
        gc.collect()
        if self.torch().cuda.is_available():
            self.torch().cuda.empty_cache()

    def _load_audio(self, path: Path):
        import librosa
        import numpy as np
        import soundfile

        samples, rate = soundfile.read(str(path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if rate != SAMPLE_RATE and len(samples) > 0:
            samples = librosa.resample(samples, orig_sr=rate, target_sr=SAMPLE_RATE)
        return np.ascontiguousarray(samples, dtype=np.float32)

    def dtype(self):
        torch = self.torch()
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def _nemotron(self, model_id: str, token: str | None = None):
        key = f"nemotron_diar:{model_id}"
        if key in self.models:
            return self.models[key]
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        self.progress(f"Loading or downloading Nemotron 3 Diarization ({model_id})")
        auth = token or os.getenv("HF_TOKEN") or None
        kwargs: dict[str, Any] = {}
        if auth:
            kwargs["token"] = auth
        processor = AutoProcessor.from_pretrained(model_id, **kwargs)
        model = AutoModelForAudioFrameClassification.from_pretrained(
            model_id,
            dtype=self.dtype(),
            **kwargs,
        ).to(self.device()).eval()
        pair = (processor, model)
        self.models[key] = pair
        return pair

    def _nemotron_streaming_logits(self, processor, model, samples):
        torch = self.torch()
        processor.set_streaming_mode("low_latency")
        sr = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", SAMPLE_RATE) or SAMPLE_RATE)

        chunks = []
        first_len = int(processor.num_samples_first_audio_chunk)
        chunks.append((samples[:first_len], True, len(samples) <= first_len))
        if len(samples) > first_len:
            mel_frame_idx = int(processor.num_mel_frames_per_step)
            start_idx = int(processor.audio_chunk_start(mel_frame_idx))
            step_samples = int(processor.num_samples_per_audio_chunk)
            while start_idx + step_samples <= len(samples):
                chunks.append((samples[start_idx:start_idx + step_samples], False, False))
                mel_frame_idx += int(processor.num_mel_frames_per_step)
                start_idx = int(processor.audio_chunk_start(mel_frame_idx))
            if start_idx < len(samples):
                chunks.append((samples[start_idx:], False, True))
            else:
                last_audio, last_first, _ = chunks[-1]
                chunks[-1] = (last_audio, last_first, True)

        speaker_cache = None
        parts = []
        total = len(chunks)
        with torch.inference_mode():
            for idx, (chunk_audio, is_first, is_last) in enumerate(chunks, 1):
                if total > 1 and (idx == 1 or idx == total or idx % 10 == 0):
                    self.progress(f"Diarizing audio chunk {idx}/{total} with Nemotron 3 Diarization")
                call_kwargs: dict[str, Any] = {
                    "sampling_rate": sr,
                    "is_streaming": True,
                    "is_first_audio_chunk": is_first,
                }
                if is_last:
                    call_kwargs["is_last_audio_chunk"] = True
                inputs = processor(chunk_audio, **call_kwargs).to(model.device, dtype=model.dtype)
                outputs = model(**inputs, speaker_cache=speaker_cache)
                parts.append(outputs.logits.detach().float().cpu())
                speaker_cache = outputs.speaker_cache
        return torch.cat(parts, dim=1)

    def _diarize_nemotron(
        self,
        samples,
        duration: float,
        model_id: str,
        *,
        token: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        processor, model = self._nemotron(model_id, token=token)
        sr = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", SAMPLE_RATE) or SAMPLE_RATE)
        torch = self.torch()
        self.progress("Detecting speakers and overlaps with Nemotron 3 Diarization")

        use_streaming = duration > NEMOTRON_OFFLINE_MAX_SECONDS and hasattr(processor, "set_streaming_mode")
        logits_cpu = None
        attention_mask = None
        if not use_streaming:
            try:
                inputs = processor(samples, sampling_rate=sr).to(model.device, dtype=model.dtype)
                with torch.inference_mode():
                    logits = model(**inputs).logits
                logits_cpu = logits.detach().float().cpu()
                mask = inputs.get("attention_mask") if hasattr(inputs, "get") else getattr(inputs, "attention_mask", None)
                attention_mask = mask.detach().cpu() if mask is not None else None
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and hasattr(processor, "set_streaming_mode"):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    use_streaming = True
                else:
                    raise

        if use_streaming:
            logits_cpu = self._nemotron_streaming_logits(processor, model, samples)
            attention_mask = None

        raw_segments = processor.extract_speaker_dict(logits_cpu, attention_mask)[0]
        turns = parse_nemotron_segments(raw_segments, duration=duration)
        logits_2d = logits_cpu[0].numpy() if logits_cpu is not None and logits_cpu.ndim == 3 else None
        exclusive_turns = derive_exclusive_turns_from_logits(turns, logits_2d)
        return turns, exclusive_turns

    def _pyannote(self, model_id: str, token: str | None = None):
        key = f"pyannote:{model_id}"
        if key in self.models:
            return self.models[key]
        from pyannote.audio import Pipeline

        self.progress(f"Loading or downloading Pyannote diarization ({model_id})")
        auth = token or os.getenv("HF_TOKEN") or None
        try:
            try:
                pipe = Pipeline.from_pretrained(model_id, token=auth)
            except TypeError:
                pipe = Pipeline.from_pretrained(model_id, use_auth_token=auth)
        except Exception as exc:
            raise RuntimeError(_gated_hint(model_id, exc)) from exc
        if pipe is None:
            raise RuntimeError(_gated_hint(model_id, RuntimeError("Pipeline.from_pretrained returned None")))
        pipe.to(self.device())
        self.models[key] = pipe
        return pipe

    def _wespeaker(self, model_id: str, token: str | None = None):
        key = f"wespeaker:{model_id}"
        if key in self.models:
            return self.models[key]
        from pyannote.audio import Inference, Model

        self.progress(f"Loading or downloading WeSpeaker embedding model ({model_id})")
        auth = token or os.getenv("HF_TOKEN") or None
        try:
            try:
                model = Model.from_pretrained(model_id, token=auth)
            except TypeError:
                model = Model.from_pretrained(model_id, use_auth_token=auth)
        except Exception as exc:
            raise RuntimeError(_gated_hint(model_id, exc)) from exc
        if model is None:
            raise RuntimeError(_gated_hint(model_id, RuntimeError("Model.from_pretrained returned None")))
        inference = Inference(model, window="whole")
        inference.to(self.device())
        self.models[key] = inference
        return inference

    def _embed_waveform(self, inference, samples) -> list[float] | None:
        import numpy as np

        if len(samples) < int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE):
            return None
        if not np.isfinite(samples).all():
            return None
        if float(np.sqrt(np.mean(samples ** 2))) < 1e-4:
            return None
        torch = self.torch()
        waveform = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            emb = inference({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            return None
        return _l2_normalize(arr.tolist())

    def _extract_speaker_embeddings(
        self,
        samples,
        turns: list[dict[str, Any]],
        overlaps: list[dict[str, Any]],
        inference,
    ) -> dict[str, list[float]]:
        import numpy as np

        speakers = list(dict.fromkeys(t["speaker"] for t in turns))
        embeddings: dict[str, list[float]] = {}
        for speaker in speakers:
            # Prefer clean solo spans so cross-talk never contaminates a speaker's voiceprint.
            spans = solo_spans_for(turns, speaker, overlaps, min_duration=MIN_EMBEDDING_SECONDS)
            if not spans:
                spans = [
                    (float(t["start"]), float(t["end"]))
                    for t in turns
                    if t["speaker"] == speaker and float(t["end"]) - float(t["start"]) >= MIN_EMBEDDING_SECONDS
                ]
            if not spans:
                # Last resort for very short speakers: take their longest turn.
                own = [(float(t["start"]), float(t["end"])) for t in turns if t["speaker"] == speaker]
                if own:
                    best = max(own, key=lambda pair: pair[1] - pair[0])
                    if best[1] - best[0] >= 0.25:
                        spans = [best]
            # Sort longest-first and cap total embedded duration per speaker.
            spans.sort(key=lambda pair: -(pair[1] - pair[0]))
            vecs: list[tuple[np.ndarray, float]] = []
            budget = MAX_SPEAKER_EMBED_SECONDS
            for start, end in spans:
                if budget <= 0:
                    break
                seg_end = min(end, start + budget)
                a = max(0, int(round(start * SAMPLE_RATE)))
                b = min(len(samples), int(round(seg_end * SAMPLE_RATE)))
                chunk = samples[a:b]
                if len(chunk) < int(0.25 * SAMPLE_RATE):
                    continue
                if len(chunk) < int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE):
                    chunk = np.pad(chunk, (0, int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE) - len(chunk)))
                vec = self._embed_waveform(inference, chunk)
                if vec is not None:
                    weight = max(0.25, (b - a) / SAMPLE_RATE)
                    vecs.append((np.asarray(vec, dtype=np.float32), weight))
                    budget -= weight
            if vecs:
                total_w = sum(w for _, w in vecs)
                centroid = sum(v * w for v, w in vecs) / max(total_w, 1e-6)
                normed = _l2_normalize(centroid.tolist())
                if normed is not None:
                    embeddings[speaker] = normed
        return embeddings

    @staticmethod
    def _annotation_to_turns(annotation, duration: float) -> list[dict[str, Any]]:
        if annotation is None:
            return []
        raw: list[dict[str, Any]] = []
        for turn, _track, speaker in annotation.itertracks(yield_label=True):
            raw.append({"start": float(turn.start), "end": float(turn.end), "speaker": str(speaker)})
        return normalize_turns(raw, duration=duration)

    def diarize(self, request: dict[str, Any]) -> dict[str, Any]:
        audio_path = Path(str(request["audio"]))
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found for diarization: {audio_path}")

        backend = normalize_backend(request.get("backend"))
        d_model = diarization_model_id(str(request.get("diarization_model") or ""), backend=backend)
        w_model = wespeaker_model_id(str(request.get("wespeaker_model") or ""))
        token = str(request.get("hf_token") or "").strip() or None
        extract_embeddings = bool(request.get("extract_embeddings", True))

        self.progress(
            "Loading audio for Nemotron 3 Diarization"
            if backend == BACKEND_NEMOTRON
            else "Loading audio for Pyannote speaker diarization"
        )
        samples = self._load_audio(audio_path)
        duration = len(samples) / SAMPLE_RATE
        if len(samples) == 0:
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

        if backend == BACKEND_NEMOTRON:
            turns, exclusive_turns = self._diarize_nemotron(samples, duration, d_model, token=token)
        else:
            pipe = self._pyannote(d_model, token=token)
            self.progress("Detecting speakers and overlaps with Pyannote")
            kwargs: dict[str, Any] = {}
            min_spk = int(request.get("min_speakers") or 0)
            max_spk = int(request.get("max_speakers") or 0)
            if min_spk > 0:
                kwargs["min_speakers"] = min_spk
            if max_spk > 0:
                kwargs["max_speakers"] = max(max_spk, min_spk) if min_spk > 0 else max_spk

            torch = self.torch()
            waveform = torch.from_numpy(samples).unsqueeze(0)
            with torch.inference_mode():
                output = pipe({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)

            # pyannote.audio 4.x returns DiarizeOutput; 3.x returns Annotation directly.
            if hasattr(output, "speaker_diarization"):
                full_ann = output.speaker_diarization
                excl_ann = getattr(output, "exclusive_speaker_diarization", None)
            else:
                full_ann = output
                excl_ann = None

            turns = self._annotation_to_turns(full_ann, duration)
            exclusive_turns = (
                self._annotation_to_turns(excl_ann, duration)
                if excl_ann is not None
                else derive_exclusive_turns(turns)
            )
        overlaps = detect_overlaps(turns)
        activity = speaker_activity(turns)

        embeddings: dict[str, list[float]] = {}
        if extract_embeddings and turns:
            inference = self._wespeaker(w_model, token=token)
            self.progress("Extracting WeSpeaker voice embeddings")
            embeddings = self._extract_speaker_embeddings(samples, turns, overlaps, inference)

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

    def embed_clips(self, request: dict[str, Any]) -> dict[str, Any]:
        import numpy as np

        w_model = wespeaker_model_id(str(request.get("wespeaker_model") or ""))
        token = str(request.get("hf_token") or "").strip() or None
        clips = list(request.get("clips") or [])
        if not clips:
            return {"embeddings": [], "model": w_model}

        inference = self._wespeaker(w_model, token=token)
        self.progress(f"Extracting WeSpeaker embeddings for {len(clips)} voice clip(s)")
        out: list[list[float] | None] = []
        for clip in clips:
            try:
                if isinstance(clip, dict):
                    path = Path(str(clip["path"]))
                    start = clip.get("start")
                    end = clip.get("end")
                else:
                    path = Path(str(clip))
                    start = end = None
                if not path.is_file():
                    out.append(None)
                    continue
                samples = self._load_audio(path)
                if start is not None or end is not None:
                    a = max(0, int(round(float(start or 0.0) * SAMPLE_RATE)))
                    b = min(len(samples), int(round(float(end) * SAMPLE_RATE))) if end is not None else len(samples)
                    samples = samples[a:b]
                if 0 < len(samples) < int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE):
                    samples = np.pad(samples, (0, int(MIN_EMBEDDING_SECONDS * SAMPLE_RATE) - len(samples)))
                out.append(self._embed_waveform(inference, samples))
            except Exception:
                traceback.print_exc()
                out.append(None)
        return {"embeddings": out, "model": w_model}

    def handle(self, request: dict[str, Any], *, emit=None) -> dict[str, Any]:
        self._report = emit
        op = request.get("op")
        if op == "diarize":
            return self.diarize(request)
        if op == "embed_clips":
            return self.embed_clips(request)
        if op == "unload":
            self.unload(request.get("model"))
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown diarization worker request: {op!r}")


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.workers.protocol import serve_worker

    serve_worker(Worker, models_dir, requests, replies)


if __name__ == "__main__":
    # The isolated interpreter launches this file by path (`h3_app/dubbing/diarization_worker.py`).
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Usage: {sys.argv[0]} serve <models_dir>")
