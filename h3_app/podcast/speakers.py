"""Shared speaker preset binding, 24 kHz mono silence-trimmed conditioning, and Haru render_card builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Callable
import wave

import numpy as np

from h3_app import audio_tools
from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.audio import voice_design as shared_voice_design
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

from .schema import ANCHOR_SECONDS, PREV_TAIL_SECONDS, SAMPLE_RATE_NATIVE

MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 180.0  # 3 minutes


@dataclass(frozen=True)
class PreparedReference:
    wav_path: Path
    original_seconds: float
    trimmed_seconds: float
    lead_trimmed_s: float
    trail_trimmed_s: float
    sample_rate: int = SAMPLE_RATE_NATIVE
    channels: int = 1


def _load_mono_24k(source: Path) -> np.ndarray:
    """Decode any supported audio clip into float32 mono at 24 kHz without relying on ffmpeg for plain WAV."""
    if source.suffix.lower() == ".wav":
        try:
            samples, rate = pcm.decode_wav(source.read_bytes(), keep_channels=False)
            if rate != SAMPLE_RATE_NATIVE:
                samples = pcm.resample_audio(samples, rate, SAMPLE_RATE_NATIVE)
            return np.asarray(samples, dtype=np.float32).reshape(-1)
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="podcast-ref-") as tmp:
        wav_24k = pcm.extract_mono_wav(source, Path(tmp) / "mono_24k.wav", sample_rate=SAMPLE_RATE_NATIVE)
        samples, _rate = pcm.decode_wav(wav_24k.read_bytes(), keep_channels=False)
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def prepare_haru_reference(source_path: str | Path, target_wav: str | Path) -> PreparedReference:
    """Auto-strip leading/trailing silence, enforce 3 s–3 min single-speaker duration, and write 24 kHz mono WAV."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Reference audio file not found: {src}")

    samples = _load_mono_24k(src)
    orig_sec = len(samples) / float(SAMPLE_RATE_NATIVE)
    if len(samples) == 0:
        raise H3Error("The uploaded reference clip contains no audio.")

    silent = pcm.silent_frames(samples, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
    frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
    voiced_indices = np.flatnonzero(~silent)
    if len(voiced_indices) == 0:
        raise H3Error("The reference clip is silent after noise gating; provide clear speech (3 s–3 min).")

    pad_frames = max(1, int(round(0.06 / pcm.FRAME_SECONDS)))
    start_frame = max(0, int(voiced_indices[0]) - pad_frames)
    end_frame = min(len(silent), int(voiced_indices[-1]) + 1 + pad_frames)

    start_sample = start_frame * frame_len
    end_sample = min(len(samples), end_frame * frame_len)
    trimmed = samples[start_sample:end_sample]

    lead_trimmed = start_sample / float(SAMPLE_RATE_NATIVE)
    trail_trimmed = max(0.0, (len(samples) - end_sample) / float(SAMPLE_RATE_NATIVE))
    trimmed_sec = len(trimmed) / float(SAMPLE_RATE_NATIVE)

    if trimmed_sec < MIN_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too short after trimming silence ({trimmed_sec:.2f} s). "
            f"Haru requires between {MIN_REFERENCE_SECONDS:.0f} s and 3 minutes of clean single-speaker audio."
        )
    if trimmed_sec > MAX_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too long ({trimmed_sec:.1f} s). "
            "Haru reference streams must be between 3 seconds and 3 minutes."
        )

    out_path = pcm.write_wav(trimmed, SAMPLE_RATE_NATIVE, Path(target_wav))
    return PreparedReference(
        wav_path=out_path,
        original_seconds=round(orig_sec, 3),
        trimmed_seconds=round(trimmed_sec, 3),
        lead_trimmed_s=round(lead_trimmed, 3),
        trail_trimmed_s=round(trail_trimmed, 3),
        sample_rate=SAMPLE_RATE_NATIVE,
        channels=1,
    )


def build_scene_reference_chain(
    preset_wav: str | Path,
    prev_scene_wav: str | Path | None,
    target_wav: str | Path,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> Path:
    """Build `[<=20 s Shared Preset Anchor] + [3.5 s tail of Scene k-1]` at 24 kHz mono for ripple-safe continuity."""
    anchor_samples = _load_mono_24k(Path(preset_wav))
    max_anchor = int(round(anchor_seconds * SAMPLE_RATE_NATIVE))
    if len(anchor_samples) > max_anchor:
        anchor_samples = anchor_samples[:max_anchor]

    parts = [anchor_samples]
    if prev_scene_wav is not None and Path(prev_scene_wav).is_file():
        prev_samples = _load_mono_24k(Path(prev_scene_wav))
        if len(prev_samples) > 0:
            # Trim trailing mutual PAD silence so the 3.5s tail captures actual recent voice prosody.
            silent = pcm.silent_frames(prev_samples, SAMPLE_RATE_NATIVE, below_peak_db=35.0)
            voiced = np.flatnonzero(~silent)
            if len(voiced) > 0:
                frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
                voiced_end = min(len(prev_samples), (int(voiced[-1]) + 3) * frame_len)
                prev_samples = prev_samples[:voiced_end]
            tail_len = int(round(tail_seconds * SAMPLE_RATE_NATIVE))
            tail = prev_samples[-tail_len:] if len(prev_samples) > tail_len else prev_samples
            if len(tail) > 0:
                # Tiny 20 ms room-tone splice between preset anchor and previous-scene tail.
                gap = np.zeros(int(0.02 * SAMPLE_RATE_NATIVE), dtype=np.float32)
                parts.extend([gap, tail])

    chained = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return pcm.write_wav(chained, SAMPLE_RATE_NATIVE, Path(target_wav))


def list_shared_presets(runtime: RuntimeConfig) -> list[dict[str, Any]]:
    """Read the repository's existing speaker preset store shared across Drama 3, Soundstage, and Podcast."""
    out: list[dict[str, Any]] = []
    for group in shared_speakers.list_groups(runtime):
        for preset in shared_speakers.list_speakers(runtime, group):
            dur = _probe_duration_seconds(preset.audio)
            out.append({
                "key": preset.key,
                "name": preset.name,
                "group": preset.group,
                "description": preset.description,
                "transcript": preset.transcript,
                "duration_s": round(dur, 2) if dur is not None else None,
                "valid_for_haru": dur is not None and MIN_REFERENCE_SECONDS <= dur <= MAX_REFERENCE_SECONDS,
            })
    return out


def _probe_duration_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                return (wf.getnframes() / float(rate)) if rate else None
        except Exception:
            pass
    try:
        samples = _load_mono_24k(path)
        return len(samples) / float(SAMPLE_RATE_NATIVE)
    except Exception:
        return None


def save_uploaded_preset(
    name: str,
    upload_path: str | Path,
    runtime: RuntimeConfig,
    *,
    transcript: str = "",
    description: str = "",
    group: str = "Podcast",
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Validate, trim silence, resample to 24 kHz mono, and save into the shared speaker preset registry."""
    with tempfile.TemporaryDirectory(prefix="podcast-upload-") as tmp:
        prepared = prepare_haru_reference(upload_path, Path(tmp) / "reference_24k.wav")
        effective_transcript = str(transcript or "").strip() or (
            f"Reference voice sample for {name} ({prepared.trimmed_seconds:.1f}s, 24 kHz mono)."
        )
        preset = shared_speakers.save_speaker(
            name=name,
            audio=prepared.wav_path,
            transcript=effective_transcript,
            runtime=runtime,
            description=description,
            group=group,
        )
    return preset, prepared


def design_and_save_preset(
    name: str,
    description: str,
    preview_text: str,
    runtime: RuntimeConfig,
    *,
    engine: str = shared_voice_design.ENGINE_QWEN,
    language: str = "Auto",
    group: str = "Podcast",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    unload_after: bool = True,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Synthesize a voice via the repo's Voice Design engine, save into shared presets, and unload worker VRAM."""
    try:
        candidates = shared_voice_design.design_voice_candidates(
            description=description,
            preview_text=preview_text,
            runtime=runtime,
            engine=engine,
            language=language,
            count=1,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        best = next((c for c in candidates if c.audio_path is not None and c.audio_path.is_file()), None)
        if best is None:
            err = next((c.error for c in candidates if c.error), "Voice Design returned no audio.")
            raise H3Error(err)
        preset, prepared = save_uploaded_preset(
            name=name,
            upload_path=best.audio_path,
            runtime=runtime,
            transcript=best.transcript or preview_text,
            description=description,
            group=group,
        )
        return preset, prepared
    finally:
        # Step 2 VRAM lifecycle: unload Voice Design worker once preset WAV(s) are cached to disk.
        if unload_after:
            audio_tools.stop()


def resolve_preset_audio(preset_key: str, runtime: RuntimeConfig) -> Path:
    """Resolve a shared preset key to its audio file path on disk."""
    if not str(preset_key or "").strip():
        raise H3Error("Bind a speaker preset for both Host A and Host B before rendering.")
    preset = shared_speakers.load_speaker(preset_key, runtime)
    return preset.audio


def compile_render_card(
    host_cfg: dict[str, Any],
    *,
    partner_name: str,
    situation: str,
    is_first_speaker: bool,
    director_tweak: str = "",
) -> dict[str, Any]:
    """Build Haru's `render_card` combining persona metadata and scene-specific beat cues."""
    name = host_cfg.get("name") or "Host"
    gender = host_cfg.get("gender") or ""
    style = host_cfg.get("speaking_style") or ""
    backchannels = host_cfg.get("backchannels") or []
    turn_directive = (
        "You speak FIRST at frame 0 to open this beat cleanly."
        if is_first_speaker
        else f"You LISTEN first at frame 0 while {partner_name} opens; do not speak over frame 0, then react naturally."
    )
    tweak_line = f"\nDirector note: {director_tweak.strip()}" if director_tweak.strip() else ""
    persona = f"Name: {name}"
    if gender:
        persona += f" ({gender})"
    if style:
        persona += f". Style: {style}"
    if backchannels:
        persona += f" Natural backchannels: {', '.join(backchannels)}."

    situation_text = f"{turn_directive}\n{situation.strip()}{tweak_line}".strip()
    instructions = (
        f"You are the speaker described below having a live spoken podcast conversation with {partner_name}.\n"
        f"[Persona]\n{persona}\n"
        f"[Name]\n{name}\n"
        + (f"[Voice]\n{gender}\n" if gender else "")
        + (f"[Backchannels]\n{', '.join(backchannels)}\n" if backchannels else "")
        + f"[Relationship]\nCo-host on a conversational podcast with {partner_name}.\n"
        + f"[Situation]\n{situation_text}"
    )

    return {
        "name": name,
        "partner": partner_name,
        "persona": persona,
        "situation": situation_text,
        "instructions": instructions,
        "is_first_speaker": is_first_speaker,
        "backchannels": list(backchannels),
    }
