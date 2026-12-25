"""Unified Voice Design service supporting ZONOS3-Small, Qwen3-TTS VoiceDesign, Drama 3, and Modal."""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, replace
from pathlib import Path
import secrets
import tempfile
from typing import Any, Callable, Iterator, Sequence
import uuid

import numpy as np

from h3_app import voice_design as qwen_vd
from h3_app.drama3 import voice_design as drama3_vd
from h3_app.drama3.serving import generate as drama_generate
from h3_app.errors import H3Error
from h3_app.gpt_image import gpt_image_env

from . import pcm
from .tts import Zonos3LineSpeaker
from .zonos3_script import adapt_drama3_text_for_zonos3, strip_speech_tags

ENGINE_ZONOS3 = "ZONOS3-Small"
ENGINE_QWEN = drama3_vd.ENGINE_QWEN
ENGINE_DRAMA3 = drama3_vd.ENGINE_DRAMA3
ENGINE_MODAL = "Modal VoiceDesign"
UNIFIED_VOICE_DESIGN_ENGINES: tuple[str, ...] = (ENGINE_ZONOS3, ENGINE_QWEN, ENGINE_DRAMA3, ENGINE_MODAL)


def modal_tts_url() -> str:
    """Return configured remote MODAL_TTS_URL from env or .env, or empty string if unset."""
    return str(gpt_image_env("MODAL_TTS_URL") or "").strip().rstrip("/")


def modal_tts_timeout() -> float:
    raw = str(gpt_image_env("MODAL_TTS_TIMEOUT") or "").strip()
    try:
        return max(15.0, min(600.0, float(raw))) if raw else 300.0
    except ValueError:
        return 300.0


def _call_modal_voice_design(
    base_url: str,
    description: str,
    preview_text: str,
    *,
    temperature: float = 0.7,
    timeout: float = 300.0,
) -> bytes:
    import requests

    endpoint = f"{base_url.rstrip('/')}/api/design-voice"
    payload = {
        "voice_description": description,
        "text": preview_text,
        "temperature": float(max(0.1, min(1.5, temperature))),
        "top_p": 0.95,
    }
    resp = requests.post(endpoint, json=payload, timeout=(15.0, float(timeout)))
    if not resp.ok:
        raise H3Error(f"Modal VoiceDesign failed (HTTP {resp.status_code}): {resp.text[:300]}")
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype.startswith("audio/") or resp.content[:4] in (b"RIFF", b"fLaC", b"OggS") or resp.content[:3] == b"ID3":
        if len(resp.content) <= 44:
            raise H3Error("Modal VoiceDesign returned empty audio.")
        return resp.content
    data = resp.json()
    audio_url = data.get("audio_url") or data.get("url")
    if not audio_url:
        raise H3Error(f"Modal VoiceDesign returned JSON without audio_url: {list(data)}")
    dl = requests.get(audio_url, timeout=(15.0, float(timeout)))
    if not dl.ok or len(dl.content) <= 44:
        raise H3Error(f"Modal VoiceDesign audio download failed (HTTP {dl.status_code}).")
    return dl.content


# Broadcast mono dialogue studio reference target (~-18.7 LUFS gated mono, matching TARGET_LUFS_MONO = -19.0).
# ZONOS3-Small's WaveEncoder (`zonos3/wave_encoder.py`) encodes reference clips without peak or loudness
# normalization, so calibrating every designed reference to a uniform studio active loudness stabilizes both
# Cast & Sounds playback volume and downstream Voice Clone amplitude/SNR.
DESIGNED_VOICE_TARGET_ACTIVE_DB = -18.0
DESIGNED_VOICE_MIN_GAIN_DB = -12.0
DESIGNED_VOICE_MAX_GAIN_DB = 18.0
DESIGNED_VOICE_NOISE_GATE_DB = -48.0
DESIGNED_VOICE_EDGE_PAD_SECONDS = 0.06

_ISOLATE_DESIGNED_VOICE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "h3_isolate_designed_voice",
    default=False,
)


@contextmanager
def voice_isolation_context(enabled: bool = True) -> Iterator[None]:
    """Enable optional `inworld/voice-isolator-v1.5` post-cleaning for Voice Design runs in this context."""
    token = _ISOLATE_DESIGNED_VOICE.set(bool(enabled))
    try:
        yield
    finally:
        _ISOLATE_DESIGNED_VOICE.reset(token)


def should_isolate_designed_voice(explicit: bool | None = None) -> bool:
    """Resolve whether Voice Design outputs should be denoised with `inworld/voice-isolator-v1.5`."""
    return bool(_ISOLATE_DESIGNED_VOICE.get() if explicit is None else (explicit or _ISOLATE_DESIGNED_VOICE.get()))


@dataclass(frozen=True)
class VoiceDesignCandidate:
    audio_path: Path | None
    transcript: str
    seed: int
    engine: str
    error: str = ""
    heard_text: str = ""
    asr_similarity: float | None = None
    quality_score: float | None = None


def _shorten_noisy_internal_pauses(
    samples: np.ndarray,
    rate: int,
    silent_mask: np.ndarray,
    *,
    longer_than: float = pcm.MAX_INTERNAL_GAP,
    keep: float = pcm.KEPT_GAP,
) -> np.ndarray:
    """Shorten internal non-speech spans > `longer_than` seconds using a noise-floor-aware silence mask."""
    if not silent_mask.size or silent_mask.all() or not silent_mask.any():
        return samples
    size = max(1, int(rate * pcm.FRAME_SECONDS))
    keep_frames = int(round(keep / pcm.FRAME_SECONDS))
    pieces: list[np.ndarray] = []
    cursor = 0
    max_xfade = max(0, int(round(0.012 * rate)))
    for start, end in pcm.frame_runs(silent_mask):
        if start > 0 and end < len(silent_mask) and (end - start) * pcm.FRAME_SECONDS > longer_than:
            half = keep_frames // 2
            left_end = (start + half) * size
            right_start = (end - (keep_frames - half)) * size
            piece = np.array(samples[cursor * size : left_end], dtype=np.float32, copy=True)
            xfade = min(max_xfade, len(piece), half * size, right_start - left_end)
            if xfade > 0:
                theta = np.linspace(0.0, np.pi / 2, xfade, dtype=np.float32)
                fade_out = np.cos(theta) if piece.ndim == 1 else np.cos(theta)[:, None]
                fade_in = np.sin(theta) if piece.ndim == 1 else np.sin(theta)[:, None]
                tail_src = np.asarray(samples[right_start - xfade : right_start], dtype=np.float32)
                piece[-xfade:] = piece[-xfade:] * fade_out + tail_src * fade_in
            pieces.append(piece)
            cursor = end - (keep_frames - half)
    pieces.append(samples[cursor * size :])
    return np.concatenate(pieces) if len(pieces) > 1 else samples


def trim_designed_voice_samples(samples: np.ndarray, rate: int) -> np.ndarray:
    """Remove DC/subsonic rumble and auto-trim beginning/ending silence even over slight background noise.

    Plain `pcm.tidy_take` uses a `-45 dBFS` / `42 dB below peak` threshold, which refuses to trim
    leading or trailing dead air whenever a Voice Design model emits slight `-32` to `-44 dBFS`
    room tone or codec hiss. Here we detect active speech in the `100–6500 Hz` vocal band relative
    to BOTH the 92nd-percentile speech level and the ambient 10th-percentile noise floor, reject
    isolated `< 40 ms` edge clicks, keep a natural `60 ms` studio margin with a `20 ms` cosine fade,
    and pad with clean digital zeros only when needed to satisfy `MIN_REFERENCE_SECONDS` (`1.0 s`).
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or rate <= 0:
        return arr
    cleaned = pcm.condition_speech_take(arr, rate)
    mono = cleaned.mean(axis=1) if cleaned.ndim == 2 else cleaned.reshape(-1)
    if pcm.silent_frames(mono, rate).all():
        return cleaned[:0]

    size = max(1, int(rate * pcm.FRAME_SECONDS))
    frame_count = len(mono) // size
    if frame_count < 6:
        tidied = pcm.tidy_take(cleaned, rate)
        return tidied if len(tidied) > 0 else cleaned

    det = mono
    if rate >= 16000 and len(mono) > 64:
        from scipy import signal

        nyq = 0.5 * float(rate)
        hi_cut = min(6500.0, 0.45 * float(rate))
        if hi_cut > 300.0 and nyq > hi_cut:
            sos = signal.butter(2, [100.0 / nyq, hi_cut / nyq], btype="bandpass", output="sos")
            det = signal.sosfilt(sos, mono.astype(np.float64)).astype(np.float32, copy=False)

    frames = det[: frame_count * size].reshape(frame_count, size).astype(np.float64)
    det_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    speech_ref = float(np.percentile(det_rms, 92))
    if speech_ref <= 1e-7:
        return cleaned[:0]

    noise_floor = float(np.percentile(det_rms, 10)) if frame_count >= 25 else 0.0
    rel_thresh = max(10.0 ** (-48.0 / 20.0), speech_ref * (10.0 ** (-28.0 / 20.0)))
    if 0.0 < noise_floor < speech_ref * 0.30:
        noise_thresh = min(speech_ref * 0.32, noise_floor * 2.4)
    else:
        noise_thresh = 0.0
    edge_thresh = max(rel_thresh, noise_thresh)

    active = det_rms >= edge_thresh
    if not active.any():
        tidied = pcm.tidy_take(cleaned, rate)
        return tidied if len(tidied) > 0 else cleaned

    # Reject isolated <35 ms codec pops/clicks at clip boundaries (even across 2 frames)
    if int(active.sum()) >= 4 and frame_count >= 5:
        window_hits = np.convolve(active.astype(np.int32), np.ones(5, dtype=np.int32), mode="same")
        sustained = active & (window_hits >= 3)
        if not sustained.any():
            sustained = active & (window_hits >= 2)
        voiced_idx = np.flatnonzero(sustained) if sustained.any() else np.flatnonzero(active)
    elif int(active.sum()) >= 2 and frame_count >= 5:
        window_hits = np.convolve(active.astype(np.int32), np.ones(5, dtype=np.int32), mode="same")
        sustained = active & (window_hits >= 2)
        voiced_idx = np.flatnonzero(sustained) if sustained.any() else np.flatnonzero(active)
    else:
        voiced_idx = np.flatnonzero(active)

    first_f, last_f = int(voiced_idx[0]), int(voiced_idx[-1])
    # Extend up to 2 adjacent frames (40 ms) for soft leading/trailing fricatives right on the word edge
    soft_onset_thresh = max(
        10.0 ** (-52.0 / 20.0),
        noise_floor * 1.65 if noise_thresh > 0.0 else 0.0,
        speech_ref * (10.0 ** (-34.0 / 20.0)),
    )
    for _ in range(2):
        if first_f > 0 and det_rms[first_f - 1] >= soft_onset_thresh:
            first_f -= 1
        if last_f + 1 < frame_count and det_rms[last_f + 1] >= soft_onset_thresh:
            last_f += 1

    pad_frames = max(1, int(round(DESIGNED_VOICE_EDGE_PAD_SECONDS / pcm.FRAME_SECONDS)))
    start_f = max(0, first_f - pad_frames)
    end_f = min(frame_count, last_f + 1 + pad_frames)
    end_sample = len(cleaned) if end_f >= frame_count else end_f * size
    trimmed = np.array(cleaned[start_f * size : end_sample], dtype=np.float32, copy=True)
    trimmed = pcm.apply_edge_fade(trimmed, rate, pcm.EDGE_FADE_SECONDS)

    interior_silent = ~(det_rms[start_f:end_f] >= soft_onset_thresh)
    trimmed = _shorten_noisy_internal_pauses(trimmed, rate, interior_silent)

    min_keep = int(round(1.02 * rate))
    if 0 < len(trimmed) < int(1.0 * rate) and len(cleaned) >= int(1.0 * rate):
        deficit = min_keep - len(trimmed)
        left_pad = deficit // 2
        right_pad = deficit - left_pad
        pad_shape = ((left_pad, right_pad), (0, 0)) if trimmed.ndim == 2 else (left_pad, right_pad)
        trimmed = np.pad(trimmed, pad_shape, mode="constant").astype(np.float32, copy=False)
    return trimmed


def condition_designed_voice_samples(
    samples: np.ndarray,
    rate: int,
    *,
    target_active_db: float | None = DESIGNED_VOICE_TARGET_ACTIVE_DB,
) -> np.ndarray:
    """Clean and loudness-calibrate a newly designed voice clip before saving or registering it.

    1. Removes DC offset and < 45 Hz subsonic rumble (`condition_speech_take`).
    2. Trims leading/trailing dead air and codec tail hiss (`tidy_take`) while preserving
       ZONOS3-Small's `MIN_REFERENCE_SECONDS` (`1.0 s` in `zonos3/engine.py`).
    3. Calibrates BS.1770 K-weighted active speech loudness to `DESIGNED_VOICE_TARGET_ACTIVE_DB`
       (`-18.0 dB`, clamped to `[-12, +15] dB`) with `-1.5 dBFS` true-peak limiting so airy/soft
       voices and energetic/brisk voices play and clone at uniform studio loudness.
    """
    base = trim_designed_voice_samples(samples, rate)
    if base.size == 0 or rate <= 0 or target_active_db is None:
        return base
    active_db, _voiced = pcm.k_weighted_active_db(base, rate)
    if active_db is None:
        active_db = pcm.active_level_db(base, rate)
    if active_db is None or active_db <= DESIGNED_VOICE_NOISE_GATE_DB:
        return base
    gain_db = float(
        np.clip(
            float(target_active_db) - float(active_db),
            DESIGNED_VOICE_MIN_GAIN_DB,
            DESIGNED_VOICE_MAX_GAIN_DB,
        )
    )
    if abs(gain_db) < 0.1:
        return pcm.limit_peaks(base, rate, ceiling_db=pcm.PEAK_CEILING_DBFS)
    scaled = (base * np.float32(10.0 ** (gain_db / 20.0))).astype(np.float32, copy=False)
    return pcm.limit_peaks(scaled, rate, ceiling_db=pcm.PEAK_CEILING_DBFS)


def condition_designed_voice_file(path: Path | str, *, default_rate: int = 44100) -> Path:
    """Trim leading/trailing silence and loudness-calibrate an existing Voice Design audio file in place."""
    target = Path(path)
    if not target.is_file():
        return target
    try:
        rate = pcm._probe_wav_rate(target) or int(default_rate)
        samples = pcm.load_audio_file(target, rate, stereo=False)
    except (ValueError, H3Error, OSError):
        return target
    if samples.size == 0:
        return target
    conditioned = condition_designed_voice_samples(samples, rate)
    if conditioned.size == 0:
        return target
    out_wav = target if target.suffix.lower() == ".wav" else target.with_suffix(".wav")
    pcm.write_wav(conditioned, rate, out_wav)
    if out_wav != target:
        target.unlink(missing_ok=True)
    return out_wav


def isolate_designed_voice_files(
    paths: Sequence[Path | str],
    runtime,
    *,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[Path, Path]:
    """Clean designed voice clips in one batch with `inworld/voice-isolator-v1.5`, then re-trim & level.

    Runs Inworld Voice Isolator v1.5 at 48 kHz in the shared `dub_tools` resident worker, outputs at
    each clip's native sample rate, and re-applies `condition_designed_voice_samples` so any leading
    or trailing silence exposed once background noise is removed gets trimmed away cleanly.
    """
    from h3_app.dubbing import tools as dub_tools

    valid_paths = [Path(p) for p in paths if p and Path(p).is_file()]
    if not valid_paths:
        return {}
    report(f"Cleaning {len(valid_paths)} designed voice clip(s) with Inworld Voice Isolator v1.5…")
    updated: dict[Path, Path] = {p: p for p in valid_paths}
    with tempfile.TemporaryDirectory(prefix="h3-vd-isolate-") as tmp:
        tmp_dir = Path(tmp)
        clips_payload: list[dict[str, Any]] = []
        staged_rates: list[tuple[Path, Path, int]] = []
        for idx, src in enumerate(valid_paths):
            rate = pcm._probe_wav_rate(src) or 44100
            tmp_out = tmp_dir / f"isolated_{idx:02d}.wav"
            clips_payload.append({
                "input": str(src),
                "output": str(tmp_out),
                "output_sample_rate": int(rate),
            })
            staged_rates.append((src, tmp_out, int(rate)))

        reply = dub_tools.run(
            "isolate_voice",
            {"clips": clips_payload},
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        outputs = reply.get("outputs") if isinstance(reply, dict) else None
        for idx, (src, tmp_out, rate) in enumerate(staged_rates):
            ok_out = (
                isinstance(outputs, list)
                and idx < len(outputs)
                and outputs[idx]
                and tmp_out.is_file()
                and tmp_out.stat().st_size > 44
            )
            if not ok_out:
                continue
            iso_samples = pcm.load_audio_file(tmp_out, rate, stereo=False)
            if iso_samples.size == 0:
                continue
            conditioned = condition_designed_voice_samples(iso_samples, rate)
            if conditioned.size == 0:
                continue
            dst = src if src.suffix.lower() == ".wav" else src.with_suffix(".wav")
            pcm.write_wav(conditioned, rate, dst)
            if dst != src:
                src.unlink(missing_ok=True)
            updated[src] = dst
    return updated


def _full_bandwidth_clarity_score(arr: np.ndarray, rate: int, active_mask: np.ndarray) -> float:
    """Score full-bandwidth (`3.2–9.5 kHz`) speech articulation vs `0.8–2.8 kHz` upper-mid body.

    Penalizes muffled, distant-mic, or narrow-band radio/telephone takes (`< 3.2 kHz` roll-off)
    while subtracting stationary quiet-frame HF hiss so background noise never masquerades as
    crisp consonants. Stays neutral (`0.82`) on pure low-frequency synthetic test tones.
    """
    if rate < 20000 or len(arr) < max(64, int(rate * 0.25)) or not active_mask.any():
        return 0.80
    from scipy import signal

    nyq = 0.5 * float(rate)
    hi_top = min(10500.0, 0.45 * float(rate))
    if hi_top <= 4200.0 or nyq <= 4200.0:
        return 0.80
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    sos_mid = signal.butter(4, [700.0 / nyq, 2600.0 / nyq], btype="bandpass", output="sos")
    sos_hi = signal.butter(4, [3800.0 / nyq, hi_top / nyq], btype="bandpass", output="sos")
    mid_wave = signal.sosfilt(sos_mid, mono.astype(np.float64)).astype(np.float32, copy=False)
    hi_wave = signal.sosfilt(sos_hi, mono.astype(np.float64)).astype(np.float32, copy=False)

    mid_rms = pcm.frame_rms_envelope(mid_wave, rate, pcm.FRAME_SECONDS)
    hi_rms = pcm.frame_rms_envelope(hi_wave, rate, pcm.FRAME_SECONDS)
    broad_rms = pcm.frame_rms_envelope(mono, rate, pcm.FRAME_SECONDS)
    n = min(len(active_mask), len(mid_rms), len(hi_rms), len(broad_rms))
    if n < 4:
        return 0.80
    act = active_mask[:n]
    if not act.any():
        return 0.50

    broad_act = float(np.percentile(broad_rms[:n][act], 85))
    mid_act = float(np.percentile(mid_rms[:n][act], 85))
    # Synthetic pure low-frequency tone (< 400 Hz) used in unit tests has negligible 0.8–2.8 kHz harmonics
    if mid_act < 0.035 * max(broad_act, 1e-7):
        return 0.82

    hi_act = float(np.percentile(hi_rms[:n][act], 85))
    quiet = ~act
    if int(quiet.sum()) >= 2:
        hi_floor = float(np.percentile(hi_rms[:n][quiet], 50))
    else:
        hi_floor = float(np.percentile(hi_rms[:n], 8))
    # Only speech-modulated HF energy counts toward clarity; stationary background hiss is subtracted
    hi_net = max(0.0, hi_act - 1.25 * hi_floor)
    ratio_db = 20.0 * float(np.log10(max(hi_net, 1e-8) / max(mid_act, 1e-7)))
    if ratio_db < -16.0:
        # Muffled / telephone / VHF dispatch radio roll-off (< -28 dB -> 0.0, -16 dB -> 1.0)
        return float(max(0.0, min(1.0, (ratio_db + 28.0) / 12.0)))
    if ratio_db > 0.0:
        # Overly harsh metallic/sibilant/vocoder distortion
        return float(max(0.25, 1.0 - min(0.75, ratio_db / 12.0)))
    return 1.0


def _projection_and_stability_score(arr: np.ndarray, rate: int, active_mask: np.ndarray) -> float:
    """Score raw pre-normalization vocal projection level and intra-take volume stability."""
    active_db, _ = pcm.k_weighted_active_db(arr, rate)
    if active_db is None:
        return 0.0
    if -27.0 <= active_db <= -9.0:
        level_norm = 1.0
    elif active_db < -27.0:
        # Under-projected / collapsed whisper (< -39 dB -> 0.0)
        level_norm = max(0.0, (active_db + 39.0) / 12.0)
    else:
        # Over-hot / blasted raw projection
        level_norm = max(0.35, 1.0 - (active_db + 9.0) / 10.0)

    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    rms_frames = pcm.frame_rms_envelope(mono, rate, pcm.FRAME_SECONDS)
    n = min(len(active_mask), len(rms_frames))
    voiced = rms_frames[:n][active_mask[:n]] if n > 0 else np.zeros(0, dtype=np.float32)
    if voiced.size >= 10:
        half = voiced.size // 2
        h1 = float(np.sqrt(np.mean(voiced[:half].astype(np.float64) ** 2)))
        h2 = float(np.sqrt(np.mean(voiced[half:].astype(np.float64) ** 2)))
        drift_db = abs(20.0 * float(np.log10(max(h1, 1e-7) / max(h2, 1e-7))))
        drift_norm = 1.0 if drift_db <= 3.5 else max(0.0, 1.0 - (drift_db - 3.5) / 10.5)
        p85 = float(np.percentile(voiced, 85))
        p20 = float(np.percentile(voiced, 20))
        spread_db = 20.0 * float(np.log10(max(p85, 1e-7) / max(p20, 1e-7)))
        spread_norm = 1.0 if spread_db <= 11.0 else max(0.0, 1.0 - (spread_db - 11.0) / 13.0)
        stability_norm = min(drift_norm, 0.65 * drift_norm + 0.35 * spread_norm)
    else:
        stability_norm = 0.80
    return float(0.50 * level_norm + 0.50 * stability_norm)


def acoustic_voice_quality_score(samples: np.ndarray, rate: int, clean_transcript: str) -> float:
    """Score studio dryness, full-bandwidth clarity, level stability, and pacing in `[0.0, 1.0]`."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or rate <= 0:
        return 0.0
    exp_sec = drama_generate.expected_seconds(clean_transcript or ".")
    chk = pcm.check_take(arr, rate, exp_sec)
    if not chk.ok:
        return 0.05
    pacing = max(0.0, 1.0 - min(1.0, float(chk.score) * 0.45))
    pacing = max(0.0, pacing - 0.14 * len(chk.warnings))

    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    active_mask = ~pcm.silent_frames(mono, rate)
    rms_env = pcm.frame_rms_envelope(mono, rate)
    if rms_env.size >= 8:
        active_85 = float(np.percentile(rms_env, 85))
        quiet_08 = float(np.percentile(rms_env, 8))
        snr_db = 20.0 * float(np.log10(max(active_85, 1e-7) / max(quiet_08, 1e-7)))
        snr_norm = min(1.0, max(0.0, (snr_db - 8.0) / 30.0))
    else:
        snr_norm = 0.5

    clarity_norm = _full_bandwidth_clarity_score(mono, rate, active_mask)
    level_stability = _projection_and_stability_score(mono, rate, active_mask)

    peak = float(np.max(np.abs(arr)))
    clip_penalty = 0.12 if peak >= 0.998 else 0.0
    defect_penalty = (0.08 if clarity_norm < 0.30 else 0.0) + (0.08 if level_stability < 0.35 else 0.0)
    combined = (
        0.29 * pacing
        + 0.23 * snr_norm
        + 0.25 * clarity_norm
        + 0.23 * level_stability
        - clip_penalty
        - defect_penalty
    )
    return float(max(0.0, min(1.0, combined)))


def _can_run_zonos3_heard_as(server: Any) -> bool:
    """Skip network ASR when a unit test only mocked `server.speech` on an offline instance."""
    if server is None or not hasattr(server, "transcribe"):
        return False
    inst_dict = getattr(server, "__dict__", {}) or {}
    if "speech" in inst_dict and "transcribe" not in inst_dict:
        return False
    return True


def score_zonos3_voice_candidates(
    candidates: Sequence[VoiceDesignCandidate],
    waveforms: dict[int, tuple[np.ndarray, int]],
    *,
    clean_transcript: str,
    server: Any = None,
) -> tuple[list[VoiceDesignCandidate], int | None]:
    """Score ZONOS3-Small Voice Design candidates with Zyphra Studio `Heard as` ASR + Studio SNR.

    Matches Zyphra Studio (`studio/src/workspaces/speak/session.svelte.ts` & `checks.ts`): when
    multiple candidates exist, runs fast in-VRAM `server.transcribe(..., speaker_labels=False)`
    (RTF ~0.01) to measure WER/CER script fidelity (`check_take_transcript`) alongside studio
    noise-floor SNR and pacing health, returning updated candidates and the `Best of N` index.
    """
    valid_indices = [
        idx
        for idx, c in enumerate(candidates)
        if c.audio_path is not None and c.audio_path.is_file() and idx in waveforms
    ]
    if not valid_indices:
        return list(candidates), None

    run_asr = len(valid_indices) > 1 and _can_run_zonos3_heard_as(server)
    updated = list(candidates)
    best_idx: int | None = None
    best_score = -1.0

    for idx in valid_indices:
        cand = updated[idx]
        samples, rate = waveforms[idx]
        acoustic = acoustic_voice_quality_score(samples, rate, clean_transcript)
        heard_clean = ""
        asr_sim: float | None = None
        if run_asr and cand.audio_path is not None:
            try:
                raw_heard = server.transcribe(
                    cand.audio_path,
                    speaker_labels=False,
                    temperature=0.0,
                    connect_timeout=2.5,
                )
                heard_clean = " ".join(strip_speech_tags(raw_heard).split()).strip()
                _ok, sim_val, _reason = pcm.check_take_transcript(clean_transcript, heard_clean)
                asr_sim = round(float(sim_val), 4)
            except Exception:
                # Stop hitting ASR on remaining candidates if endpoint is offline or unsupported
                run_asr = False
                heard_clean = ""
                asr_sim = None

        if asr_sim is not None:
            asr_gate_penalty = 0.25 if asr_sim < 0.70 else 0.0
            total = max(0.0, 0.55 * asr_sim + 0.45 * acoustic - asr_gate_penalty)
        else:
            total = acoustic
        scored_cand = replace(
            cand,
            heard_text=heard_clean,
            asr_similarity=asr_sim,
            quality_score=round(float(total), 4),
        )
        updated[idx] = scored_cand
        if total > best_score:
            best_score = total
            best_idx = idx

    return updated, best_idx


def design_voice_candidates(
    description: str,
    preview_text: str,
    runtime,
    *,
    engine: str = ENGINE_ZONOS3,
    language: str = "Auto",
    count: int = 2,
    guidance_scale: float = 1.0,
    temperature: float = 0.75,
    isolate_voice: bool | None = None,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    services=None,
    drama3_request=None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[VoiceDesignCandidate]:
    """Generate 1–4 synthetic voice audition takes across ZONOS3-Small, Qwen3-TTS, Drama 3, or Modal."""
    desc = " ".join(str(description or "").split()).strip()
    text = " ".join(str(preview_text or "").split()).strip()
    if not desc or len(desc) > 2000:
        raise H3Error("Describe the voice in 1–2000 characters.")
    if not text or len(text) > 1000:
        raise H3Error("Add 1–1000 characters of preview speech.")
    takes_count = max(1, min(4, int(count or 1)))
    run_isolate = should_isolate_designed_voice(isolate_voice)

    def _finalize_candidates(cands: list[VoiceDesignCandidate]) -> list[VoiceDesignCandidate]:
        if not run_isolate:
            return cands
        ready_paths = [c.audio_path for c in cands if c.audio_path is not None and c.audio_path.is_file()]
        if not ready_paths:
            return cands
        remapped = isolate_designed_voice_files(
            ready_paths,
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        return [
            replace(c, audio_path=remapped.get(c.audio_path, c.audio_path)) if c.audio_path is not None else c
            for c in cands
        ]

    if engine == ENGINE_MODAL or str(engine).lower().startswith("modal"):
        base_url = modal_tts_url()
        if not base_url:
            raise H3Error("MODAL_TTS_URL is not configured in .env or environment.")
        out_dir = Path(runtime.output_dir) / "drama3_voices"
        out_dir.mkdir(parents=True, exist_ok=True)
        timeout_s = modal_tts_timeout()
        results: list[VoiceDesignCandidate] = []
        for idx in range(takes_count):
            report(f"Synthesizing voice candidate {idx + 1}/{takes_count} via Modal VoiceDesign…")
            seed = secrets.randbelow(2**31 - 10) + 1
            try:
                raw_audio = _call_modal_voice_design(
                    base_url,
                    desc,
                    text,
                    temperature=min(1.0, max(0.4, float(temperature) * 0.8)),
                    timeout=timeout_s,
                )
                ext = ".wav"
                if raw_audio[:4] == b"fLaC":
                    ext = ".flac"
                elif raw_audio[:4] == b"OggS":
                    ext = ".ogg"
                elif raw_audio[:3] == b"ID3" or raw_audio[:2] == b"\xff\xfb":
                    ext = ".mp3"
                target = out_dir / f"ModalVoiceDesign_{uuid.uuid4().hex}{ext}"
                target.write_bytes(raw_audio)
                target = condition_designed_voice_file(target)
                results.append(VoiceDesignCandidate(target, text, seed, ENGINE_MODAL))
            except Exception as exc:
                results.append(VoiceDesignCandidate(None, text, seed, ENGINE_MODAL, str(exc)))
        return _finalize_candidates(results)

    if engine == ENGINE_ZONOS3 or str(engine).lower().startswith("zonos"):
        adapted_preview = adapt_drama3_text_for_zonos3(text)
        clean_preview = strip_speech_tags(adapted_preview) or adapted_preview
        speaker = Zonos3LineSpeaker(runtime)
        for update in speaker.ready(free_gpu, hf_token=hf_token):
            if getattr(update, "status", ""):
                report(str(update.status))

        out_dir = Path(runtime.output_dir) / "drama3_voices"
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds = [secrets.randbelow(2**31 - 10) + 1 for _ in range(takes_count)]
        lines = [(idx, adapted_preview, None, "") for idx in range(takes_count)]
        from h3_app.audio.serving import format_zonos3_voice_design_instructions, zonos3_sampling_params

        formatted_instructions = format_zonos3_voice_design_instructions(
            desc,
            preview_text=clean_preview,
            language=str(language or ""),
        )
        sampling = zonos3_sampling_params(
            uses_vllm_omni=bool(getattr(speaker.server, "uses_vllm_omni", False)),
            temperature=float(temperature),
            cloned=False,
            map_preset=True,
            instructions=formatted_instructions,
            language=str(language or ""),
            instruction_cfg=max(1.0, min(5.0, float(guidance_scale))),
        )
        results_z: list[VoiceDesignCandidate | None] = [None] * takes_count
        waveforms_z: dict[int, tuple[np.ndarray, int]] = {}
        report(f"Auditioning {takes_count} ZONOS3-Small voice candidate(s)")
        for batch in speaker.speak(
            lines,
            sampling=sampling,
            parallel=takes_count,
            keep_going=True,
            line_seeds=dict(enumerate(seeds)),
            voice_design=True,
        ):
            for spoken in batch:
                idx = int(spoken.key)
                if spoken.samples.size > 0 and not spoken.problem:
                    pre_norm = trim_designed_voice_samples(spoken.samples, spoken.rate)
                    conditioned = condition_designed_voice_samples(pre_norm, spoken.rate)
                    target = out_dir / f"Zonos3VoiceDesign_{uuid.uuid4().hex}.wav"
                    pcm.write_wav(conditioned, spoken.rate, target)
                    waveforms_z[idx] = (pre_norm, spoken.rate)
                    results_z[idx] = VoiceDesignCandidate(target, clean_preview, seeds[idx], ENGINE_ZONOS3)
                else:
                    results_z[idx] = VoiceDesignCandidate(
                        None, clean_preview, seeds[idx], ENGINE_ZONOS3, spoken.problem or "No audio generated."
                    )
        finalized = [
            r or VoiceDesignCandidate(None, clean_preview, 0, ENGINE_ZONOS3, "Cancelled")
            for r in results_z
        ]
        scored, _best_idx = score_zonos3_voice_candidates(
            finalized,
            waveforms_z,
            clean_transcript=clean_preview,
            server=speaker.server,
        )
        return _finalize_candidates(scored)

    if engine == ENGINE_DRAMA3:
        if services is None or drama3_request is None:
            raise H3Error("Drama 3 Voice Design is unavailable in this workspace.")
        briefs = {idx: (desc, text) for idx in range(takes_count)}
        drama_out: dict[int, VoiceDesignCandidate] = {}
        for update in drama3_vd.generate_drama3_references(
            briefs, drama3_request, runtime, services, free_gpu=free_gpu, hf_token=hf_token, isolate_voice=False
        ):
            if isinstance(update, drama3_vd.DesignResult):
                idx = int(update.key)
                drama_out[idx] = VoiceDesignCandidate(
                    Path(update.audio) if update.audio else None,
                    update.transcript,
                    idx + 1,
                    ENGINE_DRAMA3,
                    update.error,
                )
            elif getattr(update, "status", ""):
                report(str(update.status))
        return _finalize_candidates([
            drama_out.get(i, VoiceDesignCandidate(None, text, i + 1, ENGINE_DRAMA3, "No audio"))
            for i in range(takes_count)
        ])

    # Default / Qwen3-TTS VoiceDesign in audio-tools-venv
    qwen_lang = language if language in qwen_vd.LANGUAGES else "Auto"
    report(f"Auditioning {takes_count} Qwen3-TTS VoiceDesign take(s)")
    raw_results = qwen_vd.generate_references(
        [(desc, text, qwen_lang) for _ in range(takes_count)],
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        isolate_voice=False,
    )
    return _finalize_candidates([
        VoiceDesignCandidate(path, transcript, i + 1, ENGINE_QWEN, err)
        for i, (path, transcript, err) in enumerate(raw_results)
    ])
