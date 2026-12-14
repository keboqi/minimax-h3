"""Step 4 (Isolated Stem Alignment + Track 3 SFX) and Step 5 (4-Bus Mixdown, Overlap ASS, Export Bundle)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable
import zipfile

import numpy as np

from h3_app.audio import pcm
from h3_app.audio import sfx as audio_sfx
from h3_app.audio import transcribe as audio_transcribe
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.media_tools import run_media_process

from . import haru_serving
from . import sfx_policy
from .schema import (
    EXPORT_SAMPLE_RATES,
    FRAME_SAMPLES,
    SAMPLE_RATE_NATIVE,
    atomic_write_json,
    compute_timeline,
    estimate_scene_samples,
    file_signature,
    file_signature_matches,
    mix_sources,
    path_lock,
    resolve_project_file,
    resolve_scene_index,
    scene_stems_signature_matches,
)
from .speakers import _highpass_speech, equal_power_gains, load_mono_24k, resolve_scene_language, rms

MP3_CACHE_DIR = ".mp3_cache"
MP3_MONO_BITRATE = "128k"
MP3_STEREO_BITRATE = "192k"
MASTER = "podcast_master_stereo"
MIX_TRACKS = {
    "track_1_host_a": MP3_MONO_BITRATE,
    "track_2_host_b": MP3_MONO_BITRATE,
    "track_3_sfx": MP3_STEREO_BITRATE,
    "track_4_music": MP3_STEREO_BITRATE,
    MASTER: MP3_STEREO_BITRATE,
}

_CJK_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_FALLBACK_WORD_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\s\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+"
)
_CJK_PUNCT_NO_SPACE = frozenset("，。！？、；：（）【】《》“”‘’—…·")


def _needs_space_between(prev_tok: str, next_tok: str) -> bool:
    if not prev_tok or not next_tok:
        return False
    last_ch = prev_tok[-1]
    first_ch = next_tok[0]
    if first_ch in ".,!?;:)]}" or first_ch in _CJK_PUNCT_NO_SPACE:
        return False
    if last_ch in "([{" or last_ch in _CJK_PUNCT_NO_SPACE:
        return False
    if _CJK_TOKEN_RE.match(last_ch) and _CJK_TOKEN_RE.match(first_ch):
        return False
    return True


def _join_tokens_naturally(tokens: list[str]) -> str:
    out: list[str] = []
    for tok in tokens:
        s = str(tok or "").strip()
        if not s:
            continue
        if out and _needs_space_between(out[-1], s):
            out.append(" ")
        out.append(s)
    return "".join(out)


def _display_width(text: str) -> float:
    w = 0.0
    for ch in text:
        w += 1.8 if _CJK_TOKEN_RE.match(ch) else 1.0
    return w


def _polish_vocal_stem(samples: np.ndarray, *, rate: int = SAMPLE_RATE_NATIVE) -> np.ndarray:
    """Clean VibeVoice vocal stems with a 75 Hz high-pass filter and subtle soft room-tone expander."""
    arr = _highpass_speech(samples, rate=rate, cutoff_hz=75.0)
    if len(arr) < int(0.1 * rate):
        return arr
    # Soft expander: gently attenuate sustained VibeVoice idle room tone (< 0.011 RMS) by ~-10 dB
    # with 150 ms smoothing so natural breaths and quiet consonants stay untouched.
    hop = max(1, int(round(0.02 * rate)))
    n_frames = int(math.ceil(len(arr) / float(hop)))
    padded = np.pad(arr, (0, n_frames * hop - len(arr)))
    frame_rms = np.sqrt(np.mean(padded.reshape(n_frames, hop) ** 2, axis=1))
    peak = float(np.max(frame_rms)) if len(frame_rms) else 0.0
    if peak < 0.015:
        return arr
    floor_thresh = min(0.011, peak * 0.08)
    # Continuous soft curve between floor_thresh*0.4 and floor_thresh -> gain in [0.32, 1.0].
    lo = max(1e-5, floor_thresh * 0.4)
    ratio = np.clip((frame_rms - lo) / max(1e-5, floor_thresh - lo), 0.0, 1.0)
    frame_gain = (0.32 + 0.68 * ratio).astype(np.float32)
    if n_frames >= 7:
        kernel = np.hanning(7).astype(np.float32)
        kernel /= float(np.sum(kernel))
        frame_gain = np.convolve(np.pad(frame_gain, (3, 3), mode="edge"), kernel, mode="valid")
    centers = (np.arange(n_frames, dtype=np.float32) + 0.5) * hop
    env = np.interp(np.arange(len(arr), dtype=np.float32), centers, frame_gain).astype(np.float32)
    return (arr * env).astype(np.float32)


def _level_vocal_chapter(
    samples: np.ndarray,
    *,
    rate: int = SAMPLE_RATE_NATIVE,
    target_lufs: float = -18.0,
    max_adj_db: float = 4.5,
) -> np.ndarray:
    """Gently level a host chapter stem toward a consistent speech LUFS target (clamped to preserve dynamics)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) < int(0.4 * rate):
        return arr
    loud = pcm.integrated_loudness(arr, rate)
    if loud is None or loud < -45.0:
        return arr
    adj_db = max(-max_adj_db, min(max_adj_db, target_lufs - float(loud)))
    if abs(adj_db) < 0.25:
        return arr
    scaled = arr * float(10.0 ** (adj_db / 20.0))
    return pcm.limit_peaks(scaled, rate, ceiling_db=-1.0)


def ensure_mp3_preview(
    source_audio: str | Path,
    *,
    bitrate: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Return a cached CBR MP3 preview of ``source_audio`` for fast browser transfer.

    Uses constant bitrate (``libmp3lame``) so browser seeking and karaoke word timestamps stay
    frame-accurate. Falls back to ``source_audio`` if it is already an MP3 or if ``ffmpeg`` is
    unavailable on the host.
    """
    src = Path(source_audio).resolve()
    if not src.is_file():
        raise H3Error(f"Audio file not found: {src.name}")
    if src.suffix.lower() == ".mp3":
        return src
    effective_bitrate = bitrate or (
        MP3_STEREO_BITRATE
        if ("master" in src.stem.lower() or "stereo" in src.stem.lower() or "sfx" in src.stem.lower() or "music" in src.stem.lower())
        else MP3_MONO_BITRATE
    )
    cache_root = (Path(cache_dir) if cache_dir is not None else (src.parent / MP3_CACHE_DIR)).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    parent_hash = hashlib.sha1(str(src.parent).encode("utf-8")).hexdigest()[:8]
    prefix = f"{parent_hash}_{src.stem}_"
    sig = file_signature(src).replace(":", "_")
    if not sig:
        st = src.stat()
        sig = f"{st.st_size}_{st.st_mtime_ns}"
    target = cache_root / f"{prefix}{sig}_{effective_bitrate}.mp3"

    # Atomic publication lets replay skip both encoder discovery and locking.
    if target.is_file() and target.stat().st_size > 0:
        return target
    if not shutil.which("ffmpeg"):
        return src
    with path_lock(cache_root / f"{prefix}{effective_bitrate}.lock"):
        if target.is_file() and target.stat().st_size > 0:
            return target
        pending = target.with_suffix(".mp3.partial")
        try:
            proc = run_media_process(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src),
                    "-c:a", "libmp3lame", "-b:a", effective_bitrate,
                    "-f", "mp3", str(pending),
                ],
                partial_outputs=(pending,),
            )
            if proc.returncode != 0 or not pending.is_file() or pending.stat().st_size == 0:
                pending.unlink(missing_ok=True)
                return src
            pending.replace(target)
        except Exception:
            pending.unlink(missing_ok=True)
            return src
        for stale in cache_root.glob(f"{prefix}*.mp3"):
            if stale != target:
                stale.unlink(missing_ok=True)
        return target


def _apply_edge_fade(
    samples: np.ndarray,
    *,
    fade_in_s: float = 0.02,
    fade_out_s: float = 0.22,
) -> np.ndarray:
    """Apply a smooth cosine attack and musical release fade (mono or stereo) so SFX never click or chop."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1)
    n = len(arr)
    if n <= 4:
        return arr
    out = arr.copy()
    fin = min(n // 5, max(0, int(round(fade_in_s * SAMPLE_RATE_NATIVE))))
    if fin > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fin, dtype=np.float32)))
        out[:fin] *= pcm.along_frames(ramp_in, out)
    fout = min(n // 2, max(0, int(round(fade_out_s * SAMPLE_RATE_NATIVE))))
    if fout > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fout, dtype=np.float32)))
        out[-fout:] *= pcm.along_frames(ramp_out, out)
    return out


def _load_stereo_24k(source: str | Path) -> np.ndarray:
    """Decode any audio clip into float32 stereo `(frames, 2)` at 24 kHz."""
    arr = pcm.load_audio_file(Path(source), SAMPLE_RATE_NATIVE, stereo=True)
    return pcm.as_stereo(arr)


def _trim_leading_silence(
    samples: np.ndarray,
    *,
    threshold_db: float = -38.0,
    cushion_s: float = 0.012,
    max_trim_s: float = 0.65,
) -> np.ndarray:
    """Trim soft leading pad from snappy one-shot SFX hits so word-anchored timing feels crisp."""
    arr = np.asarray(samples, dtype=np.float32)
    n = len(arr)
    if n < int(0.1 * SAMPLE_RATE_NATIVE):
        return arr
    mono_env = np.max(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)
    peak = float(np.max(mono_env))
    if peak < 1e-5:
        return arr
    thresh = max(1e-4, peak * float(10.0 ** (threshold_db / 20.0)))
    active = np.flatnonzero(mono_env >= thresh)
    if len(active) == 0:
        return arr
    cushion = int(round(cushion_s * SAMPLE_RATE_NATIVE))
    max_trim = int(round(max_trim_s * SAMPLE_RATE_NATIVE))
    cut = min(max_trim, max(0, int(active[0]) - cushion))
    if cut <= 0 or n - cut < int(0.08 * SAMPLE_RATE_NATIVE):
        return arr
    return arr[cut:]


def _carve_bed_for_speech(samples: np.ndarray, *, rate: int = SAMPLE_RATE_NATIVE) -> np.ndarray:
    """Apply an 80 Hz HPF + gentle -3 dB presence dip at 1.6 kHz so music/ambience beds stay out of speech clarity."""
    arr = np.asarray(samples, dtype=np.float32)
    if len(arr) < 64:
        return arr
    try:
        from scipy import signal

        # 80 Hz high-pass to clear sub-rumble.
        sos_hp = signal.butter(2, 80.0 / (0.5 * float(rate)), btype="highpass", output="sos")
        # Gentle -3.0 dB peaking EQ at 1.6 kHz (Q=0.9) for vocal intelligibility pocket.
        gain_db = -3.0
        freq = 1600.0
        q_val = 0.9
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * freq / float(rate)
        alpha = math.sin(w0) / (2.0 * q_val)
        cos_w0 = math.cos(w0)
        b = np.array([1.0 + alpha * a_amp, -2.0 * cos_w0, 1.0 - alpha * a_amp], dtype=np.float64)
        a = np.array([1.0 + alpha / a_amp, -2.0 * cos_w0, 1.0 - alpha / a_amp], dtype=np.float64)
        b /= a[0]
        a /= a[0]

        def _proc_1d(ch: np.ndarray) -> np.ndarray:
            y = signal.sosfilt(sos_hp, ch.astype(np.float64))
            y = signal.lfilter(b, a, y)
            return y.astype(np.float32)

        if arr.ndim == 2:
            return np.stack([_proc_1d(arr[:, c]) for c in range(arr.shape[1])], axis=1).astype(np.float32)
        return _proc_1d(arr)
    except Exception:
        return arr


def _apply_stereo_pan(stereo: np.ndarray, pan: float) -> np.ndarray:
    """Apply smooth constant-power balance pan to stereo `(frames, 2)` audio (`pan=0` is unity)."""
    arr = pcm.as_stereo(stereo)
    p = max(-1.0, min(1.0, float(pan or 0.0)))
    if abs(p) < 1e-3:
        return arr
    lg, rg = equal_power_gains(p)
    scale = math.sqrt(2.0)
    out = arr.copy()
    out[:, 0] *= float(lg * scale)
    out[:, 1] *= float(rg * scale)
    return out


def _combined_dialogue_activity(project_dir: Path, scene: dict[str, Any], total_samples: int) -> np.ndarray | None:
    """Return max-envelope mono speech signal across Host A & Host B for sidechain ducking, or None if silent."""
    if total_samples <= 0:
        return None
    speech = np.zeros(total_samples, dtype=np.float32)
    has_dialogue = False
    for key in ("host_a_wav", "host_b_wav"):
        path = resolve_project_file(project_dir, scene["stems"][key])
        if path.is_file():
            clip = load_mono_24k(path)
            m = min(total_samples, len(clip))
            if m > 0:
                speech[:m] = np.maximum(speech[:m], np.abs(clip[:m]))
                has_dialogue = True
    return speech if has_dialogue else None


def _dialogue_duck_envelope(
    project_dir: Path,
    scene: dict[str, Any],
    total_samples: int,
    *,
    duck_db: float = -4.5,
    attack: float = 0.05,
    hold: float = 0.30,
    release: float = 0.55,
) -> np.ndarray:
    """Build a smooth per-sample sidechain ducking multiplier (1.0 in pauses, `duck_db` under active dialogue)."""
    if total_samples <= 0:
        return np.ones(0, dtype=np.float32)
    speech = _combined_dialogue_activity(project_dir, scene, total_samples)
    if speech is None:
        return np.ones(total_samples, dtype=np.float32)
    return pcm.speech_duck_gain(
        speech,
        SAMPLE_RATE_NATIVE,
        depth_db=abs(float(duck_db)),
        attack=attack,
        hold=hold,
        release=release,
    )


def align_scene_stems(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    runtime: RuntimeConfig,
    *,
    engine: str = audio_transcribe.ASR_QWEN3,
    language: str = "",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[dict[str, Any]]:
    """Run word-level ASR/forced alignment independently on host_a.wav and host_b.wav (never on a mixed bounce)."""
    scene = resolve_scene_index(project, scene_index)
    sid = scene["scene_id"]

    wav_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
    wav_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
    if not wav_a.is_file() or not wav_b.is_file():
        raise H3Error(f"Render dual-stem audio for {sid} before running stem-isolated alignment.")

    # Step 4 VRAM lifecycle: evict Haru before loading Stem ASR.
    haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    eff_lang = str(language or "").strip() or resolve_scene_language(project, scene)
    dur_samples = int(scene.get("duration_samples") or 0)
    scene_max_ms = int(round(dur_samples * 1000.0 / SAMPLE_RATE_NATIVE)) if dur_samples > 0 else None

    merged: list[dict[str, Any]] = []
    for role, stem_path in (("host_a", wav_a), ("host_b", wav_b)):
        # Skip ASR on near-silent stems (< 0.15 s voiced speech) to prevent phantom hallucinated captions.
        stem_samples = load_mono_24k(stem_path)
        if len(stem_samples) > 0:
            silent = pcm.silent_frames(stem_samples, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
            voiced_s = float((~silent).sum()) * pcm.FRAME_SECONDS
            if voiced_s < 0.15 or rms(stem_samples) < 0.008:
                report(f"Skipping near-silent stem {sid}/{role} ({voiced_s:.2f}s voiced)")
                continue

        report(f"Aligning isolated stem {sid}/{role} ({engine} · {eff_lang})")
        res = audio_transcribe.transcribe_audio(
            stem_path,
            runtime,
            engine=engine,
            language=eff_lang,
            align_words=True,
            stem_separation="off",
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        words_raw = list(res.words or [])
        if not words_raw and res.segments:
            # Synthesize approximate word timing (CJK-aware) when an engine omits word-level details.
            for seg in res.segments:
                seg_words = _FALLBACK_WORD_RE.findall(str(seg.get("text") or ""))
                if not seg_words:
                    continue
                s0 = float(seg.get("start") or 0.0)
                s1 = max(s0 + 0.1, float(seg.get("end") or (s0 + len(seg_words) * 0.25)))
                step = (s1 - s0) / len(seg_words)
                for i, token in enumerate(seg_words):
                    words_raw.append({"word": token, "start": s0 + i * step, "end": s0 + (i + 1) * step})

        prev_end_ms = 0
        for item in words_raw:
            token = str(item.get("word") or item.get("text") or "").strip()
            if not token:
                continue
            start_ms = max(prev_end_ms, int(round(float(item.get("start") or 0.0) * 1000.0)))
            raw_end = int(round(float(item.get("end") or (start_ms / 1000.0 + 0.15)) * 1000.0))
            end_ms = max(start_ms + 30, raw_end)
            if scene_max_ms is not None:
                if start_ms >= scene_max_ms:
                    continue
                end_ms = min(scene_max_ms, end_ms)
                if end_ms <= start_ms:
                    end_ms = min(scene_max_ms, start_ms + 30)
            prev_end_ms = end_ms
            merged.append({
                "speaker": role,
                "word": token,
                "start_ms": start_ms,
                "end_ms": end_ms,
            })

    merged.sort(key=lambda w: (w["start_ms"], 0 if w["speaker"] == "host_a" else 1))
    numbered = [
        {"id": f"w_{idx}", **entry}
        for idx, entry in enumerate(merged)
    ]
    scene["words"] = numbered
    return numbered


def _dialogue_reference_lufs(project_dir: Path, scene: dict[str, Any]) -> float:
    """Estimate dialogue integrated LUFS across isolated Host A and Host B stems."""
    clips: list[np.ndarray] = []
    for key in ("host_a_wav", "host_b_wav"):
        path = resolve_project_file(project_dir, scene["stems"][key])
        if path.is_file():
            clips.append(load_mono_24k(path))
    if not clips:
        return -18.0
    combined = np.concatenate(clips)
    loudness = pcm.integrated_loudness(combined, SAMPLE_RATE_NATIVE)
    return float(loudness) if loudness is not None else -18.0


def _normalize_sfx_relative_to_dialogue(
    samples: np.ndarray,
    *,
    dialogue_lufs: float,
    rel_gain_db: float,
    apply_fade: bool = True,
    fade_in_s: float = 0.02,
    fade_out_s: float = 0.22,
) -> np.ndarray:
    """Normalize a mono or stereo SFX hit by perceived loudness to `dialogue_lufs + rel_gain_db`."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return arr
    # Measure perceived SFX loudness (BS.1770 LUFS if long enough, else RMS dBFS).
    sfx_lufs = pcm.integrated_loudness(arr, SAMPLE_RATE_NATIVE)
    if sfx_lufs is None:
        cur_rms = rms(arr)
        sfx_lufs = float(20.0 * math.log10(max(cur_rms, 1e-6)))
    target_lufs = max(-48.0, min(-8.0, float(dialogue_lufs) + float(rel_gain_db)))
    gain_db = max(-30.0, min(18.0, target_lufs - float(sfx_lufs)))
    scaled = arr * float(10.0 ** (gain_db / 20.0))
    # Enforce safe -3 dBFS peak ceiling so sharp transients never clip.
    ceiling = float(10.0 ** (-3.0 / 20.0))
    scaled_peak = float(np.max(np.abs(scaled)))
    if scaled_peak > ceiling:
        scaled = scaled * (ceiling / scaled_peak)
    if apply_fade:
        scaled = _apply_edge_fade(scaled, fade_in_s=fade_in_s, fade_out_s=fade_out_s)
    return np.clip(scaled, -0.98, 0.98)


def render_scene_sfx_cues(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    runtime: RuntimeConfig,
    *,
    cue_id: str | None = None,
    only_missing: bool = False,
    rendered_motifs: set[str] | None = None,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    on_cue_done: Callable[[int, int, dict[str, Any]], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Synthesize Track 3 SFX cues via Stable Audio 3 Medium, save clean 24 kHz stereo hits, and composite."""
    scene = resolve_scene_index(project, scene_index)
    cues = scene.get("sfx_cues") or []
    targets = [c for c in cues if cue_id is None or c["cue_id"] == cue_id]
    if only_missing and cue_id is None:
        targets = [c for c in targets if not resolve_project_file(project_dir, c["file"]).is_file()]
    if not targets:
        return composite_scene_sfx(project, project_dir, scene_index)

    # Step 4 VRAM lifecycle: ensure Haru is evicted before Stable Audio 3 Medium loads.
    haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    from . import decision as podcast_decision

    use_decision = podcast_decision.available()
    variations = podcast_decision.SFX_CANDIDATE_COUNT if use_decision else 1
    resolved_sfx = sfx_policy.resolve_sfx_settings(project)
    motif_cache = rendered_motifs if rendered_motifs is not None else set()

    for idx, cue in enumerate(targets, start=1):
        motif_id = str(cue.get("motif_id") or "").strip()
        dst = resolve_project_file(project_dir, cue["file"])
        # Reuse a shared episode motif WAV if already synthesized earlier in this batch (unless explicitly re-rolling 1 cue).
        if motif_id and cue_id is None and motif_id in motif_cache and dst.is_file():
            report(f"Reusing shared episode motif '{motif_id}' for {scene['scene_id']}/{cue['cue_id']}")
            if on_cue_done is not None:
                on_cue_done(idx, len(targets), cue)
            continue

        cue_role = str(cue.get("role") or "").strip().lower()
        r_spec = sfx_policy.role_spec(cue_role)
        req_dur = float(cue.get("duration_s") or r_spec["default_duration_s"])
        # Stable Audio rounds to integer seconds; cap bed generation at 20 s (seamlessly looped in composite).
        gen_cap = 20 if r_spec["is_bed"] else int(audio_sfx.MAX_SFX_SECONDS)
        gen_dur = max(2, min(gen_cap, int(math.ceil(req_dur))))
        report(f"Synthesizing Track 3 SFX {scene['scene_id']}/{cue['cue_id']} ({idx}/{len(targets)}): {cue['prompt'][:60]}")
        takes = audio_sfx.generate_sfx_takes(
            cue["prompt"],
            gen_dur,
            variations=variations,
            role="bed" if r_spec["is_bed"] else "cue",
            publish_to_gallery=False,
            runtime=runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
        )
        chosen = takes[0]
        if len(takes) > 1 and use_decision:
            report(f"Auditioning {len(takes)} SFX variations for {cue['cue_id']} with Gemini Decision…")
            chosen, sfx_verdict = podcast_decision.pick_best_sfx_take(
                takes,
                prompt=cue["prompt"],
                role=cue_role,
                profile=resolved_sfx["profile"],
            )
            if sfx_verdict and sfx_verdict.get("needs_reroll"):
                report(f"All SFX variations for {cue['cue_id']} flagged for stray vocals — generating 1 clean re-roll…")
                retry_takes = audio_sfx.generate_sfx_takes(
                    cue["prompt"],
                    gen_dur,
                    variations=1,
                    role="bed" if r_spec["is_bed"] else "cue",
                    publish_to_gallery=False,
                    runtime=runtime,
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                )
                combined = [t for t in (*takes, *retry_takes) if getattr(t, "audio_path", None) is not None]
                if len(combined) > len(takes):
                    takes = combined
                    chosen, sfx_verdict = podcast_decision.pick_best_sfx_take(
                        takes,
                        prompt=cue["prompt"],
                        role=cue_role,
                        profile=resolved_sfx["profile"],
                    )
            if sfx_verdict and sfx_verdict.get("winner"):
                w = sfx_verdict["winner"]
                report(f"Gemini Decision picked SFX variation {w['variation']}/{len(takes)} ({w['score']}/100)")
        src_path = chosen.audio_path
        if src_path is None or not src_path.is_file():
            raise H3Error(f"SFX generation returned no file for {cue['cue_id']}.")
        raw_samples = _load_stereo_24k(src_path)
        if not r_spec["is_bed"]:
            max_len = int(round(req_dur * SAMPLE_RATE_NATIVE))
            if len(raw_samples) > max_len:
                raw_samples = raw_samples[:max_len]
        # Store raw full-scale stereo hit cleanly; EQ, looping, gain, pan & ducking apply non-destructively in composite_scene_sfx.
        peak = float(np.max(np.abs(raw_samples))) if raw_samples.size else 0.0
        clean = (raw_samples * (0.9 / peak)) if peak > 1e-6 else raw_samples
        pcm.write_wav(np.clip(clean, -0.98, 0.98), SAMPLE_RATE_NATIVE, dst)
        if motif_id:
            motif_cache.add(motif_id)
        if on_cue_done is not None:
            on_cue_done(idx, len(targets), cue)

    return composite_scene_sfx(project, project_dir, scene_index)


def composite_scene_sfx(project: dict[str, Any], project_dir: Path, scene_index: int) -> Path:
    """CPU-only stereo composite of non-muted scene SFX cues with role-layered ducking into `scenes/<scene_id>/sfx.wav`."""
    scene = resolve_scene_index(project, scene_index)

    total_samples = int(scene.get("duration_samples") or 0)
    if total_samples <= 0:
        wav_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
        if wav_a.is_file():
            total_samples = len(load_mono_24k(wav_a))
        else:
            total_samples = estimate_scene_samples(scene, SAMPLE_RATE_NATIVE)

    layers: dict[str, np.ndarray] = {
        "bed": np.zeros((total_samples, 2), dtype=np.float32),
        "bridge": np.zeros((total_samples, 2), dtype=np.float32),
        "punch": np.zeros((total_samples, 2), dtype=np.float32),
    }
    word_map = {w["id"]: w for w in (scene.get("words") or [])}
    dialogue_lufs = _dialogue_reference_lufs(project_dir, scene)

    for cue in scene.get("sfx_cues") or []:
        if cue.get("muted"):
            continue
        cue_path = resolve_project_file(project_dir, cue["file"])
        if not cue_path.is_file():
            continue
        role = str(cue.get("role") or "").strip().lower()
        r_spec = sfx_policy.role_spec(role)
        layer_name = str(r_spec["layer"])

        hit = _load_stereo_24k(cue_path)
        if r_spec["onset_trim"]:
            hit = _trim_leading_silence(hit)

        anchor = word_map.get(cue.get("anchor_word_id") or "")
        if anchor:
            anchor_ms = int(anchor["end_ms"]) if role in sfx_policy.SFX_END_ANCHOR_ROLES else int(anchor["start_ms"])
        else:
            anchor_ms = 0
        trigger_ms = max(0, anchor_ms + int(cue.get("offset_ms") or 0))
        start_idx = int(round(trigger_ms * SAMPLE_RATE_NATIVE / 1000.0))
        if start_idx >= total_samples:
            continue
        remaining = total_samples - start_idx

        target_len = max(1, int(round(float(cue.get("duration_s") or r_spec["default_duration_s"]) * SAMPLE_RATE_NATIVE)))
        if bool(cue.get("loop")):
            # Loopable beds seamlessly fill from their trigger to chapter end; non-bed loops tile to `duration_s`.
            desired_len = remaining if r_spec["default_loop"] else min(remaining, target_len)
            if desired_len > len(hit) and len(hit) > 0:
                hit = pcm.loop_to_length(hit, desired_len, SAMPLE_RATE_NATIVE, crossfade=0.45)
            elif len(hit) > desired_len:
                hit = hit[:desired_len]
        elif len(hit) > target_len:
            hit = hit[:target_len]

        if r_spec["vocal_eq"]:
            hit = _carve_bed_for_speech(hit, rate=SAMPLE_RATE_NATIVE)

        fade_in = 0.25 if r_spec["is_bed"] else 0.015
        fade_out = 0.65 if r_spec["is_bed"] else 0.20
        hit = _normalize_sfx_relative_to_dialogue(
            hit,
            dialogue_lufs=dialogue_lufs,
            rel_gain_db=float(cue.get("gain_db", r_spec["default_gain_db"])),
            fade_in_s=fade_in,
            fade_out_s=fade_out,
        )
        hit = _apply_stereo_pan(hit, float(cue.get("pan") or 0.0))

        end_idx = min(total_samples, start_idx + len(hit))
        piece = hit[: end_idx - start_idx]
        if end_idx == total_samples and len(piece) < len(hit):
            piece = _apply_edge_fade(piece, fade_in_s=0.0, fade_out_s=0.30 if r_spec["is_bed"] else 0.14)
        layers[layer_name][start_idx:end_idx] += piece

    speech = _combined_dialogue_activity(project_dir, scene, total_samples)
    layer_duck_cfg = {
        "bed": (10.0, 0.06, 0.35, 0.70),
        "bridge": (5.0, 0.04, 0.25, 0.45),
        "punch": (2.5, 0.03, 0.15, 0.30),
    }
    canvas = np.zeros((total_samples, 2), dtype=np.float32)
    for lname, buf in layers.items():
        if not np.any(buf != 0.0):
            continue
        if speech is not None:
            depth, atk, hold, rel = layer_duck_cfg[lname]
            env = pcm.speech_duck_gain(
                speech,
                SAMPLE_RATE_NATIVE,
                depth_db=depth,
                attack=atk,
                hold=hold,
                release=rel,
            )
            buf = buf * env[:, None]
        canvas += buf

    canvas = np.clip(canvas, -0.98, 0.98)
    out_sfx = resolve_project_file(project_dir, scene["stems"]["sfx_wav"])
    return pcm.write_wav(canvas, SAMPLE_RATE_NATIVE, out_sfx)


# ---------------------------------------------------------------------------
# Step 5: 3-Bus Sample-Locked Mixdown, Overlap-Aware ASS/SRT/VTT/JSON & Zip
# ---------------------------------------------------------------------------

def _equal_power_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Pan mono float32 signal into stereo (frames, 2) using constant-power law (-1.0 left .. +1.0 right)."""
    left_gain, right_gain = equal_power_gains(pan)
    return np.stack([mono * left_gain, mono * right_gain], axis=1).astype(np.float32)


def _build_episode_music_track_24k(
    project: dict[str, Any],
    project_dir: Path,
    full_a_24: np.ndarray,
    full_b_24: np.ndarray,
) -> np.ndarray | None:
    """Build Track 4 background music at 24 kHz stereo, looped to episode length and ducked under dialogue."""
    from .music import resolve_project_music_file

    music_bus = project.get("music_bus") if isinstance(project.get("music_bus"), dict) else {}
    if not bool(music_bus.get("enabled", False)):
        return None
    music_path = resolve_project_music_file(project_dir, project)
    if music_path is None:
        return None
    cue = _load_stereo_24k(music_path)
    total_samples = max(len(full_a_24), len(full_b_24))
    if not len(cue) or total_samples <= 0:
        return None

    bed = pcm.loop_to_length(cue, total_samples, SAMPLE_RATE_NATIVE, crossfade=0.45)
    bed = _carve_bed_for_speech(bed, rate=SAMPLE_RATE_NATIVE)

    # Estimate episode dialogue LUFS so Track 4 sits naturally beneath dialogue at 0 dB bus gain.
    dialogue_mix = 0.5 * (full_a_24[:total_samples] + full_b_24[:total_samples])
    dialogue_lufs = pcm.integrated_loudness(dialogue_mix, SAMPLE_RATE_NATIVE)
    ref_lufs = float(dialogue_lufs) if dialogue_lufs is not None else -18.0
    bed = _normalize_sfx_relative_to_dialogue(
        bed,
        dialogue_lufs=ref_lufs,
        rel_gain_db=-11.5,
        apply_fade=False,
    )

    if bool(music_bus.get("ducking", False)):
        speech_activity = np.maximum(np.abs(full_a_24[:total_samples]), np.abs(full_b_24[:total_samples]))
        depth_db = max(0.0, min(18.0, float(music_bus.get("duck_depth_db", 7.5))))
        if depth_db > 0.05 and float(np.max(speech_activity)) > 1e-4:
            env = pcm.speech_duck_gain(
                speech_activity,
                SAMPLE_RATE_NATIVE,
                depth_db=depth_db,
                attack=0.08,
                hold=0.40,
                release=0.85,
            )
            bed = bed * env[:, None]

    bed = _apply_edge_fade(bed, fade_in_s=0.45, fade_out_s=1.10)
    return np.clip(bed, -0.98, 0.98).astype(np.float32)


def _master_levels(project: dict[str, Any]) -> list:
    speakers = project["speakers"]
    return [
        [bus.get("pan"), bus.get("volume_db" if idx < 2 else "gain_db")]
        for idx, bus in enumerate((speakers["host_a"], speakers["host_b"],
                                   project.get("sfx_bus") or {}, project.get("music_bus") or {}))
    ]


def _mix_outputs(folder: Path) -> dict[str, str]:
    return {name: file_signature(folder / f"{name}.wav") for name in MIX_TRACKS}


def _mix_sources_match(
    recorded: Any,
    project: dict[str, Any],
    project_dir: Path,
    current: dict[str, Any],
) -> bool:
    if recorded == current:
        return True
    if not isinstance(recorded, dict):
        return False
    for key in ("music_path", "duck_depth_db", "export_sample_rate"):
        if recorded.get(key) != current.get(key):
            return False
    scenes = project.get("scenes") or []
    rec_scenes = recorded.get("scenes")
    rec_sfx = recorded.get("sfx")
    if not isinstance(rec_scenes, list) or not isinstance(rec_sfx, list):
        return False
    if len(rec_scenes) != len(scenes) or len(rec_sfx) != len(scenes):
        return False
    for idx, sc in enumerate(scenes):
        entry = rec_scenes[idx]
        if not isinstance(entry, list) or len(entry) != 2 or entry[0] != sc["scene_id"]:
            return False
        if not scene_stems_signature_matches(entry[1], project_dir, sc, current=current["scenes"][idx][1]):
            return False
        if not file_signature_matches(rec_sfx[idx], project_dir / sc["stems"]["sfx_wav"], current=current["sfx"][idx]):
            return False
    from .music import resolve_project_music_file

    bus = project.get("music_bus") or {}
    music = resolve_project_music_file(project_dir, project) if bus.get("enabled") else None
    return file_signature_matches(str(recorded.get("music") or ""), music, current=current["music"])


def _mix_outputs_match(recorded: Any, folder: Path, current: dict[str, str]) -> bool:
    if recorded == current:
        return True
    if not isinstance(recorded, dict) or set(recorded.keys()) != set(current.keys()):
        return False
    return all(
        file_signature_matches(str(recorded.get(name) or ""), folder / f"{name}.wav", current=sig)
        for name, sig in current.items()
    )


def current_mix(project: dict[str, Any], project_dir: Path) -> dict[str, str]:
    """Return verified output signatures. Fader edits only invalidate the master."""
    folder = project_dir / "export"
    try:
        recorded = json.loads((folder / "mix_sources.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(recorded, dict):
        return {}
    current_sources = mix_sources(project, project_dir)
    outputs = _mix_outputs(folder)
    if "sources" in recorded:
        if not _mix_sources_match(recorded.get("sources"), project, project_dir, current_sources):
            return {}
        if not _mix_outputs_match(recorded.get("outputs"), folder, outputs):
            return {}
        if recorded.get("levels") != _master_levels(project):
            outputs.pop(MASTER)
    else:
        # Backward compatibility for pre-output-manifest mix_sources.json written on existing volumes.
        if not _mix_sources_match(recorded, project, project_dir, current_sources):
            return {}
        if not (outputs.get("track_1_host_a") and outputs.get("track_2_host_b") and outputs.get("track_3_sfx")):
            return {}
        if bool(current_sources.get("music")) != bool(outputs.get("track_4_music")):
            return {}
    return {name: sig for name, sig in outputs.items() if sig}


def mix_is_current(project: dict[str, Any], project_dir: Path) -> bool:
    return bool(current_mix(project, project_dir))


def build_episode_stems_and_master(project: dict[str, Any], project_dir: Path) -> dict[str, Any]:
    marker = project_dir / "export" / "mix_sources.json"
    with path_lock(marker):
        return _build_mix(project, project_dir, marker)


def _build_mix(project: dict[str, Any], project_dir: Path, marker: Path) -> dict[str, Any]:
    """Assemble sample-locked Track 1, Track 2, Track 3, optional Track 4 Music, and Stereo Master at 32/48 kHz (0 GB VRAM)."""
    scenes = project.get("scenes") or []
    if not scenes:
        raise H3Error("Add and render at least one scene before mixing.")

    export_sr = int(project.get("export_sample_rate") or 32000)
    if export_sr not in EXPORT_SAMPLE_RATES:
        export_sr = 32000

    chunks_a: list[np.ndarray] = []
    chunks_b: list[np.ndarray] = []
    chunks_sfx: list[np.ndarray] = []

    sources = mix_sources(project, project_dir)
    for idx, sc in enumerate(scenes):
        path_a = resolve_project_file(project_dir, sc["stems"]["host_a_wav"])
        path_b = resolve_project_file(project_dir, sc["stems"]["host_b_wav"])
        if not path_a.is_file() or not path_b.is_file():
            raise H3Error(f"Scene {sc['scene_id']} has missing vocal stems; render it in Step 3 first.")

        sa = _level_vocal_chapter(_polish_vocal_stem(load_mono_24k(path_a), rate=SAMPLE_RATE_NATIVE), rate=SAMPLE_RATE_NATIVE)
        sb = _level_vocal_chapter(_polish_vocal_stem(load_mono_24k(path_b), rate=SAMPLE_RATE_NATIVE), rate=SAMPLE_RATE_NATIVE)
        n = max(len(sa), len(sb), FRAME_SAMPLES)
        if len(sa) < n:
            sa = np.pad(sa, (0, n - len(sa)))
        if len(sb) < n:
            sb = np.pad(sb, (0, n - len(sb)))
        sc["duration_samples"] = int(n)

        sfx_path = resolve_project_file(project_dir, sc["stems"]["sfx_wav"])
        if not sfx_path.is_file():
            sfx_path = composite_scene_sfx(project, project_dir, idx)
            sources["sfx"][idx] = file_signature(sfx_path)
        ssfx = _load_stereo_24k(sfx_path)
        if len(ssfx) < n:
            ssfx = np.pad(ssfx, ((0, n - len(ssfx)), (0, 0)))
        elif len(ssfx) > n:
            ssfx = ssfx[:n]

        chunks_a.append(sa)
        chunks_b.append(sb)
        chunks_sfx.append(ssfx)

    full_a_24 = np.concatenate(chunks_a)
    full_b_24 = np.concatenate(chunks_b)
    full_sfx_24 = np.concatenate(chunks_sfx, axis=0)
    del chunks_a, chunks_b, chunks_sfx
    full_music_24 = _build_episode_music_track_24k(project, project_dir, full_a_24, full_b_24)

    # Resample all tracks identically from 24 kHz native -> export_sr (32 kHz or 48 kHz).
    track_a = pcm.resample_audio(full_a_24, SAMPLE_RATE_NATIVE, export_sr)
    track_b = pcm.resample_audio(full_b_24, SAMPLE_RATE_NATIVE, export_sr)
    track_sfx = pcm.resample_audio(full_sfx_24, SAMPLE_RATE_NATIVE, export_sr)
    track_music = (
        pcm.resample_audio(full_music_24, SAMPLE_RATE_NATIVE, export_sr)
        if full_music_24 is not None
        else None
    )

    native_samples = len(full_a_24)
    del full_a_24, full_b_24, full_sfx_24, full_music_24
    lengths = [len(track_a), len(track_b), len(track_sfx)]
    if track_music is not None:
        lengths.append(len(track_music))
    common_len = min(lengths)
    track_a = track_a[:common_len]
    track_b = track_b[:common_len]
    track_sfx = track_sfx[:common_len]
    if track_music is not None:
        track_music = track_music[:common_len]

    export_dir = project_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    out_t1 = pcm.write_wav(track_a, export_sr, export_dir / "track_1_host_a.wav")
    out_t2 = pcm.write_wav(track_b, export_sr, export_dir / "track_2_host_b.wav")
    out_t3 = pcm.write_wav(track_sfx, export_sr, export_dir / "track_3_sfx.wav")
    t4_path = export_dir / "track_4_music.wav"
    out_t4: Path | None = None
    if track_music is not None:
        out_t4 = pcm.write_wav(track_music, export_sr, t4_path)
    else:
        t4_path.unlink(missing_ok=True)

    spk_a = project["speakers"]["host_a"]
    spk_b = project["speakers"]["host_b"]
    sfx_bus = project.get("sfx_bus") or {"gain_db": 0.0, "pan": 0.0}
    music_bus = project.get("music_bus") or {"gain_db": -6.0, "pan": 0.0}

    gain_a = float(10.0 ** (float(spk_a.get("volume_db", -0.5)) / 20.0))
    gain_b = float(10.0 ** (float(spk_b.get("volume_db", -0.5)) / 20.0))
    gain_sfx = float(10.0 ** (float(sfx_bus.get("gain_db", 0.0)) / 20.0))

    stereo = (
        _equal_power_pan(track_a * gain_a, float(spk_a.get("pan", -0.20)))
        + _equal_power_pan(track_b * gain_b, float(spk_b.get("pan", 0.20)))
        + _apply_stereo_pan(track_sfx * gain_sfx, float(sfx_bus.get("pan", 0.0)))
    )
    if track_music is not None:
        gain_music = float(10.0 ** (float(music_bus.get("gain_db", -6.0)) / 20.0))
        stereo = stereo + _apply_stereo_pan(track_music * gain_music, float(music_bus.get("pan", 0.0)))
    mastered = pcm.master(stereo, export_sr, target_lufs=-16.0)
    out_master = pcm.write_wav(mastered, export_sr, export_dir / "podcast_master_stereo.wav")
    if mix_sources(project, project_dir) != sources:
        raise H3Error("Episode audio changed during mixdown. Rebuild the mix.")
    atomic_write_json(marker, {
        "sources": sources,
        "outputs": _mix_outputs(export_dir),
        "levels": _master_levels(project),
    })

    result_payload: dict[str, Any] = {
        "export_sample_rate": export_sr,
        "duration_samples_native": native_samples,
        "duration_samples_export": int(common_len),
        "duration_seconds": round(common_len / float(export_sr), 3),
        "track_1_host_a": str(out_t1),
        "track_2_host_b": str(out_t2),
        "track_3_sfx": str(out_t3),
        "track_4_music": str(out_t4) if out_t4 is not None else "",
        "podcast_master_stereo": str(out_master),
    }
    return result_payload


def _ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs_total = int(round(ms / 10.0))
    hrs, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, milli = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{milli:03d}"


def _vtt_time(ms: int) -> str:
    return _srt_time(ms).replace(",", ".")


def _group_speaker_phrases(
    words: list[dict[str, Any]],
    *,
    max_gap_ms: int = 850,
    max_words: int = 12,
    max_width: float = 42.0,
) -> list[dict[str, Any]]:
    """Group isolated per-speaker word lists into clean subtitle phrases without merging across speakers."""
    phrases: list[dict[str, Any]] = []
    for speaker in ("host_a", "host_b"):
        spk_words = sorted(
            [w for w in words if w["speaker"] == speaker],
            key=lambda item: item["global_start_ms"],
        )
        bucket: list[dict[str, Any]] = []
        bucket_width = 0.0
        for w in spk_words:
            tok = str(w.get("word") or "")
            tok_is_cjk = bool(_CJK_TOKEN_RE.search(tok))
            tok_width = _display_width(tok) + (0.0 if tok_is_cjk else 1.0)
            exceeds_count = (not tok_is_cjk) and len(bucket) >= max_words
            exceeds_width = bool(bucket) and (bucket_width + tok_width > max_width)
            if bucket and (
                w["global_start_ms"] - bucket[-1]["global_end_ms"] > max_gap_ms
                or exceeds_count
                or exceeds_width
                or w["scene_id"] != bucket[-1]["scene_id"]
            ):
                phrases.append({
                    "speaker": speaker,
                    "start_ms": bucket[0]["global_start_ms"],
                    "end_ms": bucket[-1]["global_end_ms"],
                    "words": bucket,
                })
                bucket = []
                bucket_width = 0.0
            bucket.append(w)
            bucket_width += tok_width
        if bucket:
            phrases.append({
                "speaker": speaker,
                "start_ms": bucket[0]["global_start_ms"],
                "end_ms": bucket[-1]["global_end_ms"],
                "words": bucket,
            })
    phrases.sort(key=lambda p: (p["start_ms"], 0 if p["speaker"] == "host_a" else 1))
    return phrases


def _ass_escape(text: str) -> str:
    return str(text or "").replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def format_overlap_ass(
    project: dict[str, Any],
    project_dir: Path | None = None,
    *,
    timeline: dict[str, Any] | None = None,
) -> str:
    """Export overlap-aware `.ass` using stacked `HostA` / `HostB` styles + `\\kf` karaoke word tags."""
    tl = timeline if timeline is not None else compute_timeline(project, project_dir)
    name_a = project["speakers"]["host_a"]["name"]
    name_b = project["speakers"]["host_b"]["name"]
    title = str(project.get("title") or "Podcast Episode").replace("\n", " ")

    header = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # HostA sits cleanly above HostB (MarginV=96 vs 34) so overlapping banter never collides.
        "Style: HostA,Inter,44,&H00FCE0B8,&H00809098,&H00121815,&H800B1210,1,0,0,0,100,100,0,0,1,2,0,2,48,48,96,1",
        "Style: HostB,Inter,44,&H004DA9FF,&H00809098,&H00121815,&H800B1210,1,0,0,0,100,100,0,0,1,2,0,2,48,48,34,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    phrases = _group_speaker_phrases(tl["words"])
    for phrase in phrases:
        layer = 0 if phrase["speaker"] == "host_a" else 1
        style = "HostA" if phrase["speaker"] == "host_a" else "HostB"
        actor = name_a if phrase["speaker"] == "host_a" else name_b
        cursor = phrase["start_ms"]
        parts: list[str] = []
        prev_raw = ""
        for w in phrase["words"]:
            raw_tok = str(w["word"] or "").strip()
            if parts and _needs_space_between(prev_raw, raw_tok):
                parts.append(" ")
            gap_cs = max(0, int(round((w["global_start_ms"] - cursor) / 10.0)))
            if gap_cs > 0:
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(2, int(round((w["global_end_ms"] - w["global_start_ms"]) / 10.0)))
            parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(raw_tok)}")
            cursor = w["global_end_ms"]
            prev_raw = raw_tok
        text_body = "".join(parts)
        header.append(
            f"Dialogue: {layer},{_ass_time(phrase['start_ms'])},{_ass_time(phrase['end_ms'])},{style},{actor},0,0,0,,{text_body}"
        )

    return "\n".join(header) + "\n"


def format_podcast_srt(
    project: dict[str, Any],
    project_dir: Path | None = None,
    *,
    timeline: dict[str, Any] | None = None,
) -> str:
    tl = timeline if timeline is not None else compute_timeline(project, project_dir)
    name_a = project["speakers"]["host_a"]["name"]
    name_b = project["speakers"]["host_b"]["name"]
    blocks: list[str] = []
    for idx, phrase in enumerate(_group_speaker_phrases(tl["words"]), start=1):
        actor = name_a if phrase["speaker"] == "host_a" else name_b
        text = _join_tokens_naturally([w["word"] for w in phrase["words"]])
        blocks.append(f"{idx}\n{_srt_time(phrase['start_ms'])} --> {_srt_time(phrase['end_ms'])}\n{actor}: {text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_podcast_vtt(
    project: dict[str, Any],
    project_dir: Path | None = None,
    *,
    timeline: dict[str, Any] | None = None,
) -> str:
    tl = timeline if timeline is not None else compute_timeline(project, project_dir)
    name_a = project["speakers"]["host_a"]["name"]
    name_b = project["speakers"]["host_b"]["name"]
    blocks: list[str] = ["WEBVTT", ""]
    for phrase in _group_speaker_phrases(tl["words"]):
        actor = name_a if phrase["speaker"] == "host_a" else name_b
        text = _join_tokens_naturally([w["word"] for w in phrase["words"]])
        blocks.append(f"{_vtt_time(phrase['start_ms'])} --> {_vtt_time(phrase['end_ms'])}\n<v {actor}>{text}</v>")
    return "\n\n".join(blocks) + "\n"


def build_words_aligned_json(
    project: dict[str, Any],
    project_dir: Path | None = None,
    *,
    timeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tl = timeline if timeline is not None else compute_timeline(project, project_dir)
    return {
        "project_id": project["project_id"],
        "title": project["title"],
        "sample_rate_native": tl["sample_rate_native"],
        "export_sample_rate": project["export_sample_rate"],
        "total_ms": tl["total_ms"],
        "scenes": tl["scenes"],
        "words": tl["words"],
        "sfx_cues": tl["sfx_cues"],
    }


def build_export_bundle_zip(project: dict[str, Any], project_dir: Path) -> Path:
    """Create the complete Production Export Bundle (.zip) atomically with stems, H3 scene splices, and subtitles."""
    export_dir = project_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    marker = export_dir / "mix_sources.json"
    with path_lock(marker):
        if MASTER not in current_mix(project, project_dir) or any(
            not sc.get("duration_samples") for sc in project["scenes"]
        ):
            _build_mix(project, project_dir, marker)
        return _write_bundle(project, project_dir, export_dir)


def _write_bundle(project: dict[str, Any], project_dir: Path, export_dir: Path) -> Path:
    tl = compute_timeline(project, project_dir)
    ass_text = format_overlap_ass(project, project_dir, timeline=tl)
    srt_text = format_podcast_srt(project, project_dir, timeline=tl)
    vtt_text = format_podcast_vtt(project, project_dir, timeline=tl)
    words_json = json.dumps(build_words_aligned_json(project, project_dir, timeline=tl), ensure_ascii=False, indent=2)
    project_json = json.dumps(project, ensure_ascii=False, indent=2)

    zip_path = export_dir / f"{project['project_id']}_production_bundle.zip"
    tmp_zip: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=export_dir,
            prefix=f".{project['project_id']}_bundle.",
            suffix=".zip.tmp",
            delete=False,
        ) as handle:
            tmp_zip = Path(handle.name)
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in MIX_TRACKS:
                fname = f"{name}.wav"
                fpath = export_dir / fname
                if fpath.is_file():
                    zf.write(fpath, arcname=fname)

            from .music import resolve_project_music_file

            music_src = resolve_project_music_file(project_dir, project)
            if music_src is not None and music_src.is_file():
                zf.write(music_src, arcname=f"music/{music_src.name}")

            # Per-scene H3-ready isolated splices (scenes/scene_XX/)
            for idx, sc in enumerate(project.get("scenes") or [], start=1):
                folder_name = f"scenes/scene_{idx:02d}"
                for key, stem_out in (
                    ("host_a_wav", "host_a.wav"),
                    ("host_b_wav", "host_b.wav"),
                    ("sfx_wav", "sfx.wav"),
                ):
                    src = project_dir / sc["stems"][key]
                    if src.is_file():
                        zf.write(src, arcname=f"{folder_name}/{stem_out}")

            zf.writestr("episode.ass", ass_text)
            zf.writestr("episode.srt", srt_text)
            zf.writestr("episode.vtt", vtt_text)
            zf.writestr("words_aligned.json", words_json)
            zf.writestr("podcast_project.json", project_json)
        if MASTER not in current_mix(project, project_dir):
            raise H3Error("Episode audio changed during export. Retry the download.")
        tmp_zip.replace(zip_path)
    except Exception:
        if tmp_zip is not None:
            tmp_zip.unlink(missing_ok=True)
        raise

    return zip_path
