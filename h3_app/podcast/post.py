"""Step 4 (Isolated Stem Alignment + Track 3 SFX) and Step 5 (3-Bus Mixdown, Overlap ASS, Export Bundle)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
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
from .schema import (
    EXPORT_SAMPLE_RATES,
    FRAME_SAMPLES,
    SAMPLE_RATE_NATIVE,
    compute_timeline,
    estimate_scene_samples,
    path_lock,
    resolve_project_file,
    resolve_scene_index,
)
from .speakers import equal_power_gains, load_mono_24k

MP3_CACHE_DIR = ".mp3_cache"
MP3_MONO_BITRATE = "128k"
MP3_STEREO_BITRATE = "192k"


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
    if not shutil.which("ffmpeg"):
        return src

    effective_bitrate = bitrate or (
        MP3_STEREO_BITRATE if ("master" in src.stem.lower() or "stereo" in src.stem.lower()) else MP3_MONO_BITRATE
    )
    st = src.stat()
    cache_root = (Path(cache_dir) if cache_dir is not None else (src.parent / MP3_CACHE_DIR)).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    parent_hash = hashlib.sha1(str(src.parent).encode("utf-8")).hexdigest()[:8]
    prefix = f"{parent_hash}_{src.stem}_"
    target = cache_root / f"{prefix}{st.st_size}_{st.st_mtime_ns}_{effective_bitrate}.mp3"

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
    """Apply a smooth cosine attack and musical release fade so SFX never click or chop abruptly."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = len(arr)
    if n <= 4:
        return arr
    out = arr.copy()
    fin = min(n // 5, max(1, int(round(fade_in_s * SAMPLE_RATE_NATIVE))))
    if fin > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fin, dtype=np.float32)))
        out[:fin] *= ramp_in
    fout = min(n // 2, max(1, int(round(fade_out_s * SAMPLE_RATE_NATIVE))))
    if fout > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fout, dtype=np.float32)))
        out[-fout:] *= ramp_out
    return out


def _dialogue_duck_envelope(
    project_dir: Path,
    scene: dict[str, Any],
    total_samples: int,
    *,
    duck_db: float = -4.5,
) -> np.ndarray:
    """Build a smooth per-sample ducking multiplier (1.0 in pauses, ~-4.5 dB under active dialogue)."""
    if total_samples <= 0:
        return np.ones(0, dtype=np.float32)
    speech_energy = np.zeros(total_samples, dtype=np.float32)
    has_dialogue = False
    for key in ("host_a_wav", "host_b_wav"):
        path = resolve_project_file(project_dir, scene["stems"][key])
        if path.is_file():
            clip = load_mono_24k(path)
            m = min(total_samples, len(clip))
            if m > 0:
                speech_energy[:m] = np.maximum(speech_energy[:m], np.abs(clip[:m]))
                has_dialogue = True
    if not has_dialogue:
        return np.ones(total_samples, dtype=np.float32)

    # Frame-level activity detection at 50 ms hops, smoothed so ducking glides naturally.
    hop = max(1, int(round(0.05 * SAMPLE_RATE_NATIVE)))
    n_frames = int(math.ceil(total_samples / float(hop)))
    padded = np.pad(speech_energy, (0, n_frames * hop - total_samples))
    frame_rms = np.sqrt(np.mean(padded.reshape(n_frames, hop) ** 2, axis=1))
    duck_lin = float(10.0 ** (duck_db / 20.0))
    target = np.where(frame_rms >= 0.015, duck_lin, 1.0).astype(np.float32)
    # 3-frame moving average (~150 ms) for smooth attack/release without pumping.
    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        target = np.convolve(np.pad(target, (1, 1), mode="edge"), kernel, mode="valid")
    centers = (np.arange(n_frames, dtype=np.float32) + 0.5) * hop
    sample_idx = np.arange(total_samples, dtype=np.float32)
    return np.interp(sample_idx, centers, target).astype(np.float32)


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

    merged: list[dict[str, Any]] = []
    for role, stem_path in (("host_a", wav_a), ("host_b", wav_b)):
        report(f"Aligning isolated stem {sid}/{role} ({engine})")
        res = audio_transcribe.transcribe_audio(
            stem_path,
            runtime,
            engine=engine,
            language=language,
            align_words=True,
            stem_separation="off",
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        words_raw = list(res.words or [])
        if not words_raw and res.segments:
            # Synthesize approximate word timing from segment bounds if an engine omits word entries.
            for seg in res.segments:
                seg_words = str(seg.get("text") or "").split()
                if not seg_words:
                    continue
                s0 = float(seg.get("start") or 0.0)
                s1 = max(s0 + 0.1, float(seg.get("end") or (s0 + len(seg_words) * 0.3)))
                step = (s1 - s0) / len(seg_words)
                for i, token in enumerate(seg_words):
                    words_raw.append({"word": token, "start": s0 + i * step, "end": s0 + (i + 1) * step})

        for item in words_raw:
            token = str(item.get("word") or item.get("text") or "").strip()
            if not token:
                continue
            start_ms = max(0, int(round(float(item.get("start") or 0.0) * 1000.0)))
            end_ms = max(start_ms + 30, int(round(float(item.get("end") or (start_ms / 1000.0 + 0.15)) * 1000.0)))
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
) -> np.ndarray:
    """Normalize an SFX hit so its peak sits at `dialogue_lufs + rel_gain_db` (clamped safely below 0 dBFS)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak < 1e-6:
        return arr
    target_peak_dbfs = max(-42.0, min(-3.0, dialogue_lufs + float(rel_gain_db)))
    target_linear = float(10.0 ** (target_peak_dbfs / 20.0))
    scaled = arr * (target_linear / peak)
    if apply_fade:
        scaled = _apply_edge_fade(scaled)
    return np.clip(scaled, -0.98, 0.98)


def render_scene_sfx_cues(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    runtime: RuntimeConfig,
    *,
    cue_id: str | None = None,
    only_missing: bool = False,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    on_cue_done: Callable[[int, int, dict[str, Any]], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Synthesize Track 3 SFX cues via Stable Audio 3 Medium, save clean 24 kHz hits, and composite."""
    scene = resolve_scene_index(project, scene_index)
    cues = scene.get("sfx_cues") or []
    targets = [c for c in cues if cue_id is None or c["cue_id"] == cue_id]
    if only_missing and cue_id is None:
        targets = [c for c in targets if not resolve_project_file(project_dir, c["file"]).is_file()]
    if not targets:
        return composite_scene_sfx(project, project_dir, scene_index)

    # Step 4 VRAM lifecycle: ensure Haru is evicted before Stable Audio 3 Medium loads.
    haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    for idx, cue in enumerate(targets, start=1):
        req_dur = float(cue.get("duration_s") or 2.0)
        # Stable Audio rounds to integer seconds; give >= 2s generation headroom so decay tails form naturally.
        gen_dur = max(2, int(math.ceil(req_dur)))
        report(f"Synthesizing Track 3 SFX {scene['scene_id']}/{cue['cue_id']} ({idx}/{len(targets)}): {cue['prompt'][:60]}")
        takes = audio_sfx.generate_sfx_takes(
            cue["prompt"],
            gen_dur,
            variations=1,
            role="cue",
            publish_to_gallery=False,
            runtime=runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
        )
        src_path = takes[0].audio_path
        if src_path is None or not src_path.is_file():
            raise H3Error(f"SFX generation returned no file for {cue['cue_id']}.")
        raw_samples = load_mono_24k(src_path)
        max_len = int(round(req_dur * SAMPLE_RATE_NATIVE))
        if len(raw_samples) > max_len:
            raw_samples = raw_samples[:max_len]
        # Store raw full-scale hit cleanly; dialogue-relative gain + smooth envelope are applied non-destructively in composite_scene_sfx.
        peak = float(np.max(np.abs(raw_samples))) if len(raw_samples) else 0.0
        clean = (raw_samples * (0.9 / peak)) if peak > 1e-6 else raw_samples
        dst = resolve_project_file(project_dir, cue["file"])
        pcm.write_wav(np.clip(clean, -0.98, 0.98), SAMPLE_RATE_NATIVE, dst)
        if on_cue_done is not None:
            on_cue_done(idx, len(targets), cue)

    return composite_scene_sfx(project, project_dir, scene_index)


def composite_scene_sfx(project: dict[str, Any], project_dir: Path, scene_index: int) -> Path:
    """CPU-only composite of non-muted scene SFX hits into isolated `scenes/<scene_id>/sfx.wav`."""
    scene = resolve_scene_index(project, scene_index)

    total_samples = int(scene.get("duration_samples") or 0)
    if total_samples <= 0:
        wav_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
        if wav_a.is_file():
            total_samples = len(load_mono_24k(wav_a))
        else:
            total_samples = estimate_scene_samples(scene, SAMPLE_RATE_NATIVE)

    canvas = np.zeros(total_samples, dtype=np.float32)
    word_map = {w["id"]: w for w in (scene.get("words") or [])}
    dialogue_lufs = _dialogue_reference_lufs(project_dir, scene)

    for cue in scene.get("sfx_cues") or []:
        if cue.get("muted"):
            continue
        cue_path = resolve_project_file(project_dir, cue["file"])
        if not cue_path.is_file():
            continue
        hit = load_mono_24k(cue_path)
        hit = _normalize_sfx_relative_to_dialogue(
            hit,
            dialogue_lufs=dialogue_lufs,
            rel_gain_db=float(cue.get("gain_db", -10.0)),
        )
        anchor = word_map.get(cue.get("anchor_word_id") or "")
        anchor_ms = int(anchor["start_ms"]) if anchor else 0
        trigger_ms = max(0, anchor_ms + int(cue.get("offset_ms") or 0))
        start_idx = int(round(trigger_ms * SAMPLE_RATE_NATIVE / 1000.0))
        if start_idx >= total_samples:
            continue
        end_idx = min(total_samples, start_idx + len(hit))
        canvas[start_idx:end_idx] += hit[: end_idx - start_idx]

    if np.any(canvas != 0.0):
        canvas *= _dialogue_duck_envelope(project_dir, scene, total_samples)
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


def build_episode_stems_and_master(project: dict[str, Any], project_dir: Path) -> dict[str, Any]:
    """Assemble sample-locked Track 1, Track 2, Track 3, and Stereo Master at 32 kHz or 48 kHz (0 GB VRAM)."""
    scenes = project.get("scenes") or []
    if not scenes:
        raise H3Error("Add and render at least one scene before mixing.")

    export_sr = int(project.get("export_sample_rate") or 32000)
    if export_sr not in EXPORT_SAMPLE_RATES:
        export_sr = 32000

    chunks_a: list[np.ndarray] = []
    chunks_b: list[np.ndarray] = []
    chunks_sfx: list[np.ndarray] = []

    for idx, sc in enumerate(scenes):
        path_a = resolve_project_file(project_dir, sc["stems"]["host_a_wav"])
        path_b = resolve_project_file(project_dir, sc["stems"]["host_b_wav"])
        if not path_a.is_file() or not path_b.is_file():
            raise H3Error(f"Scene {sc['scene_id']} has missing vocal stems; render it in Step 3 first.")

        sa = load_mono_24k(path_a)
        sb = load_mono_24k(path_b)
        n = max(len(sa), len(sb), FRAME_SAMPLES)
        if len(sa) < n:
            sa = np.pad(sa, (0, n - len(sa)))
        if len(sb) < n:
            sb = np.pad(sb, (0, n - len(sb)))
        sc["duration_samples"] = int(n)

        sfx_path = resolve_project_file(project_dir, sc["stems"]["sfx_wav"])
        if not sfx_path.is_file():
            sfx_path = composite_scene_sfx(project, project_dir, idx)
        ssfx = load_mono_24k(sfx_path)
        if len(ssfx) < n:
            ssfx = np.pad(ssfx, (0, n - len(ssfx)))
        elif len(ssfx) > n:
            ssfx = ssfx[:n]

        chunks_a.append(sa)
        chunks_b.append(sb)
        chunks_sfx.append(ssfx)

    full_a_24 = np.concatenate(chunks_a)
    full_b_24 = np.concatenate(chunks_b)
    full_sfx_24 = np.concatenate(chunks_sfx)

    # Resample all three tracks identically from 24 kHz native -> export_sr (32 kHz or 48 kHz).
    track_a = pcm.resample_audio(full_a_24, SAMPLE_RATE_NATIVE, export_sr)
    track_b = pcm.resample_audio(full_b_24, SAMPLE_RATE_NATIVE, export_sr)
    track_sfx = pcm.resample_audio(full_sfx_24, SAMPLE_RATE_NATIVE, export_sr)

    common_len = min(len(track_a), len(track_b), len(track_sfx))
    track_a = track_a[:common_len]
    track_b = track_b[:common_len]
    track_sfx = track_sfx[:common_len]

    export_dir = project_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    out_t1 = pcm.write_wav(track_a, export_sr, export_dir / "track_1_host_a.wav")
    out_t2 = pcm.write_wav(track_b, export_sr, export_dir / "track_2_host_b.wav")
    out_t3 = pcm.write_wav(track_sfx, export_sr, export_dir / "track_3_sfx.wav")

    spk_a = project["speakers"]["host_a"]
    spk_b = project["speakers"]["host_b"]
    sfx_bus = project.get("sfx_bus") or {"gain_db": 0.0, "pan": 0.0}

    gain_a = float(10.0 ** (float(spk_a.get("volume_db", -0.5)) / 20.0))
    gain_b = float(10.0 ** (float(spk_b.get("volume_db", -0.5)) / 20.0))
    gain_sfx = float(10.0 ** (float(sfx_bus.get("gain_db", 0.0)) / 20.0))

    stereo = (
        _equal_power_pan(track_a * gain_a, float(spk_a.get("pan", -0.20)))
        + _equal_power_pan(track_b * gain_b, float(spk_b.get("pan", 0.20)))
        + _equal_power_pan(track_sfx * gain_sfx, float(sfx_bus.get("pan", 0.0)))
    )
    mastered = pcm.master(stereo, export_sr, target_lufs=-16.0)
    out_master = pcm.write_wav(mastered, export_sr, export_dir / "podcast_master_stereo.wav")

    return {
        "export_sample_rate": export_sr,
        "duration_samples_native": int(len(full_a_24)),
        "duration_samples_export": int(common_len),
        "duration_seconds": round(common_len / float(export_sr), 3),
        "track_1_host_a": str(out_t1),
        "track_2_host_b": str(out_t2),
        "track_3_sfx": str(out_t3),
        "podcast_master_stereo": str(out_master),
    }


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


def _group_speaker_phrases(words: list[dict[str, Any]], *, max_gap_ms: int = 850, max_words: int = 12) -> list[dict[str, Any]]:
    """Group isolated per-speaker word lists into clean subtitle phrases without merging across speakers."""
    phrases: list[dict[str, Any]] = []
    for speaker in ("host_a", "host_b"):
        spk_words = sorted(
            [w for w in words if w["speaker"] == speaker],
            key=lambda item: item["global_start_ms"],
        )
        bucket: list[dict[str, Any]] = []
        for w in spk_words:
            if bucket and (
                w["global_start_ms"] - bucket[-1]["global_end_ms"] > max_gap_ms
                or len(bucket) >= max_words
                or w["scene_id"] != bucket[-1]["scene_id"]
            ):
                phrases.append({
                    "speaker": speaker,
                    "start_ms": bucket[0]["global_start_ms"],
                    "end_ms": bucket[-1]["global_end_ms"],
                    "words": bucket,
                })
                bucket = []
            bucket.append(w)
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
        for w in phrase["words"]:
            gap_cs = max(0, int(round((w["global_start_ms"] - cursor) / 10.0)))
            if gap_cs > 0:
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(2, int(round((w["global_end_ms"] - w["global_start_ms"]) / 10.0)))
            parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(w['word'])}")
            cursor = w["global_end_ms"]
        text_body = " ".join(parts)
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
        text = " ".join(w["word"] for w in phrase["words"])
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
        text = " ".join(w["word"] for w in phrase["words"])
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

    # A production bundle must contain a master built from the current chapters.
    build_episode_stems_and_master(project, project_dir)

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
            for fname in (
                "track_1_host_a.wav",
                "track_2_host_b.wav",
                "track_3_sfx.wav",
                "podcast_master_stereo.wav",
            ):
                fpath = export_dir / fname
                if fpath.is_file():
                    zf.write(fpath, arcname=fname)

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
        tmp_zip.replace(zip_path)
    except Exception:
        if tmp_zip is not None:
            tmp_zip.unlink(missing_ok=True)
        raise

    return zip_path
