"""Per-project and batch cleanup of historical takes across all four project kinds."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from weakref import WeakKeyDictionary

from h3_app.soundstage.results import music_mix_filename, planning_audio, resolve_result, result_settings, take_keys
from h3_app.errors import H3Error
from h3_app.formatting import format_bytes, plural

PROJECT_KINDS = ("soundstage", "storyboard", "dubbing", "remake", "avatar", "podcast", "virtual_host")
KIND_LABELS = {
    "soundstage": "Soundstage",
    "storyboard": "Storyboard",
    "dubbing": "Dubbing",
    "remake": "Remake",
    "avatar": "Avatar",
    "podcast": "Podcast",
    "virtual_host": "Virtual Host",
}
PROJECT_TRANSFER_LOCK = threading.RLock()
_BUSY_CHECKS_LOCK = threading.Lock()
_BUSY_CHECKS: WeakKeyDictionary[Any, dict[str, Callable[[str], str | None]]] = WeakKeyDictionary()


def register_project_busy_check(app: Any, kind: str, check: Callable[[str], str | None]) -> None:
    """Register a page-level active-run checker for ``kind`` tied to ``app``'s lifetime."""
    if app is None or kind not in PROJECT_KINDS:
        return
    with _BUSY_CHECKS_LOCK:
        checks = _BUSY_CHECKS.get(app)
        if checks is None:
            checks = {}
            _BUSY_CHECKS[app] = checks
        checks[kind] = check


def ensure_project_idle(kind: str, project_id: str) -> None:
    """Refuse take cleanup while ``project_id`` has an active page run or queued/running job."""
    with _BUSY_CHECKS_LOCK:
        checks = [by_kind[kind] for by_kind in _BUSY_CHECKS.values() if kind in by_kind]
    for check in checks:
        reason = check(project_id)
        if reason:
            raise H3Error(reason)

    from h3_app.jobs import JOBS

    with JOBS.lock:
        active_jobs = [job for job in JOBS.records.values() if job.finished_at is None and not job.recovered]

    if kind == "storyboard":
        for job in active_jobs:
            if job.family != "storyboard":
                continue
            vals = job.values() if job.snapshot_json else []
            if not vals or (len(vals) >= 2 and str(vals[1]) == project_id):
                raise H3Error("Wait for this storyboard's run to finish before clearing history takes.")
    elif kind == "avatar":
        for job in active_jobs:
            if job.family in {"vidu_s3_avatar", "vidu_s3_avatar_refine", "sensenova_realita_avatar"}:
                values = job.values() if job.snapshot_json else []
                if len(values) < 2 or str(values[1]) == project_id:
                    raise H3Error("Wait for the Avatar render to finish.")
    elif kind == "remake":
        if any(job.family in {"remake", "remake_edit"} for job in active_jobs):
            raise H3Error("Wait for the current Remake to finish before clearing history takes.")
    elif kind == "soundstage":
        soundstage_families = {
            "drama3", "drama3_visuals", "voice_design", "stable_audio",
            "drama3_voice", "drama3_sound", "drama3_prepare", "drama3_preload",
            "drama3_words", "drama3_remix", "zonos3_small",
        }
        if any(job.family in soundstage_families for job in active_jobs):
            raise H3Error("Wait for the current Soundstage run to finish before clearing history takes.")
    elif kind == "dubbing":
        from h3_app.dubbing.tools import FAMILY_ANALYZE, FAMILY_DUB, FAMILY_LINES, FAMILY_WORDS

        dubbing_families = {
            FAMILY_ANALYZE, FAMILY_LINES, FAMILY_DUB, FAMILY_WORDS,
            "dubbing_lip_sync", "dubbing_lip_sync_detect", "dubbing_lip_sync_assemble",
            "dubbing_refine", "dubbing_enhance",
        }
        if any(job.family in dubbing_families for job in active_jobs):
            raise H3Error("Wait for the current Dubbing operation to finish before clearing history takes.")
    elif kind == "podcast":
        podcast_families = {
            "podcast_render", "podcast_align", "podcast_sfx",
            "podcast_voice_design", "podcast_haru", "podcast_refine",
        }
        for job in active_jobs:
            if job.family not in podcast_families:
                continue
            vals = job.values() if job.snapshot_json else []
            if not vals or str(vals[0]) == project_id:
                raise H3Error("Wait for this Podcast job to finish before modifying or clearing its files.")


def _unlink_tracked(path: Path) -> tuple[int, int]:
    """Delete a regular non-symlink file and return ``(removed_count, freed_bytes)``."""
    try:
        if not path.is_file() or path.is_symlink():
            return 0, 0
        size = path.stat().st_size
        path.unlink(missing_ok=True)
        return 1, size
    except OSError:
        return 0, 0


def _clear_directory_files(directory: Path, *, remove_root: bool = False) -> tuple[int, int]:
    """Remove all regular files under ``directory`` and prune emptied subdirectories."""
    if not directory.is_dir() or directory.is_symlink():
        return 0, 0
    removed_files = 0
    freed_bytes = 0
    root_resolved = directory.resolve()
    for dirpath, _dirnames, filenames in os.walk(directory, topdown=False):
        current_dir = Path(dirpath)
        for filename in filenames:
            count, size = _unlink_tracked(current_dir / filename)
            removed_files += count
            freed_bytes += size
        try:
            if current_dir.resolve() == root_resolved and not remove_root:
                continue
            current_dir.rmdir()
        except OSError:
            continue
    return removed_files, freed_bytes


def _take_mark_tuple(entry: Mapping[str, Any]) -> tuple[float, str, str] | None:
    try:
        return (
            round(float(entry["start"]), 3),
            str(entry.get("speaker") or ""),
            str(entry["translation"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _derive_legacy_dubbing_take_keys(
    sess_dir: Path,
    sess_data: Mapping[str, Any],
    runtime,
    *,
    existing_stems: set[str] | None,
) -> set[str]:
    """Derive active Drama 3 take keys for pre-aa76daa or imported sessions without starting servers."""
    from h3_app.drama3.serving import generate as d3_generate, takes as take_store
    from h3_app.drama3.serving.speech import LineSpeaker
    from h3_app.audio.speakers import load_speaker
    from h3_app.dubbing import session as dub_sessions, voices as dub_voices

    segments = sess_data.get("segments")
    if not isinstance(segments, list) or not segments:
        return set()
    translated_indices = [
        idx for idx, seg in enumerate(segments)
        if isinstance(seg, dict) and seg.get("translation") and "start" in seg and "end" in seg
    ]
    if not translated_indices:
        return set()

    sess_obj = dub_sessions.Session(sess_dir, dict(sess_data))
    refs_dir = sess_dir / "references"
    digest_cache: dict[Path, str] = {}

    def clip_digest(path: Path) -> str | None:
        try:
            resolved = path.resolve()
            if not resolved.is_file():
                return None
            cached = digest_cache.get(resolved)
            if cached is None:
                cached = digest_cache[resolved] = d3_generate.reference_digest(resolved)
            return cached
        except OSError:
            return None

    def segment_clip(seg: Mapping[str, Any]) -> Path:
        return refs_dir / f"clip_{float(seg['start']):.3f}_{float(seg['end']):.3f}.wav"

    speaker_presets: dict[str, tuple[str, str]] = {}
    for spk, cfg in dub_voices.speaker_settings(sess_obj).items():
        voice = cfg.get("voice")
        if not voice or voice == dub_voices.ORIGINAL_VOICE:
            continue
        try:
            preset = load_speaker(voice, runtime)
        except H3Error:
            continue
        digest = clip_digest(preset.audio)
        if digest:
            speaker_presets[spk] = (digest, preset.transcript)

    speaker_best: dict[str, tuple[str, str]] = {}
    clean_set: set[int] | None = None
    if refs_dir.is_dir():
        try:
            clean_set = dub_voices.clean_lines(segments, dub_voices.speaker_activity(sess_obj))
        except Exception:
            clean_set = None

    def candidate_refs_for(idx: int) -> list[tuple[str, str]]:
        seg = segments[idx]
        spk = str(seg.get("speaker") or "")
        if spk in speaker_presets:
            return [speaker_presets[spk]]
        if not refs_dir.is_dir():
            return []
        refs: list[tuple[str, str]] = []
        seen_ref: set[tuple[str, str]] = set()

        def add_clip(path: Path, transcript: str) -> None:
            digest = clip_digest(path)
            if digest:
                pair = (digest, str(transcript or ""))
                if pair not in seen_ref:
                    seen_ref.add(pair)
                    refs.append(pair)

        source_txt = str(seg.get("source") or "")
        add_clip(segment_clip(seg), source_txt or str(seg.get("translation") or ""))
        if clean_set is not None:
            try:
                best_clean = dub_voices.nearest_clean(segments, idx, clean_set)
                if best_clean is not None:
                    trimmed_seg, trimmed_txt = dub_voices.trim_reference_segment(sess_obj, segments[best_clean])
                    add_clip(segment_clip(trimmed_seg), trimmed_txt)
            except Exception:
                pass
        if spk not in speaker_best:
            best_spk = dub_voices.speaker_reference(segments, spk)
            if best_spk is None and segments:
                best_spk = max(
                    range(len(segments)),
                    key=lambda i: (float(segments[i]["end"]) - float(segments[i]["start"]))
                    if segments[i].get("source") else -1.0,
                )
            if best_spk is not None:
                d = clip_digest(segment_clip(segments[best_spk]))
                if d:
                    speaker_best[spk] = (d, str(segments[best_spk].get("source") or ""))
        if spk in speaker_best and speaker_best[spk] not in seen_ref:
            seen_ref.add(speaker_best[spk])
            refs.append(speaker_best[spk])
        return refs

    # Sampling presets from h3_app.dubbing.pipeline.VOICE_PRESETS (without importing heavy pipeline deps).
    presets = ((0.7, 0.7, 30), (1.0, 0.9, 0), (2.0, 1.0, 30))
    engines: list[str | None] = [None]
    last_output = sess_data.get("last_output")
    if last_output:
        snap_model = result_settings(str(last_output)).get("drama3_model")
        if isinstance(snap_model, str) and snap_model:
            engines.append(snap_model)
    try:
        current_engine = LineSpeaker(runtime).take_engine_id
        if isinstance(current_engine, str) and current_engine and current_engine not in engines:
            engines.append(current_engine)
    except Exception:
        pass

    derived: set[str] = set()
    for engine in engines:
        for temp, top_p, top_k in presets:
            sampling = {"temperature": temp, "top_p": top_p, "top_k": top_k}
            occurrences: dict[str, int] = {}
            for idx in translated_indices:
                seg = segments[idx]
                translation = str(seg.get("translation") or "")
                candidate_texts = list(dict.fromkeys(
                    t for t in (translation, str(seg.get("drama3_text") or "").strip()) if t
                ))
                speaker = f"dub:{seg.get('speaker') or ''}"
                ref_pairs = candidate_refs_for(idx)
                for text_val in candidate_texts:
                    budget = d3_generate.frame_budget(text_val, d3_generate.MAX_FRAMES)
                    for ref_digest, transcript in ref_pairs:
                        content = take_store.take_key(
                            speaker=speaker,
                            text=text_val,
                            reference=ref_digest,
                            transcript=transcript,
                            sampling=sampling,
                            max_new_tokens=budget,
                            engine=engine,
                        )
                        occ = occurrences.get(content, 0)
                        occurrences[content] = occ + 1
                        key = take_store.occurrence_key(content, occ)
                        if existing_stems is None or key in existing_stems:
                            derived.add(key)
    return derived


def session_active_drama3_take_keys(
    sess_dir: Path,
    sess_data: Mapping[str, Any],
    runtime,
    *,
    existing_stems: set[str] | None = None,
) -> set[str]:
    """Collect active Drama 3 take keys for one Dubbing session (explicit + legacy fallback)."""
    return _session_active_drama3_take_keys(
        sess_dir, sess_data, runtime, existing_stems=existing_stems
    )


def _session_active_drama3_take_keys(
    sess_dir: Path,
    sess_data: Mapping[str, Any],
    runtime,
    *,
    existing_stems: set[str] | None = None,
) -> set[str]:
    """Collect active Drama 3 take keys for one Dubbing session (explicit + legacy fallback)."""
    protected: set[str] = {str(k) for k in (sess_data.get("last_take_keys") or ()) if k}

    segments = sess_data.get("segments") or ()
    current_marks: set[tuple[float, str, str]] = set()
    speakerless_marks: set[tuple[float, str]] = set()
    for seg in segments:
        if not isinstance(seg, Mapping) or not seg.get("translation"):
            continue
        mark = _take_mark_tuple(seg)
        if mark is not None:
            current_marks.add(mark)
            speakerless_marks.add((mark[0], mark[2]))

    for entry in sess_data.get("dub_auditions") or ():
        if _take_mark_tuple(entry) in current_marks:
            protected.update(row["id"] for row in entry.get("rows", ()) if row.get("id"))

    raw_line_entries = sess_data.get("line_take_keys")
    has_line_entries = False
    if isinstance(raw_line_entries, list):
        for entry in raw_line_entries:
            if not isinstance(entry, Mapping):
                continue
            key = str(entry.get("reason") or "").strip()
            if not key or key == "failed":
                continue
            has_line_entries = True
            mark = _take_mark_tuple(entry)
            if mark is not None and (mark in current_marks or (mark[0], mark[2]) in speakerless_marks):
                protected.add(key)

    if not protected and not has_line_entries:
        protected |= _derive_legacy_dubbing_take_keys(
            sess_dir, sess_data, runtime, existing_stems=existing_stems,
        )
    return protected


def _active_drama3_take_keys(
    store,
    runtime,
    *,
    existing_stems: set[str] | None = None,
) -> set[str]:
    """Return every Drama 3 take key still referenced by any Soundstage mix or Dubbing session."""
    from h3_app.dubbing import projects as dubbing_projects, session as dub_sessions

    protected: set[str] = set()
    if store is not None:
        with store.connect() as db:
            rows = db.execute("SELECT result FROM soundstage_projects WHERE result IS NOT NULL").fetchall()
        for row in rows:
            res_path = resolve_result(row["result"], runtime.output_dir)
            if res_path is None:
                continue
            protected.update(take_keys(result_settings(res_path)))

    sess_root = dub_sessions.sessions_dir(runtime)
    session_ids: set[str] = set(dubbing_projects.retained_sessions(runtime))
    if sess_root.is_dir():
        cutoff = time.time() - dub_sessions.KEEP_SECONDS
        try:
            for folder in sess_root.iterdir():
                if not folder.is_dir():
                    continue
                manifest = folder / dub_sessions.MANIFEST
                try:
                    mtime = (manifest if manifest.is_file() else folder).stat().st_mtime
                except OSError:
                    continue
                if mtime >= cutoff:
                    session_ids.add(folder.name)
        except OSError:
            pass

    for session_id in session_ids:
        if not session_id:
            continue
        sess_dir = sess_root / session_id
        manifest = sess_dir / dub_sessions.MANIFEST
        try:
            sess_data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(sess_data, dict):
            protected |= _session_active_drama3_take_keys(
                sess_dir, sess_data, runtime, existing_stems=existing_stems,
            )
    return protected


def _prune_unreferenced_drama3_takes(
    store,
    runtime,
    *,
    takes_dir: Path | None = None,
) -> tuple[int, int, int]:
    from h3_app.drama3.serving.takes import takes_root

    root = Path(takes_dir) if takes_dir is not None else takes_root(runtime)
    if not root.is_dir():
        return 0, 0, 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0, 0, 0
    existing_stems = {
        entry.stem
        for entry in entries
        if entry.is_file() and not entry.is_symlink()
        and entry.suffix.lower() == ".wav" and not entry.name.startswith(".")
    }
    protected = _active_drama3_take_keys(store, runtime, existing_stems=existing_stems)
    removed_takes = 0
    removed_files = 0
    freed_bytes = 0
    for entry in entries:
        try:
            if not entry.is_file() or entry.is_symlink():
                continue
            if entry.suffix.lower() == ".wav" and not entry.name.startswith("."):
                if entry.stem not in protected:
                    count, size = _unlink_tracked(entry)
                    removed_takes += count
                    removed_files += count
                    freed_bytes += size
            elif entry.name.startswith(".") and entry.name.endswith(".tmp"):
                count, size = _unlink_tracked(entry)
                removed_files += count
                freed_bytes += size
        except OSError:
            continue
    return removed_takes, removed_files, freed_bytes


def _prune_soundstage_stills(
    payload: Any,
    result_path: Path | None,
    plan_audio: Path,
    output_dir: Path,
) -> tuple[int, int]:
    """Delete unreferenced stills images, effect masks/depth caches, and superseded plan dirs."""
    from h3_app.soundstage import visuals

    removed_files = 0
    freed_bytes = 0
    active_audio = result_path if result_path is not None else plan_audio
    stills_folder = visuals.stills_dir(active_audio, output_dir)
    if stills_folder.is_dir() and (stills_folder / visuals.STILLS_RECORD).is_file():
        try:
            record = json.loads((stills_folder / visuals.STILLS_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict):
            keep_names: set[str] = {visuals.STILLS_RECORD}
            for shot in record.get("shots") or ():
                if isinstance(shot, dict):
                    if shot.get("image"):
                        keep_names.add(str(shot["image"]))
                    if shot.get("draft"):
                        keep_names.add(str(shot["draft"]))
            for portrait in (record.get("portraits") or {}).values():
                if isinstance(portrait, dict) and portrait.get("image"):
                    keep_names.add(str(portrait["image"]))

            try:
                entries = list(stills_folder.iterdir())
            except OSError:
                entries = []
            for entry in entries:
                if (
                    entry.is_file()
                    and not entry.is_symlink()
                    and entry.suffix.lower() in {".jpg", ".png"}
                    and entry.name not in keep_names
                ):
                    count, size = _unlink_tracked(entry)
                    removed_files += count
                    freed_bytes += size

            active_prefixes = tuple(f"{name}." for name in keep_names)
            protected_masks = {
                region["mask"]
                for fix in (payload.get("video_effect_regions") or {}).values()
                if isinstance(payload, dict) and isinstance(fix, dict)
                for region in (fix.get("regions") or {}).values()
                if isinstance(region, dict) and isinstance(region.get("mask"), str)
            }
            from h3_app.soundstage.effect_cache import SIDECAR_FOLDERS

            for sub_name in SIDECAR_FOLDERS:
                sub = stills_folder / sub_name
                if not sub.is_dir() or sub.is_symlink():
                    continue
                try:
                    artifacts = list(sub.iterdir())
                except OSError:
                    artifacts = []
                for artifact in artifacts:
                    if (
                        artifact.is_file()
                        and not artifact.is_symlink()
                        and not artifact.name.startswith("_")
                        and not artifact.name.startswith(active_prefixes)
                        and artifact.name not in protected_masks
                    ):
                        count, size = _unlink_tracked(artifact)
                        removed_files += count
                        freed_bytes += size

    if result_path is not None:
        count, size = _unlink_tracked(visuals.plan_path(plan_audio))
        removed_files += count
        freed_bytes += size
        c2, s2 = _clear_directory_files(visuals.stills_dir(plan_audio, output_dir), remove_root=True)
        removed_files += c2
        freed_bytes += s2

    return removed_files, freed_bytes


def _prune_soundstage_music_mixes(store, runtime) -> tuple[int, int]:
    """Delete cached background-music mixes not referenced by any Soundstage project."""
    from h3_app.soundstage.music_state import applied_music, desired_music, music_mix_id

    music_mixes_dir = Path(runtime.output_dir) / "h3" / ".soundstage" / "music-mixes"
    if not music_mixes_dir.is_dir() or music_mixes_dir.is_symlink():
        return 0, 0

    active_mix_files: set[str] = set()
    with store.connect() as db:
        all_rows = db.execute(
            "SELECT payload, result FROM soundstage_projects WHERE result IS NOT NULL"
        ).fetchall()
    for row in all_rows:
        res_p = resolve_result(row["result"], runtime.output_dir)
        if res_p is None:
            continue
        try:
            res_stat = res_p.stat()
            pdata = json.loads(row["payload"]) if row["payload"] else {}
        except (OSError, TypeError, ValueError):
            continue
        if not isinstance(pdata, dict):
            continue
        for mcfg in (applied_music(pdata), desired_music(pdata)):
            mid = music_mix_id(mcfg)
            if mid:
                active_mix_files.add(music_mix_filename(res_p, res_stat.st_mtime_ns, mid))

    removed_files = 0
    freed_bytes = 0
    try:
        mix_entries = list(music_mixes_dir.iterdir())
    except OSError:
        mix_entries = []
    for entry in mix_entries:
        if (
            entry.is_file()
            and not entry.is_symlink()
            and entry.suffix.lower() == ".mp3"
            and entry.name not in active_mix_files
        ):
            count, size = _unlink_tracked(entry)
            removed_files += count
            freed_bytes += size
    return removed_files, freed_bytes


def _clear_soundstage_history_takes(
    project_id: str,
    *,
    store,
    runtime,
    takes_dir: Path | None = None,
    prune_shared: bool = True,
    prune_drama3: bool | None = None,
    prune_music: bool | None = None,
) -> dict[str, Any]:
    if store is None:
        raise H3Error("Workspace store is unavailable.")

    try:
        payload, result = store.soundstage_project(project_id)
    except ValueError as exc:
        raise H3Error(f'Soundstage project "{project_id}" no longer exists.') from exc

    result_path = resolve_result(result, runtime.output_dir)
    kept_takes = len(take_keys(result_settings(result_path))) if result_path else 0

    do_drama3 = prune_shared if prune_drama3 is None else prune_drama3
    do_music = prune_shared if prune_music is None else prune_music
    removed_takes, removed_files, freed_bytes = (
        _prune_unreferenced_drama3_takes(store, runtime, takes_dir=takes_dir)
        if do_drama3
        else (0, 0, 0)
    )
    stills_files, stills_bytes = _prune_soundstage_stills(
        payload, result_path, planning_audio(project_id, runtime.output_dir), Path(runtime.output_dir),
    )
    mix_files, mix_bytes = (
        _prune_soundstage_music_mixes(store, runtime)
        if do_music
        else (0, 0)
    )

    return {
        "name": project_id,
        "kept_takes": kept_takes,
        "removed_takes": removed_takes,
        "removed_files": removed_files + stills_files + mix_files,
        "freed_bytes": freed_bytes + stills_bytes + mix_bytes,
    }


def _clear_dubbing_history_takes(
    project_id: str,
    *,
    store,
    runtime,
    prune_shared: bool = True,
) -> dict[str, Any]:
    from h3_app.drama3.serving.takes import takes_root
    from h3_app.dubbing import lip_sync, projects as dubbing_projects

    _data, session = dubbing_projects.load(runtime, project_id)
    root = takes_root(runtime)
    existing_stems: set[str] | None = None
    if root.is_dir():
        try:
            existing_stems = {
                entry.stem
                for entry in root.iterdir()
                if entry.is_file() and not entry.is_symlink()
                and entry.suffix.lower() == ".wav" and not entry.name.startswith(".")
            }
        except OSError:
            existing_stems = None
    active_line_keys = _session_active_drama3_take_keys(
        session.root, session.data, runtime, existing_stems=existing_stems,
    )
    kept_takes = len(active_line_keys)
    removed_takes = 0
    removed_files = 0
    freed_bytes = 0

    last_output = session.data.get("last_output")
    if last_output:
        ls_outcome = lip_sync.clear_lip_sync_history_takes(Path(str(last_output)))
        kept_takes += int(ls_outcome["kept_takes"])
        removed_takes += int(ls_outcome["removed_takes"])
        removed_files += int(ls_outcome["removed_files"])
        freed_bytes += int(ls_outcome["freed_bytes"])

    for cache_dir in (session.root / "timed", session.root / "stems"):
        c, s = _clear_directory_files(cache_dir, remove_root=True)
        removed_files += c
        freed_bytes += s

    t_rm, f_rm, b_rm = _prune_unreferenced_drama3_takes(store, runtime) if prune_shared else (0, 0, 0)
    return {
        "name": project_id,
        "kept_takes": kept_takes,
        "removed_takes": removed_takes + t_rm,
        "removed_files": removed_files + f_rm,
        "freed_bytes": freed_bytes + b_rm,
    }


def _clear_podcast_history_takes(project_id: str, *, runtime) -> dict[str, Any]:
    from h3_app.podcast import post as podcast_post, schema as podcast_schema

    st = podcast_schema.PodcastStore.for_runtime(runtime)
    try:
        proj = st.load(project_id)
    except H3Error as exc:
        raise H3Error(f'Podcast project "{project_id}" no longer exists.') from exc

    pdir = st.project_dir(project_id)
    tl = podcast_schema.compute_timeline(proj, pdir)
    kept_takes = sum(1 for sc in tl["scenes"] if sc["rendered_stems"])
    removed_files = 0
    freed_bytes = 0

    c_mp3, b_mp3 = _clear_directory_files(pdir / podcast_post.MP3_CACHE_DIR, remove_root=True)
    removed_files += c_mp3
    freed_bytes += b_mp3

    export_dir = pdir / "export"
    if export_dir.is_dir() and not export_dir.is_symlink():
        for bundle in export_dir.glob("*.zip"):
            c_zip, b_zip = _unlink_tracked(bundle)
            removed_files += c_zip
            freed_bytes += b_zip

    # Remove orphaned scene folders no longer referenced by podcast_project.json.
    active_scene_ids = {str(sc["scene_id"]) for sc in proj.get("scenes") or []}
    scenes_root = pdir / "scenes"
    if scenes_root.is_dir() and not scenes_root.is_symlink():
        for child in list(scenes_root.iterdir()):
            if child.is_dir() and not child.is_symlink() and child.name not in active_scene_ids:
                c_sc, b_sc = _clear_directory_files(child, remove_root=True)
                removed_files += c_sc
                freed_bytes += b_sc

    return {
        "name": str(proj.get("title") or project_id),
        "kept_takes": kept_takes,
        "removed_takes": 0,
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
    }


def _cleared_summary(removed_takes: int, removed_files: int, freed_bytes: int) -> str:
    freed = f"{format_bytes(freed_bytes)} freed"
    if removed_takes > 0:
        return f"Cleared {plural(removed_takes, 'history take')} ({plural(removed_files, 'file')}, {freed})"
    if removed_files > 0:
        return f"Cleared {plural(removed_files, 'stale take file')} ({freed})"
    return ""


def format_clear_takes_message(
    kind: str,
    name: str,
    *,
    kept_takes: int,
    removed_takes: int,
    removed_files: int,
    freed_bytes: int,
) -> str:
    """Format a user-facing summary for one project's history take cleanup."""
    label = KIND_LABELS.get(kind, kind.title())
    summary = _cleared_summary(removed_takes, removed_files, freed_bytes)
    if summary:
        return f'{summary} from {label} "{name}"; kept {plural(kept_takes, "take")} in use.'
    return f'{label} "{name}" has no history takes to clear ({plural(kept_takes, "take")} in use).'


def build_clear_takes_outcome(
    kind: str,
    project_id: str,
    stats: Mapping[str, Any],
    *,
    default_name: str | None = None,
) -> dict[str, Any]:
    """Normalize per-project clear statistics into the API outcome dictionary."""
    kept_takes = int(stats.get("kept_takes", 0))
    removed_takes = int(stats.get("removed_takes", 0))
    removed_files = int(stats.get("removed_files", 0))
    freed_bytes = int(stats.get("freed_bytes", 0))
    name = str(stats.get("name") or default_name or project_id)
    return {
        "kind": kind,
        "id": project_id,
        "name": name,
        "kept_takes": kept_takes,
        "removed_takes": removed_takes,
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "message": format_clear_takes_message(
            kind,
            name,
            kept_takes=kept_takes,
            removed_takes=removed_takes,
            removed_files=removed_files,
            freed_bytes=freed_bytes,
        ),
    }


def parse_clear_takes_request(body: Any) -> tuple[str, list[tuple[str, str]]]:
    """Validate a single or batch clear-takes JSON body and return ``(mode, [(kind, id), ...])``."""
    if not isinstance(body, dict):
        raise H3Error("Invalid clear history takes request.")
    if "items" in body:
        raw_items = body.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise H3Error("Select at least one project to clear history takes.")
        selections: list[tuple[str, str]] = []
        for entry in raw_items:
            if not isinstance(entry, dict) or not entry.get("kind") or not entry.get("id"):
                raise H3Error("Each item must specify kind and id.")
            selections.append((str(entry["kind"]), str(entry["id"])))
        return "batch", selections
    kind = str(body.get("kind") or "")
    project_id = str(body.get("id") or "")
    if not kind or not project_id:
        raise H3Error("Specify project kind and id.")
    return "single", [(kind, project_id)]


def clear_local_project_history_takes(
    kind: str,
    project_id: str,
    *,
    store,
    runtime,
    on_changed: Callable[[], None] | None = None,
    takes_dir: Path | None = None,
    prune_shared: bool = True,
    prune_drama3: bool | None = None,
    prune_music: bool | None = None,
) -> dict[str, Any]:
    """Clear history takes for one local project, keeping takes in use."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")
    if not str(project_id or "").strip():
        raise H3Error("Specify a project id.")

    with PROJECT_TRANSFER_LOCK:
        ensure_project_idle(kind, project_id)
        if kind == "soundstage":
            stats = _clear_soundstage_history_takes(
                project_id,
                store=store,
                runtime=runtime,
                takes_dir=takes_dir,
                prune_shared=prune_shared,
                prune_drama3=prune_drama3,
                prune_music=prune_music,
            )
        elif kind == "storyboard":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            from h3_app.storyboard.service import StoryboardService

            try:
                stats = StoryboardService(store, lambda: runtime).clear_history_takes(None, project_id)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
        elif kind == "dubbing":
            do_drama3 = prune_shared if prune_drama3 is None else prune_drama3
            stats = _clear_dubbing_history_takes(
                project_id, store=store, runtime=runtime, prune_shared=do_drama3,
            )
        elif kind == "virtual_host":
            raise H3Error("Virtual Hosts have no take history.")
        elif kind == "avatar":
            from h3_app.vidu_s3 import projects as avatar

            root = avatar.workspace_root(runtime, store)
            with avatar.project_lock():
                data = avatar.load_project(root, "imported", project_id)
                takes = data["takes"]
                active = next((t for t in takes if t["id"] == data["active_take"]), None)
                kept = [active] if active else takes[:1]
                if len(kept) < len(takes):
                    data.update(takes=kept, active_take=kept[0]["id"])
                    avatar.save_project(root, "imported", data)
                # Rendered files can also be used by Storyboard and Remake.
                stats = dict(name=data["name"], kept_takes=len(kept), removed_takes=len(takes) - len(kept))
        elif kind == "podcast":
            stats = _clear_podcast_history_takes(project_id, runtime=runtime)
        else:
            from h3_app.remake.project import Projects as RemakeProjects

            projects = RemakeProjects(runtime.output_dir)
            project = projects.load(None, project_id)
            if project is None:
                raise H3Error(f'Remake project "{project_id}" no longer exists.')
            stats = projects.clear_history_takes(project)

        outcome = build_clear_takes_outcome(kind, project_id, stats)
        if on_changed is not None and (outcome["removed_takes"] > 0 or outcome["removed_files"] > 0):
            on_changed()
        return outcome


def clear_local_projects_history_takes(
    items: Sequence[tuple[str, str]],
    *,
    store,
    runtime,
    on_changed: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Batch clear history takes across multiple selected local projects, keeping takes in use."""
    if not items:
        raise H3Error("Select at least one project to clear history takes.")
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_kind, raw_id in items:
        kind = str(raw_kind or "")
        pid = str(raw_id or "")
        if kind not in PROJECT_KINDS:
            raise H3Error(f"Unsupported project kind: {kind!r}")
        if not pid:
            raise H3Error("Each item must specify kind and id.")
        key = (kind, pid)
        if key not in seen:
            seen.add(key)
            deduped.append(key)

    with PROJECT_TRANSFER_LOCK:
        results: list[dict[str, Any]] = []
        cleared_projects = 0
        unchanged_projects = 0
        failed_projects = 0
        total_kept = 0
        total_removed_takes = 0
        total_removed_files = 0
        total_freed_bytes = 0
        pruned_drama3 = False
        pruned_music = False

        for kind, pid in deduped:
            try:
                res = clear_local_project_history_takes(
                    kind,
                    pid,
                    store=store,
                    runtime=runtime,
                    on_changed=None,
                    prune_drama3=not pruned_drama3,
                    prune_music=not pruned_music,
                )
            except H3Error as exc:
                failed_projects += 1
                results.append(
                    {
                        "kind": kind,
                        "id": pid,
                        "name": pid,
                        "error": str(exc),
                        "kept_takes": 0,
                        "removed_takes": 0,
                        "removed_files": 0,
                        "freed_bytes": 0,
                        "message": str(exc),
                    }
                )
                continue
            if kind in {"soundstage", "dubbing"}:
                pruned_drama3 = True
            if kind == "soundstage":
                pruned_music = True
            results.append(res)
            total_kept += res["kept_takes"]
            total_removed_takes += res["removed_takes"]
            total_removed_files += res["removed_files"]
            total_freed_bytes += res["freed_bytes"]
            if res["removed_takes"] > 0 or res["removed_files"] > 0:
                cleared_projects += 1
            else:
                unchanged_projects += 1

        if on_changed is not None and (total_removed_takes > 0 or total_removed_files > 0):
            on_changed()

        processed = len(deduped)
        summary = _cleared_summary(total_removed_takes, total_removed_files, total_freed_bytes)
        if summary:
            headline = f"{summary} across {cleared_projects} of {plural(processed, 'selected project')}."
        elif failed_projects == processed:
            headline = f"Could not clear history takes for {plural(processed, 'selected project')}."
        else:
            headline = (
                f"No history takes to clear across {plural(processed - failed_projects, 'selected project')} "
                f"({plural(total_kept, 'take')} in use)."
            )
        if failed_projects > 0 and failed_projects < processed:
            headline += f" {plural(failed_projects, 'project')} failed."

        return {
            "processed": processed,
            "cleared_projects": cleared_projects,
            "unchanged_projects": unchanged_projects,
            "failed_projects": failed_projects,
            "kept_takes": total_kept,
            "removed_takes": total_removed_takes,
            "removed_files": total_removed_files,
            "freed_bytes": total_freed_bytes,
            "message": headline,
            "results": results,
        }
