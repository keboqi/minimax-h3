"""Chunked, parallel Drama 3 generation through a managed SGLang-Omni server."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
import contextvars
from dataclasses import dataclass, field, replace
import hashlib
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Iterator
import uuid

import numpy as np
import requests

from h3_app import stable_audio
from h3_app.soundstage import sounds as soundstage_sounds
from h3_app.soundstage.results import CHARACTER_POSITIONS, SOUNDSTAGE_FAMILY, is_narrator, result_settings, script_fingerprint
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate, fresh_audio
from h3_app.jobs import CURRENT_JOB, JOBS, check_cancelled
from h3_app.provenance import write_snapshot
from h3_app.workflows.drama3 import MAX_FRAMES, SPEAKER_TAG, request_cast, speaker_label
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from . import audio, environment, native_server, renderer, rooms, server as server_mod, takes as take_store
from .alignment import take_audio_digest
from .comfy import ComfyDrama3Server
from .config import BACKEND_COMFYUI, BACKEND_DRAMA3_SERVE, BACKEND_SGLANG, load_drama3_settings
from .native_server import NativeServerSettings, shared_native_server
from .cue_timing import normalized
from .planner import Chunk, expected_seconds, plan_turns_chunks, spoken_text
from .renderer import (
    MAX_SPEAKER_GAIN_DB,
    NEAR_ROOM_SEND,
    OWN_SPACE_EFFECTS,
    ROOM_EFFECTS,
    RenderContext as _Render,
    Spans,
    _decoded_sound,
    _edge_texts,
    _place_reactions,
    _render,
    _sound_clip,
    _sound_span,
    placed_sound as _placed_sound,
    render_ast as _render_ast,
    scene_room as _scene_room,
    speaker_gains,
    speaker_positions,
    voice_room as _voice_room,
)
from .server import ServerSettings, SpeechRequestError, ensure_model, persist_caches, shared_server
from .speaker_effects import DISTANCE_TAGS, ROOM_EFFECT_ROOMS, SPACE_EFFECTS, apply_speaker_effects
from .tree import (
    ParallelNode,
    PauseNode,
    SequentialNode,
    SoundNode,
    SpeechNode,
    TreeNode,
    is_sound_only_node,
    iter_parallel_nodes,
    iter_sound_nodes,
    iter_speech_nodes,
    parse_drama3_tree,
    script_cue_phrases,
    strip_drama3_sound_tags,
)

LABEL = "SGLang-Omni"
FRAMES_PER_SECOND = 21.5
# SGLang-Omni's Drama 3 request builder rejects max_new_tokens above this (~95 s of speech).
SERVER_MAX_NEW_TOKENS = 2048
HEARTBEAT_SECONDS = 5.0
# A take that clearly failed its check is generated again this many times even with retries off.
AUTOMATIC_RETRIES = 1
# Dropped connections and server errors are retried this many times, independent of take checks.
TRANSPORT_RETRIES = 2
TRANSPORT_BACKOFF_SECONDS = 2.0


@dataclass
class Take:
    chunk: Chunk
    samples: np.ndarray
    rate: int
    attempts: int  # 0 for a saved take
    check: audio.TakeCheck | None
    wav: bytes = b""  # the server's response, saved for reuse
    line_bounds: list[tuple[int, int]] | None = None  # tidied audio at take.rate
    line_words: list[list[tuple[str, float, float]]] | None = None  # each line's words, seconds in the tidied take
    alignment_scale: float = 1.0  # effect-only time scaling, after inserted holds
    alignment_holds: list[tuple[float, float]] = field(default_factory=list)


def frame_budget(text: str, limit: int) -> int:
    """Stop a runaway take early: generous for the text, never above the request's cap."""
    seconds = expected_seconds(text) * 2.5 + 5.0
    return int(max(256, min(limit, MAX_FRAMES, SERVER_MAX_NEW_TOKENS, seconds * FRAMES_PER_SECOND)))


@contextmanager
def _request_pool(workers: int, prefix: str):
    """A request pool whose exit never waits for in-flight requests.

    An interrupt or a failed chunk returns at once instead of after the slowest
    running request (up to the request timeout); ``stopped`` tells running
    workers not to send further attempts.
    """
    stopped = threading.Event()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=prefix)
    try:
        yield pool, stopped
    finally:
        stopped.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _request_speech(server, payload: dict, stopped: threading.Event) -> bytes:
    """One speech request, retried after a dropped connection or a server failure (HTTP 5xx)."""
    for attempt in range(TRANSPORT_RETRIES + 1):
        if stopped.is_set():
            raise H3Error("Drama 3 generation was stopped.")
        try:
            return server.speech(payload)
        except (requests.ConnectionError, SpeechRequestError) as exc:
            if (isinstance(exc, SpeechRequestError) and exc.rejected_line) or attempt == TRANSPORT_RETRIES:
                raise
        stopped.wait(TRANSPORT_BACKOFF_SECONDS * (attempt + 1))
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Attempt:
    wav: bytes
    samples: np.ndarray
    rate: int
    check: audio.TakeCheck
    number: int  # 1-based attempt that produced this take


def best_take(server, *, text: str, reference: Path | None, transcript: str | None, max_new_tokens: int,
              sampling: dict, attempts: int, stopped: threading.Event,
              retry_sampling: dict | None = None, min_duration_ratio: float = 0.0) -> Attempt:
    """Generate up to ``attempts`` takes of one line; the first that passes its check, else the best."""
    best = None
    failed_attempts: list[Attempt] = []
    expected_source = re.sub(r"\([^()]{1,40}\)", " ", text)
    expected = expected_seconds(expected_source)
    for number in range(1, attempts + 1):
        attempt_sampling = sampling
        if number > 1:
            if retry_sampling is not None:
                attempt_sampling = retry_sampling
                if number > 2 and attempt_sampling.get("seed") is not None:
                    attempt_sampling = {
                        **attempt_sampling,
                        "seed": (int(attempt_sampling["seed"]) + 7919 * (number - 2)) & 0x7FFFFFFF,
                    }
            elif isinstance(sampling, dict) and sampling.get("seed") is not None:
                attempt_sampling = {
                    **sampling,
                    "seed": (int(sampling["seed"]) + 7919 * (number - 1)) & 0x7FFFFFFF,
                }
        payload = server.payload(text=text, reference=reference, transcript=transcript,
                                 max_new_tokens=max_new_tokens, sampling=attempt_sampling)
        try:
            wav = _request_speech(server, payload, stopped)
        except SpeechRequestError as exc:
            # An empty generation is a failed take too. Previously it escaped
            # before the automatic retry, unlike decoded audio failing its check.
            if not exc.no_audio:
                raise
            if number < attempts:
                continue
            if best is not None:
                return best
            raise
        samples, rate = audio.decode_wav(wav)
        fps = float(getattr(server, "frames_per_second", FRAMES_PER_SECOND) or FRAMES_PER_SECOND)
        check = audio.check_take(samples, rate, expected, max_seconds=max_new_tokens / fps)
        if check.ok and expected >= 3.0 and check.seconds < expected * min_duration_ratio:
            check = replace(check, ok=False, reason=f"preview ended early ({check.seconds:.1f}s for ~{expected:.1f}s of text)")
        attempt = Attempt(wav, samples, rate, check, number)
        if check.ok:
            return attempt
        failed_attempts.append(attempt)
        if best is None or check.score < best.check.score:
            best = attempt
    if len(failed_attempts) >= 2:
        try:
            from h3_app.audio import decision_qc
            from h3_app.llm import decisions

            if decisions.key_or_none("") is not None:
                waveforms = [(att.samples, att.rate) for att in failed_attempts]
                verdict = decision_qc.evaluate_speech_takes_batch(
                    waveforms, text=expected_source, direction=text, voice_ref=reference,
                )
                if verdict and 0 <= int(verdict["winner_index"]) < len(failed_attempts):
                    return failed_attempts[int(verdict["winner_index"])]
        except Exception:
            pass
    return best


def _rank_performances(groups: list[list[Take]], reference: Path, directions: list[str]):
    from h3_app.audio import decision_qc

    lines = [([(take.samples, take.rate) for take in group],
              spoken_text(group[0].chunk.text), direction)
             for group, direction in zip(groups, directions, strict=True)]
    verdicts = decision_qc.evaluate_speech_lines(lines, voice_ref=reference)
    return [_select_performance(group, verdict) for group, verdict in zip(groups, verdicts, strict=True)]


def _select_performance(performances: list[Take], verdict):
    """Never prefer a failed take to a usable one."""
    scores = {row["take_index"]: row for row in (verdict or {}).get("all", ())}
    usable = [i for i, take in enumerate(performances) if take.check.ok]
    if verdict and verdict["winner_index"] in usable:
        selected = verdict["winner_index"]
    elif usable:
        selected = max(usable, key=lambda i: scores.get(i, {}).get("score", -1))
    else:
        selected = min(range(len(performances)), key=lambda i: performances[i].check.score)
    return selected, scores


def _speech_history(keys, previous, pick):
    """Resolve project-specific choices without overwriting shared content-keyed WAVs."""
    history = {}
    applied = False
    for index, base in keys.items():
        chunk = previous.get(index, {})
        if chunk.get("base_take") != base:
            continue
        rows = [row for row in chunk.get("auditions", ()) if re.fullmatch(r"ss[0-9a-f]{32}", row.get("id", ""))]
        current = chunk.get("take")
        if not any(row["id"] == current for row in rows):
            continue
        if pick and pick[0] == current:
            if not any(row["id"] == pick[1] and row["ok"] for row in rows):
                raise H3Error("Choose a usable take from this line.")
            current = pick[1]
            applied = True
        keys[index] = current
        history[index] = rows
    if pick and not applied:
        raise H3Error("That line changed. Generate speech before switching takes.")
    return history


# (resolved path, size, mtime_ns) -> content digest, so unchanged clips are not re-hashed every job.
_REFERENCE_DIGESTS: dict[tuple[str, int, int], str] = {}
_REFERENCE_DIGESTS_LOCK = threading.Lock()


def reference_digest(source: Path) -> str:
    stat = source.stat()
    key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
    with _REFERENCE_DIGESTS_LOCK:
        digest = _REFERENCE_DIGESTS.get(key)
    if digest is None:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:24]
        with _REFERENCE_DIGESTS_LOCK:
            if len(_REFERENCE_DIGESTS) > 256:
                _REFERENCE_DIGESTS.clear()
            _REFERENCE_DIGESTS[key] = digest
    return digest


_reference_digest = reference_digest


def stage_reference(path: str, media_dir: Path) -> Path:
    """Copy a clip under a content-keyed staging path."""
    source = Path(path)
    digest = _reference_digest(source)
    target = media_dir / "references" / f"{digest}{source.suffix.lower() or '.wav'}"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return target


def _staged_reference(path: str, media_dir: Path) -> Path:
    """Copy a clip under the server's allowed media path, keyed by content."""
    return stage_reference(path, media_dir)


def _with_heartbeat(label: str, work: Callable[[Callable[[str], None]], object]) -> Iterator[GenerationUpdate]:
    """Run blocking work in a thread, reporting its latest progress message.

    The thread runs in this job's context, so the work's cancellation checks see an
    Interrupt. The generator returns the work's result (``result = yield from ...``).
    """
    context = contextvars.copy_context()
    result, error, latest = [], [], [label]

    def run():
        try:
            result.append(context.run(work, lambda message: latest.__setitem__(0, message)))
        except BaseException as exc:  # surfaced on the generator's thread
            error.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    thread.start()
    while thread.is_alive():
        check_cancelled()
        thread.join(HEARTBEAT_SECONDS)
        if thread.is_alive():
            check_cancelled()
            yield GenerationUpdate(None, f"{latest[0]} ({time.monotonic() - started:.0f}s)")
    if error:
        raise error[0]
    return result[0]


def _ready_server(settings, server, label, free_gpu, hf_token, *, evict=True) -> Iterator[GenerationUpdate]:
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    yield from _with_heartbeat(f"Preparing the {label} environment",
                               lambda _progress: environment.prepare(settings.venv))
    yield from _with_heartbeat("Downloading the Drama 3 checkpoint",
                               lambda _progress: ensure_model(settings, token=hf_token))
    yield from _with_heartbeat(f"Starting {label}",
                               lambda report: server.ensure_ready(free_gpu, report, evict=evict))


def _ready_native_server(settings, server, label, free_gpu, hf_token, *, evict=True) -> Iterator[GenerationUpdate]:
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    if not getattr(settings, "endpoint_url", ""):
        yield from _with_heartbeat("Downloading the Drama 3 checkpoint",
                                   lambda _progress: ensure_model(settings, token=hf_token))
    yield from _with_heartbeat(f"Starting {label}",
                               lambda report: server.ensure_ready(free_gpu, report, evict=evict))


def _resolve_backend(runtime, *, default_label: str = LABEL):
    cfg = load_drama3_settings()
    if cfg.backend == BACKEND_COMFYUI:
        comfy_server = ComfyDrama3Server(
            runtime, model_key=cfg.comfy_model, experts=cfg.comfy_experts
        )
        return cfg, None, comfy_server, comfy_server.label
    # Preserve unit tests that patch `generate.shared_server` without setting H3_DRAMA3_BACKEND.
    sglang_mocked = (
        shared_server is not server_mod.shared_server
        and shared_native_server is native_server.shared_native_server
        and not os.environ.get("H3_DRAMA3_BACKEND")
    )
    if cfg.backend == BACKEND_DRAMA3_SERVE and not sglang_mocked:
        n_settings = NativeServerSettings.from_environment(
            runtime, checkpoint_override=cfg.native_checkpoint
        )
        n_server = shared_native_server(n_settings)
        return cfg, n_settings, n_server, n_server.label
    settings = ServerSettings.from_environment(runtime)
    return cfg, settings, shared_server(settings), default_label


def _ready_backend(cfg, settings, server, label, free_gpu, hf_token,
                   *, evict=True, warmup=False) -> Iterator[GenerationUpdate]:
    if evict:
        from h3_app.audio.serving.zonos3_client import release_zonos3_for_job
        from h3_app.audio.serving.s2pro import release_s2pro_for_job

        release_zonos3_for_job("drama3_switch")
        release_s2pro_for_job("drama3_switch")
    if cfg.backend == BACKEND_COMFYUI:
        yield from _with_heartbeat(
            f"Preparing {label} Drama 3",
            lambda report: server.ensure_ready(
                free_gpu, report, hf_token=hf_token, evict=evict, warmup=warmup
            ),
        )
    elif isinstance(settings, NativeServerSettings):
        yield from _ready_native_server(settings, server, label, free_gpu, hf_token, evict=evict)
    else:
        yield from _ready_server(settings, server, label, free_gpu, hf_token, evict=evict)


def _worker_count(requested: int, total: int, server) -> int:
    limit = getattr(server, "max_workers", None)
    workers = max(1, min(int(requested), total))
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        return min(workers, limit)
    return workers


def _take_engine(server) -> str | None:
    engine = getattr(server, "take_engine_id", None)
    return engine if isinstance(engine, str) and engine else None


def preload_served(*, runtime, free_gpu: Callable[[], None], hf_token=None,
                   label: str = LABEL) -> Iterator[GenerationUpdate]:
    """Prepare, download and start (or wake) the server before its first request.

    The VoiceDesign/Stable Audio worker stays loaded; without room beside it this raises.
    """
    cfg, settings, server, active_label = _resolve_backend(runtime, default_label=label)
    yield from _ready_backend(cfg, settings, server, active_label, free_gpu, hf_token, evict=False, warmup=True)


@dataclass(frozen=True)
class DesignedVoice:
    key: object
    error: Exception | None = None  # None: the clip was written to its target


def design_voices_served(takes: dict, *, runtime, free_gpu: Callable[[], None], hf_token=None,
                         sampling: dict, max_frames: int, parallel: int = 1,
                         label: str = LABEL) -> Iterator[GenerationUpdate | DesignedVoice]:
    """Generate ``{key: (text, target)}`` concurrently after one server preparation.

    Each take is one unchunked request without references, so a single invented
    voice speaks all of it. Yields status updates and one ``DesignedVoice`` per take;
    a failed take does not stop the others.
    """
    cfg, settings, server, label = _resolve_backend(runtime, default_label=label)
    yield from _ready_backend(cfg, settings, server, label, free_gpu, hf_token)

    def synthesize(text: str, target: Path, stopped: threading.Event) -> None:
        payload = server.payload(text=text, reference=None, transcript=None,
                                 max_new_tokens=frame_budget(text, max_frames), sampling=sampling)
        samples, rate = audio.decode_wav(_request_speech(server, payload, stopped))
        samples = audio.tidy_take(samples, rate)
        if not samples.size:
            raise H3Error(f"Drama 3 ({label}) returned a silent voice take; generate again.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(audio.encode_wav(samples, rate))

    total, done, started = len(takes), 0, time.monotonic()
    workers = _worker_count(parallel, total, server)
    mode_note = " (sequential)" if workers == 1 and int(parallel) > 1 else ""
    yield GenerationUpdate(None, f"Generating {total} voice(s) on {label}, {workers} at a time{mode_note}")
    with _request_pool(workers, "drama3-voice") as (pool, stopped):
        pending = {
            pool.submit(contextvars.copy_context().run, synthesize, text, target, stopped): key
            for key, (text, target) in takes.items()
        }
        while pending:
            finished, _ = wait(pending, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
            job = CURRENT_JOB.get()
            if job is not None and job.cancelled.is_set():
                for future in pending:
                    future.cancel()
                job.check()
            for future in finished:
                done += 1
                yield DesignedVoice(pending.pop(future), future.exception())
            yield GenerationUpdate(None, f"Generated {done}/{total} voice(s) on {label} "
                                         f"({time.monotonic() - started:.0f}s)")
    if settings is not None:
        persist_caches()


def design_voice_served(text: str, target: Path, **kwargs) -> Iterator[GenerationUpdate]:
    """One voice take; raises its failure."""
    for update in design_voices_served({0: (text, target)}, **kwargs):
        if isinstance(update, DesignedVoice):
            if update.error is not None:
                raise update.error
        else:
            yield update


def _resolve_sounds_for_tree(
    sound_nodes: list[SoundNode],
    request,
    runtime,
    free_gpu: Callable[[], None],
    hf_token=None,
) -> Iterator[GenerationUpdate | dict[str, Path]]:
    """Resolve or generate audio files for all `<sound>` nodes in the script tree."""
    clip_by_key: dict[str, Path] = {}
    override_meta: dict[str, tuple[str, int]] = {}

    for name, audio_path, description, duration in getattr(request, "sounds", ()):
        clean_name = str(name or "").strip().casefold()
        clean_desc = str(description or "").strip()
        dur = max(1, min(int(duration or 5), 47))
        if clean_name and clean_desc:
            override_meta[clean_name] = (clean_desc, dur)
        if audio_path:
            candidate = Path(str(audio_path))
            if candidate.is_file():
                if clean_name:
                    clip_by_key[clean_name] = candidate
                if clean_desc:
                    clip_by_key[clean_desc.casefold()] = candidate

    for node in sound_nodes:
        for lookup_name in (node.name,):
            if not lookup_name:
                continue
            key = lookup_name.strip().casefold()
            if key in clip_by_key:
                continue
            preset = soundstage_sounds.find_sound(lookup_name, runtime)
            if preset is not None and preset.audio.is_file():
                clip_by_key[key] = preset.audio

    missing_keys: list[str] = []
    missing_specs: list[tuple[str, int]] = []
    for node in sound_nodes:
        name_key = (node.name or "").strip().casefold()
        desc_key = (node.description or "").strip().casefold()
        if (name_key and name_key in clip_by_key) or (desc_key and desc_key in clip_by_key):
            continue
        effective_desc, effective_dur = override_meta.get(name_key, (node.description, node.duration))
        target_key = name_key or desc_key
        if target_key and target_key not in missing_keys:
            missing_keys.append(target_key)
            missing_specs.append((effective_desc, effective_dur))

    if missing_specs and getattr(request, "remix_only", False) and is_cpu_only():
        raise H3Error("Remix needs saved sound clips for: " + ", ".join(missing_keys))
    if missing_specs:
        def make_sounds(_report):
            # The worker holds the lease until inference exits, even if its
            # caller stops polling the heartbeat.
            job = CURRENT_JOB.get()
            with JOBS.maintenance("drama3_sound") if job and not job.has_gpu else nullcontext():
                return stable_audio.generate_sound_references(
                    missing_specs, runtime, free_gpu=free_gpu, use_cache=True, hf_token=hf_token,
                )

        batch = yield from _with_heartbeat(
            f"Generating {len(missing_specs)} sound(s) with Stable Audio 3 Medium",
            make_sounds,
        )
        if isinstance(batch, dict):
            for key, path in batch.items():
                clip_by_key[str(key).casefold()] = Path(path)
        else:
            for key, path in zip(missing_keys, batch):
                clip_by_key[key] = Path(path)
        try:
            from h3_app.audio import decision_qc

            spec_map = dict(zip(missing_keys, missing_specs))
            audit_inputs = [
                (k, clip_by_key[k], spec_map[k][0])
                for k in missing_keys
                if k in clip_by_key and k in spec_map
            ]
            audit = decision_qc.audit_sfx_clips(audit_inputs)
            if audit and audit.get("flagged"):
                yield GenerationUpdate(
                    None,
                    f"Decision QC warning: review sound clip(s) {', '.join(audit['flagged'][:4])}",
                )
        except Exception:
            pass

    yield clip_by_key


def title_stem(title: str, limit: int = 60) -> str:
    """A file-name stem from a script title, keeping letters of any script; default when empty.

    Gradio keeps letters, digits, ``._-`` and spaces in cached copies, so the stem
    uses only letters, digits, ``-`` and ``_`` and still matches its original.
    """
    stem = re.sub(r"[^\w-]+", "_", str(title or ""), flags=re.UNICODE)
    stem = re.sub(r"_+", "_", stem).strip("_-")[:limit].rstrip("_-")
    return stem or "Drama3_sglang"


def generate_drama3_served(request, *, runtime, free_gpu: Callable[[], None], hf_token=None,
                           progress=lambda *args, **kwargs: None) -> Iterator[GenerationUpdate]:
    """Generate speaker chunks, optionally check/retry them, render sounds/effects, then join/mix.

    Saved takes are reused unless their key is in ``request.regenerate``; with
    ``request.remix_only`` nothing is generated and every take must be saved.
    """
    from h3_app.audio.serving import (
        clamp_s2pro_top_k,
        load_zonos3_settings,
        resolve_zonos3_server,
        shared_s2pro_server,
    )
    from h3_app.audio.tts import ENGINE_DRAMA3, ENGINE_S2_PRO, ENGINE_ZONOS3, normalize_speech_engine
    from h3_app.audio.zonos3_script import (
        adapt_drama3_text_for_zonos3,
        has_zonos3_pause_tags,
        zonos3_line_instructions,
    )

    resolved_tts_engine = normalize_speech_engine(getattr(request, "tts_engine", ENGINE_DRAMA3), default=ENGINE_DRAMA3)
    using_zonos3 = resolved_tts_engine == ENGINE_ZONOS3
    using_s2pro = resolved_tts_engine == ENGINE_S2_PRO
    zonos3_cfg = None
    if using_zonos3:
        cfg, settings = None, None
        zonos3_cfg = load_zonos3_settings()
        server = resolve_zonos3_server(runtime, zonos3_cfg)
        label = f"ZONOS3-Small ({server.label})"
    elif using_s2pro:
        cfg, settings = None, None
        server = shared_s2pro_server(runtime)
        label = f"S2 Pro ({server.label})"
    else:
        cfg, settings, server, label = _resolve_backend(runtime, default_label=LABEL)
    started = time.monotonic()

    # Basic mode ignores staging, sound, pause and vocal-effect tags the text may still hold.
    script_text = (
        strip_drama3_sound_tags(request.text)
        if getattr(request, "script_mode", "Basic") == "Basic"
        else request.text
    )
    names, default_speaker, resolve = request_cast(request)
    tree = parse_drama3_tree(script_text, default_speaker=default_speaker, resolve=resolve)
    speech_nodes = iter_speech_nodes(tree)
    sound_nodes = iter_sound_nodes(tree)

    chunks: list[Chunk] = []
    node_chunks: dict[int, list[Chunk]] = {}
    forced = set(getattr(request, "regenerate", ()) or ())
    remix_only = bool(getattr(request, "remix_only", False))
    prev_settings = result_settings(getattr(request, "previous_result", ""))
    prev_chunks = prev_settings.get("chunks") or []
    # Explicit remix/regenerate requests still name an older result's chunk keys. Keep that
    # request's boundaries; ordinary Generate upgrades to independently reusable script lines.
    legacy = bool((remix_only or forced) and
                  any(len(chunk.get("lines") or []) > 1 for chunk in prev_chunks))
    for speech_node in speech_nodes:
        planned = plan_turns_chunks(speech_node.turns, start_index=len(chunks), preserve_lines=not legacy)
        node_chunks[id(speech_node)] = planned
        chunks.extend(planned)

    prev_by_occurrence: dict[tuple[str, str, int], dict] = {}
    prev_seen: dict[tuple[str, str], int] = {}
    for pchunk in prev_chunks:
        if not isinstance(pchunk, dict):
            continue
        pspk = str(pchunk.get("speaker") or pchunk.get("name") or "")
        ptxt = str(pchunk.get("text") or "")
        occ = prev_seen.get((pspk, ptxt), 0)
        prev_by_occurrence[(pspk, ptxt, occ)] = pchunk
        prev_seen[(pspk, ptxt)] = occ + 1

    matched_prev: dict[int, dict] = {}
    cur_seen: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        pair = (str(chunk.speaker), str(chunk.text))
        occ = cur_seen.get(pair, 0)
        cur_seen[pair] = occ + 1
        if (pair[0], pair[1], occ) in prev_by_occurrence:
            matched_prev[chunk.index] = prev_by_occurrence[(pair[0], pair[1], occ)]

    if not chunks:
        raise H3Error("Speech text is required.")
    # Each line goes out with its speaker's clip, found by the speaker's name.
    references = {speaker_label(speaker, names): (path, transcript) for speaker, path, transcript in request.voices}
    unvoiced = sorted({chunk.speaker for chunk in chunks} - set(references))
    if unvoiced:
        raise H3Error("Every speaker needs a reference voice; missing " + ", ".join(unvoiced) + ".")
    cast = ", ".join(f"{s}: {sum(c.speaker == s for c in chunks)}" for s in dict.fromkeys(c.speaker for c in chunks))
    sound_summary = f" · {len(sound_nodes)} sound cue(s)" if sound_nodes else ""
    yield GenerationUpdate(None, f"Planned {len(chunks)} chunk(s) · {cast}{sound_summary}")

    # Sounds come first: a missing or failed clip stops the job before any speech is spent.
    sound_clips: dict[str, Path] = {}
    if sound_nodes:
        for item in _resolve_sounds_for_tree(sound_nodes, request, runtime, free_gpu, hf_token):
            if isinstance(item, GenerationUpdate):
                yield item
            else:
                sound_clips = item
        missing = [node.name or node.description for node in sound_nodes
                   if _sound_clip(node, sound_clips) is None]
        if missing:
            raise H3Error("No clip for sound(s): " + ", ".join(f'"{name}"' for name in dict.fromkeys(missing)) + ".")

    engine_id = server.take_engine_id if (using_zonos3 or using_s2pro) else _take_engine(server)
    stage_ref = (
        server.stage_reference
        if using_zonos3 or using_s2pro or cfg.backend == BACKEND_COMFYUI
        else lambda path: _staged_reference(path, settings.media_dir)
    )
    # Each request is only the line's text and its speaker's clip with that clip's transcript.
    references = {
        speaker: (stage_ref(path), SPEAKER_TAG.sub("", transcript).strip())
        for speaker, (path, transcript) in references.items()
    }
    sampling = {
        "temperature": float(request.temperature),
        "top_p": float(request.top_p),
        "top_k": clamp_s2pro_top_k(request.top_k) if using_s2pro else int(request.top_k),
    }

    zonos3_ref_cfg = float(getattr(request, "zonos3_reference_cfg", 1.0))
    zonos3_inst_cfg = float(getattr(request, "zonos3_instruction_cfg", 1.0))
    zonos3_tag_cfg = float(getattr(request, "zonos3_tag_cfg", 1.0))

    from h3_app.drama3.phonemes import normalize_trailing_colon

    def chunk_synth_text(chunk: Chunk) -> str:
        if not using_zonos3:
            return normalize_trailing_colon(chunk.text)
        return normalize_trailing_colon(
            adapt_drama3_text_for_zonos3(chunk.text, speaker_effects=chunk.speaker_effects)
        )

    def chunk_sampling(chunk: Chunk) -> dict:
        if not using_zonos3:
            return sampling
        from h3_app.audio.serving import zonos3_sampling_params

        synth_text = chunk_synth_text(chunk)
        return zonos3_sampling_params(
            uses_vllm_omni=bool(getattr(server, "uses_vllm_omni", False)),
            temperature=float(request.temperature),
            top_p=float(request.top_p),
            top_k=int(request.top_k),
            cloned=True,
            map_preset=True,
            reference_cfg=zonos3_ref_cfg,
            instruction_cfg=zonos3_inst_cfg,
            tag_cfg=zonos3_tag_cfg,
            pauses=has_zonos3_pause_tags(synth_text),
        )

    def budget(chunk: Chunk) -> int:
        if using_zonos3:
            from h3_app.audio.serving import zonos3_frame_budget

            return zonos3_frame_budget(chunk.text, expected_seconds)
        return frame_budget(chunk.text, int(request.max_frames))

    keys: dict[int, str] = {}
    occurrences: dict[str, int] = {}
    for chunk in chunks:
        content_key = take_store.take_key(
            speaker=chunk.speaker, text=chunk_synth_text(chunk), reference=references[chunk.speaker][0].stem,
            transcript=references[chunk.speaker][1], sampling=chunk_sampling(chunk), max_new_tokens=budget(chunk),
            engine=engine_id)
        occurrence = occurrences.get(content_key, 0)
        keys[chunk.index] = take_store.occurrence_key(content_key, occurrence)
        occurrences[content_key] = occurrence + 1
    store = take_store.takes_root(runtime)
    if getattr(request, "previous_result", "") and not legacy and not using_zonos3:
        from .incremental import migrate_lines
        migrate_lines(request.previous_result, store, set(keys.values()), references, sampling, budget,
                      runtime=runtime, free_gpu=free_gpu, hf_token=hf_token, engine=engine_id)
    base_keys = keys.copy()
    speech_takes = max(0, min(3, int(getattr(request, "speech_takes", 0))))
    count = max(1, speech_takes)
    history = _speech_history(keys, matched_prev, getattr(request, "speech_pick", None))
    forced_indices: set[int] = {
        chunk.index for chunk in chunks if keys[chunk.index] in forced
    }
    if forced and not forced_indices:
        raise H3Error("That line changed since it was generated. Generate speech, then choose the line again.")
    takes: dict[int, Take] = {}
    invalid_cached: dict[int, str] = {}
    server_fps = float(getattr(server, "frames_per_second", FRAMES_PER_SECOND) or FRAMES_PER_SECOND)
    for chunk in chunks:
        if chunk.index in forced_indices:
            continue
        if count > 1 and not remix_only and chunk.index not in history and chunk.index not in matched_prev:
            # A new project requesting an audition should not silently inherit another project's single take.
            continue
        saved = take_store.load_render_take(store, keys[chunk.index])
        if saved is not None:
            try:
                check = audio.check_take(*saved, expected_seconds(chunk.text),
                                         max_seconds=budget(chunk) / server_fps)
            except ValueError as exc:
                invalid_cached[chunk.index] = str(exc)
                continue
            if not check.ok:
                invalid_cached[chunk.index] = check.reason
                continue
            takes[chunk.index] = Take(chunk, *saved, attempts=0, check=check)
    reused = len(takes)
    pending_chunks = [chunk for chunk in chunks if chunk.index not in takes]
    if remix_only and pending_chunks:
        if invalid_cached:
            reasons = "; ".join(f"chunk {index + 1}: {reason}" for index, reason in invalid_cached.items())
            raise H3Error(f"Cannot remix failed saved takes ({reasons}). Generate speech to retry these chunks.")
        raise H3Error(f"{len(pending_chunks)} line(s) have no saved take; generate speech first.")
    if reused:
        yield GenerationUpdate(None, f"Reusing {reused} saved take(s); generating {len(pending_chunks)}.")

    def synthesize(chunk: Chunk, stopped: threading.Event) -> Take:
        clip, transcript = references[chunk.speaker]
        attempt = best_take(server, text=chunk_synth_text(chunk), reference=clip, transcript=transcript,
                            max_new_tokens=budget(chunk), sampling=chunk_sampling(chunk),
                            attempts=max(int(request.retries), AUTOMATIC_RETRIES) + 1, stopped=stopped)
        return Take(chunk, attempt.samples, attempt.rate, attempt.number, attempt.check, attempt.wav)

    if pending_chunks:
        if using_zonos3:
            print(
                f"[zonos3-small] Generating {len(pending_chunks)} chunk(s) on {label} ({reused} reused)",
                flush=True,
            )
            yield from _with_heartbeat(
                f"Preparing {label}",
                lambda report: server.ensure_ready(free_gpu, progress=report, hf_token=hf_token),
            )
        elif using_s2pro:
            print(
                f"[s2pro-serving] Generating {len(pending_chunks)} chunk(s) on {label} ({reused} reused)",
                flush=True,
            )
            yield from _with_heartbeat(
                f"Preparing {label}",
                lambda report: server.ensure_ready(free_gpu, progress=report, hf_token=hf_token),
            )
        else:
            yield from _ready_backend(cfg, settings, server, label, free_gpu, hf_token)
        # The server stays loaded after the job; release_all() frees it for other engines.
        total = len(pending_chunks) * count
        done_count = 0
        workers = _worker_count(request.parallel, total, server)
        pool_prefix = "zonos3-small" if using_zonos3 else (
            "s2pro-sglang" if using_s2pro else (
                "drama3-comfy" if cfg.backend == BACKEND_COMFYUI else (
                    "drama3-native" if isinstance(settings, NativeServerSettings) else "drama3-sglang"
                )
            )
        )
        mode_note = " (sequential)" if workers == 1 and getattr(server, "max_workers", 16) == 1 else ""
        with _request_pool(workers, pool_prefix) as (pool, stopped), _request_pool(
                min(4, len(pending_chunks)), "speech-decision") as (judges, _):
            groups = {}
            remaining = Counter(chunk.speaker for chunk in pending_chunks)
            ready = {}
            scored_count = 0

            def preview_bytes(index):
                # Allow for PCM fallback when the in-process MP3 encoder is unavailable.
                return sum(min(len(t.samples), 45 * t.rate) * 2 for t in groups[index])

            def submit_ready(speaker):
                indices = ready.pop(speaker)
                task = judges.submit(contextvars.copy_context().run, _rank_performances,
                                     [groups[idx] for idx in indices], references[speaker][0],
                                     [chunk_synth_text(groups[idx][0].chunk) for idx in indices])
                pending[task] = (indices, None)

            pending = {
                pool.submit(contextvars.copy_context().run, synthesize, chunk, stopped): (chunk, position)
                for chunk in pending_chunks for position in range(count)
            }
            while pending:
                done, _ = wait(pending, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
                job = CURRENT_JOB.get()
                if job is not None and job.cancelled.is_set():
                    for future in pending:
                        future.cancel()
                    job.check()
                for future in done:
                    item, position = pending.pop(future)
                    if position is None:
                        for idx, (selected, scores) in zip(item, future.result(), strict=True):
                            candidates = groups.pop(idx)
                            batch = uuid.uuid4().hex
                            rows = []
                            for i, candidate in enumerate(candidates):
                                key = "ss" + uuid.uuid4().hex
                                take_store.save_take(store, key, candidate.wav)
                                rows.append({"id": key, "number": i + 1, "batch": batch, "auto": i == selected,
                                             "ok": candidate.check.ok, "score": scores.get(i, {}).get("score"),
                                             "breakdown": scores.get(i, {}).get("breakdown")})
                            keys[idx] = rows[selected]["id"]
                            history[idx] = rows + history.get(idx, [])
                            takes[idx] = candidates[selected]
                            scored_count += 1
                        continue
                    chunk = item
                    idx = chunk.index
                    take = future.result()
                    done_count += 1
                    if speech_takes:
                        candidates = groups.setdefault(idx, [None] * count)
                        candidates[position] = take
                        if all(candidates):
                            speaker = chunk.speaker
                            remaining[speaker] -= 1
                            batch = ready.setdefault(speaker, [])
                            # Bound both the number of audio blocks and the PCM upload size.
                            if batch and sum(map(preview_bytes, batch)) + preview_bytes(idx) > 6 * 1024 * 1024:
                                submit_ready(speaker)
                                batch = ready.setdefault(speaker, [])
                            batch.append(idx)
                            if len(batch) >= 5 or not remaining[speaker]:
                                submit_ready(speaker)
                        continue
                    takes[idx] = take
                    if take.check is None or take.check.ok:
                        try:
                            take_store.save_take(store, keys[idx], take.wav)
                        except OSError as exc:  # a full disk must not fail the job
                            yield GenerationUpdate(None, f"Could not save take {idx + 1}: {exc}")
                progress((done_count, total), desc=f"Generating speech{mode_note}")
                if pending and done_count == total:
                    yield GenerationUpdate(None, f"Google Decision · Scoring {len(pending_chunks) - scored_count} remaining line(s)…")
                else:
                    unit = "takes" if count > 1 else "chunks"
                    yield GenerationUpdate(None, f"Generating speech on {label}{mode_note}: {done_count}/{total} {unit} "
                                                 f"({time.monotonic() - started:.0f}s)")

    ordered = [takes[chunk.index] for chunk in chunks]
    alignment_notes = []
    # A take of several lines is aligned to cut them; word-by-word subtitles align every take,
    # saved ones too, so turning them on and remixing adds them without speaking again.
    # Report every failed word alignment, including single-line takes.
    word_timing = bool(getattr(request, "word_timing", True))
    # A scene whose anchors or holds name a phrase it speaks aligns all its takes, so a phrase
    # crossing takes still resolves and no unaligned take splits the scene's word stream.
    cued_take_indices: set[int] = set()
    for scene in iter_parallel_nodes(tree):
        phrases = script_cue_phrases(scene)
        scene_chunks = [chunk for speech in iter_speech_nodes(scene) for chunk in node_chunks.get(id(speech), [])]
        spoken = normalized(" ".join(spoken_text(chunk.text) for chunk in scene_chunks))
        if any(phrase in spoken for phrase in phrases):
            cued_take_indices.update(chunk.index for chunk in scene_chunks)
    from .alignment import needs_short_clone_alignment

    aligned = ordered if word_timing else [
        take for take in ordered
        if take.chunk.index in cued_take_indices or len(take.chunk.lines) > 1
        or (using_zonos3 and not remix_only and needs_short_clone_alignment(
            renderer.tidied_take_samples(take), take.rate, take.chunk.text
        ))
    ]
    if remix_only and aligned:
        from .alignment import saved_alignment

        remaining = []
        for take in aligned:
            index = take.chunk.index
            previous = matched_prev.get(index)
            timing = saved_alignment(take, previous) if previous and previous.get("take") == keys[index] else None
            if timing is None:
                remaining.append(take)
                continue
            take.line_bounds, words = timing
            if word_timing or index in cued_take_indices:
                take.line_words = words
        if len(remaining) < len(aligned):
            yield GenerationUpdate(None, f"Reusing saved subtitle timings for {len(aligned) - len(remaining)} take(s).")
        aligned = remaining
    if aligned:
        from . import alignment as alignment_mod
        from h3_app.dubbing import tools

        yield GenerationUpdate(None, "Aligning subtitle words to generated speech…" if word_timing
                               else "Aligning subtitle lines to generated speech…")
        try:
            cache_only = remix_only and is_cpu_only()

            def _apply_aligned_timing(take: Take, bounds, words) -> None:
                if using_zonos3 and not cache_only:
                    derived = take_store.trimmed_key(keys[take.chunk.index], take.samples, take.rate)
                    bounds, words, trimmed = alignment_mod.trim_trailing_voice_after_alignment(
                        take, bounds, words, root=store
                    )
                    if trimmed:
                        if take.check is not None:
                            take.check = audio.check_take(
                                take.samples, take.rate, expected_seconds(take.chunk.text),
                                max_seconds=budget(take.chunk) / server_fps,
                            )
                        try:
                            take_store.save_take(store, derived, take.wav)
                        except OSError:
                            pass
                take.line_bounds = bounds
                take.line_words = words if word_timing or take.chunk.index in cued_take_indices else None

            if cache_only or (alignment_mod.align_take is alignment_mod._default_align_take and len(aligned) > 1):
                batch_results = alignment_mod.align_takes(
                    aligned, store, runtime, free_gpu=free_gpu, hf_token=hf_token, cache_only=cache_only
                )
                for take, (bounds, words, err) in zip(aligned, batch_results):
                    if err is None and bounds is not None:
                        _apply_aligned_timing(take, bounds, words)
                    elif word_timing or len(take.chunk.lines) > 1 or take.chunk.index in cued_take_indices:
                        alignment_notes.append(f"chunk {take.chunk.index + 1}: {err}")
            else:
                for take in aligned:
                    job = CURRENT_JOB.get()
                    if job is not None:
                        job.check()
                    try:
                        bounds, words = alignment_mod.align_take(
                            take, store, runtime, free_gpu=free_gpu, hf_token=hf_token
                        )
                        _apply_aligned_timing(take, bounds, words)
                    except Exception as exc:
                        if job is not None:
                            job.check()
                        if word_timing or len(take.chunk.lines) > 1 or take.chunk.index in cued_take_indices:
                            alignment_notes.append(f"chunk {take.chunk.index + 1}: {exc}")
        finally:
            # A cache-only remix must not evict another job's resident aligner.
            current = CURRENT_JOB.get()
            if current is None or current.has_gpu:
                tools.stop()
    if remix_only:
        yield GenerationUpdate(None, f"Mixing {len(ordered)} saved takes and {len(sound_nodes)} sound cues on CPU…")
    rate = renderer.resolve_mix_rate(ordered, has_sounds=bool(sound_nodes))
    spans: Spans = {}
    placements: dict[int, float] = {}
    word_spans: dict[int, list[list[tuple[str, int, int]]]] = {}
    root_dialogue_rms: list[np.ndarray] = []
    render_kwargs: dict[str, Any] = {
        "spans": spans,
        "gains": speaker_gains(takes),
        "positions": speaker_positions(chunks),
        "placements": placements,
        "words": word_spans,
    }
    if _render_ast is renderer.render_ast:
        render_kwargs["dialogue_rms_out"] = root_dialogue_rms
    joined = _render_ast(tree, node_chunks, takes, sound_clips, rate, **render_kwargs)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    title = str(getattr(request, "title", "") or "").strip()
    # A full 32-hex id lets the UI find this file (and its settings) from Gradio's cached copy.
    result = runtime.output_dir / "drama3" / f"{title_stem(title)}_{stamp}_{uuid.uuid4().hex}.mp3"
    if remix_only:
        yield GenerationUpdate(None, "Mastering and saving the audio mix…")
    joined = renderer.finalize_and_export_mix(
        joined, rate, result,
        dialogue_rms=root_dialogue_rms[0] if root_dialogue_rms else None,
    )

    # Where each take and script line plays in the mix, for synced subtitles;
    # a mix trimmed to fit cuts the last ones short.
    def seconds(sample):
        return round(min(sample, len(joined)) / rate, 3)

    timings = {index: (seconds(start), seconds(end), [(seconds(start + a), seconds(start + b)) for a, b in lines])
               for index, (start, end, lines) in spans.items() if isinstance(index, int)}
    # Each line's words where the mix plays them; a word the trimmed mix cuts off is dropped.
    line_words = {index: [[{"text": text, "start": seconds(spans[index][0] + a), "end": seconds(spans[index][0] + b)}
                           for text, a, b in line if spans[index][0] + a < len(joined)] for line in lines]
                  for index, lines in word_spans.items() if index in spans}
    # When each sound cue plays, in playback order.
    sound_timings = sorted(({**info, "start": seconds(start), "end": seconds(end)}
                            for key, (start, end, info) in spans.items() if not isinstance(key, int)),
                           key=lambda sound: (sound["start"], sound["end"]))
    failed = [take for take in ordered if take.check is not None and not take.check.ok]
    write_snapshot(result, {
        "family": SOUNDSTAGE_FAMILY,
        "settings": {
            "title": title,
            "backend": label,
            "tts_engine": resolved_tts_engine,
            "drama3_model": (
                zonos3_cfg.active_model_label
                if using_zonos3 and zonos3_cfg is not None
                else ("fishaudio/s2-pro" if using_s2pro else cfg.active_model_key)
            ),
            **({"zonos3_reference_cfg": zonos3_ref_cfg,
                "zonos3_instruction_cfg": zonos3_inst_cfg,
                "zonos3_tag_cfg": zonos3_tag_cfg} if using_zonos3 else {}),
            "temperature": request.temperature,
            "top_p": request.top_p, "top_k": request.top_k, "parallel": request.parallel,
            "retries": request.retries, "reference_count": len(request.voices),
            "script_mode": getattr(request, "script_mode", "Basic"),
            "script_fingerprint": script_fingerprint(request.text),
            "script_cues": [{"speaker": turn.speaker, "text": turn.text}
                            for node in speech_nodes for turn in node.turns if spoken_text(turn.text)],
            "sound_count": len(sound_nodes),
            "word_timing": word_timing,
            "chunks": [{"speaker": t.chunk.speaker, "name": t.chunk.speaker,
                        "text": t.chunk.text, "take": keys[t.chunk.index], "reused": t.attempts == 0,
                        **({"base_take": base_keys[t.chunk.index], "auditions": history[t.chunk.index]}
                           if t.chunk.index in history else {}),
                        "attempts": t.attempts,
                        "speaker_effects": list(t.chunk.speaker_effects),
                        **({"pan": round(placements[t.chunk.index], 3)} if t.chunk.index in placements else {}),
                        "check": t.check.reason if t.check is not None else "skipped",
                        # False only for a take kept after every attempt failed its check
                        # (a saved take is checked again when reused).
                        "ok": t.check is None or t.check.ok,
                        "warnings": list(t.check.warnings) if t.check is not None else [],
                        "seconds": round(len(t.samples) / t.rate, 2),
                        "subtitle_timing": "aligned" if t.line_bounds is not None else "estimated",
                        "alignment": {"start": spans[t.chunk.index][0] / rate,
                                      "scale": t.alignment_scale,
                                      "holds": t.alignment_holds,
                                      "audio": take_audio_digest(t.samples, t.rate, tidied=renderer.tidied_take_samples(t))} if t.chunk.index in spans else None,
                        **({"start": timings[t.chunk.index][0], "end": timings[t.chunk.index][1],
                            "lines": [{"text": text, "start": start, "end": end,
                                       **({"words": line_words[t.chunk.index][number]}
                                          if t.chunk.index in line_words
                                          and number < len(line_words[t.chunk.index]) else {})}
                                      for number, (text, (start, end)) in enumerate(
                                          zip(t.chunk.lines or (t.chunk.text,), timings[t.chunk.index][2]))]}
                           if t.chunk.index in timings else {})} for t in ordered],
            "sounds": sound_timings,
            "duration": round(len(joined) / rate, 3),
        },
    })
    if pending_chunks and settings is not None:
        persist_caches()  # kernels JIT-compiled for this job's shapes survive restarts too
    take_store.prune(store)
    progress(1, desc="Complete")
    note = (f"\n{len(failed)} chunk(s) kept their best take after every attempt failed a check: "
            + "; ".join(f"chunk {t.chunk.index + 1} ({t.chunk.speaker}, "
                        f"{f'{t.attempts} attempt(s)' if t.attempts else 'saved take'}) "
                        f"{t.check.reason}" for t in failed)) if failed else ""
    # Uncertain advisories stay in the result's details unless retries were asked for.
    advised = [take for take in ordered if request.retries and take.check is not None and take.check.warnings]
    if advised:
        note += "\nAudio advisories (takes kept): " + "; ".join(
            f"chunk {t.chunk.index + 1}: {t.check.reason}" for t in advised)
    if alignment_notes:
        note += "\nSubtitle alignment unavailable: " + "; ".join(alignment_notes)
        if word_timing:
            note += ". Use Generate / repair word alignment to retry missing timings."
    reuse_note = f" ({reused} reused)" if reused else ""
    done_prefix = label if (using_zonos3 or using_s2pro) else f"Drama 3 ({label})"
    yield GenerationUpdate(fresh_audio(result), f"{done_prefix} complete · {len(chunks)} chunks{reuse_note} · "
                                        f"{len(joined) / rate:.1f}s in {time.monotonic() - started:.0f}s{note}")
