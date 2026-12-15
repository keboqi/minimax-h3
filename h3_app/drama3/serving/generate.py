"""Chunked, parallel Drama 3 generation through a managed SGLang-Omni server."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, field, replace
import hashlib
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
from h3_app.jobs import CURRENT_JOB, check_cancelled
from h3_app.provenance import write_snapshot
from h3_app.workflows.drama3 import MAX_FRAMES, SPEAKER_TAG, request_cast, speaker_label
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from . import audio, environment, rooms, takes as take_store
from .alignment import take_audio_digest
from .comfy import ComfyDrama3Server
from .config import BACKEND_COMFYUI, load_drama3_settings
from .cue_timing import insert_holds, normalized, resolve_anchor
from .planner import Chunk, expected_seconds, plan_turns_chunks, spoken_text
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
              sampling: dict, attempts: int, stopped: threading.Event) -> Attempt:
    """Generate up to ``attempts`` takes of one line; the first that passes its check, else the best."""
    best = None
    failed_attempts: list[Attempt] = []
    expected_source = re.sub(r"\([^()]{1,40}\)", " ", text)
    for number in range(1, attempts + 1):
        payload = server.payload(text=text, reference=reference, transcript=transcript,
                                 max_new_tokens=max_new_tokens, sampling=sampling)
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
        check = audio.check_take(samples, rate, expected_seconds(expected_source),
                                 max_seconds=max_new_tokens / FRAMES_PER_SECOND)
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


def _resolve_backend(runtime, *, default_label: str = LABEL):
    cfg = load_drama3_settings()
    if cfg.backend == BACKEND_COMFYUI:
        comfy_server = ComfyDrama3Server(
            runtime, model_key=cfg.comfy_model, experts=cfg.comfy_experts
        )
        return cfg, None, comfy_server, comfy_server.label
    settings = ServerSettings.from_environment(runtime)
    return cfg, settings, shared_server(settings), default_label


def _ready_backend(cfg, settings, server, label, free_gpu, hf_token,
                   *, evict=True, warmup=False) -> Iterator[GenerationUpdate]:
    if evict:
        from h3_app.audio.serving.omni_client import release_breeze_for_job
        from h3_app.audio.serving.s2pro import release_s2pro_for_job

        release_breeze_for_job("drama3_switch")
        release_s2pro_for_job("drama3_switch")
    if cfg.backend == BACKEND_COMFYUI:
        yield from _with_heartbeat(
            f"Preparing {label} Drama 3",
            lambda report: server.ensure_ready(
                free_gpu, report, hf_token=hf_token, evict=evict, warmup=warmup
            ),
        )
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

    if missing_specs:
        generated_result: list[Any] = []
        yield from _with_heartbeat(
            f"Generating {len(missing_specs)} sound(s) with Stable Audio 3 Medium",
            lambda _report: generated_result.append(
                stable_audio.generate_sound_references(
                    missing_specs,
                    runtime,
                    free_gpu=free_gpu,
                    use_cache=True,
                    hf_token=hf_token,
                )
            ),
        )
        batch = generated_result[0] if generated_result else []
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


def _sound_clip(node: SoundNode, sound_clips: dict[str, Path]) -> Path | None:
    name_key = (node.name or "").strip().casefold()
    desc_key = (node.description or "").strip().casefold()
    return sound_clips.get(name_key) or sound_clips.get(desc_key)


def _decoded_sound(clip_path: Path, rate: int, decoded: dict[Path, np.ndarray]) -> np.ndarray:
    """Decode each clip once per render; a cue repeated in the script reuses its samples."""
    if clip_path not in decoded:
        decoded[clip_path] = audio.load_audio_file(clip_path, rate, stereo=True)
    return decoded[clip_path]


def _placed_sound(node: SoundNode, ctx: "_Render") -> np.ndarray:
    """A sound cue's stereo clip at its volume, position and distance."""
    clip_path = _sound_clip(node, ctx.sound_clips)
    if clip_path is None:
        raise H3Error(f'Missing sound clip for "{node.name or node.description}".')
    samples = _decoded_sound(clip_path, ctx.rate, ctx.decoded)
    if not node.loop:  # a one-shot starts on its first sound, not on the clip's dead air
        samples = audio.trim_onset(samples, ctx.rate)
    if node.pan is not None or node.distance:
        samples = audio.place_sound(samples, ctx.rate, node.pan, node.distance)
    # A one-shot happens in the scene's room, as its voices do; beds are that room already.
    in_world = node.perspective not in {"editorial", "subjective"}
    if ctx.room in rooms.ROOMS and not node.loop and in_world:
        sound_pos = sum(node.pan) / 2 if node.pan is not None else 0.0
        wet = rooms.room_wet(samples.mean(axis=1), ctx.rate, ctx.room, position=sound_pos)
        placed = np.zeros((len(wet), samples.shape[1]), dtype=np.float32)
        placed[: len(samples)] = samples
        samples = placed + wet  # the room rings on past the clip
    elif ctx.room and not node.loop and in_world:
        samples = np.stack([apply_speaker_effects(samples[:, channel], ctx.rate, (ctx.room,))[: len(samples)]
                            for channel in range(samples.shape[1])], axis=1)
    return samples


# Place effects that describe the space a scene happens in, which its sounds share.
ROOM_EFFECTS = ("reverb_small_room", "reverb_large_hall", "underwater", "dream_sequence")
# A voice heard through a device or in a space of its own is not in the scene's room.
OWN_SPACE_EFFECTS = frozenset({"phone_call", "radio_broadcast", "walkie_talkie", "bad_signal", "old_gramophone",
                               "stadium_announcement", "underwater", "dream_sequence"})
NEAR_ROOM_SEND = 0.6  # a near voice is heard more directly, with less of the room


def _scene_room(node: TreeNode, ctx: "_Render") -> str | None:
    """The room of the scene ``node`` holds: its ``room``, else the one place its voices agree on."""
    if getattr(node, "room", ""):
        return node.room
    places = {ROOM_EFFECT_ROOMS.get(effect, effect) for speech in iter_speech_nodes(node)
              for chunk in ctx.node_chunks.get(id(speech), []) for effect in chunk.speaker_effects
              if effect in ROOM_EFFECTS}
    return places.pop() if len(places) == 1 else None


def _voice_room(chunk: Chunk, ctx: "_Render") -> str | None:
    """The room a line is heard in: its own place tag, else its scene's ``room`` for an in-world voice.

    The narrator, a voice through a device and a voice in a space of its own stay out of
    the scene's room.
    """
    own = [ROOM_EFFECT_ROOMS[effect] for effect in chunk.speaker_effects if effect in ROOM_EFFECT_ROOMS]
    if own:
        return own[0]
    if ctx.scene_room is None or is_narrator(chunk.speaker):
        return None
    if any(effect in OWN_SPACE_EFFECTS for effect in chunk.speaker_effects):
        return None
    return ctx.scene_room


# Speakers' takes are brought this close to the cast's typical level, never by more.
MAX_SPEAKER_GAIN_DB = 6.0


def speaker_gains(takes: dict[int, Take]) -> dict[str, float]:
    """A gain per speaker that evens out how loud each voice clip makes its lines.

    Each speaker's voiced level across all their takes is moved toward the median of the
    speakers, by at most ``MAX_SPEAKER_GAIN_DB``; whispers and shouts within one speaker
    keep their difference.
    """
    energy: dict[str, float] = {}
    length: dict[str, int] = {}
    for take in takes.values():
        level = audio.active_level_db(take.samples, take.rate)
        if level is not None:
            speaker = take.chunk.speaker
            energy[speaker] = energy.get(speaker, 0.0) + 10.0 ** (level / 10.0) * len(take.samples)
            length[speaker] = length.get(speaker, 0) + len(take.samples)
    levels = {speaker: 10.0 * np.log10(energy[speaker] / length[speaker]) for speaker in energy}
    if len(levels) < 2:
        return {}
    target = float(np.median(list(levels.values())))
    return {speaker: float(10.0 ** (np.clip(target - level, -MAX_SPEAKER_GAIN_DB, MAX_SPEAKER_GAIN_DB) / 20.0))
            for speaker, level in levels.items()}


def speaker_positions(chunks: list[Chunk]) -> dict[str, float]:
    """Where each speaker stands in the stereo image.

    The narrator is centred and close; with two or more characters they spread gently
    to both sides, alternating, so a conversation is heard across the scene. A lone
    voice or a single character stays centred.
    """
    characters = [speaker for speaker in dict.fromkeys(chunk.speaker for chunk in chunks)
                  if not is_narrator(speaker)]
    if len(characters) < 2:
        return {}
    return {speaker: CHARACTER_POSITIONS[index % len(CHARACTER_POSITIONS)]
            for index, speaker in enumerate(characters)}


@dataclass
class _Render:
    node_chunks: dict[int, list[Chunk]]
    takes: dict[int, Take]
    sound_clips: dict[str, Path]
    rate: int
    decoded: dict[Path, np.ndarray]
    gains: dict[str, float]
    positions: dict[str, float]
    room: str | None = None  # the enclosing scene's room or place effect, heard by its one-shot sounds
    scene_room: str | None = None  # the enclosing scene's ``room``, heard by its in-world voices too
    placements: dict[int, float] = field(default_factory=dict)  # each chunk's stereo position, as mixed
    words: dict[int, list[list[tuple[str, int, int]]]] = field(default_factory=dict)  # samples inside the take
    dialogue: dict[int, np.ndarray] = field(default_factory=dict)
    holds: tuple[tuple[int, str, float], ...] = ()
    held: set = field(default_factory=set)
    bed_cursors: dict[str, int] = field(default_factory=dict)


def _edge_texts(node: TreeNode, ctx: _Render) -> tuple[str, str, str, str] | None:
    """(first speaker, first text, last speaker, last text) of the speech in ``node``."""
    chunks = [chunk for speech in iter_speech_nodes(node) for chunk in ctx.node_chunks.get(id(speech), [])]
    if not chunks:
        return None
    return chunks[0].speaker, chunks[0].text, chunks[-1].speaker, chunks[-1].text


# Where things play in a render, in samples: a chunk's (start, end, its lines' (start, end) inside
# the take) keyed by chunk index, and a sound cue's (start, end, metadata) keyed ("sound", id).
Spans = dict[int | tuple[str, int], tuple[int, int, list[tuple[int, int]] | dict]]


def _sound_span(node: SoundNode, length: int) -> tuple[tuple[str, int], tuple[int, int, dict]]:
    """A ``spans`` entry for a sound cue playing ``length`` samples from where its block starts."""
    gain = round(float(node.volume * audio.distance_gain(node.distance)), 3)
    info = {"name": node.name or node.description, "description": node.description, "loop": node.loop,
            **({"volume": gain} if gain != 1.0 else {})}
    return ("sound", id(node)), (0, length, info)


def _place_reactions(node, tracks, track_spans, rate):
    """Place short replies using the principal dialogue, and move their timing metadata together."""
    principal = next((t.get("dialogue") for child, t in zip(node.children, tracks)
                      if not getattr(child, "reaction", False) and t.get("dialogue") is not None), None)
    if principal is not None and len(principal):
        mono = principal.mean(axis=1) if principal.ndim == 2 else principal
        silent = audio._silent_frames(mono, rate)
        gaps = [(a, b) for a, b in audio._runs(silent) if a > 0 and b < len(silent)]
        gap = max(gaps, key=lambda ab: ab[1] - ab[0]) if gaps else None
        entry = int(gap[0] * audio.FRAME_SECONDS * rate) if gap else int(len(principal) * 0.6)
        for child, track, own in zip(node.children, tracks, track_spans):
            if not getattr(child, "reaction", False):
                continue
            for key in ("audio", "dialogue"):
                arr = track.get(key)
                if arr is not None:
                    track[key] = np.concatenate((np.zeros((entry, *arr.shape[1:]), dtype=np.float32), arr))
            track["advance"] += entry
            if own:
                for key, (a, b, info) in list(own.items()):
                    own[key] = (a + entry, b + entry, info)


def _render(node: TreeNode, ctx: _Render, spans: Spans | None) -> tuple[np.ndarray, int]:
    """(audio, advance): ``node`` rendered, and where the timeline moves on after it.

    Audio past ``advance`` is a sound's tail, mixed under whatever follows.
    """
    rate = ctx.rate
    if isinstance(node, SpeechNode):
        chunks = ctx.node_chunks.get(id(node), [])
        rendered_turns: list[tuple[str, np.ndarray, str]] = []  # stereo, placed
        line_offsets: list[list[tuple[int, int]]] = []
        wets: list[np.ndarray | None] = []  # each take's room, which rings on past it
        for chunk in chunks:
            take = ctx.takes[chunk.index]
            tidied = audio.tidy_take(take.samples, take.rate)
            tidied = audio.resample_audio(tidied, take.rate, rate)
            gain = ctx.gains.get(chunk.speaker, 1.0)
            if gain != 1.0:
                tidied = (tidied * gain).astype(np.float32, copy=False)
            # Lines are found before effects, whose filtering can blur the pauses between them.
            lines = audio.line_bounds(tidied, rate, [max(expected_seconds(line), 0.3)
                                                     for line in chunk.lines or (chunk.text,)])
            if take.line_bounds is not None:
                lines = [(round(start * rate / take.rate), round(end * rate / take.rate))
                         for start, end in take.line_bounds]
            words = [[(text, round(start * rate), round(end * rate)) for text, start, end in line]
                     for line in take.line_words] if take.line_words is not None else None
            tidied, lines, words, inserted = insert_holds(
                tidied, rate, lines, words, chunk.lines or (chunk.text,), ctx.holds, ctx.held)
            take.alignment_holds = [(at / rate, duration / rate) for at, duration in inserted]
            held_length = len(tidied)
            room = _voice_room(chunk, ctx)
            distance = next((effect for effect in chunk.speaker_effects if effect in DISTANCE_TAGS), "")
            # Real rooms and distance are placed below; the other effects shape the voice itself.
            effects = tuple(effect for effect in chunk.speaker_effects
                            if effect not in ROOM_EFFECT_ROOMS and effect not in DISTANCE_TAGS)
            if room in rooms.STYLIZED_ROOMS:  # a scene underwater or in a dream: its voices carry it
                effects, room = tuple(dict.fromkeys((*effects, room))), None
            if effects:
                dry = len(tidied)
                tidied = apply_speaker_effects(tidied, rate, effects, in_room=room is not None)
                if dry and len(tidied) != dry:
                    lines = [(start * len(tidied) // dry, end * len(tidied) // dry) for start, end in lines]
                    if words is not None:
                        words = [[(text, start * len(tidied) // dry, end * len(tidied) // dry)
                                  for text, start, end in line] for line in words]
            if words is not None:
                ctx.words[chunk.index] = words
            take.alignment_scale = len(tidied) / held_length if held_length else 1.0
            position = ctx.positions.get(chunk.speaker, 0.0)
            ctx.placements[chunk.index] = position
            # The room hears the voice at its stage position; distance changes only what reaches the listener directly.
            wets.append(
                rooms.room_wet(tidied, rate, room, send=NEAR_ROOM_SEND if distance == "near" else 1.0,
                               position=position)
                if room else None
            )
            # An effect with its own reverb already gives a far voice its space.
            spaced = room is not None or any(effect in SPACE_EFFECTS for effect in effects)
            tidied = audio.voice_distance(tidied, rate, distance, in_room=spaced)
            rendered_turns.append((chunk.speaker, audio.pan_mono(tidied, position, rate), chunk.text))
            line_offsets.append(lines)
        offsets: list[tuple[int, int]] = []
        joined = audio.join_takes(rendered_turns, rate, offsets, line_offsets)
        ctx.dialogue[id(node)] = joined.copy()
        advance = len(joined)
        # A barged-in-on take's room sound gives way with its voice (``join_takes``).
        for (start, end), (barge_in, _next_end), wet in zip(offsets, offsets[1:], wets):
            if wet is not None and barge_in < end:
                audio.yield_tail(wet, barge_in - start, end - barge_in)
        tails = [(start, wet) for (start, _end), wet in zip(offsets, wets) if wet is not None]
        if tails:
            out = np.zeros((max(advance, *(start + len(wet) for start, wet in tails)), 2), dtype=np.float32)
            out[:advance] = joined
            for start, wet in tails:
                out[start:start + len(wet)] += wet
            joined = out
        if spans is not None:
            spans.update((chunk.index, (*offset, lines))
                         for chunk, offset, lines in zip(chunks, offsets, line_offsets))
        return joined, advance

    if isinstance(node, PauseNode):  # a negative pause is an overlap, placed by its sequence
        silence = np.zeros((max(0, int(round(node.seconds * rate))), 2), dtype=np.float32)
        return silence, len(silence)

    if isinstance(node, SoundNode):
        samples = _placed_sound(node, ctx)
        samples = audio.apply_gain_envelope(samples, node.envelope)
        volume = node.volume * audio.distance_gain(node.distance)
        if volume != 1.0:
            samples = (samples * float(volume)).astype(np.float32, copy=False)
        sound_pos = round(float(np.clip(sum(node.pan) / 2, -1.0, 1.0)), 2) if node.pan is not None else 0.0
        tail_extra = (len(rooms.room_response(ctx.room, rate, sound_pos)) - 1
                      if ctx.room in rooms.ROOMS and not node.loop
                      and node.perspective not in {"editorial", "subjective"} and len(samples) else 0)
        advance = max(0, len(samples) - tail_extra)
        if spans is not None:
            spans.update([_sound_span(node, advance)])
        return samples, advance

    if isinstance(node, SequentialNode):
        placed: list[tuple[int, np.ndarray]] = []
        dry_placed = []
        cursor, previous = 0, None  # previous: the last speech before this child, with no pause or sound between
        floor = 0  # the earliest an overlap may start what follows
        spoken = None  # the last child, when it is speech: (its index in placed, start, spoken length)
        for child in node.children:
            if isinstance(child, PauseNode) and child.seconds < 0:
                # A written overlap: what follows starts this much before the previous child ends,
                # in place of the usual gap, never past half of its last line.
                if placed:
                    cursor = max(cursor + int(round(child.seconds * rate)), floor)
                previous = None
                continue
            child_spans: Spans = {}
            seg, advance = _render(child, ctx, child_spans)
            if seg.size == 0:
                continue
            edges = None if isinstance(child, PauseNode) or is_sound_only_node(child) else _edge_texts(child, ctx)
            if edges is not None and previous is not None:
                # A barge-in's negative gap overlaps the previous child, never past half of its last line.
                narrator = is_narrator(previous[0]) or is_narrator(edges[0])
                gap = int(rate * audio.turn_gap(previous[1], edges[1], previous[0] == edges[0],
                                                narrator_turn=narrator))
                cursor = max(cursor + gap, floor)
            if edges is not None and spoken is not None and cursor < spoken[1] + spoken[2]:
                # Barged in on: the interrupted lines and their room sound give way under this child.
                index, start, length = spoken
                interrupted = placed[index][1].copy()
                audio.yield_tail(interrupted, cursor - start, start + length - cursor)
                placed[index] = (start, interrupted)
            spoken = (len(placed), cursor, advance) if isinstance(child, SpeechNode) else None
            placed.append((cursor, seg))
            if id(child) in ctx.dialogue:
                dry_placed.append((cursor, ctx.dialogue[id(child)]))
            # A speech block holds several lines: half of the whole block could reach back before
            # its last line starts, putting what follows ahead of the line it answers.
            floor = cursor + advance // 2
            # The line that ends last is the one answered, not a short reaction delayed under it.
            speech = [(start + lines[-1][0], start + lines[-1][1]) if lines else (start, end)
                      for key, (start, end, lines) in child_spans.items() if isinstance(key, int)]
            if speech:
                first, last = max(speech, key=lambda bounds: (bounds[1], bounds[0]))
                floor = cursor + first + (last - first) // 2
            if spans is not None:
                spans.update((index, (start + cursor, end + cursor, lines))
                             for index, (start, end, lines) in child_spans.items())
            cursor += advance
            previous = (edges[2], edges[3]) if edges is not None else None
        length = max([cursor] + [start + len(seg) for start, seg in placed])
        out = np.zeros((length, 2), dtype=np.float32)
        dry = np.zeros_like(out)
        for start, seg in placed:
            out[start:start + len(seg)] += seg
        for start, arr in dry_placed:
            end = min(len(dry), start + len(arr))
            dry[start:end] += arr[:end - start]
        ctx.dialogue[id(node)] = dry
        return out, cursor

    if isinstance(node, ParallelNode):
        # A scene's room is heard by the sounds inside it, and its voices when the script sets it;
        # its stage places the speakers it names for this scene.
        stage = {speaker: position for speaker, position in node.stage if not is_narrator(speaker)}
        ctx = replace(ctx, room=_scene_room(node, ctx) or ctx.room, scene_room=node.room or ctx.scene_room,
                      positions={**ctx.positions, **stage} if stage else ctx.positions,
                      holds=(*ctx.holds, *((id(node), phrase, seconds) for phrase, seconds in node.holds)))
        tracks: list[dict] = []
        track_spans: list[Spans | None] = []  # each child's own spans; None for a cue mixed here
        for child in node.children:
            if isinstance(child, SoundNode):
                # Volume and distance apply after the mix levels the sound to the speech.
                tracks.append({"audio": _placed_sound(child, ctx), "loop": child.loop, "is_sound": True,
                               "volume": child.volume * audio.distance_gain(child.distance), "fade": child.fade,
                               "envelope": child.envelope, **({"tail": node.tail} if node.tail else {})})
                track_spans.append(None)
            else:
                child_spans: Spans = {}
                child_audio, advance = _render(child, ctx, child_spans)
                tracks.append({"audio": child_audio, "advance": advance, "loop": False,
                               "is_sound": is_sound_only_node(child), "volume": 1.0,
                               "dialogue": ctx.dialogue.get(id(child), np.zeros_like(child_audio))})
                track_spans.append(child_spans)
        _place_reactions(node, tracks, track_spans, rate)
        speech_spans = {k: v for own in track_spans if own for k, v in own.items() if isinstance(k, int)}
        anchor_words = sorted(
            ((text, a + start, b + start)
             for index, (start, _end, _lines) in speech_spans.items()
             for line in ctx.words.get(index, []) for text, a, b in line), key=lambda w: w[1])
        anchor_lines = [
            (text, start + a, start + b)
            for index, (start, _end, bounds) in speech_spans.items()
            for text, (a, b) in zip(ctx.takes[index].chunk.lines or (ctx.takes[index].chunk.text,), bounds)]
        for child, track in zip(node.children, tracks):
            if not isinstance(child, SoundNode):
                continue
            start = resolve_anchor(child.anchor, anchor_words, anchor_lines,
                                   edge=child.edge, occurrence=child.occurrence) if child.anchor else 0
            if start is None:
                # Unresolvable optional cues must not fire at the beginning of the scene.
                track["audio"] = track["audio"][:0]
                continue
            track["offset"] = start
            track["speech_relative"] = bool(child.anchor)
            if child.end_anchor:
                end = resolve_anchor(child.end_anchor, anchor_words, anchor_lines, occurrence=child.end_occurrence)
                if end is not None:
                    track["end"] = max(track["offset"], end)
            if child.loop and child.resume:
                key = child.name or child.description
                track["cursor"] = ctx.bed_cursors.get(key, 0)
                end = min(track.get("end", float("inf")), max((t.get("advance", 0) for t in tracks), default=0))
                ctx.bed_cursors[key] = track["cursor"] + max(0, int(end) - track["offset"])
        mix = audio.mix_parallel(tracks, rate, lead_in=node.lead_in or None)
        dry = np.zeros_like(mix.audio)
        for track in tracks:
            arr = track.get("dialogue")
            if arr is not None:
                end = min(len(dry), mix.speech_offset + len(arr))
                dry[mix.speech_offset:end] += arr[:end - mix.speech_offset]
        ctx.dialogue[id(node)] = dry
        if spans is not None:
            for child, track, own, length in zip(node.children, tracks, track_spans, mix.sound_lengths):
                if own is None:
                    if length <= 0:
                        continue
                    key, (_start, end, info) = _sound_span(child, length)
                    start = int(track.get("offset", 0)) + (mix.speech_offset if track.get("speech_relative") else 0)
                    spans[key] = (start, end, info)
                    continue
                # Parallel tracks all start together; speech waits for the lead-in, sounds do not.
                shift = 0 if track["is_sound"] else mix.speech_offset
                spans.update((key, (start + shift, end + shift, lines))
                             for key, (start, end, lines) in own.items())
        return mix.audio, mix.advance

    return np.zeros((0, 2), dtype=np.float32), 0


def _render_ast(
    node: TreeNode,
    node_chunks: dict[int, list[Chunk]],
    takes: dict[int, Take],
    sound_clips: dict[str, Path],
    rate: int,
    decoded: dict[Path, np.ndarray] | None = None,
    spans: Spans | None = None,
    gains: dict[str, float] | None = None,
    positions: dict[str, float] | None = None,
    placements: dict[int, float] | None = None,
    words: dict[int, list[list[tuple[str, int, int]]]] | None = None,
) -> np.ndarray:
    """Recursively render a Drama 3 AST node into (frames, 2) float32 stereo audio at ``rate``.

    ``spans``, when given, receives each chunk's (start, end) samples in the returned audio,
    keyed by chunk index, with the (start, end) of each of its script lines inside the take;
    and each sound cue's, keyed ``("sound", id)``, with its name and whether it loops.
    ``gains`` scales each speaker's takes (see ``speaker_gains``) and ``positions`` places
    them left to right (see ``speaker_positions``); unlisted speakers are centred. A scene's
    ``stage`` moves the speakers it names. ``placements``, when given, receives each chunk's
    position as mixed, keyed by chunk index; ``words``, each aligned take's words per script
    line as (text, start, end) samples inside the take.
    """
    ctx = _Render(node_chunks, takes, sound_clips, rate, {} if decoded is None else decoded, gains or {},
                  positions or {}, placements={} if placements is None else placements,
                  words={} if words is None else words)
    return _render(node, ctx, spans)[0]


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
    from h3_app.audio.breeze_script import (
        TRANSLATE_MODE_LINE_BY_LINE,
        TRANSLATE_MODE_SKIP,
        adapt_drama3_lines_for_breeze,
        normalize_translate_mode,
        resolve_translate_model,
        strip_drama3_tags_for_breeze,
    )
    from h3_app.audio.serving import (
        clamp_s2pro_top_k,
        load_breeze_settings,
        resolve_breeze_server,
        shared_s2pro_server,
    )
    from h3_app.audio.tts import ENGINE_BREEZE_TTS2, ENGINE_DRAMA3, ENGINE_S2_PRO, normalize_speech_engine

    resolved_tts_engine = normalize_speech_engine(getattr(request, "tts_engine", ENGINE_DRAMA3), default=ENGINE_DRAMA3)
    using_breeze = resolved_tts_engine == ENGINE_BREEZE_TTS2
    using_s2pro = resolved_tts_engine == ENGINE_S2_PRO
    breeze_cfg = None
    if using_breeze:
        cfg, settings = None, None
        breeze_cfg = load_breeze_settings()
        server = resolve_breeze_server(runtime, breeze_cfg)
        label = f"Breeze-TTS-2 ({server.label})"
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

    engine_id = server.take_engine_id if (using_breeze or using_s2pro) else _take_engine(server)
    stage_ref = (
        server.stage_reference
        if using_breeze or using_s2pro or cfg.backend == BACKEND_COMFYUI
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

    breeze_adapted: dict[int, tuple[str, str]] = {}
    breeze_translate_mode = normalize_translate_mode(getattr(request, "breeze_translate_mode", "single"))
    breeze_translate_model = resolve_translate_model(
        getattr(request, "breeze_translate_model", ""), breeze_translate_mode
    )
    breeze_guidance = float(getattr(request, "breeze_guidance_scale", 2.5))
    if using_breeze:
        reused_prev_translations = 0
        skip_translate = breeze_translate_mode == TRANSLATE_MODE_SKIP
        if forced or remix_only:
            for chunk in chunks:
                pchunk = matched_prev.get(chunk.index)
                if not pchunk:
                    continue
                if skip_translate and forced and str(pchunk.get("take") or "") in forced:
                    continue
                if pchunk.get("breeze_text") or pchunk.get("breeze_instructions"):
                    breeze_adapted[chunk.index] = (
                        str(pchunk.get("breeze_instructions") or ""),
                        str(pchunk.get("breeze_text") or chunk.text),
                    )
                    reused_prev_translations += 1

        if forced and matched_prev and any(
            str(matched_prev.get(c.index, {}).get("take") or "") in forced for c in chunks
        ):
            chunks_to_adapt = [
                c for c in chunks
                if c.index not in breeze_adapted
                and str(matched_prev.get(c.index, {}).get("take") or "") in forced
            ]
        elif remix_only and matched_prev:
            chunks_to_adapt = [
                c for c in chunks
                if c.index not in breeze_adapted
                and not str(matched_prev.get(c.index, {}).get("take") or "")
            ]
        else:
            chunks_to_adapt = [c for c in chunks if c.index not in breeze_adapted]

        if chunks_to_adapt and skip_translate:
            for c in chunks_to_adapt:
                breeze_adapted[c.index] = ("", strip_drama3_tags_for_breeze(c.text))
            print(
                f"[breeze-tts2] Skipping auto-translation for {len(chunks_to_adapt)} line(s) (stripped Drama 3 tags)",
                flush=True,
            )
            yield GenerationUpdate(
                None,
                f"Skipped auto-translation for {len(chunks_to_adapt)} line(s); stripped Drama 3 tags for Breeze-TTS-2.",
            )
        elif chunks_to_adapt:
            cast_hints = {
                speaker_label(speaker, names): " ".join(str(desc or "").split())
                for speaker, desc in (getattr(request, "voice_descriptions", ()) or ())
                if str(desc or "").strip()
            }
            adapt_items = [
                {
                    "id": str(c.index),
                    "speaker": str(c.speaker),
                    "text": c.text,
                    "cast_hint": cast_hints.get(c.speaker, ""),
                }
                for c in chunks_to_adapt
            ]
            mode_label = "line by line" if breeze_translate_mode == TRANSLATE_MODE_LINE_BY_LINE else "single request"
            print(
                f"[breeze-tts2] Auto-translating {len(chunks_to_adapt)} line(s) "
                f"({mode_label} · {breeze_translate_model})",
                flush=True,
            )
            yield GenerationUpdate(
                None,
                f"Auto-translating {len(chunks_to_adapt)} line(s) for Breeze-TTS-2 ({mode_label} · {breeze_translate_model})…",
            )
            adapted_rows = yield from _with_heartbeat(
                f"Auto-translating script for Breeze-TTS-2 ({breeze_translate_model})",
                lambda report: adapt_drama3_lines_for_breeze(
                    adapt_items,
                    runtime=runtime,
                    writer_config=getattr(request, "writer_config", None),
                    use_llm=True,
                    mode=breeze_translate_mode,
                    model=breeze_translate_model,
                    progress=report,
                    translate_all_lines=True,
                ),
            )
            llm_count = sum(1 for row in adapted_rows if row.source_mode in {"llm", "gemma"})
            cache_count = sum(1 for row in adapted_rows if row.source_mode == "cache")
            rule_count = sum(1 for row in adapted_rows if row.source_mode == "rule")
            parts = []
            if llm_count:
                parts.append(f"{llm_count} {breeze_translate_model}")
            if cache_count:
                parts.append(f"{cache_count} cached")
            if rule_count:
                parts.append(f"{rule_count} rule fallback")
            detail = f" ({', '.join(parts)})" if parts else ""
            print(f"[breeze-tts2] Translated {len(adapted_rows)} line(s){detail}", flush=True)
            yield GenerationUpdate(None, f"Translated {len(adapted_rows)} line(s) for Breeze-TTS-2{detail}.")
            for row in adapted_rows:
                breeze_adapted[int(row.id)] = (row.instructions, row.text)
        elif reused_prev_translations:
            print(
                f"[breeze-tts2] Reusing saved Breeze translation for {reused_prev_translations} line(s)",
                flush=True,
            )
            yield GenerationUpdate(
                None,
                f"Reusing saved Breeze-TTS-2 translation for {reused_prev_translations} line(s).",
            )

    def chunk_sampling(chunk: Chunk) -> dict:
        if not using_breeze:
            return sampling
        breeze_params = {
            "temperature": float(request.temperature),
            "top_p": float(request.top_p),
            "top_k": int(request.top_k) if int(request.top_k) > 0 else 50,
            "guidance_scale": breeze_guidance,
        }
        if chunk.index in breeze_adapted and breeze_adapted[chunk.index][0]:
            breeze_params["instructions"] = breeze_adapted[chunk.index][0]
        return breeze_params

    def chunk_synth_text(chunk: Chunk) -> str:
        if not using_breeze or chunk.index not in breeze_adapted:
            return chunk.text
        return breeze_adapted[chunk.index][1]

    def budget(chunk: Chunk) -> int:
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
    if getattr(request, "previous_result", "") and not legacy and not using_breeze:
        from .incremental import migrate_lines
        migrate_lines(request.previous_result, store, set(keys.values()), references, sampling, budget,
                      runtime=runtime, free_gpu=free_gpu, hf_token=hf_token, engine=engine_id)
    forced_indices: set[int] = {
        chunk.index for chunk in chunks if keys[chunk.index] in forced
    }
    if forced and not forced_indices and using_breeze and matched_prev:
        forced_indices = {
            chunk.index
            for chunk in chunks
            if str(matched_prev.get(chunk.index, {}).get("take") or "") in forced
        }
    if forced and not forced_indices:
        raise H3Error("That line changed since it was generated. Generate speech, then choose the line again.")
    takes: dict[int, Take] = {}
    invalid_cached: dict[int, str] = {}
    for chunk in chunks:
        if chunk.index in forced_indices:
            continue
        saved = take_store.load_take(store, keys[chunk.index])
        if saved is None and using_breeze and (forced or remix_only) and chunk.index in matched_prev:
            prev_key = str(matched_prev[chunk.index].get("take") or "")
            if prev_key and prev_key != keys[chunk.index]:
                fallback_saved = take_store.load_take(store, prev_key)
                if fallback_saved is not None:
                    saved = fallback_saved
                    keys[chunk.index] = prev_key
        if saved is not None:
            try:
                check = audio.check_take(*saved, expected_seconds(chunk.text),
                                         max_seconds=budget(chunk) / FRAMES_PER_SECOND)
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
        if using_breeze:
            print(
                f"[breeze-tts2] Generating {len(pending_chunks)} chunk(s) on {label} ({reused} reused)",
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
        total = len(pending_chunks)
        done_count = 0
        workers = _worker_count(request.parallel, total, server)
        pool_prefix = "breeze-tts2" if using_breeze else (
            "s2pro-sglang" if using_s2pro else (
                "drama3-comfy" if cfg.backend == BACKEND_COMFYUI else "drama3-sglang"
            )
        )
        mode_note = " (sequential)" if workers == 1 and getattr(server, "max_workers", 16) == 1 else ""
        with _request_pool(workers, pool_prefix) as (pool, stopped):
            pending = {
                pool.submit(contextvars.copy_context().run, synthesize, chunk, stopped): chunk
                for chunk in pending_chunks
            }
            while pending:
                done, _ = wait(pending, timeout=HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
                job = CURRENT_JOB.get()
                if job is not None and job.cancelled.is_set():
                    for future in pending:
                        future.cancel()
                    job.check()
                for future in done:
                    chunk = pending.pop(future)
                    take = takes[chunk.index] = future.result()
                    done_count += 1
                    if take.check is None or take.check.ok:
                        try:
                            take_store.save_take(store, keys[chunk.index], take.wav)
                        except OSError as exc:  # a full disk must not fail the job
                            yield GenerationUpdate(None, f"Could not save take {chunk.index + 1}: {exc}")
                progress((done_count, total), desc=f"Generating speech{mode_note}")
                yield GenerationUpdate(None, f"Generating speech on {label}{mode_note}: {done_count}/{total} chunks "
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
    aligned = ordered if word_timing else [
        take for take in ordered
        if take.chunk.index in cued_take_indices or len(take.chunk.lines) > 1
    ]
    if aligned:
        from . import alignment as alignment_mod
        from h3_app.dubbing import tools

        yield GenerationUpdate(None, "Aligning subtitle words to generated speech…" if word_timing
                               else "Aligning subtitle lines to generated speech…")
        try:
            if alignment_mod.align_take is alignment_mod._default_align_take and len(aligned) > 1:
                batch_results = alignment_mod.align_takes(
                    aligned, store, runtime, free_gpu=free_gpu, hf_token=hf_token
                )
                for take, (bounds, words, err) in zip(aligned, batch_results):
                    if err is None and bounds is not None:
                        take.line_bounds = bounds
                        take.line_words = words if word_timing or take.chunk.index in cued_take_indices else None
                    elif word_timing or len(take.chunk.lines) > 1 or take.chunk.index in cued_take_indices:
                        alignment_notes.append(f"chunk {take.chunk.index + 1}: {err}")
            else:
                for take in aligned:
                    job = CURRENT_JOB.get()
                    if job is not None:
                        job.check()
                    try:
                        take.line_bounds, words = alignment_mod.align_take(
                            take, store, runtime, free_gpu=free_gpu, hf_token=hf_token
                        )
                        take.line_words = words if word_timing or take.chunk.index in cued_take_indices else None
                    except Exception as exc:
                        if job is not None:
                            job.check()
                        if word_timing or len(take.chunk.lines) > 1 or take.chunk.index in cued_take_indices:
                            alignment_notes.append(f"chunk {take.chunk.index + 1}: {exc}")
        finally:
            tools.stop()  # release alignment VRAM before the next speech job
    rate = ordered[0].rate
    spans: Spans = {}
    placements: dict[int, float] = {}
    word_spans: dict[int, list[list[tuple[str, int, int]]]] = {}
    joined = _render_ast(tree, node_chunks, takes, sound_clips, rate, spans=spans, gains=speaker_gains(takes),
                         positions=speaker_positions(chunks), placements=placements, words=word_spans)
    joined = audio.master(audio.add_room_tone(joined, rate), rate)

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
    stamp = time.strftime("%Y%m%d-%H%M%S")
    title = str(getattr(request, "title", "") or "").strip()
    # A full 32-hex id lets the UI find this file (and its settings) from Gradio's cached copy.
    result = runtime.output_dir / "drama3" / f"{title_stem(title)}_{stamp}_{uuid.uuid4().hex}.mp3"
    result.parent.mkdir(parents=True, exist_ok=True)
    audio.save_mp3(joined, rate, result)
    try:
        from h3_app.soundstage.results import lossless_master_path
        master = lossless_master_path(result)
        master.parent.mkdir(parents=True, exist_ok=True)
        tmp_master = master.with_name(f".{uuid.uuid4().hex}.wav")
        tmp_master.write_bytes(audio.encode_wav(joined, rate))
        tmp_master.replace(master)
    except OSError:
        pass
    failed = [take for take in ordered if take.check is not None and not take.check.ok]
    write_snapshot(result, {
        "family": SOUNDSTAGE_FAMILY,
        "settings": {
            "title": title,
            "backend": label,
            "tts_engine": resolved_tts_engine,
            "drama3_model": (
                breeze_cfg.active_model_label
                if using_breeze and breeze_cfg is not None
                else ("fishaudio/s2-pro" if using_s2pro else cfg.active_model_key)
            ),
            **({"breeze_translate_mode": breeze_translate_mode,
                **({"breeze_translate_model": breeze_translate_model}
                   if breeze_translate_mode != TRANSLATE_MODE_SKIP else {}),
                "breeze_guidance_scale": breeze_guidance} if using_breeze else {}),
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
                        "attempts": t.attempts,
                        "speaker_effects": list(t.chunk.speaker_effects),
                        **({"breeze_instructions": breeze_adapted[t.chunk.index][0],
                            "breeze_text": breeze_adapted[t.chunk.index][1]}
                           if using_breeze and t.chunk.index in breeze_adapted else {}),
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
                                      "audio": take_audio_digest(t.samples, t.rate)} if t.chunk.index in spans else None,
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
    done_prefix = label if (using_breeze or using_s2pro) else f"Drama 3 ({label})"
    yield GenerationUpdate(fresh_audio(result), f"{done_prefix} complete · {len(chunks)} chunks{reuse_note} · "
                                        f"{len(joined) / rate:.1f}s in {time.monotonic() - started:.0f}s{note}")
