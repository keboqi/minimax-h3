"""Unified Speech (TTS) service and `LineSpeaker` protocol for ZONOS3-Small, S2 Pro, Drama 3, and Qwen3-TTS."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import contextvars
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Iterator
import uuid

import numpy as np

from h3_app.audio.phonemes import strip_notes
from h3_app.drama3.serving import generate as drama_generate
from h3_app.drama3.serving.server import SpeechRequestError
from h3_app.drama3.serving.speech import LineSpeaker as Drama3LineSpeaker, SpokenLine, run_blocking
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import CURRENT_JOB, JobCancelled
from h3_app import voice_design as qwen_voice_design

from . import pcm
from .serving import (
    BACKEND_REMOTE,
    BACKEND_ZONOS3_SERVE,
    S2ProSettings,
    ZONOS3_STUDIO_INSTRUCTION,
    Zonos3ServingSettings,
    clamp_s2pro_top_k,
    format_zonos3_voice_design_instructions,
    load_zonos3_settings,
    resolve_zonos3_server,
    shared_s2pro_server,
    zonos3_frame_budget,
    zonos3_sampling_params,
)
from .zonos3_script import (
    adapt_drama3_text_for_zonos3,
    has_zonos3_pause_tags,
    strip_speech_tags,
    zonos3_line_instructions,
)

ENGINE_ZONOS3 = "zonos3_small"
ENGINE_S2_PRO = "s2_pro"
ENGINE_DRAMA3 = "drama3"
ENGINE_QWEN3_TTS = "qwen3_tts"

SPEECH_ENGINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Drama 3", ENGINE_DRAMA3),
    ("S2 Pro", ENGINE_S2_PRO),
    ("ZONOS3-Small", ENGINE_ZONOS3),
    ("Qwen3-TTS", ENGINE_QWEN3_TTS),
)
DUBBING_SPEECH_ENGINES: tuple[tuple[str, str], ...] = (
    ("Drama 3", ENGINE_DRAMA3),
    ("S2 Pro", ENGINE_S2_PRO),
    ("ZONOS3-Small", ENGINE_ZONOS3),
)


def normalize_speech_engine(raw: str | None, *, default: str = ENGINE_DRAMA3) -> str:
    val = str(raw or "").strip().lower()
    if val in {"zonos3_small", "zonos3-small", "zonos3", "zonos", "zyphra/zonos3-small"}:
        return ENGINE_ZONOS3
    if val in {"s2_pro", "s2-pro", "s2pro", "s2 pro", "fishaudio/s2-pro", "fish-s2-pro"}:
        return ENGINE_S2_PRO
    if val in {"qwen3_tts", "qwen3-tts", "qwen", "qwen3-tts voicedesign"}:
        return ENGINE_QWEN3_TTS
    if val in {"drama3", "drama 3", "fishaudio/drama-3"}:
        return ENGINE_DRAMA3
    return default


class Zonos3LineSpeaker:
    """`LineSpeaker`-compatible batch speaker backed by ZONOS3-Small (`zonos3-serve`, `SGLang-Omni`, or Remote API).

    Automatically adapts Drama 3 markup deterministically via `adapt_drama3_text_for_zonos3`
    (preserving `[...]` delivery cues and audible events verbatim, converting scoped XML tags
    and `<#x#>` pauses >= 0.35s, and stripping `{pronunciation}` notes).
    """

    def __init__(self, runtime, settings: Zonos3ServingSettings | None = None):
        self.runtime = runtime
        self.settings = settings or load_zonos3_settings()
        self.server = resolve_zonos3_server(runtime, self.settings)
        self.label = f"ZONOS3-Small ({self.server.label})"

    @property
    def take_engine_id(self) -> str:
        return self.server.take_engine_id

    def reference(self, path: str | Path) -> Path:
        return self.server.stage_reference(path)

    @staticmethod
    def budget(text: str) -> int:
        clean = strip_speech_tags(str(text or "")) or "."
        return zonos3_frame_budget(clean, drama_generate.expected_seconds)

    def ready(self, free_gpu: Callable[[], None], hf_token: str | None = None) -> Iterator[GenerationUpdate]:
        def _prepare(report: Callable[[str], None]):
            self.server.ensure_ready(free_gpu, progress=report, hf_token=hf_token)

        yield from run_blocking(f"Preparing {self.label}", _prepare)

    def speak(
        self,
        lines: list[tuple[Any, str, Path | None, str]],
        *,
        sampling: dict[str, Any],
        parallel: int,
        thread_prefix: str = "zonos3-lines",
        voice_design: bool = False,
        keep_going: bool = False,
        line_instructions: dict[Any, str] | None = None,
        line_seeds: dict[Any, int] | None = None,
    ) -> Iterator[list[SpokenLine]]:
        cfg_multiplier = 1 + sum(
            1
            for k in ("reference_cfg", "instruction_cfg", "tag_cfg")
            if float((sampling or {}).get(k) or 1.0) > 1.0
        )
        server_cap = max(1, int(getattr(self.server, "max_workers", 16)) // cfg_multiplier)
        max_workers = max(1, min(int(parallel or 1), server_cap, max(1, len(lines))))
        stopped = threading.Event()

        def synthesize(item) -> SpokenLine:
            key, raw_text, reference, transcript = item
            clean_text = adapt_drama3_text_for_zonos3(str(raw_text or ""))
            per_line_sampling = dict(sampling or {})
            if has_zonos3_pause_tags(clean_text):
                per_line_sampling["pauses"] = True
            if line_seeds and key in line_seeds:
                per_line_sampling["seed"] = line_seeds[key]
            if line_instructions and key in line_instructions and line_instructions[key]:
                per_line_sampling["instructions"] = line_instructions[key]
            # Voice design (no reference voice) on ZONOS3-Small can occasionally emit EOA early
            # on a given seed across both `zonos3-serve` and `vLLM-Omni`. Retry with a rotated
            # seed (and without `instruction_cfg > 1`) while keeping `instructions` untouched.
            retry = None
            if voice_design and per_line_sampling.get("instructions"):
                retry = per_line_sampling.copy()
                retry.pop("instruction_cfg", None)
                if retry.get("seed") is not None:
                    retry["seed"] = (int(retry["seed"]) + 7919) & 0x7FFFFFFF
            try:
                attempt = drama_generate.best_take(
                    self.server,
                    text=clean_text,
                    reference=reference,
                    transcript=strip_notes(str(transcript or "")),
                    max_new_tokens=self.budget(clean_text),
                    sampling=per_line_sampling,
                    attempts=2,
                    stopped=stopped,
                    retry_sampling=retry,
                    min_duration_ratio=0.45 if retry else 0.0,
                )
            except (SpeechRequestError, ValueError) as exc:
                if not keep_going or (isinstance(exc, SpeechRequestError) and not exc.rejected_line):
                    raise
                return SpokenLine(
                    key,
                    b"",
                    np.zeros(0, dtype=np.float32),
                    0,
                    f"generation failed: {exc}",
                    no_audio=isinstance(exc, SpeechRequestError) and exc.no_audio,
                )
            problem = "" if attempt.check.ok else attempt.check.reason
            if problem == "no speech" and retry is not None:
                problem = ("no speech after two voice design attempts "
                           f"({attempt.check.voiced_seconds:.2f}s active in {attempt.check.seconds:.2f}s of audio).")
            return SpokenLine(key, attempt.wav, attempt.samples, attempt.rate, problem)

        pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_prefix)
        try:
            pending = {pool.submit(contextvars.copy_context().run, synthesize, item): item for item in lines}
            while pending:
                finished, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                job = CURRENT_JOB.get()
                if job is not None and job.cancelled.is_set():
                    stopped.set()
                    for future in pending:
                        future.cancel()
                    job.check()
                for future in finished:
                    pending.pop(future, None)
                completed: list[SpokenLine] = []
                error: Exception | None = None
                for future in finished:
                    try:
                        completed.append(future.result())
                    except Exception as exc:
                        if error is None:
                            error = exc
                yield completed
                if error is not None:
                    stopped.set()
                    raise error
        finally:
            stopped.set()
            pool.shutdown(wait=False, cancel_futures=True)


class S2ProLineSpeaker:
    """`LineSpeaker`-compatible batch speaker backed by Fish Audio S2-Pro on SGLang-Omni."""

    def __init__(self, runtime, settings: S2ProSettings | None = None):
        self.runtime = runtime
        self.settings = settings or S2ProSettings.from_environment(runtime)
        self.server = shared_s2pro_server(runtime, self.settings)
        self.label = f"S2 Pro ({self.server.label})"

    @property
    def take_engine_id(self) -> str:
        return self.server.take_engine_id

    def reference(self, path: str | Path) -> Path:
        return self.server.stage_reference(path)

    @staticmethod
    def budget(text: str) -> int:
        return drama_generate.frame_budget(str(text or "") or ".", 2048)

    def ready(self, free_gpu: Callable[[], None], hf_token: str | None = None) -> Iterator[GenerationUpdate]:
        def _prepare(report: Callable[[str], None]):
            self.server.ensure_ready(free_gpu, progress=report, hf_token=hf_token)

        yield from run_blocking(f"Preparing {self.label}", _prepare)

    def speak(
        self,
        lines: list[tuple[Any, str, Path | None, str]],
        *,
        sampling: dict[str, Any],
        parallel: int,
        thread_prefix: str = "s2pro-lines",
        keep_going: bool = False,
        line_instructions: dict[Any, str] | None = None,
        line_seeds: dict[Any, int] | None = None,
    ) -> Iterator[list[SpokenLine]]:
        del line_instructions  # S2 Pro reads inline [tags] directly in line text
        max_workers = max(1, min(int(parallel or 1), getattr(self.server, "max_workers", 16), max(1, len(lines))))
        stopped = threading.Event()

        def synthesize(item) -> SpokenLine:
            key, raw_text, reference, transcript = item
            per_line_sampling = dict(sampling or {})
            if "top_k" in per_line_sampling:
                per_line_sampling["top_k"] = clamp_s2pro_top_k(per_line_sampling["top_k"])
            if line_seeds and key in line_seeds:
                per_line_sampling["seed"] = line_seeds[key]
            try:
                attempt = drama_generate.best_take(
                    self.server,
                    text=str(raw_text or ""),
                    reference=reference,
                    transcript=strip_notes(str(transcript or "")),
                    max_new_tokens=self.budget(str(raw_text or "")),
                    sampling=per_line_sampling,
                    attempts=drama_generate.AUTOMATIC_RETRIES + 1,
                    stopped=stopped,
                )
            except (SpeechRequestError, ValueError) as exc:
                if not keep_going or (isinstance(exc, SpeechRequestError) and not exc.rejected_line):
                    raise
                return SpokenLine(
                    key,
                    b"",
                    np.zeros(0, dtype=np.float32),
                    0,
                    f"generation failed: {exc}",
                    no_audio=isinstance(exc, SpeechRequestError) and exc.no_audio,
                )
            problem = "" if attempt.check.ok else attempt.check.reason
            return SpokenLine(key, attempt.wav, attempt.samples, attempt.rate, problem)

        pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_prefix)
        try:
            pending = {pool.submit(contextvars.copy_context().run, synthesize, item): item for item in lines}
            while pending:
                finished, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                job = CURRENT_JOB.get()
                if job is not None and job.cancelled.is_set():
                    stopped.set()
                    for future in pending:
                        future.cancel()
                    job.check()
                for future in finished:
                    pending.pop(future, None)
                completed: list[SpokenLine] = []
                error: Exception | None = None
                for future in finished:
                    try:
                        completed.append(future.result())
                    except Exception as exc:
                        if error is None:
                            error = exc
                yield completed
                if error is not None:
                    stopped.set()
                    raise error
        finally:
            stopped.set()
            pool.shutdown(wait=False, cancel_futures=True)


def create_line_speaker(runtime, engine: str | None = None):
    """Return a `LineSpeaker` instance for `drama3`, `s2_pro`, or `zonos3_small`."""
    resolved = normalize_speech_engine(engine, default=ENGINE_DRAMA3)
    if resolved == ENGINE_ZONOS3:
        return Zonos3LineSpeaker(runtime)
    if resolved == ENGINE_S2_PRO:
        return S2ProLineSpeaker(runtime)
    return Drama3LineSpeaker(runtime)


@dataclass(frozen=True)
class SingleSpeechResult:
    audio_path: Path
    sample_rate: int
    duration_seconds: float
    engine: str
    backend_label: str
    spoken_text: str
    words: list[dict[str, Any]]


def synthesize_single_speech(
    text: str,
    runtime,
    *,
    engine: str = ENGINE_DRAMA3,
    instructions: str = "",
    reference_audio: str | Path | None = None,
    reference_transcript: str = "",
    language: str = "Auto",
    reference_cfg: float = 1.0,
    instruction_cfg: float = 1.0,
    tag_cfg: float = 1.0,
    temperature: float = 0.75,
    top_p: float = 0.69,
    top_k: int = 80,
    repetition_penalty: float = 2.4,
    seed: int = -1,
    align_output: bool = False,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> SingleSpeechResult:
    """Synthesize a standalone clip in `/audio/#tts` across ZONOS3-Small, S2 Pro, Drama 3, or Qwen3-TTS."""
    cleaned_input = str(text or "").strip()
    if not cleaned_input:
        raise H3Error("Enter speech text before generating audio.")

    resolved_engine = normalize_speech_engine(engine, default=ENGINE_DRAMA3)
    output_dir = Path(runtime.output_dir) / "audio"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{resolved_engine}_{uuid.uuid4().hex[:12]}.wav"

    staged_ref: Path | None = None
    if resolved_engine == ENGINE_QWEN3_TTS:
        desc = str(instructions or "Clear, natural studio voice with balanced pacing.").strip()
        lang_lookup = {item.lower(): item for item in qwen_voice_design.LANGUAGES}
        raw_lang = str(language or "").strip().lower()
        if raw_lang in lang_lookup:
            qwen_lang = lang_lookup[raw_lang]
        elif raw_lang in {"zh", "zh-cn", "zh-hans", "mandarin", "简体中文", "中文"}:
            qwen_lang = "Chinese"
        elif raw_lang in {"en", "en-us", "en-gb"}:
            qwen_lang = "English"
        else:
            qwen_lang = "Auto"
        plain_spoken = strip_speech_tags(cleaned_input)
        report("Synthesizing with Qwen3-TTS")
        clip_path, _transcript = qwen_voice_design.generate_reference(
            desc, plain_spoken, qwen_lang, runtime, free_gpu=free_gpu, hf_token=hf_token
        )
        samples = pcm.load_audio_file(clip_path, 24000, stereo=False)
        tidied_qwen = pcm.tidy_take(samples, 24000)
        if tidied_qwen.size > 0:
            samples = tidied_qwen
        pcm.write_wav(samples, 24000, target)
        clip_path.unlink(missing_ok=True)
        backend_label = "Qwen3-TTS 1.7B"
        spoken_clean = plain_spoken
        rate = 24000
    else:
        speaker = create_line_speaker(runtime, resolved_engine)
        for update in speaker.ready(free_gpu, hf_token=hf_token):
            if getattr(update, "status", ""):
                report(str(update.status))

        if reference_audio and str(reference_audio).strip():
            staged_ref = speaker.reference(reference_audio)

        if resolved_engine == ENGINE_ZONOS3:
            formatted_text = adapt_drama3_text_for_zonos3(cleaned_input)
            spoken_clean = strip_speech_tags(formatted_text)
            effective_instructions = (
                format_zonos3_voice_design_instructions(
                    instructions,
                    preview_text=spoken_clean,
                    language=language,
                )
                if staged_ref is None and str(instructions or "").strip()
                else instructions
            )
            sampling = zonos3_sampling_params(
                uses_vllm_omni=bool(getattr(speaker.server, "uses_vllm_omni", False)),
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                repetition_penalty=float(repetition_penalty),
                cloned=staged_ref is not None,
                instructions=effective_instructions,
                seed=int(seed) if int(seed) >= 0 else None,
                language=language,
                reference_cfg=float(reference_cfg),
                instruction_cfg=float(instruction_cfg),
                tag_cfg=float(tag_cfg),
                pauses=has_zonos3_pause_tags(formatted_text),
            )
        elif resolved_engine == ENGINE_S2_PRO:
            formatted_text = cleaned_input
            if instructions.strip() and "[" not in formatted_text:
                formatted_text = f"[{instructions.strip()}] {formatted_text}"
            spoken_clean = strip_speech_tags(cleaned_input)
            sampling = {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": clamp_s2pro_top_k(top_k),
            }
            if int(seed) >= 0:
                sampling["seed"] = int(seed)
        else:
            formatted_text = cleaned_input
            if instructions.strip() and "[" not in formatted_text:
                formatted_text = f"[{instructions.strip()}] {formatted_text}"
            spoken_clean = strip_speech_tags(cleaned_input)
            sampling = {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
            }
            # Native drama3-serve and ComfyUI Drama 3 accept per-request seed; SGLang-Omni FishOmni rejects it.
            from h3_app.drama3.serving.native_server import NativeServerSettings

            if int(seed) >= 0 and (
                getattr(speaker, "settings", None) is None
                or isinstance(getattr(speaker, "settings", None), NativeServerSettings)
            ):
                sampling["seed"] = int(seed)

        report(f"Generating speech with {speaker.label}")
        if resolved_engine == ENGINE_ZONOS3 and len(formatted_text) > 3800:
            from .zonos3_script import split_zonos3_speech_chunks

            chunks_to_read = split_zonos3_speech_chunks(formatted_text, max_chars=3800)
        else:
            chunks_to_read = [formatted_text]

        chunk_waves: list[np.ndarray] = []
        rate = 0
        for c_idx, chunk_text in enumerate(chunks_to_read):
            chunk_sampling = dict(sampling)
            if resolved_engine == ENGINE_ZONOS3:
                if has_zonos3_pause_tags(chunk_text):
                    chunk_sampling["pauses"] = True
                else:
                    chunk_sampling.pop("pauses", None)
            spoken_result: SpokenLine | None = None
            for batch in speaker.speak(
                [(f"single_{c_idx}", chunk_text, staged_ref, str(reference_transcript or ""))],
                sampling=chunk_sampling,
                parallel=1,
                keep_going=False,
                **({"voice_design": True} if resolved_engine == ENGINE_ZONOS3 and staged_ref is None else {}),
            ):
                for item in batch:
                    spoken_result = item
            if spoken_result is None or spoken_result.samples.size == 0:
                raise H3Error(f"{speaker.label} produced no audio.")
            rate = spoken_result.rate
            has_explicit_pause = has_zonos3_pause_tags(chunk_text)
            raw_chunk = np.asarray(spoken_result.samples, dtype=np.float32)
            tidied_chunk = pcm.tidy_take(
                raw_chunk,
                rate,
                shorten_internal_pauses=not has_explicit_pause,
            )
            conditioned_chunk = pcm.condition_speech_take(
                tidied_chunk if tidied_chunk.size > 0 else raw_chunk,
                rate,
            )
            if chunk_waves and rate > 0:
                # Official Zyphra Studio `speak.ts` `READ_GAP_S = 0.3` between chunks
                chunk_waves.append(np.zeros(int(round(0.3 * rate)), dtype=np.float32))
            chunk_waves.append(conditioned_chunk)

        samples = chunk_waves[0] if len(chunk_waves) == 1 else np.concatenate(chunk_waves)
        pcm.write_wav(samples, rate, target)
        backend_label = speaker.label

    words: list[dict[str, Any]] = []
    clone = resolved_engine == ENGINE_ZONOS3 and staged_ref is not None
    if clone:
        from h3_app.drama3.serving.alignment import needs_short_clone_alignment, trim_aligned_voice

    if spoken_clean.strip() and (align_output or (clone and needs_short_clone_alignment(samples, rate, cleaned_input))):
        try:
            from .align import align_audio_words
            from h3_app.dubbing.tools_worker import alignment_language

            report("Aligning word-level timestamps" if align_output else "Checking cloned speech for a stray ending")
            aligned = align_audio_words(
                target,
                spoken_clean,
                runtime,
                language=(alignment_language(language) or "") if clone else "",
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            report(f"Word alignment unavailable. Keeping generated audio unchanged ({exc})")
        else:
            if align_output:
                words = aligned.words
            if clone and aligned.words:
                last = aligned.words[-1]
                trimmed = trim_aligned_voice(samples, rate, cleaned_input, float(last["start"]), float(last["end"]))
                if trimmed is not None:
                    samples = trimmed
                    pcm.write_wav(samples, rate, target)
                    report("Removed extra speech after the last scripted word")

    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    duration = float(len(samples)) / float(rate) if rate > 0 else 0.0
    return SingleSpeechResult(
        audio_path=target,
        sample_rate=rate,
        duration_seconds=round(duration, 3),
        engine=resolved_engine,
        backend_label=backend_label,
        spoken_text=spoken_clean,
        words=words,
    )
