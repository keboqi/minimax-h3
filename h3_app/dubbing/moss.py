"""MOSS-Transcribe-Diarize backends for speaker-aware dubbing transcription.

Native `moss-serve` is the default managed single-process server (~2–4s cold startup,
dynamic Paged KV Cache starting at ~4.5 GiB VRAM and growing up to 128K tokens / 90 minutes,
concurrent multi-stream continuous batching, and <0.5s host-RAM sleep/wake).
SGLang-Omni remains available on Linux as a selectable secondary server backend, and the
disposable Python worker runs a single recording in Transformers without starting a server.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import threading
from typing import Callable

from h3_app.drama3.serving import environment
from h3_app.drama3.serving.server import FALLBACK_GPU_GIB, SglangOmniServer, gpu_memory, persist_caches
from h3_app.errors import H3Error
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

MODEL_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MODEL_REVISION = "704aa4a9c304e8520be88901e0d1960158ef5b15"
DEFAULT_MODEL = "official"
DOWNLOAD_GB = 1.9
MAX_SECONDS = 90 * 60
BACKEND_MOSS_SERVE = "moss_serve"
BACKEND_SGLANG = "sglang"
BACKEND_PYTHON = "python"
ALL_BACKENDS = (BACKEND_MOSS_SERVE, BACKEND_SGLANG, BACKEND_PYTHON)
BACKEND_LABELS = {
    BACKEND_MOSS_SERVE: "Native moss-serve",
    BACKEND_SGLANG: "SGLang-Omni",
    BACKEND_PYTHON: "Python",
}
# SGLang's runtime slack (CUDA graphs, activations) comes out of the rest of the free memory.
MAX_FRACTION = 0.9
# The job family that uses the server; every other one sleeps it.
FAMILY = "dubbing_analyze"
# Compact output, when a reply has no parsed segments: "[0.48][S01]Welcome everyone[1.66]".
SEGMENT_START = re.compile(r"\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d+)\]", re.IGNORECASE)
TRAILING_END = re.compile(r"\[(?P<end>\d+(?:\.\d+)?)\]\s*$")
TIMESTAMP = re.compile(r"\[\d+(?:\.\d+)?\]")
SPEAKER_PREFIX = re.compile(r"^\s*\[(?P<speaker>S\d+)\]\s*", re.IGNORECASE)


@dataclass(frozen=True)
class MossModel:
    label: str
    repo: str
    revision: str

    @property
    def identity(self) -> str:
        return f"{self.repo}@{self.revision[:12]}"


MODELS = {
    DEFAULT_MODEL: MossModel("Official (OpenMOSS)", MODEL_REPO, MODEL_REVISION),
    "ja-nsfw": MossModel("Japanese (JA-NSFW)", "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW",
                        "0c8efd2309272acca77fb1cccc22b490fbd55957"),
}


def resolve_model(model: str = "") -> MossModel:
    selected = model or DEFAULT_MODEL
    if selected not in MODELS:
        raise H3Error(f"Unknown MOSS model: {selected}.")
    return MODELS[selected]


@dataclass(frozen=True)
class MossSettings:
    venv: Path
    data_dir: Path
    model_root: Path
    port: int = 8097
    # What the server keeps: index-tts-vllm's 0.20 of an empty RTX PRO 6000, about 19 GiB.
    # That holds a 90-minute request's full 128K context (about 112 KiB of KV cache per
    # token, 14 GiB), the 2 GiB of weights and the encoder and decode graphs.
    memory_gib: float = 19.0
    # One analysis at a time: a single request gets the whole KV pool, and graphs for batch 1
    # alone keep startup's capture and compile short.
    max_seqs: int = 1
    start_timeout: float = 1800.0
    request_timeout: float = 3600.0
    sleep_mode: str = "auto"
    model: MossModel = MODELS[DEFAULT_MODEL]

    @classmethod
    def from_environment(cls, runtime, model: MossModel = MODELS[DEFAULT_MODEL]) -> "MossSettings":
        env = os.environ
        drama3_data = Path(env.get("H3_DRAMA3_SGLANG_DATA") or runtime.comfy_dir.parent / "drama3-serving")
        return cls(
            venv=environment.default_venv(runtime.script_dir),
            data_dir=Path(env.get("H3_MOSS_SGLANG_DATA") or drama3_data / "moss"),
            model_root=model_root(runtime),
            port=int(env.get("H3_MOSS_SGLANG_PORT", "8097")),
            memory_gib=float(env.get("H3_MOSS_SGLANG_MEMORY_GIB", "19")),
            sleep_mode=env.get("H3_MOSS_SGLANG_SLEEP", env.get("H3_DRAMA3_SGLANG_SLEEP", "auto")).lower(),
            model=model,
        )

    def memory_fraction(self, free_mib: float | None) -> float:
        """``--mem-fraction-static`` for a launch with ``free_mib`` free (None: unknown).

        SGLang takes the fraction of the memory free when the server starts, not of the
        whole GPU, so a loaded Drama 3 beside it would otherwise shrink its KV cache.
        (Drama 3's stage-level gpu_memory_fraction is a whole-GPU share, but MOSS's stage
        factory does not take one, so ``--asr.gpu_memory_fraction`` would be ignored.)
        """
        free_gib = free_mib / 1024 if free_mib else FALLBACK_GPU_GIB
        return round(min(MAX_FRACTION, self.memory_gib / free_gib), 3)

    def footprint_mib(self, _total_mib: float = 0.0) -> float:
        """Free GPU memory a launch needs to keep ``memory_gib`` within the fraction cap."""
        return self.memory_gib * 1024 / MAX_FRACTION

    @property
    def model_dir(self) -> Path:
        return model_dir(self.model_root, self.model)

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir


class MossServer(SglangOmniServer):
    label = "MOSS (SGLang-Omni)"
    log_prefix = "moss-serving"
    log_name = "moss-sglang"
    cuda_workers = 1  # one stage: the Whisper encoder and the decoder share a process
    memory_settings = "H3_MOSS_SGLANG_MEMORY_GIB"

    def ensure_ready(self, free_gpu: Callable[[], None], progress: Callable[[str], None] = lambda _m: None,
                     *, evict: bool = True) -> None:
        with self._lock:
            if self.running() and (self._active_requests > 0 or self._uncertain_request):
                self.log_line(f"{self.label} still has an unfinished transcription; restarting before new analysis.")
                self.stop()
        super().ensure_ready(free_gpu, progress, evict=evict)

    def command(self) -> list[str]:
        settings = self.settings
        memory = gpu_memory()
        return [
            str(environment.executable(settings.venv, "sgl-omni")), "serve",
            "--model-path", str(settings.model_dir), "--host", "127.0.0.1", "--port", str(settings.port),
            "--asr.engine.mem_fraction_static", f"{settings.memory_fraction(memory and memory[0]):g}",
            "--asr.engine.max_running_requests", str(settings.max_seqs),
            "--asr.engine.cuda_graph_max_bs", str(settings.max_seqs),
        ]

    def transcribe(self, audio: Path) -> dict:
        """One recording as SGLang-Omni's verbose_json: ``{"text", "segments": [{start, end, text}]}``."""
        import requests

        with self._lock:
            if self.sleeping:
                raise H3Error("MOSS is asleep; wake it before transcribing.")
            self._active_requests += 1
        try:
            with Path(audio).open("rb") as stream:
                response = self.http().post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    data={"response_format": "verbose_json", "temperature": "0"},
                    files={"file": (Path(audio).name, stream, "audio/wav")},
                    timeout=self.settings.request_timeout)
            if not response.ok:
                raise H3Error(f"{self.label} transcription failed (HTTP {response.status_code}): "
                              f"{response.text[:500]}")
            return response.json()
        except requests.RequestException:
            # A client timeout does not prove GPU work has stopped remotely.
            with self._lock:
                self._uncertain_request = True
            raise
        finally:
            with self._lock:
                self._active_requests -= 1


def parse_transcript(text: str, duration: float | None = None) -> list[dict]:
    """``[start][Sxx]words[end]`` runs as ``{"start", "end", "speaker", "text"}`` lines.

    A run without its end time ends where the next one starts (the last one: at
    ``duration``, else after a short estimate).
    """
    text = str(text or "")
    marks = list(SEGMENT_START.finditer(text))
    lines = []
    for index, mark in enumerate(marks):
        following = marks[index + 1] if index + 1 < len(marks) else None
        chunk = text[mark.end():following.start() if following else len(text)].strip()
        start = float(mark["start"])
        ended = TRAILING_END.search(chunk)
        words = " ".join(TIMESTAMP.sub(" ", chunk[:ended.start()] if ended else chunk).split())
        if not words:
            continue
        if ended:
            end = float(ended["end"])
        elif following:
            end = float(following["start"])
        else:
            end = duration if duration and duration > start else start + max(0.6, 0.35 * len(words.split()))
        if duration and duration > start:
            end = min(end, duration)
        lines.append({"start": round(start, 3), "end": round(max(end, start + 0.05), 3),
                      "speaker": mark["speaker"].upper(), "text": words})
    return lines


def reply_lines(reply: dict, duration: float | None = None) -> list[dict]:
    """Speaker lines from a verbose_json reply, whose segment texts start with ``[Sxx]``."""
    lines = []
    for segment in reply.get("segments") or []:
        found = SPEAKER_PREFIX.match(str(segment.get("text") or ""))
        words = " ".join(TIMESTAMP.sub(" ", str(segment.get("text") or "")[found.end() if found else 0:]).split())
        if words and segment.get("start") is not None and segment.get("end") is not None:
            lines.append({"start": float(segment["start"]), "end": float(segment["end"]),
                          "speaker": found["speaker"].upper() if found else "S01", "text": words})
    return lines or parse_transcript(reply.get("text", ""), duration)


def model_dir(root: Path, model: MossModel = MODELS[DEFAULT_MODEL]) -> Path:
    return root / f"{model.repo.replace('/', '--')}--{model.revision[:12]}"


def model_root(runtime) -> Path:
    return Path(os.getenv("H3_MOSS_SGLANG_MODELS") or runtime.comfy_dir / "models" / "dubbing" / "moss")


def ensure_model(target: Path, *, model: MossModel = MODELS[DEFAULT_MODEL], token=None, log=print) -> Path:
    """Download the selected pinned checkpoint for either backend."""
    marker = target / ".h3-complete"
    if marker.is_file():
        return target
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import snapshot_download

    from h3_models import cleanup_local_dir_hf_cache

    log(f"[MOSS] Downloading {model.identity} (~{DOWNLOAD_GB:.0f} GB, first use only).")
    try:
        snapshot_download(model.repo, revision=model.revision, local_dir=target, token=token)
    finally:
        cleanup_local_dir_hf_cache(target, prune_sibling_prefix=f"{model.repo.replace('/', '--')}--")
    marker.write_text(model.revision, encoding="utf-8")
    persist_caches()
    return target


_SERVER: MossServer | None = None
_SERVER_LOCK = threading.Lock()


def shared_server(settings: MossSettings) -> MossServer:
    """The app's MOSS server while its configuration stays unchanged."""
    global _SERVER
    from h3_app.jobs import JOBS

    JOBS.add_gpu_claim_hook(release_for_job)
    with _SERVER_LOCK:
        if _SERVER is None or _SERVER.settings != settings:
            if _SERVER is not None:
                _SERVER.stop()
            _SERVER = MossServer(settings)
        return _SERVER


def release_for_job(family: str) -> None:
    """Analysis keeps MOSS; every other job sleeps it, and an unload stops it."""
    if family == "unload":
        stop_all()
    elif family != FAMILY:
        release_all()


def release_all() -> None:
    """Sleep idle MOSS servers (or stop them where sleep is unavailable or a request is still out)."""
    from . import moss_native_server

    moss_native_server.release_native()
    with _SERVER_LOCK:
        server = _SERVER
    if server is not None and server.running():
        try:
            server.release()
        except H3Error:  # an interrupted analysis still waits on its reply; the new job gets the GPU
            server.stop()


def stop_all() -> None:
    from . import moss_native_server

    moss_native_server.stop_native()
    with _SERVER_LOCK:
        server = _SERVER
    if server is not None:
        server.stop()


def _make_room(settings, *, duration: float = 0.0) -> None:
    """Room for MOSS beside a loaded Drama 3: the idle dubbing tools go first, then Drama 3 sleeps."""
    from h3_app.drama3.serving import server as drama3_server

    from . import tools

    def short() -> bool:
        memory = gpu_memory()
        if memory is None:
            return False
        try:
            needed = settings.footprint_mib(memory[1], duration_s=duration)
        except TypeError:
            needed = settings.footprint_mib(memory[1])
        return memory[0] < needed

    if short() and tools.stop() and not short():
        return
    if short():
        drama3_server.release_all()


def sglang_supported() -> bool:
    """Whether MOSS can use SGLang-Omni (Linux only)."""
    return sys.platform.startswith("linux")


def supported() -> bool:
    """Whether managed persistent MOSS serving (`moss-serve` / SGLang-Omni) is enabled by default."""
    return sys.platform.startswith("linux") or bool(os.getenv("H3_MOSS_NATIVE_URL", "").strip())


def backends() -> tuple[str, ...]:
    if not supported():
        return (BACKEND_PYTHON,)
    if sglang_supported():
        return (BACKEND_MOSS_SERVE, BACKEND_SGLANG, BACKEND_PYTHON)
    return (BACKEND_MOSS_SERVE, BACKEND_PYTHON)


def resolve_backend(backend: str = "") -> str:
    available = backends()
    selected = backend or available[0]
    if selected not in ALL_BACKENDS:
        raise H3Error(f"Unknown MOSS backend: {selected}.")
    if selected == BACKEND_SGLANG and (not supported() or not sglang_supported()):
        raise H3Error("MOSS with SGLang-Omni requires Linux. Choose Native moss-serve or the Python backend here.")
    if selected == BACKEND_MOSS_SERVE and selected not in available and os.name != "nt":
        raise H3Error("Native moss-serve is unavailable on this host. Choose the Python backend here.")
    return selected


def transcribe(runtime, audio: Path, *, duration: float, free_gpu: Callable[[], None], hf_token=None,
               report: Callable[[str], None] = lambda _message: None, backend: str = "", model: str = "") -> list[dict]:
    """Return timed speaker lines from the selected backend."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    selected = resolve_backend(backend)
    checkpoint = resolve_model(model)
    if duration > MAX_SECONDS:
        raise H3Error(f"MOSS transcribes up to {MAX_SECONDS // 60} minutes at once; this source runs "
                      f"{duration / 60:.0f}. Use Qwen3-ASR or Gemini, or trim the source.")
    if selected == BACKEND_PYTHON:
        from . import moss_python

        raw = moss_python.transcribe(runtime, audio, duration=duration, free_gpu=free_gpu,
                                     hf_token=hf_token, report=report, model=checkpoint)
        return parse_transcript(raw, duration)

    if selected == BACKEND_MOSS_SERVE:
        from . import moss_native_server

        native_settings = moss_native_server.MossNativeSettings.from_environment(runtime, checkpoint)
        if not native_settings.endpoint_url:
            report(f"Preparing MOSS model · {checkpoint.label} (downloads on first use)")
            ensure_model(native_settings.model_dir, model=checkpoint, token=hf_token)
        native_srv = moss_native_server.shared_native_server(native_settings)
        _make_room(native_settings, duration=duration)
        native_srv.ensure_ready(free_gpu, report)
        report("Finding speakers and transcribing with MOSS (moss-serve)")
        try:
            return reply_lines(native_srv.transcribe(audio), duration)
        finally:
            try:
                native_srv.release()
            except H3Error as exc:  # concurrent request still running; last finisher or next job hook sleeps it
                native_srv.log_line(f"MOSS (moss-serve) stays awake: {exc}")

    settings = MossSettings.from_environment(runtime, checkpoint)
    report("Preparing the SGLang-Omni environment (first use installs it)")
    environment.prepare(settings.venv)
    report(f"Preparing MOSS model · {checkpoint.label} (downloads on first use)")
    ensure_model(settings.model_dir, model=checkpoint, token=hf_token)
    server = shared_server(settings)
    _make_room(settings, duration=duration)
    server.ensure_ready(free_gpu, report)
    report("Finding speakers and transcribing with MOSS")
    try:
        return reply_lines(server.transcribe(audio), duration)
    finally:
        try:
            server.release()
        except H3Error as exc:  # still busy elsewhere; the next job's hook sleeps it
            server.log_line(f"MOSS stays awake: {exc}")


def transcribe_batch(
    runtime,
    audios: list[tuple[Path, float]],
    *,
    free_gpu: Callable[[], None],
    hf_token=None,
    report: Callable[[str], None] = lambda _message: None,
    model: str = "",
) -> list[list[dict]]:
    """Transcribe multiple `(audio_path, duration_s)` recordings concurrently on Native `moss-serve`."""
    if not audios:
        return []
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    for _path, dur in audios:
        if dur > MAX_SECONDS:
            raise H3Error(f"MOSS transcribes up to {MAX_SECONDS // 60} minutes at once; this source runs {dur / 60:.0f}.")
    from . import moss_native_server

    checkpoint = resolve_model(model)
    native_settings = moss_native_server.MossNativeSettings.from_environment(runtime, checkpoint)
    if not native_settings.endpoint_url:
        report(f"Preparing MOSS model · {checkpoint.label} (downloads on first use)")
        ensure_model(native_settings.model_dir, model=checkpoint, token=hf_token)
    native_srv = moss_native_server.shared_native_server(native_settings)
    max_dur = max(dur for _p, dur in audios)
    _make_room(native_settings, duration=max_dur)
    native_srv.ensure_ready(free_gpu, report)
    report(f"Finding speakers and transcribing {len(audios)} recordings concurrently with MOSS (moss-serve)")
    try:
        replies = native_srv.transcribe_batch([p for p, _d in audios])
        return [reply_lines(rep, dur) for rep, (_p, dur) in zip(replies, audios)]
    finally:
        try:
            native_srv.release()
        except H3Error as exc:
            native_srv.log_line(f"MOSS (moss-serve) stays awake: {exc}")
