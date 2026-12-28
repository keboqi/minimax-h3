"""Nemotron 3.5 Transcribe 30B-A4B NVFP4 client backed by unified `h3-serve`.

Runs `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` natively inside unified single-process
`h3-serve` (`NemotronTranscribeRunner` — Mamba-2 SSD + ModelOpt NVFP4 MoE + Paged GQA Attention)
with zero `vllm` / `nemo_speechlm` / `flashinfer` venv dependency and `<0.5s` pinned-RAM
`/sleep` & `/wake_up` between dubbing analyses.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable

from h3_app.drama3.serving.server import gpu_memory, persist_caches
from h3_app.errors import H3Error
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only

from . import segments as segment_tools

MODEL_REPO = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
DOWNLOAD_GB = 20
MAX_SECONDS = 60 * 60
FAMILY = "dubbing_analyze"
# The model card's prompt; it tags up to four speakers.
PROMPT = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal "
    "fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> "
    "<spk:3> on the transcription."
)
MAX_TOKENS = 16384
# 16 kHz mono WAV for Nemotron's 128-bin mel perception frontend.
UPLOAD_RATE = 16000
# Line splitting: a pause this long, or a sentence end once a line is this long, starts a new line,
# and no line runs longer than the last.
LINE_PAUSE = 1.0
SENTENCE_MIN = 2.0
LINE_MAX = 12.0
# Words of one speaker closer than this form one stretch of speaker activity.
ACTIVITY_GAP = 0.3
# Words may end this far past the audio (rounding at the last frame); further is a bad reply.
END_SLACK = 0.5
UNKNOWN_SPEAKER = "?"
SENTENCE_END = re.compile(r"[.?!。？！…]['\"”’)]*$")
SPEAKER_TAG = re.compile(r"(\d+)")
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")
CJK_PUNCT = "，。？！；：、（）【】《》“”‘’"
LOAD_HEADROOM_MIB = 24.0 * 1024.0

_STATE_LOCK = threading.Lock()
_LAST_RUNTIME: Any = None
_LOADED = False


@dataclass(frozen=True)
class NemotronSettings:
    data_dir: Path
    model_root: Path
    memory_gib: float = 24.0
    request_timeout: float = 3600.0
    sleep_mode: str = "auto"  # h3-serve pinned-RAM /sleep between analyses; "off" unloads instead

    def __post_init__(self) -> None:
        if self.sleep_mode not in {"auto", "off"}:
            raise ValueError("H3_NEMOTRON_SLEEP must be auto or off")

    @classmethod
    def from_environment(cls, runtime) -> "NemotronSettings":
        env = os.environ
        return cls(
            data_dir=Path(env.get("H3_NEMOTRON_DATA") or runtime.comfy_dir.parent / "nemotron-serving"),
            model_root=Path(env.get("H3_NEMOTRON_MODELS") or runtime.comfy_dir / "models" / "dubbing" / "nemotron"),
            memory_gib=float(env.get("H3_NEMOTRON_MEMORY_GIB", "24")),
            request_timeout=float(env.get("H3_NEMOTRON_REQUEST_TIMEOUT", "3600")),
            sleep_mode=env.get("H3_NEMOTRON_SLEEP", "auto").strip().lower(),
        )

    def footprint_mib(self, _total_mib: float = 0.0) -> float:
        return max(LOAD_HEADROOM_MIB, float(self.memory_gib) * 1024.0)

    @property
    def model_dir(self) -> Path:
        return self.model_root / MODEL_REPO.replace("/", "--")

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir


# ---------------------------------------------------------------------------
# Model & availability
# ---------------------------------------------------------------------------


def ensure_model(settings: NemotronSettings, *, token=None, log=print) -> Path:
    """Download the Nemotron 3.5 Transcribe checkpoint once."""
    target = settings.model_dir
    marker = target / ".h3-complete"
    if marker.is_file():
        return target
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import snapshot_download

    log(f"[nemotron-serving] Downloading {MODEL_REPO} (~{DOWNLOAD_GB} GB, first use only).")
    snapshot_download(MODEL_REPO, local_dir=target, token=token)
    marker.write_text(MODEL_REPO, encoding="utf-8")
    persist_caches()
    return target


def supported() -> bool:
    """Whether Nemotron 3.5 Transcribe (`h3-serve`) is available on this host."""
    return (not is_cpu_only()) or bool(os.getenv("H3_SERVE_URL", "").strip())


def require_supported() -> None:
    if not supported():
        raise H3Error(CPU_ONLY_MESSAGE)


# ---------------------------------------------------------------------------
# Lifecycle (unified h3-serve)
# ---------------------------------------------------------------------------


def release_for_job(family: str) -> None:
    """Analysis keeps Nemotron; every other job sleeps it, and an unload stops it."""
    if family == "unload":
        stop_all()
    elif family != FAMILY:
        release_all()


def release_all() -> None:
    """Sleep the Nemotron 3.5 Transcribe runner in unified `h3-serve` (pinned-RAM offload)."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        rt = _LAST_RUNTIME
        loaded = _LOADED
    if rt is None or not loaded:
        return
    try:
        mgr = shared_h3_serve(rt)
        if mgr.running():
            mgr.sleep_model(MODEL_REPO)
    except Exception:
        pass


def stop_all() -> None:
    """Unload the Nemotron 3.5 Transcribe runner from unified `h3-serve`."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        rt = _LAST_RUNTIME
        loaded = _LOADED
        _set_loaded(False)
    if rt is None or not loaded:
        return
    try:
        mgr = shared_h3_serve(rt)
        if mgr.running():
            mgr.unload_model(MODEL_REPO)
    except Exception:
        pass


def _set_loaded(value: bool) -> None:
    global _LOADED
    _LOADED = value


def _make_room(settings: NemotronSettings) -> None:
    """Free VRAM from idle dubbing tools, Drama 3, and MOSS when short before loading Nemotron."""
    from h3_app.drama3.serving import server as drama3_server

    from . import moss, tools

    def short() -> bool:
        memory = gpu_memory()
        return memory is not None and memory[0] < settings.footprint_mib(memory[1])

    if short() and tools.stop() and not short():
        return
    if short():
        drama3_server.release_all()
        moss.release_all()


# ---------------------------------------------------------------------------
# Reply parsing
# ---------------------------------------------------------------------------


def speaker_of(tag) -> str | None:
    """``"<spk:0>"``, ``"spk:1"`` or ``2`` → ``speaker1``…; None when the word has no tag."""
    if tag is None or isinstance(tag, bool):
        return None
    if isinstance(tag, (int, float)):
        return segment_tools.speaker_id(int(tag) + 1)
    found = SPEAKER_TAG.search(str(tag))
    return segment_tools.speaker_id(int(found.group(1)) + 1) if found else None


def join_words(words: list[str]) -> str:
    """Words as text: spaced, except between CJK characters, after CJK punctuation before CJK, and before closing punctuation."""
    text = ""
    for word in words:
        if not word:
            continue
        if (
            text
            and not ((CJK.search(text[-1]) or text[-1] in CJK_PUNCT) and CJK.search(word[0]))
            and word[0] not in ",.?!;:%)]}，。？！；：、"
        ):
            text += " "
        text += word
    return text


def _number(value) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not finite")
    return number


def reply_words(reply: dict, duration: float) -> list[dict]:
    """Validated ``{"text", "start", "end", "speaker"}`` words in transcript order.

    A word without a tag belongs to the speaker before it (the first ones: to the first tag).
    Anything unusable raises: a failed or truncated reply is retried, never patched up.
    """
    choice = (reply.get("choices") or [{}])[0]
    if choice.get("finish_reason") == "length":
        raise H3Error(
            "Nemotron's transcript was cut off before the end of the recording. Trim the source "
            "or analyze it in parts."
        )
    stamps = reply.get("ctc_timestamps")
    if not isinstance(stamps, dict):
        raise H3Error(
            "Nemotron returned no word timings; check that h3-serve is running the Nemotron "
            "Transcribe runner, then analyze again."
        )
    if stamps.get("error"):
        raise H3Error(f"Nemotron could not time the words: {str(stamps['error'])[:300]}. Analyze again.")
    words = []
    for raw in stamps.get("words") or []:
        try:
            text = str(raw.get("word") or "").strip()
            start, end = _number(raw["start"]), _number(raw["end"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise H3Error(f"Nemotron returned an unreadable word timing: {str(raw)[:120]}.") from exc
        if not text:
            continue
        if start < 0 or end < start or (duration and end > duration + END_SLACK):
            raise H3Error(
                f"Nemotron timed {text!r} at {start:.2f}–{end:.2f}s, outside the "
                f"{duration:.1f}s recording. Analyze again."
            )
        words.append(
            {
                "text": text,
                "start": round(start, 3),
                "end": round(min(end, duration) if duration else end, 3),
                "speaker": speaker_of(raw.get("speaker")),
            }
        )
    if not words:
        raise H3Error("No speech was found in this source.")
    first = next((word["speaker"] for word in words if word["speaker"]), segment_tools.DEFAULT_SPEAKER)
    for word in words:
        word["speaker"] = word["speaker"] or first
        first = word["speaker"]
    return words


def word_lines(words: list[dict]) -> list[dict]:
    """Readable lines, each one speaker's consecutive words; simultaneous speakers stay separate lines."""
    lines, current = [], []

    def close():
        if current:
            lines.append(
                {
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "speaker": current[0]["speaker"],
                    "source": join_words([word["text"] for word in current]),
                }
            )
            current.clear()

    for word in words:
        if current:
            last, length = current[-1], word["end"] - current[0]["start"]
            if (
                word["speaker"] != last["speaker"]
                or word["start"] - last["end"] > LINE_PAUSE
                or length > LINE_MAX
                or (SENTENCE_END.search(last["text"]) and last["end"] - current[0]["start"] >= SENTENCE_MIN)
            ):
                close()
        current.append(word)
    close()
    return segment_tools.normalize(lines)


def _intervals(spans: list[tuple[float, float]], gap: float = ACTIVITY_GAP) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [[round(start, 3), round(end, 3)] for start, end in merged]


def reply_activity(reply: dict, words: list[dict]) -> dict[str, list[list[float]]]:
    """When each speaker talks: their words, plus the model's diarization where it names them.

    Diarization speech no transcript tag maps to is filed under UNKNOWN_SPEAKER, which counts
    as someone else for everyone, so it never makes a reference clip look clean.
    """
    spans: dict[str, list[tuple[float, float]]] = {}
    for word in words:
        spans.setdefault(word["speaker"], []).append((word["start"], word["end"]))
    stamps = reply.get("ctc_timestamps") or {}
    mapping = stamps.get("speaker_tag_to_diarization_speaker")
    by_label = {str(label): speaker_of(tag) for tag, label in mapping.items()} if isinstance(mapping, dict) else {}
    for entry in stamps.get("diarization") or []:
        try:
            if isinstance(entry, dict):
                start, end = _number(entry["start"]), _number(entry["end"])
                label = entry.get("speaker", entry.get("label"))
            else:
                start, end, label = _number(entry[0]), _number(entry[1]), entry[2]
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if end > start >= 0:
            spans.setdefault(by_label.get(str(label)) or UNKNOWN_SPEAKER, []).append((start, end))
    return {speaker: _intervals(found) for speaker, found in spans.items()}


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def transcribe(
    runtime,
    audio: Path,
    *,
    duration: float,
    free_gpu: Callable[[], None],
    hf_token=None,
    report: Callable[[str], None] = lambda _message: None,
) -> dict:
    """``{"segments", "words", "activity"}`` for ``audio`` (16 kHz mono) via unified `h3-serve`."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import register_local_gpu_worker
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    require_supported()
    if duration > MAX_SECONDS:
        raise H3Error(
            f"Nemotron transcribes up to {MAX_SECONDS // 60} minutes at once; this source runs "
            f"{duration / 60:.0f}. Use MOSS or Gemini, or trim the source."
        )
    settings = NemotronSettings.from_environment(runtime)
    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        report("Downloading Nemotron 3.5 Transcribe (first use only)")
        model_dir = ensure_model(settings, token=hf_token)
        register_local_gpu_worker(FAMILY, stop_all)
        JOBS.add_gpu_claim_hook(release_for_job)
        _make_room(settings)
    else:
        model_dir = Path(MODEL_REPO)

    mgr.ensure_model_ready(
        model_id=MODEL_REPO,
        kind="nemotron_transcribe",
        model_path=model_dir,
        estimated_footprint_mib=settings.footprint_mib(),
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _set_loaded(True)

    encoded = base64.b64encode(Path(audio).read_bytes()).decode("ascii")
    report("Finding speakers, words and overlaps with Nemotron (h3-serve)")
    try:
        resp = mgr.post_json(
            "/v1/audio/transcriptions",
            {
                "model": MODEL_REPO,
                "audio": encoded,
                "prompt": PROMPT,
                "max_new_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "response_format": "verbose_json",
            },
            timeout=settings.request_timeout,
        )
        if int(resp.status_code) >= 400:
            raise H3Error(f"Nemotron (h3-serve) transcription failed (HTTP {resp.status_code}): {resp.text[:500]}")
        reply = resp.json()
    finally:
        if settings.sleep_mode == "auto":
            release_all()
        else:
            stop_all()

    words = reply_words(reply, duration)
    return {"segments": word_lines(words), "words": words, "activity": reply_activity(reply, words)}
