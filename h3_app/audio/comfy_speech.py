"""Run a single cancellable ComfyUI speech graph and consume its temporary WAV or FLAC."""

from pathlib import Path
import uuid

import numpy as np
import requests

from h3_app.audio import pcm
from h3_app.comfy import ComfyClient
from h3_app.drama3.serving.server import NO_AUDIO_FRAMES, SpeechRequestError
from h3_app.errors import H3Error
from h3_app.execution import ExecutionRunner
from h3_app.jobs import CURRENT_JOB, JOBS
from h3_app.media import walk_saved_refs


def input_name(reference: Path | str | None, input_dir: Path, stage_reference) -> str | None:
    if reference is None:
        return None
    path = Path(reference)
    input_root = Path(input_dir).resolve()
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if not resolved.is_relative_to(input_root):
        resolved = stage_reference(path).resolve()
    return resolved.relative_to(input_root).as_posix()


def _saved_audio(runtime, history: dict, save_node: str) -> Path | None:
    outputs = history.get("outputs", {}) or {}
    scoped = outputs.get(save_node)
    refs = list(walk_saved_refs(scoped)) or list(walk_saved_refs(outputs))
    if not refs:
        return None
    ref = refs[0]
    base = (
        (Path(runtime.comfy_dir) / "temp").resolve()
        if ref["type"] == "temp"
        else Path(runtime.output_dir).resolve()
    )
    candidate = (base / ref["subfolder"] / ref["filename"]).resolve()
    if not candidate.is_relative_to(base):
        raise H3Error("ComfyUI returned an audio path outside its output directory.")
    return candidate


def render(runtime, graph, save_node, *, engine, http_label, rate, allow_empty=False) -> bytes:
    client = ComfyClient(runtime.comfy_url, timeout=runtime.request_timeout)
    runner = ExecutionRunner(runtime, client, JOBS)
    saved_path: Path | None = None
    active_prompt: str | None = None
    job = CURRENT_JOB.get()
    try:
        if job is not None:
            job.check()
        # Each chunk is interruptible, but only the parent job owns the replay ledger.
        prompt_id = runner.submit(graph, str(uuid.uuid4()), job=None)
        active_prompt = str(prompt_id)
        if job is not None:
            job.prompt_id = active_prompt
        submission = getattr(prompt_id, "submission", None)
        if submission is None:
            raise H3Error("ComfyUI submission did not provide progress tracking.")
        if job is not None:
            submission.check_cancelled = job.check
        for _update in submission.progress():
            pass
        history = submission.history()
        saved_path = _saved_audio(runtime, history, save_node)
        if saved_path is None or not saved_path.is_file():
            if allow_empty:
                return b""
            raise SpeechRequestError(f"{engine} did not write an output file.", 500, no_audio=True)
        samples = pcm.load_audio_file(saved_path, rate, stereo=False)
        if samples.size == 0 or (samples.size <= 2048 and float(np.max(np.abs(samples))) == 0.0):
            if allow_empty:
                return b""
            raise SpeechRequestError(f"{engine} generated no audio frames.", 500, no_audio=True)
        return pcm.encode_wav(samples, rate)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 500
        body = exc.response.text[:500] if exc.response is not None else str(exc)
        raise SpeechRequestError(
            f"{http_label} speech request failed (HTTP {status}): {body}",
            status,
            no_audio=NO_AUDIO_FRAMES in body,
        ) from exc
    finally:
        if job is not None and active_prompt is not None and job.prompt_id == active_prompt:
            job.prompt_id = None
        if saved_path is not None:
            saved_path.unlink(missing_ok=True)
