"""Drama 3 voice design: a description cue casts one invented voice for a reference take.

The take runs on SGLang-Omni with the tab's sampling and no references, so the
model creates the voice from the cue. The preview speech, without the cue, is
the clip's exact transcript.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import uuid

from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.voice_design import validate_inputs

ENGINE_DRAMA3 = "Drama 3"
ENGINE_QWEN = "Qwen3-TTS VoiceDesign"
ENGINE_BREEZE = "Breeze-TTS-2"
VOICE_DESIGN_ENGINES = (ENGINE_DRAMA3, ENGINE_QWEN, ENGINE_BREEZE)
# Drama 3's reliability rules: speech opens the line; the first cue follows the opening phrase.
_OPENING = re.compile(r"[,;:.!?，、；：。！？](?=\s*\S)")


def design_script(description: str, text: str) -> str:
    """``Opening phrase, [description] rest of the preview.`` Drama 3 gets only this text."""
    description, text, _language = validate_inputs(description, text, "Auto")
    description = " ".join(description.split())
    if any(char in description for char in "<>[]|"):
        raise H3Error("The voice description is a Drama 3 cue; remove brackets, angle brackets and pipes.")
    text = " ".join(text.split())
    match = _OPENING.search(text)
    if match:
        cut = match.end()
    else:
        space = text.find(" ")
        # Unspaced scripts (Chinese, Japanese) without punctuation: after the first two characters.
        cut = space if space > 0 else min(2, len(text))
    head, tail = text[:cut].strip(), text[cut:].strip()
    return f"{head} [{description}] {tail}".rstrip()


def _sampling(request) -> dict:
    return {"temperature": float(request.temperature), "top_p": float(request.top_p), "top_k": int(request.top_k)}


def generate_drama3_reference(description, text, request, runtime, services, *, free_gpu, hf_token=None):
    """Yield status updates, then a final update whose output is the clip path.

    ``request`` is the tab's ``Drama3Request`` (sampling and frame cap); its text and
    voices are ignored. Raises ``H3Error`` on failure.
    """
    from h3_app.drama3.serving.generate import design_voice_served

    script = design_script(description, text)
    transcript = " ".join(str(text).split())
    target = runtime.output_dir / "drama3_voices" / f"Drama3VoiceDesign_{uuid.uuid4().hex}.wav"
    services.models.unload_prompt_rewriter()
    yield from design_voice_served(script, target, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
                                   sampling=_sampling(request), max_frames=int(request.max_frames))
    yield GenerationUpdate(str(target), transcript)


@dataclass(frozen=True)
class DesignResult:
    key: object
    audio: str | None
    transcript: str
    error: str = ""


def generate_drama3_references(briefs, request, runtime, services, *, free_gpu, hf_token=None):
    """Design ``{key: (description, preview)}``; yield status updates and one ``DesignResult`` each.

    SGLang-Omni sends the takes concurrently, up to ``request.parallel``. Failures stay per voice.
    """
    from h3_app.drama3.serving.generate import DesignedVoice, design_voices_served

    scripts = {}
    for key, (description, text) in briefs.items():
        try:
            scripts[key] = (design_script(description, text), " ".join(str(text).split()))
        except H3Error as exc:
            yield DesignResult(key, None, "", str(exc))
    if not scripts:
        return
    folder = runtime.output_dir / "drama3_voices"
    takes = {key: (script, folder / f"Drama3VoiceDesign_{uuid.uuid4().hex}.wav")
             for key, (script, _transcript) in scripts.items()}
    services.models.unload_prompt_rewriter()
    for update in design_voices_served(takes, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
                                       sampling=_sampling(request), max_frames=int(request.max_frames),
                                       parallel=int(request.parallel)):
        if isinstance(update, DesignedVoice):
            transcript = scripts[update.key][1]
            yield (DesignResult(update.key, str(takes[update.key][1]), transcript) if update.error is None
                   else DesignResult(update.key, None, transcript, str(update.error)))
        else:
            yield update


def _breeze_design_temperature(temperature: float) -> float:
    """Keep Breeze-TTS-2 voice design inside a clean range even if Drama 3's Expressive 2.0 is set."""
    val = float(temperature)
    if val > 1.5:
        return 0.9
    return max(0.0, val)


def generate_breeze_references(
    briefs,
    runtime,
    services=None,
    *,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 50,
    guidance_scale: float = 3.0,
    parallel: int = 1,
    free_gpu,
    hf_token=None,
):
    """Design ``{key: (description, preview)}`` with Breeze-TTS-2; yield status updates and one ``DesignResult`` each.

    Prepares the configured Breeze-TTS-2 backend once, then synthesizes takes concurrently up to
    ``parallel`` (parallel on vLLM-Omni/SGLang-Omni, sequential on ComfyUI). Failures stay per voice.
    """
    from pathlib import Path
    from h3_app.audio import pcm as audio_pcm
    from h3_app.audio.breeze_tags import strip_breeze_tags
    from h3_app.audio.tts import BreezeLineSpeaker

    validated: dict[object, tuple[str, str]] = {}
    for key, (description, text) in briefs.items():
        try:
            desc, preview, _lang = validate_inputs(description, text, "Auto")
            clean_preview = strip_breeze_tags(" ".join(preview.split()))
            if not clean_preview:
                raise H3Error("Add preview speech text for Breeze-TTS-2 voice design.")
            validated[key] = (" ".join(desc.split()), clean_preview)
        except H3Error as exc:
            yield DesignResult(key, None, "", str(exc))
    if not validated:
        return

    if services is not None and getattr(services, "models", None) is not None:
        services.models.unload_prompt_rewriter()

    speaker = BreezeLineSpeaker(runtime)
    yield from speaker.ready(free_gpu, hf_token=hf_token)

    folder = Path(runtime.output_dir) / "drama3_voices"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [(key, preview, None, "") for key, (_desc, preview) in validated.items()]
    line_instructions = {key: desc for key, (desc, _preview) in validated.items()}
    sampling = {
        "temperature": _breeze_design_temperature(temperature),
        "top_p": max(0.05, min(1.0, float(top_p))),
        "guidance_scale": float(guidance_scale),
    }
    if int(top_k) > 0:
        sampling["top_k"] = int(top_k)
    else:
        sampling["top_k"] = 50

    total = len(validated)
    done = 0
    yield GenerationUpdate(None, f"Designing {total} voice(s) on {speaker.label}…")
    for batch in speaker.speak(
        lines,
        sampling=sampling,
        parallel=max(1, int(parallel or 1)),
        thread_prefix="breeze-voice",
        keep_going=True,
        line_instructions=line_instructions,
    ):
        for spoken in batch:
            done += 1
            transcript = validated[spoken.key][1]
            if spoken.samples.size > 0 and not spoken.problem:
                target = folder / f"BreezeVoiceDesign_{uuid.uuid4().hex}.wav"
                audio_pcm.write_wav(spoken.samples, spoken.rate, target)
                yield DesignResult(spoken.key, str(target), transcript)
            else:
                yield DesignResult(spoken.key, None, transcript, spoken.problem or "No audio generated.")
        if batch:
            yield GenerationUpdate(None, f"Designed {done}/{total} voice(s) on {speaker.label}.")


def pick_best_design_result(
    results: list[DesignResult],
    *,
    description: str,
    preview_text: str = "",
    language: str = "",
    api_key: str = "",
) -> tuple[DesignResult, dict | None]:
    """Select the strongest Drama 3 / Breeze Voice Design candidate using Gemini Decision."""
    from h3_app.audio import decision_qc

    valid = [r for r in results if r.audio]
    if not valid:
        raise H3Error("Voice Design produced no audio candidates.")
    if len(valid) == 1:
        return valid[0], None
    return decision_qc.pick_best_voice_candidate(
        valid,
        description=description,
        preview_text=preview_text,
        language=language,
        api_key=api_key,
    )
