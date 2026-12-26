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
ENGINE_ZONOS3 = "ZONOS3-Small"
VOICE_DESIGN_ENGINES = (ENGINE_QWEN, ENGINE_DRAMA3, ENGINE_ZONOS3)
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


def generate_drama3_reference(description, text, request, runtime, services, *, free_gpu, hf_token=None,
                              isolate_voice: bool | None = None):
    """Yield status updates, then a final update whose output is the clip path.

    ``request`` is the tab's ``Drama3Request`` (sampling and frame cap); its text and
    voices are ignored. Raises ``H3Error`` on failure.
    """
    from h3_app.audio import voice_design as audio_vd
    from h3_app.drama3.serving.generate import design_voice_served

    script = design_script(description, text)
    transcript = " ".join(str(text).split())
    target = runtime.output_dir / "drama3_voices" / f"Drama3VoiceDesign_{uuid.uuid4().hex}.wav"
    services.models.unload_prompt_rewriter()
    yield from design_voice_served(script, target, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
                                   sampling=_sampling(request), max_frames=int(request.max_frames))
    target = audio_vd.condition_designed_voice_file(target)
    if audio_vd.should_isolate_designed_voice(isolate_voice):
        yield GenerationUpdate(None, "Cleaning designed voice with Inworld Voice Isolator v1.5…")
        remapped = audio_vd.isolate_designed_voice_files([target], runtime, free_gpu=free_gpu, hf_token=hf_token)
        target = remapped.get(target, target)
    yield GenerationUpdate(str(target), transcript)


@dataclass(frozen=True)
class DesignResult:
    key: object
    audio: str | None
    transcript: str
    error: str = ""
    quality_score: float | None = None


def generate_drama3_references(briefs, request, runtime, services, *, free_gpu, hf_token=None,
                               isolate_voice: bool | None = None):
    """Design ``{key: (description, preview)}``; yield status updates and one ``DesignResult`` each.

    SGLang-Omni sends the takes concurrently, up to ``request.parallel``. Failures stay per voice.
    """
    from h3_app.audio import voice_design as audio_vd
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
    run_isolate = audio_vd.should_isolate_designed_voice(isolate_voice)
    ready_results: list[tuple[object, Path, str]] = []
    for update in design_voices_served(takes, runtime=runtime, free_gpu=free_gpu, hf_token=hf_token,
                                       sampling=_sampling(request), max_frames=int(request.max_frames),
                                       parallel=int(request.parallel)):
        if isinstance(update, DesignedVoice):
            transcript = scripts[update.key][1]
            if update.error is not None:
                yield DesignResult(update.key, None, transcript, str(update.error))
            else:
                conditioned_path = audio_vd.condition_designed_voice_file(takes[update.key][1])
                if run_isolate:
                    ready_results.append((update.key, conditioned_path, transcript))
                else:
                    yield DesignResult(update.key, str(conditioned_path), transcript)
        else:
            yield update
    if run_isolate and ready_results:
        yield GenerationUpdate(None, f"Cleaning {len(ready_results)} designed voice(s) with Inworld Voice Isolator v1.5…")
        remapped = audio_vd.isolate_designed_voice_files(
            [p for _, p, _ in ready_results], runtime, free_gpu=free_gpu, hf_token=hf_token
        )
        for k, p, tr in ready_results:
            yield DesignResult(k, str(remapped.get(p, p)), tr)


def _zonos3_design_temperature(temperature: float) -> float:
    """Map Calm (0.7) / Natural (1.0) / Expressive (2.0) into ZONOS3-Small's clean range."""
    from h3_app.audio.serving import zonos3_preset_temperature

    return zonos3_preset_temperature(temperature, cloned=False)


def generate_zonos3_references(
    briefs,
    runtime,
    services=None,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    guidance_scale: float = 1.0,
    parallel: int = 1,
    languages: dict | str | None = None,
    candidates_per_voice: int = 1,
    isolate_voice: bool | None = None,
    free_gpu,
    hf_token=None,
):
    """Design ``{key: (description, preview)}`` with ZONOS3-Small; yield status updates and one ``DesignResult`` each.

    Prepares the configured ZONOS3-Small backend once, then synthesizes takes concurrently up to
    ``parallel``. When ``candidates_per_voice > 1``, generates multiple seeded variations per
    speaker in parallel and picks the cleanest, highest-fidelity studio take (`Best of N` via
    Zyphra Studio's `Heard as` ASR check + Studio SNR + optional Gemini Decision). Failures stay
    per voice.
    """
    from pathlib import Path
    import secrets
    from h3_app.audio import pcm as audio_pcm
    from h3_app.audio import voice_design as audio_vd
    from h3_app.audio.serving import (
        format_zonos3_voice_design_instructions,
        normalize_zonos3_language,
        zonos3_sampling_params,
    )
    from h3_app.audio.tts import Zonos3LineSpeaker
    from h3_app.audio.zonos3_script import adapt_drama3_text_for_zonos3, strip_speech_tags

    n_cand = max(1, min(4, int(candidates_per_voice or 1)))
    validated: dict[object, tuple[str, str, str, str, str]] = {}
    for key, (description, text) in briefs.items():
        try:
            raw_lang = (
                languages.get(key, "Auto")
                if isinstance(languages, dict)
                else (str(languages) if languages else "Auto")
            )
            desc, preview, _lang = validate_inputs(description, text, "Auto")
            adapted_preview = adapt_drama3_text_for_zonos3(" ".join(preview.split()))
            clean_preview = strip_speech_tags(adapted_preview) or adapted_preview
            if not clean_preview:
                raise H3Error("Add preview speech text for ZONOS3-Small voice design.")
            formatted_desc = format_zonos3_voice_design_instructions(
                desc,
                preview_text=clean_preview,
                language=str(raw_lang or ""),
            )
            validated[key] = (raw_lang, desc, formatted_desc, adapted_preview, clean_preview)
        except H3Error as exc:
            yield DesignResult(key, None, "", str(exc))
    if not validated:
        return

    if services is not None and getattr(services, "models", None) is not None:
        services.models.unload_prompt_rewriter()

    speaker = Zonos3LineSpeaker(runtime)
    yield from speaker.ready(free_gpu, hf_token=hf_token)

    folder = Path(runtime.output_dir) / "drama3_voices"
    folder.mkdir(parents=True, exist_ok=True)
    shared_lang = ""
    distinct_langs = {
        normalize_zonos3_language(v[0])
        for v in validated.values()
        if normalize_zonos3_language(v[0])
    }
    if len(distinct_langs) == 1:
        shared_lang = next(iter(distinct_langs))

    sampling = zonos3_sampling_params(
        uses_vllm_omni=bool(getattr(speaker.server, "uses_vllm_omni", False)),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        cloned=False,
        map_preset=True,
        language=shared_lang,
        instruction_cfg=max(1.0, min(5.0, float(guidance_scale))),
    )

    total = len(validated)
    done = 0
    run_isolate = audio_vd.should_isolate_designed_voice(isolate_voice)
    pending_isolation: list[tuple[object, Path, str]] = []
    if n_cand == 1:
        lines = [(key, v[3], None, "") for key, v in validated.items()]
        line_instructions = {key: v[2] for key, v in validated.items()}
        yield GenerationUpdate(None, f"Designing {total} voice(s) on {speaker.label}…")
        for batch in speaker.speak(
            lines,
            sampling=sampling,
            parallel=max(1, int(parallel or 1)),
            thread_prefix="zonos3-voice",
            voice_design=True,
            keep_going=True,
            line_instructions=line_instructions,
        ):
            for spoken in batch:
                done += 1
                transcript = validated[spoken.key][4]
                if spoken.samples.size > 0 and not spoken.problem:
                    conditioned = audio_vd.condition_designed_voice_samples(spoken.samples, spoken.rate)
                    target = folder / f"Zonos3VoiceDesign_{uuid.uuid4().hex}.wav"
                    audio_pcm.write_wav(conditioned, spoken.rate, target)
                    if run_isolate:
                        pending_isolation.append((spoken.key, target, transcript))
                    else:
                        yield DesignResult(spoken.key, str(target), transcript)
                else:
                    yield DesignResult(spoken.key, None, transcript, spoken.problem or "No audio generated.")
            if batch:
                yield GenerationUpdate(None, f"Designed {done}/{total} voice(s) on {speaker.label}.")
        if run_isolate and pending_isolation:
            yield GenerationUpdate(
                None, f"Cleaning {len(pending_isolation)} designed voice(s) with Inworld Voice Isolator v1.5…"
            )
            remapped = audio_vd.isolate_designed_voice_files(
                [p for _, p, _ in pending_isolation], runtime, free_gpu=free_gpu, hf_token=hf_token
            )
            for k, p, tr in pending_isolation:
                yield DesignResult(k, str(remapped.get(p, p)), tr)
        return

    # Multi-candidate Best-of-N audition per speaker (parallel seeded variations + Heard-as ASR check)
    cand_lines: list[tuple[tuple[object, int], str, None, str]] = []
    cand_instructions: dict[tuple[object, int], str] = {}
    cand_seeds: dict[tuple[object, int], int] = {}
    for key, (_raw_lang, _raw_desc, formatted_desc, adapted, _clean) in validated.items():
        for c_idx in range(n_cand):
            ck = (key, c_idx)
            cand_lines.append((ck, adapted, None, ""))
            cand_instructions[ck] = formatted_desc
            cand_seeds[ck] = secrets.randbelow(2**31 - 10) + 1

    collected: dict[object, list[tuple[int, object]]] = {key: [] for key in validated}
    eff_parallel = max(n_cand, int(parallel or 1))
    yield GenerationUpdate(
        None, f"Auditioning {total} voice(s) ({n_cand} variations each) on {speaker.label}…"
    )
    for batch in speaker.speak(
        cand_lines,
        sampling=sampling,
        parallel=eff_parallel,
        thread_prefix="zonos3-voice",
        voice_design=True,
        keep_going=True,
        line_instructions=cand_instructions,
        line_seeds=cand_seeds,
    ):
        newly_finished = False
        for spoken in batch:
            v_key, c_idx = spoken.key
            collected[v_key].append((c_idx, spoken))
            if len(collected[v_key]) < n_cand:
                continue
            done += 1
            newly_finished = True
            raw_lang, raw_desc, _fmt_desc, _adapted, transcript = validated[v_key]
            ordered = sorted(collected[v_key], key=lambda item: item[0])
            cands: list[audio_vd.VoiceDesignCandidate] = []
            waves: dict[int, tuple] = {}
            errors: list[str] = []
            for idx_pos, (orig_c_idx, sp) in enumerate(ordered):
                seed_val = cand_seeds[(v_key, orig_c_idx)]
                if sp.samples.size > 0 and not sp.problem:
                    pre_norm = audio_vd.trim_designed_voice_samples(sp.samples, sp.rate)
                    conditioned = audio_vd.condition_designed_voice_samples(pre_norm, sp.rate)
                    target = folder / f"Zonos3VoiceDesign_{uuid.uuid4().hex}.wav"
                    audio_pcm.write_wav(conditioned, sp.rate, target)
                    waves[idx_pos] = (pre_norm, sp.rate)
                    cands.append(
                        audio_vd.VoiceDesignCandidate(target, transcript, seed_val, ENGINE_ZONOS3)
                    )
                else:
                    err_msg = sp.problem or "No audio generated."
                    errors.append(err_msg)
                    cands.append(
                        audio_vd.VoiceDesignCandidate(None, transcript, seed_val, ENGINE_ZONOS3, err_msg)
                    )

            scored_cands, best_idx = audio_vd.score_zonos3_voice_candidates(
                cands,
                waves,
                clean_transcript=transcript,
                server=speaker.server,
            )
            valid_scored = [c for c in scored_cands if c.audio_path is not None]
            if not valid_scored:
                yield DesignResult(v_key, None, transcript, errors[0] if errors else "No audio generated.")
                continue

            winner = (
                scored_cands[best_idx]
                if best_idx is not None and scored_cands[best_idx].audio_path is not None
                else valid_scored[0]
            )
            if len(valid_scored) > 1:
                # Re-order so the local Heard-as / Studio-SNR winner is first (fallback when Gemini Decision is off)
                ordered_valid = [winner, *(c for c in valid_scored if c is not winner)]
                chosen, _verdict = pick_best_design_result(
                    [
                        DesignResult(v_key, str(c.audio_path), c.transcript, quality_score=c.quality_score)
                        for c in ordered_valid
                    ],
                    description=raw_desc,
                    preview_text=transcript,
                    language=str(raw_lang or ""),
                )
                winner_path = Path(chosen.audio)
            else:
                winner_path = Path(winner.audio_path)

            for c in scored_cands:
                if c.audio_path is not None and Path(c.audio_path) != winner_path:
                    Path(c.audio_path).unlink(missing_ok=True)

            if run_isolate:
                pending_isolation.append((v_key, winner_path, transcript))
            else:
                yield DesignResult(v_key, str(winner_path), transcript)
        if newly_finished:
            yield GenerationUpdate(None, f"Designed {done}/{total} voice(s) on {speaker.label}.")
    if run_isolate and pending_isolation:
        yield GenerationUpdate(
            None, f"Cleaning {len(pending_isolation)} designed voice(s) with Inworld Voice Isolator v1.5…"
        )
        remapped = audio_vd.isolate_designed_voice_files(
            [p for _, p, _ in pending_isolation], runtime, free_gpu=free_gpu, hf_token=hf_token
        )
        for k, p, tr in pending_isolation:
            yield DesignResult(k, str(remapped.get(p, p)), tr)


def pick_best_design_result(
    results: list[DesignResult],
    *,
    description: str,
    preview_text: str = "",
    language: str = "",
    api_key: str = "",
) -> tuple[DesignResult, dict | None]:
    """Select the strongest Drama 3 / ZONOS3-Small Voice Design candidate using Gemini Decision."""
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
