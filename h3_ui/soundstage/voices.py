"""Voice transcription and voice design, one voice or a whole cast."""

from __future__ import annotations

import gradio as gr

from h3_app.drama3 import voice_design
from h3_app.errors import H3Error
from h3_app.generation import requests as generation_requests
from h3_app.jobs import JobCancelled

DRAMA3_VOICE_DESIGN_SETTINGS = ("engine", "temperature", "top_p", "top_k", "max_frames")
# New voices tried for a saved speaker: at most four, offered beside keeping the saved one.
KEEP_SAVED = "Keep saved voice"
MAX_TAKES = 4
BATCH_ENGINES = (voice_design.ENGINE_DRAMA3, voice_design.ENGINE_ZONOS3, "zonos3_small")
VOICE_READY = "Voice generated. Preview speech copied as its exact transcript; ready to save."


def _batch_backend(engine):
    if engine == voice_design.ENGINE_DRAMA3:
        from h3_app.drama3.serving.config import load_drama3_settings

        return load_drama3_settings().backend_label
    from h3_app.audio.serving import load_zonos3_settings

    return load_zonos3_settings().backend_label


def take_label(index):
    return f"New voice {index + 1}"


class VoiceHandlers:
    """Soundstage handlers for this area; runtime services come from :class:`SoundstageHandlers`."""

    def transcribe_soundstage_voice(self, audio, model_choice="1.7B (quality)"):
        """Fill a voice slot's transcript with Qwen3-ASR running in ComfyUI."""
        from h3_app.generation.drama3 import transcribe_drama3_audio
        if not audio:
            return gr.skip(), "Upload a reference clip first."
        try:
            staged = self.stage_file(audio, "drama3_asr")
            transcript = transcribe_drama3_audio(staged, self._generation_services(), model_choice=model_choice)
        except JobCancelled:
            raise
        except Exception as exc:
            return gr.skip(), f"Transcription failed: {exc}"
        return transcript, "Transcribed with Qwen3-ASR. Check names and punctuation before generating."

    def generate_soundstage_voice(self, description, preview_text, language, engine=voice_design.ENGINE_QWEN,
                              temperature=1.0, top_p=0.9, top_k=0, max_frames=8192):
        """A generated reference and its synthesis text always update the same slot together.

        Drama 3 designs on SGLang-Omni with the tab's sampling; Qwen uses its isolated runtime.
        """
        from h3_app.voice_design import generate_references

        try:
            if engine == voice_design.ENGINE_QWEN:
                yield gr.skip(), gr.skip(), "Preparing Qwen VoiceDesign; runtime and weights download on first use."
                audio, transcript = generate_reference(description, preview_text, language, self._runtime_config(),
                                                       free_gpu=self.free_comfy_vram)
            elif engine == voice_design.ENGINE_DRAMA3:
                from h3_models import resolve_hf_token

                backend_label = _batch_backend(engine)
                request = self._drama3_design_request(temperature, top_p, top_k, max_frames)
                yield gr.skip(), gr.skip(), f"Preparing Drama 3 voice design on {backend_label}."
                audio = transcript = None
                for update in voice_design.generate_drama3_reference(
                    description, preview_text, request, self._runtime_config(), self._generation_services(),
                    free_gpu=self.free_comfy_vram, hf_token=resolve_hf_token(),
                ):
                    if update.output:
                        audio, transcript = update.output, update.status
                    else:
                        yield gr.skip(), gr.skip(), update.status
            elif engine in ("ZONOS3-Small", "zonos3_small"):
                backend_label = _batch_backend(engine)
                yield gr.skip(), gr.skip(), f"Preparing ZONOS3-Small voice design on {backend_label}."
                audio = transcript = None
                settings = (engine, temperature, top_p, top_k, max_frames)
                for update in self._batch_references(
                    {0: (description, preview_text)},
                    settings,
                    parallel=3,
                    languages={0: language},
                    candidates_per_voice=3,
                ):
                    if isinstance(update, voice_design.DesignResult):
                        if not update.audio:
                            raise H3Error(update.error or "ZONOS3-Small Voice Design returned no audio.")
                        audio, transcript = update.audio, update.transcript
                    else:
                        yield gr.skip(), gr.skip(), update.status
                if not audio:
                    raise H3Error("ZONOS3-Small Voice Design returned no audio.")
            else:
                raise H3Error("Choose Drama 3, Qwen3-TTS VoiceDesign, or ZONOS3-Small to generate a voice.")
        except JobCancelled:
            raise
        except Exception as exc:
            yield gr.skip(), gr.skip(), f"Voice generation failed: {exc}"
            return
        yield str(audio), gr.update(value=transcript, interactive=True), VOICE_READY

    def _drama3_design_request(self, temperature, top_p, top_k, max_frames, parallel=16):
        """The tab's sampling for voice design; text and voices are filled per take."""
        return generation_requests.Drama3Request(
            "", (), temperature, top_p, top_k, max_frames, int(parallel or 1))

    def generate_soundstage_voices(self, *values):
        """Generate each shown upload slot that has a design brief and no clip yet.

        Inputs: the voice-design settings, parallel requests, the shown slot count,
        whether to skip speakers that have a clip, then (preset, has_clip,
        description, preview_text, language) per slot. Outputs:
        (audio, transcript, status) per slot, then the overall status. Drama 3,
        ZONOS3-Small and Qwen3-TTS VoiceDesign all batch their briefs together.
        """
        from h3_ui.soundstage.controls import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE

        settings = values[:len(DRAMA3_VOICE_DESIGN_SETTINGS)]
        parallel = values[len(settings)]
        shown = int(values[len(settings) + 1] or 0)
        skip_existing = values[len(settings) + 2] is not False
        slots = values[len(settings) + 3:]
        updates = [gr.skip()] * (3 * SOUNDSTAGE_VOICE_SLOTS)

        def frame(status):
            # Transcripts and statuses are sent once, but a clip repeats in every later
            # frame: Gradio's client applies streamed diffs in place to the value it gave
            # the Audio, so a skip after a clip turns that value into {"__type__": "update"}
            # and the next request reading the slot fails validation. Shared with helpers.
            current = list(updates)
            updates[:] = [value if index % 3 == 0 else gr.skip() for index, value in enumerate(current)]
            return (*current, status)

        targets = []
        for speaker in range(max(0, min(shown, SOUNDSTAGE_VOICE_SLOTS))):
            preset, has_clip, description, preview, language = slots[5 * speaker:5 * speaker + 5]
            if preset and preset != UPLOAD_VOICE:
                continue
            if has_clip and skip_existing:
                updates[3 * speaker + 2] = ("Skipped: this speaker already has a clip. Uncheck "
                                            "Skip speakers with a voice to regenerate it.")
            elif not str(description or "").strip() or not str(preview or "").strip():
                updates[3 * speaker + 2] = "Skipped: add a voice description and preview speech first."
            else:
                targets.append((speaker, description, preview, language))
        if not targets:
            yield frame("No speaker voices to generate. Shown speakers without a clip need a voice description "
                        "and preview speech.")
            return
        failed = []
        if settings[0] in BATCH_ENGINES:
            yield from self._generate_cast_designs(targets, settings, parallel, updates, frame, failed)
        elif settings[0] == voice_design.ENGINE_QWEN:
            yield from self._generate_qwen_cast_designs(targets, updates, frame, failed)
        else:
            for index, (speaker, description, preview, language) in enumerate(targets, 1):
                progress = f"Generating speaker voices: {index}/{len(targets)} (speaker {speaker})"
                # No frame of its own: the voice's first status follows at once and carries
                # the progress line, and every frame resends each finished clip.
                status = ""
                for audio, transcript, status in self.generate_soundstage_voice(description, preview, language, *settings):
                    if isinstance(audio, str):
                        updates[3 * speaker:3 * speaker + 2] = [audio, transcript]
                    updates[3 * speaker + 2] = status
                    yield frame(progress)
                if status.startswith("Voice generation failed"):
                    failed.append(speaker)
        done = len(targets) - len(failed)
        summary = f"Generated {done} of {len(targets)} speaker voices."
        if failed:
            summary += " Failed: " + ", ".join(f"speaker {speaker}" for speaker in failed) + "; see each speaker's panel."
        yield frame(summary)

    def prepare_soundstage_cast(self, *values):
        """Prepare voices, then Advanced-script sounds, without rewriting or generating speech."""
        from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
        from h3_ui.soundstage.controls import SOUNDSTAGE_VOICE_SLOTS, SOUNDSTAGE_SOUND_SLOTS

        voice_inputs = len(DRAMA3_VOICE_DESIGN_SETTINGS) + 3 + 5 * SOUNDSTAGE_VOICE_SLOTS
        mode, voice_values, sound_values = values[0], values[1:1 + voice_inputs], values[1 + voice_inputs:]
        voices = [gr.skip()] * (3 * SOUNDSTAGE_VOICE_SLOTS) + ["Not started."]
        sound_count = max(SOUNDSTAGE_SOUND_SLOTS, (len(sound_values) - 2) // 5)
        sounds = [gr.skip()] * (2 * sound_count) + ["Not started."]

        def merge(current, update, stride, count):
            update = list(update)
            for index in range(0, stride * count, stride):
                value = update[index]
                if isinstance(value, dict) and value.get("__type__") == "update" and "value" not in value:
                    update[index] = current[index]
            return update

        try:
            for update in self.generate_soundstage_voices(*voice_values):
                voices = merge(voices, update, 3, SOUNDSTAGE_VOICE_SLOTS)
                yield (*voices, *sounds, f"Speaker voices: {voices[-1]}")
        except JobCancelled:
            raise
        except Exception as exc:
            voices[-1] = f"Voice generation failed: {exc}"
            yield (*voices, *sounds, voices[-1])
        if mode == DRAMA3_SCRIPT_ADVANCED:
            try:
                for update in self.generate_soundstage_sounds(*sound_values):
                    sounds = merge(sounds, update, 2, sound_count)
                    yield (*voices, *sounds, f"Speaker voices: {voices[-1]}\n\nSounds: {sounds[-1]}")
            except JobCancelled:
                raise
            except Exception as exc:
                sounds[-1] = f"Sound generation failed: {exc}"
        else:
            sounds[-1] = "Skipped: Basic scripts do not use sounds."
        yield (*voices, *sounds, f"Preparation finished.\n\nSpeaker voices: {voices[-1]}\n\nSounds: {sounds[-1]}")

    def _batch_references(self, briefs, settings, parallel, **zonos3_kwargs):
        from h3_models import resolve_hf_token

        engine, temperature, top_p, top_k, max_frames = settings
        runtime, services = self._runtime_config(), self._generation_services()
        token = resolve_hf_token()
        if engine == voice_design.ENGINE_DRAMA3:
            request = self._drama3_design_request(temperature, top_p, top_k, max_frames, parallel)
            return voice_design.generate_drama3_references(
                briefs, request, runtime, services, free_gpu=self.free_comfy_vram, hf_token=token)
        return voice_design.generate_zonos3_references(
            briefs, runtime, services, temperature=temperature, top_p=top_p, top_k=top_k,
            parallel=parallel, free_gpu=self.free_comfy_vram, hf_token=token, **zonos3_kwargs)

    def _generate_qwen_cast_designs(self, targets, updates, frame, failed):
        from h3_app.voice_design import generate_references

        for speaker, _description, _preview, _language in targets:
            updates[3 * speaker + 2] = "Waiting for Qwen3-TTS VoiceDesign…"
        yield frame(f"Generating {len(targets)} speaker voice(s) in parallel with Qwen3-TTS VoiceDesign…")
        briefs = [(description, preview, language) for _speaker, description, preview, language in targets]
        try:
            results = generate_references(briefs, self._runtime_config(), free_gpu=self.free_comfy_vram)
        except JobCancelled:
            raise
        except Exception as exc:
            for speaker, _description, _preview, _language in targets:
                failed.append(speaker)
                updates[3 * speaker + 2] = f"Voice generation failed: {exc}"
            yield frame(f"Voice generation failed: {exc}")
            return
        for (speaker, _description, _preview, _language), (audio, transcript, error) in zip(targets, results):
            if audio and not error:
                updates[3 * speaker:3 * speaker + 3] = [
                    str(audio), gr.update(value=transcript, interactive=True), VOICE_READY,
                ]
            else:
                failed.append(speaker)
                updates[3 * speaker + 2] = f"Voice generation failed: {error or 'Qwen VoiceDesign returned no audio.'}"
        yield frame(f"Designed {len(targets) - len(failed)}/{len(targets)} speaker voices with Qwen3-TTS VoiceDesign.")

    def _generate_cast_designs(self, targets, settings, parallel, updates, frame, failed):
        engine = settings[0]
        backend = _batch_backend(engine)
        name = voice_design.ENGINE_ZONOS3 if engine == "zonos3_small" else engine
        location = backend if engine == voice_design.ENGINE_DRAMA3 else f"{name} ({backend})"
        briefs = {speaker: (description, preview) for speaker, description, preview, _language in targets}
        zonos3_kwargs = (
            {}
            if engine == voice_design.ENGINE_DRAMA3
            else {
                "languages": {speaker: lang for speaker, _desc, _prev, lang in targets},
                "candidates_per_voice": 3 if len(targets) <= 6 else 2,
            }
        )
        for speaker in briefs:
            updates[3 * speaker + 2] = f"Waiting for {name} voice design on {backend}…"
        yield frame(f"Preparing {name} voice design for {len(briefs)} speaker(s) on {backend}.")
        pending = set(briefs)
        try:
            for result in self._batch_references(briefs, settings, parallel, **zonos3_kwargs):
                if isinstance(result, voice_design.DesignResult):
                    speaker = result.key
                    pending.discard(speaker)
                    if result.audio:
                        updates[3 * speaker:3 * speaker + 3] = [
                            result.audio, gr.update(value=result.transcript, interactive=True),
                            VOICE_READY]
                    else:
                        failed.append(speaker)
                        updates[3 * speaker + 2] = f"Voice generation failed: {result.error}"
                    yield frame(f"Designed {len(targets) - len(pending)}/{len(targets)} speaker voices on {location}.")
                else:
                    yield frame(result.status)
        except JobCancelled:
            raise
        except Exception as exc:
            for speaker in sorted(pending):
                failed.append(speaker)
                updates[3 * speaker + 2] = f"Voice generation failed: {exc}"
            yield frame(f"Voice generation failed: {exc}")

    def generate_soundstage_voice_takes(self, key, count, description, transcript, engine=voice_design.ENGINE_QWEN,
                                    temperature=1.0, top_p=0.9, top_k=0, max_frames=8192, parallel=16):
        """Design up to four new voices for a saved speaker without replacing its clip.

        Outputs: one clip per try, the voice choice, the brief the tries were made from
        (saved with the chosen clip) and a status. Every frame resends every clip; see
        ``generate_soundstage_voices`` for why a skip after a clip breaks the next request.
        """
        from h3_app.voice_design import generate_references

        count = max(1, min(int(count or 1), MAX_TAKES))
        clips = [None] * MAX_TAKES
        errors = []

        def frame(status, brief=gr.skip(), choice=gr.skip()):
            return (*[gr.update(value=clip, visible=index < count) for index, clip in enumerate(clips)],
                    choice, brief, status)

        if not key:
            yield frame("Select a saved speaker first.")
            return
        if not str(description or "").strip() or not str(transcript or "").strip():
            yield frame("Add a voice description and an exact clip transcript first.")
            return
        brief = {"key": key, "description": str(description).strip(), "transcript": " ".join(str(transcript).split())}
        yield frame(f"Generating {count} new voice(s)…", brief=None,
                    choice=gr.update(choices=[KEEP_SAVED], value=KEEP_SAVED))
        try:
            if engine in BATCH_ENGINES:
                backend = _batch_backend(engine)
                location = backend if engine == voice_design.ENGINE_DRAMA3 else f"ZONOS3-Small ({backend})"
                briefs = {index: (brief["description"], brief["transcript"]) for index in range(count)}
                settings = (engine, temperature, top_p, top_k, max_frames)
                for result in self._batch_references(briefs, settings, parallel):
                    if isinstance(result, voice_design.DesignResult):
                        if result.audio:
                            clips[result.key] = result.audio
                            brief["transcript"] = result.transcript
                        else:
                            errors.append(result.error)
                        yield frame(f"Designed {sum(clip is not None for clip in clips) + len(errors)}/{count} "
                                    f"voices on {location}.")
                    else:
                        yield frame(result.status)
            elif engine == voice_design.ENGINE_QWEN:
                yield frame(f"Generating {count} new voice(s) in parallel with Qwen3-TTS VoiceDesign…")
                briefs = [(brief["description"], brief["transcript"], "Auto")] * count
                results = generate_references(briefs, self._runtime_config(), free_gpu=self.free_comfy_vram)
                for index, (audio, transcript, error) in enumerate(results[:count]):
                    if audio and not error:
                        clips[index] = str(audio)
                        brief["transcript"] = transcript
                    else:
                        errors.append(error or "Qwen VoiceDesign returned no audio.")
            else:
                raise H3Error("Choose Drama 3, Qwen3-TTS VoiceDesign, or ZONOS3-Small to generate a voice.")
        except JobCancelled:
            raise
        except Exception as exc:
            errors.append(str(exc))
        made = [take_label(index) for index, clip in enumerate(clips) if clip]
        status = f"Generated {len(made)} of {count} new voices. Listen, then pick one to keep or try again."
        if errors:
            status += " Failed: " + "; ".join(dict.fromkeys(errors))
        yield frame(status, brief=brief if made else None,
                    choice=gr.update(choices=[KEEP_SAVED, *made], value=KEEP_SAVED))
