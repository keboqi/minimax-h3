"""Speech generation, regeneration, remix, preload, takes and subtitles."""

from __future__ import annotations

from dataclasses import replace

import gradio as gr

from h3_app.prompt_writers import soundstage as soundstage_writer
from h3_app.errors import H3Error
from h3_app.soundstage.speech_service import DEFAULT_SPEECH_ENGINE
from h3_app.generation import requests as generation_requests
from h3_app.jobs import JobCancelled


class GenerationHandlers:
    """Soundstage handlers for this area; runtime services come from :class:`SoundstageHandlers`."""

    def _soundstage_voices(self, slots, saved_presets=None):
        """Resolve (preset, clip, transcript) slot triples to (speaker, clip, transcript).

        ``saved_presets``, when given, collects each loaded saved speaker by slot.
        """
        from h3_app.soundstage import speakers as soundstage_speakers
        from h3_ui.soundstage.controls import UPLOAD_VOICE

        voices, names = [], []
        for speaker in range(len(slots) // 3):
            preset, audio, transcript = slots[3 * speaker:3 * speaker + 3]
            if preset and preset != UPLOAD_VOICE:
                saved = soundstage_speakers.load_speaker(preset, self._runtime_config())
                if saved_presets is not None:
                    saved_presets[speaker] = saved
                voices.append((speaker, str(saved.audio), saved.transcript))
                names.append((speaker, saved.name))
            elif audio or str(transcript or "").strip():
                if not audio:
                    raise H3Error(f"Speaker {speaker} has a transcript but no reference clip.")
                voices.append((speaker, str(audio), str(transcript or "")))
                names.append((speaker, ""))
        return tuple(voices), names

    def _soundstage_sounds(self, slots):
        """Resolve (preset, audio, save_name, description, duration) sound slot 5-tuples."""
        from h3_app.soundstage import sounds as soundstage_sounds
        from h3_app.drama3.serving.tree import clean_sound_slot_name, default_sound_name
        from h3_app.stable_audio import MAX_DURATION_SECONDS as MAX_SOUND_SECONDS
        from h3_ui.soundstage.controls import UPLOAD_SOUND

        sounds = []
        for index in range(len(slots) // 5):
            preset, audio, save_name, description, duration = slots[5 * index:5 * index + 5]
            if preset and preset != UPLOAD_SOUND:
                saved = soundstage_sounds.load_sound(preset, self._runtime_config())
                sounds.append((saved.name, str(saved.audio), saved.description, int(saved.duration)))
            elif audio or str(save_name or "").strip() or str(description or "").strip():
                desc = str(description or "").strip()
                # An unnamed slot takes the name an unnamed <sound> tag with this description gets.
                name = clean_sound_slot_name(save_name) or (default_sound_name(desc) if desc else f"sound_{index}")
                desc = desc or name
                try:
                    dur = max(1, min(MAX_SOUND_SECONDS, int(round(float(duration or 5)))))
                except (TypeError, ValueError):
                    dur = 5
                sounds.append((name, str(audio or ""), desc, dur))
        return tuple(sounds)

    def generate_soundstage(self, *values, progress=gr.Progress(track_tqdm=False), publish=True,
                        tts_engine=DEFAULT_SPEECH_ENGINE, writer_config=None, zonos3_reference_cfg=1.0,
                        zonos3_instruction_cfg=1.0, zonos3_tag_cfg=1.0, voice_descriptions=(), speech_takes=0, speech_pick=None):
        """Inputs: text, then (voice, audio, transcript) per speaker slot, then settings and sound slots.

        The parameter list is generated from the slot count; see ``_soundstage_signature``.
        Lines with a saved take for the same text, voice and sampling are reused.
        """
        yield from self._soundstage_job(
            values, progress, publish=publish, tts_engine=tts_engine, writer_config=writer_config,
            zonos3_reference_cfg=zonos3_reference_cfg, zonos3_instruction_cfg=zonos3_instruction_cfg,
            zonos3_tag_cfg=zonos3_tag_cfg, voice_descriptions=voice_descriptions,
            speech_takes=speech_takes, speech_pick=speech_pick,
        )

    def regenerate_soundstage_line(self, line, *values, progress=gr.Progress(track_tqdm=False), publish=True,
                               tts_engine=DEFAULT_SPEECH_ENGINE, writer_config=None, zonos3_reference_cfg=1.0,
                               zonos3_instruction_cfg=1.0, zonos3_tag_cfg=1.0, voice_descriptions=(), speech_takes=0, speech_pick=None):
        """Generate one or more lines' takes again (``line`` is a take key or list of keys), then remix."""
        if isinstance(line, (list, tuple, set)):
            keys = tuple(dict.fromkeys(str(item).strip() for item in line if str(item or "").strip()))
        else:
            raw = str(line or "").strip()
            keys = (raw,) if raw else ()
        if not keys:
            raise gr.Error("Choose a line from the takes table first.")
        yield from self._soundstage_job(
            values, progress, publish=publish, regenerate=keys,
            tts_engine=tts_engine, writer_config=writer_config,
            zonos3_reference_cfg=zonos3_reference_cfg, zonos3_instruction_cfg=zonos3_instruction_cfg,
            zonos3_tag_cfg=zonos3_tag_cfg, voice_descriptions=voice_descriptions,
            speech_takes=speech_takes, speech_pick=speech_pick,
        )

    def remix_soundstage(self, *values, progress=gr.Progress(track_tqdm=False), publish=True,
                     tts_engine=DEFAULT_SPEECH_ENGINE, writer_config=None, zonos3_reference_cfg=1.0,
                     zonos3_instruction_cfg=1.0, zonos3_tag_cfg=1.0, voice_descriptions=(), speech_takes=0, speech_pick=None):
        """Rebuild the mix from saved takes, with the current sounds and effects; nothing is generated."""
        yield from self._soundstage_job(
            values, progress, publish=publish, remix_only=True,
            tts_engine=tts_engine, writer_config=writer_config,
            zonos3_reference_cfg=zonos3_reference_cfg, zonos3_instruction_cfg=zonos3_instruction_cfg,
            zonos3_tag_cfg=zonos3_tag_cfg, voice_descriptions=voice_descriptions,
            speech_takes=speech_takes, speech_pick=speech_pick,
        )

    def repair_soundstage_words(self, output):
        """Refresh subtitle metadata for the existing audio; speech and mix remain unchanged."""
        from h3_app.drama3.serving.alignment import repair_result
        from h3_app.dubbing import tools
        from h3_models import resolve_hf_token

        if isinstance(output, dict):
            output = output.get("path") or output.get("value")
        try:
            if not output:
                raise H3Error("Generate speech first.")
            source = self.services.resolve_result(output)
            for message in repair_result(source, self._runtime_config(), free_gpu=self.free_comfy_vram,
                                         hf_token=resolve_hf_token()):
                yield gr.skip(), message
            yield self.soundstage_subtitles(output), message
        except JobCancelled:
            raise
        except Exception as exc:
            yield gr.skip(), f"Word alignment unavailable: {exc}"
        finally:
            tools.stop()

    def preload_soundstage_models(self, voice_engine, script_mode="Basic"):
        """Load what Auto needs before voice generation: the voice design engine, Stable Audio, then SGLang-Omni.

        Stable Audio loads only for Advanced scripts. Loaded models are kept and never
        unloaded to make room; a model that fails or does not fit is left to the step
        that needs it, which loads it as usual. Yields the preload status.
        """
        from h3_app import audio_tools
        from h3_app.drama3.serving.config import BACKEND_COMFYUI, load_drama3_settings
        from h3_app.drama3.serving.generate import preload_served
        from h3_app.drama3.voice_design import ENGINE_QWEN, ENGINE_ZONOS3
        from h3_models import resolve_hf_token

        runtime, hf_token = self._runtime_config(), resolve_hf_token()
        drama3_cfg = load_drama3_settings()
        drama3_label = (
            "ComfyUI Drama 3" if drama3_cfg.backend == BACKEND_COMFYUI else "SGLang-Omni"
        )

        def audio_tool(model):
            if not audio_tools.preload(model, runtime, free_gpu=self.free_comfy_vram, hf_token=hf_token):
                raise H3Error("no free GPU memory beside the loaded models")
            yield from ()

        def drama3_backend():
            for update in preload_served(runtime=runtime, free_gpu=self.free_comfy_vram, hf_token=hf_token):
                yield update.status

        def zonos3_backend():
            from h3_app.audio.tts import Zonos3LineSpeaker

            speaker = Zonos3LineSpeaker(runtime)
            for update in speaker.ready(self.free_comfy_vram, hf_token=hf_token):
                if getattr(update, "status", ""):
                    yield update.status

        qwen = voice_engine == ENGINE_QWEN
        zonos3 = voice_engine in (ENGINE_ZONOS3, "zonos3_small")
        # Drama 3 voice design runs on the active Drama 3 backend; ZONOS3-Small runs on its serving backend.
        if qwen:
            steps = [("Qwen VoiceDesign", lambda: audio_tool("voice_design"))]
        elif zonos3:
            steps = [("ZONOS3-Small", zonos3_backend)]
        else:
            steps = [(drama3_label, drama3_backend)]
        if script_mode == soundstage_writer.DRAMA3_SCRIPT_ADVANCED:
            steps.append(("Stable Audio 3 Medium", lambda: audio_tool("stable_audio")))
        if qwen:
            steps.append((drama3_label, drama3_backend))
        ready, skipped = [], []

        def status(current=""):
            parts = [f"Preloading {current}" if current else "Preload finished."]
            if ready:
                parts.append("Ready: " + ", ".join(ready) + ".")
            if skipped:
                parts.append("Not preloaded, its step loads it: " + "; ".join(skipped) + ".")
            return " ".join(parts)

        for name, load in steps:
            yield status(f"{name}…")
            try:
                for message in load():
                    yield status(f"{name}: {message}")
            except JobCancelled:
                raise
            except Exception as exc:
                reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
                skipped.append(f"{name} ({reason})")
                continue
            ready.append(name)
        yield status()

    def _result_path(self, output):
        """The generated result behind ``output``, which may be Gradio's cached copy; None without one."""
        if isinstance(output, dict):
            output = output.get("path") or output.get("value")
        return self.services.resolve_result(output) if output else None

    def _result_settings(self, output):
        """A result's settings snapshot, or {}."""
        from h3_app.soundstage.results import result_settings

        return result_settings(self._result_path(output))

    def _take_chunks(self, output):
        """The chunks with a saved take, in script order, from a result's settings snapshot."""
        return [chunk for chunk in self._result_settings(output).get("chunks") or [] if chunk.get("take")]

    def soundstage_subtitles(self, output):
        """A result's lines and sounds on a timeline, its lines as subtitles and its voices on the stage.

        Results from before line timings were recorded have none, and the panel stays hidden.
        """
        from h3_ui.result_views import panel_update, soundstage_html

        return panel_update(soundstage_html(self._result_path(output)))

    def _cast_names(self, names, slot_names):
        """Every Cast name by slot: saved speakers' names (``names``) win over typed ones."""
        cast = {speaker: " ".join(str(name or "").split()) for speaker, name in enumerate(slot_names)}
        cast.update((speaker, name) for speaker, name in names if name)
        return sorted((speaker, name) for speaker, name in cast.items() if name)

    def _soundstage_job(self, values, progress, *, publish=True, **options):
        from h3_app.generation.drama3 import generate_drama3 as run_drama3, validate_drama3
        from h3_app.soundstage.cast import clean_title
        from h3_ui.soundstage.controls import SOUNDSTAGE_SLOT_INPUT_NAMES, SOUNDSTAGE_SOUND_SLOT_INPUT_NAMES, SOUNDSTAGE_VOICE_SLOTS
        slot_count = len(SOUNDSTAGE_SLOT_INPUT_NAMES)
        text, slots, settings = values[0], values[1:1 + slot_count], list(values[1 + slot_count:])
        defaults = [1.0, 0.9, 0, 8192, 16, 0]
        if len(settings) < len(defaults):
            settings += defaults[len(settings):]
        temperature, top_p, top_k, max_frames, parallel, retries = settings[:6]
        script_mode = settings[6] if len(settings) > 6 and settings[6] else "Basic"
        # The sound slots, then the title, which names the output file.
        # Page calls always include the full suffix (title, cast names, timing, project).
        # Short scripted calls still use the original fixed-width signature.
        suffix = 1 + SOUNDSTAGE_VOICE_SLOTS + 2
        sound_end = max(7 + len(SOUNDSTAGE_SOUND_SLOT_INPUT_NAMES), len(settings) - suffix)
        sound_slots = settings[7:sound_end]
        title = clean_title(settings[sound_end]) if len(settings) > sound_end else ""
        voices, names = self._soundstage_voices(slots)
        # Lines start with these names; each line is sent with its named speaker's clip.
        names_end = sound_end + 1 + SOUNDSTAGE_VOICE_SLOTS
        names = self._cast_names(names, settings[sound_end + 1:names_end])
        # Word-by-word subtitles come last.
        word_timing = bool(settings[names_end]) if len(settings) > names_end else True
        sounds = self._soundstage_sounds(sound_slots)
        request = generation_requests.Drama3Request(
            text, voices, temperature, top_p, top_k, max_frames, parallel, retries, tuple(names),
            script_mode=script_mode, sounds=sounds, title=title, word_timing=word_timing, **options,
        )
        validate_drama3(request)
        # SGLang-Omni reads staged clips by absolute path.
        input_dir = self._runtime_config().input_dir
        request = replace(request, voices=tuple(
            (speaker, str(input_dir / self.stage_file(audio, "drama3_voices", reuse=True)), transcript)
            for speaker, audio, transcript in request.voices
        ))
        if request.sounds:
            request = replace(request, sounds=tuple(
                (name, str(input_dir / self.stage_file(audio, "soundstage_sounds", reuse=True)) if audio else "",
                 description, duration)
                for name, audio, description, duration in request.sounds
            ))
        project = settings[names_end + 1] if len(settings) > names_end + 1 else ""
        if project:
            from h3_app.jobs import JOBS
            request = replace(request, previous_result=JOBS.store.soundstage_project(project)[1] or "")
        for update in run_drama3(request, self._generation_services(), self._runtime_config(),
                                 progress=progress, free_gpu=self.free_comfy_vram):
            if project and update.output and publish:
                from h3_app.jobs import JOBS
                result = update.output.get("value") if isinstance(update.output, dict) else update.output
                if result:
                    JOBS.store.mark_soundstage_generated(project, result)
            yield update
