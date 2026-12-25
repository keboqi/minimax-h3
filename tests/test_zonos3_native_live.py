"""Opt-in integration check against a running native server with the official NVFP4 artifact."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(not os.getenv("H3_TEST_ZONOS3_URL"), reason="requires a live zonos3-serve endpoint")
def test_native_soundstage_and_dubbing(tmp_path, monkeypatch):
    from h3_app.audio import transcribe
    from h3_app.audio.serving import resolve_zonos3_server
    from h3_app.drama3 import voice_design
    from h3_app.drama3.serving.generate import generate_drama3_served
    from h3_app.dubbing import pipeline, session
    from h3_app.generation.requests import Drama3Request
    from h3_app.soundstage.speech_service import DEFAULT_SPEECH_ENGINE

    monkeypatch.setenv("H3_ZONOS3_URL", os.environ["H3_TEST_ZONOS3_URL"])
    monkeypatch.setenv("H3_ZONOS3_BACKEND", "zonos3_serve")
    monkeypatch.setenv("H3_ZONOS3_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "workspace"))
    runtime = SimpleNamespace(output_dir=tmp_path, outputs_dir=tmp_path, comfy_dir=tmp_path,
                              script_dir=tmp_path, input_dir=tmp_path)
    server = resolve_zonos3_server(runtime)
    assert server.healthy() and not server.uses_vllm_omni

    def free_gpu():
        pass

    briefs = {0: ("A warm adult narrator with a gentle, measured delivery.",
                  "The front door was open, and a little sunlight fell across the floor.")}
    results = [item for item in voice_design.generate_zonos3_references(briefs, runtime, free_gpu=free_gpu)
               if isinstance(item, voice_design.DesignResult)]
    voice, = results
    assert voice.audio, voice.error
    assert server.register_voice(voice.audio, voice.transcript)
    request = Drama3Request(
        "The rain stopped just before we reached the station.",
        voices=((0, voice.audio, voice.transcript),), word_timing=False,
        tts_engine=DEFAULT_SPEECH_ENGINE, zonos3_reference_cfg=1.25,
    )
    updates = list(generate_drama3_served(request, runtime=runtime, free_gpu=free_gpu))
    assert updates[-1].output and list((tmp_path / "drama3").glob("*.mp3"))
    result = transcribe.transcribe_audio(voice.audio, runtime, engine=transcribe.ASR_ZONOS3,
                                          align_words=False, zonos3_speaker_labels=True, free_gpu=free_gpu)
    assert result.segments and result.segments[0]["speaker"]
    assert server.translate(voice.audio, language="French")
    assert server.chat_audio(voice.audio, "Describe the speaker's voice.", max_tokens=64)
    assert server.chat_text("Translate 'the train' into French.", max_tokens=32)

    draft = session.create(runtime, Path(voice.audio), video=False)
    segment = {**result.segments[0], "translation": "We should have taken the earlier train."}
    draft.segments = [segment]
    draft.save()
    line = pipeline._Line(0, segment, Path(voice.audio), voice.transcript)
    list(
        pipeline._synthesize(
            [line],
            pipeline.DubRequest(draft.id, tts_engine=DEFAULT_SPEECH_ENGINE),
            draft,
            runtime=runtime,
            free_gpu=free_gpu,
        )
    )
    assert line.take is not None and line.take.size, line.note
