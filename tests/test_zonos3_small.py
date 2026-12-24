"""Unit tests for ZONOS3-Small serving, Drama 3 auto-adaptation, ASR, translation, and Audio QA."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import tts as audio_tts
from h3_app.audio import voice_design as audio_vd
from h3_app.audio.serving import (
    BACKEND_REMOTE,
    BACKEND_SGLANG_OMNI,
    BACKEND_VLLM_OMNI,
    BACKEND_ZONOS3_SERVE,
    PRECISION_NVFP4,
    PRECISION_Q8,
    Zonos3Server,
    Zonos3ServingSettings,
    validate_zonos3_settings,
)
from h3_app.audio.zonos3_script import (
    DESCRIPTIVE_ASR_PROMPT,
    adapt_drama3_text_for_zonos3,
    build_zonos3_segments,
    format_turns_as_drama3_script,
    format_turns_as_zonos3_multispeaker,
    has_zonos3_pause_tags,
    parse_zonos3_transcript,
    strip_speech_tags,
)
from h3_app.errors import H3Error


def _write_test_wav(path: Path, seconds: float = 0.5, rate: int = 16000) -> Path:
    n = int(seconds * rate)
    samples = (np.sin(np.linspace(0, 20 * np.pi, n)) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return path


def _fake_runtime(tmp_path: Path):
    out = tmp_path / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        script_dir=tmp_path,
        comfy_dir=comfy,
        output_dir=out,
        outputs_dir=out,
        input_dir=comfy / "input",
        request_timeout=30.0,
        generation_timeout=60.0,
    )


def test_drama3_to_zonos3_auto_adaptation():
    raw = (
        "<phone_call> We thought the signal faded, [hushed, uneasy] "
        "<whisper>channel four wakes up</whisper> <#0.8#> [sighs] <#0.2#> "
        "还{huan2} Siobhan{SH IH0 V AO1 N}!"
    )
    adapted = adapt_drama3_text_for_zonos3(raw)
    assert "[hushed, uneasy]" in adapted
    assert "[whispering] channel four wakes up" in adapted
    assert "[pause:0.8]" in adapted
    assert "0.2" not in adapted
    assert "[sighs]" in adapted
    assert "还" in adapted and "{huan2}" not in adapted
    assert "Siobhan" in adapted and "SH IH0" not in adapted
    assert "<phone_call>" not in adapted
    assert "<whisper>" not in adapted
    assert has_zonos3_pause_tags(adapted) is True

    plain = strip_speech_tags(raw)
    assert "[" not in plain and "<" not in plain and "{" not in plain
    assert "channel four wakes up" in plain

    # Official zonos3/prompt.py: drop enclosing quotes (Chinese early-stop bug) & short literal [pause:<0.35]
    assert adapt_drama3_text_for_zonos3("“你好世界”") == "你好世界"
    assert adapt_drama3_text_for_zonos3("「テスト」 [pause:0.2]") == "テスト」" or "0.2" not in adapt_drama3_text_for_zonos3("「テスト」 [pause:0.2]")
    assert adapt_drama3_text_for_zonos3("Hello [pause:0.2] world [pause:0.5]") == "Hello world [pause:0.5]"


def test_parse_zonos3_descriptive_and_speaker_transcript():
    raw = (
        "[Speaker 1: male]\n"
        "[loud, demanding] Where's my super suit?\n"
        "[Speaker 2: female]\n"
        "[flat, exasperated] What?\n"
    )
    turns = parse_zonos3_transcript(raw)
    assert len(turns) == 2
    assert turns[0].speaker == "speaker1"
    assert turns[0].speaker_trait == "male"
    assert "[loud, demanding]" in turns[0].tagged_text
    assert turns[0].plain_text == "Where's my super suit?"
    assert turns[1].speaker == "speaker2"
    assert turns[1].plain_text == "What?"

    drama3_script = format_turns_as_drama3_script(turns, include_tags=True)
    assert "speaker1: [loud, demanding] Where's my super suit?" in drama3_script
    assert "speaker2: [flat, exasperated] What?" in drama3_script

    zonos_multi = format_turns_as_zonos3_multispeaker(turns, include_tags=True)
    assert "[speaker:1] [loud, demanding] Where's my super suit?" in zonos_multi
    assert "[speaker:2] [flat, exasperated] What?" in zonos_multi

    segs = build_zonos3_segments(turns, 10.0, include_tags=True)
    assert len(segs) == 2
    assert segs[0]["start"] == 0.0
    assert segs[-1]["end"] == 10.0
    assert segs[0]["speaker"] == "speaker1"


def test_zonos3_serving_settings_validation():
    cfg = validate_zonos3_settings(
        Zonos3ServingSettings(
            backend=BACKEND_ZONOS3_SERVE,
            precision=PRECISION_NVFP4,
            port=8098,
            max_streams=16,
            kv_pages=1024,
        )
    )
    assert cfg.backend == BACKEND_ZONOS3_SERVE
    assert cfg.precision == PRECISION_NVFP4
    assert cfg.resolved_url == "http://127.0.0.1:8098"
    assert not cfg.is_remote

    remote = validate_zonos3_settings(
        Zonos3ServingSettings(
            backend=BACKEND_REMOTE,
            precision=PRECISION_Q8,
            url="https://api.zyphra.com/",
            api_key="zk-test",
        )
    )
    assert remote.is_remote
    assert remote.resolved_url == "https://api.zyphra.com"

    with pytest.raises(H3Error):
        validate_zonos3_settings(Zonos3ServingSettings(backend=BACKEND_SGLANG_OMNI, url="ftp://bad"))


def test_zonos3_server_payload_and_engine_normalization(tmp_path: Path):
    assert audio_tts.normalize_speech_engine("zonos3") == audio_tts.ENGINE_ZONOS3
    assert audio_tts.normalize_speech_engine("Zyphra/ZONOS3-Small") == audio_tts.ENGINE_ZONOS3

    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_REMOTE, url="http://localhost:8098"))
    ref_wav = _write_test_wav(tmp_path / "ref.wav")
    # Force inline ref_audio fallback (no live server to register voice)
    srv.register_voice = lambda *_a, **_k: None  # type: ignore[method-assign]
    payload = srv.payload(
        text="[sighs] Hello [pause:0.5] world.",
        reference=ref_wav,
        transcript="Reference words.",
        max_new_tokens=512,
        sampling={
            "instructions": "Close miked studio voice",
            "reference_cfg": 2.0,
            "tag_cfg": 1.5,
            "pauses": True,
            "seed": 42,
        },
    )
    assert payload["input"] == "[sighs] Hello [pause:0.5] world."
    assert payload["instructions"] == "Close miked studio voice"
    assert payload["reference_cfg"] == 2.0
    assert payload["tag_cfg"] == 1.5
    assert payload["pauses"] is True
    assert payload["seed"] == 42
    assert payload["ref_audio"].startswith("data:audio/wav;base64,")
    assert payload["ref_text"] == "Reference words."


def test_zonos3_ensure_venv_calls_prepare_venv(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE))
    called: dict[str, object] = {}

    def fake_prepare(venv, log, **kwargs):
        called["venv"] = venv
        called["log"] = log
        called["kwargs"] = kwargs
        return venv / "bin" / "python"

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.worker_env.prepare_venv", fake_prepare)
    py = srv._ensure_venv(lambda _m: None)
    assert py == srv.venv_dir / "bin" / "python"
    assert called["kwargs"]["name"] == "zonos3_serve"
    cmds = called["kwargs"]["install_commands"](srv.venv_dir, ["uv"])
    assert cmds[0][:2] == ["uv", "venv"]


def test_zonos3_vllm_omni_reuses_shared_vllm_omni_venv(tmp_path: Path, monkeypatch):
    import h3_requirements

    monkeypatch.delenv("H3_VLLM_OMNI_VENV", raising=False)
    monkeypatch.delenv("H3_ZONOS3_VLLM_VENV", raising=False)
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))
    assert srv.vllm_venv_dir == (tmp_path / "h3" / "vllm-omni-venv").resolve()

    custom = tmp_path / "shared-omni"
    monkeypatch.setenv("H3_VLLM_OMNI_VENV", str(custom))
    assert srv.vllm_venv_dir == custom.resolve()

    called: dict[str, object] = {}

    def fake_prepare(venv, log, **kwargs):
        called["venv"] = venv
        called["kwargs"] = kwargs
        return venv / "bin" / "python"

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.worker_env.prepare_venv", fake_prepare)
    py = srv._ensure_vllm_venv(lambda _m: None)
    assert py == custom.resolve() / "bin" / "python"
    assert called["venv"] == custom.resolve()
    assert called["kwargs"]["name"] == "vllm_omni"
    assert called["kwargs"]["ready_marker"] == h3_requirements.VLLM_OMNI_READY_MARKER
    assert called["kwargs"]["fingerprint"] == h3_requirements.vllm_omni_fingerprint()


def test_zonos3_ensure_ready_local_starts_and_persists_caches(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE, precision=PRECISION_NVFP4))
    persisted = []
    launched = {}

    class _FakeProc:
        pid = 12345
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        launched["cmd"] = cmd
        launched["env"] = kwargs.get("env") or {}
        return _FakeProc()

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.is_cpu_only", lambda: False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda: (9, 0))
    monkeypatch.setattr(srv, "_ensure_venv", lambda _p: tmp_path / "venv" / "bin" / "python")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (40960, 98304, ""))
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.subprocess.Popen", fake_popen)
    monkeypatch.setattr(srv, "healthy", lambda: True)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.persist_caches", lambda: persisted.append(True))

    srv.ensure_ready(lambda: None, evict=False)
    assert persisted == [True]
    assert "--precision" in launched["cmd"] and "nvfp4" in launched["cmd"]
    assert launched["env"]["QUACK_CACHE_DIR"] == str(srv.cute_cache_dir)
    srv.process = None


def test_zonos3_auto_switches_to_vllm_omni_on_rtx_pro_6000_blackwell(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE, precision=PRECISION_NVFP4))
    launched = {}

    class _FakeProc:
        pid = 23456
        returncode = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        launched["cmd"] = cmd
        launched["env"] = kwargs.get("env") or {}
        return _FakeProc()

    fake_model_dir = tmp_path / "models" / "zonos3_serving" / "Zyphra_ZONOS3-Small"
    fake_codec_dir = tmp_path / "models" / "zonos3_serving" / "zac1_hf"
    fake_model_dir.mkdir(parents=True)
    fake_codec_dir.mkdir(parents=True)

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.is_cpu_only", lambda: False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda: (12, 0))
    monkeypatch.setattr(srv, "_ensure_vllm_venv", lambda _p: tmp_path / "vllm-venv" / "bin" / "python")
    monkeypatch.setattr(
        "h3_app.audio.serving.zonos3_client.ensure_zonos3_vllm_weights_local",
        lambda *_a, **_k: (fake_model_dir, fake_codec_dir),
    )
    monkeypatch.setattr(srv, "_resolve_vllm_deploy_config", lambda _py, **_k: "/opt/vllm_omni/deploy/zonos3_small_1gpu.yaml")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (40960, 98304, ""))
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.subprocess.Popen", fake_popen)
    monkeypatch.setattr(srv, "healthy", lambda: True)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.persist_caches", lambda: None)

    srv.ensure_ready(lambda: None, evict=False)
    assert srv.uses_vllm_omni is True
    assert "vllm.entrypoints.cli.main" in launched["cmd"]
    assert str(fake_model_dir) in launched["cmd"]
    assert "--served-model-name" in launched["cmd"]
    assert "--omni" in launched["cmd"]
    assert "/opt/vllm_omni/deploy/zonos3_small_1gpu.yaml" in launched["cmd"]
    assert launched["env"]["ZONOS3_CODEC_PATH"] == str(fake_codec_dir)
    assert launched["env"]["HF_HUB_OFFLINE"] == "1"
    assert launched["env"]["TRANSFORMERS_OFFLINE"] == "1"

    ref_wav = _write_test_wav(tmp_path / "ref2.wav")
    payload = srv.payload(
        text="[sighs] Hello Blackwell.",
        reference=ref_wav,
        transcript="Ref text",
        max_new_tokens=256,
        sampling={"instructions": "Warm narrator", "seed": 7, "pauses": True},
    )
    assert payload["model"] == "Zyphra/ZONOS3-Small"
    assert payload["seed"] == 7
    assert payload["max_new_tokens"] == 256
    assert payload["extra_params"]["pauses"] is True
    assert payload["ref_audio"].startswith("data:audio/wav;base64,")
    srv.process = None


def test_cleanup_zonos3_hf_history_removes_stale_hub_and_xet_caches(tmp_path: Path, monkeypatch):
    from h3_app.audio.serving.zonos3_client import cleanup_zonos3_hf_history

    hf_home = tmp_path / "hf_home"
    stale_repo = hf_home / "hub" / "models--Zyphra--ZONOS3-Small"
    stale_xet = hf_home / "xet"
    stale_repo.mkdir(parents=True)
    stale_xet.mkdir(parents=True)
    (stale_repo / "dummy.safetensors").write_bytes(b"123")
    (stale_xet / "chunk").write_bytes(b"456")

    monkeypatch.setenv("HF_HOME", str(hf_home))
    removed = cleanup_zonos3_hf_history("Zyphra/ZONOS3-Small")
    assert removed >= 2
    assert not stale_repo.exists()
    assert not stale_xet.exists()


def test_zonos3_transcribe_tags_translate_and_audio_qa(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    wav = _write_test_wav(tmp_path / "clip.wav", seconds=2.0)

    class _FakeServer:
        label = "Remote / Cloud"

        def ensure_ready(self, *_a, **_k):
            return None

        def transcribe(self, _path, *, speaker_labels=False, pauses=False, instructions="", **_k):
            assert instructions == DESCRIPTIVE_ASR_PROMPT
            assert speaker_labels is False
            return "[Speaker 1: male] [laughs] Hello there! [Speaker 2: female] [softly] Hi!"

        def translate(self, _path, *, language="English", **_k):
            return f"Translated to {language}"

        def chat_text(self, prompt, *, system="", **_k):
            assert "Translate the following speech transcript into English." in system
            assert "speaker1:" in prompt and "speaker2:" in prompt
            return "speaker1: [laughs] Hello\nspeaker2: [softly] Hi!"

        def chat_audio(self, _path, prompt, *, system="", **_k):
            return f"QA answer for: {prompt}"

    monkeypatch.setattr("h3_app.audio.serving.resolve_zonos3_server", lambda _rt: _FakeServer())

    # 1. Descriptive ASR with audio tags + speaker separation
    res = audio_transcribe.transcribe_audio(
        wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        zonos3_speaker_labels=True,
        zonos3_audio_tags=True,
        free_gpu=lambda: None,
    )
    assert res.engine == audio_transcribe.ASR_ZONOS3
    assert len(res.segments) == 2
    assert "speaker1: [laughs] Hello there!" in res.regenerable_script

    # 2. Single-call transcribe + speaker separation + audio tags + translate
    tr_res = audio_transcribe.transcribe_audio(
        wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        zonos3_speaker_labels=True,
        zonos3_audio_tags=True,
        zonos3_translate_to="English",
        free_gpu=lambda: None,
    )
    assert tr_res.language == "English"
    assert tr_res.segments[0]["translated_text"] == "[laughs] Hello"
    assert "speaker1: [laughs] Hello" in tr_res.regenerable_script

    # 3. Freeform Audio QA / Analysis
    qa = audio_transcribe.analyze_audio_zonos3(
        wav,
        "What key is the music in?",
        rt,
        free_gpu=lambda: None,
    )
    assert qa.answer == "QA answer for: What key is the music in?"
    assert qa.engine == audio_transcribe.ASR_ZONOS3


def test_zonos3_vllm_omni_payload_top_level_budget_and_gumbel_defaults(tmp_path: Path):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))
    assert srv.frames_per_second == 15.0

    zh_text = (
        "在高原雪线上走了二十年，什么古怪的地形我都见过。"
        "大家都把安全绳扣紧，顺着主索道慢慢往下探，顺便再看一眼氧气瓶的压力表。"
        "没有我的命令，谁也不准擅自离开主通道。"
    )
    budget = audio_tts.Zonos3LineSpeaker.budget(zh_text)
    assert budget >= 500  # >33s at 15 fps for 3 Chinese sentences

    payload = srv.payload(
        text=zh_text,
        reference=None,
        transcript=None,
        max_new_tokens=budget,
        sampling={"instructions": "沉稳老练的探险队长男声", "seed": 1234},
    )
    assert payload["max_new_tokens"] == budget
    assert payload["seed"] == 1234
    assert payload["instructions"] == "沉稳老练的探险队长男声"
    # Official vLLM-Omni zonos3_small.yaml defaults (temperature=1.0, top_p=1.0, top_k=-1)
    assert payload["extra_params"]["temperature"] == 1.0
    assert payload["extra_params"]["top_p"] == 1.0
    assert payload["extra_params"]["top_k"] == -1
    assert "max_new_tokens" not in payload["extra_params"]
    assert "seed" not in payload["extra_params"]

    # Short voice clone binds explicitly to [speaker:1] with official vLLM-Omni defaults
    ref_wav = _write_test_wav(tmp_path / "short_ref.wav")
    clone_payload = srv.payload(
        text="好，出发。",
        reference=ref_wav,
        transcript="参考声音。",
        max_new_tokens=200,
        sampling={},
    )
    assert clone_payload["input"] == "[speaker:1] 好，出发。"
    assert clone_payload["extra_params"]["temperature"] == 1.0
    assert clone_payload["extra_params"]["top_p"] == 1.0
    assert clone_payload["extra_params"]["top_k"] == -1
    assert clone_payload["ref_text"] == "参考声音。"

    # Existing [speaker:k] tag is not duplicated
    tagged_payload = srv.payload(
        text="[speaker:1] 收到。",
        reference=ref_wav,
        transcript="参考声音。",
        max_new_tokens=200,
        sampling={},
    )
    assert tagged_payload["input"] == "[speaker:1] 收到。"


def test_zonos3_official_sampling_presets_and_studio_instruction():
    from h3_app.audio.serving import (
        ZONOS3_STUDIO_INSTRUCTION,
        ensure_zonos3_studio_instruction,
        zonos3_sampling_params,
    )

    # map_preset=True skips Drama 3 presets and uses each backend's exact official default
    for raw_t in (0.7, 1.0, 2.0):
        z = zonos3_sampling_params(uses_vllm_omni=False, temperature=raw_t, top_p=1.0, top_k=30, cloned=True, map_preset=True)
        assert (z["temperature"], z["top_p"], z["top_k"]) == (0.75, 0.69, 80)
        v = zonos3_sampling_params(uses_vllm_omni=True, temperature=raw_t, top_p=1.0, top_k=30, cloned=True, map_preset=True)
        assert (v["temperature"], v["top_p"], v["top_k"]) == (1.0, 1.0, -1)

    # Direct /audio/#tts calls pass explicit values through without silent override
    direct_z = zonos3_sampling_params(uses_vllm_omni=False, temperature=0.75, top_p=0.69, top_k=80, cloned=True, map_preset=False)
    assert (direct_z["temperature"], direct_z["top_p"], direct_z["top_k"]) == (0.75, 0.69, 80)
    direct_v = zonos3_sampling_params(uses_vllm_omni=True, temperature=0.9, top_p=0.95, top_k=80, cloned=True, map_preset=False)
    assert (direct_v["temperature"], direct_v["top_p"], direct_v["top_k"]) == (0.9, 0.95, 80)

    # Voice design appends Zyphra's clean studio acoustic cue when none is specified
    bare = ensure_zonos3_studio_instruction("Warm middle-aged male narrator, calm cadence")
    assert ZONOS3_STUDIO_INSTRUCTION in bare
    # Preserves briefs that already describe studio or intentional acoustic environments
    already_clean = "Young female voice. Clean dry studio speech, no music or noise."
    assert ensure_zonos3_studio_instruction(already_clean) == already_clean
    intentional_env = "Gravelly male detective speaking over a crackly walkie-talkie radio"
    assert ensure_zonos3_studio_instruction(intentional_env) == intentional_env


def test_zonos3_vllm_omni_transcribe_translate_and_caption_match_official_prompts(tmp_path: Path):
    rt = _fake_runtime(tmp_path)
    wav = _write_test_wav(tmp_path / "sample.wav", rate=44100)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))

    sent_bodies: list[dict] = []

    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(_url, *, json=None, **_kwargs):
        sent_bodies.append(json)
        return _Resp()

    srv._session.post = fake_post  # type: ignore[method-assign]

    # 1. Transcribe with speaker_labels + earlier prompt -> exact trained system instructions,
    #    audio-only user turn, skip_special_tokens=False so vLLM preserves ⟨speaker:k⟩ tokens!
    srv.transcribe(wav, speaker_labels=True, prompt="Previous sentence.")
    body = sent_bodies[-1]
    assert body["chat_template_kwargs"] == {"task": "asr"}
    assert body["skip_special_tokens"] is False
    assert body["messages"][0]["role"] == "system"
    assert "Label each speaker turn as [speaker:k]." in body["messages"][0]["content"]
    assert "Earlier in this recording: “Previous sentence.”" in body["messages"][0]["content"]
    assert len(body["messages"][1]["content"]) == 1  # audio_url only, no trailing user text
    assert body["max_tokens"] <= 512  # duration-scaled cap, never runaway 8192

    # 1b. vLLM-Omni raw ⟨speaker:k⟩ / ⟨pause:k⟩ / ⟨end⟩ special tokens decode into [speaker:k] turns
    class _SpecialResp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "⟨speaker:1⟩ Hello ⟨pause:3⟩ ⟨speaker:2⟩ Hi there!⟨end⟩"}}]}

    srv._session.post = lambda *_a, **_k: _SpecialResp()  # type: ignore[method-assign]
    decoded = srv.transcribe(wav, speaker_labels=True)
    assert "[speaker:1] Hello [pause:0.65] [speaker:2] Hi there!" == decoded
    turns = parse_zonos3_transcript(decoded)
    assert len(turns) == 2 and turns[0].speaker == "speaker1" and turns[1].speaker == "speaker2"
    srv._session.post = fake_post  # type: ignore[method-assign]

    # 1c. Repetition loop guard trims runaway greedy loops cleanly
    from h3_app.audio.zonos3_script import trim_repetition_loop

    assert trim_repetition_loop("あ、そうですね。 日本人と日本人と日本人と日本人と日本人と日本人と") == "あ、そうですね。 日本人と"

    # 2. Transcribe with pauses=True -> forwards pauses in chat_template_kwargs
    srv.transcribe(wav, pauses=True)
    body_p = sent_bodies[-1]
    assert body_p["chat_template_kwargs"] == {"task": "asr", "pauses": True}

    # 3. Translate -> official task="asr" with TRANSLATE_INSTRUCTION in system, audio-only user turn
    srv.translate(wav, language="Japanese")
    body_tr = sent_bodies[-1]
    assert body_tr["chat_template_kwargs"] == {"task": "asr"}
    assert body_tr["messages"][0] == {"role": "system", "content": "Translate the speech into Japanese."}
    assert len(body_tr["messages"][1]["content"]) == 1

    # 4. Caption on zonos3-serve omits system message (server rejects system for task != "chat")
    srv_native = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_REMOTE, url="http://localhost:8098"))
    srv_native._session.post = fake_post  # type: ignore[method-assign]
    srv_native.chat_audio(wav, "Describe this clip.", system="ignored for caption", task="caption")
    body_cap = sent_bodies[-1]
    assert body_cap["task"] == "caption"
    assert all(m["role"] != "system" for m in body_cap["messages"])


def test_soundstage_cast_progress_reads_parallel_voices_target():
    from h3_ui.soundstage.controls import SOUNDSTAGE_VOICE_SLOTS
    from h3_ui.soundstage.page_adapter import CastProgress
    from h3_ui.soundstage.voices import BATCH_ENGINES
    from h3_app.drama3 import voice_design as d3_vd

    assert d3_vd.ENGINE_DRAMA3 in BATCH_ENGINES
    assert d3_vd.ENGINE_ZONOS3 in BATCH_ENGINES

    update = [None] * (3 * SOUNDSTAGE_VOICE_SLOTS) + ["Designed 2/2 speaker voices on ZONOS3-Small (vLLM-Omni)."]
    update[0:3] = ["/tmp/v0.wav", "Hello", "Voice generated."]
    update[3:6] = ["/tmp/v1.wav", "Hi there", "Voice generated."]
    progress = CastProgress.read("voices", None, update)
    assert len(progress.slots) == SOUNDSTAGE_VOICE_SLOTS
    assert progress.slots[0].audio == "/tmp/v0.wav"
    assert progress.slots[1].transcript == "Hi there"
    assert "Designed 2/2" in (progress.status or "")


def test_soundstage_batch_regenerate_multiple_speech_lines():
    from h3_ui.soundstage.generation import GenerationHandlers

    seen: dict[str, object] = {}

    class _FakeGen(GenerationHandlers):
        def _soundstage_job(self, values, progress, **kwargs):
            seen["values"] = values
            seen["kwargs"] = kwargs
            yield ("ok.wav", "Done.")

    gen = _FakeGen()
    out = list(gen.regenerate_soundstage_line(["key_a", "key_b", "key_a"], "val1"))
    assert out == [("ok.wav", "Done.")]
    assert seen["kwargs"]["regenerate"] == ("key_a", "key_b")


def test_dubbing_zonos3_pipeline_uses_clean_asr_and_forced_alignment(tmp_path: Path, monkeypatch):
    from h3_app.audio.align import WordAlignmentResult
    from h3_app.audio.transcribe import TranscriptionResult
    from h3_app.dubbing import pipeline as dub_pipeline, voices as dub_voices

    rt = _fake_runtime(tmp_path)
    src = _write_test_wav(tmp_path / "dialog.wav", seconds=6.0, rate=16000)

    seen: dict[str, object] = {}

    def fake_transcribe(source_path, _rt, **kwargs):
        seen["transcribe_kwargs"] = kwargs
        return TranscriptionResult(
            text="speaker1: こんにちは\nspeaker2: 元気ですか",
            language="Japanese",
            segments=[
                {"start": 0.0, "end": 3.0, "speaker": "speaker1", "text": "こんにちは"},
                {"start": 3.0, "end": 6.0, "speaker": "speaker2", "text": "元気ですか"},
            ],
            words=[],
            engine="zonos3_small",
        )

    def fake_align(audio_path, lines, _rt, **kwargs):
        seen["align_lines"] = list(lines)
        return WordAlignmentResult(
            duration_seconds=6.0,
            lines=[
                {"index": 0, "text": lines[0], "start": 0.4, "end": 1.9, "words": []},
                {"index": 1, "text": lines[1], "start": 2.3, "end": 4.8, "words": []},
            ],
            words=[],
        )

    def fake_translate(session, indices, request, **_kwargs):
        seen["translated_indices"] = list(indices)
        for i in indices:
            session.segments[i]["translation"] = f"ZH_{i}"
        session.save()
        if False:
            yield ""

    monkeypatch.setattr("h3_app.audio.transcribe.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("h3_app.audio.align.align_audio_words", fake_align)
    monkeypatch.setattr(dub_pipeline, "_translate", fake_translate)

    req = dub_pipeline.AnalyzeRequest(
        source=str(src),
        pipeline=dub_voices.PIPELINE_ZONOS3,
        target_language="Chinese",
        translate=True,
        separate=False,
        drama3_tags=True,
        notes="Casual YouTube tone",
    )
    events = list(dub_pipeline.analyze(req, runtime=rt, free_gpu=lambda: None))
    analysis = events[-1]
    assert isinstance(analysis, dub_pipeline.Analysis)

    # Pure diarized ASR (no translation prompt, no descriptive tags, no dubbing notes polluting ASR)
    assert seen["transcribe_kwargs"]["zonos3_speaker_labels"] is True
    assert seen["transcribe_kwargs"]["zonos3_audio_tags"] is False
    assert seen["transcribe_kwargs"]["zonos3_translate_to"] == ""
    assert seen["transcribe_kwargs"]["zonos3_instructions"] == ""
    # Forced alignment replaced fake proportional timestamps (0..3, 3..6) with real bounds
    assert seen["align_lines"] == ["こんにちは", "元気ですか"]
    segs = analysis.session.segments
    assert len(segs) == 2
    assert segs[0]["start"] == 0.4 and segs[0]["end"] == 1.9
    assert segs[1]["start"] == 2.3 and segs[1]["end"] == 4.8
    assert segs[0]["speaker"] == "speaker1" and segs[1]["speaker"] == "speaker2"
    assert segs[0]["translation"] == "ZH_0" and segs[1]["translation"] == "ZH_1"


def test_zonos3_vllm_omni_windows_long_asr_over_300s(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))

    # Build a synthetic 65s array with a quiet gap at 50s and test _split_asr_windows with window_seconds=60
    sr = 1000
    sig = np.ones(65 * sr, dtype=np.float32) * 0.5
    sig[50 * sr : 51 * sr] = 0.0
    wins = Zonos3Server._split_asr_windows(sig, sr, window_seconds=60.0)
    assert len(wins) == 2
    assert wins[0][0] == 0 and 50 * sr <= wins[0][1] <= 51 * sr
    assert wins[1] == (wins[0][1], 65 * sr)

    # End-to-end transcribe() windows a >300s WAV and passes trailing context into window 2
    wav = _write_test_wav(tmp_path / "long.wav", seconds=1.0, rate=16000)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.ZONOS3_TRANSCRIBE_WINDOW_SECONDS", 0.4)
    monkeypatch.setattr(
        Zonos3Server,
        "_split_asr_windows",
        staticmethod(lambda samples, _sr, **_k: [(0, len(samples) // 2), (len(samples) // 2, len(samples))]),
    )
    calls: list[dict] = []

    def fake_chat_audio(_path, _prompt, **kwargs):
        calls.append(kwargs)
        return f"Window {len(calls)} text."

    srv.chat_audio = fake_chat_audio  # type: ignore[method-assign]
    out = srv.transcribe(wav, speaker_labels=True)
    assert out == "Window 1 text. Window 2 text."
    assert len(calls) == 2
    assert "Label each speaker turn as [speaker:k]." in calls[0]["system"]
    assert "Earlier in this recording: “Window 1 text.”" in calls[1]["system"]


def test_zonos3_resolved_vllm_model_id_defaults_to_nvfp4_repo():
    from h3_app.audio.serving.config import (
        DEFAULT_ZONOS3_MODEL_ID,
        DEFAULT_ZONOS3_NVFP4_MODEL_ID,
        PRECISION_BF16,
    )

    nvfp4_cfg = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_NVFP4)
    assert nvfp4_cfg.resolved_vllm_model_id == DEFAULT_ZONOS3_NVFP4_MODEL_ID
    assert "garyswansrs/ZONOS3-Small-NVFP4" in nvfp4_cfg.active_model_label

    q8_cfg = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_Q8)
    assert q8_cfg.resolved_vllm_model_id == DEFAULT_ZONOS3_MODEL_ID

    bf16_cfg = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_BF16)
    assert bf16_cfg.resolved_vllm_model_id == DEFAULT_ZONOS3_MODEL_ID

    custom_cfg = Zonos3ServingSettings(
        backend=BACKEND_VLLM_OMNI,
        precision=PRECISION_NVFP4,
        model_id="/dev/shm/ZONOS3-Small-NVFP4",
    )
    assert custom_cfg.resolved_vllm_model_id == "/dev/shm/ZONOS3-Small-NVFP4"


def test_zonos3_truncated_json_salvage_and_dubbing_pipeline_option():
    from h3_app.dubbing import pipeline as dub_pipeline
    from h3_app.dubbing import voices as dub_voices

    assert dub_voices.PIPELINE_ZONOS3 in dub_voices.PIPELINES
    assert dub_voices.PIPELINE_ZONOS3 in dub_voices.SPEAKER_PIPELINES
    key = dub_pipeline._transcript_key(
        dub_pipeline.AnalyzeRequest(
            source="clip.mp4",
            pipeline=dub_voices.PIPELINE_ZONOS3,
            target_language="Chinese",
            translate=True,
            drama3_tags=True,
        )
    )
    assert isinstance(key, str) and len(key) > 8

    truncated = (
        '```json\n'
        '{"language": "ja", "segments": ['
        '{"speaker": "Speaker 1 (Female)", "source_text": "女見たでしょ。", "translated_text": "你看到女人了吧？"},'
        '{"speaker": "Speaker 2 (Male)", "source_text": "見てないよ。", "translated_text": "我没看。"},'
        '{"speaker": "'
    )
    parsed = audio_transcribe._parse_zonos3_json_segments(truncated)
    assert parsed is not None
    assert parsed["language"] == "ja"
    assert len(parsed["segments"]) == 2
    assert parsed["segments"][0]["speaker"] == "Speaker 1 (Female)"
    assert parsed["segments"][1]["translated_text"] == "我没看。"


def test_zonos3_speech_rejects_empty_or_non_wav(tmp_path: Path):
    from h3_app.drama3.serving.server import SpeechRequestError

    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))

    class _Resp:
        def __init__(self, content: bytes):
            self.status_code = 200
            self.content = content
            self.text = content.decode("utf-8", "ignore")

    srv._session.post = lambda *_a, **_k: _Resp(b"RIFF" + b"\x00" * 40)  # type: ignore[method-assign]
    with pytest.raises(SpeechRequestError) as exc1:
        srv.speech({"response_format": "wav"})
    assert exc1.value.no_audio is True

    srv._session.post = lambda *_a, **_k: _Resp(b'{"error": "bad"}' * 4)  # type: ignore[method-assign]
    with pytest.raises(SpeechRequestError) as exc2:
        srv.speech({"response_format": "wav"})
    assert exc2.value.no_audio is True


def test_zonos3_vllm_deploy_config_general_portable_patching(tmp_path: Path, monkeypatch):
    import yaml

    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_NVFP4))
    src_yaml = tmp_path / "zonos3_small_1gpu.yaml"
    src_yaml.write_text(
        "stages:\n"
        "  - stage_id: 0\n"
        "    quantization: int8_per_channel_weight_only\n"
        "    moe_backend: triton\n"
        "    gpu_memory_utilization: 0.92\n"
        "    enforce_eager: false\n"
        "    compilation_config:\n"
        "      cudagraph_mode: FULL_AND_PIECEWISE\n"
        "  - stage_id: 1\n"
        "    gpu_memory_utilization: 0.06\n"
        "platforms:\n"
        "  cuda:\n"
        "    cuda_mps: true\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("H3_ZONOS3_CUDA_MPS", raising=False)
    monkeypatch.delenv("H3_ZONOS3_NVFP4_MOE_BACKEND", raising=False)
    monkeypatch.delenv("H3_ZONOS3_GPU_MEM_UTIL", raising=False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (94000, 97800, ""))

    # 1. Pre-quantized with humming available -> humming + TRITON_ATTN + cuda_mps=false + dynamic VRAM cap
    monkeypatch.setattr(
        "h3_app.audio.serving.zonos3_client.subprocess.check_output",
        lambda *_a, **_k: json.dumps({"cfg": str(src_yaml), "has_humming": True}),
    )
    prequant_cfg = Path(srv._resolve_vllm_deploy_config(tmp_path / "python", prequantized=True))
    data = yaml.safe_load(prequant_cfg.read_text(encoding="utf-8"))
    assert data["platforms"]["cuda"]["cuda_mps"] is False
    assert "quantization" not in data["stages"][0]
    assert data["stages"][0]["moe_backend"] == "humming"
    assert data["stages"][0]["attention_config"]["backend"] == "TRITON_ATTN"
    assert 0.55 <= data["stages"][0]["gpu_memory_utilization"] <= 0.65

    # 2. Pre-quantized when humming is NOT installed -> auto-falls back to emulation
    monkeypatch.setattr(
        "h3_app.audio.serving.zonos3_client.subprocess.check_output",
        lambda *_a, **_k: json.dumps({"cfg": str(src_yaml), "has_humming": False}),
    )
    emul_cfg = Path(srv._resolve_vllm_deploy_config(tmp_path / "python", prequantized=True))
    emul_data = yaml.safe_load(emul_cfg.read_text(encoding="utf-8"))
    assert emul_data["stages"][0]["moe_backend"] == "emulation"

    # 3. Non-prequantized 1-GPU -> disables cuda_mps and caps gpu_memory_utilization to leave Stage-1 headroom
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (80000, 97800, ""))
    nomps_cfg = Path(srv._resolve_vllm_deploy_config(tmp_path / "python", prequantized=False))
    nomps_data = yaml.safe_load(nomps_cfg.read_text(encoding="utf-8"))
    assert nomps_data["platforms"]["cuda"]["cuda_mps"] is False
    assert nomps_data["stages"][0]["gpu_memory_utilization"] <= 0.76

    # 4. Eager fallback strips compilation_config
    eager_cfg = Path(srv._resolve_vllm_deploy_config(tmp_path / "python", prequantized=True, enforce_eager=True))
    eager_data = yaml.safe_load(eager_cfg.read_text(encoding="utf-8"))
    assert eager_data["stages"][0]["enforce_eager"] is True
    assert "compilation_config" not in eager_data["stages"][0]

    # 5. Explicit H3_ZONOS3_CUDA_MPS=1 opt-in preserves cuda_mps=true
    monkeypatch.setenv("H3_ZONOS3_CUDA_MPS", "1")
    optin_cfg = Path(srv._resolve_vllm_deploy_config(tmp_path / "python", prequantized=True))
    optin_data = yaml.safe_load(optin_cfg.read_text(encoding="utf-8"))
    assert optin_data["platforms"]["cuda"]["cuda_mps"] is True


def test_zonos3_vllm_root_cause_extraction_and_fallback_retry(tmp_path: Path, monkeypatch):
    import io

    # Root cause extractor skips generic orchestrator wrapper and surfaces child error
    sample_lines = [
        "INFO Started private MPS",
        "RuntimeError: Unexpected error from cudaGetDeviceCount(). Error 805: MPS client failed to connect",
        "RuntimeError: Engine core initialization failed. See root cause above.",
        "vllm_omni.engine.stage_engine_startup.LocalReplicaStartupError: LLM stage-0 replica-0 exited before READY",
        "RuntimeError: Orchestrator initialization failed: LLM stage-0 replica-0 exited before READY",
    ]
    root = Zonos3Server._extract_startup_root_cause(sample_lines)
    assert "Error 805" in root
    assert "Orchestrator initialization failed" not in root

    # Fallback classifier covers MPS, humming/MoE, OOM, and PTX/CUDAGraph
    plan_mps = Zonos3Server._vllm_startup_fallback_plan(
        "Error 805: MPS client failed to connect", prequantized=True, current_moe="humming", current_eager=False, current_gpu_scale=1.0
    )
    assert plan_mps is not None and plan_mps[1].get("force_disable_mps") is True

    plan_moe = Zonos3Server._vllm_startup_fallback_plan(
        "RuntimeError: humming fused_moe kernel failed", prequantized=True, current_moe="humming", current_eager=False, current_gpu_scale=1.0
    )
    assert plan_moe is not None and plan_moe[1].get("moe_backend_override") == "emulation"

    plan_oom = Zonos3Server._vllm_startup_fallback_plan(
        "torch.OutOfMemoryError: CUDA out of memory", prequantized=True, current_moe="humming", current_eager=False, current_gpu_scale=1.0
    )
    assert plan_oom is not None and plan_oom[1].get("enforce_eager") is True and plan_oom[1].get("gpu_util_scale", 1.0) < 1.0

    # End-to-end ensure_ready() retries automatically on humming failure and scrubs CUDA_MPS_* env vars
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_NVFP4))
    fake_model_dir = tmp_path / "models" / "zonos3_serving" / "nvfp4"
    fake_codec_dir = tmp_path / "models" / "zonos3_serving" / "zac1_hf"
    fake_model_dir.mkdir(parents=True)
    fake_codec_dir.mkdir(parents=True)
    (fake_model_dir / "config.json").write_text('{"quantization_config": {"quant_method": "compressed-tensors"}}', encoding="utf-8")

    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/stale-mps")
    monkeypatch.delenv("H3_ZONOS3_CUDA_MPS", raising=False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.is_cpu_only", lambda: False)
    monkeypatch.setattr(srv, "_ensure_vllm_venv", lambda _p: tmp_path / "vllm-venv" / "bin" / "python")
    monkeypatch.setattr(srv, "_ensure_vllm_prequant_backbone_patch", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "h3_app.audio.serving.zonos3_client.ensure_zonos3_vllm_weights_local",
        lambda *_a, **_k: (fake_model_dir, fake_codec_dir),
    )

    resolve_calls: list[dict] = []

    def fake_resolve(_py, **kwargs):
        resolve_calls.append(kwargs)
        return str(tmp_path / f"cfg_{len(resolve_calls)}.yaml")

    monkeypatch.setattr(srv, "_resolve_vllm_deploy_config", fake_resolve)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (94000, 97800, ""))
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.persist_caches", lambda: None)

    launches: list[dict] = []

    class _FailThenSucceedProc:
        def __init__(self, idx: int):
            self.pid = 30000 + idx
            self.idx = idx
            self.returncode = 1 if idx == 1 else None
            self.stdout = io.StringIO("RuntimeError: humming kernel unsupported on this GPU\n" if idx == 1 else "ready\n")

        def poll(self):
            return self.returncode

    def fake_popen(cmd, **kwargs):
        idx = len(launches) + 1
        launches.append({"cmd": cmd, "env": dict(kwargs.get("env") or {})})
        return _FailThenSucceedProc(idx)

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.subprocess.Popen", fake_popen)
    monkeypatch.setattr(srv, "healthy", lambda: len(launches) >= 2)

    srv.ensure_ready(lambda: None, evict=False)
    assert len(launches) == 2
    assert "CUDA_MPS_PIPE_DIRECTORY" not in launches[0]["env"]
    assert resolve_calls[0].get("moe_backend_override") is None
    assert resolve_calls[1].get("moe_backend_override") == "emulation"
    srv.process = None
