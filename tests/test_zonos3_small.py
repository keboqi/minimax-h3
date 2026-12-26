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
    DESCRIPTIVE_DIARIZED_ASR_PROMPT,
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


@pytest.fixture
def native_design_server(tmp_path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    settings = Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE, url="http://localhost:8098")
    server = Zonos3Server(rt, settings)
    monkeypatch.setattr(audio_tts, "load_zonos3_settings", lambda: settings)
    monkeypatch.setattr(audio_tts, "resolve_zonos3_server", lambda *_: server)
    monkeypatch.setattr(server, "ensure_ready", lambda *args, **kwargs: None)
    return rt, server


@pytest.mark.parametrize("page", ["soundstage", "audio"])
def test_native_design_retries_silent_or_truncated_mandarin(tmp_path, monkeypatch, page, native_design_server):
    from h3_app.audio import pcm
    from h3_app.audio.serving import ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION
    from h3_app.drama3 import voice_design

    rt, server = native_design_server
    text = "天刚蒙蒙亮，小镇上的早点铺就开门了。店主把刚刚蒸好的包子摆在门口，招呼来来往往的客人。远处传来了清脆的自行车铃声。"
    desc = "A warm low-mid register and clear standard Mandarin. Clean, dry studio recording."
    silent = pcm.encode_wav(np.zeros(2940, np.float32), 44100)
    short = _write_test_wav(tmp_path / "partial.wav", seconds=3.5).read_bytes()
    complete = _write_test_wav(tmp_path / "full.wav", seconds=12).read_bytes()
    import threading

    calls = []
    seen_lock = threading.Lock()
    failed_once: set[object] = set()

    def speech(payload):
        with seen_lock:
            calls.append(payload)
            seed_key = payload.get("seed", "unseeded")
            if seed_key not in failed_once:
                failed_once.add(seed_key)
                if isinstance(seed_key, int):
                    failed_once.add((seed_key + 7919) & 0x7FFFFFFF)
                return silent if page == "soundstage" else short
        return complete

    monkeypatch.setattr(server, "speech", speech)
    if page == "soundstage":
        updates = voice_design.generate_zonos3_references({0: (desc, text)}, rt, free_gpu=lambda: None)
        result, = [u for u in updates if isinstance(u, voice_design.DesignResult)]
        assert Path(result.audio).is_file() and result.transcript == text
    else:
        results = audio_vd.design_voice_candidates(
            desc, text, rt, engine=audio_vd.ENGINE_ZONOS3, count=2, free_gpu=lambda: None,
        )
        assert len(results) == 2
        assert all(c.audio_path.is_file() and c.transcript == text for c in results)
        for c in results:
            rotated = (int(c.seed) + 7919) & 0x7FFFFFFF
            assert sum(p["seed"] == c.seed for p in calls) == 1
            assert sum(p["seed"] == rotated for p in calls) == 1
    assert len(calls) == (2 if page == "soundstage" else 4)
    assert all(p["input"] == text and p["instructions"] == desc for p in calls)
    assert all("instruction_cfg" not in p for p in calls)


def test_native_design_rejects_persistent_silence(monkeypatch, native_design_server):
    from h3_app.audio import pcm
    from h3_app.audio.serving import ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION
    from h3_app.drama3 import voice_design

    rt, server = native_design_server
    calls = []
    silent = pcm.encode_wav(np.zeros(2940, np.float32), 44100)
    monkeypatch.setattr(server, "speech", lambda payload: calls.append(payload) or silent)
    updates = voice_design.generate_zonos3_references(
        {0: ("Warm narrator.", "We reached the station before sunset.")},
        rt, guidance_scale=2.0, free_gpu=lambda: None)
    result, = [u for u in updates if isinstance(u, voice_design.DesignResult)]
    assert len(calls) == 2
    assert calls[0]["instruction_cfg"] == 2.0 and "instruction_cfg" not in calls[1]
    assert not result.audio and "no speech" in result.error and "0.07s" in result.error
    assert not list(rt.output_dir.rglob("*.wav"))


def test_remote_zonos3_serve_syncs_model_id_and_retries_unreferenced_tts(tmp_path: Path, monkeypatch):
    from h3_app.audio import pcm

    rt = _fake_runtime(tmp_path)
    settings = Zonos3ServingSettings(
        backend=BACKEND_REMOTE,
        url="http://remote-zonos:8000",
        model_id="garyswansrs/ZONOS3-Small-NVFP4",
    )
    server = Zonos3Server(rt, settings)

    class _FakeGetResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(url: str, **_kwargs):
        if url.endswith("/health"):
            return _FakeGetResp(200, {"status": "ok"})
        if url.endswith("/v1/models"):
            return _FakeGetResp(200, {"object": "list", "data": [{"id": "zyphra/ZONOS3-Small"}]})
        raise AssertionError(f"unexpected GET {url}")

    monkeypatch.setattr(server._session, "get", fake_get)
    server.ensure_ready(lambda: None)
    # Upstream standalone `zonos3-serve` defaults `--model-id` to lowercase `zyphra/ZONOS3-Small`
    assert server.effective_model_id == "zyphra/ZONOS3-Small"

    monkeypatch.setattr(audio_tts, "load_zonos3_settings", lambda: settings)
    monkeypatch.setattr(audio_tts, "resolve_zonos3_server", lambda *_: server)
    silent = pcm.encode_wav(np.zeros(2940, np.float32), 44100)
    complete = _write_test_wav(tmp_path / "remote_full.wav", seconds=4.0, rate=44100).read_bytes()
    calls: list[dict] = []

    def fake_speech(payload: dict) -> bytes:
        calls.append(payload)
        if len(calls) > 1:
            return complete
        return silent

    monkeypatch.setattr(server, "speech", fake_speech)
    res = audio_tts.synthesize_single_speech(
        "The map ends here, beyond that ridge we find our own way.",
        rt,
        engine=audio_tts.ENGINE_ZONOS3,
        instructions="Whispering, close to the mic asmr speaker.",
        instruction_cfg=2.0,
        seed=17,
        align_output=False,
        free_gpu=lambda: None,
    )
    assert res.audio_path.is_file() and res.duration_seconds >= 3.5
    assert len(calls) == 2
    assert calls[0]["model"] == "zyphra/ZONOS3-Small"
    assert calls[0]["instructions"] == calls[1]["instructions"] == "Whispering, close to the mic asmr speaker."
    assert calls[0]["instruction_cfg"] == 2.0 and "instruction_cfg" not in calls[1]
    assert calls[0]["seed"] == 17 and calls[1]["seed"] == ((17 + 7919) & 0x7FFFFFFF)


def test_drama3_to_zonos3_auto_adaptation():
    raw = (
        "<phone_call> We thought the signal faded, [hushed, uneasy] "
        "<whisper>channel four wakes up</whisper> <#0.8#> [sighs] <#0.2#> "
        "还{huan2} 银行{yin2 hang2} Siobhan{SH IH0 V AO1 N}!"
    )
    adapted = adapt_drama3_text_for_zonos3(raw)
    assert "[hushed, uneasy]" in adapted
    assert "[whispering] channel four wakes up [normal voice]" in adapted
    assert "[pause:0.8]" in adapted
    assert "0.2" not in adapted
    assert "[sighs]" in adapted
    assert "[还 pronounced huán] 还" in adapted and "{huan2}" not in adapted
    assert "[银行 pronounced yín háng] 银行" in adapted and "{yin2 hang2}" not in adapted
    assert "[Siobhan pronounced shih vawn] Siobhan!" in adapted and "SH IH0" not in adapted
    assert "<phone_call>" not in adapted
    assert "<whisper>" not in adapted
    assert has_zonos3_pause_tags(adapted) is True

    plain = strip_speech_tags(raw)
    assert "[" not in plain and "<" not in plain and "{" not in plain
    assert "channel four wakes up" in plain
    assert "还银行 Siobhan!" in plain

    # Official zonos3/prompt.py: drop enclosing quotes (Chinese early-stop bug) & short literal [pause:<0.35]
    assert adapt_drama3_text_for_zonos3("“你好世界”") == "你好世界"
    assert adapt_drama3_text_for_zonos3("「テスト」 [pause:0.2]") == "テスト」" or "0.2" not in adapt_drama3_text_for_zonos3("「テスト」 [pause:0.2]")
    assert adapt_drama3_text_for_zonos3("Hello [pause:0.2] world [pause:0.5]") == "Hello world [pause:0.5]"


def test_drama3_soundstage_emotion_conversion_and_line_instructions():
    from h3_app.audio.zonos3_script import zonos3_line_instructions

    # 1. Cues stay strictly where written, and scoped <emphasis>/<stress> convert directly in place
    assert (
        adapt_drama3_text_for_zonos3("I got [bursting with excitement] <emphasis>the job</emphasis>.")
        == "I got [bursting with excitement] [emphatic] the job."
    )
    assert (
        adapt_drama3_text_for_zonos3("The one [surprised, quietly] in <emphasis>Tokyo</emphasis>?")
        == "The one [surprised, quietly] in [emphatic] Tokyo?"
    )
    assert (
        adapt_drama3_text_for_zonos3("The wind [icy calm] doesn't knock <stress>three times</stress>.")
        == "The wind [icy calm] doesn't knock [with stress] three times."
    )
    assert (
        adapt_drama3_text_for_zonos3("That is <emphasis>impossible</emphasis>!")
        == "That is [emphatic] impossible!"
    )

    # 2. Mid-line <slow>/<whisper>/<soft>/<fast>/<forceful> scopes insert a reset cue when more words follow,
    #    and omit any trailing reset when the scoped span ends the turn.
    assert (
        adapt_drama3_text_for_zonos3(
            "We shut the generators down [gravelly, uneasy] thirty years ago, <slow>girl</slow>. Whatever feeds these coils isn't <stress>mainland</stress>."
        )
        == "We shut the generators down [gravelly, uneasy] thirty years ago, [speaking slowly] girl. [normal pace] Whatever feeds these coils isn't [with stress] mainland."
    )
    assert (
        adapt_drama3_text_for_zonos3("Listen to the casing, [hushed, intense] it's <whisper>breathing</whisper> under the floor.")
        == "Listen to the casing, [hushed, intense] it's [whispering] breathing [normal voice] under the floor."
    )
    assert (
        adapt_drama3_text_for_zonos3("雨下了一整夜。陈念推开门，[hushed, uneasy] 屋里<slow>一片漆黑</slow>。")
        == "雨下了一整夜。陈念推开门，[hushed, uneasy] 屋里[speaking slowly] 一片漆黑。"
    )
    assert (
        adapt_drama3_text_for_zonos3("<phone_call> 我在桥边，[urgent, low] 别走大路。")
        == "我在桥边，[urgent, low] 别走大路。"
    )
    assert (
        adapt_drama3_text_for_zonos3("只有[tense, low] <soft>钟摆</soft>在响。")
        == "只有[tense, low] [softly] 钟摆[normal voice] 在响。"
    )

    # 3. Point-in-time audible events ([gasps], [laughs], [sighs]) stay at their exact inline position
    assert adapt_drama3_text_for_zonos3("Wait. [gasps]") == "Wait. [gasps]"
    assert adapt_drama3_text_for_zonos3("Haha [laughs] okay.") == "Haha [laughs] okay."

    # 4. Soundstage mixer DSP tags (<intimate_whisper>, <far>, <phone_call>) are stripped cleanly without injecting extra text cues
    assert adapt_drama3_text_for_zonos3("<intimate_whisper> Don't move.") == "Don't move."
    assert adapt_drama3_text_for_zonos3("Don't move.", speaker_effects=("intimate_whisper",)) == "Don't move."
    assert adapt_drama3_text_for_zonos3("Over the ridge!", speaker_effects=("far",)) == "Over the ridge!"
    assert adapt_drama3_text_for_zonos3("Hello?", speaker_effects=("phone_call",)) == "Hello?"

    # 5. Cloned turns carry empty `<system>` instructions (matching official `zonos3-serve` / Zyphra Studio `speak.ts`)
    assert zonos3_line_instructions("有人吗？") == ""
    assert zonos3_line_instructions("[bursting with excitement] I got the job.") == ""
    assert zonos3_line_instructions("Wait. [gasps]") == ""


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


def test_native_is_the_configured_default_before_gpu_detection(monkeypatch):
    from h3_app.audio.serving import config

    for key in ("H3_ZONOS3_URL", "ZYPHRA_API_URL", "H3_ZONOS3_BACKEND", "H3_ZONOS3_PRECISION", "H3_ZONOS3_MODEL_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "detect_gpu_compute_cap", lambda devices="0": None)
    cfg = config.default_zonos3_settings()
    assert (cfg.backend, cfg.precision, cfg.native_artifact) == (
        BACKEND_ZONOS3_SERVE, PRECISION_NVFP4, "Zyphra/ZONOS3-Small",
    )
    monkeypatch.setenv("H3_ZONOS3_BACKEND", "vllm_omni")
    assert config.default_zonos3_settings().backend == BACKEND_VLLM_OMNI


def test_zonos3_native_sm120_selection(monkeypatch):
    from h3_app.audio.serving import config

    monkeypatch.setattr(config.sys, "platform", "linux")
    monkeypatch.setattr(config, "detect_gpu_compute_cap", lambda devices="0": None)
    assert config.recommended_local_backend() == BACKEND_ZONOS3_SERVE
    monkeypatch.setattr(config, "detect_gpu_compute_cap", lambda devices="0": (12, 0))
    assert config.recommended_local_backend() == BACKEND_ZONOS3_SERVE
    assert config.recommended_local_backend(PRECISION_Q8) == BACKEND_VLLM_OMNI
    assert config.recommended_local_backend(devices="0,1") == BACKEND_VLLM_OMNI
    settings = Zonos3ServingSettings(model_id=config.DEFAULT_ZONOS3_NVFP4_MODEL_ID)
    assert settings.native_artifact == config.DEFAULT_ZONOS3_MODEL_ID
    assert settings.resolved_vllm_model_id == config.DEFAULT_ZONOS3_NVFP4_MODEL_ID
    monkeypatch.setattr(config, "detect_gpu_compute_cap", lambda devices="0": (8, 0))
    assert config.recommended_local_backend() == BACKEND_VLLM_OMNI


@pytest.mark.parametrize("cap", [(9, 0), (12, 0)])
@pytest.mark.parametrize("fail_first", [False, True])
def test_zonos3_ensure_ready_local_starts_and_persists_caches(tmp_path: Path, monkeypatch, cap, fail_first):
    monkeypatch.setenv("H3_ZONOS3_FAST_STARTUP", "1")
    attempts = []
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
        attempts.append((cmd[1], launched["env"]["H3_ZONOS3_FAST_STARTUP"]))
        if fail_first and len(attempts) == 1:
            return SimpleNamespace(poll=lambda: 1, returncode=1)
        return _FakeProc()

    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.is_cpu_only", lambda: False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda devices="0": cap)
    monkeypatch.setattr(srv, "_ensure_venv", lambda _p: tmp_path / "venv" / "bin" / "python")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (40960, 98304, ""))
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.subprocess.Popen", fake_popen)
    monkeypatch.setattr(srv, "healthy", lambda: True)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.persist_caches", lambda: persisted.append(True))

    srv.ensure_ready(lambda: None, evict=False)
    modes = ["1", "0"] if fail_first else ["1"]
    assert attempts == [(launched["cmd"][1], mode) for mode in modes]
    assert persisted == [True]
    assert "--precision" in launched["cmd"] and "nvfp4" in launched["cmd"]
    cmd = launched["cmd"]
    assert cmd[cmd.index("--artifact") + 1] == "Zyphra/ZONOS3-Small"
    if cap == (12, 0):
        assert Path(cmd[1]).name == "zonos3_sm120.py"
        assert Path(cmd[1]).is_file()
        assert launched["env"]["QUACK_CACHE_DIR"] == str(srv.cute_cache_dir / "sm120")
        assert launched["env"]["TRITON_CACHE_DIR"] == str(srv.cache_dir / "triton-sm120")
        assert launched["env"]["CUDA_CACHE_PATH"] == str(srv.cache_dir / "cuda-sm120")
    else:
        assert Path(cmd[1]).name == "zonos3_native.py"
        assert Path(cmd[1]).is_file()
        assert launched["env"]["QUACK_CACHE_DIR"] == str(srv.cute_cache_dir)
        assert launched["env"]["TRITON_CACHE_DIR"] == str(srv.cache_dir / "triton")
        assert launched["env"]["CUDA_CACHE_PATH"] == str(srv.cache_dir / "cuda")
    assert launched["env"]["CUDA_CACHE_MAXSIZE"] == "2147483648"
    srv.process = None


def test_zonos3_explicit_vllm_on_rtx_pro_6000_blackwell(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_NVFP4))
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
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda devices="0": (12, 0))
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


def test_zonos3_download_preserves_shared_caches_and_other_models(tmp_path, monkeypatch):
    import sys
    from h3_app.audio.serving import zonos3_client as client

    home = tmp_path / "home"
    hf = home / ".cache" / "huggingface"
    root = tmp_path / "models"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.setenv("H3_ZONOS3_MODELS", str(root))
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setenv(key, str(hf / "hub"))
    protected = [
        hf / "hub/models--Zyphra--ZONOS3-Small/native",
        hf / "hub/.locks/models--Zyphra--ZONOS3-Small/download.lock",
        hf / "xet/chunk", root / "other-model/weights",
    ]
    for path in protected:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")

    def download(local_dir, cache_dir, **kwargs):
        Path(cache_dir).mkdir()
        (Path(local_dir) / ".cache").mkdir()

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    model, codec = client.ensure_zonos3_vllm_weights_local(
        _fake_runtime(tmp_path), "test/ZONOS3-Small-NVFP4", hf_token="test", ram=False,
    )
    assert all(path.read_bytes() == b"keep" for path in protected)
    for folder in (model, codec):
        assert not (folder / ".hf_cache").exists()
        assert not (folder / ".cache").exists()


def test_selected_gpu_capability_and_mask(monkeypatch):
    from h3_app.audio.serving import config

    monkeypatch.setattr(config, "_COMPUTE_CAP_CACHE", {})
    calls = []

    def probe(cmd, *, env, **kwargs):
        ids = env["CUDA_VISIBLE_DEVICES"]
        calls.append(ids)
        return {"2": "9.0", "3": "12.0", "2,3": "9.0\n12.0"}[ids]

    monkeypatch.setattr(config.subprocess, "check_output", probe)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert config.detect_gpu_compute_cap("1") == (12, 0)
    assert config.detect_gpu_compute_cap("0") == (9, 0)
    assert config.detect_gpu_compute_cap("1") == (12, 0)
    assert config.detect_gpu_compute_cap("0,1") != (9, 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    assert config.detect_gpu_compute_cap("1") == (9, 0)
    assert calls == ["3", "2", "2,3", "2"]
    with pytest.raises(H3Error):
        config.visible_device_ids("2")


def test_native_bulk_loader_orders_streams_and_drains_on_error(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import struct
    import sys
    from unittest.mock import MagicMock
    from h3_app.audio.serving.zonos3_native import PinnedGpuBulkLoader

    header = json.dumps({"weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
    path = tmp_path / "weights.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"ab")
    events = []
    torch = MagicMock()
    torch.device.return_value.type = "cuda"
    torch.cuda.device.return_value = nullcontext()
    torch.cuda.current_stream.return_value = "allocation"
    stream = torch.cuda.Stream.return_value
    stream.wait_stream.side_effect = lambda source: events.append(("wait", source))
    stream.synchronize.side_effect = lambda: events.append("drained")
    monkeypatch.setitem(sys.modules, "torch", torch)
    loader = PinnedGpuBulkLoader(chunk_bytes=1, readers=1, slots=1)
    loader._pool.shutdown()
    loader._pool = MagicMock()
    loader._pool.submit.return_value.result.side_effect = [None, IOError("read failed")]
    torch.cuda.Event.return_value.record.side_effect = lambda _: events.append("copied")
    with pytest.raises(IOError, match="read failed"):
        loader.load_tensors_to_device(path, "cuda:0")
    assert events == [("wait", "allocation"), "copied", "drained"]


def test_native_revision_guard(monkeypatch):
    from importlib import metadata
    from h3_app.audio.serving import zonos3_native as native

    from h3_requirements import ZONOS3_REF

    assert native.FAST_STARTUP_REF == ZONOS3_REF
    dist = SimpleNamespace(read_text=lambda _: json.dumps({"vcs_info": {"commit_id": "tested"}}))
    monkeypatch.setattr(metadata, "distribution", lambda _: dist)
    assert native._matches_native_revision("tested")
    assert not native._matches_native_revision("different")
    dist.read_text = lambda _: None
    assert not native._matches_native_revision("tested")


def test_zonos3_transcribe_tags_translate_and_audio_qa(tmp_path: Path, monkeypatch):
    from h3_app.audio.align import WordAlignmentResult

    rt = _fake_runtime(tmp_path)
    wav = _write_test_wav(tmp_path / "clip.wav", seconds=2.0)

    class _FakeServer:
        label = "Remote / Cloud"

        def ensure_ready(self, *_a, **_k):
            return None

        def transcribe(self, _path, *, speaker_labels=False, pauses=False, instructions="", **_k):
            if speaker_labels:
                assert instructions == DESCRIPTIVE_DIARIZED_ASR_PROMPT
            else:
                assert instructions == DESCRIPTIVE_ASR_PROMPT
            return "[speaker:1] [laughs] Hello there! [speaker:2] [softly] Hi!"

        def translate(self, _path, *, language="English", **_k):
            return f"Translated to {language}"

        def chat_text(self, prompt, *, system="", **_k):
            assert "Translate the following speech transcript into English." in system
            assert "speaker1:" in prompt and "speaker2:" in prompt
            return "speaker1: [laughs] Hello\nspeaker2: [softly] Hi!"

        def chat_audio(self, _path, prompt, *, system="", **_k):
            return f"QA answer for: {prompt}"

    monkeypatch.setattr("h3_app.audio.serving.resolve_zonos3_server", lambda _rt: _FakeServer())

    # 1. Descriptive ASR with audio tags + speaker separation preserves speaker_labels=True
    res = audio_transcribe.transcribe_audio(
        wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        align_words=False,
        zonos3_speaker_labels=True,
        zonos3_audio_tags=True,
        free_gpu=lambda: None,
    )
    assert res.engine == audio_transcribe.ASR_ZONOS3
    assert len(res.segments) == 2
    assert res.segments[0]["speaker"] == "speaker1"
    assert res.segments[1]["speaker"] == "speaker2"
    assert "speaker1: [laughs] Hello there!" in res.regenerable_script

    # 1b. Word-level timestamps (align_words=True) populates real bounds and speaker-tagged words
    monkeypatch.setattr(
        "h3_app.audio.align.align_audio_words",
        lambda _p, lines, _rt, **_k: WordAlignmentResult(
            duration_seconds=2.0,
            lines=[
                {"index": 0, "text": lines[0], "start": 0.15, "end": 1.1, "words": [{"word": "Hello", "start": 0.15, "end": 0.6}]},
                {"index": 1, "text": lines[1], "start": 1.25, "end": 1.8, "words": [{"word": "Hi!", "start": 1.25, "end": 1.8}]},
            ],
            words=[],
        ),
    )
    aligned_res = audio_transcribe.transcribe_audio(
        wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        align_words=True,
        zonos3_speaker_labels=True,
        zonos3_audio_tags=True,
        free_gpu=lambda: None,
    )
    assert aligned_res.segments[0]["start"] == 0.15 and aligned_res.segments[0]["end"] == 1.1
    assert aligned_res.segments[1]["start"] == 1.25 and aligned_res.segments[1]["end"] == 1.8
    assert aligned_res.words[0]["speaker"] == "speaker1"
    assert aligned_res.words[1]["speaker"] == "speaker2"

    # 2. Single-call transcribe + speaker separation + audio tags + translate
    tr_res = audio_transcribe.transcribe_audio(
        wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        align_words=False,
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


def test_zonos3_vllm_omni_payload_top_level_budget_and_gumbel_defaults(tmp_path: Path, monkeypatch):
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))
    assert srv.frames_per_second == 15.0

    # SM120 only has native support for NVFP4.
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda devices="0": (12, 0))
    auto_srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE, precision=PRECISION_Q8))
    assert auto_srv.uses_vllm_omni is True
    assert auto_srv.take_engine_id == "vllm_omni:zonos3_small"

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
    # Official Zyphra ZONOS3-Small AUDIO_DEFAULT (temperature=0.75, top_p=0.69, top_k=80, repetition_penalty=2.4)
    assert payload["extra_params"]["temperature"] == 0.75
    assert payload["extra_params"]["top_p"] == 0.69
    assert payload["extra_params"]["top_k"] == 80
    assert payload["extra_params"]["repetition_penalty"] == 2.4
    assert "max_new_tokens" not in payload["extra_params"]
    assert "seed" not in payload["extra_params"]

    # Single-speaker voice clone matches official `zonos3/prompt.py` & `make_prompt_goldens.py` (`tts_refs`):
    # passes `<user> text` directly without injecting `[speaker:1]` (identical to native `zonos3-serve`).
    ref_wav = _write_test_wav(tmp_path / "short_ref.wav")
    clone_payload = srv.payload(
        text="好，出发。",
        reference=ref_wav,
        transcript="参考声音。",
        max_new_tokens=200,
        sampling={},
    )
    assert clone_payload["input"] == "好，出发。"
    assert clone_payload["extra_params"]["temperature"] == 0.75
    assert clone_payload["extra_params"]["top_p"] == 0.69
    assert clone_payload["extra_params"]["top_k"] == 80
    assert clone_payload["extra_params"]["repetition_penalty"] == 2.4
    assert clone_payload["ref_text"] == "参考声音。"

    # Safe fallback if connected to an unpatched vLLM-Omni runtime without audio repetition_penalty
    srv._vllm_audio_rep_penalty_patched = False
    unpatched_payload = srv.payload(
        text="好，出发。",
        reference=ref_wav,
        transcript="参考声音。",
        max_new_tokens=200,
        sampling={},
    )
    assert unpatched_payload["extra_params"] == {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    srv._vllm_audio_rep_penalty_patched = True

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

    # map_preset=True skips Drama 3 presets and uses Zyphra's official AUDIO_DEFAULT across both backends
    for raw_t in (0.7, 1.0, 2.0):
        z = zonos3_sampling_params(uses_vllm_omni=False, temperature=raw_t, top_p=1.0, top_k=30, cloned=True, map_preset=True)
        assert (z["temperature"], z["top_p"], z["top_k"], z["repetition_penalty"]) == (0.75, 0.69, 80, 2.4)
        v = zonos3_sampling_params(uses_vllm_omni=True, temperature=raw_t, top_p=1.0, top_k=30, cloned=True, map_preset=True)
        assert (v["temperature"], v["top_p"], v["top_k"], v["repetition_penalty"]) == (0.75, 0.69, 80, 2.4)

    # Direct /audio/#tts calls pass explicit values through without silent override
    direct_z = zonos3_sampling_params(uses_vllm_omni=False, temperature=0.75, top_p=0.69, top_k=80, cloned=True, map_preset=False)
    assert (direct_z["temperature"], direct_z["top_p"], direct_z["top_k"], direct_z["repetition_penalty"]) == (0.75, 0.69, 80, 2.4)
    direct_v = zonos3_sampling_params(
        uses_vllm_omni=True, temperature=0.9, top_p=0.95, top_k=80, repetition_penalty=2.1, cloned=True, map_preset=False
    )
    assert (direct_v["temperature"], direct_v["top_p"], direct_v["top_k"], direct_v["repetition_penalty"]) == (0.9, 0.95, 80, 2.1)

    # Voice design passes descriptions strictly as written (whitespace-normalized only)
    bare = "Warm middle-aged male narrator, calm cadence"
    assert ensure_zonos3_studio_instruction(bare) == bare
    generic_clean = "Young female voice. Clean dry studio speech, no music or noise."
    assert ensure_zonos3_studio_instruction(generic_clean) == generic_clean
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
    #    audio-only user turn, modalities=["text"], return_token_ids=True, and Stage-0 sampling_params_list!
    srv.transcribe(wav, speaker_labels=True, prompt="Previous sentence.")
    body = sent_bodies[-1]
    assert body["chat_template_kwargs"] == {"task": "asr"}
    assert body["modalities"] == ["text"]
    assert body["return_token_ids"] is True
    assert body["skip_special_tokens"] is False
    assert body["sampling_params_list"][0]["skip_special_tokens"] is False
    assert body["sampling_params_list"][0]["temperature"] == 0.0
    assert body["messages"][0]["role"] == "system"
    assert "Label each speaker turn as [speaker:k]." in body["messages"][0]["content"]
    assert "Earlier in this recording: “Previous sentence.”" in body["messages"][0]["content"]
    assert len(body["messages"][1]["content"]) == 1  # audio_url only, no trailing user text
    assert body["max_tokens"] <= 256  # official zonos3/engine.py duration-scaled cap, never runaway 8192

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

    # 1b-2. Lossless raw integer `token_ids` decoding (bypasses incremental DecodeStream CJK boundary bugs)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    fake_model_dir = tmp_path / "local_zonos3_tok"
    fake_model_dir.mkdir(parents=True)
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "<|zonos_bos|>": 2,
        "<|zonos_eos|>": 3,
        "こんにちは": 10,
        "元気ですか": 11,
        "IGNORED_AFTER_END": 12,
    }
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.save(str(fake_model_dir / "tokenizer.json"))
    srv._vllm_model_dir = fake_model_dir
    srv._local_bpe_tokenizer_checked = False

    class _TokenIdsResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "choices": [
                    {
                        "message": {"content": "corrupted fallback"},
                        "token_ids": [40975, 10, 41014, 40976, 11, 40967, 12],
                    }
                ]
            }

    srv._session.post = lambda *_a, **_k: _TokenIdsResp()  # type: ignore[method-assign]
    decoded_from_ids = srv.transcribe(wav, speaker_labels=True)
    assert decoded_from_ids == "[speaker:1] こんにちは [pause:0.65] [speaker:2] 元気ですか"
    srv._vllm_model_dir = None
    srv._local_bpe_tokenizer = None
    srv._local_bpe_tokenizer_checked = False
    srv._session.post = fake_post  # type: ignore[method-assign]

    # 1c. Repetition loop guard trims both short token loops and multi-sentence descriptive conversational loops
    from h3_app.audio.zonos3_script import trim_repetition_loop

    assert trim_repetition_loop("あ、そうですね。 日本人と日本人と日本人と日本人と日本人と日本人と") == "あ、そうですね。 日本人と"
    conversational_block = (
        " [curious, clear rising pitch] あ、ありますか？"
        " [soft, candid, slightly hesitant] あ、なんか、[brief pause] ちょっと、[slightly sheepish tone] 日本語が上手じゃないと、[slight pause] なんか、伝わらない、みたいな、[soft trailing cadence] 感じがする。"
        " [empathetic, slightly lower, knowing tone] ああ、なるほど。"
        " [earnest, clear conversational pace] で、ま、相手の国の人と話すときに、[slight emphasis] 相手の国の言葉を、[emphatic] ちゃんと話さないと、[slightly faster] 伝わらない、みたいな、[soft concluding tone] ある気がする。"
        " [bright, immediate, energetic agreement] うん、ある、ある。"
        " [animated, slightly faster pace] で、、その、相手の国の人と話すときに、[emphatic] その、日本語が上手じゃないと、[slightly higher pitch] なんか、伝わらない、みたいな、[earnest, expressive cadence] コミュニケーションが取れない、みたいな、[soft, candid drop] あるじゃないですか。"
        " [warm, validating, slightly amused tone] あー、そうですね。日本語が母国語じゃないと、[emphatic] 伝わりづらい、みたいな。"
        " [quick, light agreement] うん、ある。"
    )
    looped_descriptive = "[quick breath] 導入の会話です。" + conversational_block * 5
    trimmed_descriptive = trim_repetition_loop(looped_descriptive)
    assert len(trimmed_descriptive) < len(looped_descriptive) // 2
    assert trimmed_descriptive.count("日本語が母国語じゃないと") == 1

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

    # 2. Long multi-sentence speaker turns split cleanly at sentence boundaries BEFORE forced alignment,
    #    store speaker-tagged word timings in session transcript, and show accurate plan steps in UI.
    from h3_ui.dubbing import presenters as dub_presenters

    steps = dub_presenters.plan_steps(
        separate=True,
        separator_model="BS-Roformer",
        reuse=True,
        transcription=dub_voices.PIPELINE_ZONOS3,
        translate=True,
        translator=dub_pipeline.TRANSLATOR_HYMT,
        target_language="Chinese",
    )
    assert any(step[0] == dub_presenters.TRANSCRIPTION and "ZONOS3-Small speaker separation" in step[2] for step in steps)
    assert any(step[0] == dub_presenters.TRANSLATION and "Hy-MT2" in step[2] for step in steps)

    long_src = _write_test_wav(tmp_path / "long_dialog.wav", seconds=24.0, rate=16000)
    long_turn = (
        "海外行ったら、ほぼほぼ外国人で自分たちが外国人だから、そっちに合わせようみたいな感じになって変わるかもしれないです。"
        "逆になんか自分たちが怖がられちゃうんじゃないかなって思って、最初は少し緊張してしまうこともありますよね。"
        "でも笑顔で話しかけてもらえたら、すぐに打ち解けて楽しく話せるようになると思います。"
    )

    def fake_long_transcribe(_source_path, _rt, **_kwargs):
        return TranscriptionResult(
            text=f"speaker1: {long_turn}\nspeaker2: そうですね。",
            language="Japanese",
            segments=[
                {"start": 0.0, "end": 20.0, "speaker": "speaker1", "text": long_turn},
                {"start": 20.0, "end": 24.0, "speaker": "speaker2", "text": "そうですね。"},
            ],
            words=[],
            engine="zonos3_small",
        )

    def fake_long_align(_audio_path, lines, _rt, **_kwargs):
        assert len(lines) >= 3  # multi-sentence speaker1 turn was split before forced alignment
        entries = []
        t0 = 0.3
        for idx, ln in enumerate(lines):
            w = {"text": ln, "start": round(t0, 3), "end": round(t0 + 3.2, 3)}
            entries.append({"index": idx, "text": ln, "start": w["start"], "end": w["end"], "words": [w]})
            t0 += 3.6
        return WordAlignmentResult(duration_seconds=24.0, lines=entries, words=[e["words"][0] for e in entries])

    monkeypatch.setattr("h3_app.audio.transcribe.transcribe_audio", fake_long_transcribe)
    monkeypatch.setattr("h3_app.audio.align.align_audio_words", fake_long_align)
    req_long = dub_pipeline.AnalyzeRequest(
        source=str(long_src),
        pipeline=dub_voices.PIPELINE_ZONOS3,
        target_language="Chinese",
        translate=True,
        separate=False,
        reuse=False,
    )
    analysis_long = list(dub_pipeline.analyze(req_long, runtime=rt, free_gpu=lambda: None))[-1]
    assert isinstance(analysis_long, dub_pipeline.Analysis)
    assert len(analysis_long.session.segments) >= 3
    assert analysis_long.session.segments[0]["speaker"] == "speaker1"
    assert analysis_long.session.segments[-1]["speaker"] == "speaker2"
    stored_words = analysis_long.session.data["transcript"].get("words") or []
    assert len(stored_words) == len(analysis_long.session.segments)
    assert stored_words[0]["speaker"] == "speaker1"
    assert stored_words[-1]["speaker"] == "speaker2"

    # 3. Dubbing _synthesize with tts_engine="zonos3_small" retries failed short-ref lines using speaker's best clip
    from h3_app.drama3.serving.speech import SpokenLine

    attempt_refs: list[Path] = []
    tone_samples = np.sin(np.linspace(0, 40 * np.pi, 24000)).astype(np.float32) * 0.25
    good_wav = _write_test_wav(tmp_path / "good_take.wav", seconds=1.0, rate=24000).read_bytes()

    class _RetryZonosSpeaker:
        label = "ZONOS3-Small (vLLM-Omni)"
        take_engine_id = "vllm_omni:zonos3_small"
        settings = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI)
        server = SimpleNamespace(uses_vllm_omni=True, frames_per_second=15.0)

        def reference(self, path):
            return Path(path)

        @staticmethod
        def budget(_text):
            return 240

        def ready(self, *_a, **_k):
            return iter(())

        def speak(self, lines, **_kwargs):
            out = []
            for key, _txt, ref, _tr in lines:
                attempt_refs.append(Path(ref))
                if len(attempt_refs) == 1:
                    out.append(SpokenLine(key, b"", np.zeros(0, dtype=np.float32), 0, "noisy short reference"))
                else:
                    out.append(SpokenLine(key, good_wav, tone_samples, 24000, ""))
            yield out

    monkeypatch.setattr("h3_app.audio.tts.create_line_speaker", lambda *_a, **_k: _RetryZonosSpeaker())
    monkeypatch.setattr(dub_pipeline.tools, "stop", lambda: None)
    # Give line 0 a short 2.1s noisy clip and line 1 (same speaker1) a clean 5.0s clip so Pass 1 retries with line 1's clip
    analysis_long.session.segments[0]["start"], analysis_long.session.segments[0]["end"] = 0.0, 2.1
    analysis_long.session.segments[1]["start"], analysis_long.session.segments[1]["end"] = 4.0, 9.0
    analysis_long.session.save()
    planned = dub_pipeline._plan(analysis_long.session, [0], dub_pipeline.VOICE_LINE, rt)
    list(
        dub_pipeline._synthesize(
            planned,
            dub_pipeline.DubRequest(analysis_long.session.id, tts_engine="zonos3_small"),
            analysis_long.session,
            runtime=rt,
            free_gpu=lambda: None,
        )
    )
    assert len(attempt_refs) == 2
    assert attempt_refs[0] != attempt_refs[1]
    assert planned[0].take is not None and len(planned[0].take) > 0
    assert planned[0].note == ""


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


def test_zonos3_vllm_official_audio_sampling_patch_parity(tmp_path: Path):
    import torch

    omni_root = tmp_path / "vllm_omni"
    adapter_p = omni_root / "entrypoints" / "openai" / "tts_adapters" / "zonos3_small.py"
    sampling_p = omni_root / "model_executor" / "models" / "zonos3_small" / "sampling.py"
    model_p = omni_root / "model_executor" / "models" / "zonos3_small" / "zonos3_model.py"
    state_p = omni_root / "model_executor" / "models" / "zonos3_small" / "model_state.py"
    for p in (adapter_p, sampling_p, model_p, state_p):
        p.parent.mkdir(parents=True, exist_ok=True)

    adapter_p.write_text(
        'import math\n'
        'class Zonos3SmallTTSAdapter:\n'
        '    def _validate_sampling(self, extra):\n'
        '        top_k = extra.get("top_k")\n'
        '        if top_k is not None and (type(top_k) is not int or top_k < -1 or top_k == 0):\n'
        '            return "extra_params.top_k must be -1 or a positive integer"\n'
        '        return None\n'
        '    def build(self, extra):\n'
        '        info = {}\n'
        '        for key in ("temperature", "top_p", "top_k"):\n'
        '            if key in extra and extra[key] is not None:\n'
        '                info[key] = extra[key]\n'
        '        return info\n',
        encoding="utf-8",
    )
    sampling_p.write_text(
        'from __future__ import annotations\n'
        'import torch\n'
        'AUDIO_EOS_TOKEN_ID = 4096\n'
        'AUDIO_PAD_TOKEN_ID = 4097\n'
        'AUDIO_VOCAB_SIZE = 4098\n'
        'LOGIT_SOFTCAP = 15.0\n'
        'NUM_CODEBOOKS = 10\n'
        'def softcap_logits(logits: torch.Tensor, cap: float = LOGIT_SOFTCAP) -> torch.Tensor:\n'
        '    return cap * torch.tanh(logits.float() / cap)\n'
        'def sample_audio_rows(\n'
        '    hidden_states: torch.Tensor,\n'
        '    audio_head_weight: torch.Tensor,\n'
        '    *,\n'
        '    force_codes: torch.Tensor,\n'
        '    allow_eoa: torch.Tensor,\n'
        '    temperature: torch.Tensor,\n'
        '    top_k: torch.Tensor,\n'
        '    top_p: torch.Tensor,\n'
        '    seeds: torch.Tensor,\n'
        '    step_counters: torch.Tensor,\n'
        '    softcap: float = LOGIT_SOFTCAP,\n'
        '    use_gumbel: bool = False,\n'
        ') -> torch.Tensor:\n'
        '    bsz = hidden_states.shape[0]\n'
        '    raw_logits = torch.nn.functional.linear(hidden_states, audio_head_weight).view(bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE)\n'
        '    logits = softcap_logits(raw_logits.view(bsz, NUM_CODEBOOKS, AUDIO_VOCAB_SIZE), softcap)\n'
        '    logits[:, :, AUDIO_PAD_TOKEN_ID] = float("-inf")\n'
        '    eoa_col = logits[:, :, AUDIO_EOS_TOKEN_ID]\n'
        '    logits[:, :, AUDIO_EOS_TOKEN_ID] = torch.where(allow_eoa, eoa_col, torch.full_like(eoa_col, float("-inf")))\n'
        '    return logits\n',
        encoding="utf-8",
    )
    model_p.write_text(
        'import torch\n'
        'AUDIO_EOS_TOKEN_ID = 4096\n'
        'class Zonos3Buffers:\n'
        '    def __init__(self, max_num_seqs: int, device: torch.device):\n'
        '        self.slot_top_p = torch.ones(max_num_seqs + 1, dtype=torch.float32, device=device)\n'
        'class Zonos3Model:\n'
        '    def step(self, buf, s_slots, steps, active, is_audio, sample_h, n_sample, use_gumbel):\n'
        '        if True:\n'
        '            audio_codes = sample_audio_rows(\n'
        '                sample_h,\n'
        '                softcap=self.config.final_logit_softcapping,\n'
        '                use_gumbel=use_gumbel,\n'
        '            )\n'
        '            buf.sampled_audio[:n_sample].copy_(audio_codes)\n',
        encoding="utf-8",
    )
    state_p.write_text(
        'import secrets\n'
        'class Zonos3ModelState:\n'
        '    def add_request(self, req_index, info, params):\n'
        '        temperature = float(info.get("temperature", getattr(params, "temperature", 1.0) if params else 1.0))\n'
        '        top_k = int(info.get("top_k", getattr(params, "top_k", -1) if params else -1))\n'
        '        top_p = float(info.get("top_p", getattr(params, "top_p", 1.0) if params else 1.0))\n'
        '        raw_seed = info.get("seed", getattr(params, "seed", None) if params else None)\n'
        '        seed = int(raw_seed) if raw_seed is not None else secrets.randbits(31)\n'
        '        self._tracks_by_slot[req_index].unfiltered_sampling = (top_k <= 0) and (top_p >= 1.0)\n'
        '\n'
        '        buf = self.step_buffers\n'
        '        buf.slot_temperature[req_index] = temperature\n'
        '        buf.slot_top_k[req_index] = top_k\n'
        '        buf.slot_top_p[req_index] = top_p\n',
        encoding="utf-8",
    )

    supported, newly_patched = Zonos3Server._apply_vllm_official_sampling_patch_to_root(omni_root)
    assert (supported, newly_patched) == (True, True)
    # Second invocation is strictly idempotent
    assert Zonos3Server._apply_vllm_official_sampling_patch_to_root(omni_root) == (True, False)

    for p in (adapter_p, sampling_p, model_p, state_p):
        compile(p.read_text(encoding="utf-8"), str(p), "exec")

    # Verify adapter validation + info forwarding
    adapter_ns: dict = {}
    exec(adapter_p.read_text(encoding="utf-8"), adapter_ns)
    adapter = adapter_ns["Zonos3SmallTTSAdapter"]()
    assert adapter._validate_sampling({"repetition_penalty": 0.0}) is not None
    assert adapter._validate_sampling({"repetition_penalty": 2.4}) is None
    assert adapter.build({"temperature": 0.75, "top_p": 0.69, "top_k": 80, "repetition_penalty": 2.4})["repetition_penalty"] == 2.4

    # Verify exact numerical parity of 96-frame x 6-codebook repetition_penalty=2.4 with Zyphra/ZONOS3-Small
    sampling_ns: dict = {}
    exec(sampling_p.read_text(encoding="utf-8"), sampling_ns)
    fn = sampling_ns["sample_audio_rows"]

    torch.manual_seed(0)
    hidden = torch.ones((1, 4), dtype=torch.float32)
    weight = torch.zeros((10 * 4098, 4), dtype=torch.float32)
    # Token 0 (checks -1 sentinel never clobbers code 0!) has positive logit; token 7 has negative logit; cb 7 unpenalized
    weight[0 * 4098 + 0, :] = 0.5   # cb 0, token 0 -> positive softcapped logit
    weight[0 * 4098 + 7, :] = -0.5  # cb 0, token 7 -> negative softcapped logit
    weight[7 * 4098 + 0, :] = 0.5   # cb 7, token 0 -> codebook >= 6 must NOT be penalized

    recent = torch.full((1, 96, 6), -1, dtype=torch.int64)
    recent[0, 0, 0] = 0
    recent[0, 5, 0] = 7
    allow_eoa = torch.ones((1, 10), dtype=torch.bool)
    force = torch.full((1, 10), -1, dtype=torch.int64)
    ones = torch.ones((1,), dtype=torch.float32)
    zeros_i = torch.zeros((1,), dtype=torch.int64)

    unpenalized = fn(
        hidden, weight, force_codes=force, allow_eoa=allow_eoa,
        temperature=ones, top_k=zeros_i, top_p=ones, seeds=zeros_i, step_counters=zeros_i,
        recent_codes=recent, repetition_penalty=torch.tensor([1.0]),
    )
    penalized = fn(
        hidden, weight, force_codes=force, allow_eoa=allow_eoa,
        temperature=ones, top_k=zeros_i, top_p=ones, seeds=zeros_i, step_counters=zeros_i,
        recent_codes=recent, repetition_penalty=torch.tensor([2.4]),
    )
    assert torch.isclose(penalized[0, 0, 0], unpenalized[0, 0, 0] / 2.4, atol=1e-6)
    assert torch.isclose(penalized[0, 0, 7], unpenalized[0, 0, 7] * 2.4, atol=1e-6)
    assert torch.isclose(penalized[0, 7, 0], unpenalized[0, 7, 0], atol=1e-6)


def test_zonos3_all_16_transcribe_option_combinations_and_align_speaker_preservation(tmp_path: Path, monkeypatch):
    import itertools
    from h3_app.audio import align as audio_align
    from h3_app.audio.align import WordAlignmentResult

    rt = _fake_runtime(tmp_path)
    wav = _write_test_wav(tmp_path / "combo.wav", seconds=4.0, rate=16000)

    call_log: list[str] = []

    class _ComboServer:
        label = "vLLM-Omni"

        def ensure_ready(self, *_a, **_k):
            return None

        def translate(self, _path, *, language="Chinese", **_k):
            call_log.append("translate")
            return f"直接翻译({language})"

        def transcribe(self, _path, *, speaker_labels=False, instructions="", **_k):
            call_log.append("transcribe")
            if speaker_labels and instructions:
                return "[speaker:1] [bright tone] こんにちは [speaker:2] [calm tone] 元気ですか"
            if speaker_labels:
                return "[speaker:1] こんにちは [speaker:2] 元気ですか"
            if instructions:
                # Even if descriptive ASR emitted a stray [speaker:1], speaker_labels=False must strip it
                return "[speaker:1] [bright tone] こんにちは [calm tone] 元気ですか"
            return "こんにちは 元気ですか"

        def chat_text(self, prompt, *, system="", **_k):
            call_log.append("chat_text")
            lines = [ln for ln in prompt.splitlines() if ln.strip()]
            if len(lines) == 2:
                # Simulate model translating speaker prefix into Chinese ("说话人1：") so we verify
                # speaker separation from Step 1 is NEVER overwritten by chat_text formatting!
                has_tag = "[" in prompt
                if has_tag:
                    return "1. 说话人1：[bright tone] 你好\n2. 说话人2：[calm tone] 你好吗"
                return "1. 说话人1：你好\n2. 说话人2：你好吗"
            has_tag = "[" in prompt
            return "[bright tone] 你好 [calm tone] 你好吗" if has_tag else "你好 你好吗"

    def fake_align_words(_audio_path, lines, _rt, **_kwargs):
        call_log.append("align_words")
        out_lines = []
        all_words = []
        t0 = 0.2
        for idx, line in enumerate(lines):
            assert "[" not in line  # tags must be stripped before forced aligner
            assert "speaker" not in line.lower()  # speaker prefixes must never be fed to forced aligner
            w = {"text": line, "start": round(t0, 3), "end": round(t0 + 1.1, 3)}
            out_lines.append({"index": idx, "text": line, "start": w["start"], "end": w["end"], "words": [w]})
            all_words.append(w)
            t0 += 1.4
        return WordAlignmentResult(duration_seconds=4.0, lines=out_lines, words=all_words)

    monkeypatch.setattr("h3_app.audio.serving.resolve_zonos3_server", lambda _rt: _ComboServer())
    monkeypatch.setattr("h3_app.audio.align.align_audio_words", fake_align_words)

    for align_w, spk, tags, tr_lang in itertools.product([False, True], [False, True], [False, True], ["", "Chinese"]):
        call_log.clear()
        res = audio_transcribe.transcribe_audio(
            wav,
            rt,
            engine=audio_transcribe.ASR_ZONOS3,
            align_words=align_w,
            zonos3_speaker_labels=spk,
            zonos3_audio_tags=tags,
            zonos3_translate_to=tr_lang,
            free_gpu=lambda: None,
        )

        if spk:
            assert len(res.segments) == 2, (align_w, spk, tags, tr_lang)
            assert [s["speaker"] for s in res.segments] == ["speaker1", "speaker2"]
        else:
            assert len(res.segments) == 1, (align_w, spk, tags, tr_lang)
            assert res.segments[0]["speaker"] == ""

        if align_w:
            assert len(res.words) == len(res.segments)
            assert res.segments[0]["start"] == 0.2 and res.segments[0]["end"] == 1.3
            assert len(res.segments[0]["words"]) == 1
            if spk:
                assert [w["speaker"] for w in res.words] == ["speaker1", "speaker2"]
            if tr_lang:
                # Translation MUST run before forced alignment so Zonos3Server is never evicted mid-call
                assert call_log.index("chat_text") < call_log.index("align_words")
        else:
            assert res.words == []

        if tags:
            assert "[" in res.segments[0]["text"]
            if tr_lang:
                assert "[" in res.segments[0]["translation"]

        if tr_lang:
            assert res.language == "Chinese"
            assert res.translated_text
            for seg in res.segments:
                assert seg.get("translation") and seg.get("translated_text") == seg.get("translation")
            if align_w or spk or tags:
                # Source text stays in original Japanese while translation is populated alongside it
                assert "こんにちは" in res.source_text
                assert "你好" in res.translated_text

    # Also verify standalone `align_audio_words` strips `speaker1:` / `[speaker:2]` prefixes and preserves speakers
    monkeypatch.undo()
    monkeypatch.setattr(
        "h3_app.dubbing.tools.run",
        lambda op, payload, *_a, **_k: {
            "language": "Japanese",
            "bounds": [(0.1, 1.2), (1.5, 2.6)],
            "words": [
                [{"text": "こんにちは", "start": 0.1, "end": 1.2}],
                [{"text": "元気ですか", "start": 1.5, "end": 2.6}],
            ],
        },
    )
    direct_aligned = audio_align.align_audio_words(
        wav,
        "speaker1: [bright tone] こんにちは\nspeaker2: [calm tone] 元気ですか",
        rt,
        refine_boundaries=False,
        free_gpu=lambda: None,
    )
    assert [ln["speaker"] for ln in direct_aligned.lines] == ["speaker1", "speaker2"]
    assert [ln["text"] for ln in direct_aligned.lines] == ["こんにちは", "元気ですか"]
    assert [w["speaker"] for w in direct_aligned.words] == ["speaker1", "speaker2"]


def test_zonos3_voice_design_omni_atlas_formatting_and_language_norm():
    from h3_app.audio.serving import (
        ZONOS3_STUDIO_INSTRUCTION,
        ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION,
        ensure_zonos3_studio_instruction,
        format_zonos3_voice_design_instructions,
        normalize_zonos3_language,
        zonos3_sampling_params,
    )

    # 1–3. Voice Design prompts pass through strictly as written without synthetic prompt rewriting
    qwen_brief = (
        "A female voice: late twenties, light mezzo-soprano with a slightly breathy edge, "
        "quick precise articulation, curious and a little anxious. Clean studio recording."
    )
    zh_preview = "我把送进这间侧翼的每一样东西都登记在册。每一枚硬币、每一只陶罐、每一块亚麻布碎片。"
    assert format_zonos3_voice_design_instructions(qwen_brief, preview_text=zh_preview) == qwen_brief
    ja_preview = "今朝は時間に余裕があります。出かける前に地図を見て、道を確かめておきましょう。"
    assert format_zonos3_voice_design_instructions(qwen_brief, preview_text=ja_preview) == qwen_brief
    persona = "Late-30s radio host, warm clean baritone, crisp studio diction, quiet confidence."
    assert ensure_zonos3_studio_instruction(persona) == persona
    zyphra_asmr = "Whispering, close to the mic ASMR speaker"
    assert format_zonos3_voice_design_instructions(zyphra_asmr, preview_text="The map ends here.") == zyphra_asmr
    walkie = "Gravelly male captain speaking over a crackly walkie-talkie radio"
    assert format_zonos3_voice_design_instructions(walkie, preview_text="Copy that.") == walkie

    # 4. `normalize_zonos3_language` maps to zyphra_textnorm's 43 supported codes and drops unsupported ones
    assert normalize_zonos3_language("Chinese") == "zh"
    assert normalize_zonos3_language("Mandarin") == "zh"
    assert normalize_zonos3_language("zh-CN") == "zh"
    assert normalize_zonos3_language("Norwegian") == "nb"
    assert normalize_zonos3_language("Filipino") == "tl"
    assert normalize_zonos3_language("en-US") == "en"
    assert normalize_zonos3_language("Auto") == ""
    assert normalize_zonos3_language("Cantonese") == ""
    sp = zonos3_sampling_params(uses_vllm_omni=False, language="Cantonese")
    assert "language" not in sp
    sp_zh = zonos3_sampling_params(uses_vllm_omni=False, language="Chinese")
    assert sp_zh["language"] == "zh"


def test_zonos3_voice_design_reference_conditioning_and_best_of_n_heard_as(tmp_path: Path, monkeypatch, native_design_server):
    from h3_app.audio import pcm
    from h3_app.audio.serving import ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION
    from h3_app.drama3 import voice_design

    rt, server = native_design_server
    rate = 44100

    # 1. `condition_designed_voice_samples` strips DC offset and trims leading/trailing dead air
    t = np.linspace(0.0, 2.0, int(rate * 2.0), endpoint=False, dtype=np.float32)
    voiced = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    padded_dc = np.concatenate([
        np.zeros(int(rate * 0.6), dtype=np.float32),
        voiced,
        np.zeros(int(rate * 0.8), dtype=np.float32),
    ]) + np.float32(0.05)
    conditioned = audio_vd.condition_designed_voice_samples(padded_dc, rate)
    assert len(conditioned) < len(padded_dc) - int(rate * 0.8)
    assert len(conditioned) >= rate  # preserves >= 1.0s MIN_REFERENCE_SECONDS
    assert abs(float(np.mean(conditioned))) < 1e-3

    # 2. Multi-candidate `Best of N` with Zyphra Studio `Heard as` ASR + Studio SNR picks the clean, faithful take
    preview = "We have plenty of time to walk to the station this morning and check the route on the map."
    desc = "A male voice: late thirties, warm baritone, calm steady pace. Clean studio recording."

    # Build a noisy/garbled candidate vs a clean dry studio candidate with clean phrase pauses
    seg = 0.25 * np.sin(2.0 * np.pi * 190.0 * np.linspace(0.0, 1.4, int(rate * 1.4), dtype=np.float32))
    silence_gap = np.zeros(int(rate * 0.25), dtype=np.float32)
    clean_studio_wave = np.concatenate([seg, silence_gap, seg, silence_gap, seg]).astype(np.float32)
    rng = np.random.default_rng(42)
    noisy_wave = (clean_studio_wave + 0.08 * rng.standard_normal(len(clean_studio_wave)).astype(np.float32)).astype(np.float32)

    clean_wav_bytes = pcm.encode_wav(clean_studio_wave, rate)
    noisy_wav_bytes = pcm.encode_wav(noisy_wave, rate)

    speech_calls: list[dict] = []

    def fake_speech(payload: dict) -> bytes:
        idx = len(speech_calls)
        speech_calls.append(payload)
        # First candidate returns noisy/mismatched take; second candidate returns clean faithful take
        return noisy_wav_bytes if idx == 0 else clean_wav_bytes

    def fake_transcribe(audio_path, **_kwargs) -> str:
        samples = pcm.load_audio_file(audio_path, rate, stereo=False)
        rms_env = pcm.frame_rms_envelope(samples, rate)
        quiet_floor = float(np.percentile(rms_env, 8))
        # Noisy take gets garbled ASR transcript; clean studio take matches `preview`
        if quiet_floor > 0.02:
            return "We have time station morning."
        return preview

    monkeypatch.setattr(server, "speech", fake_speech)
    monkeypatch.setattr(server, "transcribe", fake_transcribe)
    # Disable external Gemini Decision so local Zyphra Studio Heard-as + Studio-SNR Best-of-N decides
    monkeypatch.setattr("h3_app.llm.decisions.key_or_none", lambda *_a, **_k: None)

    updates = list(
        voice_design.generate_zonos3_references(
            {0: (desc, preview)},
            rt,
            languages={0: "English"},
            candidates_per_voice=2,
            parallel=2,
            free_gpu=lambda: None,
        )
    )
    res, = [u for u in updates if isinstance(u, voice_design.DesignResult)]
    assert res.audio and Path(res.audio).is_file()
    assert len(speech_calls) == 2
    assert speech_calls[0]["seed"] != speech_calls[1]["seed"]
    assert speech_calls[0]["language"] == "en"
    assert speech_calls[0]["instructions"] == desc

    # Winning file must be the clean studio take (quiet inter-phrase pause floor), and loser WAV unlinked!
    kept_wavs = list((Path(rt.output_dir) / "drama3_voices").glob("Zonos3VoiceDesign_*.wav"))
    assert len(kept_wavs) == 1
    kept_samples = pcm.load_audio_file(Path(res.audio), rate, stereo=False)
    assert float(np.percentile(pcm.frame_rms_envelope(kept_samples, rate), 8)) < 0.01

    # Also verify Audio Studio `design_voice_candidates` populates `heard_text`, `asr_similarity`, and `quality_score`
    speech_calls.clear()
    cands = audio_vd.design_voice_candidates(
        desc,
        preview,
        rt,
        engine=audio_vd.ENGINE_ZONOS3,
        language="English",
        count=2,
        free_gpu=lambda: None,
    )
    assert len(cands) == 2
    assert cands[1].asr_similarity is not None and cands[0].asr_similarity is not None
    assert cands[1].asr_similarity > cands[0].asr_similarity
    assert cands[1].quality_score > cands[0].quality_score


def test_zonos3_transcript_backchannels_leading_text_cjk_stripping_and_dubbing_split():
    from h3_app.audio.zonos3_script import (
        infer_transcript_language,
        parse_zonos3_transcript,
        strip_speech_tags,
    )
    from h3_app.dubbing.pipeline import _split_zonos3_dubbing_turn

    # 1. CJK tag stripping closes inter-character gaps without splitting words with ASCII spaces
    assert strip_speech_tags("外国人の方を [俏皮的强调] 怖いなって [pause:0.5] 思う？") == "外国人の方を怖いなって思う？"
    assert strip_speech_tags("We leave [pause:0.5] at dawn.") == "We leave at dawn."

    # 2. `[backchannel:speaker:k]` opens a separate speaker turn (matching Studio `transcript.ts`)
    bc_turns = parse_zonos3_transcript("[speaker:1] Yes, we did. [backchannel:speaker:2] Right. [speaker:1] Let's go.")
    assert [(t.speaker, t.plain_text) for t in bc_turns] == [
        ("speaker1", "Yes, we did."),
        ("speaker2", "Right."),
        ("speaker1", "Let's go."),
    ]

    # 3. Leading opening `[tags]` before `[speaker:1]` attach to turn 1 instead of being dropped
    tagged_lead = parse_zonos3_transcript("[dramatic orchestral music] [Speaker 1: male] [loud] Honey! [Speaker 2: female] What?")
    assert len(tagged_lead) == 2
    assert "[dramatic orchestral music]" in tagged_lead[0].tagged_text
    assert tagged_lead[0].plain_text == "Honey!"
    assert tagged_lead[1].plain_text == "What?"

    # 4. Leading spoken words before `[speaker:2]` (e.g. continuation window) are preserved as `speaker1`
    spoken_lead = parse_zonos3_transcript("そうですね、確かに。 [speaker:2] なるほど！")
    assert [(t.speaker, t.plain_text) for t in spoken_lead] == [
        ("speaker1", "そうですね、確かに。"),
        ("speaker2", "なるほど！"),
    ]

    # 5. Language inference from script when `Spoken language` is Auto-detect
    assert infer_transcript_language("日本に海外の方たちが来てる") == "Japanese"
    assert infer_transcript_language("오늘 아침에는 시간이 충분합니다") == "Korean"
    assert infer_transcript_language("今天的路很安静，我们可以慢慢走") == "Chinese"
    assert infer_transcript_language("The road ahead was quiet") == "English"

    # 6. Dubbing turn splitter separates multi-sentence CJK turns (even < 90 chars) into 1-sentence cues
    ja_monologue = (
        "あ、そうですね。日本に海外の方たちがたくさん来てるじゃないですか。"
        "で、その中で外国人の方を怖いなって思うことってありますか？たまにあります。"
    )
    split_cues = _split_zonos3_dubbing_turn(0.0, 14.0, ja_monologue)
    assert [c["text"] for c in split_cues] == [
        "あ、そうですね。",
        "日本に海外の方たちがたくさん来てるじゃないですか。",
        "で、その中で外国人の方を怖いなって思うことってありますか？",
        "たまにあります。",
    ]
    assert all(len(c["text"]) <= 45 for c in split_cues)
    assert split_cues[0]["start"] == 0.0 and split_cues[-1]["end"] == 14.0
    # Tiny <=2-character interjections merge cleanly into the next sentence
    merged_interjection = _split_zonos3_dubbing_turn(0.0, 4.0, "あ。そうですね。")
    assert merged_interjection == [{"start": 0.0, "end": 4.0, "text": "あ。そうですね。"}]


def test_zonos3_asr_256_token_budget_long_translate_pauses_and_ref_asr(tmp_path: Path, monkeypatch):
    from h3_app.audio import transcribe as audio_transcribe
    from h3_app.audio.serving.zonos3_client import ZONOS3_ASR_INSTRUCTION_TOKENS

    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))

    # 1. CJK context + descriptive tags never exceeds `ZONOS3_ASR_INSTRUCTION_TOKENS = 256`
    long_cjk_ctx = " ".join(
        f"[speaker:1] [thoughtful, measured pace] なんか、自分たちが日本人だから、文化の違いを感じることもありますよね（第{i}回）。"
        for i in range(20)
    )
    used = srv._estimate_text_tokens(" Label each speaker turn as [speaker:k].") + srv._estimate_text_tokens(
        " Transcribe every word in the original language and wrap delivery, emotion, breaths, and background sounds in [square brackets]."
    )
    tail = srv._recent_context_tail(long_cjk_ctx, used_tokens=used)
    assert tail
    assert "[speaker:" not in tail and "[thoughtful" not in tail
    total_est = used + srv._estimate_text_tokens(f" Earlier in this recording: \u201c{tail}\u201d")
    assert total_est <= ZONOS3_ASR_INSTRUCTION_TOKENS

    # Huge user instructions are safely capped below 256 tokens
    huge_inst = "Spell domain terms carefully. " * 80
    capped = srv._cap_asr_instructions(huge_inst, speaker_labels=True)
    assert srv._estimate_text_tokens(" " + capped) < ZONOS3_ASR_INSTRUCTION_TOKENS - 15

    # 2. `server.translate` windows > 300 s audio and scales `max_tokens` by window duration (not 8192)
    long_wav = _write_test_wav(tmp_path / "long_speech.wav", seconds=340.0, rate=16000)
    chat_calls: list[dict] = []

    class _FakeChatResp:
        status_code = 200
        text = ""

        def __init__(self, idx: int):
            self._idx = idx

        def json(self):
            return {"choices": [{"message": {"content": f"Window {self._idx} translated."}}]}

    def fake_post(url, *, json=None, **_kwargs):
        assert url.endswith("/v1/chat/completions")
        chat_calls.append(json)
        return _FakeChatResp(len(chat_calls))

    monkeypatch.setattr(srv._session, "post", fake_post)
    tr_out = srv.translate(long_wav, language="Chinese", temperature=0.0)
    assert tr_out == "Window 1 translated. Window 2 translated."
    assert len(chat_calls) == 2
    assert all(c["max_tokens"] <= 4096 for c in chat_calls)
    assert chat_calls[1]["max_tokens"] < chat_calls[0]["max_tokens"]

    # 3. `transcribe_audio` with `zonos3_pauses=True` & `zonos3_speaker_labels=False` preserves `[pause:x]`
    #    in transcript text while stripping it for forced word alignment, and auto-detects language!
    short_wav = _write_test_wav(tmp_path / "short.wav", seconds=3.0, rate=16000)
    monkeypatch.setattr(srv, "ensure_ready", lambda *_a, **_k: None)
    monkeypatch.setattr("h3_app.audio.serving.resolve_zonos3_server", lambda *_a, **_k: srv)

    seen_asr_kwargs: dict = {}

    def fake_srv_transcribe(path, **kwargs):
        seen_asr_kwargs.update(kwargs)
        return "今朝は静かです。[pause:0.65] 地図を見ましょう。"

    monkeypatch.setattr(srv, "transcribe", fake_srv_transcribe)
    aligned_inputs: list = []

    def fake_align(audio_p, lines, runtime, **kwargs):
        aligned_inputs.append((lines, kwargs.get("language")))
        from types import SimpleNamespace

        return SimpleNamespace(
            lines=[{"start": 0.1, "end": 2.8, "text": lines[0], "words": [{"text": "今朝", "start": 0.1, "end": 0.5}]}],
            words=[{"text": "今朝", "start": 0.1, "end": 0.5}],
        )

    monkeypatch.setattr("h3_app.audio.align.align_audio_words", fake_align)
    res_pauses = audio_transcribe.transcribe_audio(
        short_wav,
        rt,
        engine=audio_transcribe.ASR_ZONOS3,
        language="",
        align_words=True,
        zonos3_speaker_labels=False,
        zonos3_pauses=True,
        zonos3_context="前の会話の続き",
        free_gpu=lambda: None,
    )
    assert seen_asr_kwargs["speaker_labels"] is False
    assert seen_asr_kwargs["pauses"] is True
    assert seen_asr_kwargs["prompt"] == "前の会話の続き"
    assert "[pause:0.65]" in res_pauses.text
    assert res_pauses.language == "Japanese"
    assert aligned_inputs == [(["今朝は静かです。地図を見ましょう。"], "Japanese")]

    # 4. `transcribe_reference_clip(..., prefer_zonos3=True)` uses ZONOS3-Small directly without Qwen3-ASR
    monkeypatch.setattr(
        "h3_app.dubbing.tools.run",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not invoke dub_tools Qwen3-ASR")),
    )
    ref_text = audio_transcribe.transcribe_reference_clip(
        short_wav,
        rt,
        prefer_zonos3=True,
        free_gpu=lambda: None,
    )
    assert ref_text == "今朝は静かです。地図を見ましょう。"

    # 5. `/audio/api/analyze` defaults to greedy `temperature=0.0`, `max_tokens=4096`, and supports `/interrupt`,
    #    and `/audio/api/transcribe` wires `zonos3_pauses`, `zonos3_context`, and `zonos3_instructions`.
    import threading
    import time
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_app.jobs import JOBS
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.audio import AudioPageServices, AudioPageState, install_audio_page

    prev_store = JOBS.store
    store = WorkspaceStore(tmp_path / "ws_routes")
    JOBS.store = store
    try:
        interrupt_families: list[str] = []
        app = FastAPI()
        install_owner_cookie(app, store)
        pages = AudioPageState(AudioPageServices(
            root=lambda: tmp_path / "audio_state",
            runtime=lambda: rt,
            free_gpu=lambda: None,
            interrupt=lambda _sess, *, family, job_id: (interrupt_families.append(family), "Interrupted.")[1],
        ))
        install_audio_page(app, pages=pages)
        client = TestClient(app)

        html = client.get("/audio/").text
        for elem_id in ("tr-zonos3-pauses", "tr-zonos3-context", "tr-zonos3-instructions"):
            assert elem_id in html

        analyze_calls: list[dict] = []
        hold_analyze = threading.Event()
        entered_analyze = threading.Event()

        def fake_chat_audio(audio_p, prompt, **kwargs):
            analyze_calls.append({"audio": str(audio_p), "prompt": prompt, **kwargs})
            entered_analyze.set()
            hold_analyze.wait(timeout=2.0)
            return "Two speakers in a quiet room."

        monkeypatch.setattr(srv, "chat_audio", fake_chat_audio)
        public_wav = _write_test_wav(Path(rt.output_dir) / "qa_short.wav", seconds=2.0, rate=16000)
        resp = client.post(
            "/audio/api/analyze",
            json={"source_path": str(public_wav), "question": "Describe the acoustics."},
        )
        assert resp.status_code == 200
        run_id = resp.json()["run"]["id"]
        assert entered_analyze.wait(timeout=2.0)
        # Verify `/interrupt` resolves `"analyze" -> "zonos3_small"` without KeyError while active
        stop_resp = client.post(f"/audio/api/runs/analyze/{run_id}/interrupt")
        assert stop_resp.status_code == 200
        assert "zonos3_small" in interrupt_families
        hold_analyze.set()
        for _ in range(50):
            poll = client.get(f"/audio/api/runs/analyze/{run_id}").json()["run"]
            if poll["done"]:
                break
            time.sleep(0.02)
        assert len(analyze_calls) == 1
        assert analyze_calls[0]["temperature"] == 0.0
        assert analyze_calls[0]["max_tokens"] == 4096

        # Also verify completed run payload when un-interrupted
        resp2 = client.post(
            "/audio/api/analyze",
            json={"source_path": str(public_wav), "question": "Describe the speakers."},
        )
        assert resp2.status_code == 200
        run_id2 = resp2.json()["run"]["id"]
        for _ in range(50):
            poll = client.get(f"/audio/api/runs/analyze/{run_id2}").json()["run"]
            if poll["done"]:
                assert poll.get("error") is None
                assert poll["payload"]["answer"] == "Two speakers in a quiet room."
                break
            time.sleep(0.02)

        route_tr_kwargs: dict = {}

        def fake_route_transcribe(audio_p, _rt, **kwargs):
            route_tr_kwargs.update(kwargs)
            return audio_transcribe.TranscriptionResult(
                text="テスト [pause:0.5] 成功",
                language="Japanese",
                segments=[{"start": 0.0, "end": 1.0, "text": "テスト [pause:0.5] 成功", "speaker": ""}],
                words=[],
                engine="zonos3_small",
            )

        monkeypatch.setattr("h3_app.audio.transcribe.transcribe_audio", fake_route_transcribe)
        tr_resp = client.post(
            "/audio/api/transcribe",
            json={
                "source_path": str(public_wav),
                "engine": "zonos3_small",
                "zonos3_speaker_labels": False,
                "zonos3_pauses": True,
                "zonos3_context": "用語集: ZONOS3",
                "zonos3_instructions": "Spell ZONOS3 in uppercase.",
            },
        )
        assert tr_resp.status_code == 200
        tr_id = tr_resp.json()["run"]["id"]
        for _ in range(50):
            poll = client.get(f"/audio/api/runs/transcribe/{tr_id}").json()["run"]
            if poll["done"]:
                assert poll.get("error") is None
                break
            time.sleep(0.02)
        assert route_tr_kwargs["zonos3_speaker_labels"] is False
        assert route_tr_kwargs["zonos3_pauses"] is True
        assert route_tr_kwargs["zonos3_context"] == "用語集: ZONOS3"
        assert route_tr_kwargs["zonos3_instructions"] == "Spell ZONOS3 in uppercase."
    finally:
        JOBS.store = prev_store


def test_zonos3_vllm_omni_and_native_serve_parity_across_voice_design_clone_and_transcribe(
    tmp_path: Path, monkeypatch
):
    from h3_app.audio import pcm as audio_pcm
    from h3_app.audio import transcribe as audio_transcribe
    from h3_app.audio import tts as audio_tts
    from h3_app.audio import voice_design as audio_vd
    from h3_app.audio.serving import (
        BACKEND_REMOTE,
        BACKEND_VLLM_OMNI,
        BACKEND_ZONOS3_SERVE,
        PRECISION_NVFP4,
        PRECISION_Q8,
        Zonos3Server,
        Zonos3ServingSettings,
    )
    from h3_app.drama3 import voice_design as drama3_vd

    rt = _fake_runtime(tmp_path)
    rate = 44100

    # Symmetric model_id resolution when switching precision/backends
    s_nvfp4 = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_NVFP4, model_id="garyswansrs/ZONOS3-Small-NVFP4")
    s_q8 = Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI, precision=PRECISION_Q8, model_id="garyswansrs/ZONOS3-Small-NVFP4")
    assert s_nvfp4.resolved_vllm_model_id == "garyswansrs/ZONOS3-Small-NVFP4"
    assert s_q8.resolved_vllm_model_id == "Zyphra/ZONOS3-Small"
    assert s_nvfp4.native_artifact == "Zyphra/ZONOS3-Small"

    # Reference staging normalizes < 1.0 s short clips and > 30.0 s long clips into [1.05 s, 30.0 s] WAVs
    srv_stage = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_VLLM_OMNI))
    tiny_ref = _write_test_wav(tmp_path / "tiny_0p4s.wav", seconds=0.40, rate=16000)
    huge_ref = _write_test_wav(tmp_path / "huge_36s.wav", seconds=36.0, rate=16000)
    staged_tiny = srv_stage.stage_reference(tiny_ref)
    staged_huge = srv_stage.stage_reference(huge_ref)
    assert 1.04 <= srv_stage._probe_audio_duration(staged_tiny) <= 1.10
    assert 29.9 <= srv_stage._probe_audio_duration(staged_huge) <= 30.05

    # Build a clean 3.5 s voiced waveform + a truncated 0.25 s waveform to verify early-stop retry on BOTH backends
    t_good = np.linspace(0.0, 3.6, int(rate * 3.6), endpoint=False, dtype=np.float32)
    good_wave = (0.24 * np.sin(2.0 * np.pi * 210.0 * t_good)).astype(np.float32)
    good_wav_bytes = audio_pcm.encode_wav(good_wave, rate)
    short_early_bytes = audio_pcm.encode_wav(good_wave[: int(rate * 0.25)], rate)

    ref_clip = _write_test_wav(tmp_path / "clean_ref.wav", seconds=3.0, rate=24000)
    asr_clip = _write_test_wav(tmp_path / "dialogue_in.wav", seconds=4.0, rate=16000)

    long_voice_desc = (
        "A female voice: late twenties, expressive clear mezzo-soprano, agile natural phrasing, "
        "crisp consonant articulation, warm conversational authority with subtle curiosity and poise, "
        + ("clean resonant chest-to-head balance across dynamic shifts, " * 7)
        + "Clean studio recording."
    )
    assert len(long_voice_desc) > 520

    for backend_mode in (BACKEND_VLLM_OMNI, BACKEND_ZONOS3_SERVE):
        cfg_mode = Zonos3ServingSettings(backend=backend_mode, precision=PRECISION_NVFP4)
        srv = Zonos3Server(rt, cfg_mode)
        srv._active_backend = backend_mode
        srv.label = "vLLM-Omni" if backend_mode == BACKEND_VLLM_OMNI else "zonos3-serve (nvfp4)"
        monkeypatch.setattr(srv, "ensure_ready", lambda *_a, **_k: None)
        monkeypatch.setattr(audio_tts, "load_zonos3_settings", lambda _c=cfg_mode: _c)
        monkeypatch.setattr(audio_tts, "resolve_zonos3_server", lambda *_a, _s=srv, **_k: _s)
        monkeypatch.setattr("h3_app.audio.serving.resolve_zonos3_server", lambda *_a, _s=srv, **_k: _s)
        monkeypatch.setattr("h3_app.llm.decisions.key_or_none", lambda *_a, **_k: None)

        speech_bodies: list[dict] = []
        voice_uploads: list[str] = []
        chat_bodies: list[dict] = []
        asr_forms: list[dict] = []
        fail_first_design = [True]
        stale_voice_once = [backend_mode == BACKEND_ZONOS3_SERVE]

        class _FakeHTTPResp:
            def __init__(self, status_code: int, content: bytes = b"", json_data: dict | None = None, ctype: str = "application/json"):
                self.status_code = status_code
                self.content = content
                self._json = json_data or {}
                self.headers = {"Content-Type": ctype}
                self.text = content.decode("utf-8", errors="replace") if content and ctype != "audio/wav" else json_str(self._json)

            def json(self):
                return self._json

        def json_str(d: dict) -> str:
            import json as _j
            return _j.dumps(d, ensure_ascii=False)

        def fake_post(url: str, *, json=None, data=None, files=None, **_kwargs):
            if url.endswith("/v1/audio/voices"):
                assert backend_mode == BACKEND_ZONOS3_SERVE
                vname = str((data or {}).get("name") or "")
                voice_uploads.append(vname)
                return _FakeHTTPResp(200, json_data={"name": vname, "created_at": 1, "duration_s": 3.0})

            if url.endswith("/v1/audio/speech"):
                assert isinstance(json, dict)
                speech_bodies.append(dict(json))
                # Verify backend wire contract strictly matches official server schemas!
                if backend_mode == BACKEND_VLLM_OMNI:
                    assert "extra_params" in json
                    assert len(str(json.get("instructions") or "")) <= 500
                    for forbidden_cfg in ("reference_cfg", "instruction_cfg", "tag_cfg"):
                        assert forbidden_cfg not in json
                else:
                    assert "extra_params" not in json
                    if stale_voice_once[0] and str(json.get("voice") or "").startswith("h3_"):
                        stale_voice_once[0] = False
                        return _FakeHTTPResp(400, json_data={"error": {"message": f"voice '{json['voice']}' is not registered"}})

                # Simulate early-stop on 1st Voice Design attempt to verify BOTH backends retry with rotated seed & full-text cue
                is_vd = json.get("ref_audio") is None and json.get("voice") in (None, "default")
                if is_vd and fail_first_design[0]:
                    fail_first_design[0] = False
                    return _FakeHTTPResp(200, content=short_early_bytes, ctype="audio/wav")
                return _FakeHTTPResp(200, content=good_wav_bytes, ctype="audio/wav")

            if url.endswith("/v1/audio/transcriptions"):
                assert backend_mode == BACKEND_ZONOS3_SERVE
                asr_forms.append(dict(data or {}))
                if (data or {}).get("speaker_labels") == "true":
                    txt = "[speaker:1] 日本に海外の方たちが来てるじゃないですか。 [backchannel:speaker:2] そうですね。"
                else:
                    txt = "We have plenty of time to walk to the station this morning and check the route."
                return _FakeHTTPResp(200, json_data={"text": txt})

            if url.endswith("/v1/chat/completions"):
                assert isinstance(json, dict)
                chat_bodies.append(dict(json))
                if backend_mode == BACKEND_VLLM_OMNI:
                    sp0 = json["sampling_params_list"][0]
                    assert (sp0["top_p"], sp0["top_k"], sp0["repetition_penalty"]) == (1.0, -1, 1.0)
                    ct_kw = json.get("chat_template_kwargs") or {}
                    if ct_kw.get("task") == "asr":
                        sys_txt = " ".join(m["content"] for m in json["messages"] if m["role"] == "system")
                        if "Label each speaker turn" in sys_txt:
                            # Raw Stage-0 token_ids: `[speaker:1]` (40975) + BPE + `[backchannel:speaker:2]` (40997)
                            return _FakeHTTPResp(
                                200,
                                json_data={
                                    "choices": [{
                                        "message": {
                                            "content": "\u27e8speaker:1\u27e9 日本に海外の方たちが来てるじゃないですか。 \u27e8backchannel:2\u27e9 そうですね。"
                                        }
                                    }]
                                },
                            )
                        return _FakeHTTPResp(
                            200,
                            json_data={"choices": [{"message": {"content": "We have plenty of time to walk to the station this morning and check the route."}}]},
                        )
                return _FakeHTTPResp(200, json_data={"choices": [{"message": {"content": "1. 很多外国人来日本吧。\n2. 是啊。"}}]})

            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(srv._session, "post", fake_post)

        # --- A. VOICE DESIGN (with >500-char brief + enclosing quotes + early-stop seed rotation retry) ---
        quoted_preview = "“We have plenty of time to walk to the station this morning and check the route.”"
        cands = audio_vd.design_voice_candidates(
            long_voice_desc,
            quoted_preview,
            rt,
            engine=audio_vd.ENGINE_ZONOS3,
            language="English",
            count=1,
            free_gpu=lambda: None,
        )
        assert len(cands) == 1 and cands[0].audio_path is not None and cands[0].audio_path.is_file()
        assert len(speech_bodies) == 2  # 1st attempt stopped at 0.25s -> retried with rotated seed & untouched instructions!
        assert not speech_bodies[0]["input"].startswith(("“", '"'))
        assert speech_bodies[0]["seed"] == cands[0].seed
        assert speech_bodies[1]["seed"] == ((int(cands[0].seed) + 7919) & 0x7FFFFFFF)
        eff_inst_0 = speech_bodies[0].get("instructions") or speech_bodies[0].get("extra_params", {}).get("instructions")
        eff_inst_1 = speech_bodies[1].get("instructions") or speech_bodies[1].get("extra_params", {}).get("instructions")
        assert eff_inst_0 == eff_inst_1 == " ".join(long_voice_desc.split()).strip()
        if backend_mode == BACKEND_VLLM_OMNI:
            assert "instructions" not in speech_bodies[0]
            assert len(speech_bodies[0]["extra_params"]["instructions"]) > 500

        # Also verify Soundstage `generate_zonos3_references` succeeds cleanly on this backend
        ss_updates = list(
            drama3_vd.generate_zonos3_references(
                {0: ("Warm male narrator, steady baritone.", quoted_preview)},
                rt,
                languages={0: "English"},
                candidates_per_voice=2,
                parallel=2,
                free_gpu=lambda: None,
            )
        )
        ss_res, = [u for u in ss_updates if isinstance(u, drama3_vd.DesignResult)]
        assert ss_res.audio and Path(ss_res.audio).is_file()

        # --- B. VOICE CLONE / SPEAK (with [pause:0.2] dropped, [pause:0.6] honored, cue kept where written, & stale-voice recovery) ---
        speech_bodies.clear()
        clone_res = audio_tts.synthesize_single_speech(
            "“Wait, [hushed, tense] listen closely [pause:0.2] [pause:0.6] do you hear that?”",
            rt,
            engine=audio_tts.ENGINE_ZONOS3,
            reference_audio=tiny_ref,  # <1.0s clip staged safely to >=1.05s WAV!
            reference_transcript="Reference words.",
            language="English",
            free_gpu=lambda: None,
        )
        assert clone_res.audio_path.is_file() and clone_res.duration_seconds > 1.0
        sent_clone = speech_bodies[-1]
        assert not sent_clone["input"].startswith("[speaker:1]")
        assert sent_clone["input"].startswith("Wait, [hushed, tense] listen closely")
        assert "instructions" not in sent_clone and "instructions" not in (sent_clone.get("extra_params") or {})
        assert "[pause:0.2]" not in sent_clone["input"]
        assert "[pause:0.6]" in sent_clone["input"]
        if backend_mode == BACKEND_VLLM_OMNI:
            assert sent_clone["extra_params"]["pauses"] is True
            assert sent_clone["ref_audio"].startswith("data:audio/wav;base64,")
        else:
            assert sent_clone["pauses"] is True
            assert len(voice_uploads) >= 2  # initial upload + automatic re-registration after simulated 400!

        # --- C. TRANSCRIBE (diarization + backchannels + single-call translation) ---
        tr_res = audio_transcribe.transcribe_audio(
            asr_clip,
            rt,
            engine=audio_transcribe.ASR_ZONOS3,
            align_words=False,
            zonos3_speaker_labels=True,
            zonos3_audio_tags=False,
            zonos3_translate_to="Chinese",
            free_gpu=lambda: None,
        )
        assert [s["speaker"] for s in tr_res.segments] == ["speaker1", "speaker2"]
        assert "日本に海外の方たち" in tr_res.source_text
        assert "很多外国人来日本吧" in tr_res.translated_text

    # --- D. Remote URL auto-detects remote `vLLM-Omni` (`owned_by: "vllm"`) vs remote `zonos3-serve` (`owned_by: "zyphra"`) ---
    remote_srv = Zonos3Server(
        rt,
        Zonos3ServingSettings(backend=BACKEND_REMOTE, url="http://127.0.0.1:18098"),
    )
    assert remote_srv.uses_vllm_omni is False
    monkeypatch.setattr(
        remote_srv._session,
        "get",
        lambda url, **_kw: type(
            "_R",
            (),
            {
                "status_code": 200,
                "json": lambda self: {
                    "data": [{"id": "garyswansrs/ZONOS3-Small-NVFP4", "owned_by": "vllm"}]
                },
            },
        )(),
    )
    remote_srv.ensure_ready(lambda: None)
    assert remote_srv.uses_vllm_omni is True
    assert remote_srv.effective_model_id == "garyswansrs/ZONOS3-Small-NVFP4"
    rem_payload = remote_srv.payload(text="Hello!", reference=None, transcript=None, max_new_tokens=180, sampling={})
    assert "extra_params" in rem_payload and rem_payload["model"] == "garyswansrs/ZONOS3-Small-NVFP4"


def test_zonos3_six_cast_briefs_loudness_and_clarity_stability(tmp_path: Path, monkeypatch, native_design_server):
    """Verify all 6 Blackthorn Reef cast briefs upgrade to close-miked full-bandwidth studio prompts,
    normalize extreme quiet/hot takes to uniform studio loudness, and reject muffled/fading candidates."""
    from scipy import signal as sp_signal

    from h3_app.audio import pcm
    from h3_app.audio.serving import (
        ZONOS3_STUDIO_INSTRUCTION,
        ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION,
        format_zonos3_voice_design_instructions,
    )
    from h3_app.drama3 import voice_design as drama3_vd
    from h3_app.soundstage.example_story import EXAMPLE_STORY_SPEAKERS

    rt, server = native_design_server
    rate = 44100

    # 1. Every one of the 6 Soundstage showcase cast briefs passes through strictly as written
    assert len(EXAMPLE_STORY_SPEAKERS) == 6
    for spk in EXAMPLE_STORY_SPEAKERS:
        formatted = format_zonos3_voice_design_instructions(
            spk["description"],
            preview_text=spk["preview_text"],
            language="English",
        )
        assert formatted == " ".join(spk["description"].split()).strip()

    # 2. Loudness normalization calibrates both a whisper-quiet airy take (~-30 dB) and a hot dispatch take (~-9 dB)
    #    to uniform studio active loudness (-18.0 dB ± 1.0 dB) with peaks <= -1.5 dBFS.
    def _synth_multi_harmonic_voice(amp: float, *, lowpass_hz: float | None = None, fade_second_half: float = 1.0) -> np.ndarray:
        seg_t = np.linspace(0.0, 2.5, int(rate * 2.5), endpoint=False, dtype=np.float32)
        # Rich voiced harmonics spanning fundamental (180 Hz), upper-mid formants (1.1–2.4 kHz), and crisp presence (4.2–7.2 kHz)
        seg = (
            0.55 * np.sin(2.0 * np.pi * 180.0 * seg_t)
            + 0.25 * np.sin(2.0 * np.pi * 1250.0 * seg_t)
            + 0.16 * np.sin(2.0 * np.pi * 2200.0 * seg_t)
            + 0.11 * np.sin(2.0 * np.pi * 4600.0 * seg_t)
            + 0.07 * np.sin(2.0 * np.pi * 6800.0 * seg_t)
        ).astype(np.float32)
        gap = np.zeros(int(rate * 0.22), dtype=np.float32)
        wave = np.concatenate([seg, gap, seg, gap, seg * np.float32(fade_second_half), gap, seg * np.float32(fade_second_half)])
        if lowpass_hz is not None:
            sos = sp_signal.butter(4, lowpass_hz / (0.5 * rate), btype="lowpass", output="sos")
            wave = sp_signal.sosfilt(sos, wave.astype(np.float64)).astype(np.float32)
        peak = max(float(np.max(np.abs(wave))), 1e-6)
        return (wave * np.float32(amp / peak)).astype(np.float32)

    quiet_airy = _synth_multi_harmonic_voice(0.045)   # very quiet airy take (~-30 dB)
    hot_brisk = _synth_multi_harmonic_voice(0.75)     # hot energetic take (~-6 dB)
    raw_quiet_db, _ = pcm.k_weighted_active_db(quiet_airy, rate)
    raw_hot_db, _ = pcm.k_weighted_active_db(hot_brisk, rate)
    assert raw_hot_db - raw_quiet_db > 20.0

    norm_quiet = audio_vd.condition_designed_voice_samples(quiet_airy, rate)
    norm_hot = audio_vd.condition_designed_voice_samples(hot_brisk, rate)
    cal_quiet_db, _ = pcm.k_weighted_active_db(norm_quiet, rate)
    cal_hot_db, _ = pcm.k_weighted_active_db(norm_hot, rate)
    assert abs(cal_quiet_db - audio_vd.DESIGNED_VOICE_TARGET_ACTIVE_DB) < 1.0
    assert abs(cal_hot_db - audio_vd.DESIGNED_VOICE_TARGET_ACTIVE_DB) < 1.0
    assert abs(cal_hot_db - cal_quiet_db) < 0.8
    ceiling_lin = float(10.0 ** (pcm.PEAK_CEILING_DBFS / 20.0)) + 1e-3
    assert float(np.max(np.abs(norm_quiet))) <= ceiling_lin
    assert float(np.max(np.abs(norm_hot))) <= ceiling_lin

    # 3. Full-bandwidth clarity & level-stability scoring rejects muffled narrow-band ("dispatch radio") and
    #    mid-take volume-dropout candidates in favor of a crisp full-bandwidth studio candidate — even when
    #    ASR spells "sixteen" vs "16" with slightly lower string similarity on the crisp candidate!
    vance_brief = EXAMPLE_STORY_SPEAKERS[3]["description"]
    vance_preview = EXAMPLE_STORY_SPEAKERS[3]["preview_text"]

    muffled_radio_wave = _synth_multi_harmonic_voice(0.28, lowpass_hz=2400.0)
    fading_whisper_wave = _synth_multi_harmonic_voice(0.03, fade_second_half=0.22)
    crisp_studio_wave = _synth_multi_harmonic_voice(0.28, lowpass_hz=None, fade_second_half=1.0)

    q_muffled = audio_vd.acoustic_voice_quality_score(muffled_radio_wave, rate, vance_preview)
    q_fading = audio_vd.acoustic_voice_quality_score(fading_whisper_wave, rate, vance_preview)
    q_crisp = audio_vd.acoustic_voice_quality_score(crisp_studio_wave, rate, vance_preview)
    assert q_crisp > q_muffled + 0.14, (q_crisp, q_muffled)
    assert q_crisp > q_fading + 0.14, (q_crisp, q_fading)

    import threading

    candidate_wavs = [
        pcm.encode_wav(muffled_radio_wave, rate),
        pcm.encode_wav(fading_whisper_wave, rate),
        pcm.encode_wav(crisp_studio_wave, rate),
    ]
    seed_to_slot: dict[int, int] = {}
    slot_lock = threading.Lock()
    sos_probe_hi = sp_signal.butter(4, [3800.0 / (0.5 * rate), 9500.0 / (0.5 * rate)], btype="bandpass", output="sos")

    def fake_speech(payload: dict) -> bytes:
        assert payload["instructions"] == " ".join(vance_brief.split()).strip()
        seed = int(payload["seed"])
        with slot_lock:
            slot = seed_to_slot.setdefault(seed, len(seed_to_slot) % len(candidate_wavs))
        return candidate_wavs[slot]

    def fake_transcribe(audio_path, **_kwargs) -> str:
        samples = pcm.load_audio_file(Path(audio_path), rate, stereo=False)
        hi_rms = float(np.sqrt(np.mean(sp_signal.sosfilt(sos_probe_hi, samples.astype(np.float64)) ** 2)))
        half = len(samples) // 2
        h1 = float(np.sqrt(np.mean(samples[:half].astype(np.float64) ** 2)))
        h2 = float(np.sqrt(np.mean(samples[half:].astype(np.float64) ** 2)))
        is_crisp_steady = hi_rms > 0.008 and (h2 > 0.6 * h1)
        # Muffled/fading takes match literal "sixteen"; crisp steady take writes "16" — crisp must STILL win!
        return vance_preview.replace("sixteen", "16") if is_crisp_steady else vance_preview

    monkeypatch.setattr(server, "speech", fake_speech)
    monkeypatch.setattr(server, "transcribe", fake_transcribe)
    monkeypatch.setattr("h3_app.llm.decisions.key_or_none", lambda *_a, **_k: None)

    cands = audio_vd.design_voice_candidates(
        vance_brief,
        vance_preview,
        rt,
        engine=audio_vd.ENGINE_ZONOS3,
        language="English",
        count=3,
        free_gpu=lambda: None,
    )
    assert len(cands) == 3
    assert all(c.quality_score is not None for c in cands), cands
    by_slot = {seed_to_slot[c.seed]: c for c in cands}
    assert by_slot[2].quality_score > by_slot[0].quality_score, by_slot
    assert by_slot[2].quality_score > by_slot[1].quality_score, by_slot

    # Also verify `generate_zonos3_references(..., candidates_per_voice=3)` selects the crisp normalized take
    seed_to_slot.clear()
    updates = list(
        drama3_vd.generate_zonos3_references(
            {3: (vance_brief, vance_preview)},
            rt,
            languages={3: "English"},
            candidates_per_voice=3,
            parallel=3,
            free_gpu=lambda: None,
        )
    )
    res, = [u for u in updates if isinstance(u, drama3_vd.DesignResult)]
    assert res.audio and Path(res.audio).is_file()
    won_samples = pcm.load_audio_file(Path(res.audio), rate, stereo=False)
    won_db, _ = pcm.k_weighted_active_db(won_samples, rate)
    assert abs(won_db - audio_vd.DESIGNED_VOICE_TARGET_ACTIVE_DB) < 1.0
    # Verify winner retained full-bandwidth (> 3.8 kHz) energy and steady second-half volume
    hi_energy = float(np.sqrt(np.mean(sp_signal.sosfilt(sos_probe_hi, won_samples.astype(np.float64)) ** 2)))
    assert hi_energy > 0.008
    half_w = len(won_samples) // 2
    assert float(np.sqrt(np.mean(won_samples[half_w:] ** 2))) > 0.7 * float(np.sqrt(np.mean(won_samples[:half_w] ** 2)))


def test_voice_design_auto_edge_trim_over_background_noise_and_optional_voice_isolator_v15(
    tmp_path: Path, monkeypatch, native_design_server
):
    """Verify Voice Design automatically trims long beginning/ending silence even over slight
    background noise, and optionally cleans residual noise via `inworld/voice-isolator-v1.5`."""
    from h3_app.audio import pcm
    from h3_app.drama3 import voice_design as drama3_vd
    from h3_app.dubbing import tools as dub_tools, tools_worker
    from h3_requirements import DUB_TOOLS_REQUIREMENTS

    rt, server = native_design_server
    rate = 44100

    # 1. Verify Voice Isolator worker is upgraded to `inworld/voice-isolator-v1.5` (v1.5.0)
    assert tools_worker.VOICE_ISOLATOR_REPO == "inworld/voice-isolator-v1.5"
    assert any("inworld-voice-isolation==1.5.0" in req for req in DUB_TOOLS_REQUIREMENTS)

    # 2. Auto-trim long beginning/ending silence even when slight (-36 dBFS) background hiss + edge click exist
    rng = np.random.default_rng(123)
    lead_sec, speech_sec, tail_sec = 1.4, 2.2, 1.9
    t_sp = np.linspace(0.0, speech_sec, int(rate * speech_sec), endpoint=False, dtype=np.float32)
    clean_speech = (
        0.22 * np.sin(2.0 * np.pi * 195.0 * t_sp)
        + 0.09 * np.sin(2.0 * np.pi * 1350.0 * t_sp)
        + 0.05 * np.sin(2.0 * np.pi * 4200.0 * t_sp)
    ).astype(np.float32)
    # Pause inside speech so inter-phrase noise floor is measurable during optional Voice Isolator cleaning
    clean_speech[int(rate * 1.0) : int(rate * 1.25)] = 0.0

    total_len = int(rate * (lead_sec + speech_sec + tail_sec))
    bg_hiss = (0.015 * rng.standard_normal(total_len)).astype(np.float32)  # ~-36.5 dBFS continuous background noise
    raw_noisy = bg_hiss.copy()
    sp_start = int(rate * lead_sec)
    raw_noisy[sp_start : sp_start + len(clean_speech)] += clean_speech
    # Add an isolated 15 ms codec pop near t=0.08 s — must NOT prevent leading silence trimming!
    raw_noisy[int(rate * 0.08) : int(rate * 0.095)] += np.float32(0.18)

    # Fixed `-45 dBFS / -42 dB` threshold alone (`silent_frames(..., EDGE_BELOW_PEAK_DB)`) sees zero silent frames,
    # whereas upgraded `pcm.tidy_take` and `condition_designed_voice_samples` BOTH auto-trim the noisy edges + click!
    assert not pcm.silent_frames(raw_noisy, rate, pcm.EDGE_BELOW_PEAK_DB).any()
    tidied_dur = len(pcm.tidy_take(raw_noisy, rate)) / float(rate)
    assert 2.15 <= tidied_dur <= 2.60, f"Expected ~2.36s tidied clip, got {tidied_dur:.2f}s"

    # `condition_designed_voice_samples` auto-trims BOTH the 1.4s leading hiss+click AND 1.9s trailing hiss!
    auto_trimmed = audio_vd.condition_designed_voice_samples(raw_noisy, rate)
    trimmed_dur = len(auto_trimmed) / float(rate)
    assert 2.15 <= trimmed_dur <= 2.55, f"Expected ~2.32s trimmed clip, got {trimmed_dur:.2f}s"

    # 3. Optional `isolate_voice` (`inworld/voice-isolator-v1.5`): OFF by default, ON when requested
    raw_wav_bytes = pcm.encode_wav(raw_noisy, rate)
    monkeypatch.setattr(server, "speech", lambda _payload: raw_wav_bytes)
    monkeypatch.setattr("h3_app.llm.decisions.key_or_none", lambda *_a, **_k: None)

    isolate_calls: list[dict] = []

    def fake_dub_tools_run(op: str, payload: dict, *_args, **_kwargs) -> dict:
        assert op == "isolate_voice"
        isolate_calls.append(payload)
        outs: list[str] = []
        for item in payload["clips"]:
            assert item.get("output_sample_rate") == rate
            src_wave = pcm.load_audio_file(Path(item["input"]), rate, stereo=False)
            # Simulate Inworld Voice Isolator v1.5 suppressing the stationary background hiss floor
            env = pcm.frame_rms_envelope(src_wave, rate, 0.02)
            sample_env = np.repeat(env, max(1, int(rate * 0.02)))[: len(src_wave)]
            if len(sample_env) < len(src_wave):
                sample_env = np.pad(sample_env, (0, len(src_wave) - len(sample_env)), mode="edge")
            mask = np.where(sample_env > 0.05, 1.0, 0.02).astype(np.float32)
            cleaned = (src_wave * mask).astype(np.float32)
            dst = Path(item["output"])
            pcm.write_wav(cleaned, rate, dst)
            outs.append(str(dst))
        return {"outputs": outs}

    monkeypatch.setattr(dub_tools, "run", fake_dub_tools_run)

    preview_short = "We checked the harbour tide log twice this morning."
    desc_short = "A female voice: clear mezzo-soprano, natural pace."

    # Default (`isolate_voice=False`): auto-trims edges, does NOT invoke Voice Isolator
    cands_default = audio_vd.design_voice_candidates(
        desc_short,
        preview_short,
        rt,
        engine=audio_vd.ENGINE_ZONOS3,
        count=1,
        isolate_voice=False,
        free_gpu=lambda: None,
    )
    assert len(isolate_calls) == 0
    default_wave = pcm.load_audio_file(cands_default[0].audio_path, rate, stereo=False)
    assert 2.15 <= (len(default_wave) / rate) <= 2.55

    # Explicit (`isolate_voice=True`) in Audio Studio: runs batched Voice Isolator v1.5 + re-trims + levels to -18 dB
    cands_clean = audio_vd.design_voice_candidates(
        desc_short,
        preview_short,
        rt,
        engine=audio_vd.ENGINE_ZONOS3,
        count=2,
        isolate_voice=True,
        free_gpu=lambda: None,
    )
    assert len(isolate_calls) == 1
    assert len(isolate_calls[0]["clips"]) == 2  # batched into a single worker call!
    clean_wave = pcm.load_audio_file(cands_clean[0].audio_path, rate, stereo=False)
    default_floor = float(np.percentile(pcm.frame_rms_envelope(default_wave, rate), 10))
    clean_floor = float(np.percentile(pcm.frame_rms_envelope(clean_wave, rate), 10))
    assert clean_floor < default_floor * 0.15, (clean_floor, default_floor)
    clean_db, _ = pcm.k_weighted_active_db(clean_wave, rate)
    assert abs(clean_db - audio_vd.DESIGNED_VOICE_TARGET_ACTIVE_DB) < 1.0

    # Soundstage `voice_isolation_context(True)` cleans cast voices automatically when toggled in Cast & Sounds
    isolate_calls.clear()
    with audio_vd.voice_isolation_context(True):
        ss_updates = list(
            drama3_vd.generate_zonos3_references(
                {0: (desc_short, preview_short), 1: (desc_short, preview_short)},
                rt,
                candidates_per_voice=1,
                parallel=2,
                free_gpu=lambda: None,
            )
        )
    ss_results = [u for u in ss_updates if isinstance(u, drama3_vd.DesignResult)]
    assert len(ss_results) == 2 and all(r.audio and Path(r.audio).is_file() for r in ss_results)
    assert len(isolate_calls) == 1 and len(isolate_calls[0]["clips"]) == 2


@pytest.mark.parametrize("timestamps", [True, False])
@pytest.mark.parametrize("gap,noise", [(0.025, 0.0), (0.13, 0.009)])
def test_short_clone_trims_extra_voice_in_saved_wav(
    tmp_path, monkeypatch, native_design_server, timestamps, gap, noise,
):
    from h3_app.audio import pcm, align

    runtime, server = native_design_server
    rate = 44100
    ref = _write_test_wav(tmp_path / "ref.wav")
    monkeypatch.setattr(server, "register_voice", lambda *_a, **_kw: "h3_test")
    def tone(hz, seconds):
        return 0.25 * np.sin(2 * np.pi * hz * np.arange(round(rate * seconds)) / rate)

    phrase = tone(220, 0.42)
    stray = tone(770, 0.68)
    raw = np.concatenate([phrase, np.zeros(round(rate * gap)), stray])
    raw += np.random.default_rng(88).normal(0, noise, len(raw))
    monkeypatch.setattr(server, "speech", lambda payload: pcm.encode_wav(raw, rate))
    # The aligner ends 120 ms before the sustained vowel actually finishes.
    words = [{"text": "Hi", "start": 0.0, "end": 0.30}]
    def align_clip(path, text, runtime, **kwargs):
        assert kwargs["language"] == "English"
        return align.WordAlignmentResult(len(raw) / rate, [], words)

    monkeypatch.setattr(align, "align_audio_words", align_clip)
    result = audio_tts.synthesize_single_speech(
        "Hi!", runtime, engine=audio_tts.ENGINE_ZONOS3, reference_audio=ref, reference_transcript="Voice sample.",
        language="en", align_output=timestamps, free_gpu=lambda: None,
    )
    samples, sr = pcm.decode_wav(result.audio_path.read_bytes())
    assert sr == rate
    assert 0.42 < result.duration_seconds < 0.56
    assert result.duration_seconds == round(len(samples) / sr, 3)
    assert result.words == (words if timestamps else [])
    assert np.std(samples[int(0.35 * sr):int(0.41 * sr)]) > 0.1
    assert np.max(np.abs(samples[int(0.47 * sr):])) < 0.001


def test_clone_voice_auto_trims_leading_trailing_silence_over_background_noise_and_preserves_explicit_pause_tags(
    tmp_path: Path, monkeypatch, native_design_server
) -> None:
    """Clone Voice in `/audio/#tts`, Soundstage, and Dubbing trims noisy leading/trailing dead air while preserving explicit `[pause:x]` tags."""
    from types import SimpleNamespace
    from h3_app.audio import pcm, tts as audio_tts
    from h3_app.drama3.serving import renderer as ss_renderer

    rt, server = native_design_server
    rate = 44100
    ref_wav = tmp_path / "ref_voice.wav"
    t_ref = np.linspace(0.0, 2.0, int(rate * 2.0), endpoint=False, dtype=np.float32)
    pcm.write_wav((0.18 * np.sin(2.0 * np.pi * 210.0 * t_ref)).astype(np.float32), rate, ref_wav)

    # Build a synthetic cloned utterance:
    # 1.25s leading -36.5 dBFS hiss (+ boundary-straddling 18ms click at t=0.073..0.091s)
    # + 0.90s phrase A + 1.60s mid-line pause (with -36.5 dBFS hiss) + 0.90s phrase B
    # + 1.65s trailing -36.5 dBFS hiss => raw total = 6.30s
    rng = np.random.default_rng(99)
    lead_s, phrase_s, mid_gap_s, tail_s = 1.25, 0.90, 1.60, 1.65
    total_s = lead_s + phrase_s + mid_gap_s + phrase_s + tail_s
    raw = (0.015 * rng.standard_normal(int(rate * total_s))).astype(np.float32)
    # Boundary-straddling 18 ms pop crossing frame boundary at 0.080 s
    raw[int(rate * 0.073) : int(rate * 0.091)] += np.float32(0.20)

    t_ph = np.linspace(0.0, phrase_s, int(rate * phrase_s), endpoint=False, dtype=np.float32)
    env = (0.65 + 0.35 * np.sin(2.0 * np.pi * 3.8 * t_ph)).astype(np.float32)
    phrase_wave = (
        env
        * (
            0.22 * np.sin(2.0 * np.pi * 220.0 * t_ph)
            + 0.10 * np.sin(2.0 * np.pi * 1100.0 * t_ph)
            + 0.05 * np.sin(2.0 * np.pi * 3600.0 * t_ph)
        )
    ).astype(np.float32)
    a_start = int(rate * lead_s)
    b_start = int(rate * (lead_s + phrase_s + mid_gap_s))
    raw[a_start : a_start + len(phrase_wave)] += phrase_wave
    raw[b_start : b_start + len(phrase_wave)] += phrase_wave
    raw_bytes = pcm.encode_wav(raw, rate)
    monkeypatch.setattr(server, "speech", lambda _payload: raw_bytes)

    # 1. `/audio/#tts` Clone Voice WITHOUT explicit `[pause:x]`:
    #    auto-trims 1.25s leading hiss+click AND 1.65s trailing hiss, AND shortens 1.60s accidental gap -> 0.50s (~2.46s total)
    res_plain = audio_tts.synthesize_single_speech(
        "Hold the lantern steady, the fog is rolling past the pier.",
        rt,
        engine=audio_tts.ENGINE_ZONOS3,
        reference_audio=ref_wav,
        reference_transcript="Reference voice sample.",
        free_gpu=lambda: None,
    )
    assert res_plain.audio_path.is_file()
    assert 2.25 <= res_plain.duration_seconds <= 2.75, f"Expected ~2.46s trimmed clip, got {res_plain.duration_seconds}s"

    # 2. `/audio/#tts` Clone Voice WITH explicit `[pause:1.6]`:
    #    still auto-trims 1.25s leading hiss+click AND 1.65s trailing hiss, while PRESERVING the intentional 1.60s mid-line pause (~3.56s total)
    res_paused = audio_tts.synthesize_single_speech(
        "Hold the lantern steady. [pause:1.6] The fog is rolling past the pier.",
        rt,
        engine=audio_tts.ENGINE_ZONOS3,
        reference_audio=ref_wav,
        reference_transcript="Reference voice sample.",
        free_gpu=lambda: None,
    )
    assert res_paused.audio_path.is_file()
    assert 3.30 <= res_paused.duration_seconds <= 3.85, f"Expected ~3.56s with preserved [pause:1.6], got {res_paused.duration_seconds}s"

    # 3. Soundstage `tidied_take_samples` matches the exact same edge-trim + explicit `[pause:x]` preservation
    take_plain = SimpleNamespace(samples=raw, rate=rate, chunk=SimpleNamespace(text="Hold the lantern steady."))
    take_paused = SimpleNamespace(
        samples=raw, rate=rate, chunk=SimpleNamespace(text="Hold the lantern steady. [pause:1.6] Move now.")
    )
    ss_plain_dur = len(ss_renderer.tidied_take_samples(take_plain)) / float(rate)
    ss_paused_dur = len(ss_renderer.tidied_take_samples(take_paused)) / float(rate)
    assert 2.25 <= ss_plain_dur <= 2.75
    assert 3.30 <= ss_paused_dur <= 3.85


def test_zonos3_native_cached_snapshot_resolution_hot_manifest_and_bulk_windowing(tmp_path: Path, monkeypatch):
    from h3_app.audio.serving import zonos3_native
    from h3_requirements import zonos3_install_commands

    # 1. `zonos3_install_commands` precompiles `.pyc` bytecode at install time for faster post-reboot imports
    install_cmds = zonos3_install_commands(tmp_path / "venv", "uv")
    pip_cmd = next(c for c in install_cmds if "install" in c)
    assert "--compile-bytecode" in pip_cmd

    # 2. Pure-filesystem HF Hub snapshot resolution locates a complete native `zonos3/` artifact without Hub network calls
    hub_root = tmp_path / "hf_hub"
    repo_dir = hub_root / "models--Zyphra--ZONOS3-Small"
    rev = "39209811e793187767dc8cd633aee2314c5b44ae"
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text(rev + "\n", encoding="utf-8")
    snap_zonos = repo_dir / "snapshots" / rev / "zonos3"
    snap_zonos.mkdir(parents=True)

    monkeypatch.setattr(zonos3_native, "_hf_hub_dirs", lambda: [hub_root])
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_root))
    monkeypatch.setenv("ZONOS3_CACHE", str(tmp_path / "zonos_cache"))

    for fname in (*zonos3_native.SHARED_REQUIRED_FILES, "lm_experts_nvfp4.safetensors"):
        (snap_zonos / fname).write_bytes(b"{}")
    (snap_zonos / "config.json").write_text(
        json.dumps({"model": {"wave_encoder": "wave_encoder.safetensors"}}),
        encoding="utf-8",
    )
    # Missing `wave_encoder.safetensors` declared in `config.json` -> incomplete, returns None
    assert zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small", "nvfp4") is None

    # Once `wave_encoder.safetensors` is present -> resolves exact local directory
    (snap_zonos / "wave_encoder.safetensors").write_bytes(b"0123")
    resolved = zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small", "nvfp4")
    assert resolved == snap_zonos.resolve()
    assert zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small", "q8") is None
    assert zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small", "nvfp4", revision="custom-branch") is None

    (repo_dir / "refs" / "main").write_text("incomplete", encoding="utf-8")
    assert zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small") is None
    assert zonos3_native.resolve_cached_native_dir("Zyphra/ZONOS3-Small", allow_stale=True) == resolved

    # 3. Ephemeral `/tmp` `HF_HOME` routes missing native cache downloads to persistent `cache_dir / "hf_hub"`
    rt = _fake_runtime(tmp_path)
    srv = Zonos3Server(rt, Zonos3ServingSettings(backend=BACKEND_ZONOS3_SERVE, precision=PRECISION_Q8))
    launched: dict = {}

    class _FakeProc:
        pid = 54321
        returncode = None

        def poll(self):
            return None

    monkeypatch.setenv("HF_HOME", "/tmp/ephemeral-hf")
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.sys.platform", "linux")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.is_cpu_only", lambda: False)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.detect_gpu_compute_cap", lambda devices="0": (9, 0))
    monkeypatch.setattr(srv, "_ensure_venv", lambda _p: tmp_path / "venv" / "bin" / "python")
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.gpu_memory", lambda: (70000, 81920, ""))
    monkeypatch.setattr(
        "h3_app.audio.serving.zonos3_client.subprocess.Popen",
        lambda cmd, **kw: launched.update(cmd=cmd, env=kw.get("env") or {}) or _FakeProc(),
    )
    monkeypatch.setattr(srv, "healthy", lambda: True)
    monkeypatch.setattr("h3_app.audio.serving.zonos3_client.persist_caches", lambda: None)
    srv.ensure_ready(lambda: None, evict=False)
    assert launched["env"]["HF_HUB_CACHE"] == str(srv.cache_dir / "hf_hub")
    srv.process = None

    # 4. `PinnedGpuBulkLoader.coalesce_windows` merges adjacent small tensors into 16 MiB windows and splits large tensors
    entries = [
        (1024, 4096, "t0"),
        (1024 + 4096, 8192, "t1"),
        (1024 + 12288, 20 << 20, "t2"),
    ]
    windows = zonos3_native.PinnedGpuBulkLoader.coalesce_windows(entries, chunk_bytes=16 << 20)
    assert len(windows) == 2
    w0_off, w0_len, w0_slices = windows[0]
    w1_off, w1_len, w1_slices = windows[1]
    assert w0_off == 1024 and w0_len == (16 << 20)
    assert [s[0] for s in w0_slices] == ["t0", "t1", "t2"]
    assert w1_off == 1024 + (16 << 20)
    assert w1_slices == [("t2", 0, (16 << 20) - 12288, (20 << 20) - ((16 << 20) - 12288))]
    assert w0_len + w1_len == 4096 + 8192 + (20 << 20)


