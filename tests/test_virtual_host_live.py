"""Tests for Avatar > Virtual Host Live Talk (realtime backends, persona presets, runtime beats, and routes)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.podcast import amphion_serving, fish_realtime_serving, haru_serving
from h3_app.podcast.schema import FRAME_SAMPLES, SAMPLE_RATE_NATIVE
from h3_app.virtual_hosts import live as vh_live
from h3_app.virtual_hosts import personas as vh_personas
from h3_app.virtual_hosts import source_personas as vh_source_personas
from h3_app.workspace_store import COOKIE as OWNER_COOKIE, WorkspaceStore, install_owner_cookie
from h3_ui.avatar.page import AvatarPageServices, install_avatar_page


def _make_runtime(tmp_path: Path) -> RuntimeConfig:
    comfy = tmp_path / "ComfyUI"
    inp = comfy / "input"
    out = comfy / "output"
    outs = tmp_path / "outputs"
    for d in (inp, out, outs):
        d.mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        script_dir=tmp_path,
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=comfy,
        models_config=tmp_path / "models.json",
        outputs_dir=outs,
    )


def _create_sample_voice(runtime: RuntimeConfig, tmp_path: Path, name: str = "Studio Voice") -> str:
    t = np.linspace(0.0, 4.0, SAMPLE_RATE_NATIVE * 4, endpoint=False, dtype=np.float32)
    wave = (0.18 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    wav_path = tmp_path / f"{name.replace(' ', '_')}.wav"
    pcm.write_wav(wave, SAMPLE_RATE_NATIVE, wav_path)
    preset = shared_speakers.save_speaker(
        name=name,
        audio=wav_path,
        transcript="Hello from the studio voice reference clip.",
        runtime=runtime,
        description="Warm conversational studio voice",
        group="Podcast",
    )
    return preset.key


def _make_wav_bytes(freq: float = 260.0, duration_s: float = 0.25, sr: int = SAMPLE_RATE_NATIVE) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    arr = (0.22 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return pcm.encode_wav(arr, sr)


# ---------------------------------------------------------------------------
# 1. Persona Presets Store & LLM Generator
# ---------------------------------------------------------------------------


def test_persona_store_crud_and_reset(tmp_path: Path) -> None:
    store = vh_personas.VirtualHostPersonaStore(tmp_path / "virtual_hosts")
    seeded = store.list_personas()
    assert len(seeded) >= 5
    assert any(p["persona_id"] == "studio_confidant" and p["builtin"] for p in seeded)
    assert any(p["language"] == "zh" for p in seeded)
    assert any(p["language"] == "ja" for p in seeded)

    created = store.create({
        "name": "Cyberpunk Ramen Chef",
        "role_title": "Midnight Noodle Sage",
        "language": "en",
        "persona": "Warm and deadpan chef with sharp culinary metaphors.",
        "context": "A neon ramen bar at 2 AM.",
        "greeting": "Welcome the customer out of the rain.",
        "backchannel_level": "high",
        "beats": [
            {"cue": "Secret broth hint", "text": "Mention the secret midnight broth ingredient.", "at_s": 15},
            {"cue": "Ask about their dream", "text": "Ask what project keeps them up at night."},
        ],
    })
    assert created["builtin"] is False
    assert created["beats"][0]["at_s"] == 15.0
    assert "at_s" not in created["beats"][1]

    updated = store.update(created["persona_id"], {"name": "Neo-Tokyo Chef", "guidance_scale": 1.85})
    assert updated["name"] == "Neo-Tokyo Chef"
    assert updated["guidance_scale"] == 1.85

    # Delete a built-in, then restore defaults while keeping custom persona.
    store.delete("studio_confidant")
    assert all(p["persona_id"] != "studio_confidant" for p in store.list_personas())
    restored = store.reset_defaults()
    ids = [p["persona_id"] for p in restored]
    assert "studio_confidant" in ids
    assert created["persona_id"] in ids


def test_persona_prompt_parse_and_generate() -> None:
    prompt = vh_personas.build_persona_prompt(
        "A playful astronomy tutor",
        tone_hint="curious older sibling",
        context_hint="rooftop telescope night",
        language="en",
        avatar_name="Rin",
        avatar_look="brown hair, cream cardigan",
    )
    assert "Rin" in prompt
    assert "cream cardigan" in prompt
    assert "astronomy tutor" in prompt

    reply = """```json
    {
      "name": "Rooftop Stargazer",
      "role_title": "Playful Astronomy Tutor",
      "language": "en",
      "user_relationship": "Friendly rooftop stargazing buddy sharing a telescope.",
      "persona": "Enthusiastic and witty, explains cosmic scales using kitchen analogies.",
      "context": "Clear midnight sky on an apartment rooftop with two mugs of cocoa.",
      "greeting": "Point out Jupiter rising and ask what constellation they want to spot first.",
      "backchannel_level": "high",
      "beats": [
        {"cue": "Spot a meteor", "text": "React excitedly to a streak across the sky.", "at_s": 25}
      ]
    }
    ```"""
    parsed = vh_personas.parse_persona_reply(reply, default_avatar_id="host-rin")
    assert parsed["name"] == "Rooftop Stargazer"
    assert parsed["language"] == "en"
    assert parsed["default_avatar_id"] == "host-rin"
    assert parsed["beats"][0]["at_s"] == 25.0

    with patch("h3_app.virtual_hosts.personas.writer_common.write_prompt", return_value=(reply, "Done")):
        gen = vh_personas.generate_persona_preset("A playful astronomy tutor", avatar_name="Rin")
    assert gen["name"] == "Rooftop Stargazer"
    assert gen["status"] == "Done"


# ---------------------------------------------------------------------------
# 2. Backend Capabilities & Single-Host Realtime Runner Tests
# ---------------------------------------------------------------------------


def test_backend_capability_matrix() -> None:
    assert vh_live.backend_supports_runtime_beats("amphion_live") is True
    assert vh_live.backend_supports_runtime_beats("fish_realtime1_mini") is True
    assert vh_live.backend_supports_runtime_beats("haru_vllm") is False
    assert vh_live.backend_supports_runtime_beats("haru_llama") is False
    assert vh_live.backend_requires_voice_preset("haru_vllm") is True
    assert vh_live.backend_requires_voice_preset("amphion_live") is False
    assert vh_live.backend_requires_voice_preset("fish_realtime1_mini") is False


def test_haru_runner_requires_voice_and_handles_beats_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)

    with pytest.raises(H3Error, match="Voice Preset"):
        vh_live.VirtualHostLiveRunner(
            runtime=rt,
            serving={"backend": "haru_vllm"},
            direction=vh_live.HostLiveDirection(host_name="Ren"),
            voice_key="",
            on_event=lambda _e: None,
        )

    voice_key = _create_sample_voice(rt, tmp_path)

    class _FakeHaruWS:
        def __init__(self) -> None:
            self.sent: list[dict] = []
            self._queue: list[dict] = []

        def send(self, raw: str) -> None:
            msg = json.loads(raw)
            self.sent.append(msg)
            if msg["type"] == "session.update":
                self._queue.append({"type": "session.updated"})
            elif msg["type"] == "input_audio_buffer.append":
                pcm16 = (np.full(FRAME_SAMPLES, 0.1, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
                self._queue.append({"type": "response.output_audio_transcript.delta", "delta": "Hey! "})
                self._queue.append({
                    "type": "response.output_audio.delta",
                    "delta": base64.b64encode(pcm16).decode("ascii"),
                })

        def recv(self) -> str:
            return json.dumps(self._queue.pop(0))

        def close(self) -> None:
            pass

    events: list[dict] = []
    runner = vh_live.VirtualHostLiveRunner(
        runtime=rt,
        serving={"backend": "haru_vllm", "endpoint_url": "http://127.0.0.1:8098"},
        direction=vh_live.HostLiveDirection(host_name="Ren", persona="Warm studio host"),
        voice_key=voice_key,
        on_event=events.append,
    )
    assert runner.supports_runtime_beats is False
    runner.request_beat_trigger({"cue": "Twist", "text": "Try injecting on Haru"})
    with patch.object(haru_serving, "_open_duplex_ws", side_effect=lambda *_a, **_kw: _FakeHaruWS()):
        runner.run(pace_realtime=False, max_ticks=3)

    ready_ev = next(e for e in events if e["type"] == "ready")
    assert ready_ev["supports_runtime_beats"] is False
    assert any(e["type"] == "notice" and "not supported" in e["message"].lower() for e in events)
    frames = [e for e in events if e["type"] == "frame"]
    assert len(frames) == 3
    assert len(frames[0]["env"]) == 4
    assert frames[0]["audio"]


def test_amphion_runner_runtime_beats_and_barge_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)

    class _FakeAmphionStream:
        def __init__(self) -> None:
            self.injected: list[tuple[str, bool]] = []
            self.sent_audio_calls = 0
            self.tick = 0

        def send_text_input(self, text: str, *, role: str = "user", respond: bool = False) -> None:
            del role
            self.injected.append((text, respond))

        def send_audio_24k(self, frame_24k: np.ndarray, target_samples_16k: int) -> None:
            del frame_24k, target_samples_16k
            self.sent_audio_calls += 1

        def pop_tick(self, n_samples: int = FRAME_SAMPLES):
            self.tick += 1
            frame = np.full(n_samples, 0.08, dtype=np.float32)
            yields = 1 if self.tick == 2 else 0
            return frame, f"hello-{self.tick} ", {"is_pad": False, "speaking": True, "yields": yields}

        def is_in_reply(self) -> bool:
            return False

        def close(self) -> None:
            pass

    fake_stream = _FakeAmphionStream()

    def _fake_open(cls, config, *, direction, ref_b64, greet=True, timeout=120.0):
        del config, ref_b64, timeout
        sess = cls(fake_stream)
        if greet:
            fake_stream.send_text_input("greeting", respond=True)
        tick0 = sess.step(np.zeros(FRAME_SAMPLES, dtype=np.float32))
        return sess, tick0

    events: list[dict] = []
    runner = vh_live.VirtualHostLiveRunner(
        runtime=rt,
        serving={"backend": "amphion_live", "endpoint_url": "ws://127.0.0.1:8765"},
        direction=vh_live.HostLiveDirection(
            host_name="Rin",
            persona="Friendly companion",
            beats=[{"cue": "Timed twist", "text": "Mention the meteor shower", "at_s": 0.2}],
        ),
        voice_key="",  # Amphion supports default voice without preset
        on_event=events.append,
    )
    assert runner.supports_runtime_beats is True
    runner.request_beat_trigger({"index": 0, "cue": "Manual cue", "text": "Say hi to the moon!"})
    runner.send_user_text("What is up?")

    with patch.object(vh_live.AmphionSingleSession, "open", classmethod(_fake_open)):
        runner.run(pace_realtime=False, max_ticks=4)

    beat_evs = [e for e in events if e["type"] == "beat_triggered"]
    assert len(beat_evs) >= 2  # 1 manual + 1 auto-timed @0.2s
    assert any(not b["auto"] and b["cue"] == "Manual cue" for b in beat_evs)
    assert any(b["auto"] and b["cue"] == "Timed twist" for b in beat_evs)
    assert any(e["type"] == "barge_in" for e in events)
    assert any(e["type"] == "user_transcript" and e["text"] == "What is up?" for e in events)
    assert fake_stream.sent_audio_calls >= 4


def test_fish_realtime_single_session_vad_beats_and_inline_pivot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)
    wav_reply = _make_wav_bytes(freq=300.0, duration_s=0.30)

    class _FakeS2Pro:
        settings = SimpleNamespace(media_dir=tmp_path / "s2_media")

        def payload(self, **kwargs):
            return kwargs

        def speech(self, payload) -> bytes:
            assert payload["text"]
            return wav_reply

    thinker_calls: list[dict] = []

    class _FakeResp:
        ok = True
        status_code = 200
        text = ""

        def __init__(self, content: str) -> None:
            self._content = content

        def json(self) -> dict:
            return {"choices": [{"message": {"content": self._content}}]}

    def _fake_post(self, url: str, json: dict, timeout: float = 120.0):
        del url, timeout
        thinker_calls.append(json)
        return _FakeResp(f"Reply #{len(thinker_calls)} from Fish host!")

    events: list[dict] = []
    runner = vh_live.VirtualHostLiveRunner(
        runtime=rt,
        serving={"backend": "fish_realtime1_mini", "endpoint_url": "http://127.0.0.1:8093"},
        direction=vh_live.HostLiveDirection(
            host_name="Rin",
            persona="Curious sci-fi host",
            greet_on_start=False,
        ),
        voice_key="",
        on_event=events.append,
    )

    with (
        patch.object(fish_realtime_serving, "_active_s2pro_server", return_value=_FakeS2Pro()),
        patch.object(vh_live.requests.Session, "post", _fake_post),
    ):
        runner.request_pivot({"persona": "Now a pirate captain!", "persona_name": "Pirate"})
        runner.request_beat_trigger({"index": 0, "cue": "Treasure clue", "text": "Drop a clue about the map!"})
        runner.run(pace_realtime=True, max_ticks=6)

    assert any(e["type"] == "pivoted" and e["inline_inject"] is True for e in events)
    assert any(e["type"] == "beat_triggered" and e["cue"] == "Treasure clue" for e in events)
    assert len(thinker_calls) >= 1
    assert "pirate captain" in thinker_calls[0]["messages"][0]["content"].lower()


# ---------------------------------------------------------------------------
# 3. FastAPI HTTP & WebSocket Route Integration Tests
# ---------------------------------------------------------------------------


def _build_avatar_test_app(tmp_path: Path) -> tuple[FastAPI, WorkspaceStore]:
    rt = _make_runtime(tmp_path)
    ws_store = WorkspaceStore(tmp_path / "ws_store")
    app = FastAPI()
    install_owner_cookie(app, ws_store)
    services = AvatarPageServices(
        runtime=lambda: rt,
        free_gpu=lambda: None,
        hf_token=lambda: None,
        gpu=True,
    )
    install_avatar_page(app, services=services)
    return app, ws_store


def test_avatar_virtual_host_live_http_and_ws_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("H3_VIRTUAL_HOSTS_DIR", str(tmp_path / "virtual_hosts"))
    app, ws_store = _build_avatar_test_app(tmp_path)

    with (
        patch.object(JOBS, "store", ws_store),
        patch("h3_ui.virtual_hosts.live_routes.is_cpu_only", return_value=False),
        patch("h3_app.podcast.haru_serving.is_cpu_only", return_value=False),
        TestClient(app) as client,
    ):
        # 0. Page & JS module assets serve and establish browser owner session cookie
        page_res = client.get("/avatar/")
        assert page_res.status_code == 200
        assert "vh-live-console-col" in page_res.text
        js_res = client.get("/avatar/virtual_hosts_live.js")
        assert js_res.status_code == 200
        assert "initVirtualHostLive" in js_res.text

        # 1. Config endpoint
        cfg_res = client.get("/avatar/api/virtual-hosts/live/config?backend=amphion_live")
        assert cfg_res.status_code == 200
        cfg = cfg_res.json()
        backend_ids = [b["id"] for b in cfg["backends"]]
        assert {"amphion_live", "fish_realtime1_mini", "haru_vllm", "haru_llama"}.issubset(backend_ids)
        assert len(cfg["personas"]) >= 5
        assert "amphion_live" in cfg["models_by_backend"]

        # 2. Persona CRUD + Prompt + Parse
        created = client.post(
            "/avatar/api/virtual-hosts/personas",
            json={"name": "Test Barista", "persona": "Cozy espresso lover.", "language": "en"},
        )
        assert created.status_code == 200
        pid = created.json()["persona"]["persona_id"]

        patched = client.patch(
            f"/avatar/api/virtual-hosts/personas/{pid}",
            json={"name": "Master Barista"},
        )
        assert patched.status_code == 200
        assert patched.json()["persona"]["name"] == "Master Barista"

        prompt_res = client.post(
            "/avatar/api/virtual-hosts/personas/prompt",
            json={"idea": "Calm tea master", "avatar_id": "host-ren"},
        )
        assert prompt_res.status_code == 200
        assert "Calm tea master" in prompt_res.json()["prompt"]

        deleted = client.delete(f"/avatar/api/virtual-hosts/personas/{pid}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] == pid

        # 3. Upload a voice clip & stream it back
        wav_bytes = _make_wav_bytes(freq=200.0, duration_s=3.5)
        up = client.post(
            "/avatar/api/virtual-hosts/voices/upload",
            files={"file": ("demo.wav", wav_bytes, "audio/wav")},
            data={"name": "Demo Voice"},
        )
        assert up.status_code == 200
        voice_key = up.json()["voice_key"]
        audio_res = client.get(f"/avatar/api/virtual-hosts/voices/audio?key={voice_key}")
        assert audio_res.status_code == 200
        assert len(audio_res.content) > 100

        # 4. Prepare validates Haru requires a voice preset
        bad_prep = client.post(
            "/avatar/api/virtual-hosts/live/prepare",
            json={"serving": {"backend": "haru_vllm"}, "voice_key": ""},
        )
        assert bad_prep.status_code == 400

        # 5. Live WebSocket end-to-end with mocked AmphionSingleSession
        class _WsFakeStream:
            def __init__(self) -> None:
                self.texts: list[str] = []
                self.audio_n = 0

            def send_text_input(self, text: str, *, role: str = "user", respond: bool = False) -> None:
                del role, respond
                self.texts.append(text)

            def send_audio_24k(self, frame_24k: np.ndarray, target_samples_16k: int) -> None:
                del frame_24k, target_samples_16k
                self.audio_n += 1

            def pop_tick(self, n_samples: int = FRAME_SAMPLES):
                return np.full(n_samples, 0.05, dtype=np.float32), "Hi! ", {"is_pad": False, "speaking": True, "yields": 0}

            def is_in_reply(self) -> bool:
                return False

            def close(self) -> None:
                pass

        fake_ws_stream = _WsFakeStream()

        def _ws_open(cls, config, *, direction, ref_b64, greet=True, timeout=120.0):
            del config, direction, ref_b64, greet, timeout
            sess = cls(fake_ws_stream)
            return sess, sess.step(np.zeros(FRAME_SAMPLES, dtype=np.float32))

        with patch.object(vh_live.AmphionSingleSession, "open", classmethod(_ws_open)):
            with client.websocket_connect("/avatar/api/virtual-hosts/live/ws") as ws:
                ws.send_json({
                    "type": "start",
                    "avatar_id": "host-ren",
                    "host_name": "Ren",
                    "voice_key": voice_key,
                    "serving": {"backend": "amphion_live", "endpoint_url": "ws://127.0.0.1:8765"},
                    "persona": {"persona": "Friendly host", "language": "en"},
                    "pace_realtime": False,
                    "max_ticks": 6,
                })
                # Send a binary mic PCM16 chunk + runtime beat + text message
                ws.send_bytes(np.zeros(1600, dtype="<i2").tobytes())
                ws.send_json({"type": "trigger_beat", "index": 0, "cue": "Joke", "text": "Tell a quick pun!"})
                ws.send_json({"type": "user_text", "text": "Hello Ren!"})

                received: list[dict] = []
                for _ in range(30):
                    msg = ws.receive_json()
                    received.append(msg)
                    if msg.get("type") == "ended":
                        break

                types = [m["type"] for m in received]
                assert "ready" in types
                assert "frame" in types
                assert "ended" in types


# ---------------------------------------------------------------------------
# 4. Source Character Persona Generation (Soundstage, Dubbing, Storyboard)
# ---------------------------------------------------------------------------


def _seed_all_persona_sources(
    rt: RuntimeConfig,
    ws_store: WorkspaceStore,
    owner: str,
    voice_key: str,
) -> None:
    from h3_app.dubbing import projects as dubbing_projects
    from h3_app.dubbing import session as dubbing_session

    # 1. Soundstage project
    ws_store.save_soundstage_project(
        "Midnight_Express",
        {
            "title": "Midnight Express Mystery",
            "shown_slots": 2,
            "voice_0_save_name": "Detective Lin",
            "voice_0_preset": voice_key,
            "voice_0_description": "Dry, razor-sharp investigator with a calm baritone",
            "voice_0_avatar_id": "host-ren",
            "voice_1_save_name": "Conductor Sato",
            "voice_1_description": "Nervous train conductor hiding a secret",
            "text": (
                "[S0] The compartment door was locked from the inside, Sato.\n"
                "[S1] I swear I never left the dining car after midnight!\n"
                "[S0] Then explain why the brass key is still warm in your pocket.\n"
            ),
        },
    )

    # 2. Dubbing project + analyzed session
    sess_dir = dubbing_session.sessions_dir(rt) / "sess_demo01"
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / dubbing_session.MANIFEST).write_text(
        json.dumps({
            "session_id": "sess_demo01",
            "source_name": "tokyo_cafe_clip.mp4",
            "source_lang": "ja",
            "target_lang": "en",
            "segments": [
                {
                    "id": 0,
                    "speaker": "Kenji",
                    "start": 0.0,
                    "end": 2.4,
                    "source": "この珈琲は三十年前のレシピなんだ。",
                    "translation": "This coffee follows a thirty-year-old recipe.",
                },
                {
                    "id": 1,
                    "speaker": "Hana",
                    "start": 2.6,
                    "end": 4.9,
                    "source": "本当？だからこんなに香りが深いんだね！",
                    "translation": "Really? That explains why the aroma is so deep!",
                },
                {
                    "id": 2,
                    "speaker": "Kenji",
                    "start": 5.1,
                    "end": 7.2,
                    "source": "秘密は焙煎の温度だよ。",
                    "translation": "The secret is the roasting temperature.",
                },
            ],
        }),
        encoding="utf-8",
    )
    dubbing_projects.save_imported(
        rt,
        "Tokyo Cafe Ep1",
        "sess_demo01",
        settings={"speaker_voices": {"Kenji": {"kind": "library", "key": voice_key}}},
    )

    # 3. Storyboard project
    ws_store.save_storyboard(
        owner,
        "sb_orbital",
        {
            "id": "sb_orbital",
            "name": "Orbital Greenhouse",
            "title": "Orbital Greenhouse",
            "aspect": "16:9",
            "cast": [
                {"name": "Dr. Vera"},
                {"name": "Bot-7"},
            ],
            "scenes": [
                {
                    "title": "Sunlit Dome",
                    "seconds": 6,
                    "cast": ["Dr. Vera"],
                    "prompt": "Dr. Vera inspects bioluminescent orchids inside a glass orbital dome overlooking Earth.",
                },
                {
                    "title": "Power Dip",
                    "seconds": 5,
                    "cast": ["Dr. Vera", "Bot-7"],
                    "prompt": "Alarms flicker amber; Dr. Vera argues with Bot-7 over rerouting life support to the seedlings.",
                },
            ],
        },
    )


def test_source_personas_discovery_dossier_and_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)
    ws_store = WorkspaceStore(tmp_path / "ws_store")
    owner = "owner_test"
    voice_key = _create_sample_voice(rt, tmp_path, name="Investigator Voice")

    with patch.object(JOBS, "store", ws_store):
        _seed_all_persona_sources(rt, ws_store, owner, voice_key)
        sources = vh_source_personas.list_persona_sources(rt, owner)

        # Soundstage discovery
        assert len(sources["soundstage"]) == 1
        ss_chars = {c["id"]: c for c in sources["soundstage"][0]["characters"]}
        assert "speaker:0" in ss_chars
        assert ss_chars["speaker:0"]["name"] == "Detective Lin"
        assert ss_chars["speaker:0"]["voice_key"] == voice_key
        assert ss_chars["speaker:0"]["avatar_id"] == "host-ren"
        assert "director" in ss_chars

        # Dubbing discovery
        assert len(sources["dubbing"]) == 1
        dub_chars = {c["id"]: c for c in sources["dubbing"][0]["characters"]}
        assert "speaker:Kenji" in dub_chars
        assert dub_chars["speaker:Kenji"]["voice_key"] == voice_key
        assert "speaker:Hana" in dub_chars
        assert "director" in dub_chars

        # Storyboard discovery
        assert len(sources["storyboard"]) == 1
        sb_chars = {c["id"]: c for c in sources["storyboard"][0]["characters"]}
        assert "character:Dr. Vera" in sb_chars
        assert "character:Bot-7" in sb_chars
        assert "director" in sb_chars

        # Dossiers for every role type
        d_ss = vh_source_personas.extract_source_character_dossier(
            source_type="soundstage",
            project_id="Midnight_Express",
            character_id="speaker:0",
            runtime=rt,
            owner=owner,
        )
        assert d_ss["character_name"] == "Detective Lin"
        assert d_ss["voice_key"] == voice_key
        assert d_ss["avatar_id"] == "host-ren"
        assert "brass key" in d_ss["dossier"]

        d_ss_dir = vh_source_personas.extract_source_character_dossier(
            source_type="soundstage",
            project_id="Midnight_Express",
            character_id="director",
            runtime=rt,
            owner=owner,
        )
        assert d_ss_dir["role_kind"] == "Director"
        assert "Detective Lin" in d_ss_dir["dossier"]

        d_dub = vh_source_personas.extract_source_character_dossier(
            source_type="dubbing",
            project_id="Tokyo Cafe Ep1",
            character_id="speaker:Kenji",
            runtime=rt,
            owner=owner,
        )
        assert d_dub["character_name"] == "Kenji"
        assert d_dub["voice_key"] == voice_key
        assert "roasting temperature" in d_dub["dossier"]

        d_dub_dir = vh_source_personas.extract_source_character_dossier(
            source_type="dubbing",
            project_id="Tokyo Cafe Ep1",
            character_id="director",
            runtime=rt,
            owner=owner,
        )
        assert "Director" in d_dub_dir["role_kind"]
        assert "Kenji" in d_dub_dir["dossier"]

        d_sb = vh_source_personas.extract_source_character_dossier(
            source_type="storyboard",
            project_id="sb_orbital",
            character_id="character:Dr. Vera",
            runtime=rt,
            owner=owner,
        )
        assert d_sb["character_name"] == "Dr. Vera"
        assert "bioluminescent orchids" in d_sb["dossier"]

        d_sb_dir = vh_source_personas.extract_source_character_dossier(
            source_type="storyboard",
            project_id="sb_orbital",
            character_id="director",
            runtime=rt,
            owner=owner,
        )
        assert "Director" in d_sb_dir["role_kind"]
        assert "Orbital Greenhouse" in d_sb_dir["dossier"]

        # Prompt & LLM generation preserve source_ref + linked voice/avatar
        prompt = vh_source_personas.build_source_persona_prompt(
            d_ss,
            extra_idea="Post-case late-night debrief",
        )
        assert "Detective Lin" in prompt
        assert "Post-case late-night debrief" in prompt

        fake_reply = json.dumps({
            "name": "Detective Lin",
            "role_title": "Midnight Express Investigator",
            "language": "en",
            "user_relationship": "Fellow passenger helping piece together clues over tea.",
            "persona": "Dry, observant investigator with calm cadence and sharp deductions.",
            "context": "Aboard the Midnight Express after questioning Conductor Sato.",
            "greeting": "Ask what clue caught their eye in the dining car.",
            "backchannel_level": "mid",
            "beats": [{"cue": "Reveal key clue", "text": "Mention the warm brass key.", "at_s": 18}],
        })
        with patch("h3_app.prompt_writers.common.write_prompt", return_value=(fake_reply, "OK")):
            gen = vh_source_personas.generate_source_persona_preset(
                source_type="soundstage",
                project_id="Midnight_Express",
                character_id="speaker:0",
                runtime=rt,
                owner=owner,
            )
        assert gen["name"] == "Detective Lin"
        assert gen["default_voice_id"] == voice_key
        assert gen["default_avatar_id"] == "host-ren"
        assert gen["source_ref"]["project_id"] == "Midnight_Express"
        assert gen["source_ref"]["character_id"] == "speaker:0"


def test_avatar_source_persona_http_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("H3_VIRTUAL_HOSTS_DIR", str(tmp_path / "virtual_hosts"))
    app, ws_store = _build_avatar_test_app(tmp_path)

    with (
        patch.object(JOBS, "store", ws_store),
        patch("h3_ui.virtual_hosts.live_routes.is_cpu_only", return_value=False),
        TestClient(app) as client,
    ):
        # Establish browser owner cookie first
        assert client.get("/avatar/").status_code == 200
        owner_id = ws_store.verify_owner(client.cookies.get(OWNER_COOKIE))
        assert owner_id

        up = client.post(
            "/avatar/api/virtual-hosts/voices/upload",
            files={"file": ("v.wav", _make_wav_bytes(duration_s=3.5), "audio/wav")},
            data={"name": "Vera Voice"},
        )
        assert up.status_code == 200
        voice_key = up.json()["voice_key"]

        # Seed a storyboard owned by this client's owner cookie
        ws_store.save_storyboard(
            owner_id,
            "sb_route_demo",
            {
                "id": "sb_route_demo",
                "name": "Neon Harbor",
                "title": "Neon Harbor",
                "cast": [{"name": "Captain Mirei"}],
                "scenes": [
                    {
                        "title": "Dock 9",
                        "seconds": 6,
                        "cast": ["Captain Mirei"],
                        "prompt": "Captain Mirei watches fog roll across Neon Harbor from her tugboat bridge.",
                    }
                ],
            },
        )
        ws_store.save_soundstage_project(
            "Radio_Noir",
            {
                "title": "Radio Noir",
                "shown_slots": 1,
                "voice_0_save_name": "DJ Kaito",
                "voice_0_preset": voice_key,
                "text": "<|speaker:0|> Welcome to the midnight signal across Neon Harbor.\n",
            },
        )

        src_res = client.get("/avatar/api/virtual-hosts/personas/sources")
        assert src_res.status_code == 200
        sources = src_res.json()["sources"]
        assert any(p["id"] == "sb_route_demo" for p in sources["storyboard"])
        assert any(p["id"] == "Radio_Noir" for p in sources["soundstage"])

        prompt_res = client.post(
            "/avatar/api/virtual-hosts/personas/prompt",
            json={
                "source": {
                    "source_type": "storyboard",
                    "project_id": "sb_route_demo",
                    "character_id": "character:Captain Mirei",
                },
                "idea": "Reflective harbor night chat",
            },
        )
        assert prompt_res.status_code == 200
        assert "Captain Mirei" in prompt_res.json()["prompt"]
        assert prompt_res.json()["source_ref"]["source_type"] == "storyboard"

        fake_reply = json.dumps({
            "name": "DJ Kaito",
            "role_title": "Late-Night Radio Host",
            "language": "en",
            "persona": "Velvet-voiced nocturnal DJ spinning synthwave and harbor rumors.",
            "context": "Broadcasting live from Radio Noir studio.",
            "greeting": "Welcome the caller onto the midnight frequency.",
            "backchannel_level": "mid",
        })
        with patch("h3_app.virtual_hosts.personas.writer_common.write_prompt", return_value=(fake_reply, "Done")):
            gen_res = client.post(
                "/avatar/api/virtual-hosts/personas/generate",
                json={
                    "source": {
                        "source_type": "soundstage",
                        "project_id": "Radio_Noir",
                        "character_id": "speaker:0",
                    },
                },
            )
        assert gen_res.status_code == 200
        persona = gen_res.json()["persona"]
        assert persona["name"] == "DJ Kaito"
        assert persona["default_voice_id"] == voice_key
        assert persona["source_ref"]["source_type"] == "soundstage"
        assert persona["source_ref"]["project_id"] == "Radio_Noir"
