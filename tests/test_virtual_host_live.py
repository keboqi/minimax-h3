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
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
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
