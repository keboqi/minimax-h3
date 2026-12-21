"""Tests for Gemini Live (`gemini-live-1` & `gemini-live-duplex-1`) in Podcast & Virtual Host Live Talk."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import queue
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
import websocket

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.llm import gemini as gemini_llm
from h3_app.podcast import gemini_live_serving, haru_serving
from h3_app.podcast import schema as podcast_schema
from h3_app.podcast.schema import FRAME_SAMPLES, SAMPLE_RATE_NATIVE
from h3_app.virtual_hosts import live as vh_live
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.avatar.page import AvatarPageServices, install_avatar_page


class FakeGeminiWS:
    """In-memory mock WebSocket supporting both BidiGenerateContent and Live Interactions API."""

    def __init__(self, url: str, incoming: list[dict[str, Any]] | None = None, **kwargs: Any) -> None:
        self.url = url
        self.kwargs = kwargs
        self.sent: list[dict[str, Any]] = []
        self._incoming: queue.Queue[str] = queue.Queue()
        for item in incoming or []:
            self._incoming.put(json.dumps(item))
        self.closed = False
        self.timeout = 0.5

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    def recv(self) -> str:
        if self.closed:
            raise websocket.WebSocketConnectionClosedException("closed")
        try:
            return self._incoming.get(timeout=0.05)
        except queue.Empty as exc:
            raise websocket.WebSocketTimeoutException("timeout") from exc

    def push_server(self, payload: dict[str, Any]) -> None:
        self._incoming.put(json.dumps(payload))

    def close(self) -> None:
        self.closed = True


def _make_runtime(tmp_path: Path) -> RuntimeConfig:
    comfy = tmp_path / "ComfyUI"
    for d in (comfy / "input", comfy / "output", tmp_path / "outputs"):
        d.mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        script_dir=tmp_path,
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=comfy,
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "outputs",
    )


def test_schema_and_light_models_register_gemini_live() -> None:
    assert "gemini_live" in podcast_schema.SERVING_BACKENDS
    assert "gemini_live_duplex" in podcast_schema.SERVING_BACKENDS
    assert "gemini_live" in podcast_schema.TIMED_BEAT_BACKENDS
    assert "gemini_live_duplex" not in podcast_schema.TIMED_BEAT_BACKENDS
    assert "gemini_live" in podcast_schema.PARALLEL_SERVING_BACKENDS
    assert podcast_schema.is_cloud_serving_backend("gemini_live") is True
    assert podcast_schema.is_cloud_serving_backend("gemini_live_duplex") is True
    assert podcast_schema.is_cloud_serving_backend("amphion_live") is False
    assert podcast_schema.backend_supports_vision("gemini_live") is True
    assert podcast_schema.backend_supports_vision("gemini_live_duplex") is True
    assert podcast_schema.backend_supports_vision("haru_vllm") is False
    assert podcast_schema.default_model_for_backend("gemini_live") == "gemini-live-1"
    assert podcast_schema.default_model_for_backend("gemini_live_duplex") == "gemini-live-duplex-1"
    assert gemini_llm.is_light_model("gemini-live-1") is True
    assert gemini_llm.is_light_model("gemini-live-duplex-1") is True


def test_resolve_gemini_voice_explicit_gender_and_dedup() -> None:
    assert gemini_live_serving.resolve_gemini_voice("gemini:Kore") == "Kore"
    assert gemini_live_serving.resolve_gemini_voice("fola") == "Fola"
    v_a = gemini_live_serving.resolve_gemini_voice("", gender_hint="Warm baritone male", role="host_a")
    v_b = gemini_live_serving.resolve_gemini_voice("", gender_hint="Warm baritone male", role="host_b", avoid=v_a)
    assert v_a != v_b


def test_gemini_live_bidi_stream_audio_video_text_and_barge_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    pcm_out = base64.b64encode((np.ones(640, dtype="<i2") * 5000).tobytes()).decode("ascii")
    fake_ws = FakeGeminiWS(
        "wss://mock",
        incoming=[
            {"setupComplete": {}},
            {
                "serverContent": {
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_out}}]
                    },
                    "outputTranscription": {"text": "Hello from Gemini!"},
                    "inputTranscription": {"text": "Hi there"},
                }
            },
        ],
    )
    with patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", return_value=fake_ws):
        stream = gemini_live_serving.GeminiLiveStream.open(
            backend="gemini_live",
            model_path="gemini-live-1",
            instructions="You are a live host.",
            voice_name="Puck",
        )
        try:
            assert fake_ws.sent[0]["setup"]["model"] == "models/gemini-live-1"
            assert fake_ws.sent[0]["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"

            assert stream.send_text("Beat 1 cue", respond=False) is True
            assert fake_ws.sent[-1]["clientContent"]["turnComplete"] is False

            stream.send_video_frame("data:image/jpeg;base64,AAAA")
            assert fake_ws.sent[-1]["realtimeInput"]["mediaChunks"][0]["mimeType"] == "image/jpeg"
            assert fake_ws.sent[-1]["realtimeInput"]["mediaChunks"][0]["data"] == "AAAA"

            stream.send_audio_24k(np.zeros(FRAME_SAMPLES, dtype=np.float32))
            assert fake_ws.sent[-1]["realtimeInput"]["mediaChunks"][0]["mimeType"] == "audio/pcm;rate=16000"

            # Wait briefly for reader thread to consume serverContent
            for _ in range(20):
                tick = stream.pop_tick(FRAME_SAMPLES)
                if tick["text"] or not tick["is_pad"]:
                    break
                import time
                time.sleep(0.02)
            assert "Hello from Gemini!" in tick["text"]
            assert "Hi there" in tick["user_text"]
            assert tick["frame"].size == FRAME_SAMPLES
        finally:
            stream.close()


def test_gemini_live_duplex_interactions_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    pcm_out = base64.b64encode((np.ones(640, dtype="<i2") * 4000).tobytes()).decode("ascii")
    fake_ws = FakeGeminiWS(
        "wss://mock",
        incoming=[
            {"event_type": "output.audio.append", "data": pcm_out, "mime_type": "audio/pcm;rate=24000"},
            {"event_type": "output.transcript.delta", "delta": "Oh nice!", "role": "model"},
        ],
    )
    with patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", return_value=fake_ws):
        stream = gemini_live_serving.GeminiLiveStream.open(
            backend="gemini_live_duplex",
            model_path="gemini-live-duplex-1",
            instructions="Full duplex peer.",
            voice_name="Fola",
        )
        try:
            assert fake_ws.sent[0]["event_type"] == "interaction.create"
            assert fake_ws.sent[0]["store"] is False
            assert fake_ws.sent[0]["model"] == "gemini-live-duplex-1"

            # Duplex-1 does not support mid-session text injection
            assert stream.send_text("cue", respond=False) is False

            stream.send_audio_24k(np.zeros(FRAME_SAMPLES, dtype=np.float32))
            assert fake_ws.sent[-1]["event_type"] == "input.audio.append"

            stream.send_video_frame("BBBB", mime_type="image/jpeg")
            assert fake_ws.sent[-1]["event_type"] == "input.video.append"
            assert fake_ws.sent[-1]["data"] == "BBBB"
        finally:
            stream.close()


def test_podcast_gemini_live_duplex_pair_and_beats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    sockets: list[FakeGeminiWS] = []

    def _connect(url: str, **kwargs: Any) -> FakeGeminiWS:
        ws = FakeGeminiWS(url, incoming=[{"setupComplete": {}}], **kwargs)
        sockets.append(ws)
        return ws

    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "gemini_live"}})
    with patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", side_effect=_connect):
        pair, tick0 = haru_serving.open_duplex_pair(
            cfg,
            card_a={"speaker_name": "Alex", "gender": "male", "language": "en"},
            card_b={"speaker_name": "Maya", "gender": "female", "language": "en"},
            speak_first_a=True,
            step_pace_s=0.0,
        )
        try:
            assert len(sockets) == 2
            assert tick0.msg_a["voice"] != tick0.msg_b["voice"]
            pair.inject_text("host_b", "Bring up the twist", respond=False)
            assert sockets[1].sent[-1]["clientContent"]["turnComplete"] is False
            step = pair.step(np.zeros(FRAME_SAMPLES, dtype=np.float32), np.zeros(FRAME_SAMPLES, dtype=np.float32))
            assert step.frame_a.size == FRAME_SAMPLES
            assert step.frame_b.size == FRAME_SAMPLES
        finally:
            pair.close()


def test_virtual_host_live_config_prepare_and_vision_on_cpu_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("H3_VIRTUAL_HOSTS_DIR", str(tmp_path / "virtual_hosts"))
    rt = _make_runtime(tmp_path)
    app = FastAPI()
    ws_store = WorkspaceStore(tmp_path / "ws")
    install_owner_cookie(app, ws_store)
    install_avatar_page(app, services=AvatarPageServices(runtime=lambda: rt, free_gpu=lambda: None))

    with (
        patch.object(JOBS, "store", ws_store),
        patch("h3_ui.virtual_hosts.live_routes.is_cpu_only", return_value=True),
        patch("h3_app.podcast.haru_serving.is_cpu_only", return_value=True),
        TestClient(app) as client,
    ):
        assert client.get("/avatar/").status_code == 200
        cfg_resp = client.get("/avatar/api/virtual-hosts/live/config?backend=gemini_live")
        assert cfg_resp.status_code == 200, cfg_resp.text
        data = cfg_resp.json()
        by_id = {b["id"]: b for b in data["backends"]}
        assert by_id["gemini_live"]["supports_vision"] is True
        assert by_id["gemini_live"]["supports_runtime_beats"] is True
        assert by_id["gemini_live"]["is_cloud"] is True
        assert by_id["gemini_live_duplex"]["supports_vision"] is True
        assert by_id["gemini_live_duplex"]["supports_runtime_beats"] is False
        assert by_id["amphion_live"]["supports_vision"] is False
        assert any(v["id"] == "Puck" for v in data["gemini_live_voices"])

        prep_resp = client.post(
            "/avatar/api/virtual-hosts/live/prepare",
            json={"serving": {"backend": "gemini_live"}, "voice_key": "gemini:Puck"},
        )
        assert prep_resp.status_code == 200, prep_resp.text
        assert prep_resp.json()["ready"] is True

    # Test VirtualHostLiveRunner forwards video frames only when vision is enabled
    fake_ws = FakeGeminiWS("wss://mock", incoming=[{"setupComplete": {}}])
    events: list[dict[str, Any]] = []
    runner = vh_live.VirtualHostLiveRunner(
        runtime=rt,
        serving={"backend": "gemini_live"},
        direction=vh_live.HostLiveDirection(host_name="Rin", greet_on_start=False),
        voice_key="gemini:Kore",
        see_enabled=True,
        on_event=events.append,
    )
    runner.push_video_frame("CCCC", "image/jpeg")
    with patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", return_value=fake_ws):
        runner.run(pace_realtime=False, max_ticks=2)

    ready_ev = next(e for e in events if e.get("type") == "ready")
    assert ready_ev["supports_vision"] is True
    assert ready_ev["vision_active"] is True
    assert any(
        m.get("realtimeInput", {}).get("mediaChunks", [{}])[0].get("mimeType") == "image/jpeg"
        and m.get("realtimeInput", {}).get("mediaChunks", [{}])[0].get("data") == "CCCC"
        for m in fake_ws.sent
    )


def test_podcast_render_scene_on_cpu_only_with_gemini_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end chapter render on CPU-only Workshop with gemini_live (no local WAV presets)."""
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    rt = _make_runtime(tmp_path)
    proj_dir = tmp_path / "pod_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)

    proj = podcast_schema.normalize_project({"title": "Gemini Live Test"})
    proj["serving"]["backend"] = "gemini_live"
    proj["serving"]["model_path"] = "gemini-live-1"
    proj["speakers"]["host_a"]["preset_id"] = "gemini:Puck"
    proj["speakers"]["host_b"]["preset_id"] = "gemini:Kore"
    proj["scenes"] = [
        podcast_schema.normalize_scene(
            {
                "id": "sc_01",
                "title": "Cold Open",
                "target_duration_s": 20,
                "display_script": [
                    {"speaker": "host_a", "cue": "Open", "text": "Welcome to the show!"},
                    {"speaker": "host_b", "cue": "React", "text": "Great to be here!"},
                ],
            },
            0,
        )
    ]

    # Return voiced audio frames so render completes without dead-air abort, then mark turn done.
    pcm_chunk = base64.b64encode((np.ones(FRAME_SAMPLES, dtype="<i2") * 3000).tobytes()).decode("ascii")
    sockets: list[FakeGeminiWS] = []

    def _connect(url: str, **kwargs: Any) -> FakeGeminiWS:
        incoming = [{"setupComplete": {}}]
        for _ in range(160):
            incoming.append({
                "serverContent": {
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_chunk}}]
                    },
                    "outputTranscription": {"text": "Hello! "},
                }
            })
        ws = FakeGeminiWS(url, incoming=incoming, **kwargs)
        sockets.append(ws)
        return ws

    with (
        patch("h3_app.podcast.haru_serving.is_cpu_only", return_value=True),
        patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", side_effect=_connect),
        patch.object(gemini_live_serving.GeminiLiveDuplexPair, "open", wraps=gemini_live_serving.GeminiLiveDuplexPair.open) as _spy,
    ):
        # Speed up step pacing in test
        orig_open = gemini_live_serving.GeminiLiveDuplexPair.open

        def _fast_open(*args: Any, **kwargs: Any):
            kwargs["step_pace_s"] = 0.0
            return orig_open(*args, **kwargs)

        with patch.object(gemini_live_serving.GeminiLiveDuplexPair, "open", side_effect=_fast_open):
            res = haru_serving.render_dual_stem_scene(
                proj,
                proj_dir,
                0,
                rt,
                free_gpu=lambda: None,
                auto_qc=False,
                target_duration_s=20,
            )

    assert res["scene_id"] == "sc_01"
    assert Path(res["host_a_wav"]).is_file()
    assert Path(res["host_b_wav"]).is_file()
    assert len(sockets) >= 2
    assert sockets[0].sent[0]["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
    assert sockets[1].sent[0]["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"


def test_gemini_live_timed_beat_never_interrupts_active_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timed beats with respond=True must defer while target speaks and stay silent while partner speaks."""
    monkeypatch.setenv("GEMINI_FREE_API_KEY", "test-free-key")
    sockets: list[FakeGeminiWS] = []

    def _connect(url: str, **kwargs: Any) -> FakeGeminiWS:
        ws = FakeGeminiWS(url, incoming=[{"setupComplete": {}}], **kwargs)
        sockets.append(ws)
        return ws

    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "gemini_live"}})
    with patch("h3_app.podcast.gemini_live_serving.websocket.create_connection", side_effect=_connect):
        pair, _tick0 = haru_serving.open_duplex_pair(
            cfg,
            card_a={"speaker_name": "Alex", "gender": "male", "language": "en"},
            card_b={"speaker_name": "Maya", "gender": "female", "language": "en"},
            speak_first_a=True,
            step_pace_s=0.0,
        )
        try:
            # Simulate Host A actively speaking.
            pair._stream_a._in_reply = True
            before_a = len(sockets[0].sent)
            before_b = len(sockets[1].sent)

            # 1) Beat for Host A while Host A is speaking -> must be DEFERRED (not sent yet).
            pair.inject_text("host_a", "Deferred cue for Alex", respond=True)
            assert len(sockets[0].sent) == before_a

            # 2) Beat for Host B while Host A is speaking -> sent silently (turnComplete=False) so Host A isn't cut off.
            pair.inject_text("host_b", "Silent cue for Maya", respond=True)
            assert len(sockets[1].sent) == before_b + 1
            assert sockets[1].sent[-1]["clientContent"]["turnComplete"] is False

            # 3) Once Host A finishes speaking (mutual pause), step() flushes Host A's deferred cue.
            pair._stream_a._in_reply = False
            pair.step(np.zeros(FRAME_SAMPLES, dtype=np.float32), np.zeros(FRAME_SAMPLES, dtype=np.float32))
            assert len(sockets[0].sent) > before_a
            flushed = [m for m in sockets[0].sent[before_a:] if "clientContent" in m]
            assert len(flushed) == 1
            assert flushed[0]["clientContent"]["turnComplete"] is True
        finally:
            pair.close()
