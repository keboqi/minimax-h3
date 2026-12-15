"""Tests for Podcast Live Studio interactive human co-host mode (play Host A or Host B live with the AI host)."""

from __future__ import annotations

import base64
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
from h3_app.podcast import fish_realtime_serving, haru_serving
from h3_app.podcast import live as podcast_live
from h3_app.podcast.schema import FRAME_SAMPLES, SAMPLE_RATE_NATIVE, PodcastStore
from h3_app.virtual_hosts import live as vh_live
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.podcast import PodcastPageServices, install_podcast_page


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


def _create_voice(runtime: RuntimeConfig, tmp_path: Path, name: str = "CoHost Voice") -> str:
    t = np.linspace(0.0, 4.0, SAMPLE_RATE_NATIVE * 4, endpoint=False, dtype=np.float32)
    wave = (0.18 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    wav_path = tmp_path / f"{name.replace(' ', '_')}.wav"
    pcm.write_wav(wave, SAMPLE_RATE_NATIVE, wav_path)
    preset = shared_speakers.save_speaker(
        name=name,
        audio=wav_path,
        transcript="Testing studio podcast voice anchor.",
        runtime=runtime,
        description="Clear conversational podcast voice",
        group="Podcast",
    )
    return preset.key


def _make_podcast_project(
    store: PodcastStore,
    *,
    backend: str = "amphion_live",
    preset_a: str = "",
    preset_b: str = "",
) -> dict:
    proj = store.create("Co-Host Test Show")
    proj["topic_or_draft"] = "Building real-time voice models"
    proj["serving"] = {
        "backend": backend,
        "endpoint_url": "ws://127.0.0.1:8765" if backend == "amphion_live" else "http://127.0.0.1:8098",
    }
    proj["speakers"]["host_a"]["name"] = "Alex"
    proj["speakers"]["host_a"]["preset_id"] = preset_a
    proj["speakers"]["host_b"]["name"] = "Maya"
    proj["speakers"]["host_b"]["preset_id"] = preset_b
    store.save(proj)
    return proj


def _decode_pcm16_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def test_interactive_runner_play_host_a_and_host_b_dual_stems_and_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)
    store = PodcastStore(tmp_path / "podcasts")
    proj = _make_podcast_project(store, backend="amphion_live")

    class _FakeAmphionStream:
        def __init__(self) -> None:
            self.injected: list[tuple[str, bool]] = []
            self.mic_frames: list[np.ndarray] = []
            self.tick = 0

        def send_text_input(self, text: str, *, role: str = "user", respond: bool = False) -> None:
            del role
            self.injected.append((text, respond))

        def send_audio_24k(self, frame_24k: np.ndarray, target_samples_16k: int) -> None:
            del target_samples_16k
            self.mic_frames.append(frame_24k.copy())

        def pop_tick(self, n_samples: int = FRAME_SAMPLES):
            self.tick += 1
            frame = np.full(n_samples, 0.14, dtype=np.float32)
            yields = 1 if self.tick == 2 else 0
            return frame, f"reply-{self.tick} ", {"is_pad": False, "speaking": True, "yields": yields}

        def is_in_reply(self) -> bool:
            return False

        def close(self) -> None:
            pass

    for human_role in ("host_a", "host_b"):
        fake_stream = _FakeAmphionStream()

        def _fake_open(cls, config, *, direction, ref_b64, greet=True, timeout=120.0):
            del config, ref_b64, timeout
            sess = cls(fake_stream)
            if greet:
                fake_stream.send_text_input(f"greet:{direction.host_name}", respond=True)
            return sess, sess.step(np.zeros(FRAME_SAMPLES, dtype=np.float32))

        events: list[dict] = []
        direction = podcast_live.LiveDirection(
            topic="Live Co-Host Banter",
            background="Two hosts riffing live",
            persona_a="Inquisitive lead host",
            persona_b="Witty technical co-host",
            beats=[
                {"speaker": "host_b" if human_role == "host_a" else "host_a", "cue": "Surprise stat", "text": "Drop a latency benchmark!", "at_s": 0.2},
            ],
        )
        runner = podcast_live.LiveInteractiveHostRunner(
            proj,
            rt,
            direction,
            human_role=human_role,
            vad_mode="auto",
            on_event=events.append,
        )
        # Push real non-silent mic PCM16 into human slot + typed text + manual beat
        mic_wave = (np.full(FRAME_SAMPLES * 2, 0.25, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
        runner.push_user_pcm16(mic_wave)
        runner.send_user_text("Hey co-host, ready to roll?")
        runner.request_beat_trigger({"index": 0, "cue": "Quick joke", "text": "Make a studio mic joke!"})

        with patch.object(vh_live.AmphionSingleSession, "open", classmethod(_fake_open)):
            rec = runner.run(pace_realtime=False, max_ticks=4)

        ready = next(e for e in events if e["type"] == "ready")
        assert ready["human_role"] == human_role
        assert ready["ai_role"] == ("host_b" if human_role == "host_a" else "host_a")
        assert ready["audio_format"] == "pcm16"
        assert ready["supports_runtime_beats"] is True

        frames = [e for e in events if e["type"] == "frame"]
        assert len(frames) == 4
        # Check zero self-echo in playback audio while real mic audio IS recorded on the human stem!
        human_play_peak = max(
            float(np.max(np.abs(_decode_pcm16_b64(f["audio_a" if human_role == "host_a" else "audio_b"]))))
            for f in frames
        )
        ai_play_peak = max(
            float(np.max(np.abs(_decode_pcm16_b64(f["audio_b" if human_role == "host_a" else "audio_a"]))))
            for f in frames
        )
        assert human_play_peak < 1e-4
        assert ai_play_peak > 0.05

        recorded_human_peak = float(np.max(np.abs(np.concatenate(rec.frames_a if human_role == "host_a" else rec.frames_b))))
        recorded_ai_peak = float(np.max(np.abs(np.concatenate(rec.frames_b if human_role == "host_a" else rec.frames_a))))
        assert recorded_human_peak > 0.15
        assert recorded_ai_peak > 0.05

        # Both 2D Virtual Host avatars receive 30 Hz envelopes
        assert len(frames[1]["env_a"]) == 4 and len(frames[1]["env_b"]) == 4
        assert any(e["type"] == "barge_in" for e in events)
        assert len([e for e in events if e["type"] == "beat_triggered"]) >= 2

        # Save recorded interactive dual stems directly to the podcast project
        saved = podcast_live.save_live_take_to_project(store, proj["project_id"], rec)
        assert saved["mode"] == "chapter"
        assert saved["duration_s"] > 0


def test_interactive_runner_haru_requires_only_ai_voice_and_fish_inline_pivot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)
    store = PodcastStore(tmp_path / "podcasts")
    voice_b = _create_voice(rt, tmp_path, name="Maya Voice")

    # Haru project: Host A has NO voice preset, Host B DOES have one
    proj_haru = _make_podcast_project(store, backend="haru_vllm", preset_a="", preset_b=voice_b)
    direction = podcast_live.LiveDirection(topic="Voice check")

    # Playing Host B means AI is Host A (missing voice) -> must raise H3Error
    with pytest.raises(H3Error, match="Voice Preset"):
        podcast_live.LiveInteractiveHostRunner(
            proj_haru,
            rt,
            direction,
            human_role="host_b",
            on_event=lambda _e: None,
        )

    # Playing Host A means AI is Host B (has voice_b) -> succeeds without Host A preset!
    runner_ok = podcast_live.LiveInteractiveHostRunner(
        proj_haru,
        rt,
        direction,
        human_role="host_a",
        on_event=lambda _e: None,
    )
    assert runner_ok.ai_role == "host_b"
    assert runner_ok.supports_runtime_beats is False

    # Fish Realtime1-Mini inline pivot + beat trigger + PTT turn end
    proj_fish = _make_podcast_project(store, backend="fish_realtime1_mini")
    t = np.linspace(0.0, 0.25, int(SAMPLE_RATE_NATIVE * 0.25), endpoint=False, dtype=np.float32)
    wav_reply = pcm.encode_wav((0.2 * np.sin(2.0 * np.pi * 280.0 * t)).astype(np.float32), SAMPLE_RATE_NATIVE)

    class _FakeS2Pro:
        settings = SimpleNamespace(media_dir=tmp_path / "s2_media")
        def payload(self, **kwargs): return kwargs
        def speech(self, payload) -> bytes:
            assert payload["text"]
            return wav_reply

    class _FakeResp:
        ok = True
        status_code = 200
        text = ""
        def json(self) -> dict:
            return {"choices": [{"message": {"content": "Great point, Alex!"}}]}

    events: list[dict] = []
    fish_runner = podcast_live.LiveInteractiveHostRunner(
        proj_fish,
        rt,
        podcast_live.LiveDirection(topic="AI Audio", first_speaker="host_a"),
        human_role="host_a",
        vad_mode="ptt",
        on_event=events.append,
    )
    with (
        patch.object(fish_realtime_serving, "_active_s2pro_server", return_value=_FakeS2Pro()),
        patch.object(vh_live.requests.Session, "post", return_value=_FakeResp()),
    ):
        fish_runner.request_pivot({"topic": "Retro Synths", "twist": "Compare analog vs digital!"})
        fish_runner.signal_user_turn_end()
        fish_runner.run(pace_realtime=True, max_ticks=5)

    assert any(e["type"] == "pivoted" and e["inline_inject"] is True for e in events)


def test_podcast_live_interactive_http_and_ws_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path / "ws"))
    rt = _make_runtime(tmp_path)
    ws_store = WorkspaceStore(tmp_path / "ws_store")
    store = PodcastStore.for_runtime(rt)
    voice_b = _create_voice(rt, tmp_path, name="Maya Route Voice")
    proj = _make_podcast_project(store, backend="amphion_live", preset_a="", preset_b=voice_b)
    pid = proj["project_id"]

    app = FastAPI()
    install_owner_cookie(app, ws_store)
    install_podcast_page(
        app,
        services=PodcastPageServices(
            runtime=lambda: rt,
            free_gpu=lambda: None,
            hf_token=lambda: None,
        ),
    )

    class _FakeHealthySrv:
        sleeping = False
        def healthy(self, timeout: float = 1.0) -> bool:
            del timeout
            return True

    class _WsFakeStream:
        def __init__(self) -> None:
            self.texts: list[str] = []
            self.mic_calls = 0

        def send_text_input(self, text: str, *, role: str = "user", respond: bool = False) -> None:
            del role, respond
            self.texts.append(text)

        def send_audio_24k(self, frame_24k: np.ndarray, target_samples_16k: int) -> None:
            del frame_24k, target_samples_16k
            self.mic_calls += 1

        def pop_tick(self, n_samples: int = FRAME_SAMPLES):
            return np.full(n_samples, 0.08, dtype=np.float32), "Hey Alex! ", {"is_pad": False, "speaking": True, "yields": 0}

        def is_in_reply(self) -> bool:
            return False

        def close(self) -> None:
            pass

    fake_stream = _WsFakeStream()

    def _ws_open(cls, config, *, direction, ref_b64, greet=True, timeout=120.0):
        del config, direction, ref_b64, greet, timeout
        sess = cls(fake_stream)
        return sess, sess.step(np.zeros(FRAME_SAMPLES, dtype=np.float32))

    with (
        patch.object(JOBS, "store", ws_store),
        patch("h3_ui.podcast.live_routes.is_cpu_only", return_value=False),
        patch.object(haru_serving, "shared_haru_server", return_value=_FakeHealthySrv()),
        patch.object(vh_live.AmphionSingleSession, "open", classmethod(_ws_open)),
        TestClient(app) as client,
    ):
        # Establish owner cookie and check Live Studio HTML includes interactive role switcher
        page = client.get("/podcast/")
        assert page.status_code == 200
        assert "live-human-role-seg" in page.text
        assert "live-cohost-bar" in page.text

        # Classic AI <-> AI prepare fails because Host A has no preset
        prep_ai = client.post(f"/podcast/api/live/prepare?id={pid}", json={})
        assert prep_ai.status_code == 400

        # Interactive Host A prepare succeeds because only Host B (AI) needs a preset!
        prep_cohost = client.post(f"/podcast/api/live/prepare?id={pid}", json={"human_role": "host_a"})
        assert prep_cohost.status_code == 200
        assert prep_cohost.json()["ready"] is True

        # Interactive WebSocket accepts binary mic PCM16 + user_text + user_turn_end + trigger_beat
        with client.websocket_connect(f"/podcast/api/live/ws?id={pid}") as ws:
            ws.send_json({
                "type": "start",
                "human_role": "host_a",
                "vad_mode": "ptt",
                "audio_transport": "pcm16",
                "topic": "Live Interactive Episode",
                "pace_realtime": False,
                "max_ticks": 6,
            })
            ws.send_bytes((np.full(1600, 0.2, dtype=np.float32) * 32767.0).astype("<i2").tobytes())
            ws.send_json({"type": "user_text", "text": "Welcome to our live show, Maya!"})
            ws.send_json({"type": "user_turn_end"})
            ws.send_json({"type": "trigger_beat", "index": 0, "cue": "Opening hook", "text": "Pitch the topic!"})

            received: list[dict] = []
            for _ in range(30):
                msg = ws.receive_json()
                received.append(msg)
                if msg.get("type") == "ended":
                    break

        ready = next(m for m in received if m["type"] == "ready")
        assert ready["human_role"] == "host_a"
        assert ready["ai_role"] == "host_b"
        assert any(m["type"] == "frame" for m in received)
        assert any(m["type"] == "ended" for m in received)

        # Save the recorded interactive dual-stem take to the project
        save_res = client.post(
            f"/podcast/api/live/save?id={pid}",
            json={"session_id": ready["session_id"], "title": "Interactive Co-Host Take"},
        )
        assert save_res.status_code == 200
        assert save_res.json()["saved_scene_id"]
