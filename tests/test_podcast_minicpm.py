"""Unit tests for MiniCPM-o 5.5 Podcast Studio & Virtual Hosts integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from h3_app.podcast import haru_serving, minicpm_serving, schema as podcast_schema
from h3_app.virtual_hosts import live as vh_live
from h3_ui.virtual_hosts import live_routes as vh_live_routes


class _FakeMiniCPMStream:
    """In-memory fake matching MiniCPMSessionStream for deterministic duplex tests."""

    def __init__(self, *, label: str, reply_amp: float = 0.08, reply_text: str = "Hi there!") -> None:
        self.label = label
        self.reply_amp = reply_amp
        self.reply_text = reply_text
        self.in_reply = False
        self.closed = False
        self.queued_texts: list[str] = []
        self.queued_frames: list[str] = []
        self.calls: list[dict] = []

    def queue_text(self, text: str) -> None:
        self.queued_texts.append(text)

    def queue_video_frame(self, jpeg_b64: str) -> None:
        self.queued_frames.append(jpeg_b64)

    def step_unit(
        self,
        audio_16k: np.ndarray | None,
        *,
        frames=None,
        text_list=None,
        force_listen=None,
        speak_threshold=None,
    ):
        all_texts = list(self.queued_texts)
        self.queued_texts.clear()
        if text_list:
            all_texts.extend(text_list)
        all_frames = list(self.queued_frames)
        self.queued_frames.clear()
        if frames:
            all_frames.extend(frames)

        self.calls.append(
            {
                "n_samples": 0 if audio_16k is None else int(len(audio_16k)),
                "texts": all_texts,
                "frames": all_frames,
                "force_listen": force_listen,
                "speak_threshold": speak_threshold,
            }
        )
        if force_listen:
            self.in_reply = False
            return np.zeros(24000, dtype=np.float32), "", {"is_listen": True, "end_of_turn": True}
        self.in_reply = False
        wav = np.full(24000, self.reply_amp, dtype=np.float32)
        return wav, self.reply_text, {"is_listen": False, "end_of_turn": True}

    def close(self) -> None:
        self.closed = True


def test_podcast_schema_minicpm_o_defaults_and_capabilities():
    assert "minicpm_o" in podcast_schema.SERVING_BACKENDS
    assert "minicpm_o" in podcast_schema.PARALLEL_SERVING_BACKENDS
    assert "minicpm_o" in podcast_schema.TIMED_BEAT_BACKENDS
    assert "minicpm_o" in podcast_schema.VISION_SERVING_BACKENDS
    assert podcast_schema.backend_supports_vision("minicpm_o") is True
    assert podcast_schema.is_cloud_serving_backend("minicpm_o") is False
    assert podcast_schema.default_beat_mode_for_backend("minicpm_o") == "timed"
    assert podcast_schema.default_model_for_backend("minicpm_o") == "Xylolabs/MiniCPM-o-5_5-NVFP4"
    assert podcast_schema.default_port_for_backend("minicpm_o") == 8094
    assert podcast_schema.normalize_minicpm_context_tokens(999999) == 65536
    assert podcast_schema.normalize_minicpm_context_tokens(512) == 4096

    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "minicpm_o"}})
    assert cfg.backend == "minicpm_o"
    assert cfg.model_path == "Xylolabs/MiniCPM-o-5_5-NVFP4"
    assert cfg.port == 8094
    assert cfg.beat_mode == "timed"
    assert any("/v1/realtime" in u and "Xylolabs" in u for u in cfg.realtime_ws_urls)


def test_minicpm_vram_estimate_and_prompt_helpers():
    assert minicpm_serving.is_nvfp4_minicpm_model("Xylolabs/MiniCPM-o-5_5-NVFP4") is True
    assert minicpm_serving.is_nvfp4_minicpm_model("openbmb/MiniCPM-o-5_5") is False
    nvfp4_gib = minicpm_serving.estimated_minicpm_vram_gib("Xylolabs/MiniCPM-o-5_5-NVFP4", context_tokens=16384)
    bf16_gib = minicpm_serving.estimated_minicpm_vram_gib("openbmb/MiniCPM-o-5_5", context_tokens=16384)
    assert 29.0 <= nvfp4_gib <= 35.0
    assert bf16_gib > 75.0

    inst = minicpm_serving.compile_minicpm_instructions(
        {"name": "Alex", "partner": "Maya", "topic": "NVFP4 omni models", "language": "en"}
    )
    assert "Alex" in inst and "Maya" in inst and "NVFP4 omni models" in inst
    cue = minicpm_serving.format_minicpm_beat_cue(
        {"cue": "skeptical", "text": "Ask about VRAM"}, speaker_name="Alex", partner_name="Maya"
    )
    assert "skeptical" in cue and "Ask about VRAM" in cue


def test_minicpm_duplex_pair_cross_wire_and_timed_beats():
    fake_a = _FakeMiniCPMStream(label="a", reply_amp=0.09, reply_text="Welcome to the show!")
    fake_b = _FakeMiniCPMStream(label="b", reply_amp=0.07, reply_text="Glad to be here!")

    opened = iter([fake_a, fake_b])
    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "minicpm_o"}})
    with patch.object(minicpm_serving.MiniCPMSessionStream, "open", side_effect=lambda *_a, **_kw: next(opened)):
        pair, tick0 = haru_serving.open_duplex_pair(
            cfg,
            card_a={"name": "Alex", "partner": "Maya"},
            card_b={"name": "Maya", "partner": "Alex"},
            speak_first_a=True,
        )

    # Unit 0: Host A opens (force_listen=False), Host B listens (force_listen=True)
    assert fake_a.calls[0]["force_listen"] is False
    assert fake_b.calls[0]["force_listen"] is True
    assert tick0.frame_a.shape == (podcast_schema.FRAME_SAMPLES,)
    assert tick0.frame_b.shape == (podcast_schema.FRAME_SAMPLES,)
    assert tick0.msg_a["speaking"] is True
    assert tick0.msg_b["speaking"] is False
    assert "Welcome" in tick0.text_a

    # Queue timed beat + camera frame and advance 8 ticks (>1 s) to trigger unit 1
    pair.inject_text("host_b", "Bring up quantization speedups", respond=True)
    pair.send_video_frame("host_b", "ZmFrZV9qcGVn")
    silence = np.zeros(podcast_schema.FRAME_SAMPLES, dtype=np.float32)
    last_tick = tick0
    for _ in range(8):
        last_tick = pair.step(last_tick.frame_b, last_tick.frame_a)
    assert len(fake_b.calls) >= 2
    assert "Bring up quantization speedups" in fake_b.calls[1]["texts"]
    assert "ZmFrZV9qcGVn" in fake_b.calls[1]["frames"]
    pair.close()
    assert fake_a.closed and fake_b.closed


def test_minicpm_duplex_pair_realtime_prefetch_and_no_double_pacing():
    fake_a = _FakeMiniCPMStream(label="a", reply_amp=0.09, reply_text="Host A line")
    fake_b = _FakeMiniCPMStream(label="b", reply_amp=0.07, reply_text="Host B line")

    opened = iter([fake_a, fake_b])
    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "minicpm_o"}})
    with patch.object(minicpm_serving.MiniCPMSessionStream, "open", side_effect=lambda *_a, **_kw: next(opened)):
        pair, tick0 = haru_serving.open_duplex_pair(
            cfg,
            card_a={"name": "Alex", "partner": "Maya"},
            card_b={"name": "Maya", "partner": "Alex"},
            speak_first_a=True,
            pace_realtime=True,
        )

    assert pair._step_pace_s == 0.0
    assert pair._prefetch_pool is not None
    # Advance 16 ticks (> 2 seconds) and verify background-prefetched units advance cleanly without stalling
    last_tick = tick0
    for _ in range(16):
        last_tick = pair.step(last_tick.frame_b, last_tick.frame_a)
    assert len(fake_a.calls) >= 3
    assert len(fake_b.calls) >= 3
    pair.close()
    assert fake_a.closed and fake_b.closed


def test_virtual_host_minicpm_single_session_vision_and_beats():
    meta = next(b for b in vh_live.VIRTUAL_HOST_LIVE_BACKENDS if b["id"] == "minicpm_o")
    assert meta["supports_vision"] is True
    assert meta["supports_runtime_beats"] is True
    assert meta["is_cloud"] is False
    assert vh_live.backend_supports_vision("minicpm_o") is True
    assert vh_live.backend_supports_runtime_beats("minicpm_o") is True
    assert "minicpm_o" in vh_live_routes._models_by_backend()

    fake = _FakeMiniCPMStream(label="vh", reply_amp=0.06, reply_text="I can see your studio!")
    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "minicpm_o"}})
    direction = vh_live.HostLiveDirection(host_name="Ren", user_name="User", context="Live camera demo")
    with patch.object(minicpm_serving.MiniCPMSessionStream, "open", return_value=fake):
        sess, tick0 = vh_live.MiniCPMSingleSession.open(cfg, direction=direction, greet=True, see_enabled=True)

    assert tick0.frame.shape == (podcast_schema.FRAME_SAMPLES,)
    assert "studio" in tick0.text
    sess.send_video_frame("Y2FtX2ZyYW1l")
    sess.inject_beat("Comment on what is on screen", immediate=True)
    # Drain remaining buffered audio + trigger urgent unit with staged frame & beat
    silence = np.zeros(podcast_schema.FRAME_SAMPLES, dtype=np.float32)
    for _ in range(9):
        sess.step(silence)
    assert len(fake.calls) >= 2
    assert any("Y2FtX2ZyYW1l" in c["frames"] for c in fake.calls[1:])
    assert any(any("Comment on what is on screen" in t for t in c["texts"]) for c in fake.calls[1:])
    sess.close()
    assert fake.closed


def test_managed_minicpm_server_lifecycle_and_vram_status(tmp_path: Path):
    fake_rt = MagicMock()
    fake_rt.comfy_dir = tmp_path
    cfg = haru_serving.HaruServerConfig.from_project({"serving": {"backend": "minicpm_o"}})
    srv = minicpm_serving.ManagedMiniCPMServer(fake_rt, cfg)

    fake_mgr = MagicMock()
    fake_mgr.base_url = "http://127.0.0.1:8090"
    fake_mgr.sleep_model.return_value = True
    fake_mgr.wake_model.return_value = True

    with (
        patch("h3_app.podcast.minicpm_serving.is_cpu_only", return_value=False),
        patch("h3_app.podcast.minicpm_serving.ensure_minicpm_checkpoint_local", return_value=tmp_path / "ckpt"),
        patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
        patch("h3_app.gpu_runtime.persist_caches"),
    ):
        srv.ensure_ready(lambda: None)
        assert srv.running() is True
        fake_mgr.ensure_model_ready.assert_called_once()
        kw = fake_mgr.ensure_model_ready.call_args.kwargs
        assert kw["kind"] == "minicpm_o"
        assert kw["options"]["load_vision"] is True
        assert kw["options"]["load_tts"] is True

        assert srv.sleep() is True
        assert srv.sleeping is True
        assert srv.wake() is True
        assert srv.sleeping is False
        srv.stop()
        assert srv.running() is False
        fake_mgr.unload_model.assert_called_once_with(cfg.model_path)

    status = haru_serving.vram_lifecycle_status({"serving": {"backend": "minicpm_o"}})
    assert status["backend"] == "minicpm_o"
    assert 29.0 <= status["estimated_haru_gib"] <= 35.0
