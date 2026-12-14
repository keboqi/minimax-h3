"""Unit and FastAPI integration tests for standalone Podcast Mode (`/podcast/`)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import zipfile

import yaml

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.audio.transcribe import TranscriptionResult
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.podcast import decision as podcast_decision, haru_serving, live, planner, post, schema, sfx_policy, speakers
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.podcast import PodcastPageServices, install_podcast_page


def _make_runtime(root: Path) -> RuntimeConfig:
    with mock.patch.dict(
        os.environ,
        {
            "H3_COMFY_DIR": str(root / "comfy"),
            "H3_OUTPUTS_DIR": str(root / "outputs"),
        },
    ):
        return RuntimeConfig.from_environment(root)


def _tone_wav_bytes(seconds: float, *, rate: int = 24000, freq: float = 220.0, lead_silence_s: float = 0.0, trail_silence_s: float = 0.0) -> bytes:
    t = np.linspace(0.0, seconds, int(round(seconds * rate)), endpoint=False, dtype=np.float32)
    body = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    parts = []
    if lead_silence_s > 0:
        parts.append(np.zeros(int(round(lead_silence_s * rate)), dtype=np.float32))
    parts.append(body)
    if trail_silence_s > 0:
        parts.append(np.zeros(int(round(trail_silence_s * rate)), dtype=np.float32))
    return pcm.encode_wav(np.concatenate(parts), rate)


class PodcastCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="podcast-test-")
        self.root = Path(self._tmp.name)
        self.runtime = _make_runtime(self.root)
        self._env_patch = mock.patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "ws")})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_project_copy_preserves_sources_and_skips_derived_downloads(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        project = store.create(example=True)
        pid = project["project_id"]
        folder = store.project_dir(pid)
        for rel in ("scenes/sc_01/host_a.wav", "export/track_1_host_a.wav",
                    "export/old_production_bundle.zip", ".mp3_cache/preview.mp3"):
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"source")
        copied = store.project_dir(store.duplicate(pid)["project_id"])
        self.assertTrue((copied / "scenes/sc_01/host_a.wav").is_file())
        self.assertTrue((copied / "export/track_1_host_a.wav").is_file())
        self.assertFalse((copied / ".mp3_cache").exists())
        self.assertFalse((copied / "export/old_production_bundle.zip").exists())
        with mock.patch.object(schema, "compute_timeline", side_effect=AssertionError("unnecessary timeline")):
            self.assertEqual(len(store.list_projects()), 2)

    def test_duplicate_history_keeps_newest_metadata_and_any_pin(self) -> None:
        scene = schema.normalize_scene({"scene_id": "sc_01", "take_history": [
            {"take_id": "tk_01", "label": "Newest"},
            {"take_id": "tk_02"},
            {"take_id": "tk_01", "label": "Older", "pinned": True},
        ]}, 0)
        history = scene["take_history"]
        self.assertEqual([tk["take_id"] for tk in history], ["tk_01", "tk_02"])
        self.assertTrue(history[0]["pinned"])
        self.assertEqual(history[0]["label"], "Newest")

    def test_replacing_script_invalidates_scene_audio_and_exports(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        project = store.create(example=True)
        pid = project["project_id"]
        folder = store.project_dir(pid)
        scene = project["scenes"][0]
        for field in ("host_a_wav", "host_b_wav"):
            path = folder / scene["stems"][field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_tone_wav_bytes(0.2))
        master = folder / "export" / "podcast_master_stereo.wav"
        master.parent.mkdir()
        master.write_bytes(b"previous mix")
        with self.assertRaisesRegex(H3Error, "missing vocal stems"):
            post.build_export_bundle_zip(project, folder)
        self.assertFalse(list(master.parent.glob("*.zip")))

        def replace(proj):
            proj["scenes"] = [{"scene_id": scene["scene_id"], "title": "Replacement"}]

        with mock.patch.object(store, "save", side_effect=OSError("save failed")):
            with self.assertRaises(OSError):
                store.replace_script(pid, replace)
        self.assertTrue(master.exists())
        self.assertTrue(schema.compute_timeline(project, folder)["scenes"][0]["rendered_stems"])
        updated = store.replace_script(pid, replace)
        self.assertEqual(updated["scenes"][0]["title"], "Replacement")
        self.assertFalse(schema.compute_timeline(updated, folder)["scenes"][0]["rendered_stems"])
        self.assertFalse(master.exists())

    def test_top_level_capability_registers_podcast_beside_soundstage(self) -> None:
        from h3_app.capabilities import ENGINES, TASKS, engines_for_task

        self.assertIn("Podcast", TASKS)
        self.assertIn("TTS", TASKS)
        self.assertEqual(TASKS.index("Podcast"), TASKS.index("TTS") + 1)
        engines = engines_for_task("Podcast")
        self.assertEqual([e.id for e in engines], ["podcast"])
        self.assertTrue(any(e.id == "podcast" for e in ENGINES))

    def test_ripple_safe_timeline_shifts_downstream_scenes_and_preserves_word_sfx_anchors(self) -> None:
        proj = schema.example_project_payload(project_id="pod_ripple_01")
        # Add an aligned word and word-anchored SFX cue in sc_02.
        proj["scenes"][1]["words"] = [
            {"id": "w_0", "speaker": "host_b", "word": "At", "start_ms": 500, "end_ms": 700},
        ]
        proj["scenes"][1]["sfx_cues"] = [
            {
                "cue_id": "sfx_02",
                "anchor_word_id": "w_0",
                "offset_ms": -100,
                "prompt": "Soft click",
                "duration_s": 0.6,
                "gain_db": -10.0,
                "muted": False,
                "file": "scenes/sc_02/sfx_02.wav",
            }
        ]
        tl_before = schema.compute_timeline(proj)
        self.assertEqual(len(proj["scenes"]), 4)
        self.assertEqual(proj["scenes"][0]["target_duration_s"], 120)
        self.assertEqual(proj["scenes"][0]["sfx_cues"], [])
        self.assertEqual(proj["scenes"][0]["words"], [])
        self.assertEqual(tl_before["scenes"][0]["duration_samples"], 2880000)
        sc2_start_before = tl_before["scenes"][1]["start_ms"]
        cue2_before = next(c for c in tl_before["sfx_cues"] if c["cue_id"] == "sfx_02")
        self.assertEqual(cue2_before["global_trigger_ms"], sc2_start_before + 400)

        # Regenerate sc_01 to be +1.6s longer (+38,400 samples = +12 frames @ 7.5 Hz).
        proj["scenes"][0]["duration_samples"] += 12 * schema.FRAME_SAMPLES
        tl_after = schema.compute_timeline(proj)
        sc2_start_after = tl_after["scenes"][1]["start_ms"]
        cue2_after = next(c for c in tl_after["sfx_cues"] if c["cue_id"] == "sfx_02")
        self.assertEqual(sc2_start_after - sc2_start_before, 1600)
        self.assertEqual(cue2_after["global_trigger_ms"] - cue2_before["global_trigger_ms"], 1600)

    def test_script_planner_copy_prompt_and_parse(self) -> None:
        # Example episode ships with Soundstage-style voice design briefs and rich Haru personas.
        example = schema.example_project_payload()
        for role, expected_prefix in (("host_a", "A male voice:"), ("host_b", "A female voice:")):
            spk = example["speakers"][role]
            self.assertTrue(spk["voice_description"].startswith(expected_prefix))
            self.assertIn("Clean dry studio speech", spk["voice_description"])
            self.assertGreaterEqual(len(spk["preview_text"].split()), 25)
            self.assertEqual(spk["voice_language"], "English")
            self.assertGreaterEqual(len(spk["speaking_style"].split()), 30)

        prompt = planner.build_script_prompt(
            "Why SGLang-Omni excels at full-duplex podcast audio.",
            input_mode="topic",
            scene_count=3,
        )
        self.assertIn("situation_a", prompt)
        self.assertIn("situation_b", prompt)
        self.assertIn("display_script", prompt)
        self.assertIn("first_speaker", prompt)
        self.assertIn("voice_description", prompt)
        self.assertIn("preview_text", prompt)
        self.assertIn("A male voice:", prompt)
        self.assertIn("A female voice:", prompt)

        fenced_reply = """Here is your plan:
```json
{
  "title": "SGLang-Omni Live Audio",
  "speakers": {
    "host_a": {
      "name": "Sam",
      "gender": "Warm baritone",
      "speaking_style": "Steady studio interviewer with relaxed cadence.",
      "backchannels": ["right", "got it", "interesting"],
      "voice_description": "A male voice: mid-thirties, warm baritone with crisp studio articulation and relaxed conversational pacing. Clean dry studio speech, no music or noise.",
      "preview_text": "Welcome back everyone. [warmly] Today we are unpacking how full-duplex audio serving works on a single workstation GPU. It turns out latency depends far more on active parameters than total weight size."
    },
    "host_b": {
      "name": "Priya",
      "gender": "Bright alto",
      "speaking_style": "Sharp systems engineer with quick playful wit.",
      "backchannels": ["haha", "exactly", "wait really"],
      "voice_description": "Crisp energetic systems engineer with fast pacing. Clean dry studio speech, no music or noise.",
      "preview_text": "When only ten billion parameters activate per frame, you get real-time conversation without sacrificing quality. Keeping each host on a separate mono track makes post-production effortless."
    }
  },
  "scenes": [
    {
      "scene_id": "sc_01",
      "title": "Cold Open",
      "first_speaker": "host_b",
      "display_script": [
        {"speaker": "Priya", "text": "SGLang-Omni handles full-duplex Haru natively now."},
        {"speaker": "Sam", "text": "And we keep both host stems completely isolated."}
      ],
      "haru_cues": {
        "situation_a": "Listen to Priya open, react enthusiastically, then highlight isolated mono stems.",
        "situation_b": "Open immediately announcing SGLang-Omni support for Haru-122B."
      }
    }
  ]
}
```
"""
        parsed = planner.parse_script_reply(fenced_reply, host_a_name="Alex", host_b_name="Maya")
        self.assertEqual(parsed["title"], "SGLang-Omni Live Audio")
        self.assertEqual(parsed["speakers"]["host_a"]["name"], "Sam")
        self.assertEqual(parsed["speakers"]["host_b"]["name"], "Priya")
        self.assertNotIn("[", parsed["speakers"]["host_a"]["preview_text"])
        self.assertNotIn("]", parsed["speakers"]["host_a"]["preview_text"])
        # Host B omitted male/female sex in voice_description -> Soundstage-style warning emitted.
        self.assertTrue(any("Priya" in w and "male or female" in w for w in parsed["warnings"]))
        self.assertEqual(len(parsed["scenes"]), 1)
        sc = parsed["scenes"][0]
        self.assertEqual(sc["first_speaker"], "host_b")
        self.assertEqual(sc["display_script"][0]["speaker"], "host_b")
        self.assertEqual(sc["display_script"][1]["speaker"], "host_a")

    def test_speaker_reference_trim_resample_and_shared_registry(self) -> None:
        raw_wav = self.root / "raw_host.wav"
        raw_wav.write_bytes(_tone_wav_bytes(5.0, rate=48000, lead_silence_s=0.6, trail_silence_s=0.7))

        preset, prep = speakers.save_uploaded_preset(
            name="Alex Studio",
            upload_path=raw_wav,
            runtime=self.runtime,
            description="Warm podcast baritone",
            group="Podcast",
        )
        self.assertEqual(prep.sample_rate, 24000)
        self.assertEqual(prep.channels, 1)
        self.assertGreater(prep.lead_trimmed_s, 0.4)
        self.assertGreater(prep.trail_trimmed_s, 0.4)
        self.assertAlmostEqual(prep.trimmed_seconds, 5.0, delta=0.35)

        # Visible in shared speaker registry (same store as Drama 3 / Soundstage).
        loaded = shared_speakers.load_speaker(preset.key, self.runtime)
        self.assertEqual(loaded.name, "Alex Studio")
        listed = speakers.list_shared_presets(self.runtime)
        self.assertTrue(any(item["key"] == preset.key and item["valid_for_haru"] for item in listed))

        # Clips shorter than 3 seconds after trimming must fail cleanly.
        short_wav = self.root / "short.wav"
        short_wav.write_bytes(_tone_wav_bytes(1.5, rate=24000))
        with self.assertRaises(H3Error):
            speakers.prepare_haru_reference(short_wav, self.root / "short_out.wav")

        # Verify [<=20 s preset anchor + 3.5 s prev tail] chain builder skips silent prev takes and chains voiced ones.
        silent_prev = self.root / "silent_prev.wav"
        pcm.write_wav(np.zeros(4 * 24000, dtype=np.float32), 24000, silent_prev)
        unchained = speakers.build_scene_reference_chain(loaded.audio, silent_prev, self.root / "unchained.wav")
        unchained_samples, _ = pcm.decode_wav(unchained.read_bytes())
        anchor_samples, _ = pcm.decode_wav(loaded.audio.read_bytes())
        self.assertEqual(len(unchained_samples), len(anchor_samples))

        prev_wav = self.root / "prev_sc.wav"
        prev_wav.write_bytes(_tone_wav_bytes(8.0, rate=24000, freq=330.0))
        chained = speakers.build_scene_reference_chain(loaded.audio, prev_wav, self.root / "chain.wav")
        chain_samples, chain_sr = pcm.decode_wav(chained.read_bytes())
        self.assertEqual(chain_sr, 24000)
        self.assertGreater(len(chain_samples) / 24000.0, 8.0)

        # Verify official Haru character card templates (en & zh) + Voice Design language resolution + mismatch warning.
        self.assertEqual(speakers.voice_design_language_for_text("Welcome back to the studio today.", "Auto"), "English")
        self.assertEqual(speakers.voice_design_language_for_text("欢迎回到我们的播客节目，今天来聊聊最新模型。", "Auto"), "Chinese")

        card_en = speakers.compile_render_card(
            schema.default_host("host_a"),
            partner_name="Maya",
            situation="Ask Maya why people think 122B models are too slow.",
            is_first_speaker=True,
            key_lines=["Everyone thinks bigger models kill latency, right?"],
        )
        self.assertIn("You are the person described below, talking with the other person by voice.", card_en["instructions"])
        self.assertIn("[Your Gender]\nmale", card_en["instructions"])
        self.assertIn("[Your Backchannels]\nmoderate", card_en["instructions"])
        self.assertNotIn("frame 0", card_en["instructions"].lower())

        card_zh = speakers.compile_render_card(
            {"name": "小雅", "gender": "女性", "speaking_style": "开朗犀利的科技播客搭档", "backchannels": ["对", "哈哈", "确实"]},
            partner_name="阿乐",
            situation="聊聊为什么稀疏专家模型也能做到低延迟实时对话。",
            is_first_speaker=False,
            key_lines=["每次其实只激活一百亿参数。"],
        )
        self.assertIn("你是下面描述的人物，正在和对方进行语音对话。", card_zh["instructions"])
        self.assertIn("【你的性别】\n女性", card_zh["instructions"])
        self.assertIn("【情境】", card_zh["instructions"])

        # Bind a Chinese preset to an English project -> mismatch warning is raised.
        zh_wav = self.root / "zh_host.wav"
        zh_wav.write_bytes(_tone_wav_bytes(4.0, rate=24000))
        zh_preset, _ = speakers.save_uploaded_preset(
            name="Xiaoya ZH",
            upload_path=zh_wav,
            runtime=self.runtime,
            transcript="大家好，欢迎收听今天的科技播客，我们来聊聊全双工语音模型。",
            group="Podcast",
        )
        en_proj = schema.example_project_payload()
        en_proj["speakers"]["host_b"]["preset_id"] = zh_preset.key
        mismatches = speakers.check_language_mismatches(en_proj, self.runtime)
        self.assertTrue(any("Chinese" in m and "English" in m for m in mismatches))

    def test_haru_boundary_pad_fade_and_vllm_default_config(self) -> None:
        proj = schema.new_project_payload("vLLM Default")
        cfg = haru_serving.HaruServerConfig.from_project(proj)
        self.assertEqual(cfg.backend, "haru_vllm")
        self.assertEqual(cfg.model_path, "higurashi-ai/Haru-122B-A10B-Preview-NVFP4")
        self.assertEqual(cfg.realtime_ws_urls[0], "ws://127.0.0.1:8098/v1/realtime?duplex=1")

        # Legacy saved projects referencing removed sglang_omni normalize cleanly to haru_vllm.
        legacy = schema.normalize_project({**proj, "serving": {"backend": "sglang_omni", "model_path": "higurashi-ai/Haru-4B"}})
        self.assertEqual(legacy["serving"]["backend"], "haru_vllm")

        # Verify ANSI-stripped Drama-3-style startup log line parsing (handles tqdm \r progress updates).
        srv = haru_serving.ManagedHaruServer(self.runtime, cfg)
        srv.log_path = self.root / "haru-startup.log"
        srv.log_path.write_text(
            "\x1b[32mFetching 12 files:  25%\x1b[0m\rFetching 12 files: 100%|####| 12/12\n"
            "2026-12-06 [INFO] Loading model weights...\n",
            encoding="utf-8",
        )
        self.assertIn("Loading model weights", srv.last_log_line())
        self.assertNotIn("\x1b", srv.log_tail(5))

        # Verify haru_vllm shares the native vLLM-Omni install stack with Breeze-TTS-2 & selects deploy presets.
        cmds = haru_serving._haru_vllm_install_commands(self.root / "venv")
        joined = " ".join(" ".join(c) for c in cmds)
        self.assertIn("vllm==0.34.0", joined)
        self.assertIn("vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@", joined)
        self.assertIn("uninstall", joined)
        self.assertNotIn("#subdirectory=haru_vllm", joined)
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-122B-A10B-Preview-NVFP4"), "haru_122b_nvfp4")
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-4B"), "haru")
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-122B-A10B-Preview"), "haru_122b")
        serve_cmd = haru_serving._vllm_serve_command("/venv/bin/vllm", "/models/haru", "/cfg/haru_122b_nvfp4.yaml", 8098)
        self.assertIn("--stage-init-timeout", serve_cmd)
        self.assertIn("--init-timeout", serve_cmd)
        self.assertIn("1800", serve_cmd)
        self.assertNotIn("--stage-overrides", serve_cmd)
        self.assertNotIn("--enable-sleep-mode", serve_cmd)
        sleep_cmd = haru_serving._vllm_serve_command(
            "/venv/bin/vllm", "/models/haru", "/cfg/haru_122b_nvfp4.yaml", 8098, enable_sleep_mode=True
        )
        self.assertNotIn("--enable-sleep-mode", sleep_cmd)
        self.assertIn("--stage-overrides", sleep_cmd)
        self.assertEqual(
            json.loads(sleep_cmd[sleep_cmd.index("--stage-overrides") + 1]),
            {"0": {"enable_sleep_mode": True}},
        )

        # Verify haru_vllm /v1/realtime?duplex=1 cross-wired WebSocket handshake & pcm_f32le streaming protocol.
        import base64

        frame_pcm16_b64 = base64.b64encode(bytes(schema.FRAME_SAMPLES * 2)).decode("ascii")

        class _FakeVllmRealtimeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.queue: list[dict] = []
                self.closed = False

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                self.sent.append(msg)
                t = msg.get("type")
                if t == "session.update":
                    self.queue.append({"type": "session.created"})
                elif t == "input_audio_buffer.append":
                    self.queue.append({"type": "response.output_audio_transcript.delta", "delta": "hi"})
                    self.queue.append({"type": "response.output_audio.delta", "delta": frame_pcm16_b64, "done": len(self.sent) >= 3})

            def recv(self) -> str:
                return json.dumps(self.queue.pop(0))

            def close(self) -> None:
                self.closed = True

        socks = [_FakeVllmRealtimeWS(), _FakeVllmRealtimeWS()]
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=socks):
            out_a, out_b = haru_serving._run_crosswired_websocket_scene(
                cfg,
                ref_a_b64=frame_pcm16_b64,
                ref_b_b64=frame_pcm16_b64,
                card_a={"instructions": "Card A", "is_first_speaker": True},
                card_b={"instructions": "Card B", "is_first_speaker": False},
                guidance_scale=1.7,
                max_frames=3,
            )
        self.assertEqual(len(out_a), len(out_b))
        self.assertEqual(len(out_a) % schema.FRAME_SAMPLES, 0)
        self.assertEqual(socks[0].sent[0]["type"], "session.update")
        self.assertEqual(socks[0].sent[0]["session"]["input_audio_format"], "pcm_f32le")
        self.assertTrue(socks[0].sent[0]["session"]["ref_audio"].startswith("data:audio/wav;base64,"))
        self.assertTrue(socks[0].sent[0]["session"]["extra_body"]["speak_first"])
        self.assertEqual(socks[0].sent[0]["session"]["extra_body"]["eop_bias"], haru_serving.DEFAULT_EOP_BIAS)
        self.assertFalse(socks[1].sent[0]["session"]["extra_body"]["speak_first"])
        self.assertEqual(socks[1].sent[0]["session"]["extra_body"]["eop_bias"], haru_serving.DEFAULT_EOP_BIAS)
        self.assertEqual(socks[0].sent[1]["type"], "input_audio_buffer.append")
        self.assertEqual(socks[0].sent[1]["format"], "pcm_f32le")
        self.assertEqual(socks[0].sent[1]["sample_rate_hz"], 24000)
        self.assertTrue(socks[0].closed and socks[1].closed)

        # Unequal lengths get padded to identical N * 3200 + 5 mutual PAD frames + 30ms cosine fade.
        raw_a = np.full(10000, 0.2, dtype=np.float32)
        raw_b = np.full(13000, -0.2, dtype=np.float32)
        a, b = haru_serving.apply_boundary_pad_and_fade(raw_a, raw_b)
        self.assertEqual(len(a), len(b))
        self.assertEqual(len(a) % schema.FRAME_SAMPLES, 0)
        self.assertGreaterEqual(len(a), 13000 + schema.MUTUAL_PAD_FRAMES * schema.FRAME_SAMPLES)
        self.assertLess(abs(float(a[-1])), 1e-4)
        self.assertLess(abs(float(b[-1])), 1e-4)

        # Managed local haru_vllm sleep() uses vLLM-Omni 0.34 /v1/omni/sleep -> /v1/omni/wakeup -> /resume when
        # sleep is enabled and host RAM fits, and falls back to stop() when RAM is tight or sleep fails.
        from types import SimpleNamespace

        log_file = self.root / "haru-stage0-crash.log"
        log_file.write_text("INFO starting\nCUDA out of memory in stage 0\n", encoding="utf-8")
        srv = haru_serving.ManagedHaruServer(self.runtime, cfg)
        srv.log_path = log_file
        stopped_calls = {"n": 0}
        srv.running = lambda: True  # type: ignore[method-assign]
        srv.stop = lambda: stopped_calls.__setitem__("n", stopped_calls["n"] + 1)  # type: ignore[method-assign]

        # 1) When sleep was not enabled on launch (_sleep_enabled=False), sleep() stops directly without HTTP calls.
        with mock.patch("h3_app.podcast.haru_serving.requests.post") as mock_post:
            self.assertTrue(srv.sleep())
            mock_post.assert_not_called()
        self.assertEqual(stopped_calls["n"], 1)

        # 2) When sleep is enabled and host RAM fits, sleep() calls /v1/omni/sleep and wake() calls wakeup + /resume.
        srv._sleep_enabled = True
        with (
            mock.patch("h3_app.podcast.haru_serving._can_sleep_in_host_ram", return_value=True),
            mock.patch("h3_app.podcast.haru_serving.requests.post", return_value=SimpleNamespace(status_code=200)) as mock_post,
        ):
            self.assertTrue(srv.sleep())
            self.assertTrue(srv.sleeping)
            self.assertEqual(stopped_calls["n"], 1)
            self.assertEqual(mock_post.call_args.args[0], f"{cfg.base_url}/v1/omni/sleep")
            self.assertEqual(mock_post.call_args.kwargs["json"], {"stage_ids": [0], "level": 1})

            mock_post.reset_mock()
            self.assertTrue(srv.wake())
            self.assertFalse(srv.sleeping)
            wake_urls = [c.args[0] for c in mock_post.call_args_list]
            self.assertEqual(wake_urls, [f"{cfg.base_url}/v1/omni/wakeup", f"{cfg.base_url}/resume"])

        # 3) If /v1/omni/sleep fails, fall back cleanly to stop() and disable future sleep attempts on this instance.
        with (
            mock.patch("h3_app.podcast.haru_serving._can_sleep_in_host_ram", return_value=True),
            mock.patch("h3_app.podcast.haru_serving.requests.post", return_value=SimpleNamespace(status_code=500)),
        ):
            self.assertTrue(srv.sleep())
            self.assertFalse(srv.sleeping)
            self.assertFalse(srv._sleep_enabled)
            self.assertEqual(stopped_calls["n"], 2)

        # 4) Dead Stage-0 replica errors must stop the orphaned server and attach the log tail.
        prev_srv = haru_serving._HARU_SERVER
        try:
            haru_serving._HARU_SERVER = srv
            err_text = haru_serving._format_realtime_error("host_a", "stage 0 has no live replica")
        finally:
            haru_serving._HARU_SERVER = prev_srv
        self.assertEqual(stopped_calls["n"], 3)
        self.assertIn("Stopped the orphaned haru_vllm frontend", err_text)
        self.assertIn("CUDA out of memory in stage 0", err_text)

        # 5) Cgroup v2 page-cache accounting: a 180 GiB container with ~114 GiB of clean cached
        # safetensors files must still see ~160+ GiB available for Haru-122B-NVFP4 Level-1 sleep,
        # whereas non-reclaimable anon/shmem stays counted as used.
        from h3_app.workers import vllm_omni as omni_worker

        gib = 1024 ** 3
        cg_root = self.root / "fake_cg"
        proc_dir, cg_dir = cg_root / "proc", cg_root / "cgroup"
        (proc_dir / "self").mkdir(parents=True)
        cg_dir.mkdir(parents=True)
        (proc_dir / "meminfo").write_text(f"MemAvailable: {170 * 1024 * 1024} kB\n", encoding="utf-8")
        (proc_dir / "self" / "cgroup").write_text("0::/\n", encoding="utf-8")
        (cg_dir / "memory.max").write_text(str(180 * gib), encoding="utf-8")
        (cg_dir / "memory.current").write_text(str(119 * gib), encoding="utf-8")
        (cg_dir / "memory.stat").write_text(
            f"anon {5 * gib}\n"
            f"file {114 * gib}\n"
            f"inactive_file {74 * gib}\n"
            f"active_file {40 * gib}\n"
            f"shmem 0\n"
            f"file_dirty {2 * gib}\n"
            f"file_writeback 0\n"
            f"slab_reclaimable {1 * gib}\n",
            encoding="utf-8",
        )
        avail = omni_worker.available_host_ram_gib(proc=proc_dir, cgroup=cg_dir)
        self.assertEqual(avail, 170.0)  # min(170 MemAvailable, 180 - (119 - 113) = 174)
        with mock.patch("h3_app.workers.vllm_omni.available_host_ram_gib", return_value=avail):
            self.assertTrue(haru_serving._can_sleep_in_host_ram(haru_serving.HARU_DEFAULT_MODEL))

        # Non-reclaimable shmem/tmpfs (e.g. RAM-disk models) must NOT be counted as reclaimable.
        (cg_dir / "memory.stat").write_text(
            f"anon {5 * gib}\n"
            f"file {114 * gib}\n"
            f"inactive_file 0\n"
            f"active_file 0\n"
            f"shmem {114 * gib}\n"
            f"file_dirty 0\n"
            f"file_writeback 0\n"
            f"slab_reclaimable 0\n",
            encoding="utf-8",
        )
        avail_shmem = omni_worker.available_host_ram_gib(proc=proc_dir, cgroup=cg_dir)
        self.assertEqual(avail_shmem, 61.0)
        with mock.patch("h3_app.workers.vllm_omni.available_host_ram_gib", return_value=avail_shmem):
            self.assertFalse(haru_serving._can_sleep_in_host_ram(haru_serving.HARU_DEFAULT_MODEL))

    def test_isolated_alignment_sfx_mix_overlap_ass_and_export_zip(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pdir = store.project_dir(proj["project_id"])
        # Keep just sc_01 for fast audio test.
        proj["scenes"] = proj["scenes"][:1]
        sc = proj["scenes"][0]

        # Write identical N * 3200 samples isolated mono stems for sc_01.
        dur_samples = 24 * schema.FRAME_SAMPLES  # 3.2 s
        t = np.linspace(0.0, dur_samples / 24000.0, dur_samples, endpoint=False, dtype=np.float32)
        stem_a = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        stem_b = (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        pcm.write_wav(stem_a, 24000, pdir / sc["stems"]["host_a_wav"])
        pcm.write_wav(stem_b, 24000, pdir / sc["stems"]["host_b_wav"])
        sc["duration_samples"] = dur_samples

        # Test isolated per-stem alignment calls transcribe_audio separately for host_a and host_b.
        called_paths: list[Path] = []

        def fake_transcribe(src, *_args, **_kwargs):
            p = Path(src)
            called_paths.append(p)
            if "host_a" in p.name:
                return TranscriptionResult("Everyone right?", "en", [], [
                    {"word": "Everyone", "start": 0.28, "end": 0.69},
                    {"word": "right?", "start": 0.80, "end": 1.25},
                ], "qwen3_asr")
            return TranscriptionResult("Right— haha", "en", [], [
                {"word": "Right—", "start": 0.90, "end": 1.20},
                {"word": "haha", "start": 1.25, "end": 1.60},
            ], "qwen3_asr")

        with mock.patch("h3_app.audio.transcribe.transcribe_audio", side_effect=fake_transcribe):
            aligned = post.align_scene_stems(proj, pdir, 0, self.runtime, free_gpu=lambda: None)
        self.assertEqual(len(called_paths), 2)
        self.assertTrue(any("host_a.wav" in str(p) for p in called_paths))
        self.assertTrue(any("host_b.wav" in str(p) for p in called_paths))
        self.assertEqual(len(aligned), 4)

        # Test SFX Copy Prompt & Parse + Track 3 composite.
        sfx_prompt = planner.build_sfx_prompt(proj)
        self.assertIn("w_0[host_a@", sfx_prompt)
        by_scene = planner.parse_sfx_reply(
            json.dumps({
                "sfx_cues": [{
                    "scene_id": "sc_01",
                    "cue_id": "sfx_01",
                    "anchor_word_id": "w_0",
                    "offset_ms": -100,
                    "prompt": "Warm chime",
                    "duration_s": 0.5,
                    "gain_db": -10.0,
                }]
            }),
            proj,
        )
        sc["sfx_cues"] = by_scene["sc_01"]
        pcm.write_wav(
            (0.4 * np.sin(2.0 * np.pi * 660.0 * np.linspace(0, 0.4, 9600, dtype=np.float32))).astype(np.float32),
            24000,
            pdir / sc["sfx_cues"][0]["file"],
        )
        sfx_stem = post.composite_scene_sfx(proj, pdir, 0)
        self.assertTrue(sfx_stem.is_file())

        # Step 5: 3-Bus Mixdown (32 kHz), overlap ASS (\kf + stacked HostA/HostB), and Zip bundle.
        mix_info = post.build_episode_stems_and_master(proj, pdir)
        self.assertEqual(mix_info["export_sample_rate"], 32000)
        for key in ("track_1_host_a", "track_2_host_b", "track_3_sfx", "podcast_master_stereo"):
            self.assertTrue(Path(mix_info[key]).is_file())

        ass_text = post.format_overlap_ass(proj, pdir)
        self.assertIn("Style: HostA", ass_text)
        self.assertIn("Style: HostB", ass_text)
        self.assertIn(r"\kf", ass_text)
        self.assertIn("Dialogue: 0,", ass_text)
        self.assertIn("Dialogue: 1,", ass_text)

        with mock.patch.object(post, "_build_mix", side_effect=AssertionError("redundant remix")):
            bundle = post.build_export_bundle_zip(proj, pdir)
        with zipfile.ZipFile(bundle, "r") as zf:
            names = set(zf.namelist())
        for expected in (
            "track_1_host_a.wav",
            "track_2_host_b.wav",
            "track_3_sfx.wav",
            "podcast_master_stereo.wav",
            "scenes/scene_01/host_a.wav",
            "scenes/scene_01/host_b.wav",
            "scenes/scene_01/sfx.wav",
            "episode.ass",
            "episode.srt",
            "episode.vtt",
            "words_aligned.json",
            "podcast_project.json",
        ):
            self.assertIn(expected, names)

        proj["speakers"]["host_a"]["pan"] = 0.77
        outputs = post.current_mix(proj, pdir)
        self.assertNotIn(post.MASTER, outputs)
        self.assertIn("track_1_host_a", outputs)
        post.build_export_bundle_zip(proj, pdir)
        self.assertIn(post.MASTER, post.current_mix(proj, pdir))
        proj["export_sample_rate"] = 48000
        self.assertFalse(post.current_mix(proj, pdir))
        proj["export_sample_rate"] = 32000
        Path(mix_info["track_2_host_b"]).unlink()
        self.assertFalse(post.current_mix(proj, pdir))


class PodcastFastApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="podcast-api-")
        self.root = Path(self._tmp.name)
        self.runtime = _make_runtime(self.root)
        self._env_patch = mock.patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "ws")})
        self._env_patch.start()
        self.store = WorkspaceStore(self.root / "ws_store")
        self._jobs_patch = mock.patch.object(JOBS, "store", self.store)
        self._jobs_patch.start()
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(
            app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self._jobs_patch.stop()
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_podcast_page_and_api_end_to_end(self) -> None:
        html_resp = self.client.get("/podcast/")
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("Podcast Studio", html_resp.text)
        self.assertIn("Copy prompt &amp; Parse", html_resp.text)

        boot = self.client.get("/podcast/api/boot").json()
        self.assertEqual(boot["serving_backends"][0]["id"], "haru_vllm")
        self.assertNotIn("sglang_omni", [b["id"] for b in boot["serving_backends"]])

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        self.assertEqual(len(created["project"]["scenes"]), 4)

        # Copy script prompt & parse pasted JSON reply.
        prompt_res = self.client.post(f"/podcast/api/project/script/prompt?id={pid}", json={"scene_count": 2}).json()
        self.assertIn("haru_cues", prompt_res["prompt"])

        pasted = json.dumps({
            "title": "Parsed Podcast",
            "scenes": [{
                "scene_id": "sc_01",
                "title": "Beat One",
                "first_speaker": "host_a",
                "display_script": [
                    {"speaker": "host_a", "text": "Hello listeners!"},
                    {"speaker": "host_b", "text": "Great to be here."},
                ],
                "haru_cues": {
                    "situation_a": "Greet listeners warmly.",
                    "situation_b": "Respond happily.",
                },
            }],
        })
        parsed = self.client.post(f"/podcast/api/project/script/parse?id={pid}", json={"reply": pasted}).json()
        self.assertEqual(parsed["project"]["title"], "Parsed Podcast")
        self.assertEqual(len(parsed["project"]["scenes"]), 1)

        # Upload 4s reference clip and bind to Host A.
        wav_bytes = _tone_wav_bytes(4.2, rate=24000, lead_silence_s=0.3, trail_silence_s=0.3)
        up = self.client.post(
            "/podcast/api/project/speakers/upload",
            data={"id": pid, "role": "host_a", "name": "Alex Mic", "group": "Podcast"},
            files={"file": ("alex.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(up.status_code, 200, up.text)
        self.assertEqual(up.json()["project"]["speakers"]["host_a"]["name"], "Alex Mic")

        # Copy SFX prompt & parse SFX reply.
        sfx_p = self.client.post(f"/podcast/api/project/sfx/prompt?id={pid}").json()
        self.assertIn("sfx_cues", sfx_p["prompt"])
        sfx_applied = self.client.post(
            f"/podcast/api/project/sfx/parse?id={pid}",
            json={"reply": json.dumps({"sfx_cues": [{"scene_id": "sc_01", "cue_id": "sfx_01", "offset_ms": 0, "prompt": "Soft intro chime", "duration_s": 1.2, "gain_db": -10.0}]})},
        ).json()
        self.assertEqual(len(sfx_applied["project"]["scenes"][0]["sfx_cues"]), 1)

        # Subtitles & VRAM evict endpoints respond cleanly.
        ass = self.client.get(f"/podcast/api/project/subtitles/ass?id={pid}")
        self.assertEqual(ass.status_code, 200)
        self.assertIn("Style: HostA", ass.text)

        evict = self.client.post(f"/podcast/api/vram/evict?id={pid}").json()
        self.assertIn("vram", evict)

        # Security: malicious stem/cue path traversal in PATCH is canonically rewritten inside scenes/<scene_id>/.
        patched = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={
                "scenes": [{
                    "scene_id": "sc_01",
                    "order": 0,
                    "title": "Sanitized",
                    "stems": {
                        "host_a_wav": "../../etc/passwd",
                        "host_b_wav": "../escape.wav",
                        "sfx_wav": "/abs/path.wav",
                    },
                    "sfx_cues": [{
                        "cue_id": "../bad",
                        "prompt": "Soft tap",
                        "file": "../../secret.wav",
                    }],
                }]
            },
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        sanitized_sc = patched.json()["project"]["scenes"][0]
        self.assertEqual(sanitized_sc["stems"]["host_a_wav"], "scenes/sc_01/host_a.wav")
        self.assertEqual(sanitized_sc["sfx_cues"][0]["file"], "scenes/sc_01/sfx_01.wav")

        # Security: non-http(s) Haru endpoint URL is rejected cleanly.
        bad_url = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={"serving": {"endpoint_url": "file:///etc/passwd"}},
        )
        self.assertEqual(bad_url.status_code, 400)

        # Duplicate scene_ids from an external LLM reply are deduplicated cleanly.
        dup_reply = json.dumps({
            "title": "Dedup Check",
            "scenes": [
                {"scene_id": "sc_01", "title": "First", "display_script": [{"speaker": "host_a", "text": "One"}]},
                {"scene_id": "sc_01", "title": "Second", "display_script": [{"speaker": "host_b", "text": "Two"}]},
            ],
        })
        deduped = self.client.post(f"/podcast/api/project/script/parse?id={pid}", json={"reply": dup_reply}).json()
        self.assertEqual([s["scene_id"] for s in deduped["project"]["scenes"]], ["sc_01", "sc_02"])

        # Background run_job execution test: design both missing voices from pre-filled guidelines.
        import time

        designed_roles: list[str] = []

        def fake_design_and_save(name, description, preview_text, runtime, **_kwargs):
            designed_roles.append(name)
            wav_tmp = self.root / f"vd_{name}.wav"
            wav_tmp.write_bytes(_tone_wav_bytes(4.0, rate=24000))
            return speakers.save_uploaded_preset(
                name=name,
                upload_path=wav_tmp,
                runtime=runtime,
                transcript=preview_text,
                description=description,
                group="Podcast",
            )

        with mock.patch("h3_app.podcast.speakers.design_and_save_preset", side_effect=fake_design_and_save):
            # Host A already has an uploaded preset bound from earlier in this test, so default only_missing=True designs only Host B.
            vd_start = self.client.post(f"/podcast/api/project/speakers/design?id={pid}", json={"role": "both"})
            self.assertEqual(vd_start.status_code, 200, vd_start.text)
            vd_run_id = vd_start.json()["run"]["id"]
            deadline = time.monotonic() + 5.0
            vd_state = None
            while time.monotonic() < deadline:
                vd_state = self.client.get(f"/podcast/api/runs/{vd_run_id}").json()["run"]
                if not vd_state["active"]:
                    break
                time.sleep(0.05)
            self.assertIsNotNone(vd_state)
            self.assertFalse(vd_state["active"])
            self.assertIsNone(vd_state["error"], f"Voice design run failed: {vd_state}")
            self.assertEqual(designed_roles, ["Maya"])
            updated_proj = self.client.get(f"/podcast/api/project?id={pid}").json()["project"]
            self.assertTrue(updated_proj["speakers"]["host_a"]["preset_id"])
            self.assertTrue(updated_proj["speakers"]["host_b"]["preset_id"])

            # With only_missing=False (or when both are already bound), role="both" regenerates both hosts.
            designed_roles.clear()
            vd_all = self.client.post(f"/podcast/api/project/speakers/design?id={pid}", json={"role": "both", "only_missing": False})
            self.assertEqual(vd_all.status_code, 200, vd_all.text)
            vd_all_id = vd_all.json()["run"]["id"]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                vd_state = self.client.get(f"/podcast/api/runs/{vd_all_id}").json()["run"]
                if not vd_state["active"]:
                    break
                time.sleep(0.05)
            self.assertFalse(vd_state["active"])
            self.assertIsNone(vd_state["error"], f"Voice design both run failed: {vd_state}")
            self.assertEqual(len(designed_roles), 2)

        # Background run_job execution test: render route executes through real JOBS.accept + execute_accepted.
        def fake_render(project, project_dir, scene_index, _runtime, **_kwargs):
            sc = project["scenes"][scene_index]
            samples = np.zeros(12 * schema.FRAME_SAMPLES, dtype=np.float32)
            pcm.write_wav(samples, 24000, project_dir / sc["stems"]["host_a_wav"])
            pcm.write_wav(samples, 24000, project_dir / sc["stems"]["host_b_wav"])
            sc["duration_samples"] = len(samples)
            return {"scene_id": sc["scene_id"], "duration_samples": len(samples)}

        class _FakeReadyServer:
            def ensure_ready(self, *_args, **_kwargs):
                pass

        with mock.patch("h3_app.podcast.haru_serving.shared_haru_server", return_value=_FakeReadyServer()):
            with mock.patch("h3_app.podcast.haru_serving.render_dual_stem_scene", side_effect=fake_render):
                started = self.client.post(f"/podcast/api/project/render?id={pid}", json={})
                self.assertEqual(started.status_code, 200, started.text)
                run_id = started.json()["run"]["id"]
                deadline = time.monotonic() + 5.0
                run_state = None
                while time.monotonic() < deadline:
                    run_state = self.client.get(f"/podcast/api/runs/{run_id}").json()["run"]
                    if not run_state["active"]:
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(run_state)
                self.assertFalse(run_state["active"])
                self.assertIsNone(run_state["error"], f"Render run failed: {run_state}")

    def test_podcast_frontend_assets_and_browser_copy_prompt_and_gemini_models(self) -> None:
        import re

        # Verify common.js and podcast JS modules load cleanly, export/import H3PageCommon, and match every DOM ID.
        common_resp = self.client.get("/page-common/common.js")
        self.assertEqual(common_resp.status_code, 200)
        self.assertIn("H3PageCommon", common_resp.text)
        html_text = self.client.get("/podcast/").text
        html_ids = set(re.findall(r'id="([^"]+)"', html_text))
        for asset in ("app.js", "mixer.js", "live.js"):
            js_resp = self.client.get(f"/podcast/{asset}")
            self.assertEqual(js_resp.status_code, 200, f"Missing asset {asset}")
            if asset == "app.js":
                self.assertIn("window.H3PageCommon", js_resp.text)
                self.assertNotIn("window.H3Common", js_resp.text)
            js_ids = set(re.findall(r'\$\("([^"]+)"\)', js_resp.text))
            self.assertEqual(sorted(js_ids - html_ids), [], f"{asset} references missing HTML element IDs")

        try:
            from playwright.sync_api import sync_playwright
            import threading
            import uvicorn
        except ImportError:
            self.skipTest("Browser regression requires Playwright and Uvicorn")

        def _launch_browser(pw):
            for opts in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
                try:
                    return pw.chromium.launch(**opts)
                except Exception:
                    continue
            return None

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(
            app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            pass
        port = server.servers[0].sockets[0].getsockname()[1]
        errors: list[str] = []
        try:
            with sync_playwright() as p:
                browser = _launch_browser(p)
                if browser is None:
                    self.skipTest("No Chromium browser available")
                ctx = browser.new_context(permissions=["clipboard-read", "clipboard-write"])
                page = ctx.new_page()
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.goto(f"http://127.0.0.1:{port}/podcast/", wait_until="networkidle")
                page.wait_for_function("document.querySelector('#podcast-llm-banner .h3-global-llm-banner') !== null")
                banner_text = page.text_content("#podcast-llm-banner") or ""
                self.assertIn("Global LLM", banner_text)

                # Verify global dark/light setting sync via localStorage & ?__theme.
                page.goto(f"http://127.0.0.1:{port}/podcast/?__theme=dark", wait_until="networkidle")
                self.assertEqual(page.evaluate("document.documentElement.dataset.theme"), "dark")
                page.goto(f"http://127.0.0.1:{port}/podcast/?__theme=light", wait_until="networkidle")
                self.assertEqual(page.evaluate("document.documentElement.dataset.theme"), "light")

                # Planner defaults hidden when an episode already has chapters; toggle it open to re-plan.
                self.assertFalse(page.is_visible("#script-planner-rail"))
                page.click("#btn-toggle-planner")
                self.assertTrue(page.is_visible("#script-planner-rail"))

                # Switch to Copy prompt & Parse tab, copy prompt, and parse pasted JSON reply.
                page.click("#tab-writer-paste")
                self.assertTrue(page.is_visible("#panel-writer-paste"))
                self.assertFalse(page.is_visible("#panel-writer-built"))

                page.click("#btn-copy-script-prompt")
                page.wait_for_function("!document.getElementById('toast').hidden")
                self.assertIn("copied", (page.text_content("#toast") or "").lower())

                reply = json.dumps({
                    "title": "Browser Parsed Episode",
                    "speakers": {
                        "host_a": {
                            "name": "Devon",
                            "voice_description": "A male voice: early thirties, resonant baritone with calm studio delivery. Clean dry studio speech, no music or noise.",
                            "preview_text": "Welcome to our studio session. Today we are testing automatic voice briefs so you can synthesize hosts with a single click.",
                        },
                        "host_b": {
                            "name": "Nadia",
                            "voice_description": "A female voice: late twenties, crisp bright alto with lively conversational rhythm. Clean dry studio speech, no music or noise.",
                            "preview_text": "Every host brief arrives pre-filled right inside the Voice Design tab. That keeps casting fast and consistent across episodes.",
                        },
                    },
                    "scenes": [{
                        "scene_id": "sc_01",
                        "title": "Parsed Scene One",
                        "first_speaker": "host_b",
                        "display_script": [
                            {"speaker": "host_b", "text": "Testing copy prompt and parse!"},
                            {"speaker": "host_a", "text": "Works cleanly."},
                        ],
                        "haru_cues": {
                            "situation_a": "Listen and confirm.",
                            "situation_b": "Open excitedly.",
                        },
                    }],
                })
                page.fill("#script-paste-reply", reply)
                page.click("#btn-parse-script-reply")
                page.wait_for_function("document.getElementById('episode-title').value === 'Browser Parsed Episode'")

                # Verify Step 2 Voice Design is pre-filled with parsed voice guidelines for Host A & Host B.
                page.click(".step[data-step='speakers']")
                page.click("#speaker-path-seg button[data-path='design']")
                self.assertEqual(page.input_value("#design-spk-name"), "Devon")
                self.assertIn("A male voice:", page.input_value("#design-spk-desc"))
                self.assertIn("automatic voice briefs", page.input_value("#design-spk-text"))
                # Switch to Host B and confirm Host B's voice design brief loads automatically.
                page.click("#host-slots .host-card.is-b button:has-text('Select')")
                self.assertEqual(page.input_value("#design-spk-name"), "Nadia")
                self.assertIn("A female voice:", page.input_value("#design-spk-desc"))
                self.assertIn("Voice Design tab", page.input_value("#design-spk-text"))

                # Verify all 6 screens (Steps 1–5 + Live Studio) + language & parallel controls render with zero JS errors.
                for step in ("speakers", "render", "align", "mix", "live", "script"):
                    page.click(f".step[data-step='{step}']")
                    self.assertTrue(page.is_visible(f"#screen-{step}"))
                page.fill("#episode-title", "Edited before language change")
                with page.expect_response(lambda r: r.request.method == "PATCH"):
                    page.select_option("#project-language", "zh")
                self.assertEqual(page.input_value("#episode-title"), "Edited before language change")
                current_pid = page.input_value("#project-select")
                self.assertEqual(ctx.request.get(f"http://127.0.0.1:{port}/podcast/api/project?id={current_pid}").json()["project"]["title"],
                                 "Edited before language change")
                page.select_option("#edit-scene-language", "en")
                page.click(".step[data-step='render']")
                page.select_option("#render-parallel-select", "4")
                page.wait_for_function("(document.getElementById('render-chain-strip').textContent || '').includes('4× parallel')")
                self.assertIn("4× parallel", page.text_content("#render-chain-strip") or "")
                # Saving serving config in the Haru Server popover must preserve parallel_scenes=4.
                page.click("#serving-menu summary")
                with page.expect_response(lambda r: r.request.method == "PATCH"):
                    page.click("#btn-save-serving")
                self.assertEqual(page.input_value("#render-parallel-select"), "4")
                # Deleting an earlier chapter then adding a blank chapter must allocate a unique sc_XX ID.
                page.click(".step[data-step='script']")
                page.click("#btn-add-scene")
                page.click("#scene-list .scene-item:first-child")
                page.click("#btn-delete-scene")
                page.click("#btn-add-scene")
                scene_labels = page.eval_on_selector_all("#scene-list .scene-item strong", "els => els.map(e => e.textContent.split(' · ')[0])")
                self.assertEqual(len(scene_labels), len(set(scene_labels)), f"Duplicate scene IDs after delete+add: {scene_labels}")
                page.click(".step[data-step='live']")
                self.assertIn("MP3", page.text_content("#live-stream-meta") or "")
                page.select_option("#live-scenario-select", "ai_coders")
                self.assertIn("software engineers", page.input_value("#live-topic"))
                self.assertEqual(page.input_value("#live-language"), "en")
                page.select_option("#live-scenario-select", "zh_ai_creators")
                self.assertEqual(page.input_value("#live-language"), "zh")
                # Open Scenario Manager & AI Create drawer, parse a pasted LLM scenario, verify it loads cleanly.
                page.click("#btn-live-scn-toggle")
                self.assertTrue(page.is_visible("#live-scenario-drawer"))
                page.click("#tab-live-llm-paste")
                self.assertTrue(page.is_visible("#panel-live-llm-paste"))
                scn_reply = json.dumps({
                    "name": "Time-Traveling Chefs",
                    "language": "en",
                    "topic": "Which street food changed culinary history forever?",
                    "background": "Two rival chefs meet in a midnight kitchen across eras.",
                    "persona_a": "Dramatic Michelin purist who defends classic technique.",
                    "persona_b": "Chaotic night-market fanatic who roasts fine dining.",
                    "twist": "A surprise judge walks in asking for instant ramen.",
                    "first_speaker": "host_b",
                })
                page.fill("#live-llm-paste-reply", scn_reply)
                page.click("#btn-live-llm-parse")
                page.wait_for_function("document.getElementById('live-topic').value.includes('street food')")
                self.assertIn("Michelin purist", page.input_value("#live-persona-a"))
                self.assertIn("instant ramen", page.input_value("#live-twist"))
                page.click(".step[data-step='align']")
                page.click("#tab-sfx-llm")
                self.assertTrue(page.is_visible("#panel-sfx-llm"))
                page.click("#btn-copy-sfx-prompt")
                page.wait_for_function("document.getElementById('toast').textContent.toLowerCase().includes('sfx')")
                # Reopening a project restores stored bus settings. Same-project redraws preserve edits.
                api_url = f"http://127.0.0.1:{port}/podcast/api"
                other = ctx.request.post(f"{api_url}/projects", data={"title": "Mixer regression"}).json()["project"]
                other_id = other["project_id"]
                save = ctx.request.patch(f"{api_url}/project?id={other_id}", data={
                    "speakers": {"host_a": {"volume_db": -6}, "host_b": {"volume_db": 6}},
                    "sfx_bus": {"pan": -0.4, "gain_db": -12},
                })
                self.assertTrue(save.ok)
                page.reload(wait_until="networkidle")
                page.select_option("#project-select", current_pid)
                page.wait_for_function("document.querySelector('#episode-title').value === 'Edited before language change'")
                page.select_option("#project-select", other_id)
                page.wait_for_function("document.querySelector('#episode-title').value === 'Mixer regression'")
                page.click(".step[data-step='mix']")
                for bus, db in (("a", -6), ("b", 6), ("sfx", -12)):
                    self.assertAlmostEqual(float(page.input_value(f"#bus-vol-{bus}")), 10 ** (db / 20), places=3)
                self.assertEqual(float(page.input_value("#bus-pan-sfx")), -0.4)
                page.locator("#bus-pan-a").evaluate("el => { el.value = '0.55'; el.dispatchEvent(new Event('input')); }")
                page.click(".step[data-step='script']")
                page.click(".step[data-step='mix']")
                self.assertEqual(float(page.input_value("#bus-pan-a")), 0.55)
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=3)
        self.assertEqual(errors, [])

    def test_live_simulator_mp3_streaming_hot_pivot_and_save(self) -> None:
        import base64
        import shutil
        import threading

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is not available on PATH")

        # 1) Direct LiveMp3Encoder test: produces valid MP3 frames and compresses well vs raw PCM16.
        mp3_chunks: list[bytes] = []
        enc = live.LiveMp3Encoder(sample_rate=24000, bitrate_kbps=96, on_chunk=mp3_chunks.append)
        ts = np.arange(schema.FRAME_SAMPLES, dtype=np.float32) / 24000.0
        tone_a = (0.25 * np.sin(2.0 * np.pi * 440.0 * ts)).astype(np.float32)
        tone_b = (0.25 * np.sin(2.0 * np.pi * 660.0 * ts)).astype(np.float32)
        raw_pcm_bytes = 0
        for _ in range(10):
            enc.write_stereo_float(tone_a, tone_b)
            raw_pcm_bytes += schema.FRAME_SAMPLES * 2 * 2
        enc.close()
        mp3_blob = b"".join(mp3_chunks)
        self.assertGreater(len(mp3_blob), 1000)
        self.assertEqual(mp3_blob[0], 0xFF)
        self.assertEqual(mp3_blob[1] & 0xE0, 0xE0)
        self.assertLess(len(mp3_blob), raw_pcm_bytes // 5, "96 kbps MP3 should be >5x smaller than stereo PCM16")

        # 2) Create project + bind presets for Host A and Host B.
        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        wav_bytes = _tone_wav_bytes(4.0, rate=24000)
        for role, name in (("host_a", "Alex"), ("host_b", "Maya")):
            up = self.client.post(
                "/podcast/api/project/speakers/upload",
                data={"id": pid, "role": role, "name": name, "group": "Podcast"},
                files={"file": (f"{name.lower()}.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(up.status_code, 200, up.text)

        frame_pcm16_b64 = base64.b64encode((tone_a * 32767.0).astype("<i2").tobytes()).decode("ascii")
        opened_cards: list[str] = []

        class _FakeLiveHaruWS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.queue: list[dict] = []
                self.ticks = 0

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "session.update":
                    opened_cards.append(str(msg.get("session", {}).get("instructions") or ""))
                    self.queue.append({"type": "session.created"})
                elif t == "input_audio_buffer.append":
                    self.ticks += 1
                    word = "Hello " if self.idx % 2 == 0 else "Indeed "
                    self.queue.append({"type": "response.output_audio_transcript.delta", "delta": word})
                    self.queue.append({"type": "response.output_audio.delta", "delta": frame_pcm16_b64})

            def recv(self) -> str:
                return json.dumps(self.queue.pop(0))

            def close(self) -> None:
                pass

        sock_counter = {"n": 0}

        def _fake_open(_cfg, **_kwargs):
            idx = sock_counter["n"]
            sock_counter["n"] += 1
            return _FakeLiveHaruWS(idx)

        # 3) Full WebSocket live session with ws_mp3 binary audio, runtime mix, runtime hot-pivot, and save!
        json_events: list[dict] = []
        ws_mp3_bytes = bytearray()
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_fake_open):
            with self.client.websocket_connect(f"/podcast/api/live/ws?id={pid}") as ws:
                ws.send_json({
                    "type": "start",
                    "audio_transport": "ws_mp3",
                    "topic": "AI coding agents",
                    "background": "Two hosts debating autonomous coding tools.",
                    "persona_a": "Bold optimist founder.",
                    "persona_b": "Skeptical systems engineer.",
                    "first_speaker": "host_a",
                    "pace_realtime": False,
                    "max_ticks": 10,
                })
                pivoted_sent = False
                while True:
                    raw_msg = ws.receive()
                    if raw_msg["type"] == "websocket.close":
                        break
                    if raw_msg.get("bytes") is not None:
                        ws_mp3_bytes.extend(raw_msg["bytes"])
                    elif raw_msg.get("text") is not None:
                        ev = json.loads(raw_msg["text"])
                        json_events.append(ev)
                        if ev.get("type") == "frame" and ev.get("tick") == 2 and not pivoted_sent:
                            pivoted_sent = True
                            ws.send_json({"type": "mix", "vol_a": 0.9, "vol_b": 1.1, "mute_a": False, "mute_b": False})
                            ws.send_json({
                                "type": "pivot",
                                "language": "zh",
                                "topic": "突发新闻：AGI 刚刚通过图灵测试",
                                "persona_a": "突然变得谨慎而震惊的科技创始人。",
                                "twist": "一条突发新闻打断了节目！",
                                "immediate": True,
                            })
                        elif ev.get("type") == "ended":
                            break

        ready_ev = next((e for e in json_events if e.get("type") == "ready"), None)
        self.assertIsNotNone(ready_ev)
        self.assertEqual(ready_ev["audio_format"], "mp3")
        self.assertEqual(ready_ev["bitrate_kbps"], 96)
        self.assertIn("/podcast/api/live/stream.mp3?id=", ready_ev["stream_url"])

        frame_events = [e for e in json_events if e.get("type") == "frame"]
        self.assertGreaterEqual(len(frame_events), 8)
        for fe in frame_events:
            self.assertNotIn("audio_a", fe, "MP3 mode must not send raw PCM16 base64 blobs in JSON frames")
            self.assertNotIn("audio_b", fe)

        self.assertGreater(len(ws_mp3_bytes), 500, "Expected binary MP3 audio frames over WebSocket")
        self.assertEqual(ws_mp3_bytes[0], 0xFF)
        self.assertEqual(ws_mp3_bytes[1] & 0xE0, 0xE0)

        pivoted_ev = next((e for e in json_events if e.get("type") == "pivoted"), None)
        self.assertTrue(any(e.get("type") == "pivoting" for e in json_events))
        self.assertIsNotNone(pivoted_ev)
        self.assertEqual(pivoted_ev.get("language"), "zh")
        # Two initial English sessions + two hot-swapped Chinese sessions with switch cue & updated persona.
        self.assertEqual(len(opened_cards), 4)
        self.assertIn("[Your Persona]", opened_cards[0])
        self.assertIn("【你的人物设定】", opened_cards[2])
        self.assertIn("切换为自然流畅的中文", opened_cards[2])
        self.assertIn("突发新闻打断了节目", opened_cards[2])

        # 4) Save recorded live take as a new dual-stem lossless WAV chapter!
        take_id = self.client.get(f"/podcast/api/project?id={pid}").json()["live_take_id"]
        self.assertTrue(take_id)
        stale = self.client.post(f"/podcast/api/live/save?id={pid}", json={"session_id": "previous"})
        self.assertGreaterEqual(stale.status_code, 400)
        saved = self.client.post(f"/podcast/api/live/save?id={pid}", json={"title": "Live MP3 Take", "session_id": take_id})
        self.assertEqual(saved.status_code, 200, saved.text)
        saved_data = saved.json()
        self.assertIsNone(saved_data["live_take_id"])
        sid = saved_data["saved_scene_id"]
        self.assertEqual(sid, "sc_05")
        pdir = schema.PodcastStore.for_runtime(self.runtime).project_dir(pid)
        sc_saved = next(s for s in saved_data["project"]["scenes"] if s["scene_id"] == sid)
        wav_a = pdir / sc_saved["stems"]["host_a_wav"]
        wav_b = pdir / sc_saved["stems"]["host_b_wav"]
        self.assertTrue(wav_a.is_file() and wav_b.is_file())
        s_a, sr_a = pcm.decode_wav(wav_a.read_bytes())
        s_b, sr_b = pcm.decode_wav(wav_b.read_bytes())
        self.assertEqual((sr_a, sr_b), (24000, 24000))
        self.assertEqual(len(s_a), len(s_b))
        self.assertGreater(len(s_a), 0)

        # 5) Verify HTTP progressive MP3 stream fallback endpoint (`GET /podcast/api/live/stream.mp3`) yields MP3 bytes.
        stream_ready = threading.Event()
        stream_url_box: dict[str, str] = {}
        http_mp3 = bytearray()

        def _run_http_ws():
            with self.client.websocket_connect(f"/podcast/api/live/ws?id={pid}") as ws:
                ws.send_json({
                    "type": "start",
                    "audio_transport": "http_mp3",
                    "topic": "HTTP MP3 stream check",
                    "pace_realtime": True,
                    "max_ticks": 12,
                })
                while True:
                    raw_msg = ws.receive()
                    if raw_msg["type"] == "websocket.close":
                        break
                    if raw_msg.get("text"):
                        ev = json.loads(raw_msg["text"])
                        if ev.get("type") == "ready":
                            stream_url_box["url"] = ev["stream_url"]
                            stream_ready.set()
                        elif ev.get("type") == "ended":
                            break

        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_fake_open):
            t = threading.Thread(target=_run_http_ws, daemon=True)
            t.start()
            self.assertTrue(stream_ready.wait(timeout=5.0))
            with self.client.stream("GET", stream_url_box["url"]) as resp:
                self.assertEqual(resp.status_code, 200)
                self.assertTrue(resp.headers["content-type"].startswith("audio/mpeg"))
                for chunk in resp.iter_bytes():
                    http_mp3.extend(chunk)
                    if len(http_mp3) >= 1024:
                        break
            t.join(timeout=5.0)
        self.assertGreaterEqual(len(http_mp3), 1024)
        self.assertEqual(http_mp3[0], 0xFF)
        self.assertEqual(http_mp3[1] & 0xE0, 0xE0)

    def test_parallel_vllm_deploy_config_multi_scene_batch_and_language_overrides(self) -> None:
        import threading
        import time
        import yaml

        # 1) Verify deploy YAML tuning scales 2 -> 8 sessions (4 parallel scenes) with 0 extra KV-cache VRAM.
        base_yaml = self.root / "haru_122b_nvfp4.yaml"
        base_yaml.write_text(
            yaml.safe_dump({
                "pipeline": "haru",
                "session_mode": "duplex",
                "duplex_session": {"max_sessions": 2, "warmup_frames": 8},
                "stages": [{
                    "stage_id": 0,
                    "max_num_seqs": 2,
                    "max_model_len": 32768,
                    "kv_cache_memory_bytes": 8589934592,
                }],
            }),
            encoding="utf-8",
        )
        tuned_path = haru_serving.build_parallel_deploy_config(
            base_yaml, self.root / "haru_122b_nvfp4_parallel4.yaml", max_parallel_scenes=4
        )
        tuned = yaml.safe_load(tuned_path.read_text(encoding="utf-8"))
        self.assertEqual(tuned["duplex_session"]["max_sessions"], 8)
        self.assertEqual(tuned["stages"][0]["max_num_seqs"], 8)
        self.assertEqual(tuned["stages"][0]["max_model_len"], 32768)
        self.assertEqual(tuned["stages"][0]["kv_cache_memory_bytes"], 8589934592)

        # 1b) Native vllm-omni haru_122b_nvfp4.yaml defaults to 96 sessions at 4K with gpu_memory_utilization=0.95
        # and no kv_cache_memory_bytes. Tuning must cap max_sessions/max_num_seqs AND bind an explicit
        # kv_cache_memory_bytes + right-sized gpu_memory_utilization so vLLM does not grab 95% of VRAM (e.g. 170 GiB on B200).
        native_yaml = self.root / "native_haru_122b_nvfp4.yaml"
        native_yaml.write_text(
            yaml.safe_dump({
                "pipeline": "haru",
                "session_mode": "duplex",
                "duplex_session": {"max_sessions": 96, "warmup_frames": 8},
                "stages": [{
                    "stage_id": 0,
                    "moe_backend": "cutlass",
                    "mamba_ssm_cache_dtype": "bfloat16",
                    "max_num_seqs": 96,
                    "max_model_len": 4096,
                    "gpu_memory_utilization": 0.95,
                    "async_scheduling": True,
                }],
            }),
            encoding="utf-8",
        )
        tuned_native = yaml.safe_load(
            haru_serving.build_parallel_deploy_config(
                native_yaml,
                self.root / "native_haru_122b_nvfp4_parallel4.yaml",
                max_parallel_scenes=4,
                gpu_total_gib=96.0,
                max_model_len=32768,
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(tuned_native["duplex_session"]["max_sessions"], 8)
        self.assertEqual(tuned_native["stages"][0]["max_num_seqs"], 8)
        self.assertEqual(tuned_native["stages"][0]["max_model_len"], 32768)
        self.assertEqual(tuned_native["stages"][0]["kv_cache_memory_bytes"], 8 * (1024 ** 3))
        self.assertLessEqual(tuned_native["stages"][0]["gpu_memory_utilization"], 0.92)
        self.assertEqual(tuned_native["stages"][0]["moe_backend"], "cutlass")
        self.assertTrue(tuned_native["stages"][0]["async_scheduling"])

        # 1c) On a 178.4 GiB B200, native haru_122b_nvfp4.yaml must allocate only the needed KV pool
        # (24 GiB at 32K, 32 GiB at 256K) and lower gpu_memory_utilization instead of taking ~170 GiB.
        tuned_b200_32k = yaml.safe_load(
            haru_serving.build_parallel_deploy_config(
                native_yaml,
                self.root / "native_haru_122b_nvfp4_b200_32k.yaml",
                max_parallel_scenes=4,
                gpu_total_gib=178.4,
                max_model_len=32768,
                model_path="higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(tuned_b200_32k["duplex_session"]["max_sessions"], 8)
        self.assertEqual(tuned_b200_32k["stages"][0]["max_num_seqs"], 16)
        self.assertEqual(tuned_b200_32k["stages"][0]["max_model_len"], 32768)
        self.assertEqual(tuned_b200_32k["stages"][0]["kv_cache_memory_bytes"], 24 * (1024 ** 3))
        self.assertLess(tuned_b200_32k["stages"][0]["gpu_memory_utilization"], 0.70)

        tuned_b200_256k = yaml.safe_load(
            haru_serving.build_parallel_deploy_config(
                native_yaml,
                self.root / "native_haru_122b_nvfp4_b200_256k.yaml",
                max_parallel_scenes=4,
                gpu_total_gib=178.4,
                max_model_len=262144,
                model_path="higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(tuned_b200_256k["stages"][0]["max_model_len"], 262144)
        self.assertEqual(tuned_b200_256k["stages"][0]["kv_cache_memory_bytes"], 32 * (1024 ** 3))
        self.assertLess(tuned_b200_256k["stages"][0]["gpu_memory_utilization"], 0.70)

        # 1d) Even at max_parallel_scenes=1 with unknown GPU VRAM, native preset still gets bounded KV cache
        # and drops unbounded gpu_memory_utilization=0.95; explicit H3_PODCAST_HARU_KV_CACHE_GIB can lower KV.
        tuned_unknown = yaml.safe_load(
            haru_serving.build_parallel_deploy_config(
                native_yaml,
                self.root / "native_haru_122b_nvfp4_unknown.yaml",
                max_parallel_scenes=1,
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(tuned_unknown["duplex_session"]["max_sessions"], 2)
        self.assertEqual(tuned_unknown["stages"][0]["max_num_seqs"], 2)
        self.assertEqual(tuned_unknown["stages"][0]["kv_cache_memory_bytes"], 8 * (1024 ** 3))
        self.assertNotIn("gpu_memory_utilization", tuned_unknown["stages"][0])

        with mock.patch.dict(os.environ, {"H3_PODCAST_HARU_KV_CACHE_GIB": "6"}, clear=False):
            tuned_env_kv = yaml.safe_load(
                haru_serving.build_parallel_deploy_config(
                    native_yaml,
                    self.root / "native_haru_122b_nvfp4_env6g.yaml",
                    max_parallel_scenes=4,
                    gpu_total_gib=178.4,
                    max_model_len=32768,
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(tuned_env_kv["stages"][0]["kv_cache_memory_bytes"], 6 * (1024 ** 3))
            self.assertLess(tuned_env_kv["stages"][0]["gpu_memory_utilization"], 0.60)

        # 2) Verify project + scene language settings persist, drive planner prompt, and drive native Haru cards.
        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        proj = created["project"]
        proj["scenes"][0]["language"] = "en"
        proj["scenes"][1]["language"] = "zh"
        proj["scenes"][2]["language"] = "ja"
        proj["scenes"][3]["language"] = ""  # inherits project language ("zh")

        patched = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={"language": "zh", "serving": {**proj["serving"], "parallel_scenes": 4}, "scenes": proj["scenes"]},
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        updated = patched.json()["project"]
        self.assertEqual(updated["language"], "zh")
        self.assertEqual(updated["serving"]["parallel_scenes"], 4)
        self.assertEqual([s["language"] for s in updated["scenes"]], ["en", "zh", "ja", ""])

        prompt_res = self.client.post(
            f"/podcast/api/project/script/prompt?id={pid}",
            json={"topic_or_draft": "AI hardware podcast", "language": "zh"},
        )
        self.assertEqual(prompt_res.status_code, 200)
        self.assertIn("中文", prompt_res.json()["prompt"])

        # Verify card compilation for explicit zh/ja/en injects official Haru headers AND strict language rule.
        for code, expected_header, expected_rule_frag in (
            ("en", "[Your Persona]", "strictly in natural English"),
            ("zh", "【你的人物设定】", "只使用自然流畅的中文"),
            ("ja", "【あなたの人物設定】", "自然な日本語のみ"),
            ("fr", "[Votre profil]", "français naturel"),
        ):
            card = speakers.compile_render_card(
                updated["speakers"]["host_a"],
                partner_name="Maya",
                situation="Discuss the topic.",
                is_first_speaker=True,
                language=code,
            )
            self.assertEqual(card["language"], code)
            self.assertIn(expected_header, card["instructions"])
            self.assertIn(expected_rule_frag, card["instructions"])

        # 3) Verify parallel multi-scene batch execution runs concurrent chapters and warms server only once.
        pdir = schema.PodcastStore.for_runtime(self.runtime).project_dir(pid)
        in_flight = {"cur": 0, "peak": 0}
        seen_langs: dict[str, str] = {}
        seen_chains: dict[str, bool] = {}
        guard_lock = threading.Lock()
        ensure_calls = {"n": 0}

        class _FakeSrv:
            def ensure_ready(self, *_args, **_kwargs):
                ensure_calls["n"] += 1

        def _fake_render_scene(project, project_dir, scene_index, _runtime, **kwargs):
            sc = project["scenes"][scene_index]
            sid = sc["scene_id"]
            with guard_lock:
                in_flight["cur"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
                seen_langs[sid] = speakers.resolve_scene_language(project, sc)
                seen_chains[sid] = bool(kwargs.get("chain_prev_scene"))
            time.sleep(0.08)
            with guard_lock:
                in_flight["cur"] -= 1
            return {"scene_id": sid, "duration_samples": 12 * schema.FRAME_SAMPLES, "language": seen_langs[sid]}

        done_ids: list[str] = []
        with mock.patch("h3_app.podcast.haru_serving.shared_haru_server", return_value=_FakeSrv()):
            with mock.patch("h3_app.podcast.haru_serving.render_dual_stem_scene", side_effect=_fake_render_scene):
                results = haru_serving.render_dual_stem_scenes_batch(
                    updated,
                    pdir,
                    [0, 1, 2, 3],
                    self.runtime,
                    free_gpu=lambda: None,
                    parallel_scenes=4,
                    on_scene_done=lambda _idx, res: done_ids.append(res["scene_id"]),
                )
        self.assertEqual(ensure_calls["n"], 1, "Shared vLLM-Omni server must be warmed once per parallel batch")
        self.assertEqual(len(results), 4)
        self.assertEqual(sorted(done_ids), ["sc_01", "sc_02", "sc_03", "sc_04"])
        self.assertGreaterEqual(in_flight["peak"], 2, "Expected concurrent multi-scene workers in parallel batch mode")
        self.assertEqual(seen_langs, {"sc_01": "en", "sc_02": "zh", "sc_03": "ja", "sc_04": "zh"})
        self.assertTrue(all(not chained for chained in seen_chains.values()))

    def test_live_scenario_crud_and_llm_generation(self) -> None:
        # 1) Initial list seeds the 4 built-in scenarios.
        listed = self.client.get("/podcast/api/live/scenarios")
        self.assertEqual(listed.status_code, 200)
        ids = [s["scenario_id"] for s in listed.json()["scenarios"]]
        self.assertIn("ai_coders", ids)
        self.assertIn("zh_ai_creators", ids)

        # 2) Create, rename/update, delete, and restore built-ins without losing custom scenarios.
        created = self.client.post("/podcast/api/live/scenarios", json={
            "name": "Coffee vs Tea",
            "language": "en",
            "topic": "Is espresso objectively superior to loose-leaf oolong?",
            "background": "Late afternoon cafe debate.",
            "persona_a": "Espresso snob.",
            "persona_b": "Zen tea master.",
            "first_speaker": "host_b",
        })
        self.assertEqual(created.status_code, 200, created.text)
        cid = created.json()["scenario"]["scenario_id"]
        self.assertEqual(created.json()["scenario"]["name"], "Coffee vs Tea")

        renamed = self.client.patch(f"/podcast/api/live/scenarios/{cid}", json={
            "name": "Espresso vs Oolong",
            "twist": "The barista serves decaf by accident.",
        })
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertEqual(renamed.json()["scenario"]["name"], "Espresso vs Oolong")
        self.assertIn("decaf", renamed.json()["scenario"]["twist"])

        # Delete a built-in scenario, then restore built-ins and confirm custom scenario survives.
        del_builtin = self.client.delete("/podcast/api/live/scenarios/startup_pitch")
        self.assertEqual(del_builtin.status_code, 200)
        self.assertNotIn("startup_pitch", [s["scenario_id"] for s in del_builtin.json()["scenarios"]])

        restored = self.client.post("/podcast/api/live/scenarios/reset", json={})
        self.assertEqual(restored.status_code, 200)
        restored_ids = [s["scenario_id"] for s in restored.json()["scenarios"]]
        self.assertIn("startup_pitch", restored_ids)
        self.assertIn(cid, restored_ids)

        deleted = self.client.delete(f"/podcast/api/live/scenarios/{cid}")
        self.assertEqual(deleted.status_code, 200)
        self.assertNotIn(cid, [s["scenario_id"] for s in deleted.json()["scenarios"]])

        # 3) Prompt builder, Paste/Parse, and Built-in LLM generator.
        prompt_resp = self.client.post("/podcast/api/live/scenarios/prompt", json={
            "topic": "Mars colony laws",
            "persona_hint": "Strict space lawyer vs rebellious engineer",
            "background_hint": "First 500 settlers just landed on Mars.",
            "language": "zh",
        })
        self.assertEqual(prompt_resp.status_code, 200)
        ptxt = prompt_resp.json()["prompt"]
        self.assertIn("Mars colony laws", ptxt)
        self.assertIn("Strict space lawyer", ptxt)
        self.assertIn("First 500 settlers", ptxt)
        self.assertIn("中文", ptxt)

        llm_json = json.dumps({
            "name": "火星殖民地第一部法律",
            "language": "zh",
            "topic": "火星第一批 500 名定居者应该制定怎样的基本法？",
            "background": "第一批 500 名宇航员和工程师刚在火星建立前哨站。",
            "persona_a": "严谨风趣的太空法学者，喜欢用地球历史类比。",
            "persona_b": "务实叛逆的总工程师，觉得氧气循环比法条重要得多。",
            "twist": "突然发现通信延迟让地球总部三个月无法回复。",
            "first_speaker": "host_a",
        })
        with mock.patch("h3_app.prompt_writers.common.write_prompt", return_value=(llm_json, "Generated with Gemini")):
            gen_resp = self.client.post("/podcast/api/live/scenarios/generate", json={
                "topic": "Mars colony laws",
                "persona_hint": "Space lawyer vs engineer",
                "background_hint": "500 settlers",
                "language": "zh",
                "writer": {"backend": "Gemini"},
            })
        self.assertEqual(gen_resp.status_code, 200, gen_resp.text)
        gen_scn = gen_resp.json()["scenario"]
        self.assertEqual(gen_scn["name"], "火星殖民地第一部法律")
        self.assertEqual(gen_scn["language"], "zh")
        self.assertIn(gen_scn["scenario_id"], [s["scenario_id"] for s in gen_resp.json()["scenarios"]])

    def test_live_simulator_auto_rollover_and_context_length_recovery(self) -> None:
        import base64

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        wav_bytes = _tone_wav_bytes(4.0, rate=24000)
        for role, name in (("host_a", "Alex"), ("host_b", "Maya")):
            up = self.client.post(
                "/podcast/api/project/speakers/upload",
                data={"id": pid, "role": role, "name": name, "group": "Podcast"},
                files={"file": (f"{name.lower()}.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(up.status_code, 200, up.text)
        proj = self.client.get(f"/podcast/api/project?id={pid}").json()["project"]

        ts = np.arange(schema.FRAME_SAMPLES, dtype=np.float32) / 24000.0
        tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * ts)).astype(np.float32)
        frame_b64 = base64.b64encode((tone * 32767.0).astype("<i2").tobytes()).decode("ascii")

        # 1) Proactive rollover before max_model_len (rollover_hard_ticks=4 over 9 ticks -> 2 rollovers).
        proactive_opens: list[str] = []

        class _OkWS:
            def __init__(self) -> None:
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    proactive_opens.append(str(msg["session"].get("instructions") or ""))
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.q.append({"type": "response.output_audio_transcript.delta", "delta": "talking "})
                    self.q.append({"type": "response.output_audio.delta", "delta": frame_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        events: list[dict] = []
        runner = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="Long marathon talk", language="en"),
            on_event=events.append,
            audio_mode="pcm16",
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=lambda *_a, **_k: _OkWS()):
            rec = runner.run(pace_realtime=False, max_ticks=9, rollover_soft_ticks=4, rollover_hard_ticks=4)
        self.assertEqual(len(rec.frames_a), 9)
        rollovers = [e for e in events if e.get("type") == "rollover"]
        self.assertGreaterEqual(len(rollovers), 2)
        self.assertGreaterEqual(len(proactive_opens), 6)
        self.assertIn("Just moments ago in this conversation", proactive_opens[2])

        # 2) Reactive recovery if a server raises context_length_exceeded unexpectedly mid-stream.
        state = {"opened": 0}

        class _OverflowOnceWS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.appends = 0
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.appends += 1
                    if self.idx == 1 and self.appends == 3:
                        self.q.append({
                            "type": "error",
                            "error": {
                                "message": "RuntimeError: context_length_exceeded: streaming session prompt would grow to 8192 tokens, leaving no room to sample within max_model_len 8192"
                            },
                        })
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": frame_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        def _open_overflow(*_a, **_k):
            idx = state["opened"]
            state["opened"] += 1
            return _OverflowOnceWS(idx)

        rec_events: list[dict] = []
        runner2 = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="Overflow recovery check", language="en"),
            on_event=rec_events.append,
            audio_mode="pcm16",
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_overflow):
            rec2 = runner2.run(pace_realtime=False, max_ticks=6, rollover_soft_ticks=100, rollover_hard_ticks=100)
        self.assertEqual(len(rec2.frames_a), 6)
        self.assertEqual(state["opened"], 4, "Expected seamless session re-open after context_length_exceeded")
        self.assertTrue(any(e.get("type") == "rollover" for e in rec_events))

        # 3) Repetition detector & automatic anti-loop fresh-angle pivot.
        self.assertIsNone(live.detect_repetition_loop([
            ("Alex", "First we should look at memory bandwidth on single-GPU setups."),
            ("Maya", "Totally, NVFP4 cuts expert weight traffic by roughly four times."),
            ("Alex", "Wait, how does that affect audio codec quantization quality?"),
        ]))
        loop_en = live.detect_repetition_loop([
            ("Alex", "Yeah totally, that is such a great point about AI coding tools."),
            ("Maya", "Totally, that is such a great point about AI coding tools right now."),
            ("Alex", "Yeah totally, that is such a great point about AI coding tools."),
        ])
        self.assertIsNotNone(loop_en)
        loop_zh = live.detect_repetition_loop([
            ("Alex", "确实如此，我觉得人工智能确实能大幅提升普通创作者的效率。"),
            ("Maya", "没错没错，我也觉得人工智能确实能大幅提升普通创作者的效率。"),
            ("Alex", "对，所以说人工智能确实能大幅提升普通创作者的效率。"),
        ])
        self.assertIsNotNone(loop_zh)

        # Simulate a looping live session and verify automatic anti-loop fresh-angle recovery.
        loop_updates: list[dict] = []
        silent_b64 = base64.b64encode(bytes(schema.FRAME_SAMPLES * 2)).decode("ascii")

        class _LoopingWS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.step = 0
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    loop_updates.append(msg["session"])
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.step += 1
                    # Alternate spoken repeated phrase and brief pause so utterances flush cleanly.
                    if self.step % 2 == 1:
                        self.q.append({
                            "type": "response.output_audio_transcript.delta",
                            "delta": "Yeah totally that is such a great point about AI tools.",
                        })
                        self.q.append({"type": "response.output_audio.delta", "delta": frame_b64})
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": silent_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        loop_counter = {"n": 0}

        def _open_looping(*_a, **_k):
            idx = loop_counter["n"]
            loop_counter["n"] += 1
            return _LoopingWS(idx)

        loop_events: list[dict] = []
        runner3 = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="AI coding tools", language="en", first_speaker="host_a"),
            on_event=loop_events.append,
            audio_mode="pcm16",
            anti_loop=True,
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_looping):
            runner3.run(pace_realtime=False, max_ticks=12, anti_loop_cooldown_ticks=2)

        anti_evs = [e for e in loop_events if e.get("type") == "anti_loop"]
        self.assertGreaterEqual(len(anti_evs), 1, "Expected automatic anti-loop fresh-angle pivot on repeated speech")
        self.assertGreaterEqual(len(loop_updates), 4)
        # Initial Host A & Host B sessions must get distinct seeds and live sampling parameters.
        self.assertNotEqual(loop_updates[0]["extra_body"]["seed"], loop_updates[1]["extra_body"]["seed"])
        self.assertAlmostEqual(loop_updates[0]["temperature"], live.LIVE_TEMPERATURE, places=2)
        # Anti-loop pivot must elevate temperature, flip speak_first, and inject positive fresh-angle nudge (without echoing the looped phrase).
        self.assertAlmostEqual(loop_updates[2]["temperature"], live.LIVE_ANTI_LOOP_TEMPERATURE, places=2)
        self.assertFalse(loop_updates[2]["extra_body"]["speak_first"])
        self.assertTrue(loop_updates[3]["extra_body"]["speak_first"])
        self.assertIn("Break out of agreement", loop_updates[2]["instructions"])
        self.assertNotIn("Do NOT repeat what was just looped", loop_updates[2]["instructions"])
        # Live Studio cards must not inject chapter-only "kick off this chapter" openers.
        self.assertNotIn("kick off this chapter", loop_updates[0]["instructions"])

        # 4) Short phrase inside a long utterance must NOT trigger a false-positive repetition loop.
        self.assertIsNone(live.detect_repetition_loop([
            ("Alex", "We were comparing local inference memory bandwidth across workstation GPUs and I think this is really interesting when paired with streaming audio codecs."),
            ("Maya", "Yeah totally, especially on 96 GB cards where expert weights stay resident."),
            ("Alex", "I think this is really interesting"),
        ]))

        # 5) Consecutive anti-loop triggers must alternate speakers (never get stuck on the same host),
        #    and one-sided monologues must hand the mic to the quiet host.
        mono_updates: list[dict] = []

        class _MonologueBWS:
            def __init__(self, idx: int) -> None:
                self.is_b = (idx % 2 == 1)
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    mono_updates.append(msg["session"])
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    if self.is_b:
                        self.q.append({"type": "response.output_audio_transcript.delta", "delta": "Still talking alone here. "})
                        self.q.append({"type": "response.output_audio.delta", "delta": frame_b64})
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": silent_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        mono_idx = {"n": 0}

        def _open_mono(*_a, **_k):
            i = mono_idx["n"]
            mono_idx["n"] += 1
            return _MonologueBWS(i)

        mono_events: list[dict] = []
        runner4 = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="Monologue guard check", language="en", first_speaker="host_a"),
            on_event=mono_events.append,
            audio_mode="pcm16",
            anti_loop=True,
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_mono):
            runner4.run(
                pace_realtime=False,
                max_ticks=20,
                anti_loop_cooldown_ticks=3,
                monologue_window_ticks=5,
                monologue_dominant_ticks=4,
                monologue_quiet_max_ticks=1,
            )
        mono_anti = [e for e in mono_events if e.get("type") == "anti_loop"]
        self.assertGreaterEqual(len(mono_anti), 1)
        # Host B was monologuing even though initial first_speaker was host_a -> must hand mic to host_a!
        self.assertEqual(mono_anti[0]["next_speaker"], "host_a")
        self.assertTrue(mono_updates[2]["extra_body"]["speak_first"])
        self.assertFalse(mono_updates[3]["extra_body"]["speak_first"])

        # Balanced consecutive repetition loops must alternate host_b -> host_a (not host_b -> host_b).
        alt_updates: list[dict] = []
        alt_counter = {"n": 0}

        def _open_alt(*_a, **_k):
            idx = alt_counter["n"]
            alt_counter["n"] += 1
            ws = _LoopingWS(idx)
            orig_send = ws.send

            def wrapped_send(raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    alt_updates.append(msg["session"])
                orig_send(raw)

            ws.send = wrapped_send  # type: ignore[method-assign]
            return ws

        alt_events: list[dict] = []
        runner5 = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="Alternating anti-loop check", language="en", first_speaker="host_a"),
            on_event=alt_events.append,
            audio_mode="pcm16",
            anti_loop=True,
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_alt):
            runner5.run(pace_realtime=False, max_ticks=24, anti_loop_cooldown_ticks=2)
        alt_anti = [e for e in alt_events if e.get("type") == "anti_loop"]
        self.assertGreaterEqual(len(alt_anti), 2)
        self.assertEqual(alt_anti[0]["next_speaker"], "host_b")
        self.assertEqual(alt_anti[1]["next_speaker"], "host_a")

    def test_refactor_reliability_regressions(self) -> None:
        # 1) Planner rejects truncated unclosed JSON instead of silently repairing partial output.
        with self.assertRaises(H3Error):
            planner.parse_script_reply('{"title": "Halfway", "scenes": [{"scene_id": "sc_01"')

        # 2) Remote evict_haru_server respects sleep_mode="off".
        remote_off = haru_serving.HaruServerConfig(
            backend="haru_vllm",
            endpoint_url="http://127.0.0.1:8098",
            sleep_mode="off",
        )
        with mock.patch("h3_app.podcast.haru_serving.requests.post") as mock_post:
            self.assertFalse(haru_serving.evict_haru_server(config=remote_off))
            mock_post.assert_not_called()

        # 3) LiveScenarioStore backs up corrupt JSON before reseeding, and raises without overwriting on OSError.
        scn_store = live.LiveScenarioStore(self.root / "scn_safety")
        scn_store.create({"name": "Custom Topic", "topic": "Keep me"})
        scn_store.file_path.write_text("{broken json", encoding="utf-8")
        reseeded = scn_store.list_scenarios()
        self.assertTrue(any(s["scenario_id"] == "ai_coders" for s in reseeded))
        backup = scn_store.file_path.with_suffix(".json.corrupt")
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_text(encoding="utf-8"), "{broken json")

        valid_before = scn_store.file_path.read_text(encoding="utf-8")
        with mock.patch.object(Path, "read_text", side_effect=OSError("locked")):
            with self.assertRaises(H3Error):
                scn_store.list_scenarios()
        self.assertEqual(scn_store.file_path.read_text(encoding="utf-8"), valid_before)

        # 4) Interrupt route invokes services.interrupt with (session, family=..., job_id=...) via interrupt_active_run.
        interrupt_calls: list[tuple] = []

        def fake_interrupt(session, *, family="", job_id=None):
            interrupt_calls.append((session, family, job_id))
            return "Interrupted."

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(
            app,
            services=PodcastPageServices(
                runtime=lambda: self.runtime,
                free_gpu=lambda: None,
                interrupt=fake_interrupt,
            ),
        )
        client = TestClient(app)
        created = client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]

        import threading
        import time

        gate = threading.Event()
        entered = threading.Event()

        def slow_render(*_args, **_kwargs):
            entered.set()
            gate.wait(timeout=3.0)
            return []

        with mock.patch("h3_app.podcast.haru_serving.render_dual_stem_scenes_batch", side_effect=slow_render):
            started = client.post(f"/podcast/api/project/render?id={pid}", json={})
            self.assertEqual(started.status_code, 200)
            run_id = started.json()["run"]["id"]
            self.assertTrue(entered.wait(timeout=3.0))
            resp = client.post(f"/podcast/api/runs/{run_id}/interrupt")
            self.assertEqual(resp.status_code, 204)
            gate.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if not client.get(f"/podcast/api/runs/{run_id}").json()["run"]["active"]:
                    break
                time.sleep(0.03)
        self.assertEqual(len(interrupt_calls), 1)
        sess_arg, fam_arg, job_id_arg = interrupt_calls[0]
        self.assertTrue(hasattr(sess_arg, "headers"))
        self.assertEqual(fam_arg, "podcast_render")
        self.assertTrue(job_id_arg)

    def test_chinese_example_project_and_api_creation(self) -> None:
        zh = schema.example_project_payload(language="zh")
        self.assertEqual(zh["language"], "zh")
        self.assertEqual(len(zh["scenes"]), 4)
        self.assertEqual(zh["speakers"]["host_a"]["voice_language"], "Chinese")
        self.assertEqual(zh["speakers"]["host_b"]["voice_language"], "Chinese")
        self.assertTrue(zh["speakers"]["host_a"]["voice_description"].startswith("A male voice:"))
        self.assertTrue(zh["speakers"]["host_b"]["voice_description"].startswith("A female voice:"))
        self.assertEqual(speakers.resolve_project_language(zh), "zh")
        for idx, sc in enumerate(zh["scenes"]):
            self.assertTrue(sc["haru_cues"]["situation_a"])
            self.assertTrue(sc["haru_cues"]["situation_b"])
            min_beats, max_beats = planner.beat_budget_for_duration(sc["target_duration_s"])
            self.assertGreaterEqual(len(sc["display_script"]), min_beats)
            self.assertLessEqual(len(sc["display_script"]), max_beats)
            self.assertEqual(sc["first_speaker"], sc["display_script"][0]["speaker"])
            # Pure spoken Chinese (no Latin acronyms/words that trigger Haru code-switching).
            spoken_chunks = [
                sc["title"],
                sc["haru_cues"]["situation_a"],
                sc["haru_cues"]["situation_b"],
                *(b["text"] for b in sc["display_script"]),
            ]
            for chunk in spoken_chunks:
                self.assertNotRegex(chunk, r"[A-Za-z]", f"Unexpected Latin text in ZH example {sc['scene_id']}: {chunk}")
            self.assertTrue(
                sc["display_script"][-1]["text"].endswith(("。", "！")),
                f"Final beat in {sc['scene_id']} should end with a complete Chinese statement",
            )
        for role in ("host_a", "host_b"):
            spk = zh["speakers"][role]
            self.assertLessEqual(len(spk["backchannels"]), 3)
            for field in ("name", "speaking_style", "preview_text"):
                self.assertNotRegex(spk[field], r"[A-Za-z]")

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(app, services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None))
        client = TestClient(app)
        resp = client.post("/podcast/api/projects", json={"example": True, "example_language": "zh"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["project"]["language"], "zh")
        self.assertEqual(body["script_language"], "zh")
        self.assertEqual(len(body["project"]["scenes"]), 4)

    def test_japanese_example_project_and_api_creation(self) -> None:
        ja = schema.example_project_payload(language="ja")
        self.assertEqual(ja["language"], "ja")
        self.assertEqual(len(ja["scenes"]), 4)
        self.assertEqual(ja["speakers"]["host_a"]["voice_language"], "Japanese")
        self.assertEqual(ja["speakers"]["host_b"]["voice_language"], "Japanese")
        self.assertTrue(ja["speakers"]["host_a"]["voice_description"].startswith("A male voice:"))
        self.assertTrue(ja["speakers"]["host_b"]["voice_description"].startswith("A female voice:"))
        self.assertEqual(speakers.resolve_project_language(ja), "ja")
        for idx, sc in enumerate(ja["scenes"]):
            self.assertTrue(sc["haru_cues"]["situation_a"])
            self.assertTrue(sc["haru_cues"]["situation_b"])
            min_beats, max_beats = planner.beat_budget_for_duration(sc["target_duration_s"])
            self.assertGreaterEqual(len(sc["display_script"]), min_beats)
            self.assertLessEqual(len(sc["display_script"]), max_beats)
            self.assertEqual(sc["first_speaker"], sc["display_script"][0]["speaker"])
            spoken_chunks = [
                sc["title"],
                sc["haru_cues"]["situation_a"],
                sc["haru_cues"]["situation_b"],
                *(b["text"] for b in sc["display_script"]),
            ]
            for chunk in spoken_chunks:
                self.assertNotRegex(chunk, r"[A-Za-z]", f"Unexpected Latin text in JA example {sc['scene_id']}: {chunk}")
            self.assertTrue(
                sc["display_script"][-1]["text"].endswith(("。", "！")),
                f"Final beat in {sc['scene_id']} should end with a complete Japanese statement",
            )
        for role in ("host_a", "host_b"):
            spk = ja["speakers"][role]
            self.assertLessEqual(len(spk["backchannels"]), 3)
            for field in ("name", "speaking_style", "preview_text"):
                self.assertNotRegex(spk[field], r"[A-Za-z]")

        ja_a0, ja_b0, ja_lang0 = speakers.compile_scene_cards(ja, 0)
        self.assertEqual(ja_lang0, "ja")
        self.assertIn("【あなたの人物設定】", ja_a0["instructions"])
        self.assertIn("最終ビート", ja_a0["instructions"])
        self.assertIn("冷めてもふっくら", ja_a0["instructions"])
        self.assertIn("チャプターの締め", ja_a0["instructions"])
        self.assertIn("普通", ja_a0["instructions"])
        self.assertIn("普通", ja_b0["instructions"])
        ja_a1, ja_b1, _ = speakers.compile_scene_cards(ja, 1)
        self.assertIn("番組紹介や挨拶は不要", ja_a1["instructions"])
        self.assertIn("あなたから先に話し始めて", ja_b1["instructions"])
        ja_a3, _, _ = speakers.compile_scene_cards(ja, 3)
        self.assertIn("番組の締め", ja_a3["instructions"])

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(app, services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None))
        client = TestClient(app)
        resp = client.post("/podcast/api/projects", json={"example": True, "example_language": "ja"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["project"]["language"], "ja")
        self.assertEqual(body["script_language"], "ja")
        self.assertEqual(len(body["project"]["scenes"]), 4)
        resp_shorthand = client.post("/podcast/api/projects", json={"example": "ja"})
        self.assertEqual(resp_shorthand.status_code, 200)
        self.assertEqual(resp_shorthand.json()["project"]["language"], "ja")

    def test_mp3_audio_serving_and_wav_opt_in(self) -> None:
        import shutil

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(app, services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None))
        client = TestClient(app)

        created = client.post("/podcast/api/projects", json={"title": "MP3 Stream Check"}).json()
        pid = created["project"]["project_id"]
        st = schema.PodcastStore.for_runtime(self.runtime)
        pdir = st.project_dir(pid)
        st.edit(pid, lambda p: p.__setitem__("scenes", [{
            "scene_id": "sc_01",
            "title": "Clip",
            "display_script": [{"speaker": "host_a", "text": "Hello"}],
        }]))
        wav_bytes = _tone_wav_bytes(0.5, freq=330.0)
        for rel in ("scenes/sc_01/host_a.wav", "scenes/sc_01/host_b.wav"):
            f = pdir / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(wav_bytes)
        mix_resp = client.post(f"/podcast/api/project/mix?id={pid}", json={})
        self.assertEqual(mix_resp.status_code, 200)

        # Explicit WAV opt-in always returns WAV.
        wav_resp = client.get(f"/podcast/api/project/audio/master?id={pid}&format=wav")
        self.assertEqual(wav_resp.status_code, 200)
        self.assertEqual(wav_resp.headers["content-type"], "audio/wav")
        self.assertTrue(wav_resp.content.startswith(b"RIFF"))

        # Default format serves cached MP3 when ffmpeg is available, else falls back cleanly to WAV.
        default_resp = client.get(f"/podcast/api/project/audio/master?id={pid}")
        self.assertEqual(default_resp.status_code, 200)
        if shutil.which("ffmpeg"):
            self.assertEqual(default_resp.headers["content-type"], "audio/mpeg")
            self.assertLess(len(default_resp.content), len(wav_resp.content))
            self.assertTrue(any((pdir / post.MP3_CACHE_DIR).glob("*.mp3")))
        else:
            self.assertEqual(default_resp.headers["content-type"], "audio/wav")

        # Missing ffmpeg fallback inside ensure_mp3_preview returns source WAV path safely.
        src_wav = pdir / "scenes" / "sc_01" / "host_a.wav"
        with mock.patch("h3_app.podcast.post.shutil.which", return_value=None):
            self.assertEqual(post.ensure_mp3_preview(src_wav), src_wav.resolve())

    def test_workshop_cpu_guards_and_incremental_batching(self) -> None:
        import time

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(app, services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None))
        client = TestClient(app)

        created = client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        st = schema.PodcastStore.for_runtime(self.runtime)
        pdir = st.project_dir(pid)

        # In CPU Workshop mode, boot reports gpu=False and local GPU routes fast-fail cleanly.
        with mock.patch.dict(os.environ, {"H3_CPU_ONLY": "1"}):
            boot = client.get("/podcast/api/boot").json()
            self.assertFalse(boot["gpu"])
            self.assertEqual(client.post(f"/podcast/api/project/speakers/design?id={pid}", json={"role": "host_a"}).status_code, 400)
            self.assertEqual(client.post(f"/podcast/api/project/render?id={pid}", json={}).status_code, 400)
            self.assertEqual(client.post(f"/podcast/api/project/align?id={pid}", json={}).status_code, 400)
            self.assertEqual(client.post(f"/podcast/api/project/sfx/render?id={pid}", json={}).status_code, 400)
            self.assertEqual(client.post(f"/podcast/api/live/prepare?id={pid}").status_code, 400)
            # Evict returns clean CPU no-op.
            evict = client.post(f"/podcast/api/vram/evict?id={pid}").json()
            self.assertFalse(evict["evicted"])
            # Saving retake direction + needs_retake flag works on CPU Workshop.
            proj = st.load(pid)
            proj["scenes"][1]["needs_retake"] = True
            proj["scenes"][1]["director_tweak"] = "Make it punchier"
            patched = client.patch(f"/podcast/api/project?id={pid}", json={"scenes": proj["scenes"]})
            self.assertEqual(patched.status_code, 200)
            self.assertTrue(patched.json()["project"]["scenes"][1]["needs_retake"])

        # Seed rendered stems for sc_01 and sc_02 (sc_02 flagged for retake; sc_03 & sc_04 unrendered).
        wav_bytes = _tone_wav_bytes(0.4)
        for sid in ("sc_01", "sc_02"):
            for fn in ("host_a.wav", "host_b.wav"):
                fp = pdir / "scenes" / sid / fn
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(wav_bytes)
        st.edit(pid, lambda p: p["scenes"][0].__setitem__("words", [
            {"id": "w_0", "speaker": "host_a", "word": "Welcome", "start_ms": 0, "end_ms": 200},
        ]))

        rendered_indices: list[list[int]] = []

        def fake_batch(project, project_dir, indices, runtime, **kwargs):
            rendered_indices.append(list(indices))
            on_done = kwargs.get("on_scene_done")
            for idx in indices:
                sc = project["scenes"][idx]
                for fn in ("host_a.wav", "host_b.wav"):
                    fp = project_dir / "scenes" / sc["scene_id"] / fn
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_bytes(wav_bytes)
                if on_done:
                    on_done(idx, {"scene_id": sc["scene_id"], "duration_samples": 9600})
            return []

        with mock.patch.dict(os.environ, {"H3_CPU_ONLY": "0"}), \
                mock.patch("h3_app.podcast.haru_serving.render_dual_stem_scenes_batch", side_effect=fake_batch):
            res = client.post(f"/podcast/api/project/render?id={pid}", json={"only_pending": True})
            self.assertEqual(res.status_code, 200)
            run_id = res.json()["run"]["id"]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if not client.get(f"/podcast/api/runs/{run_id}").json()["run"]["active"]:
                    break
                time.sleep(0.02)
        # sc_01 (already rendered, not flagged) was skipped; sc_02 (flagged) + sc_03/sc_04 (unrendered) ran.
        self.assertEqual(rendered_indices, [[1, 2, 3]])
        self.assertFalse(st.load(pid)["scenes"][1]["needs_retake"])

        # Align with only_missing=True skips sc_01 (already has words) and aligns sc_02..sc_04.
        aligned_indices: list[int] = []

        def fake_align(project, project_dir, idx, runtime, **kwargs):
            aligned_indices.append(idx)
            return [{"id": "w_0", "speaker": "host_a", "word": "ok", "start_ms": 0, "end_ms": 150}]

        with mock.patch.dict(os.environ, {"H3_CPU_ONLY": "0"}), \
                mock.patch("h3_app.podcast.post.align_scene_stems", side_effect=fake_align):
            res = client.post(f"/podcast/api/project/align?id={pid}", json={"only_missing": True})
            self.assertEqual(res.status_code, 200)
            run_id = res.json()["run"]["id"]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if not client.get(f"/podcast/api/runs/{run_id}").json()["run"]["active"]:
                    break
                time.sleep(0.02)
        self.assertEqual(aligned_indices, [1, 2, 3])

    def test_haru_checkpoint_preserves_hf_cache_unless_persistent_env_or_complete_marker(self) -> None:
        models_root = self.root / "models"
        venv = self.root / "venv"
        log_path = self.root / "dl.log"
        repo = "higurashi-ai/Haru-122B-A10B-Preview-NVFP4"
        seen_scripts: list[str] = []

        def fake_run(cmd, *_args, **_kwargs):
            seen_scripts.append(cmd[2])

        # 1) Without H3_PODCAST_HARU_MODELS, keeps standard HF Hub cache (no local_dir re-download).
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch("h3_app.podcast.haru_serving.worker_env.run_process", side_effect=fake_run):
            os.environ.pop("H3_PODCAST_HARU_MODELS", None)
            haru_serving._ensure_haru_checkpoint(venv, repo, log_path, models_root=models_root)
        self.assertEqual(len(seen_scripts), 1)
        self.assertNotIn("local_dir=", seen_scripts[0])

        # 2) With H3_PODCAST_HARU_MODELS (Modal), downloads to persistent local_dir.
        seen_scripts.clear()
        modal_haru = self.root / "modal_models" / "haru_serving"
        with mock.patch.dict(os.environ, {"H3_PODCAST_HARU_MODELS": str(modal_haru)}), \
                mock.patch("h3_app.podcast.haru_serving.worker_env.run_process", side_effect=fake_run):
            haru_serving._ensure_haru_checkpoint(venv, repo, log_path, models_root=models_root)
        self.assertEqual(len(seen_scripts), 1)
        self.assertIn("local_dir=", seen_scripts[0])

        # 3) If Workshop or RAM preload already downloaded into models/haru_serving/<name>/.h3-complete, returns immediately.
        seen_scripts.clear()
        ready_dir = models_root / "haru_serving" / "haru_122b_nvfp4"
        ready_dir.mkdir(parents=True, exist_ok=True)
        (ready_dir / haru_serving.HARU_COMPLETE_MARKER).write_text(repo + "\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch("h3_app.podcast.haru_serving.worker_env.run_process", side_effect=fake_run):
            os.environ.pop("H3_PODCAST_HARU_MODELS", None)
            resolved = haru_serving._ensure_haru_checkpoint(venv, repo, log_path, models_root=models_root)
        self.assertEqual(resolved, str(ready_dir.resolve()))
        self.assertEqual(seen_scripts, [])

        # 4) Checkpoint aliases (e.g. H3_PODCAST_HARU_MODEL=4b) resolve cleanly in default_serving & key lookup.
        with mock.patch.dict(os.environ, {"H3_PODCAST_HARU_MODEL": "4b"}):
            self.assertEqual(schema.default_serving()["model_path"], "higurashi-ai/Haru-4B")
            self.assertEqual(haru_serving.resolve_haru_checkpoint_key(), "4b")

    def test_beat_driven_haru_cards_transcript_capture_and_compact_sfx_pipeline(self) -> None:
        # 1) Ordered two-speaker beats, chapter continuity, and turn-opening lock in compile_scene_cards (EN & ZH).
        en_proj = schema.example_project_payload(language="en")
        en_proj["scenes"][0]["render_transcript"] = {
            "host_a": "So NVFP4 really keeps 122B on one Blackwell card.",
            "host_b": "Right, zero multi-node overhead.",
        }
        card_a0, card_b0, lang0 = speakers.compile_scene_cards(en_proj, 0)
        self.assertEqual(lang0, "en")
        self.assertIn("You speak first to kick off this chapter", card_a0["instructions"])
        self.assertIn("Let Alex open first", card_b0["instructions"])
        self.assertIn("Chapter 1/4", card_a0["instructions"])
        self.assertIn("1. [YOU · Warm show intro", card_a0["instructions"])
        self.assertIn("2. [Maya · Chuckle + 10B active MoE reveal]", card_a0["instructions"])
        self.assertIn("1. [Alex · Warm show intro", card_b0["instructions"])
        self.assertIn("2. [YOU · Chuckle + 10B active MoE reveal]", card_b0["instructions"])

        # Middle chapter forbids re-introducing the podcast and omits previous chapter summary by default
        # (so Haru steps straight into the new chapter), embedding it only when embed_prev_summary=True.
        self.assertFalse(en_proj["scenes"][1]["embed_prev_summary"])
        card_a1, card_b1, _ = speakers.compile_scene_cards(en_proj, 1)
        self.assertIn("without re-introducing the show", card_a1["instructions"])
        self.assertNotIn("NVFP4 really keeps 122B", card_a1["instructions"])
        self.assertNotIn("Cold Open & The 122B Latency Myth", card_a1["instructions"])
        self.assertIn("You speak first to kick off this chapter", card_b1["instructions"])

        en_proj["scenes"][1]["embed_prev_summary"] = True
        card_a1_prev, _, _ = speakers.compile_scene_cards(en_proj, 1)
        self.assertIn("NVFP4 really keeps 122B", card_a1_prev["instructions"])
        self.assertIn("Cold Open & The 122B Latency Myth", card_a1_prev["instructions"])

        # Closing chapter instructs wrap-up / sign-off; Chinese cards localize all new direction blocks.
        card_a3, _, _ = speakers.compile_scene_cards(en_proj, 3)
        self.assertIn("Final chapter", card_a3["instructions"])
        zh_proj = schema.example_project_payload(language="zh")
        zh_a1, zh_b1, zh_lang = speakers.compile_scene_cards(zh_proj, 1)
        self.assertEqual(zh_lang, "zh")
        self.assertIn("不重新开场", zh_a1["instructions"])
        self.assertIn("由你率先开口", zh_b1["instructions"])

        # 2) CFG-calibrated sampling tightens temperature as guidance increases.
        t_lo, _, _ = haru_serving._sampling_for_guidance(1.5)
        t_hi, _, _ = haru_serving._sampling_for_guidance(1.9)
        self.assertGreater(t_lo, t_hi)

        # 3) Compact turn-and-gap SFX prompt slashes token overhead by >65% vs per-word format and surfaces real gaps.
        words: list[dict] = []
        cursor = 200
        for i in range(160):
            spk = "host_a" if (i // 16) % 2 == 0 else "host_b"
            if i == 80:
                cursor += 700  # real mutual silence gap
            words.append({
                "id": f"w_{i}",
                "speaker": spk,
                "word": f"token{i}",
                "start_ms": cursor,
                "end_ms": cursor + 180,
            })
            cursor += 200
        en_proj["scenes"][0]["words"] = words
        compact_prompt = planner.build_sfx_prompt(en_proj, scene_id="sc_01")
        self.assertIn("w_0[host_a@200ms]:", compact_prompt)
        self.assertIn("[GAP 720ms]", compact_prompt)
        self.assertIn("[END_ANCHOR: w_159[", compact_prompt)
        self.assertIn("NO desk taps, paper rustles", compact_prompt)
        legacy_word_dump = " ".join(f"{w['id']}[{w['speaker']}@{w['start_ms']}-{w['end_ms']}ms]:{w['word']}" for w in words)
        compact_body = compact_prompt.split("\n\n---\n\n", 1)[-1]
        self.assertLess(len(compact_body), len(legacy_word_dump) * 0.45)

        # 4) Dialogue-aware ducking attenuates SFX under active speech while leaving silent pockets untouched.
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pdir = store.project_dir(proj["project_id"])
        proj["scenes"] = proj["scenes"][:1]
        sc = proj["scenes"][0]
        n = 48000  # 2.0 s @ 24 kHz
        t = np.linspace(0.0, 2.0, n, endpoint=False, dtype=np.float32)
        # Host A silent for first 1.0 s, active tone for second 1.0 s.
        stem_a = np.zeros(n, dtype=np.float32)
        stem_a[24000:] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t[24000:])
        stem_b = np.zeros(n, dtype=np.float32)
        pcm.write_wav(stem_a, 24000, pdir / sc["stems"]["host_a_wav"])
        pcm.write_wav(stem_b, 24000, pdir / sc["stems"]["host_b_wav"])
        sc["duration_samples"] = n
        sc["sfx_cues"] = [{
            "cue_id": "sfx_01",
            "role": "intro_stinger",
            "reason": "Opening chord",
            "anchor_word_id": "",
            "offset_ms": 0,
            "prompt": "Warm chime",
            "duration_s": 2.0,
            "gain_db": -10.0,
            "muted": False,
            "file": "scenes/sc_01/sfx_01.wav",
        }]
        pcm.write_wav((0.4 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32), 24000, pdir / "scenes/sc_01/sfx_01.wav")
        out_sfx = post.composite_scene_sfx(proj, pdir, 0)
        comp, _ = pcm.decode_wav(out_sfx.read_bytes())
        rms_quiet_half = speakers.rms(comp[4800:19200])
        rms_speech_half = speakers.rms(comp[28800:40000])
        self.assertGreater(rms_quiet_half, rms_speech_half * 1.35)

    def test_cards_preview_sfx_presets_scoped_prompt_and_interactive_ui_states(self) -> None:
        boot = self.client.get("/podcast/api/boot").json()
        self.assertGreaterEqual(len(boot.get("sfx_presets") or []), 4)

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]

        # Live Haru card preview endpoint reflects unsaved beat cue edits immediately.
        sc0 = dict(created["project"]["scenes"][0])
        sc0["display_script"] = [
            {"speaker": "host_a", "cue": "Deadpan hook", "text": "Why do benchmarks lie about latency?"},
            {"speaker": "host_b", "cue": "Laugh + counter", "text": "Because nobody measures full-duplex jitter!"},
        ]
        prev = self.client.post(f"/podcast/api/project/cards/preview?id={pid}", json={"scene_id": "sc_01", "scene": sc0})
        self.assertEqual(prev.status_code, 200, prev.text)
        pdata = prev.json()
        self.assertIn("1. [YOU · Deadpan hook] Why do benchmarks lie about latency?", pdata["card_a"])
        self.assertIn("2. [YOU · Laugh + counter] Because nobody measures full-duplex jitter!", pdata["card_b"])

        # Scoped SFX prompt returns estimated_tokens and is strictly smaller than whole-episode prompt.
        all_sfx = self.client.post(f"/podcast/api/project/sfx/prompt?id={pid}", json={}).json()
        one_sfx = self.client.post(f"/podcast/api/project/sfx/prompt?id={pid}", json={"scene_id": "sc_01"}).json()
        self.assertGreater(all_sfx["estimated_tokens"], one_sfx["estimated_tokens"])
        self.assertIn("sc_01", one_sfx["prompt"])
        self.assertNotIn("## sc_02", one_sfx["prompt"])

        # Browser verification of new interactive controls: card preview, Step 3 cast prereq gating, Step 4 quick presets.
        try:
            from playwright.sync_api import sync_playwright
            import threading
            import uvicorn
        except ImportError:
            self.skipTest("Browser verification requires Playwright and Uvicorn")

        def _launch_browser(pw):
            for opts in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
                try:
                    return pw.chromium.launch(**opts)
                except Exception:
                    continue
            return None

        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_podcast_page(
            app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            pass
        port = server.servers[0].sockets[0].getsockname()[1]
        errors: list[str] = []
        try:
            with sync_playwright() as p:
                browser = _launch_browser(p)
                if browser is None:
                    self.skipTest("No Chromium browser available")
                page = browser.new_page()
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.goto(f"http://127.0.0.1:{port}/podcast/", wait_until="networkidle")
                page.wait_for_selector("#display-turns .beat-cue-input")

                # Step 1: Preview Haru Card loads compiled beats live.
                page.click("#btn-preview-haru-cards")
                page.wait_for_function("(document.getElementById('haru-card-preview-a').textContent || '').includes('1. [YOU')")
                self.assertIn("1. [YOU", page.text_content("#haru-card-preview-a") or "")

                # Step 3: Unbound cast shows prereq banner & disables Render All; Go to Step 2 works.
                page.click(".step[data-step='render']")
                self.assertTrue(page.is_visible("#render-prereq-banner"))
                self.assertTrue(page.is_disabled("#btn-render-all"))
                self.assertTrue(page.is_visible("#render-beats-compare"))
                page.click("#btn-goto-speakers")
                self.assertTrue(page.is_visible("#screen-speakers"))

                # Step 4: Quick Broadcast SFX Preset adds a cue with role pill; Align All disabled with 0 rendered stems.
                page.click(".step[data-step='align']")
                self.assertTrue(page.is_disabled("#btn-align-all"))
                self.assertTrue(page.is_visible("#sfx-presets-bar button"))
                with page.expect_response(lambda r: r.request.method == "PATCH"):
                    page.click("#sfx-presets-bar button:first-child")
                page.wait_for_selector("#sfx-cue-list .cue-row")
                self.assertTrue(page.is_visible("#cue-edit-role-badge"))
                page.click("#tab-sfx-llm")
                all_tok_text = page.text_content("#sfx-token-estimate") or ""
                page.select_option("#sfx-propose-scope", "scene")
                one_tok_text = page.text_content("#sfx-token-estimate") or ""
                self.assertNotEqual(all_tok_text, one_tok_text)
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=3)
        self.assertEqual(errors, [])


class PodcastDecisionTests(unittest.TestCase):
    """Tests for Gemini Decision (`gemini-decision-1`) integration across Steps 1–4 of Podcast Mode."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="podcast-dec-test-")
        self.root = Path(self._tmp.name)
        self.runtime = _make_runtime(self.root)
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "H3_WORKSPACE_DIR": str(self.root / "ws"),
                "H3_CPU_ONLY": "0",
                "H3_DECISION": "1",
                "GEMINI_API_KEY": "test-gemini-decision-key",
            },
        )
        self._env_patch.start()
        self.ws_store = WorkspaceStore(self.root / "ws_store")
        self._jobs_patch = mock.patch.object(JOBS, "store", self.ws_store)
        self._jobs_patch.start()
        self.app = FastAPI()
        install_owner_cookie(self.app, self.ws_store)
        install_podcast_page(
            self.app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        self.client = TestClient(self.app)
        self.assertEqual(self.client.get("/podcast/").status_code, 200)

    def tearDown(self) -> None:
        self._jobs_patch.stop()
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_gate1_script_readiness_check_and_api_route(self) -> None:
        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]

        def fake_decide(questions, _blocks, **_kwargs):
            out = {}
            for qk in questions:
                if qk.startswith("beats_sc_02"):
                    out[qk] = {"type": "score", "score": 1.2, "legend": {str(i): "" for i in range(5)}}
                elif qk.startswith("beats_"):
                    out[qk] = {"type": "score", "score": 3.6, "legend": {str(i): "" for i in range(5)}}
                elif qk == "contrast_sc_02":
                    out[qk] = {"type": "noul", "noul": 0.32}
                elif qk.startswith(("contrast_", "haru_ready_", "preview_")):
                    out[qk] = {"type": "noul", "noul": 0.91}
            return out

        with mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide) as asked:
            resp = self.client.post(f"/podcast/api/project/script/check?id={pid}", json={})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(asked.call_count, 1)
        data = resp.json()
        self.assertIn("sc_02", data["script_check"]["flagged_chapters"])
        sc1 = next(s for s in data["project"]["scenes"] if s["scene_id"] == "sc_01")
        sc2 = next(s for s in data["project"]["scenes"] if s["scene_id"] == "sc_02")
        self.assertTrue(sc1["script_decision"]["pass"])
        self.assertFalse(sc2["script_decision"]["pass"])
        self.assertTrue(sc2["script_decision"]["issues"])

        # Disabled flag raises clear 400 error.
        with mock.patch.dict(os.environ, {"H3_DECISION": "0"}):
            disabled = self.client.post(f"/podcast/api/project/script/check?id={pid}", json={})
        self.assertEqual(disabled.status_code, 400)
        self.assertIn("H3_DECISION=0", disabled.json()["error"])

    def test_gate2_voice_design_picks_best_candidate_with_decision_and_falls_back_when_off(self) -> None:
        from h3_app.audio.voice_design import VoiceDesignCandidate

        c1_path = self.root / "cand_1.wav"
        c2_path = self.root / "cand_2.wav"
        c1_path.write_bytes(_tone_wav_bytes(4.2, freq=220.0))
        c2_path.write_bytes(_tone_wav_bytes(4.5, freq=330.0))

        seen_counts: list[int] = []

        def fake_vd(**kwargs):
            cnt = int(kwargs.get("count", 1))
            seen_counts.append(cnt)
            cands = [
                VoiceDesignCandidate(c1_path, "Preview candidate one", 1, "Qwen3-TTS"),
                VoiceDesignCandidate(c2_path, "Preview candidate two", 2, "Qwen3-TTS"),
            ]
            return cands[:cnt]

        def fake_decide(questions, _blocks, **_kwargs):
            return {
                "match_1": {"type": "score", "score": 1.5, "legend": {str(i): "" for i in range(5)}},
                "speech_1": {"type": "score", "score": 1.8, "legend": {str(i): "" for i in range(5)}},
                "clean_1": {"type": "noul", "noul": 0.40},
                "match_2": {"type": "score", "score": 3.7, "legend": {str(i): "" for i in range(5)}},
                "speech_2": {"type": "score", "score": 3.8, "legend": {str(i): "" for i in range(5)}},
                "clean_2": {"type": "noul", "noul": 0.96},
                "best": {"type": "choice", "choice": "candidate_2", "confidence": 0.94},
            }

        with mock.patch("h3_app.audio.voice_design.design_voice_candidates", side_effect=fake_vd), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide), \
                mock.patch("h3_app.audio_tools.stop"):
            preset, _prep = speakers.design_and_save_preset(
                name="Alex Decision",
                description="A male voice: warm baritone.",
                preview_text="Welcome back to the studio for today's deep dive into live audio models.",
                runtime=self.runtime,
                free_gpu=lambda: None,
            )
        self.assertEqual(seen_counts[-1], 2)
        self.assertEqual(preset.transcript, "Preview candidate two")

        # When H3_DECISION=0, falls back cleanly to count=1 with zero Decision calls.
        with mock.patch.dict(os.environ, {"H3_DECISION": "0"}), \
                mock.patch("h3_app.audio.voice_design.design_voice_candidates", side_effect=fake_vd), \
                mock.patch("h3_app.llm.decisions.decide") as never_decide, \
                mock.patch("h3_app.audio_tools.stop"):
            preset_off, _ = speakers.design_and_save_preset(
                name="Alex Offline",
                description="A male voice: warm baritone.",
                preview_text="Welcome back to the studio.",
                runtime=self.runtime,
                free_gpu=lambda: None,
            )
        self.assertEqual(seen_counts[-1], 1)
        never_decide.assert_not_called()
        self.assertEqual(preset_off.transcript, "Preview candidate one")

    def test_gate3_chapter_render_auto_retries_and_keeps_higher_scoring_take(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pid = proj["project_id"]
        pdir = store.project_dir(pid)

        ref_a = self.root / "ref_a.wav"
        ref_b = self.root / "ref_b.wav"
        ref_a.write_bytes(_tone_wav_bytes(4.0, freq=180.0))
        ref_b.write_bytes(_tone_wav_bytes(4.0, freq=310.0))
        pa, _ = speakers.save_uploaded_preset("Alex", ref_a, self.runtime, transcript="Hello from Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya", ref_b, self.runtime, transcript="Hello from Maya.")
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        proj = store.save(proj)

        # Take 1 has low Decision score + repetition loop; Take 2 recovers with high Decision score.
        t_axis = np.linspace(0.0, 4.0, 4 * 24000, endpoint=False, dtype=np.float32)
        take1_a = (0.20 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        take1_b = (0.20 * np.sin(2.0 * np.pi * 260.0 * t_axis)).astype(np.float32)
        take2_a = (0.35 * np.sin(2.0 * np.pi * 330.0 * t_axis)).astype(np.float32)
        take2_b = (0.35 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)

        calls = {"n": 0}
        seen_guidance: list[float] = []
        seen_cards_a: list[str] = []

        def fake_stream(_cfg, *, card_a, guidance_scale, transcript_out=None, meta_out=None, **_kw):
            calls["n"] += 1
            seen_guidance.append(guidance_scale)
            seen_cards_a.append(str(card_a.get("instructions") or ""))
            if calls["n"] == 1:
                if transcript_out is not None:
                    transcript_out["host_a"] = "Yeah totally agree. Yeah totally agree."
                    transcript_out["host_b"] = "Yeah totally agree."
                return take1_a, take1_b
            if transcript_out is not None:
                transcript_out["host_a"] = "Welcome to episode 14 on sparse MoE audio."
                transcript_out["host_b"] = "Only ten billion weights fire per frame in NVFP4."
            return take2_a, take2_b

        dec_calls = {"n": 0}

        def fake_decide(_questions, _blocks, **_kwargs):
            dec_calls["n"] += 1
            if dec_calls["n"] == 1:
                return {
                    "beat_coverage": {"type": "score", "score": 1.2, "legend": {str(i): "" for i in range(5)}},
                    "natural_flow": {"type": "score", "score": 1.0, "legend": {str(i): "" for i in range(5)}},
                    "voice_fidelity": {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}},
                    "ending_clean": {"type": "score", "score": 2.5, "legend": {str(i): "" for i in range(5)}},
                    "overall": {"type": "score", "score": 1.2, "legend": {str(i): "" for i in range(5)}},
                    "repetition_loop": {"type": "noul", "noul": 0.88},
                    "language_drift": {"type": "noul", "noul": 0.05},
                    "monologue_imbalance": {"type": "noul", "noul": 0.12},
                    "audio_artifacts": {"type": "noul", "noul": 0.10},
                }
            return {
                "beat_coverage": {"type": "score", "score": 3.6, "legend": {str(i): "" for i in range(5)}},
                "natural_flow": {"type": "score", "score": 3.5, "legend": {str(i): "" for i in range(5)}},
                "voice_fidelity": {"type": "score", "score": 3.7, "legend": {str(i): "" for i in range(5)}},
                "ending_clean": {"type": "score", "score": 3.6, "legend": {str(i): "" for i in range(5)}},
                "overall": {"type": "score", "score": 3.6, "legend": {str(i): "" for i in range(5)}},
                "repetition_loop": {"type": "noul", "noul": 0.06},
                "language_drift": {"type": "noul", "noul": 0.03},
                "monologue_imbalance": {"type": "noul", "noul": 0.08},
                "audio_artifacts": {"type": "noul", "noul": 0.05},
            }

        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_stream), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide):
            res = haru_serving.render_dual_stem_scene(
                proj,
                pdir,
                0,
                self.runtime,
                free_gpu=lambda: None,
                ensure_server_ready=False,
                auto_qc=True,
            )

        self.assertEqual(calls["n"], 2)
        self.assertEqual(dec_calls["n"], 2)
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["decision"]["kept_attempt"], 2)
        self.assertTrue(res["decision"]["pass"])
        self.assertFalse(res["needs_retake"])
        self.assertGreaterEqual(res["decision"]["score"], 85)
        # Repetition loop takes priority over low beat coverage -> loosens guidance instead of over-tightening.
        self.assertLess(seen_guidance[1], seen_guidance[0])
        # Auto-retry must NOT auto-inject retake instructions into Haru's card.
        self.assertEqual(seen_cards_a[1], seen_cards_a[0])
        self.assertNotIn("Director note:", seen_cards_a[1])
        retry_tweak_empty, retry_cfg = podcast_decision.build_retry_plan(
            {"defect_keys": ["language_drift", "repetition_loop"], "retake_hint": "Speak strictly in natural English."},
            base_guidance=1.7,
            base_tweak="",
            lang="ja",
        )
        self.assertEqual(retry_tweak_empty, "")
        self.assertEqual(retry_cfg, 1.65)
        retry_tweak_user, _ = podcast_decision.build_retry_plan(
            {"defect_keys": ["dead_air"], "retake_hint": "Keep brisk pacing."},
            base_guidance=1.7,
            base_tweak="Keep it playful.",
            lang="ja",
        )
        self.assertEqual(retry_tweak_user, "Keep it playful.")
        # Saved audio should be take 2 (higher peak amplitude 0.35 vs 0.20).
        saved_a = speakers.load_mono_24k(pdir / proj["scenes"][0]["stems"]["host_a_wav"])
        self.assertGreater(float(np.max(np.abs(saved_a))), 0.28)

        # On-demand `/project/render/review` endpoint scores rendered chapters on CPU too.
        store.save(proj)
        with mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide):
            rev = self.client.post(f"/podcast/api/project/render/review?id={pid}", json={"scene_id": "sc_01"})
        self.assertEqual(rev.status_code, 200, rev.text)
        self.assertIn("sc_01", rev.json()["reviews"])

        # Regression guard: if retry take 2 scores LOWER than take 1, take 1 is kept (never regresses).
        reg_calls = {"n": 0}

        def fake_decide_worse(_questions, _blocks, **_kwargs):
            reg_calls["n"] += 1
            score = 2.0 if reg_calls["n"] == 1 else 0.8  # take 1 = 50/100 (triggers retry), take 2 = 20/100
            return {
                "beat_coverage": {"type": "score", "score": score, "legend": {str(i): "" for i in range(5)}},
                "natural_flow": {"type": "score", "score": score, "legend": {str(i): "" for i in range(5)}},
                "voice_fidelity": {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}},
                "ending_clean": {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}},
                "overall": {"type": "score", "score": score, "legend": {str(i): "" for i in range(5)}},
                "repetition_loop": {"type": "noul", "noul": 0.1},
                "language_drift": {"type": "noul", "noul": 0.05},
                "monologue_imbalance": {"type": "noul", "noul": 0.1},
                "audio_artifacts": {"type": "noul", "noul": 0.1},
            }

        calls["n"] = 0
        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_stream), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide_worse):
            res_keep1 = haru_serving.render_dual_stem_scene(
                proj,
                pdir,
                0,
                self.runtime,
                free_gpu=lambda: None,
                ensure_server_ready=False,
                auto_qc=True,
            )
        self.assertEqual(res_keep1["decision"]["kept_attempt"], 1)
        self.assertTrue(res_keep1["needs_retake"])
        kept_a = speakers.load_mono_24k(pdir / proj["scenes"][0]["stems"]["host_a_wav"])
        self.assertLess(float(np.max(np.abs(kept_a))), 0.25)  # Take 1 (0.20) kept over Take 2 (0.35)

    def test_gate4_sfx_cue_filter_and_audio_take_picker(self) -> None:
        from h3_app.audio.sfx import SoundEffectTake

        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pdir = store.project_dir(proj["project_id"])
        proj["scenes"][0]["words"] = [
            {"id": "w_0", "speaker": "host_a", "word": "Welcome", "start_ms": 100, "end_ms": 400},
            {"id": "w_1", "speaker": "host_b", "word": "indeed", "start_ms": 1200, "end_ms": 1500},
        ]

        llm_reply = json.dumps({
            "sfx_cues": [
                {
                    "scene_id": "sc_01",
                    "cue_id": "sfx_01",
                    "role": "intro_stinger",
                    "anchor_word_id": "w_0",
                    "offset_ms": -100,
                    "prompt": "Warm minimalist Rhodes intro chime, clean dry studio mix, no speech, no vocals",
                    "duration_s": 2.0,
                    "gain_db": -10.5,
                },
                {
                    "scene_id": "sc_01",
                    "cue_id": "sfx_02",
                    "role": "reveal_accent",
                    "anchor_word_id": "w_1",
                    "offset_ms": 0,
                    "prompt": "Loud distracting desk bang and chair creak",
                    "duration_s": 1.5,
                    "gain_db": -11.0,
                },
            ]
        })

        def fake_filter_decide(questions, _blocks, **_kwargs):
            return {
                "fit_sc_01_sfx_01": {"type": "noul", "noul": 0.92},
                "fit_sc_01_sfx_02": {"type": "noul", "noul": 0.14},
            }

        with mock.patch("h3_app.podcast.planner._request_plan", return_value=(llm_reply, "ok")), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_filter_decide):
            prop = planner.propose_sfx_cues(proj, scene_id="sc_01")
        self.assertEqual(prop["count"], 1)
        self.assertEqual(prop["by_scene"]["sc_01"][0]["cue_id"], "sfx_01")
        self.assertEqual(prop["by_scene"]["sc_01"][0]["decision_fit"], 92)
        self.assertEqual(prop["decision"]["dropped"], 1)

        # SFX take picker rejects vocal-contaminated variation 1 and selects clean variation 2.
        proj["scenes"][0]["sfx_cues"] = prop["by_scene"]["sc_01"]
        proj["scenes"][0]["duration_samples"] = 20 * schema.FRAME_SAMPLES
        v1 = self.root / "sfx_v1.wav"
        v2 = self.root / "sfx_v2.wav"
        v1.write_bytes(_tone_wav_bytes(2.0, freq=200.0))
        v2.write_bytes(_tone_wav_bytes(2.0, freq=500.0))

        seen_vars: list[int] = []

        def fake_sfx(_prompt, dur, *, variations=1, **_kw):
            seen_vars.append(int(variations))
            out = [SoundEffectTake(v1, "p", int(dur)), SoundEffectTake(v2, "p", int(dur))]
            return out[:variations]

        def fake_sfx_decide(_questions, _blocks, **_kwargs):
            return {
                "match_1": {"type": "score", "score": 2.5, "legend": {str(i): "" for i in range(5)}},
                "no_vocals_1": {"type": "noul", "noul": 0.15},  # unwanted vocals!
                "match_2": {"type": "score", "score": 3.6, "legend": {str(i): "" for i in range(5)}},
                "no_vocals_2": {"type": "noul", "noul": 0.96},
                "best": {"type": "choice", "choice": "var_2", "confidence": 0.93},
            }

        with mock.patch("h3_app.podcast.haru_serving.evict_haru_server"), \
                mock.patch("h3_app.audio.sfx.generate_sfx_takes", side_effect=fake_sfx), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_sfx_decide):
            post.render_scene_sfx_cues(proj, pdir, 0, self.runtime, free_gpu=lambda: None)

        self.assertEqual(seen_vars[-1], 2)
        cue_file = pdir / proj["scenes"][0]["sfx_cues"][0]["file"]
        self.assertTrue(cue_file.is_file())
        # Verify variation 2 (500 Hz) was saved rather than variation 1 (200 Hz) via zero-crossing count.
        saved = speakers.load_mono_24k(cue_file)
        zero_crossings = int(np.sum(np.diff(np.signbit(saved[:24000]))))
        self.assertGreater(zero_crossings, 700)

    def test_gender_inference_and_boundary_fade_before_pad(self) -> None:
        # Male host whose speaking_style mentions co-host ("she") must still resolve to "male".
        male_cfg = {
            "gender": "Warm baritone",
            "voice_description": "A male voice: early thirties, warm baritone.",
            "speaking_style": "He laughs when his co-host teases him and she drops wild benchmarks.",
        }
        self.assertEqual(speakers._infer_haru_gender_key(male_cfg), "male")

        # Boundary fade must taper the actual voiced audio tail before appending pad zeros (no step discontinuity).
        raw_a = np.full(12800, 0.3, dtype=np.float32)  # exact 4 frames, active to the end
        raw_b = np.full(12800, -0.3, dtype=np.float32)
        a, b = haru_serving.apply_boundary_pad_and_fade(raw_a, raw_b)
        self.assertLess(abs(float(a[12799])), 1e-3, "Voiced tail must fade smoothly before appended zero pad")
        self.assertLess(abs(float(b[12799])), 1e-3, "Voiced tail must fade smoothly before appended zero pad")

        # Boot payload should advertise decision availability, default Voice Design to Qwen, and omit Drama 3.
        boot = self.client.get("/podcast/api/boot").json()
        self.assertTrue(boot["decision_available"])
        self.assertNotIn("Drama 3", boot["voice_design_engines"])
        self.assertEqual(boot["voice_design_engines"][0], "Qwen3-TTS VoiceDesign")


class PodcastRoadmapTests(unittest.TestCase):
    """Tests for Passes 1–3 roadmap optimizations: localization, DSP, CJK subs, take history, and wave chaining."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="podcast-roadmap-")
        self.root = Path(self._tmp.name)
        self.runtime = _make_runtime(self.root)
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "H3_WORKSPACE_DIR": str(self.root / "ws"),
                "H3_CPU_ONLY": "0",
                "H3_DECISION": "0",
            },
        )
        self._env_patch.start()
        self.ws_store = WorkspaceStore(self.root / "ws_store")
        self._jobs_patch = mock.patch.object(JOBS, "store", self.ws_store)
        self._jobs_patch.start()
        self.app = FastAPI()
        install_owner_cookie(self.app, self.ws_store)
        install_podcast_page(
            self.app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        self.client = TestClient(self.app)
        self.assertEqual(self.client.get("/podcast/").status_code, 200)

    def tearDown(self) -> None:
        self._jobs_patch.stop()
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_all_nine_languages_have_localized_haru_cards_and_live_nudges(self) -> None:
        proj = schema.example_project_payload(project_id="pod_i18n_01")
        for lang in ("es", "fr", "de", "pt", "ru"):
            proj["language"] = lang
            card_a, card_b, resolved = speakers.compile_scene_cards(proj, 1, director_tweak="Tweak")
            self.assertEqual(resolved, lang)
            for card in (card_a, card_b):
                inst = card["instructions"]
                self.assertNotIn("Turn opening:", inst)
                self.assertNotIn("Ordered beats to perform", inst)
                self.assertNotIn("Pacing & focus:", inst)
                self.assertNotIn("Director override:", inst)
                self.assertNotIn("Chapter 2/", inst)
            self.assertIn(lang, live._LIVE_ANTI_LOOP_NUDGES)
            self.assertTrue(len(live._LIVE_ANTI_LOOP_NUDGES[lang]) >= 2)

    def test_planner_auto_aligns_first_speaker_and_warns_on_short_preview_or_solo_chapter(self) -> None:
        reply = json.dumps({
            "title": "Validation Test",
            "speakers": {
                "host_a": {
                    "name": "Alex",
                    "voice_description": "A male voice: warm baritone. Clean dry studio speech, no music or noise.",
                    "preview_text": "Too short.",
                }
            },
            "scenes": [
                {
                    "scene_id": "sc_01",
                    "title": "Solo Beat Test",
                    "first_speaker": "host_a",
                    "display_script": [
                        {"speaker": "host_b", "text": "Maya starts first here."},
                        {"speaker": "host_b", "text": "Maya keeps talking alone."},
                    ],
                }
            ],
        })
        parsed = planner.parse_script_reply(reply)
        # first_speaker auto-aligned to beat 1 ("host_b").
        self.assertEqual(parsed["scenes"][0]["first_speaker"], "host_b")
        joined_warnings = " ".join(parsed["warnings"])
        self.assertIn("3 s reference minimum", joined_warnings)
        self.assertIn("only lists beats for one host", joined_warnings)

    def test_reference_loudness_conditioning_and_pause_aligned_anchor_cut(self) -> None:
        # Very quiet reference clip (-35 dBFS) should be conditioned upward cleanly toward -18 LUFS.
        rate = 24000
        t = np.linspace(0.0, 5.0, 5 * rate, endpoint=False, dtype=np.float32)
        quiet = (0.015 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
        src = self.root / "quiet_ref.wav"
        pcm.write_wav(quiet, rate, src)
        dst = self.root / "cond_ref.wav"
        prep = speakers.prepare_haru_reference(src, dst)
        self.assertGreaterEqual(prep.trimmed_seconds, 4.5)
        cond = speakers.load_mono_24k(dst)
        self.assertGreater(speakers.rms(cond), speakers.rms(quiet) * 3.0)
        self.assertLessEqual(float(np.max(np.abs(cond))), 0.92)

        # Anchor > 20s with a clear pause at 17.5s should cut inside that pause (~17.5s) instead of mid-tone at 20.0s.
        t_long = np.linspace(0.0, 24.0, 24 * rate, endpoint=False, dtype=np.float32)
        long_clip = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_long)).astype(np.float32)
        long_clip[int(17.4 * rate) : int(17.7 * rate)] = 0.0
        long_path = self.root / "long_anchor.wav"
        pcm.write_wav(long_clip, rate, long_path)
        chained = speakers.chain_reference_samples(long_path, None, anchor_seconds=20.0)
        cut_s = len(chained) / float(rate)
        self.assertGreaterEqual(cut_s, 17.3)
        self.assertLessEqual(cut_s, 17.8)

    def test_alignment_silent_gate_sfx_lufs_outro_end_anchor_cjk_subs_and_vocal_leveling(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True, example_language="zh")
        pdir = store.project_dir(proj["project_id"])
        sc = proj["scenes"][0]
        sc["duration_samples"] = 30 * schema.FRAME_SAMPLES  # 4.0 s

        # Host A has clear speech tone; Host B is completely silent -> ASR should skip Host B.
        pcm.write_wav(speakers.load_mono_24k(self._write_tone("ha.wav", 4.0, 260.0)), 24000, pdir / sc["stems"]["host_a_wav"])
        pcm.write_wav(np.zeros(4 * 24000, dtype=np.float32), 24000, pdir / sc["stems"]["host_b_wav"])

        called_stems: list[str] = []

        def fake_transcribe(path, _rt, *, language="", **_kw):
            called_stems.append(f"{Path(path).name}:{language}")
            return TranscriptionResult(
                text="欢迎回到",
                language="zh",
                segments=[{"start": 0.2, "end": 1.4, "text": "欢迎回到"}],
                words=[],  # exercise CJK-aware fallback tokenizer
                engine="qwen3_asr",
            )

        with mock.patch("h3_app.podcast.haru_serving.evict_haru_server"), \
                mock.patch("h3_app.audio.transcribe.transcribe_audio", side_effect=fake_transcribe):
            words = post.align_scene_stems(proj, pdir, 0, self.runtime, free_gpu=lambda: None)

        self.assertEqual(called_stems, ["host_a.wav:zh"])
        self.assertEqual([w["word"] for w in words], ["欢", "迎", "回", "到"])

        # CJK subtitle outputs must NOT insert ASCII spaces between Chinese characters.
        srt = post.format_podcast_srt(proj, pdir)
        vtt = post.format_podcast_vtt(proj, pdir)
        ass = post.format_overlap_ass(proj, pdir)
        self.assertIn("欢迎回到", srt)
        self.assertIn("欢迎回到", vtt)
        self.assertNotIn("欢 迎", srt)
        self.assertNotIn("} {", ass)

        # Outro stinger anchors at anchor["end_ms"] (not start_ms) and normalizes by perceived loudness.
        sc["sfx_cues"] = [{
            "cue_id": "sfx_outro",
            "role": "outro_stinger",
            "anchor_word_id": words[-1]["id"],
            "offset_ms": 100,
            "prompt": "Warm closing chord",
            "duration_s": 2.0,
            "gain_db": -10.0,
            "muted": False,
            "file": f"scenes/{sc['scene_id']}/sfx_outro.wav",
        }]
        tl = schema.compute_timeline(proj, pdir)
        self.assertEqual(tl["sfx_cues"][0]["local_trigger_ms"], words[-1]["end_ms"] + 100)

        pcm.write_wav(
            (0.4 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 2.0, 48000, dtype=np.float32))).astype(np.float32),
            24000,
            pdir / sc["sfx_cues"][0]["file"],
        )
        sfx_wav = post.composite_scene_sfx(proj, pdir, 0)
        sfx_arr = speakers.load_mono_24k(sfx_wav)
        # Before anchor end_ms (1400ms), canvas should be zero; after end_ms + 100ms (1500ms) it has audible SFX.
        self.assertLess(speakers.rms(sfx_arr[: int(1.4 * 24000)]), 1e-4)
        self.assertGreater(speakers.rms(sfx_arr[int(1.6 * 24000) : int(2.6 * 24000)]), 0.015)

        # Vocal leveling pulls quiet and loud stems closer together.
        t_v = np.linspace(0.0, 2.0, 48000, endpoint=False, dtype=np.float32)
        quiet_v = (0.04 * np.sin(2.0 * np.pi * 300.0 * t_v)).astype(np.float32)
        loud_v = (0.45 * np.sin(2.0 * np.pi * 300.0 * t_v)).astype(np.float32)
        leveled_q = post._level_vocal_chapter(quiet_v)
        leveled_l = post._level_vocal_chapter(loud_v)
        self.assertGreater(speakers.rms(leveled_q), speakers.rms(quiet_v))
        self.assertLess(speakers.rms(leveled_l), speakers.rms(loud_v))

    def _write_tone(self, name: str, sec: float, freq: float) -> Path:
        p = self.root / name
        p.write_bytes(_tone_wav_bytes(sec, freq=freq))
        return p

    def test_chapter_take_history_and_reversible_restore_api(self) -> None:
        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        ref_a = self._write_tone("h_a.wav", 4.0, 210.0)
        ref_b = self._write_tone("h_b.wav", 4.0, 340.0)
        pa, _ = speakers.save_uploaded_preset("Alex Hist", ref_a, self.runtime, transcript="Hello Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya Hist", ref_b, self.runtime, transcript="Hello Maya.")
        proj = store.load(pid)
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        proj = store.save(proj)

        t_axis = np.linspace(0.0, 3.0, 3 * 24000, endpoint=False, dtype=np.float32)
        take1 = (0.18 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        take2 = (0.36 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)

        n = {"i": 0}

        def fake_stream(_cfg, *, transcript_out=None, **_kw):
            n["i"] += 1
            if n["i"] == 1:
                if transcript_out is not None:
                    transcript_out["host_a"] = "Take one line"
                return take1, take1
            if transcript_out is not None:
                transcript_out["host_a"] = "Take two line"
            return take2, take2

        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_stream):
            haru_serving.render_dual_stem_scene(proj, pdir, 0, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False)
            proj["scenes"][0]["words"] = [{"id": "w_0", "speaker": "host_a", "word": "Stale", "start_ms": 0, "end_ms": 200}]
            haru_serving.render_dual_stem_scene(proj, pdir, 0, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False)
        store.save(proj)

        reloaded = store.load(pid)
        history = reloaded["scenes"][0]["take_history"]
        self.assertEqual(len(history), 1)
        tk1_id = history[0]["take_id"]
        self.assertEqual(history[0]["render_transcript"]["host_a"], "Take one line")

        # Archived audio preview endpoint serves the archived take cleanly.
        aud = self.client.get(f"/podcast/api/project/audio/scene_a?id={pid}&scene_id=sc_01&take_id={tk1_id}&format=wav")
        self.assertEqual(aud.status_code, 200)

        # Restoring take 1 swaps it back to active, clears stale words, and archives take 2 in history!
        restored = self.client.post(
            f"/podcast/api/project/scene/restore_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": tk1_id},
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        sc0 = restored.json()["project"]["scenes"][0]
        self.assertEqual(sc0["render_transcript"]["host_a"], "Take one line")
        self.assertEqual(sc0["words"], [])
        self.assertEqual(len(sc0["take_history"]), 1)
        tk2_id = sc0["take_history"][0]["take_id"]
        self.assertNotEqual(tk2_id, tk1_id)
        self.assertEqual(sc0["take_history"][0]["render_transcript"]["host_a"], "Take two line")

        # A stale browser PATCH carrying pre-restore take_history must not resurrect tk1_id or clobber tk2_id.
        stale_scenes = list(reloaded["scenes"])
        patched = self.client.patch(f"/podcast/api/project?id={pid}", json={"scenes": stale_scenes})
        self.assertEqual(patched.status_code, 200, patched.text)
        patched_hist = patched.json()["project"]["scenes"][0]["take_history"]
        self.assertEqual([tk["take_id"] for tk in patched_hist], [tk2_id])

        # Reversible second swap back to take 2 succeeds cleanly.
        restored2 = self.client.post(
            f"/podcast/api/project/scene/restore_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": tk2_id},
        )
        self.assertEqual(restored2.status_code, 200, restored2.text)
        sc0_again = restored2.json()["project"]["scenes"][0]
        self.assertEqual(sc0_again["render_transcript"]["host_a"], "Take two line")
        self.assertEqual(len(sc0_again["take_history"]), 1)
        self.assertEqual(sc0_again["take_history"][0]["render_transcript"]["host_a"], "Take one line")

        # Frontend restore & Gemini Decision handlers must reference defined helpers in app.js.
        app_js = self.client.get("/podcast/app.js").text
        for bad_call in ("applyPayload(", "runBusy(", "writerPayload("):
            self.assertNotIn(bad_call, app_js, f"Undefined helper {bad_call} found in podcast app.js")
        self.assertIn('/project/scene/restore_take', app_js)

    def test_parallel_wave_batch_chains_completed_predecessor(self) -> None:
        import time

        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pdir = store.project_dir(proj["project_id"])
        seen_chains: dict[int, bool] = {}

        class _FakeSrv:
            def ensure_ready(self, *_a, **_kw):
                pass

        def fake_render(project, _pdir, idx, _rt, **kw):
            seen_chains[idx] = bool(kw.get("chain_prev_scene"))
            # Let idx 1 finish before idx 0 so worker picks up idx 2 strictly after idx 1 completes.
            time.sleep(0.12 if idx == 0 else 0.02)
            return {
                "scene_id": project["scenes"][idx]["scene_id"],
                "duration_samples": 12 * schema.FRAME_SAMPLES,
                "render_transcript": {"host_a": f"done {idx}", "host_b": ""},
            }

        with mock.patch("h3_app.podcast.haru_serving.shared_haru_server", return_value=_FakeSrv()), \
                mock.patch("h3_app.podcast.haru_serving.render_dual_stem_scene", side_effect=fake_render):
            haru_serving.render_dual_stem_scenes_batch(
                proj,
                pdir,
                [0, 1, 2],
                self.runtime,
                free_gpu=lambda: None,
                parallel_scenes=2,
            )

        self.assertFalse(seen_chains[0])
        self.assertFalse(seen_chains[1])
        self.assertTrue(seen_chains[2], "Wave-2 chapter 3 should chain after chapter 2 completes")

    def test_live_studio_continuity_prevents_restarting_from_beginning(self) -> None:
        import base64

        # 1) Short natural backchannels / agreements must NOT false-positive repetition detection.
        self.assertIsNone(live.detect_repetition_loop([
            ("Alex", "Yeah totally!"),
            ("Maya", "Yeah totally!"),
            ("Alex", "Yeah totally!"),
        ]))
        self.assertIsNone(live.detect_repetition_loop([
            ("林远", "确实是这样"),
            ("苏晚", "确实是这样"),
            ("林远", "确实是这样"),
        ]))

        # 2) Monologue handoff & `done` rollover MUST preserve mid-conversation continuity lock + recent context
        #    (and never wipe conversation_memory), preventing Haru from restarting from sentence 1.
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        ref_a = self._write_tone("lv_a.wav", 4.0, 210.0)
        ref_b = self._write_tone("lv_b.wav", 4.0, 340.0)
        pa, _ = speakers.save_uploaded_preset("Alex Live", ref_a, self.runtime, transcript="Hello Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya Live", ref_b, self.runtime, transcript="Hello Maya.")
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        proj = store.save(proj)

        t = np.linspace(0.0, schema.FRAME_SAMPLES / 24000.0, schema.FRAME_SAMPLES, endpoint=False, dtype=np.float32)
        tone = (0.22 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)
        frame_b64 = base64.b64encode((tone * 32767.0).astype("<i2").tobytes()).decode("ascii")
        silent_b64 = base64.b64encode(np.zeros(schema.FRAME_SAMPLES, dtype="<i2").tobytes()).decode("ascii")

        captured_updates: list[dict] = []

        class _MonoThenDoneWS:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.is_b = (idx % 2 == 1)
                self.step = 0
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    captured_updates.append(msg["session"])
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.step += 1
                    if self.is_b:
                        self.q.append({
                            "type": "response.output_audio_transcript.delta",
                            "delta": f"We just covered benchmark stage {self.step} on NVFP4 kernels. ",
                        })
                        self.q.append({
                            "type": "response.output_audio.delta",
                            "delta": frame_b64,
                            "done": (self.idx >= 2 and self.step == 3),
                        })
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": silent_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        counter = {"n": 0}

        def _open_ws(*_a, **_k):
            i = counter["n"]
            counter["n"] += 1
            return _MonoThenDoneWS(i)

        events: list[dict] = []
        runner = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(topic="NVFP4 Benchmarks", language="en", first_speaker="host_a"),
            on_event=events.append,
            audio_mode="pcm16",
            anti_loop=True,
        )
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_ws):
            runner.run(
                pace_realtime=False,
                max_ticks=20,
                anti_loop_cooldown_ticks=3,
                monologue_window_ticks=5,
                monologue_dominant_ticks=4,
                monologue_quiet_max_ticks=1,
            )

        self.assertGreaterEqual(len(captured_updates), 6)
        # Swap #1 (monologue handoff): MUST keep recent conversation context + anti-restart continuity lock!
        swap1_inst = captured_updates[2]["instructions"]
        self.assertIn("MID-CONVERSATION CONTINUATION", swap1_inst)
        self.assertIn("without restarting", swap1_inst)
        self.assertIn("Just moments ago in this conversation", swap1_inst)
        self.assertIn("NVFP4 kernels", swap1_inst)
        # Swap #2 (`done: True` auto-rollover): seamlessly triggered a rollover with continuity!
        self.assertTrue(any(e.get("type") == "rollover" for e in events))
        self.assertGreater(len(runner.conversation_memory), 0)

        # 3) Gemini Decision live loop confirmation distinguishes false alarm vs real loop.
        with mock.patch.dict(os.environ, {"H3_DECISION": "1", "GEMINI_API_KEY": "test-key"}):
            with mock.patch("h3_app.llm.decisions.decide", return_value={"is_loop": {"type": "noul", "noul": 0.22}}):
                self.assertFalse(podcast_decision.confirm_live_loop([("A", "one"), ("B", "two"), ("A", "three")]))
            with mock.patch("h3_app.llm.decisions.decide", return_value={"is_loop": {"type": "noul", "noul": 0.89}}):
                self.assertTrue(podcast_decision.confirm_live_loop([("A", "same"), ("B", "same"), ("A", "same")]))

    def test_large_vram_servers_do_not_auto_evict_haru_vllm_and_hf_token_resolves(self) -> None:
        from types import SimpleNamespace
        from h3_ui.podcast.page import PodcastPageServices

        # 1) PodcastPageServices.from_bootstrap falls back to h3_models.resolve_hf_token()
        fake_app_services = SimpleNamespace(
            engine_deps=SimpleNamespace(
                runtime_config=lambda: self.runtime,
                generation_services=lambda: SimpleNamespace(),
            ),
            dubbing_actions=None,
            interrupt=None,
        )
        svc = PodcastPageServices.from_bootstrap(fake_app_services)
        with mock.patch("h3_models.resolve_hf_token", return_value="hf_resolved_tok"):
            self.assertEqual(svc.hf_token(), "hf_resolved_tok")

        # 2) Large-VRAM profiles (h200, b200, b300) keep haru_vllm warm on automatic eviction,
        #    while explicit force=True and smaller profiles still evict.
        fake_srv = mock.MagicMock()
        fake_srv.config = haru_serving.HaruServerConfig(backend="haru_vllm")
        fake_srv.sleep.return_value = True

        for profile in ("h200", "b200", "b300"):
            fake_srv.sleep.reset_mock()
            reports: list[str] = []
            with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False), \
                    mock.patch.object(haru_serving, "_HARU_SERVER", fake_srv):
                self.assertFalse(haru_serving.evict_haru_server(report=reports.append))
                fake_srv.sleep.assert_not_called()
                self.assertTrue(any(profile.upper() in msg for msg in reports))
                # Explicit manual eviction (force=True) still stops Haru.
                self.assertTrue(haru_serving.evict_haru_server(force=True))
                fake_srv.sleep.assert_called_once()

        # Default profile with >= 130 GiB GPU also stays warm; H100 / 96 GiB default evict normally.
        fake_srv.sleep.reset_mock()
        with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": "default"}, clear=False), \
                mock.patch("h3_app.gpu_runtime.gpu_memory", return_value=(60000.0, 144000.0, "")), \
                mock.patch.object(haru_serving, "_HARU_SERVER", fake_srv):
            self.assertFalse(haru_serving.evict_haru_server())
            fake_srv.sleep.assert_not_called()

        for profile, mem in (("h100", (10000.0, 81920.0, "")), ("default", (10000.0, 98304.0, ""))):
            fake_srv.sleep.reset_mock()
            with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False), \
                    mock.patch("h3_app.gpu_runtime.gpu_memory", return_value=mem), \
                    mock.patch.object(haru_serving, "_HARU_SERVER", fake_srv):
                self.assertTrue(haru_serving.evict_haru_server())
                fake_srv.sleep.assert_called_once()

    def test_dead_air_live_abort_and_silence_gap_qc(self) -> None:
        sr = schema.SAMPLE_RATE_NATIVE
        fs = schema.FRAME_SAMPLES
        # 1) Interior 7s dead-air gap inside an otherwise voiced 20s chapter must hard-fail local QC.
        voiced_6s = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 6) / sr)).astype(np.float32)
        silent_7s = np.zeros(sr * 7, dtype=np.float32)
        voiced_7s = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr * 7) / sr)).astype(np.float32)
        gap_a = np.concatenate([voiced_6s, silent_7s, np.zeros_like(voiced_7s)])
        gap_b = np.concatenate([np.zeros_like(voiced_6s), silent_7s, voiced_7s])

        qc_gap = podcast_decision.local_chapter_qc(gap_a, gap_b, expected_lang="en")
        self.assertTrue(qc_gap["hard_fail"])
        self.assertIn("dead_air", qc_gap["defect_keys"])
        self.assertGreaterEqual(qc_gap["metrics"]["max_gap_s"], 6.5)

        # Clean 18s alternating dialogue with brief 0.4s pauses passes local QC cleanly.
        brief_pause = np.zeros(int(sr * 0.4), dtype=np.float32)
        clean_a = np.concatenate([voiced_6s, brief_pause, np.zeros_like(voiced_6s), brief_pause, voiced_6s[: sr * 4]])
        clean_b = np.concatenate([np.zeros_like(voiced_6s), brief_pause, voiced_6s, brief_pause, np.zeros(sr * 4, dtype=np.float32)])
        qc_clean = podcast_decision.local_chapter_qc(clean_a, clean_b, expected_lang="en")
        self.assertFalse(qc_clean["hard_fail"])
        self.assertLess(qc_clean["metrics"]["max_gap_s"], 1.0)

        # 2) Live dead-air abort stops `_run_crosswired_websocket_scene` early when both hosts stall silent.
        silent_frame = np.zeros(fs, dtype=np.float32)
        voiced_frame = (0.12 * np.sin(2.0 * np.pi * 240.0 * np.arange(fs) / sr)).astype(np.float32)

        class _StallingPair:
            def __init__(self) -> None:
                self.ticks = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def step(self, _feed_a, _feed_b, *, tick_label: str = ""):
                self.ticks += 1
                # Speak for 3 ticks then stall into continuous silence.
                if self.ticks <= 3:
                    return haru_serving.DuplexTick(voiced_frame, silent_frame, "hi", "", {}, {"is_pad": True})
                return haru_serving.DuplexTick(silent_frame, silent_frame, "", "", {"is_pad": True}, {"is_pad": True})

        stalling_pair = _StallingPair()
        tick0 = haru_serving.DuplexTick(voiced_frame, silent_frame, "hello", "", {}, {"is_pad": True})
        meta_out: dict[str, object] = {}
        with mock.patch.object(haru_serving.HaruDuplexPair, "open", return_value=(stalling_pair, tick0)):
            out_a, out_b = haru_serving._run_crosswired_websocket_scene(
                haru_serving.HaruServerConfig(backend="haru_vllm"),
                ref_a_b64="",
                ref_b_b64="",
                card_a={"instructions": "test", "is_first_speaker": True},
                card_b={"instructions": "test", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=60,
                meta_out=meta_out,
            )
        self.assertTrue(meta_out["dead_air_stall"])
        self.assertGreaterEqual(meta_out["max_gap_s"], 7.5)
        self.assertEqual(len(out_a), len(out_b))
        # Must abort well before the 60s target (60 * 7.5 = 450 frames).
        self.assertLess(len(out_a) // fs, 120)

    def test_parallel_batch_sequential_recovery_and_big_vram_deploy_config(self) -> None:
        import yaml

        # 1) B300 / large-VRAM deploy config expands KV cache & CFG sequence headroom.
        base_yaml = self.root / "haru_b300_base.yaml"
        base_yaml.write_text(
            yaml.safe_dump({
                "duplex_session": {"max_sessions": 2},
                "stages": [
                    {"stage_id": 0, "max_num_seqs": 2, "max_model_len": 32768, "kv_cache_memory_bytes": 8589934592},
                ],
            }),
            encoding="utf-8",
        )
        b300_path = haru_serving.build_parallel_deploy_config(
            base_yaml,
            self.root / "haru_b300_parallel4.yaml",
            max_parallel_scenes=4,
            gpu_total_gib=280.0,
        )
        b300_cfg = yaml.safe_load(b300_path.read_text(encoding="utf-8"))
        self.assertEqual(b300_cfg["duplex_session"]["max_sessions"], 8)
        self.assertEqual(b300_cfg["stages"][0]["max_num_seqs"], 16)
        self.assertEqual(b300_cfg["stages"][0]["kv_cache_memory_bytes"], 32 * (1024 ** 3))

        # 2) Parallel wave defers QC-failed chapters and recovers them cleanly at 1× sequential.
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create("Parallel Recovery Test", example=True)
        pdir = store.project_dir(proj["project_id"])
        call_log: list[tuple[int, int, int | None, bool]] = []
        active_now = {"n": 0}
        recovery_concurrency: list[int] = []

        def _fake_render_scene(
            project,
            project_dir,
            scene_index,
            runtime,
            *,
            max_auto_retries=1,
            min_score_to_replace=None,
            chain_prev_scene=True,
            **_kw,
        ):
            active_now["n"] += 1
            try:
                sid = project["scenes"][scene_index]["scene_id"]
                call_log.append((scene_index, max_auto_retries, min_score_to_replace, chain_prev_scene))
                if min_score_to_replace is not None:
                    recovery_concurrency.append(active_now["n"])
                    return {
                        "scene_id": sid,
                        "language": "en",
                        "duration_samples": 48000,
                        "guidance_scale": 1.65,
                        "director_tweak": "",
                        "render_transcript": {"host_a": "Recovered A", "host_b": "Recovered B"},
                        "decision": {"score": 88, "pass": True, "should_retry": False, "flags": []},
                        "needs_retake": False,
                        "attempts": 1,
                    }
                # Make chapter 1 fail QC with dead-air during the parallel wave.
                if scene_index == 1:
                    return {
                        "scene_id": sid,
                        "language": "en",
                        "duration_samples": 48000,
                        "guidance_scale": 1.7,
                        "director_tweak": "",
                        "render_transcript": {"host_a": "", "host_b": ""},
                        "decision": {
                            "score": 35,
                            "pass": False,
                            "should_retry": True,
                            "flags": ["Long dead-air silence gap (8.0s)"],
                            "defect_keys": ["dead_air"],
                        },
                        "needs_retake": True,
                        "attempts": 1,
                    }
                return {
                    "scene_id": sid,
                    "language": "en",
                    "duration_samples": 48000,
                    "guidance_scale": 1.7,
                    "director_tweak": "",
                    "render_transcript": {"host_a": "Good A", "host_b": "Good B"},
                    "decision": {"score": 84, "pass": True, "should_retry": False, "flags": []},
                    "needs_retake": False,
                    "attempts": 1,
                }
            finally:
                active_now["n"] -= 1

        fake_srv = mock.MagicMock()
        with mock.patch.object(haru_serving, "shared_haru_server", return_value=fake_srv), \
                mock.patch.object(haru_serving, "render_dual_stem_scene", side_effect=_fake_render_scene):
            results = haru_serving.render_dual_stem_scenes_batch(
                proj,
                pdir,
                [0, 1],
                self.runtime,
                free_gpu=lambda: None,
                parallel_scenes=2,
                auto_qc=True,
            )

        self.assertEqual(len(results), 2)
        # Parallel wave calls must pass max_auto_retries=0.
        wave_calls = [c for c in call_log if c[2] is None]
        self.assertEqual(len(wave_calls), 2)
        self.assertTrue(all(c[1] == 0 for c in wave_calls))
        # Recovery ran for scene 1 alone (concurrency == 1) with min_score_to_replace == 35 and chain_prev_scene=True.
        rec_calls = [c for c in call_log if c[2] is not None]
        self.assertEqual(len(rec_calls), 1)
        self.assertEqual(rec_calls[0], (1, 0, 35, True))
        self.assertEqual(recovery_concurrency, [1])
        self.assertEqual(results[1]["decision"]["score"], 88)
        self.assertEqual(results[1]["decision"]["recovery"], "sequential_1x")
        self.assertEqual(results[1]["decision"]["kept_attempt"], 2)

    def test_step5_streaming_mixer_and_mix_stamp_range_headers(self) -> None:
        # 1) mixer.js must use streaming MediaElementAudioSourceNode, never full-file decodeAudioData.
        mixer_src = Path("h3_ui/podcast/page/mixer.js").read_text(encoding="utf-8")
        self.assertIn("createMediaElementSource", mixer_src)
        self.assertNotIn("decodeAudioData", mixer_src)

        # 2) Mix endpoint returns a stable mix_stamp and Range requests return 206 Partial Content.
        self.client.get("/podcast/")
        created = self.client.post("/podcast/api/projects", json={"title": "Stream Mix Test", "example": True})
        self.assertEqual(created.status_code, 200)
        proj = created.json()["project"]
        pid = proj["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        sr = schema.SAMPLE_RATE_NATIVE
        tone_a = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        tone_b = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        for sc in proj["scenes"]:
            pcm.write_wav(tone_a, sr, schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]))
            pcm.write_wav(tone_b, sr, schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]))

        mix_res = self.client.post(f"/podcast/api/project/mix?id={pid}", json={})
        self.assertEqual(mix_res.status_code, 200, mix_res.text)
        stamp = mix_res.json().get("mix_stamp") or ""
        self.assertTrue(len(stamp) > 0)

        # Playback files must already exist when Build returns.
        cached = list((pdir / post.MP3_CACHE_DIR).glob("*.mp3"))
        for stem in ("track_1_host_a", "track_2_host_b", "track_3_sfx", "podcast_master_stereo"):
            self.assertTrue(any(stem in path.name and path.stat().st_size for path in cached), stem)

        url = f"/podcast/api/project/audio/track_1_host_a?id={pid}&v={stamp}&format=mp3"
        with mock.patch.object(post, "run_media_process", side_effect=AssertionError("encoded on replay")):
            initial = self.client.get(url, headers={"Range": "bytes=0-"})
            self.assertEqual(initial.status_code, 200)
            self.assertEqual(initial.headers["accept-ranges"], "bytes")
            self.assertEqual(initial.headers["content-type"], "audio/mpeg")
            for start in (0, 2048, 0):
                response = self.client.get(url, headers={
                    "Range": f"bytes={start}-{start + 1023}", "Accept-Encoding": "gzip",
                })
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.headers["content-type"], "audio/mpeg")
                self.assertEqual(response.headers["content-length"], "1024")
                self.assertEqual(response.content, initial.content[start:start + 1024])
                self.assertIn("private, max-age=2592000, immutable", response.headers["cache-control"])
            stale = self.client.get(url.replace(stamp, "old"), headers={"Range": "bytes=0-1023"})
            self.assertIn("no-cache", stale.headers["cache-control"])

        # Replacing a chapter must invalidate both the UI and direct export URLs.
        path = schema.resolve_project_file(pdir, proj["scenes"][0]["stems"]["host_a_wav"])
        pcm.write_wav(tone_a[:sr], sr, path)
        refreshed = self.client.get(f"/podcast/api/project?id={pid}").json()
        self.assertFalse(any(refreshed["exports"].values()))
        self.assertEqual(refreshed["mix_stamp"], "")
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(f"/podcast/api/project/audio/master?id={pid}&download=true").status_code, 404)
        self.assertEqual(self.client.get(f"/podcast/api/project/avatar-tracks?id={pid}").status_code, 404)
        rebuilt = self.client.post(f"/podcast/api/project/mix?id={pid}", json={}).json()
        self.assertTrue(rebuilt["exports"]["podcast_master_stereo"])
        self.assertNotEqual(rebuilt["mix_stamp"], stamp)

    def test_mix_mp3_cache_and_alignment_survive_mtime_drift_and_volume_remount(self) -> None:
        self.client.get("/podcast/")
        created = self.client.post("/podcast/api/projects", json={"title": "Remount Persist Test", "example": True})
        self.assertEqual(created.status_code, 200)
        proj = created.json()["project"]
        pid = proj["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        sr = schema.SAMPLE_RATE_NATIVE
        tone_a = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        tone_b = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        for sc in proj["scenes"]:
            pcm.write_wav(tone_a, sr, schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]))
            pcm.write_wav(tone_b, sr, schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]))

        def _mark_aligned(p):
            for sc in p["scenes"]:
                sc["duration_samples"] = len(tone_a)
                sc["words"] = [{"id": f"{sc['scene_id']}_w0", "speaker": "host_a", "word": "hello", "start_ms": 0, "end_ms": 400}]
                sc["aligned_stems_sig"] = schema.scene_stems_signature(pdir, sc)

        store.edit(pid, _mark_aligned)

        with mock.patch("h3_app.gpu_runtime.persist_caches") as persist_mock:
            mix_res = self.client.post(f"/podcast/api/project/mix?id={pid}", json={})
            self.assertEqual(mix_res.status_code, 200, mix_res.text)
            persist_mock.assert_called_once()
        stamp = mix_res.json()["mix_stamp"]
        self.assertTrue(stamp)

        # Warm avatar lip-sync track cache once.
        av1 = self.client.get(f"/podcast/api/project/avatar-tracks?id={pid}&v={stamp}")
        self.assertEqual(av1.status_code, 200, av1.text)

        # Simulate a Modal container redeploy / volume remount: truncate & shift mtime_ns on every
        # WAV file AND clear the in-memory signature cache.
        for wav in pdir.rglob("*.wav"):
            st = wav.stat()
            shifted_s = (st.st_mtime_ns // 1_000_000_000) + 120
            os.utime(wav, ns=(shifted_s * 1_000_000_000, shifted_s * 1_000_000_000))
        with schema._FILE_SIG_CACHE_LOCK:
            schema._FILE_SIG_CACHE.clear()

        reopened = self.client.get(f"/podcast/api/project?id={pid}").json()
        self.assertTrue(reopened["exports"]["track_1_host_a"])
        self.assertTrue(reopened["exports"]["track_2_host_b"])
        self.assertTrue(reopened["exports"]["track_3_sfx"])
        self.assertTrue(reopened["exports"]["podcast_master_stereo"])
        self.assertEqual(reopened["mix_stamp"], stamp)
        for row in reopened["timeline"]["scenes"]:
            self.assertFalse(row["stale_alignment"])
            self.assertFalse(row["needs_align"])

        # Cached MP3 playback must still hit without re-running ffmpeg.
        url = f"/podcast/api/project/audio/track_1_host_a?id={pid}&v={stamp}&format=mp3"
        with mock.patch.object(post, "run_media_process", side_effect=AssertionError("re-encoded after remount")):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers["content-type"], "audio/mpeg")

        # Avatar lip-sync tracks must also hit disk cache after mtime drift.
        from h3_app.virtual_hosts import store as vh_store
        with mock.patch.object(vh_store, "extract_offline_lip_track", side_effect=AssertionError("re-analyzed avatar tracks")):
            av2 = self.client.get(f"/podcast/api/project/avatar-tracks?id={pid}&v={stamp}")
            self.assertEqual(av2.status_code, 200)

        # A real content edit of the exact same byte length and same mtime MUST still invalidate.
        p0 = schema.resolve_project_file(pdir, proj["scenes"][0]["stems"]["host_a_wav"])
        before_st = p0.stat()
        alt_tone = (0.15 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        pcm.write_wav(alt_tone, sr, p0)
        os.utime(p0, ns=(before_st.st_atime_ns, before_st.st_mtime_ns))
        with schema._FILE_SIG_CACHE_LOCK:
            schema._FILE_SIG_CACHE.clear()
        invalidated = self.client.get(f"/podcast/api/project?id={pid}").json()
        self.assertFalse(any(invalidated["exports"].values()))
        self.assertEqual(invalidated["mix_stamp"], "")

    def test_legacy_mtime_mix_and_alignment_markers_survive_second_truncation(self) -> None:
        self.client.get("/podcast/")
        created = self.client.post("/podcast/api/projects", json={"title": "Legacy Marker Test", "example": True})
        self.assertEqual(created.status_code, 200)
        proj = created.json()["project"]
        pid = proj["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        sr = schema.SAMPLE_RATE_NATIVE
        tone_a = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr) / sr)).astype(np.float32)
        tone_b = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr) / sr)).astype(np.float32)
        for sc in proj["scenes"]:
            pcm.write_wav(tone_a, sr, schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]))
            pcm.write_wav(tone_b, sr, schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]))

        mix_res = self.client.post(f"/podcast/api/project/mix?id={pid}", json={})
        self.assertEqual(mix_res.status_code, 200, mix_res.text)
        proj = store.load(pid)

        # Rewrite mix_sources.json and aligned_stems_sig using legacy nanosecond mtime signatures,
        # then truncate on-disk mtimes to whole seconds (as Modal Volume v1 does on remount).
        def _legacy_sig(path: Path) -> str:
            if not path.is_file():
                return ""
            st = path.stat()
            return f"{st.st_size}:{(st.st_mtime_ns // 1_000_000_000) * 1_000_000_000 + 654321987}"

        legacy_sources = {
            "scenes": [
                [sc["scene_id"], f"{_legacy_sig(pdir / sc['stems']['host_a_wav'])}|{_legacy_sig(pdir / sc['stems']['host_b_wav'])}"]
                for sc in proj["scenes"]
            ],
            "sfx": [_legacy_sig(pdir / sc["stems"]["sfx_wav"]) for sc in proj["scenes"]],
            "music": "",
            "music_path": "",
            "duck_depth_db": None,
            "export_sample_rate": int(proj["export_sample_rate"]),
        }
        legacy_outputs = {name: _legacy_sig(pdir / "export" / f"{name}.wav") for name in post.MIX_TRACKS}
        schema.atomic_write_json(pdir / "export" / "mix_sources.json", {
            "sources": legacy_sources,
            "outputs": legacy_outputs,
            "levels": post._master_levels(proj),
        })

        def _set_legacy_align(p):
            for idx, sc in enumerate(p["scenes"]):
                sc["words"] = [{"id": f"{sc['scene_id']}_w0", "speaker": "host_a", "word": "ok", "start_ms": 0, "end_ms": 200}]
                sc["aligned_stems_sig"] = legacy_sources["scenes"][idx][1]

        store.edit(pid, _set_legacy_align)

        for wav in pdir.rglob("*.wav"):
            st = wav.stat()
            sec = st.st_mtime_ns // 1_000_000_000
            os.utime(wav, ns=(sec * 1_000_000_000, sec * 1_000_000_000))

        reopened = self.client.get(f"/podcast/api/project?id={pid}").json()
        self.assertTrue(reopened["exports"]["track_1_host_a"])
        self.assertTrue(reopened["exports"]["track_2_host_b"])
        self.assertTrue(reopened["exports"]["podcast_master_stereo"])
        self.assertTrue(reopened["mix_stamp"])
        for row in reopened["timeline"]["scenes"]:
            self.assertFalse(row["stale_alignment"])
            self.assertFalse(row["needs_align"])

    def test_regenerated_scene_detected_as_needing_realignment(self) -> None:
        self.client.get("/podcast/")
        created = self.client.post("/podcast/api/projects", json={"title": "Realign Detect Test", "example": True})
        self.assertEqual(created.status_code, 200)
        proj = created.json()["project"]
        pid = proj["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        sr = schema.SAMPLE_RATE_NATIVE
        tone_a = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        tone_b = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr * 2) / sr)).astype(np.float32)
        for sc in proj["scenes"][:2]:
            pcm.write_wav(tone_a, sr, schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"]))
            pcm.write_wav(tone_b, sr, schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"]))

        # Stamp both rendered scenes as aligned with matching disk stem signatures.
        def _mark_aligned(p):
            for sc in p["scenes"][:2]:
                sc["duration_samples"] = len(tone_a)
                sc["words"] = [{"id": f"{sc['scene_id']}_a0", "speaker": "host_a", "word": "hello", "start_ms": 0, "end_ms": 400}]
                sc["aligned_stems_sig"] = schema.scene_stems_signature(pdir, sc)

        store.edit(pid, _mark_aligned)
        payload1 = self.client.get(f"/podcast/api/project?id={pid}").json()
        tl1 = {r["scene_id"]: r for r in payload1["timeline"]["scenes"]}
        sid0, sid1 = proj["scenes"][0]["scene_id"], proj["scenes"][1]["scene_id"]
        self.assertFalse(tl1[sid0]["needs_align"])
        self.assertFalse(tl1[sid1]["needs_align"])

        # Regenerate scene 1 stems on disk (longer audio -> new size/mtime signature),
        # even WITHOUT clearing words yet: timeline must immediately flag stale_alignment & needs_align!
        longer_a = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 3) / sr)).astype(np.float32)
        longer_b = (0.15 * np.sin(2.0 * np.pi * 330.0 * np.arange(sr * 3) / sr)).astype(np.float32)
        pcm.write_wav(longer_a, sr, schema.resolve_project_file(pdir, proj["scenes"][1]["stems"]["host_a_wav"]))
        pcm.write_wav(longer_b, sr, schema.resolve_project_file(pdir, proj["scenes"][1]["stems"]["host_b_wav"]))

        payload2 = self.client.get(f"/podcast/api/project?id={pid}").json()
        tl2 = {r["scene_id"]: r for r in payload2["timeline"]["scenes"]}
        self.assertFalse(tl2[sid0]["needs_align"])
        self.assertTrue(tl2[sid1]["stale_alignment"])
        self.assertTrue(tl2[sid1]["needs_align"])

        # A stale browser PATCH sending back the old words+sig must NOT resurrect stale alignment.
        stale_patch_scenes = payload1["project"]["scenes"]
        patched = self.client.patch(f"/podcast/api/project?id={pid}", json={"scenes": stale_patch_scenes})
        self.assertEqual(patched.status_code, 200)
        sc1_after_patch = next(s for s in patched.json()["project"]["scenes"] if s["scene_id"] == sid1)
        self.assertEqual(sc1_after_patch["words"], [])
        self.assertEqual(sc1_after_patch["aligned_stems_sig"], "")

        # Align Missing (`only_missing=True`) must detect and align ONLY sid1, then clear needs_align!
        aligned_indices: list[int] = []

        def _fake_align(p, _pdir, idx, _rt, **_kw):
            aligned_indices.append(idx)
            sid = p["scenes"][idx]["scene_id"]
            return [{"id": f"{sid}_a0", "speaker": "host_a", "word": "fresh", "start_ms": 0, "end_ms": 500}]

        with mock.patch.object(post, "align_scene_stems", side_effect=_fake_align):
            align_res = self.client.post(f"/podcast/api/project/align?id={pid}", json={"only_missing": True})
            self.assertEqual(align_res.status_code, 200, align_res.text)
            run_id = align_res.json()["run"]["id"]
            for _ in range(50):
                st_res = self.client.get(f"/podcast/api/runs/{run_id}").json()["run"]
                if not st_res["active"]:
                    break
                import time
                time.sleep(0.05)

        self.assertEqual(aligned_indices, [1])
        payload3 = self.client.get(f"/podcast/api/project?id={pid}").json()
        tl3 = {r["scene_id"]: r for r in payload3["timeline"]["scenes"]}
        self.assertFalse(tl3[sid1]["needs_align"])
        self.assertFalse(tl3[sid1]["stale_alignment"])
        sc1_final = next(s for s in payload3["project"]["scenes"] if s["scene_id"] == sid1)
        self.assertEqual(sc1_final["words"][0]["word"], "fresh")
        self.assertEqual(sc1_final["aligned_stems_sig"], tl3[sid1]["stems_sig"])

    def test_chapter_closing_cards_smart_stop_rollback_wrapup_and_ending_qc(self) -> None:
        sr = schema.SAMPLE_RATE_NATIVE
        fs = schema.FRAME_SAMPLES
        silent_frame = np.zeros(fs, dtype=np.float32)
        voiced_a = (0.14 * np.sin(2.0 * np.pi * 220.0 * np.arange(fs) / sr)).astype(np.float32)
        voiced_b = (0.14 * np.sin(2.0 * np.pi * 330.0 * np.arange(fs) / sr)).astype(np.float32)

        # 1) Character cards include concise closing / bridge guidance (EN & ZH).
        en_proj = schema.example_project_payload(language="en")
        card_a0, _card_b0, _ = speakers.compile_scene_cards(en_proj, 0)
        self.assertIn("(FINAL BEAT)", card_a0["instructions"])
        self.assertIn("7.5 Hz Cross-Wired Dual Tracks", card_a0["instructions"])
        self.assertIn("Chapter wrap-up", card_a0["instructions"])
        card_a3, _, _ = speakers.compile_scene_cards(en_proj, 3)
        self.assertIn("Episode wrap-up", card_a3["instructions"])

        zh_proj = schema.example_project_payload(language="zh")
        zh_a0, _, _ = speakers.compile_scene_cards(zh_proj, 0)
        self.assertIn("(最终节拍)", zh_a0["instructions"])
        self.assertIn("本章收尾", zh_a0["instructions"])
        self.assertIn("护眼模式救不了你", zh_a0["instructions"])
        zh_a3, _, _ = speakers.compile_scene_cards(zh_proj, 3)
        self.assertIn("本期收尾", zh_a3["instructions"])

        # All EN, ZH, and JA example episodes obey beat budgets and ship with cues + complete closing beats.
        ja_proj = schema.example_project_payload(language="ja")
        for ex in (en_proj, zh_proj, ja_proj):
            self.assertTrue(ex.get("relationship"))
            for sc in ex["scenes"]:
                beats = sc["display_script"]
                min_b, max_b = planner.beat_budget_for_duration(sc["target_duration_s"])
                self.assertGreaterEqual(len(beats), min_b)
                self.assertLessEqual(len(beats), max_b)
                for beat in beats:
                    self.assertTrue(beat.get("cue"), f"Missing cue in {sc['scene_id']}: {beat}")
                self.assertTrue(
                    beats[-1]["text"].endswith((".", "!", "。", "！")),
                    f"Final beat in {sc['scene_id']} should be a resolved closing statement",
                )

        # 2) Natural acoustic pause past min_stop_frames (85% of target) requires CHAPTER_END_PAUSE_FRAMES (10 frames ≈ 1.33s)
        #    so routine 0.67s turn-taking breaths don't prematurely terminate a chapter.
        # target_duration_s=20 -> target_frames=150, min_stop_frames=128.
        class _NaturalPausePair:
            def __init__(self) -> None:
                self.tick = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def step(self, _fa, _fb, *, tick_label: str = ""):
                self.tick += 1
                t = self.tick
                if t <= 60:
                    return haru_serving.DuplexTick(voiced_a, silent_frame, "We talked about sparse models. " if t == 10 else "", "", {}, {"is_pad": True})
                if t <= 130:
                    return haru_serving.DuplexTick(silent_frame, voiced_b, "", "Yes, ten billion active weights. " if t == 70 else "", {"is_pad": True}, {})
                return haru_serving.DuplexTick(silent_frame, silent_frame, "", "", {"is_pad": True}, {"is_pad": True})

        pause_pair = _NaturalPausePair()
        tick0 = haru_serving.DuplexTick(voiced_a, silent_frame, "Welcome.", "", {}, {"is_pad": True})
        pause_meta: dict[str, object] = {}
        pause_tx: dict[str, str] = {}
        with mock.patch.object(haru_serving.HaruDuplexPair, "open", return_value=(pause_pair, tick0)):
            haru_serving._run_crosswired_websocket_scene(
                haru_serving.HaruServerConfig(backend="haru_vllm"),
                ref_a_b64="",
                ref_b_b64="",
                card_a={"instructions": "A", "is_first_speaker": True},
                card_b={"instructions": "B", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=20,
                transcript_out=pause_tx,
                meta_out=pause_meta,
            )
        # Stops right after CHAPTER_END_PAUSE_FRAMES (10 frames) past min_stop_frames (130 + 10 = 140).
        self.assertEqual(pause_pair.tick, 130 + haru_serving.CHAPTER_END_PAUSE_FRAMES)
        self.assertEqual(pause_meta["stop_reason"], "natural_pause")
        self.assertFalse(pause_meta["hit_hard_cap"])
        self.assertFalse(pause_meta["dead_air_stall"])

        # 3) Continuous speech through target + grace cap stops cleanly at hard cap without rollback or wrap-up.
        class _ContinuousSpeechPair:
            def __init__(self) -> None:
                self.tick = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def step(self, _fa, _fb, *, tick_label: str = ""):
                self.tick += 1
                if self.tick % 2 == 0:
                    return haru_serving.DuplexTick(voiced_a, silent_frame, "", "", {}, {"is_pad": True})
                return haru_serving.DuplexTick(silent_frame, voiced_b, "", "", {"is_pad": True}, {})

        cap_pair = _ContinuousSpeechPair()
        cap_meta: dict[str, object] = {}
        with mock.patch.object(haru_serving.HaruDuplexPair, "open", return_value=(cap_pair, tick0)):
            out_a, out_b = haru_serving._run_crosswired_websocket_scene(
                haru_serving.HaruServerConfig(backend="haru_vllm"),
                ref_a_b64="",
                ref_b_b64="",
                card_a={"instructions": "A", "is_first_speaker": True},
                card_b={"instructions": "B", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=20,
                meta_out=cap_meta,
            )
        self.assertEqual(cap_meta["stop_reason"], "hard_cap")
        self.assertTrue(cap_meta["hit_hard_cap"])
        self.assertEqual(len(out_a), len(out_b))

        # 4) Hardened QC gates: hard-cap cutoff and low Gemini `ending_clean` fail & request retry.
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create("Ending QC", example=True)
        pdir = store.project_dir(proj["project_id"])
        clean_a = np.concatenate([voiced_a] * 30 + [silent_frame] * 5)
        clean_b = np.concatenate([silent_frame] * 10 + [voiced_b] * 20 + [silent_frame] * 5)
        qc_cap = podcast_decision.local_chapter_qc(clean_a, clean_b, expected_lang="en", hit_hard_cap=True)
        self.assertTrue(qc_cap["hard_fail"])
        self.assertIn("rough_ending", qc_cap["defect_keys"])

        def _fake_abrupt_ending_decide(_questions, _blocks, **_kw):
            return {
                "beat_coverage": {"type": "score", "score": 3.5, "legend": {str(i): "" for i in range(5)}},
                "natural_flow": {"type": "score", "score": 3.5, "legend": {str(i): "" for i in range(5)}},
                "voice_fidelity": {"type": "score", "score": 3.5, "legend": {str(i): "" for i in range(5)}},
                "ending_clean": {"type": "score", "score": 1.0, "legend": {str(i): "" for i in range(5)}},  # 25/100 abrupt
                "overall": {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}},       # 75/100 overall
                "repetition_loop": {"type": "noul", "noul": 0.05},
                "language_drift": {"type": "noul", "noul": 0.05},
                "monologue_imbalance": {"type": "noul", "noul": 0.05},
                "audio_artifacts": {"type": "noul", "noul": 0.05},
            }

        with mock.patch("h3_app.llm.decisions.key_or_none", return_value="fake-key"), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=_fake_abrupt_ending_decide):
            verdict = podcast_decision.evaluate_chapter_take(
                proj,
                pdir,
                0,
                stem_a=clean_a,
                stem_b=clean_b,
                transcript={"host_a": "Good point.", "host_b": "Yes."},
            )
        self.assertFalse(verdict["pass"])
        self.assertTrue(verdict["should_retry"])
        self.assertIn("rough_ending", verdict["defect_keys"])

    def test_live_pivot_pause_continuity_beats_persona_and_background(self) -> None:
        import base64

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        wav_bytes = _tone_wav_bytes(4.0, rate=24000)
        for role, name in (("host_a", "Alex"), ("host_b", "Maya")):
            up = self.client.post(
                "/podcast/api/project/speakers/upload",
                data={"id": pid, "role": role, "name": name, "group": "Podcast"},
                files={"file": (f"{name.lower()}.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(up.status_code, 200, up.text)
        proj = self.client.get(f"/podcast/api/project?id={pid}").json()["project"]

        ts = np.arange(schema.FRAME_SAMPLES, dtype=np.float32) / 24000.0
        voiced_b64 = base64.b64encode(((0.22 * np.sin(2.0 * np.pi * 440.0 * ts)) * 32767.0).astype("<i2").tobytes()).decode("ascii")
        silent_b64 = base64.b64encode(bytes(schema.FRAME_SAMPLES * 2)).decode("ascii")

        # 1) "On Next Pause" pivot must wait for a genuine pause (NOT chop mid-sentence),
        #    build a mid-conversation segue anchored to the last spoken line, hand the mic to
        #    the responding host / Beat #1 speaker, and propagate beats + persona + background!
        opened_sessions: list[dict] = []

        class _PauseAwareWS:
            def __init__(self, idx: int) -> None:
                self.is_a = (idx % 2 == 0)
                self.q: list[dict] = []
                self.step = 0

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    opened_sessions.append(msg["session"])
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.step += 1
                    # Host A speaks continuously ticks 1..4 finishing a sentence on tick 4, then pauses on tick 5.
                    if self.is_a and self.step == 1:
                        self.q.append({"type": "response.output_audio_transcript.delta", "delta": "Honestly debugging at 3 AM "})
                        self.q.append({"type": "response.output_audio.delta", "delta": voiced_b64})
                    elif self.is_a and self.step in (2, 3):
                        self.q.append({"type": "response.output_audio_transcript.delta", "delta": "teaches architecture "})
                        self.q.append({"type": "response.output_audio.delta", "delta": voiced_b64})
                    elif self.is_a and self.step == 4:
                        self.q.append({"type": "response.output_audio_transcript.delta", "delta": "better than any textbook."})
                        self.q.append({"type": "response.output_audio.delta", "delta": voiced_b64})
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": silent_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        counter = {"n": 0}

        def _open_ws(*_a, **_k):
            idx = counter["n"]
            counter["n"] += 1
            return _PauseAwareWS(idx)

        events: list[dict] = []
        pivoted_requested = {"done": False}
        runner = live.LiveSimulatorRunner(
            proj,
            self.runtime,
            live.LiveDirection(
                topic="Will AI replace software engineers?",
                background="Initial background on coding agents.",
                persona_a="Bold optimist founder.",
                persona_b="Skeptical principal engineer.",
                language="en",
                first_speaker="host_a",
            ),
            on_event=events.append,
            audio_mode="pcm16",
            anti_loop=False,
        )

        orig_on_event = runner.on_event

        def _hook_event(ev: dict) -> None:
            orig_on_event(ev)
            if ev.get("type") == "frame" and ev.get("tick") == 1 and not pivoted_requested["done"]:
                pivoted_requested["done"] = True
                # Queue a non-immediate "On Next Pause" pivot while Host A is still mid-sentence!
                runner.request_pivot(
                    {
                        "topic": "Junior developer mentorship in the AI era",
                        "background": "New 2026 survey: entry-level hiring fell 25% while senior demand surged.",
                        "persona_a": "Reflective founder who suddenly cares deeply about mentoring juniors.",
                        "persona_b": "Warm, empathetic staff engineer sharing practical mentorship stories.",
                        "first_speaker": "host_a",
                        "first_speaker_explicit": False,
                        "beats": [
                            {
                                "speaker": "host_b",
                                "cue": "empathetic segue",
                                "text": "Wait, if AI writes all the boilerplate, how do junior devs get those 3 AM lessons?",
                            },
                            {
                                "speaker": "host_a",
                                "cue": "concrete proposal",
                                "text": "Pair juniors on reviewing AI-generated architectures instead of syntax.",
                            },
                        ],
                    },
                    immediate=False,
                )

        runner.on_event = _hook_event
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=_open_ws):
            runner.run(pace_realtime=False, max_ticks=9, pivot_max_wait_ticks=20)

        pivoting_ev = next((e for e in events if e.get("type") == "pivoting"), None)
        pivoted_ev = next((e for e in events if e.get("type") == "pivoted"), None)
        self.assertIsNotNone(pivoting_ev)
        self.assertIsNotNone(pivoted_ev)
        # Must NOT have chopped Host A at tick 2 or 3 — should wait until the sentence boundary pause on tick 4->5!
        self.assertGreaterEqual(pivoted_ev["tick"], 5)
        self.assertEqual(pivoted_ev["first_speaker"], "host_b")
        self.assertEqual(pivoted_ev["beat_count"], 2)
        for key in ("topic", "background", "persona_a", "persona_b", "beats"):
            self.assertIn(key, pivoted_ev["changes"])

        self.assertEqual(len(opened_sessions), 4)
        pivot_a, pivot_b = opened_sessions[2], opened_sessions[3]
        # Beat #1 belongs to host_b -> host_b leads the pivot while host_a pauses and reacts!
        self.assertFalse(pivot_a["extra_body"]["speak_first"])
        self.assertTrue(pivot_b["extra_body"]["speak_first"])
        # Both prompts anchor directly to the finished sentence, build a segue, and continue without restarting.
        for sess in (pivot_a, pivot_b):
            inst = sess["instructions"]
            self.assertIn("MID-CONVERSATION CONTINUATION", inst)
            self.assertIn("better than any textbook.", inst)
            self.assertIn("Will AI replace software engineers?", inst)
            self.assertIn("Junior developer mentorship in the AI era", inst)
            self.assertIn("Updated background & facts:", inst)
            self.assertIn("entry-level hiring fell 25%", inst)
            self.assertNotIn("(FINAL BEAT)", inst)
        # Host B gets [YOU · empathetic segue] for Beat 1 and lead Next line; Host A gets updated persona A!
        self.assertIn("[YOU · empathetic segue]", pivot_b["instructions"])
        self.assertIn("[Alex · concrete proposal]", pivot_b["instructions"])
        self.assertIn("Next line:", pivot_b["instructions"])
        self.assertIn("Warm, empathetic staff engineer", pivot_b["instructions"])
        self.assertIn("[Maya · empathetic segue]", pivot_a["instructions"])
        self.assertIn("[YOU · concrete proposal]", pivot_a["instructions"])
        self.assertIn("Next turn:", pivot_a["instructions"])
        self.assertIn("Reflective founder who suddenly cares deeply", pivot_a["instructions"])

        # 2) Cross-script persona update (English persona edit during a Chinese live show) must NOT be dropped!
        runner._active_lang = "zh"
        zh_prev = live.LiveDirection(topic="AI 编程", language="zh", persona_a="温和主持人", persona_b="冷静工程师")
        zh_next = live.LiveDirection(
            topic="AI 编程",
            language="zh",
            persona_a="Suddenly sarcastic and skeptical about hype",
            persona_b="冷静工程师",
            first_speaker="host_a",
        )
        zh_card_a, _zh_card_b, zh_lang = runner._compile_pair_cards(
            zh_next,
            include_recent=True,
            prev_direction=zh_prev,
        )
        self.assertEqual(zh_lang, "zh")
        self.assertIn("Suddenly sarcastic and skeptical about hype", zh_card_a["instructions"])

        # 3) LiveScenarioStore persists guided beats cleanly via REST API!
        sc_res = self.client.post(
            "/podcast/api/live/scenarios",
            json={
                "name": "Guided Live Beats Scenario",
                "language": "en",
                "topic": "Live AI Show",
                "background": "Testing guided live beats persistence.",
                "persona_a": "Curious host",
                "persona_b": "Witty analyst",
                "beats": [
                    {"speaker": "host_a", "cue": "hook", "text": "Open with the live benchmark twist."},
                    {"speaker": "host_b", "cue": "counter", "text": "Challenge the benchmark methodology."},
                ],
            },
        )
        self.assertEqual(sc_res.status_code, 200, sc_res.text)
        saved_scn = sc_res.json()["scenario"]
        self.assertEqual(len(saved_scn["beats"]), 2)
        self.assertEqual(saved_scn["beats"][0]["cue"], "hook")
        self.assertEqual(saved_scn["beats"][1]["speaker"], "host_b")

    def test_haru_context_window_options_gpu_peaks_deploy_yaml_and_live_rollover(self) -> None:
        import yaml

        # 1) Boot API exposes context presets peaked by active GPU profile.
        for profile, expected_peak in (
            ("default", 32768),
            ("h200", 131072),
            ("b200", 262144),
            ("b300", 262144),
        ):
            with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False), \
                 mock.patch("h3_app.podcast.haru_serving.gpu_runtime.gpu_memory", return_value=None):
                boot = self.client.get("/podcast/api/boot").json()
                self.assertEqual(boot["haru_max_context_tokens"], expected_peak, profile)
                supported = [o["tokens"] for o in boot["haru_context_options"] if o["supported"]]
                self.assertEqual(max(supported), expected_peak, profile)

        # 2) Project schema preserves saved max_model_len; local HaruServerConfig clamps to active GPU peak,
        #    while remote endpoints preserve the full requested context window.
        created = self.client.post("/podcast/api/projects", json={"title": "Ctx Window Test"}).json()
        pid = created["project"]["project_id"]
        patched = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={"serving": {**created["project"]["serving"], "max_model_len": 262144}},
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        proj = patched.json()["project"]
        self.assertEqual(proj["serving"]["max_model_len"], 262144)

        with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": "default"}, clear=False), \
             mock.patch("h3_app.podcast.haru_serving.gpu_runtime.gpu_memory", return_value=(10 * 1024, 96 * 1024)):
            local_cfg = haru_serving.HaruServerConfig.from_project(proj)
            self.assertEqual(local_cfg.max_model_len, 32768)
            remote_proj = {**proj, "serving": {**proj["serving"], "endpoint_url": "http://10.0.0.5:8098"}}
            remote_cfg = haru_serving.HaruServerConfig.from_project(remote_proj)
            self.assertEqual(remote_cfg.max_model_len, 262144)

        # 3) build_parallel_deploy_config peaks max_model_len and scales KV cache by GPU VRAM tier (even at 1×).
        base_yaml = self.root / "haru_ctx_base.yaml"
        base_yaml.write_text(
            yaml.safe_dump({
                "duplex_session": {"max_sessions": 2},
                "stages": [
                    {"stage_id": 0, "max_num_seqs": 2, "max_model_len": 32768, "kv_cache_memory_bytes": 8 * (1024 ** 3)},
                ],
            }),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": "default"}, clear=False):
            rtx_cfg = yaml.safe_load(
                haru_serving.build_parallel_deploy_config(
                    base_yaml, self.root / "ctx_rtx.yaml",
                    max_parallel_scenes=1, gpu_total_gib=96.0, max_model_len=262144,
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(rtx_cfg["stages"][0]["max_model_len"], 32768)
            self.assertEqual(rtx_cfg["stages"][0]["kv_cache_memory_bytes"], 8 * (1024 ** 3))

            h200_cfg = yaml.safe_load(
                haru_serving.build_parallel_deploy_config(
                    base_yaml, self.root / "ctx_h200.yaml",
                    max_parallel_scenes=1, gpu_total_gib=141.0, max_model_len=262144,
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(h200_cfg["stages"][0]["max_model_len"], 131072)
            self.assertEqual(h200_cfg["stages"][0]["kv_cache_memory_bytes"], 24 * (1024 ** 3))

            b200_cfg = yaml.safe_load(
                haru_serving.build_parallel_deploy_config(
                    base_yaml, self.root / "ctx_b200.yaml",
                    max_parallel_scenes=1, gpu_total_gib=180.0, max_model_len=262144,
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(b200_cfg["stages"][0]["max_model_len"], 262144)
            self.assertEqual(b200_cfg["stages"][0]["kv_cache_memory_bytes"], 32 * (1024 ** 3))

            b300_cfg = yaml.safe_load(
                haru_serving.build_parallel_deploy_config(
                    base_yaml, self.root / "ctx_b300.yaml",
                    max_parallel_scenes=1, gpu_total_gib=288.0, max_model_len=262144,
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(b300_cfg["stages"][0]["max_model_len"], 262144)
            self.assertEqual(b300_cfg["stages"][0]["kv_cache_memory_bytes"], 48 * (1024 ** 3))

        # 4) Live Studio proactive rollover ticks scale cleanly with max_model_len.
        self.assertEqual(live.live_rollover_ticks_for_context(32768), (live.LIVE_ROLLOVER_SOFT_TICKS, live.LIVE_ROLLOVER_HARD_TICKS))
        s8, h8 = live.live_rollover_ticks_for_context(8192)
        self.assertLess(s8, h8)
        self.assertLess(h8, 8192)
        s128, h128 = live.live_rollover_ticks_for_context(131072)
        s256, h256 = live.live_rollover_ticks_for_context(262144)
        self.assertGreater(h128, live.LIVE_ROLLOVER_HARD_TICKS)
        self.assertGreater(h256, h128)
        self.assertLess(s256, h256)
        self.assertLess(h256, 262144)

        # 5) Large-VRAM reuse (256K warm serves 32K without restart) vs expansion (32K -> 256K flags restart_needed).
        prev_srv = haru_serving._HARU_SERVER
        try:
            haru_serving._HARU_SERVER = None
            with mock.patch.dict(os.environ, {"H3_GPU_PROFILE": "b300"}, clear=False), \
                 mock.patch("h3_app.podcast.haru_serving.gpu_runtime.gpu_memory", return_value=(158 * 1024, 268 * 1024)):
                cfg_256 = haru_serving.HaruServerConfig(max_model_len=262144)
                cfg_32 = haru_serving.HaruServerConfig(max_model_len=32768)
                srv_256 = haru_serving.shared_haru_server(self.runtime, cfg_256)
                fake_proc = mock.MagicMock()
                fake_proc.poll.return_value = None
                fake_proc.pid = -1
                srv_256.process = fake_proc
                with mock.patch.object(srv_256, "healthy", return_value=True), \
                     mock.patch.object(srv_256, "stop", wraps=srv_256.stop) as stop_spy:
                    # 256K warm server satisfies a 32K project on B300 without restarting!
                    reused = haru_serving.shared_haru_server(self.runtime, cfg_32)
                    self.assertIs(reused, srv_256)
                    stop_spy.assert_not_called()
                    vram_32 = haru_serving.vram_lifecycle_status({"serving": {"max_model_len": 32768}}, fresh=True)
                    self.assertEqual(vram_32["running_context_tokens"], 262144)
                    self.assertFalse(vram_32["restart_needed"])

                # Conversely, a warm 32K server flags restart_needed when project requests 256K, then restarts.
                haru_serving._HARU_SERVER = None
                srv_32 = haru_serving.shared_haru_server(self.runtime, cfg_32)
                srv_32.process = fake_proc
                with mock.patch.object(srv_32, "healthy", return_value=True), \
                     mock.patch.object(srv_32, "stop", return_value=None) as stop_32_spy:
                    vram_expand = haru_serving.vram_lifecycle_status({"serving": {"max_model_len": 262144}}, fresh=True)
                    self.assertEqual(vram_expand["running_context_tokens"], 32768)
                    self.assertEqual(vram_expand["context_tokens"], 262144)
                    self.assertTrue(vram_expand["restart_needed"])
                    replaced = haru_serving.shared_haru_server(self.runtime, cfg_256)
                    self.assertIsNot(replaced, srv_32)
                    self.assertEqual(replaced.config.max_model_len, 262144)
                    stop_32_spy.assert_called_once()
        finally:
            haru_serving._HARU_SERVER = prev_srv

    def test_planner_prompt_and_parser_enforce_duration_scaled_beat_budget(self) -> None:
        self.assertEqual(planner.beat_budget_for_duration(30), (2, 2))
        self.assertEqual(planner.beat_budget_for_duration(45), (2, 2))
        self.assertEqual(planner.beat_budget_for_duration(60), (2, 2))
        self.assertEqual(planner.beat_budget_for_duration(90), (2, 3))
        self.assertEqual(planner.beat_budget_for_duration(120), (3, 4))
        self.assertEqual(planner.beat_budget_for_duration(150), (4, 5))
        self.assertEqual(planner.beat_budget_for_duration(180), (5, 6))
        self.assertEqual(planner.beat_budget_for_duration(240), (7, 8))
        self.assertEqual(planner.beat_budget_for_duration(300), (8, 10))

        prompt_30 = planner.build_script_prompt("Short tech update", scene_count=2, target_seconds=30)
        self.assertIn("STRICT MAX 2 beats for a 30s window", prompt_30)
        prompt_60 = planner.build_script_prompt("Deep dive episode", scene_count=3, target_seconds=60)
        self.assertIn("STRICT MAX 2 beats for a 60s window", prompt_60)
        prompt_120 = planner.build_script_prompt("Long chapter discussion", scene_count=2, target_seconds=120)
        self.assertIn("STRICT MAX 4 beats for a 120s window", prompt_120)
        prompt_180 = planner.build_script_prompt("Extended deep dive", scene_count=2, target_seconds=180)
        self.assertIn("STRICT MAX 6 beats for a 180s window", prompt_180)

        crowded_reply = json.dumps({
            "title": "Crowded Episode",
            "scenes": [{
                "scene_id": "sc_01",
                "title": "Too Many Beats",
                "target_duration_s": 60,
                "first_speaker": "host_a",
                "display_script": [
                    {"speaker": "host_a", "text": "Beat one opener."},
                    {"speaker": "host_b", "text": "Beat two reaction."},
                    {"speaker": "host_a", "text": "Beat three follow-up."},
                    {"speaker": "host_b", "text": "Beat four closing."},
                ],
                "haru_cues": {"situation_a": "Facts A", "situation_b": "Facts B"},
            }],
        })
        parsed = planner.parse_script_reply(crowded_reply)
        self.assertTrue(any("4 beats for a 60s window" in w and "max 2" in w and "~120s" in w for w in parsed["warnings"]))

    def test_long_chapter_multi_leg_planning_early_closing_pause_and_clean_ws_close(self) -> None:
        sr = schema.SAMPLE_RATE_NATIVE
        fs = schema.FRAME_SAMPLES
        voiced_frame = (0.12 * np.sin(2.0 * np.pi * 240.0 * np.arange(fs) / sr)).astype(np.float32)
        silent_frame = np.zeros(fs, dtype=np.float32)

        # 1) Smart remaining-beat selector adapts to early vs late stalls instead of blindly taking beats[-2:].
        beats_6 = [
            {"speaker": "host_a", "text": "Opening sparse mixture architecture overview."},
            {"speaker": "host_b", "text": "Ten billion active parameters per audio frame."},
            {"speaker": "host_a", "text": "Single Blackwell workstation memory footprint."},
            {"speaker": "host_b", "text": "Cross-wired 7.5 Hz isolated stereo stems."},
            {"speaker": "host_a", "text": "Character cards versus rigid teleprompter scripts."},
            {"speaker": "host_b", "text": "Closing synthesis and bridge to next chapter."},
        ]
        rem_early = haru_serving._select_remaining_beats(
            beats_6,
            elapsed_s=15.0,
            target_duration_s=120.0,
            transcript={"host_a": "Opening sparse mixture architecture overview.", "host_b": ""},
        )
        self.assertEqual(len(rem_early), 5)
        self.assertEqual(rem_early[0]["text"], beats_6[1]["text"])
        self.assertEqual(rem_early[-1]["text"], beats_6[-1]["text"])

        rem_late = haru_serving._select_remaining_beats(
            beats_6,
            elapsed_s=95.0,
            target_duration_s=120.0,
            transcript={"host_a": "", "host_b": ""},
        )
        self.assertLessEqual(len(rem_late), 2)
        self.assertEqual(rem_late[-1]["text"], beats_6[-1]["text"])

        # 2) Continuation cards never re-inject Chapter 1 cold-open cues, include explicit continuation
        #    turn handoff, withhold closing on middle legs, and restore closing on final leg.
        proj = schema.example_project_payload(language="en")
        card_a1, _card_b1, _ = speakers.compile_scene_cards(
            proj, 0, target_duration_s=60, beats_override=beats_6[:2], include_closing=False
        )
        self.assertNotIn("(FINAL BEAT)", card_a1["instructions"])
        self.assertIn("Mid-chapter pacing", card_a1["instructions"])

        cont_mid_a, cont_mid_b, _ = speakers.compile_continuation_cards(
            proj, 0,
            recent_transcript={"host_a": "We just unpacked sparse routing.", "host_b": "Right, ten billion active."},
            remaining_beats=beats_6[2:4],
            target_duration_s=60,
            is_final_leg=False,
            next_speaker="host_b",
        )
        self.assertIn("SEAMLESS MID-CHAPTER CONTINUATION", cont_mid_a["instructions"])
        self.assertNotIn("Chapter 1/4", cont_mid_a["instructions"])
        self.assertNotIn("Brief warm welcome", cont_mid_a["instructions"])
        self.assertIn("Pick up next straight off", cont_mid_b["instructions"])
        self.assertIn("Let Maya pick up first", cont_mid_a["instructions"])
        self.assertNotIn("(FINAL BEAT)", cont_mid_a["instructions"])

        cont_end_a, _cont_end_b, _ = speakers.compile_continuation_cards(
            proj, 0,
            recent_transcript={"host_a": "That explains the bandwidth math.", "host_b": "Exactly."},
            remaining_beats=beats_6[4:],
            target_duration_s=60,
            is_final_leg=True,
            next_speaker="host_a",
        )
        self.assertIn("(FINAL BEAT)", cont_end_a["instructions"])
        self.assertNotIn("Chapter 1/4", cont_end_a["instructions"])

        # 3) Mid-chapter sustained dead air (8 s) still aborts cleanly as dead_air_stall (no text-based early-closing override).
        class _MidDeadAirPair:
            def __init__(self) -> None:
                self.ticks = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def step(self, _feed_a, _feed_b, *, tick_label: str = ""):
                self.ticks += 1
                if self.ticks <= 45:
                    return haru_serving.DuplexTick(voiced_frame, silent_frame, "Sparse routing keeps latency sharp. ", "", {}, {"is_pad": True})
                if self.ticks <= 85:
                    return haru_serving.DuplexTick(silent_frame, voiced_frame, "", "That wraps up this chapter, next up is dual tracks. ", {"is_pad": True}, {})
                return haru_serving.DuplexTick(silent_frame, silent_frame, "", "", {"is_pad": True}, {"is_pad": True})

        meta_stall: dict[str, object] = {}
        tick0 = haru_serving.DuplexTick(voiced_frame, silent_frame, "Welcome back.", "", {}, {"is_pad": True})
        with mock.patch.object(haru_serving.HaruDuplexPair, "open", return_value=(_MidDeadAirPair(), tick0)):
            out_a, out_b = haru_serving._run_crosswired_websocket_scene(
                haru_serving.HaruServerConfig(backend="haru_vllm"),
                ref_a_b64="",
                ref_b_b64="",
                card_a={"instructions": "a", "is_first_speaker": True},
                card_b={"instructions": "b", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=180,
                meta_out=meta_stall,
            )
        self.assertTrue(meta_stall["dead_air_stall"])
        self.assertEqual(meta_stall["stop_reason"], "dead_air_stall")
        self.assertEqual(len(out_a), len(out_b))

        # 4) HaruDuplexPair.close() drains session.closed ack cleanly when socket supports settimeout.
        class _AckSock:
            def __init__(self) -> None:
                self.sent: list[str] = []
                self.closed = False
                self.timeout: float | None = None
                self.recv_calls = 0

            def settimeout(self, t: float) -> None:
                self.timeout = t

            def send(self, raw: str) -> None:
                self.sent.append(raw)

            def recv(self) -> str:
                self.recv_calls += 1
                return json.dumps({"type": "session.closed"})

            def close(self) -> None:
                self.closed = True

        sa, sb = _AckSock(), _AckSock()
        haru_serving.HaruDuplexPair(sa, sb).close()
        self.assertTrue(sa.closed and sb.closed)
        self.assertEqual(sa.recv_calls, 1)
        self.assertEqual(sb.recv_calls, 1)

        # 5) Main scene cards omit silence-biasing wording (matching Live Studio),
        #    and `_trim_trailing_silence` strips dead-air tails before seamless continuation.
        zh_ex = schema.example_project_payload(language="zh")
        zh_card_a, zh_card_b, _ = speakers.compile_scene_cards(zh_ex, 1, target_duration_s=180)
        for card in (zh_card_a, zh_card_b):
            self.assertNotIn("停顿留白", card["instructions"])
            self.assertNotIn("自然停顿", card["instructions"])
        en_card_a, en_card_b, _ = speakers.compile_scene_cards(proj, 0, target_duration_s=180)
        for card in (en_card_a, en_card_b):
            self.assertNotIn("pause quietly", card["instructions"])
            self.assertNotIn("before pausing", card["instructions"])

        long_with_dead_tail_a = np.concatenate([voiced_frame] * 20 + [silent_frame] * 60)
        long_with_dead_tail_b = np.concatenate([silent_frame] * 80)
        ta, tb = haru_serving._trim_trailing_silence(long_with_dead_tail_a, long_with_dead_tail_b, keep_pad_frames=2)
        self.assertEqual(len(ta), 22 * fs)
        self.assertEqual(len(tb), 22 * fs)

    def test_align_scene_stems_passes_canonical_qwen3_language_name_to_dub_tools(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True, example_language="en")
        pdir = store.project_dir(proj["project_id"])
        sc = proj["scenes"][0]
        sc["duration_samples"] = 30 * schema.FRAME_SAMPLES  # 4.0 s

        pcm.write_wav(speakers.load_mono_24k(self._write_tone("en_ha.wav", 4.0, 260.0)), 24000, pdir / sc["stems"]["host_a_wav"])
        pcm.write_wav(np.zeros(4 * 24000, dtype=np.float32), 24000, pdir / sc["stems"]["host_b_wav"])

        seen_payloads: list[dict[str, object]] = []

        def fake_extract(src, target, **_kwargs):
            samples = speakers.load_mono_24k(Path(src))
            return pcm.write_wav(samples, 16000, Path(target))

        def fake_dub_run(op, payload, _runtime, **_kwargs):
            self.assertEqual(op, "transcribe")
            seen_payloads.append(dict(payload))
            return {
                "segments": [{"start": 0.1, "end": 0.8, "text": "Hello world"}],
                "groups": [{"words": [
                    {"text": "Hello", "start": 0.1, "end": 0.4},
                    {"text": "world", "start": 0.45, "end": 0.8},
                ]}],
                "language": "English",
            }

        with mock.patch("h3_app.podcast.haru_serving.evict_haru_server"), \
                mock.patch("h3_app.audio.pcm.extract_mono_wav", side_effect=fake_extract), \
                mock.patch("h3_app.audio.transcribe.dub_tools.run", side_effect=fake_dub_run):
            words = post.align_scene_stems(proj, pdir, 0, self.runtime, free_gpu=lambda: None)

        self.assertEqual([p.get("language") for p in seen_payloads], ["English"])
        self.assertEqual([w["word"] for w in words], ["Hello", "world"])

    def test_regenerate_up_to_4_takes_in_parallel_with_qc_and_history(self) -> None:
        import threading
        import time

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        ref_a = self._write_tone("par4_a.wav", 4.0, 210.0)
        ref_b = self._write_tone("par4_b.wav", 4.0, 340.0)
        pa, _ = speakers.save_uploaded_preset("Alex Par4", ref_a, self.runtime, transcript="Hello Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya Par4", ref_b, self.runtime, transcript="Hello Maya.")
        proj = store.load(pid)
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        proj["serving"]["backend"] = "haru_vllm"
        proj = store.save(proj)

        t_axis = np.linspace(0.0, 2.0, 2 * 24000, endpoint=False, dtype=np.float32)

        def _mk_wave(amp: float, freq: float) -> np.ndarray:
            return (amp * np.sin(2.0 * np.pi * freq * t_axis)).astype(np.float32)

        # Seed an initial active take ("Prior take") so we verify it is preserved alongside 3 new runner-ups.
        with mock.patch(
            "h3_app.podcast.haru_serving._run_crosswired_websocket_scene",
            side_effect=lambda _cfg, *, transcript_out=None, **_kw: (
                transcript_out.update({"host_a": "Prior take line", "host_b": "Prior B"}) if transcript_out is not None else None,
                (_mk_wave(0.12, 180.0), _mk_wave(0.12, 180.0)),
            )[1],
        ):
            haru_serving.render_dual_stem_scene(
                proj, pdir, 0, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False,
            )

        # Now request num_takes=6 -> clamped to MAX_PARALLEL_TAKES (4) running concurrently!
        lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        call_counter = 0
        barrier = threading.Barrier(4, timeout=3.0)
        scores_by_tag = {1: 68, 2: 81, 3: 94, 4: 75}

        def fake_parallel_stream(_cfg, *, transcript_out=None, **_kw):
            nonlocal in_flight, max_in_flight, call_counter
            with lock:
                call_counter += 1
                idx = call_counter
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                barrier.wait()
                time.sleep(0.02)
            finally:
                with lock:
                    in_flight -= 1
            if transcript_out is not None:
                transcript_out["host_a"] = f"Parallel take {idx}"
                transcript_out["host_b"] = f"Reply {idx}"
            amp = 0.15 + 0.05 * idx
            return _mk_wave(amp, 200.0 + 40.0 * idx), _mk_wave(amp, 200.0 + 40.0 * idx)

        def fake_eval(_proj, _pdir, _sidx, *, transcript=None, **_kw):
            tx = str((transcript or {}).get("host_a") or "")
            take_num = int(tx.rsplit(" ", 1)[-1])
            sc_val = scores_by_tag[take_num]
            return {
                "status": "done",
                "model": "gemini-decision-1",
                "score": sc_val,
                "label": "Strong take" if sc_val >= 85 else "Good take",
                "pass": sc_val >= 75,
                "should_retry": sc_val < 75,
                "scores": {"beats": sc_val},
                "flags": [],
            }

        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_parallel_stream), \
                mock.patch("h3_app.podcast.decision.evaluate_chapter_take", side_effect=fake_eval):
            res = haru_serving.render_dual_stem_scene(
                proj,
                pdir,
                0,
                self.runtime,
                free_gpu=lambda: None,
                ensure_server_ready=False,
                auto_qc=True,
                num_takes=6,
            )
        store.save(proj)

        self.assertEqual(call_counter, schema.MAX_PARALLEL_TAKES)
        self.assertEqual(max_in_flight, 4)
        self.assertEqual(res["num_takes"], 4)
        self.assertEqual(res["kept_take"], 3)
        self.assertEqual(res["decision"]["score"], 94)
        self.assertEqual(res["decision"]["parallel_takes"], 4)
        self.assertEqual(res["decision"]["kept_take"], 3)
        self.assertEqual(res["render_transcript"]["host_a"], "Parallel take 3")

        reloaded = store.load(pid)
        hist = reloaded["scenes"][0]["take_history"]
        # 3 new runner-ups (sorted best-first: 81, 75, 68) + 1 prior active take = 4 archived takes!
        self.assertEqual(len(hist), 4)
        self.assertEqual([h_item.get("decision", {}).get("score") for h_item in hist[:3]], [81, 75, 68])
        self.assertEqual([h_item["render_transcript"]["host_a"] for h_item in hist], [
            "Parallel take 2",
            "Parallel take 4",
            "Parallel take 1",
            "Prior take line",
        ])
        self.assertEqual(hist[0].get("label"), "Take 2/4 · Tight beats")
        self.assertEqual(hist[1].get("label"), "Take 4/4 · Patient pace")
        self.assertEqual(hist[2].get("label"), "Take 1/4 · Baseline")

        # Every archived take's audio streams cleanly and can be reversibly restored.
        for tk in hist:
            aud_a = self.client.get(f"/podcast/api/project/audio/scene_a?id={pid}&scene_id=sc_01&take_id={tk['take_id']}&format=wav")
            aud_b = self.client.get(f"/podcast/api/project/audio/scene_b?id={pid}&scene_id=sc_01&take_id={tk['take_id']}&format=wav")
            self.assertEqual(aud_a.status_code, 200)
            self.assertEqual(aud_b.status_code, 200)

        restored = self.client.post(
            f"/podcast/api/project/scene/restore_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": hist[0]["take_id"]},
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        self.assertEqual(restored.json()["project"]["scenes"][0]["render_transcript"]["host_a"], "Parallel take 2")

    def test_regenerate_parallel_takes_api_and_fallbacks(self) -> None:
        import threading
        import time

        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        ref_a = self._write_tone("api4_a.wav", 4.0, 220.0)
        ref_b = self._write_tone("api4_b.wav", 4.0, 330.0)
        pa, _ = speakers.save_uploaded_preset("Alex Api4", ref_a, self.runtime, transcript="Hello Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya Api4", ref_b, self.runtime, transcript="Hello Maya.")
        proj = store.load(pid)
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        proj["serving"]["backend"] = "haru_vllm"
        store.save(proj)

        # Invalid takes value returns 400.
        bad = self.client.post(f"/podcast/api/project/render?id={pid}", json={"scene_id": "sc_01", "takes": "bad"})
        self.assertEqual(bad.status_code, 400)

        t_axis = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
        wave = (0.2 * np.sin(2.0 * np.pi * 240.0 * t_axis)).astype(np.float32)

        class _FakeSrv:
            def ensure_ready(self, *_a, **_kw):
                pass

        # 1) API route POST /project/render with scene_id + takes=4 + auto_qc=False runs 4 parallel takes.
        cnt_lock = threading.Lock()
        api_calls = 0

        def fake_api_stream(_cfg, *, transcript_out=None, **_kw):
            nonlocal api_calls
            with cnt_lock:
                api_calls += 1
                k = api_calls
            if transcript_out is not None:
                transcript_out["host_a"] = f"API take {k}"
                transcript_out["host_b"] = "API B"
            return wave, wave

        with mock.patch("h3_app.podcast.haru_serving.shared_haru_server", return_value=_FakeSrv()), \
                mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_api_stream):
            started = self.client.post(
                f"/podcast/api/project/render?id={pid}",
                json={"scene_id": "sc_01", "takes": 4, "auto_qc": False},
            )
            self.assertEqual(started.status_code, 200, started.text)
            run_id = started.json()["run"]["id"]
            deadline = time.monotonic() + 8.0
            run_state = None
            while time.monotonic() < deadline:
                run_state = self.client.get(f"/podcast/api/runs/{run_id}").json()["run"]
                if not run_state["active"]:
                    break
                time.sleep(0.04)
            self.assertIsNotNone(run_state)
            self.assertIsNone(run_state["error"], f"Render run failed: {run_state}")
            self.assertIn("4 takes", run_state["message"])

        self.assertEqual(api_calls, 4)
        sc0 = store.load(pid)["scenes"][0]
        self.assertEqual(len(sc0["take_history"]), 3)

        # 2) Partial failure resilience: 1 of 4 parallel takes errors out, surviving 3 still complete cleanly.
        fail_n = {"i": 0}
        fail_lock = threading.Lock()

        def fake_partial_fail(_cfg, *, transcript_out=None, **_kw):
            with fail_lock:
                fail_n["i"] += 1
                k = fail_n["i"]
            if k == 2:
                raise RuntimeError("transient ws drop")
            if transcript_out is not None:
                transcript_out["host_a"] = f"Survivor {k}"
                transcript_out["host_b"] = "OK"
            return wave, wave

        proj2 = store.load(pid)
        proj2["scenes"][1]["take_history"] = []
        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_partial_fail):
            res_partial = haru_serving.render_dual_stem_scene(
                proj2, pdir, 1, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False, num_takes=4,
            )
        self.assertEqual(res_partial["num_takes"], 3)
        self.assertEqual(len(res_partial["take_history"]), 2)

        # 3) Non-vLLM backend (`haru_llama`) runs multi-take regeneration sequentially (max_in_flight == 1).
        llama_lock = threading.Lock()
        llama_active = 0
        llama_max = 0
        llama_calls = 0

        def fake_llama_stream(_cfg, *, transcript_out=None, **_kw):
            nonlocal llama_active, llama_max, llama_calls
            with llama_lock:
                llama_calls += 1
                llama_active += 1
                llama_max = max(llama_max, llama_active)
            try:
                time.sleep(0.02)
            finally:
                with llama_lock:
                    llama_active -= 1
            if transcript_out is not None:
                transcript_out["host_a"] = f"Llama {llama_calls}"
            return wave, wave

        proj3 = store.load(pid)
        proj3["serving"]["backend"] = "haru_llama"
        proj3["scenes"][2]["take_history"] = []
        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_llama_stream):
            res_llama = haru_serving.render_dual_stem_scene(
                proj3, pdir, 2, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False, num_takes=3,
            )
        self.assertEqual(llama_calls, 3)
        self.assertEqual(llama_max, 1)
        self.assertEqual(res_llama["num_takes"], 3)
        self.assertEqual(len(res_llama["take_history"]), 2)

        # 4) Frontend HTML & JS expose parallel takes selector and take audio preview.
        html_text = self.client.get("/podcast/").text
        app_js = self.client.get("/podcast/app.js").text
        self.assertIn('id="retry-takes"', html_text)
        self.assertIn('id="retry-takes-hint"', html_text)
        self.assertIn('id="btn-pin-active-take"', html_text)
        self.assertIn("toggleTakePreview", app_js)
        self.assertIn("syncRetryTakesControls", app_js)
        self.assertIn("/project/scene/pin_take", app_js)

    def test_pin_take_secures_active_and_archived_takes_from_pruning(self) -> None:
        created = self.client.post("/podcast/api/projects", json={"example": True}).json()
        pid = created["project"]["project_id"]
        store = schema.PodcastStore.for_runtime(self.runtime)
        pdir = store.project_dir(pid)

        ref_a = self._write_tone("pin_a.wav", 4.0, 210.0)
        ref_b = self._write_tone("pin_b.wav", 4.0, 340.0)
        pa, _ = speakers.save_uploaded_preset("Alex Pin", ref_a, self.runtime, transcript="Hello Alex.")
        pb, _ = speakers.save_uploaded_preset("Maya Pin", ref_b, self.runtime, transcript="Hello Maya.")
        proj = store.load(pid)
        proj["speakers"]["host_a"]["preset_id"] = pa.key
        proj["speakers"]["host_b"]["preset_id"] = pb.key
        store.save(proj)

        # Pinning active take before rendering returns 400.
        pre_pin = self.client.post(
            f"/podcast/api/project/scene/pin_take?id={pid}",
            json={"scene_id": "sc_01", "pinned": True},
        )
        self.assertEqual(pre_pin.status_code, 400)

        t_axis = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
        wave = (0.2 * np.sin(2.0 * np.pi * 240.0 * t_axis)).astype(np.float32)
        seq = {"n": 0}

        def fake_stream(_cfg, *, transcript_out=None, **_kw):
            seq["n"] += 1
            if transcript_out is not None:
                transcript_out["host_a"] = f"Take #{seq['n']}"
                transcript_out["host_b"] = "OK"
            return wave, wave

        # 1) Render Take #1 and pin it while active.
        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_stream):
            proj = store.load(pid)
            haru_serving.render_dual_stem_scene(
                proj, pdir, 0, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False,
            )
            store.save(proj)

        pin_active = self.client.post(
            f"/podcast/api/project/scene/pin_take?id={pid}",
            json={"scene_id": "sc_01", "pinned": True},
        )
        self.assertEqual(pin_active.status_code, 200, pin_active.text)
        self.assertTrue(pin_active.json()["project"]["scenes"][0]["take_pinned"])

        # Stale browser PATCH cannot clear take_pinned.
        stale = store.load(pid)
        stale["scenes"][0]["take_pinned"] = False
        patched = self.client.patch(f"/podcast/api/project?id={pid}", json={"scenes": stale["scenes"]})
        self.assertEqual(patched.status_code, 200)
        self.assertTrue(patched.json()["project"]["scenes"][0]["take_pinned"])

        # 2) Regenerate 12 more times (> MAX_ARCHIVED_TAKES=8): Take #1 was archived with pinned=True and survives ALL pruning!
        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_stream):
            for _ in range(12):
                proj = store.load(pid)
                haru_serving.render_dual_stem_scene(
                    proj, pdir, 0, self.runtime, free_gpu=lambda: None, ensure_server_ready=False, auto_qc=False,
                )
                store.save(proj)

        reloaded = store.load(pid)
        sc0 = reloaded["scenes"][0]
        self.assertFalse(sc0["take_pinned"])
        self.assertEqual(sc0["render_transcript"]["host_a"], "Take #13")
        hist = sc0["take_history"]
        pinned_entries = [tk for tk in hist if tk.get("pinned")]
        unpinned_entries = [tk for tk in hist if not tk.get("pinned")]
        self.assertEqual(len(pinned_entries), 1)
        self.assertEqual(pinned_entries[0]["render_transcript"]["host_a"], "Take #1")
        self.assertEqual(len(unpinned_entries), schema.MAX_ARCHIVED_TAKES)

        # Pinned Take #1 audio is still on disk and streamable.
        pinned_id = pinned_entries[0]["take_id"]
        aud = self.client.get(f"/podcast/api/project/audio/scene_a?id={pid}&scene_id=sc_01&take_id={pinned_id}&format=wav")
        self.assertEqual(aud.status_code, 200)

        # 3) Pin an archived take too, then restore pinned Take #1 -> take_pinned travels with it to active!
        second_id = unpinned_entries[0]["take_id"]
        pin_arch = self.client.post(
            f"/podcast/api/project/scene/pin_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": second_id, "pinned": True},
        )
        self.assertEqual(pin_arch.status_code, 200, pin_arch.text)

        restored = self.client.post(
            f"/podcast/api/project/scene/restore_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": pinned_id},
        )
        self.assertEqual(restored.status_code, 200, restored.text)
        sc0_restored = restored.json()["project"]["scenes"][0]
        self.assertEqual(sc0_restored["render_transcript"]["host_a"], "Take #1")
        self.assertTrue(sc0_restored["take_pinned"])

        # 4) Unpinning archived take succeeds and clears its pinned flag.
        unpin_arch = self.client.post(
            f"/podcast/api/project/scene/pin_take?id={pid}",
            json={"scene_id": "sc_01", "take_id": second_id, "pinned": False},
        )
        self.assertEqual(unpin_arch.status_code, 200, unpin_arch.text)
        hist_after = unpin_arch.json()["project"]["scenes"][0]["take_history"]
        second_after = next(tk for tk in hist_after if tk["take_id"] == second_id)
        self.assertFalse(bool(second_after.get("pinned", False)))

    def test_content_adaptive_sfx_profiles_and_low_to_rich_level_budgets(self) -> None:
        # 1) Auto-detection adapts cleanly across Professional, Comedy, Kids, Adults/Chill, and Storytelling (EN + ZH).
        cases = [
            (
                {"title": "Ep 12 · Distributed GPU Architecture", "topic_or_draft": "Deep-dive software engineering benchmarks and enterprise cloud workflows."},
                "professional",
            ),
            (
                {"title": "Absurd Startup Roast", "topic_or_draft": "Hilarious comedy banter roasting ridiculous Silicon Valley pitches with deadpan jokes."},
                "comedy",
            ),
            (
                {"title": "睡前故事 · 会飞的小恐龙", "topic_or_draft": "给小朋友讲一个温暖神奇的儿童童话故事，魔法森林里的小动物冒险。"},
                "kids",
            ),
            (
                {"title": "Midnight Coffee & Modern Relationships", "topic_or_draft": "Candid late-night adult talk about dating, burnout, and pop culture over wine."},
                "adult_chill",
            ),
            (
                {"title": "Case File 09 · The Europa Signal", "topic_or_draft": "An eerie sci-fi mystery investigation into an unsolved deep-space signal."},
                "storytelling",
            ),
        ]
        for proj_stub, expected_prof in cases:
            inferred, reason = sfx_policy.infer_sound_profile(proj_stub)
            self.assertEqual(inferred, expected_prof, f"Expected {expected_prof} for {proj_stub['title']}, got {inferred} ({reason})")
            self.assertTrue(reason)

        # 2) SFX level scales monotonically from Low -> Balanced -> Rich and gates roles cleanly.
        for prof in sfx_policy.SFX_CONCRETE_PROFILES:
            lo_min, lo_max = sfx_policy.cue_budget_for(prof, "low", 4)
            bal_min, bal_max = sfx_policy.cue_budget_for(prof, "balanced", 4)
            rich_min, rich_max = sfx_policy.cue_budget_for(prof, "rich", 4)
            self.assertLessEqual(lo_max, bal_max)
            self.assertLess(bal_max, rich_max)
            self.assertLessEqual(lo_min, bal_min)
            self.assertLess(bal_min, rich_min)

        # Low level never allows continuous beds; Professional never allows cartoon comic stings.
        self.assertNotIn("underscore_bed", sfx_policy.SFX_PROFILE_SPECS["kids"]["allowed_roles"]["low"])
        self.assertIn("underscore_bed", sfx_policy.SFX_PROFILE_SPECS["kids"]["allowed_roles"]["rich"])
        self.assertIn("story_foley", sfx_policy.SFX_PROFILE_SPECS["kids"]["allowed_roles"]["rich"])
        self.assertNotIn("comic_sting", sfx_policy.SFX_PROFILE_SPECS["professional"]["allowed_roles"]["rich"])
        self.assertIn("comic_sting", sfx_policy.SFX_PROFILE_SPECS["comedy"]["allowed_roles"]["balanced"])

        # 3) build_sfx_prompt injects resolved profile, level guidance, overlap bursts, and beat hints.
        proj = schema.new_project_payload("Funny Roast Night")
        proj["topic_or_draft"] = "Comedy banter and absurd jokes about over-engineered gadgets."
        proj["scenes"] = [
            schema.normalize_scene({
                "scene_id": "sc_01",
                "title": "The Wi-Fi Toaster Pitch",
                "display_script": [
                    {"speaker": "host_a", "cue": "Deadpan absurd pitch", "text": "Our smart toaster charges a monthly cloud subscription."},
                    {"speaker": "host_b", "cue": "Laugh + roast", "text": "Haha, wait you pay ten dollars a month to burn bread?"},
                ],
                "words": [
                    {"id": "w_0", "speaker": "host_a", "word": "Smart", "start_ms": 100, "end_ms": 380},
                    {"id": "w_1", "speaker": "host_a", "word": "toaster", "start_ms": 400, "end_ms": 750},
                    {"id": "w_2", "speaker": "host_b", "word": "Haha", "start_ms": 500, "end_ms": 820},
                    {"id": "w_3", "speaker": "host_b", "word": "seriously?", "start_ms": 1400, "end_ms": 1800},
                ],
            }, 0)
        ]
        prompt_rich = planner.build_sfx_prompt(proj, level="rich")
        self.assertIn("COMEDY / FUNNY BANTER", prompt_rich)
        self.assertIn("RICH / IMMERSIVE DENSITY", prompt_rich)
        self.assertIn("comic_sting", prompt_rich)
        self.assertIn("[OVERLAP]", prompt_rich)
        self.assertIn("[GAP 580ms]", prompt_rich)
        self.assertIn("Beats: Deadpan absurd pitch | Laugh + roast", prompt_rich)

    def test_stereo_sfx_role_layered_ducking_bed_looping_onset_trim_and_motif_reuse(self) -> None:
        from h3_app.audio.sfx import SoundEffectTake

        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        pdir = store.project_dir(proj["project_id"])
        proj["scenes"] = proj["scenes"][:2]

        sr = 24000
        dur_s = 3.0
        n = int(dur_s * sr)
        t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)

        # Active dialogue across entire scene 0 to verify role-layered ducking (bed ducks deeper than comic_sting).
        speech = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
        for sc in proj["scenes"]:
            sc["duration_samples"] = n
            pcm.write_wav(speech, sr, pdir / sc["stems"]["host_a_wav"])
            pcm.write_wav(np.zeros(n, dtype=np.float32), sr, pdir / sc["stems"]["host_b_wav"])
            sc["words"] = [{"id": "w_0", "speaker": "host_a", "word": "Hello", "start_ms": 200, "end_ms": 500}]

        # 1) Stereo pan + onset-trimming on comic_sting (0.35 s leading silence should be trimmed so hit lands near 200 ms).
        sting_raw = np.concatenate([
            np.zeros(int(0.35 * sr), dtype=np.float32),
            (0.45 * np.sin(2.0 * np.pi * 880.0 * np.linspace(0.0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32))),
        ])
        sting_path = pdir / "scenes/sc_01/sfx_01.wav"
        pcm.write_wav(sting_raw, sr, sting_path)

        proj["scenes"][0]["sfx_cues"] = [{
            "cue_id": "sfx_01",
            "role": "comic_sting",
            "anchor_word_id": "w_0",
            "offset_ms": 0,
            "prompt": "Snappy comic rimshot",
            "duration_s": 0.6,
            "gain_db": -10.0,
            "pan": 0.85,  # strong right pan
            "loop": False,
            "muted": False,
            "file": "scenes/sc_01/sfx_01.wav",
        }]
        sfx_wav = post.composite_scene_sfx(proj, pdir, 0)
        stereo, rate = pcm.decode_wav(sfx_wav.read_bytes(), keep_channels=True)
        self.assertEqual(rate, sr)
        self.assertEqual(stereo.ndim, 2)
        self.assertEqual(stereo.shape[1], 2)
        # Because leading 350ms silence was onset-trimmed, energy should appear right around 220–450ms!
        window = stereo[int(0.22 * sr) : int(0.45 * sr)]
        left_rms = speakers.rms(window[:, 0])
        right_rms = speakers.rms(window[:, 1])
        self.assertGreater(right_rms, 0.01)
        self.assertGreater(right_rms, left_rms * 2.5)

        # 2) Seamless looping on underscore_bed: 0.8s clip looped across 2.8s duration produces audio throughout.
        bed_short = (0.3 * np.sin(2.0 * np.pi * 320.0 * np.linspace(0.0, 0.8, int(0.8 * sr), endpoint=False, dtype=np.float32)))
        pcm.write_wav(bed_short, sr, pdir / "scenes/_motifs/bed_main.wav")
        proj["scenes"][0]["sfx_cues"] = [{
            "cue_id": "sfx_bed",
            "role": "underscore_bed",
            "motif_id": "bed_main",
            "anchor_word_id": "w_0",
            "offset_ms": -200,
            "prompt": "Warm steady lo-fi bed",
            "duration_s": 2.8,
            "gain_db": -16.0,
            "pan": 0.0,
            "loop": True,
            "muted": False,
            "file": "scenes/_motifs/bed_main.wav",
        }]
        bed_wav = post.composite_scene_sfx(proj, pdir, 0)
        bed_stereo, _ = pcm.decode_wav(bed_wav.read_bytes(), keep_channels=True)
        # Looped past 0.8 s -> still clearly audible around 1.8–2.4 s!
        self.assertGreater(speakers.rms(bed_stereo[int(1.8 * sr) : int(2.4 * sr), 0]), 0.002)

        # 3) Shared episode motif renders ONCE across multiple chapters via rendered_motifs cache.
        for sc in proj["scenes"]:
            sc["sfx_cues"] = [{
                "cue_id": "sfx_bridge",
                "role": "chapter_transition",
                "motif_id": "chapter_bridge",
                "anchor_word_id": "w_0",
                "offset_ms": 0,
                "prompt": "Warm marimba bridge",
                "duration_s": 1.8,
                "gain_db": -11.0,
                "pan": 0.0,
                "loop": False,
                "muted": False,
                "file": "scenes/_motifs/chapter_bridge.wav",
            }]
        src_clip = self.root / "bridge_gen.wav"
        src_clip.write_bytes(_tone_wav_bytes(2.0, freq=440.0))
        gen_calls = {"n": 0}

        def fake_gen(_prompt, dur, **_kw):
            gen_calls["n"] += 1
            return [SoundEffectTake(src_clip, "bridge", int(dur))]

        shared_motifs: set[str] = set()
        with mock.patch("h3_app.podcast.haru_serving.evict_haru_server"), \
                mock.patch("h3_app.audio.sfx.generate_sfx_takes", side_effect=fake_gen):
            post.render_scene_sfx_cues(proj, pdir, 0, self.runtime, rendered_motifs=shared_motifs, free_gpu=lambda: None)
            post.render_scene_sfx_cues(proj, pdir, 1, self.runtime, rendered_motifs=shared_motifs, free_gpu=lambda: None)

        self.assertEqual(gen_calls["n"], 1, "Shared chapter_bridge motif should synthesize once across chapters")
        self.assertTrue((pdir / "scenes/_motifs/chapter_bridge.wav").is_file())

        # 4) Step 5 mixdown preserves stereo Track 3 WAV.
        mix_info = post.build_episode_stems_and_master(proj, pdir)
        t3_samples, _ = pcm.decode_wav(Path(mix_info["track_3_sfx"]).read_bytes(), keep_channels=True)
        self.assertEqual(t3_samples.ndim, 2)
        self.assertEqual(t3_samples.shape[1], 2)

    def test_adaptive_sfx_api_routes_and_gate4_level_thresholds(self) -> None:
        boot = self.client.get("/podcast/api/boot").json()
        self.assertGreaterEqual(len(boot.get("sfx_profiles") or []), 6)
        self.assertEqual([x["id"] for x in boot["sfx_levels"]], ["auto", "low", "balanced", "rich"])
        self.assertGreaterEqual(len(boot.get("sfx_roles") or []), 10)
        self.assertGreaterEqual(len(boot.get("sfx_presets") or []), 15)

        created = self.client.post("/podcast/api/projects", json={"title": "Kids Dinosaur Adventure"}).json()
        pid = created["project"]["project_id"]
        # Update topic to kids storytime & add 2 scenes -> auto-detect resolves to kids + rich!
        patched = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={
                "topic_or_draft": "A magical bedtime storytime podcast for kids about a friendly dinosaur.",
                "scenes": [
                    {"scene_id": "sc_01", "order": 0, "title": "The Magic Forest", "display_script": [{"speaker": "host_a", "text": "Once upon a time!"}]},
                    {"scene_id": "sc_02", "order": 1, "title": "Goodnight Dino", "display_script": [{"speaker": "host_b", "text": "Sweet dreams!"}]},
                ],
            },
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        pdata = patched.json()
        self.assertEqual(pdata["sfx_resolved"]["profile"], "kids")
        self.assertEqual(pdata["sfx_resolved"]["level"], "rich")

        # Manual override to Low level updates cue budget immediately via PATCH sfx_bus.
        low_patch = self.client.patch(
            f"/podcast/api/project?id={pid}",
            json={"sfx_bus": {"profile": "kids", "level": "low"}},
        ).json()
        self.assertEqual(low_patch["sfx_resolved"]["level"], "low")
        self.assertLess(low_patch["sfx_resolved"]["cue_budget"]["max"], pdata["sfx_resolved"]["cue_budget"]["max"])

        # Propose route persists sound_identity and respects level-calibrated Gate 4 thresholds:
        # a cue scoring 0.42 is kept at Rich (min_fit=0.36) but pruned at Low (min_fit=0.55).
        reply_json = json.dumps({
            "sound_identity": {"profile": "kids", "level": "rich", "mood": "Playful magical wonder", "palette": "Glockenspiel and ukulele"},
            "sfx_cues": [{
                "scene_id": "sc_01",
                "cue_id": "sfx_01",
                "role": "story_foley",
                "anchor_word_id": "",
                "offset_ms": 0,
                "prompt": "Gentle magical forest sparkle chime, clean dry studio mix, no speech, no vocals",
                "duration_s": 2.0,
                "gain_db": -12.0,
            }],
        })

        def fake_decide(_q, _b, **_kw):
            return {"fit_sc_01_sfx_01": {"type": "noul", "noul": 0.42}}

        with mock.patch.dict(os.environ, {"H3_DECISION": "1", "GEMINI_API_KEY": "test-key"}), \
                mock.patch("h3_app.podcast.planner._request_plan", return_value=(reply_json, "ok")), \
                mock.patch("h3_app.llm.decisions.decide", side_effect=fake_decide):
            res_rich = self.client.post(f"/podcast/api/project/sfx/propose?id={pid}", json={"profile": "kids", "level": "rich"})
            res_low = self.client.post(f"/podcast/api/project/sfx/propose?id={pid}", json={"profile": "kids", "level": "low"})

        self.assertEqual(res_rich.status_code, 200, res_rich.text)
        self.assertEqual(res_low.status_code, 200, res_low.text)
        self.assertEqual(res_rich.json()["decision"]["kept"], 1)
        self.assertEqual(res_rich.json()["project"]["sfx_identity"]["mood"], "Playful magical wonder")
        self.assertEqual(res_low.json()["decision"]["kept"], 0)
        self.assertEqual(res_low.json()["decision"]["dropped"], 1)

    def test_smart_direction_fixes_personas_languages_qc_and_live_pivots(self) -> None:
        import base64

        # 1) Language auto-detection handles es/fr/de/pt accurately while preserving English with loanwords.
        self.assertEqual(speakers.detect_language_code("¿Por qué los modelos de audio en tiempo real son más rápidos para todo el capítulo?"), "es")
        self.assertEqual(speakers.detect_language_code("Bonjour, dans ce chapitre nous expliquons pourquoi cette approche est très efficace avec vous."), "fr")
        self.assertEqual(speakers.detect_language_code("In diesem Kapitel sprechen wir über die Geschwindigkeit und warum das Modell nicht langsam ist."), "de")
        self.assertEqual(speakers.detect_language_code("Olá, neste capítulo você vai descobrir por que isso não é tão complicado para quem produz."), "pt")
        self.assertEqual(speakers.detect_language_code("Let us grab coffee at the café and unpack why sparse audio models run fast."), "en")

        # 2) Auto-generated upload placeholder transcript (with duration) must not trigger false EN mismatch on ZH projects.
        self.assertEqual(speakers._preset_language_code("Reference voice sample for Lin (12.4s, 24 kHz mono)."), "")
        self.assertEqual(speakers._preset_language_code("Reference voice sample for Lin (24 kHz mono)."), "")

        # 3) Cross-script persona is preserved in [Your Persona] (not silently wiped to generic fallback)
        #    and dynamic [Relationship] overrides boilerplate podcast co-hosts.
        card = speakers.compile_render_card(
            {"name": "林远", "gender": "男", "speaking_style": "Skeptical founder who challenges hype with dry wit."},
            partner_name="苏晚",
            situation="讨论最新技术。",
            is_first_speaker=True,
            language="zh",
            relationship="创业者向冷静的投资人路演。",
        )
        self.assertIn("Skeptical founder who challenges hype with dry wit.", card["instructions"])
        self.assertIn("创业者向冷静的投资人路演。", card["instructions"])
        self.assertNotIn("默契的播客搭档", card["instructions"])

        # 4) Batch local QC detects Host A repetition loop even when Host B has >= 10 clean sentences.
        tx_a_loop = "We should check latency numbers. We should check latency numbers. We should check latency numbers."
        tx_b_clean = " ".join(f"Host B adds completely distinct concrete engineering insight number {i}." for i in range(12))
        self.assertIsNotNone(podcast_decision._detect_chapter_repetition_loop(tx_a_loop, tx_b_clean))

        # 5) Retry plan loosens guidance when dead_air/repetition_loop co-occurs with low_beats,
        #    and tightens guidance when only low_beats occurred.
        _, g_stall = podcast_decision.build_retry_plan(
            {"defect_keys": ["dead_air", "low_beats"], "scores": {"beats": 20}},
            base_guidance=1.7,
        )
        self.assertLess(g_stall, 1.7)
        _, g_drift = podcast_decision.build_retry_plan(
            {"defect_keys": ["low_beats"], "scores": {"beats": 35}},
            base_guidance=1.7,
        )
        self.assertGreater(g_drift, 1.7)

        # 6) Japanese Live Studio pivot emits zero leaked English directive strings, and an unrelated
        #    subsequent pivot (persona tweak) does NOT replay unchanged old beats or stale twists.
        created = self.client.post("/podcast/api/projects", json={"example": "ja"}).json()
        pid = created["project"]["project_id"]
        wav_bytes = _tone_wav_bytes(4.0, rate=24000)
        for role, name in (("host_a", "健太"), ("host_b", "美咲")):
            up = self.client.post(
                "/podcast/api/project/speakers/upload",
                data={"id": pid, "role": role, "name": name, "group": "Podcast", "description": "A male voice: warm baritone." if role == "host_a" else "A female voice: bright mezzo."},
                files={"file": (f"{role}.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(up.status_code, 200, up.text)
        # Uploading a voice clip with description must NOT clobber existing Japanese speaking_style persona.
        proj = self.client.get(f"/podcast/api/project?id={pid}").json()["project"]
        self.assertIn("健太", proj["speakers"]["host_a"]["speaking_style"])
        # Re-planning script when presets are already bound preserves bound gender/voice_description!
        replan_reply = json.dumps({
            "title": "New Episode",
            "relationship": "健太と美咲の軽快な掛け合い。",
            "speakers": {
                "host_a": {"name": "WrongName", "gender": "Female soprano", "voice_description": "A female voice: high pitch.", "speaking_style": "新しい健太のキャラ設定。"},
                "host_b": {"name": "WrongNameB", "gender": "Male bass", "voice_description": "A male voice: deep bass.", "speaking_style": "新しい美咲のキャラ設定。"},
            },
            "scenes": [{
                "scene_id": "sc_01",
                "title": "第一章",
                "target_duration_s": 60,
                "first_speaker": "host_a",
                "display_script": [
                    {"speaker": "host_a", "cue": "導入", "text": "今日は新しいテーマです。"},
                    {"speaker": "host_b", "cue": "締め", "text": "しっかりまとめました。"},
                ],
                "haru_cues": {"background": "共有の背景情報。", "situation_a": "健太の視点。", "situation_b": "美咲の視点。"},
            }],
        })
        parsed_res = self.client.post(f"/podcast/api/project/script/parse?id={pid}", json={"reply": replan_reply})
        self.assertEqual(parsed_res.status_code, 200, parsed_res.text)
        updated_proj = parsed_res.json()["project"]
        self.assertEqual(updated_proj["speakers"]["host_a"]["name"], "健太")
        self.assertEqual(updated_proj["speakers"]["host_a"]["gender"], "落ち着いた男声バリトン")
        self.assertEqual(updated_proj["speakers"]["host_a"]["speaking_style"], "新しい健太のキャラ設定。")
        self.assertEqual(updated_proj["relationship"], "健太と美咲の軽快な掛け合い。")

        # Test JA live pivot localization + non-replaying stale beats/twists + frame-0 transcript ingestion.
        ts = np.arange(schema.FRAME_SAMPLES, dtype=np.float32) / 24000.0
        voiced_b64 = base64.b64encode(((0.20 * np.sin(2.0 * np.pi * 330.0 * ts)) * 32767.0).astype("<i2").tobytes()).decode("ascii")
        silent_b64 = base64.b64encode(bytes(schema.FRAME_SAMPLES * 2)).decode("ascii")
        ja_sessions: list[dict] = []

        class _JaPivotWS:
            def __init__(self, idx: int) -> None:
                self.is_a = (idx % 2 == 0)
                self.pair_idx = idx // 2
                self.step = 0
                self.q: list[dict] = []

            def send(self, raw: str) -> None:
                msg = json.loads(raw)
                if msg.get("type") == "session.update":
                    ja_sessions.append(msg["session"])
                    self.q.append({"type": "session.created"})
                elif msg.get("type") == "input_audio_buffer.append":
                    self.step += 1
                    if self.is_a and self.step == 1:
                        self.q.append({"type": "response.output_audio_transcript.delta", "delta": f"ターン{self.pair_idx}の冒頭発言です。"})
                        self.q.append({"type": "response.output_audio.delta", "delta": voiced_b64})
                    else:
                        self.q.append({"type": "response.output_audio.delta", "delta": silent_b64})

            def recv(self) -> str:
                return json.dumps(self.q.pop(0))

            def close(self) -> None:
                pass

        c_ja = {"n": 0}
        events_ja: list[dict] = []
        initial_beats = [
            {"speaker": "host_a", "cue": "導入", "text": "最初のおにぎりビート。"},
            {"speaker": "host_b", "cue": "返答", "text": "二番目のビート。"},
        ]
        runner_ja = live.LiveSimulatorRunner(
            updated_proj,
            self.runtime,
            live.LiveDirection(
                topic="コンビニおにぎり",
                background="約二十度の専用温度管理。",
                relationship="仲の良い日本語ホスト。",
                persona_a="食いしん坊の健太。",
                persona_b="食文化ライターの美咲。",
                twist="新商品が発売された",
                language="ja",
                first_speaker="host_a",
                beats=initial_beats,
            ),
            on_event=events_ja.append,
            audio_mode="pcm16",
            anti_loop=False,
        )
        orig_ev = runner_ja.on_event
        sent_p = {"done": False}

        def _hook_ja(ev: dict) -> None:
            orig_ev(ev)
            if ev.get("type") == "frame" and ev.get("tick") == 1 and not sent_p["done"]:
                sent_p["done"] = True
                # Send an unrelated persona tweak carrying the SAME old beats and old twist (like the UI form):
                # must NOT replay Beat 1 or re-trigger the stale twist!
                runner_ja.request_pivot(
                    {
                        "topic": "コンビニおにぎり",
                        "background": "約二十度の専用温度管理。",
                        "persona_a": "さらに熱く語る健太。",
                        "persona_b": "食文化ライターの美咲。",
                        "twist": "新商品が発売された",
                        "language": "ja",
                        "beats": initial_beats,
                        "beats_updated": False,
                    },
                    immediate=True,
                )

        runner_ja.on_event = _hook_ja
        with mock.patch("h3_app.podcast.haru_serving._open_duplex_ws", side_effect=lambda *_a, **_k: _JaPivotWS(c_ja.__setitem__("n", c_ja["n"] + 1) or c_ja["n"] - 1)):
            runner_ja.run(pace_realtime=False, max_ticks=5)

        self.assertGreaterEqual(len(ja_sessions), 4)
        ja_pivot_a = ja_sessions[2]["instructions"]
        ja_pivot_b = ja_sessions[3]["instructions"]
        for inst in (ja_pivot_a, ja_pivot_b):
            self.assertNotIn("Ongoing topic:", inst)
            self.assertNotIn("Background:", inst)
            self.assertNotIn("Next line:", inst)
            self.assertNotIn("Next turn:", inst)
            self.assertNotIn("最初のおにぎりビート", inst)
            self.assertNotIn("新商品が発売された", inst)
        self.assertIn("進行中のテーマ：", ja_pivot_a)
        self.assertIn("さらに熱く語る健太。", ja_pivot_a)
        # Frame-0 transcript from swapped pair (pair_idx=1) must be captured in conversation_memory.
        runner_ja._flush_utterances()
        joined_mem = " ".join(txt for _, txt in runner_ja.conversation_memory)
        self.assertIn("ターン1の冒頭発言です。", joined_mem)

    def test_timeline_audio_signatures_stay_isolated_per_scene(self) -> None:
        proj = schema.example_project_payload(project_id="sig_iso")
        pdir = self.root / "sig_iso"
        sc1, sc2 = proj["scenes"][0], proj["scenes"][1]
        sc1["sfx_cues"] = [
            {
                "cue_id": "sfx_01",
                "prompt": "soft chime",
                "file": "scenes/sc_01/cues/sfx_01.wav",
                "anchor_word_id": "",
                "offset_ms": 0,
                "duration_s": 1.0,
                "gain_db": -6.0,
            }
        ]
        wav = np.zeros(2400, dtype=np.float32)
        pcm.write_wav(wav, schema.SAMPLE_RATE_NATIVE, pdir / sc1["stems"]["host_a_wav"])
        pcm.write_wav(wav, schema.SAMPLE_RATE_NATIVE, pdir / sc1["stems"]["host_b_wav"])
        pcm.write_wav(wav, schema.SAMPLE_RATE_NATIVE, pdir / sc1["stems"]["sfx_wav"])
        pcm.write_wav(wav, schema.SAMPLE_RATE_NATIVE, pdir / sc1["sfx_cues"][0]["file"])

        tl1 = schema.compute_timeline(proj, pdir)
        r1_before = tl1["scenes"][0]
        r2_before = tl1["scenes"][1]
        self.assertTrue(r1_before["rendered_stems"])
        self.assertTrue(r1_before["stems_sig"])
        self.assertTrue(r1_before["sfx_sig"])
        self.assertTrue(tl1["sfx_cues"][0]["file_sig"])
        self.assertFalse(r2_before["rendered_stems"])
        self.assertEqual(r2_before["stems_sig"], "")

        # Generating Chapter 2 stems must populate sc_02's signature without changing sc_01's.
        wav2 = np.zeros(4800, dtype=np.float32)
        pcm.write_wav(wav2, schema.SAMPLE_RATE_NATIVE, pdir / sc2["stems"]["host_a_wav"])
        pcm.write_wav(wav2, schema.SAMPLE_RATE_NATIVE, pdir / sc2["stems"]["host_b_wav"])
        tl2 = schema.compute_timeline(proj, pdir)
        self.assertEqual(tl2["scenes"][0]["stems_sig"], r1_before["stems_sig"])
        self.assertEqual(tl2["scenes"][0]["sfx_sig"], r1_before["sfx_sig"])
        self.assertTrue(tl2["scenes"][1]["rendered_stems"])
        self.assertTrue(tl2["scenes"][1]["stems_sig"])
        self.assertNotEqual(tl2["scenes"][1]["stems_sig"], r1_before["stems_sig"])

    def test_save_live_take_to_existing_scene_archives_prior_take(self) -> None:
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.save(schema.example_project_payload(project_id="live_take_scene"))
        pdir = store.project_dir("live_take_scene")
        sc2 = proj["scenes"][1]
        self.assertEqual(sc2["scene_id"], "sc_02")

        # Seed an existing rendered take on sc_02 so saving a Live take archives it first.
        old_a = np.full(schema.FRAME_SAMPLES, 0.1, dtype=np.float32)
        old_b = np.full(schema.FRAME_SAMPLES, -0.1, dtype=np.float32)
        pcm.write_wav(old_a, schema.SAMPLE_RATE_NATIVE, pdir / sc2["stems"]["host_a_wav"])
        pcm.write_wav(old_b, schema.SAMPLE_RATE_NATIVE, pdir / sc2["stems"]["host_b_wav"])

        def _seed_old(p: dict) -> None:
            t = p["scenes"][1]
            t["duration_samples"] = len(old_a)
            t["words"] = [{"id": "w1", "speaker": "host_a", "word": "old", "start_ms": 0, "end_ms": 200}]
            t["aligned_stems_sig"] = "stale_sig"
            t["last_refine"] = {"applied_at": "previous"}
            t["decision"] = {"status": "done", "score": 60, "pass": False}
            t["needs_retake"] = True

        store.edit("live_take_scene", _seed_old)

        record = live.LiveTakeRecord(
            project_id="live_take_scene",
            title=sc2["title"],
            direction=live.LiveDirection(
                topic=sc2["title"],
                background="Live tested angle",
                guidance_scale=1.65,
            ),
            frames_a=[np.full(schema.FRAME_SAMPLES, 0.25, dtype=np.float32) for _ in range(8)],
            frames_b=[np.full(schema.FRAME_SAMPLES, -0.25, dtype=np.float32) for _ in range(8)],
            transcript_log=[{"text_a": "Live host A line.", "text_b": "Live host B reply."}],
        )
        saved = live.save_live_take_to_project(
            store,
            "live_take_scene",
            record,
            target_scene_id="sc_02",
        )
        self.assertEqual(saved["scene_id"], "sc_02")
        self.assertEqual(saved["mode"], "take")
        self.assertTrue(saved["archived_take_id"])

        updated = store.load("live_take_scene")
        # Must NOT append a duplicate chapter when saving to an existing scene.
        self.assertEqual(len(updated["scenes"]), len(proj["scenes"]))
        sc2_after = updated["scenes"][1]
        self.assertNotIn("last_refine", sc2_after)
        self.assertEqual(len(sc2_after["take_history"]), 1)
        self.assertEqual(sc2_after["take_history"][0]["take_id"], saved["archived_take_id"])
        self.assertEqual(sc2_after["take_history"][0]["duration_samples"], len(old_a))
        self.assertGreater(sc2_after["duration_samples"], len(old_a))
        self.assertEqual(sc2_after["guidance_scale"], 1.65)
        self.assertFalse(sc2_after["needs_retake"])
        self.assertEqual(sc2_after["words"], [])
        self.assertEqual(sc2_after["aligned_stems_sig"], "")
        self.assertNotIn("decision", sc2_after)
        self.assertIn("Live host A line.", sc2_after["render_transcript"]["host_a"])
        self.assertTrue((pdir / sc2_after["take_history"][0]["host_a_wav"]).is_file())

    def test_haru_guidance_optimizations_asymmetric_eop_sweep_wrapup_and_tail(self) -> None:
        # 1) Asymmetric beat masking: own beats show full text, non-final partner beats with cues hide spoiler text,
        #    empty partner cues fall back cleanly, and final beat keeps closing context for both hosts.
        proj = schema.example_project_payload(language="en")
        card_a0, card_b0, _ = speakers.compile_scene_cards(proj, 0)
        # Host A owns beat 1 (full text visible), Host B owns beat 2 (only cue visible on Host A's card, and
        # haru_cues.background does NOT spoil Maya's 8-of-256 MoE reveal!).
        self.assertIn("122B voice model must lag", card_a0["instructions"])
        self.assertIn("2. [Maya · Chuckle + 10B active MoE reveal]", card_a0["instructions"])
        self.assertNotIn("8 of 256 MoE experts", card_a0["instructions"])
        # Conversely Host B sees full text of beat 2, but only cue of beat 1.
        self.assertIn("8 of 256 MoE experts", card_b0["instructions"])
        self.assertIn("1. [Alex · Warm show intro + playful skepticism]", card_b0["instructions"])
        self.assertNotIn("122B voice model must lag", card_b0["instructions"])
        # Final beat keeps full closing text on both cards so both hosts recognize the bridge/landing.
        self.assertIn("(FINAL BEAT)", card_a0["instructions"])
        self.assertIn("96 GB Blackwell GPU", card_a0["instructions"])
        self.assertIn("96 GB Blackwell GPU", card_b0["instructions"])
        # All 5 built-in Live Studio scenarios ship with starter beats and a ready-to-fire twist,
        # and neither built-in episode personas nor live personas contain quoted sample dialogue.
        quote_re = r"""["“”『』「」]|(?:^|\s)'[^']+'"""
        for lang_code in ("en", "zh", "ja"):
            ex_proj = schema.example_project_payload(language=lang_code)
            for role in ("host_a", "host_b"):
                style = ex_proj["speakers"][role]["speaking_style"]
                self.assertNotRegex(style, quote_re, f"Quoted dialogue in {lang_code}/{role} persona: {style}")
        for scn in live.DEFAULT_LIVE_SCENARIOS:
            self.assertGreaterEqual(len(scn.get("beats") or []), 3, f"Missing starter beats in {scn['scenario_id']}")
            self.assertTrue(str(scn.get("twist") or "").strip(), f"Missing default twist in {scn['scenario_id']}")
            for pfield in ("persona_a", "persona_b"):
                self.assertNotRegex(scn[pfield], quote_re, f"Quoted dialogue in {scn['scenario_id']}/{pfield}: {scn[pfield]}")
        self.assertIn("NEVER include quoted spoken dialogue", planner.SCRIPT_SYSTEM_PROMPT)
        self.assertIn("NEVER include quoted spoken dialogue", planner.LIVE_SCENARIO_SYSTEM_PROMPT)

        # Partner beat without cue falls back to full text so legacy/manual beats never lose context.
        no_cue_lines = speakers._format_ordered_beats(
            [
                {"speaker": "host_a", "cue": "", "text": "Plain beat A without cue."},
                {"speaker": "host_b", "cue": "", "text": "Plain beat B without cue."},
            ],
            self_role="host_a",
            self_tag="YOU",
            partner_name="Maya",
            final_beat_tag="",
        )
        self.assertIn("Plain beat B without cue.", no_cue_lines[1])

        # Live Studio _format_live_beats also masks partner text when cue is present.
        live_block_a = live._format_live_beats(
            [
                {"speaker": "host_a", "cue": "Open bold claim", "text": "AI writes 90% of boilerplate."},
                {"speaker": "host_b", "cue": "Push back with outage story", "text": "Secret 3 AM pager story."},
            ],
            self_role="host_a",
            lang="en",
            partner_name="Maya",
        )
        self.assertIn("AI writes 90% of boilerplate.", live_block_a)
        self.assertIn("2. [Maya · Push back with outage story]", live_block_a)
        self.assertNotIn("Secret 3 AM pager story.", live_block_a)

        # 2) Explicit backchannel_level schema persistence & card compilation override.
        proj["speakers"]["host_a"]["backchannel_level"] = "high"
        proj["speakers"]["host_b"]["backchannel_level"] = "low"
        norm_proj = schema.normalize_project(proj)
        self.assertEqual(norm_proj["speakers"]["host_a"]["backchannel_level"], "high")
        self.assertEqual(norm_proj["speakers"]["host_b"]["backchannel_level"], "low")
        bc_a, bc_b, _ = speakers.compile_scene_cards(norm_proj, 0)
        self.assertIn("[Your Backchannels]\nfrequent", bc_a["instructions"])
        self.assertIn("[Your Backchannels]\nsparse", bc_b["instructions"])

        # 3) Defect-aware build_retry_controls handles monologue_imbalance, repetition_loop, dead_air, language_drift.
        ctrl_mono = podcast_decision.build_retry_controls(
            {"defect_keys": ["monologue_imbalance"], "local_metrics": {"voiced_a_s": 2.0, "voiced_b_s": 38.0}},
            base_guidance=1.7,
        )
        self.assertGreater(ctrl_mono["eop_bias_a"], 0.1)
        self.assertLess(ctrl_mono["eop_bias_b"], 0.0)
        self.assertEqual(ctrl_mono["backchannel_level_a"], "high")
        self.assertEqual(ctrl_mono["backchannel_level_b"], "")

        ctrl_loop = podcast_decision.build_retry_controls({"defect_keys": ["repetition_loop"]}, base_guidance=1.7)
        self.assertLess(ctrl_loop["guidance_scale"], 1.7)
        self.assertGreater(ctrl_loop["temperature_delta"], 0.0)

        ctrl_dead = podcast_decision.build_retry_controls({"defect_keys": ["dead_air"]}, base_guidance=1.7)
        self.assertGreater(ctrl_dead["eop_bias_a"], 0.1)
        self.assertEqual(ctrl_dead["eop_bias_a"], ctrl_dead["eop_bias_b"])

        ctrl_lang = podcast_decision.build_retry_controls({"defect_keys": ["language_drift"]}, base_guidance=1.7)
        self.assertFalse(ctrl_lang["chain_prev_scene"])
        self.assertGreater(ctrl_lang["guidance_scale"], 1.7)

        # 4) Multi-take Pareto sweep produces distinct profiles across takes 1..4.
        profs = [haru_serving._take_sampling_profile(k, 4, 1.7) for k in range(1, 5)]
        self.assertGreater(profs[1]["guidance_scale"], profs[0]["guidance_scale"])
        self.assertLess(profs[2]["guidance_scale"], profs[0]["guidance_scale"])
        self.assertGreater(profs[2]["temperature_delta"], profs[1]["temperature_delta"])

        # 5) Live Scenario parser parses optional starter beats.
        scn_parsed = planner.parse_live_scenario_reply(json.dumps({
            "name": "Beat Scenario",
            "language": "en",
            "relationship": "Rival engineers.",
            "topic": "Tabs vs Spaces",
            "background": "Decades-old holy war.",
            "persona_a": "Tabs zealot.",
            "persona_b": "Spaces purist.",
            "beats": [
                {"speaker": "host_b", "cue": "Open challenge", "text": "Spaces align everywhere."},
                {"speaker": "host_a", "cue": "Accessibility counter", "text": "Tabs let readers pick width."},
            ],
        }))
        self.assertEqual(len(scn_parsed["beats"]), 2)
        self.assertEqual(scn_parsed["first_speaker"], "host_b")

        # 6) Steady-window prev-tail selector picks clean steady speech over a quiet/choppy trailing fade.
        sr = schema.SAMPLE_RATE_NATIVE
        preset_path = self.root / "steady_preset.wav"
        preset_path.write_bytes(_tone_wav_bytes(5.0, rate=sr, freq=210.0))
        t_steady = np.linspace(0.0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
        steady_seg = (0.28 * np.sin(2.0 * np.pi * 240.0 * t_steady)).astype(np.float32)
        # Final 4.5s: choppy alternating silence & faint murmur (much worse than the steady 6s region).
        choppy_seg = np.zeros(int(4.5 * sr), dtype=np.float32)
        choppy_seg[: int(0.4 * sr)] = 0.03
        choppy_seg[-int(0.4 * sr) :] = 0.03
        prev_mix = np.concatenate([steady_seg, choppy_seg])
        picked_tail = speakers._select_steadiest_tail(prev_mix, int(3.5 * sr), rate=sr)
        self.assertGreater(speakers.rms(picked_tail), 0.12)

        # 7) Hard-cap pause rewind + 15s wrap-up rescue clears hit_hard_cap instead of cutting off mid-sentence,
        #    and render_dual_stem_scene skips chaining when prev scene has needs_retake=True.
        store = schema.PodcastStore.for_runtime(self.runtime)
        p_wrap = store.create(example=True)
        pdir = store.project_dir(p_wrap["project_id"])
        p_a, _ = speakers.save_uploaded_preset("AlexWrap", preset_path, self.runtime)
        p_b, _ = speakers.save_uploaded_preset("MayaWrap", preset_path, self.runtime)
        p_wrap["speakers"]["host_a"]["preset_id"] = p_a.key
        p_wrap["speakers"]["host_b"]["preset_id"] = p_b.key
        # Mark sc_01 as needs_retake=True with a dummy WAV on disk so sc_02 must skip chaining it.
        p_wrap["scenes"][0]["needs_retake"] = True
        pcm.write_wav(np.full(sr * 4, 0.2, dtype=np.float32), sr, pdir / p_wrap["scenes"][0]["stems"]["host_a_wav"])
        pcm.write_wav(np.full(sr * 4, 0.2, dtype=np.float32), sr, pdir / p_wrap["scenes"][0]["stems"]["host_b_wav"])

        stream_calls: list[dict] = []

        def fake_wrap_stream(_cfg, *, target_duration_s=60.0, transcript_out=None, meta_out=None, **_kw):
            stream_calls.append({"target_duration_s": target_duration_s})
            if len(stream_calls) == 1:
                # 60 frames (~8s): voiced with a clean 2-frame mutual pause at frames 38..39, then speech at cap.
                a_frames = [np.full(schema.FRAME_SAMPLES, 0.18, dtype=np.float32) for _ in range(60)]
                b_frames = [np.full(schema.FRAME_SAMPLES, 0.16, dtype=np.float32) for _ in range(60)]
                for z in (38, 39):
                    a_frames[z] = np.zeros(schema.FRAME_SAMPLES, dtype=np.float32)
                    b_frames[z] = np.zeros(schema.FRAME_SAMPLES, dtype=np.float32)
                if transcript_out is not None:
                    transcript_out["host_a"] = "Mid-chapter banter line"
                    transcript_out["host_b"] = "Co-host reaction"
                if meta_out is not None:
                    meta_out.update({
                        "hit_hard_cap": True,
                        "dead_air_stall": False,
                        "a_spoke_frames": 25,
                        "b_spoke_frames": 25,
                        "stop_reason": "hard_cap",
                        "last_speaker": "host_a",
                    })
                return np.concatenate(a_frames), np.concatenate(b_frames)
            # Second call is the 15s wrap-up rescue leg ending cleanly on natural_pause!
            if transcript_out is not None:
                transcript_out["host_a"] = ""
                transcript_out["host_b"] = "Clean chapter takeaway wrap-up."
            if meta_out is not None:
                meta_out.update({
                    "hit_hard_cap": False,
                    "dead_air_stall": False,
                    "a_spoke_frames": 6,
                    "b_spoke_frames": 10,
                    "stop_reason": "natural_pause",
                    "last_speaker": "host_b",
                })
            return (
                np.full(16 * schema.FRAME_SAMPLES, 0.15, dtype=np.float32),
                np.full(16 * schema.FRAME_SAMPLES, 0.15, dtype=np.float32),
            )

        chain_prev_seen: list[bool] = []
        orig_chain = haru_serving.chain_reference_samples

        def spy_chain(preset_wav, prev_samples, **kw):
            chain_prev_seen.append(prev_samples is not None)
            return orig_chain(preset_wav, prev_samples, **kw)

        with mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=fake_wrap_stream), \
                mock.patch("h3_app.podcast.haru_serving.chain_reference_samples", side_effect=spy_chain):
            res = haru_serving.render_dual_stem_scene(
                p_wrap,
                pdir,
                1,
                self.runtime,
                free_gpu=lambda: None,
                target_duration_s=60,
                ensure_server_ready=False,
                auto_qc=False,
            )

        # First 2 chain calls (initial sc_02 prefill) skipped failed sc_01 prev_samples!
        self.assertEqual(chain_prev_seen[:2], [False, False])
        # Second stream call was the 15s wrap-up rescue leg!
        self.assertEqual(len(stream_calls), 2)
        self.assertEqual(stream_calls[1]["target_duration_s"], haru_serving.WRAP_UP_RESCUE_TARGET_S)
        self.assertIn("Clean chapter takeaway wrap-up.", res["render_transcript"]["host_b"])

    def test_haru_vllm_persists_compile_and_jit_caches_per_gpu_profile(self) -> None:
        fake_venv = self.root / "vllm-omni-venv"
        fake_vllm = fake_venv / "bin" / "vllm"
        fake_vllm.parent.mkdir(parents=True, exist_ok=True)
        fake_vllm.write_text("", encoding="utf-8")
        deploy_yaml = self.root / "haru_122b_nvfp4.yaml"
        deploy_yaml.write_text("pipeline: haru\n", encoding="utf-8")
        model_dir = self.root / "haru_122b_nvfp4"
        model_dir.mkdir(parents=True, exist_ok=True)

        # 1) Default data dir lives beside ComfyUI; H3_PODCAST_HARU_DATA overrides it.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("H3_PODCAST_HARU_DATA", None)
            self.assertEqual(
                haru_serving.haru_data_dir(self.runtime),
                self.runtime.comfy_dir.parent / "haru-serving",
            )
        custom_data = self.root / "vol" / "haru-serving"
        with mock.patch.dict(os.environ, {"H3_PODCAST_HARU_DATA": str(custom_data)}, clear=False):
            self.assertEqual(haru_serving.haru_data_dir(self.runtime), custom_data)

        # 2) ManagedHaruServer.ensure_ready() pins every compile/JIT cache under the persistent
        # data dir, isolates by GPU profile, creates the subdirs, and commits Modal caches on ready.
        launched_envs: list[dict[str, str]] = []

        def fake_popen(_cmd, **kwargs):
            launched_envs.append(dict(kwargs["env"]))
            proc = mock.Mock()
            proc.poll.return_value = None
            return proc

        class _PosixOsProxy:
            name = "posix"

            def __getattr__(self, item: str):
                return getattr(os, item)

        for profile, expected_sub in (("default", ()), ("b200", ("b200",))):
            launched_envs.clear()
            srv = haru_serving.ManagedHaruServer(
                self.runtime,
                haru_serving.HaruServerConfig(backend="haru_vllm", model_path=str(model_dir)),
            )
            healthy_calls = {"n": 0}

            def fake_healthy(*_args, **_kwargs) -> bool:
                healthy_calls["n"] += 1
                # False during initial pre-checks (outside/inside lock), True once spawned.
                return healthy_calls["n"] >= 3

            try:
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "H3_GPU_PROFILE": profile,
                            "H3_PODCAST_HARU_DATA": str(custom_data),
                            "XDG_CACHE_HOME": "/tmp/cache",
                        },
                        clear=False,
                    ),
                    mock.patch("h3_app.podcast.haru_serving.os", _PosixOsProxy()),
                    mock.patch("h3_app.podcast.haru_serving._prepare_haru_vllm_venv", return_value=fake_venv),
                    mock.patch("h3_app.podcast.haru_serving._resolve_deploy_config_path", return_value=deploy_yaml),
                    mock.patch("h3_app.podcast.haru_serving._ensure_haru_checkpoint", return_value=str(model_dir)),
                    mock.patch("h3_app.podcast.haru_serving._can_sleep_in_host_ram", return_value=False),
                    mock.patch("h3_app.podcast.haru_serving.subprocess.Popen", side_effect=fake_popen),
                    mock.patch.object(srv, "healthy", side_effect=fake_healthy),
                    mock.patch("h3_app.podcast.haru_serving.gpu_runtime.persist_caches") as persist,
                ):
                    srv.ensure_ready(lambda: None, evict_others=False)
            finally:
                if srv._log is not None:
                    srv._log.close()
                    srv._log = None

            persist.assert_called_once()
            self.assertEqual(len(launched_envs), 1)
            env = launched_envs[0]
            expected_base = custom_data / "cache"
            for part in expected_sub:
                expected_base = expected_base / part
            for key, folder in (
                ("TRITON_CACHE_DIR", "triton"),
                ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
                ("CUDA_CACHE_PATH", "cuda"),
                ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
                ("VLLM_CACHE_ROOT", "vllm"),
                ("XDG_CACHE_HOME", "xdg"),
            ):
                expected_path = expected_base / folder
                self.assertEqual(env[key], str(expected_path), (profile, key))
                self.assertTrue(expected_path.is_dir(), (profile, key))
            self.assertEqual(env["CUDA_CACHE_MAXSIZE"], "2147483648")
            self.assertEqual(env["TORCHINDUCTOR_FX_GRAPH_CACHE"], "1")

        # 3) run_h3.sh also exports VLLM_CACHE_ROOT, FLASHINFER_WORKSPACE_BASE, and FX graph cache.
        launcher = (Path(__file__).resolve().parent.parent / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn('export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$H3_CACHE_BASE/flashinfer}"', launcher)
        self.assertIn('export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$H3_CACHE_BASE/vllm}"', launcher)
        self.assertIn('export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"', launcher)


class AmphionLiveBackendTests(unittest.TestCase):
    """Unit & integration tests for the AmphionLive-1.0 podcast backend engine."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="podcast-amphion-test-")
        self.root = Path(self._tmp.name)
        self.runtime = _make_runtime(self.root)
        self._env_patch = mock.patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "ws")})
        self._env_patch.start()
        haru_serving.stop_haru_server()
        with haru_serving._HARU_LOCK:
            haru_serving._HARU_SERVER = None

    def tearDown(self) -> None:
        haru_serving.stop_haru_server()
        with haru_serving._HARU_LOCK:
            haru_serving._HARU_SERVER = None
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_schema_and_server_config_support_amphion_live_and_ws_urls(self) -> None:
        from h3_app.podcast import amphion_serving

        self.assertIn("amphion_live", schema.SERVING_BACKENDS)
        proj = schema.new_project_payload("Amphion Test")
        proj["serving"] = {
            "backend": "amphion_live",
            "endpoint_url": "ws://10.0.0.9:8765/",
            "port": 8765,
            "model_path": "AmphionLive/AmphionLive-1.0-4B",
            "max_model_len": 16384,
            "parallel_scenes": 2,
        }
        norm = schema.normalize_project(proj)
        self.assertEqual(norm["serving"]["backend"], "amphion_live")
        self.assertEqual(norm["serving"]["endpoint_url"], "ws://10.0.0.9:8765")

        cfg = haru_serving.HaruServerConfig.from_project(norm)
        self.assertEqual(cfg.backend, "amphion_live")
        self.assertEqual(cfg.base_url, "http://10.0.0.9:8765")
        self.assertEqual(cfg.realtime_ws_urls[0], "ws://10.0.0.9:8765")
        self.assertIn("ws://10.0.0.9:8765/ws/amphionlive", cfg.realtime_ws_urls)
        self.assertEqual(cfg.max_model_len, 16384)
        self.assertEqual(amphion_serving.estimated_amphion_vram_gib(cfg.model_path), 19.9)
        self.assertEqual(amphion_serving.estimated_amphion_vram_gib(cfg.model_path, talker_quant="nf4"), 18.0)

        # Still rejects disallowed URL schemes.
        with self.assertRaises(H3Error):
            schema.normalize_project({**proj, "serving": {**proj["serving"], "endpoint_url": "file:///etc/passwd"}})

    def test_voice_sample_conversion_enforces_amphion_clone_bounds(self) -> None:
        from h3_app.podcast import amphion_serving

        # 1) Long 24 kHz clip (15 s) is resampled to 16 kHz PCM16 LE and capped at <= 10.0 s.
        long_b64 = base64.b64encode(_tone_wav_bytes(15.0, rate=24000, freq=210.0)).decode("ascii")
        sample_b64 = amphion_serving.wav_b64_to_amphion_voice_sample(long_b64)
        raw = base64.b64decode(sample_b64)
        self.assertEqual(len(raw) % 2, 0)
        pcm_f = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        dur_s = len(pcm_f) / 16000.0
        self.assertGreaterEqual(dur_s, 1.5)
        self.assertLessEqual(dur_s, 10.05)
        self.assertGreaterEqual(float(np.sqrt(np.mean(pcm_f ** 2))), 0.005)

        # 2) Short 0.6 s clip is padded cleanly up to >= 1.5 s minimum.
        short_b64 = base64.b64encode(_tone_wav_bytes(0.6, rate=24000, freq=330.0)).decode("ascii")
        short_out = np.frombuffer(base64.b64decode(amphion_serving.wav_b64_to_amphion_voice_sample(short_b64)), dtype="<i2")
        self.assertGreaterEqual(len(short_out) / 16000.0, 1.5)

    def test_amphion_duplex_pair_crosswires_audio_text_and_yield_flush(self) -> None:
        from h3_app.podcast import amphion_serving

        class _FakeAmphionWs:
            def __init__(self, role: str, scripted_rx: list[str | bytes]) -> None:
                self.role = role
                self.sent_json: list[dict[str, object]] = []
                self.sent_bin: list[bytes] = []
                self._rx = list(scripted_rx)
                self._closed = False
                self._timeout: float | None = 1.0

            def settimeout(self, t: float | None) -> None:
                self._timeout = t

            def gettimeout(self) -> float | None:
                return self._timeout

            def send(self, data, opcode=None) -> None:
                if isinstance(data, (bytes, bytearray)):
                    self.sent_bin.append(bytes(data))
                else:
                    self.sent_json.append(json.loads(data))

            def send_binary(self, data: bytes) -> None:
                self.sent_bin.append(bytes(data))

            def recv(self):
                if self._closed:
                    return b""
                if self._rx:
                    return self._rx.pop(0)
                time.sleep(0.02)
                raise TimeoutError()

            def close(self) -> None:
                self._closed = True

        # Create a 320 ms @ 48 kHz tone patch (15360 samples -> 7680 samples @ 24 kHz = 2.4 ticks).
        t48 = np.linspace(0.0, 0.32, 15360, endpoint=False, dtype=np.float32)
        patch_48k = np.rint(0.25 * np.sin(2.0 * np.pi * 240.0 * t48) * 32767.0).astype("<i2").tobytes()

        ws_a = _FakeAmphionWs("a", [
            json.dumps({"type": "session.ready", "mode": "qa", "input_sample_rate": 16000, "output_sample_rate": 48000, "frame_ms": 80}),
            json.dumps({"type": "reply.started", "frame": 1}),
            json.dumps({"type": "reply.text", "delta": "Welcome to the show!"}),
            patch_48k,
            json.dumps({"type": "reply.done", "frame": 6, "reason": "eos", "text": "Welcome to the show!"}),
        ])
        ws_b = _FakeAmphionWs("b", [
            json.dumps({"type": "session.ready", "mode": "qa", "input_sample_rate": 16000, "output_sample_rate": 48000, "frame_ms": 80}),
            json.dumps({"type": "reply.started", "frame": 2}),
            patch_48k,
            json.dumps({"type": "yield", "frame": 3, "prob": 0.9}),
        ])
        opened = iter([ws_a, ws_b])

        cfg = haru_serving.HaruServerConfig(backend="amphion_live", port=8765, model_path="AmphionLive/AmphionLive-1.0-9B")
        ref_b64 = base64.b64encode(_tone_wav_bytes(2.0, rate=24000, freq=180.0)).decode("ascii")
        card_a = {"name": "Alex", "partner_name": "Maya", "language": "en", "instructions": "Host A card", "is_first_speaker": True}
        card_b = {"name": "Maya", "partner_name": "Alex", "language": "en", "instructions": "Host B card", "is_first_speaker": False}

        with mock.patch("h3_app.podcast.amphion_serving._open_amphion_ws", side_effect=lambda *_a, **_kw: next(opened)):
            pair, tick0 = haru_serving.open_duplex_pair(
                cfg,
                card_a=card_a,
                card_b=card_b,
                ref_a_b64=ref_b64,
                ref_b_b64=ref_b64,
                guidance_scale=1.7,
                speak_first_a=True,
                step_pace_s=0.0,
            )
            with pair:
                # Let background readers finish draining scripted messages.
                time.sleep(0.08)
                tick1 = pair.step(tick0.frame_b, tick0.frame_a)
                tick2 = pair.step(tick1.frame_b, tick1.frame_a)

        # Verify session.start contract: mode=qa, base_prompt=False, greeting=False, V4.3 talk-show decode, voice_sample.
        self.assertEqual(ws_a.sent_json[0]["type"], "session.start")
        self.assertEqual(ws_a.sent_json[0]["mode"], "qa")
        self.assertIs(ws_a.sent_json[0]["base_prompt"], False)
        self.assertIs(ws_a.sent_json[0]["greeting"], False)
        self.assertIn("voice_sample", ws_a.sent_json[0])
        dec_a = ws_a.sent_json[0]["decode"]
        dec_b = ws_b.sent_json[0]["decode"]
        self.assertAlmostEqual(dec_a["yield_threshold"], 0.012, places=4)
        self.assertEqual(dec_a["yield_window"], 3)
        self.assertEqual(dec_a["yield_speech_grace_frames"], 3)
        self.assertEqual(dec_a["bias_window"], [6, 36])
        self.assertIs(dec_a["replay_barge_in"], False)
        self.assertGreaterEqual(dec_a["force_reply_after"], 1.8)
        # Opener gets brisk negative opening_pad_bias; listener gets gentler negative opening_pad_bias (never positive,
        # since AmphionLive only applies opening_pad_bias inside bias_window AFTER the opener speaks).
        self.assertLess(dec_a["opening_pad_bias"], dec_b["opening_pad_bias"])
        self.assertLess(dec_b["opening_pad_bias"], 0.0)
        # Backchannel levels scale barge-in eagerness from calm ("low") to lively banter ("high").
        dec_low = amphion_serving.amphion_decode_overrides(backchannel_level="low")
        dec_high = amphion_serving.amphion_decode_overrides(backchannel_level="high")
        self.assertLess(dec_high["yield_threshold"], dec_low["yield_threshold"])
        self.assertLess(dec_high["bias_window"][0], dec_low["bias_window"][0])
        self.assertLess(dec_high["start_pad_bias"], dec_low["start_pad_bias"])
        # Lead speaker A received an input.text kickoff with respond=True; listener B did not.
        self.assertEqual(ws_a.sent_json[1]["type"], "input.text")
        self.assertIs(ws_a.sent_json[1]["respond"], True)
        self.assertFalse(any(m.get("type") == "input.text" for m in ws_b.sent_json))
        # Exact drift-free 24k -> 16k schedule: prime 2560 + 3 ticks (2133 + 2133 + 2134 = 6400).
        sent_samples_a = [len(b) // 2 for b in ws_a.sent_bin]
        self.assertEqual(sent_samples_a, [2560, 2133, 2133, 2134])
        # Host A audio & text came through at exact 24 kHz FRAME_SAMPLES; Host B yielded cleanly.
        self.assertEqual(len(tick1.frame_a), schema.FRAME_SAMPLES)
        self.assertIn("Welcome to the show!", tick0.text_a + tick1.text_a + tick2.text_a)
        self.assertGreater(float(np.sqrt(np.mean(np.concatenate([tick0.frame_a, tick1.frame_a, tick2.frame_a]) ** 2))), 0.02)
        self.assertEqual(ws_a.sent_json[-1]["type"], "session.end")

        # Offline fast mode paces faster than 1x realtime at 1x concurrency, scales smoothly to 1x at 4x parallel,
        # and adapts to server stats/backlog.
        fast_pair = amphion_serving.AmphionDuplexPair(
            mock.MagicMock(stats_snapshot=lambda: (0, 18.0)),
            mock.MagicMock(stats_snapshot=lambda: (0, 20.0)),
            pace_realtime=False,
        )
        busy_pair = amphion_serving.AmphionDuplexPair(
            mock.MagicMock(stats_snapshot=lambda: (4, 20.0)),
            mock.MagicMock(stats_snapshot=lambda: (0, 18.0)),
            pace_realtime=False,
        )
        rt_pair = amphion_serving.AmphionDuplexPair(
            mock.MagicMock(stats_snapshot=lambda: (0, 18.0)),
            mock.MagicMock(stats_snapshot=lambda: (0, 18.0)),
            pace_realtime=True,
        )
        try:
            self.assertLess(fast_pair._adaptive_step_delay_s(active_pairs=1), 0.09)
            self.assertAlmostEqual(
                fast_pair._adaptive_step_delay_s(active_pairs=4),
                schema.FRAME_SAMPLES / float(schema.SAMPLE_RATE_NATIVE),
                places=4,
            )
            self.assertGreater(
                busy_pair._adaptive_step_delay_s(active_pairs=1),
                fast_pair._adaptive_step_delay_s(active_pairs=1),
            )
            self.assertAlmostEqual(rt_pair._adaptive_step_delay_s(), schema.FRAME_SAMPLES / float(schema.SAMPLE_RATE_NATIVE), places=4)
        finally:
            fast_pair.close()
            busy_pair.close()
            rt_pair.close()

    def test_managed_amphion_server_command_health_and_switching_from_haru(self) -> None:
        from h3_app.podcast import amphion_serving

        yaml_path = amphion_serving.write_amphion_model_yaml(
            self.root / "model.yaml",
            encoder_path=self.root / "nemotron.nemo",
            talker_path=self.root / "talker",
        )
        parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertIs(parsed["talker_bridge"], False)
        self.assertTrue(parsed["encoder_path"].endswith("nemotron.nemo"))

        cmd = amphion_serving.amphion_serve_command(
            "/opt/amphion/bin/python",
            checkpoint_dir="/models/amphionlive_9b",
            config_yaml=yaml_path,
            port=8765,
            max_sessions=8,
            max_slots=65536,
            model_path="AmphionLive/AmphionLive-1.0-9B",
            talker_quantization="nf4",
            batched_dots=True,
            batched_dit=True,
            dit_rows=8,
        )
        self.assertTrue(
            any("amphion_server_wrapper.py" in part for part in cmd),
            f"Expected sampling wrapper launcher in {cmd}",
        )
        self.assertIn("--reply-overlap", cmd)
        self.assertEqual(cmd[cmd.index("--reply-overlap") + 1], "cut")
        self.assertIn("--max-backlog-frames", cmd)
        self.assertIn("--no-greeting", cmd)
        self.assertIn("--continuation", cmd)
        self.assertIn("--talker-llm-quantization", cmd)
        self.assertIn("--batched-dots", cmd)
        self.assertIn("--talker-cache-prefix", cmd)
        self.assertIn("--batched-dit", cmd)
        self.assertEqual(cmd[cmd.index("--dit-rows") + 1], "8")
        self.assertEqual(cmd[cmd.index("--max-slots") + 1], "65536")

        # VRAM-aware batched Talker selection: full batched DiT on 80-96 GB, off on tight 24 GB.
        self.assertEqual(
            amphion_serving._select_batched_talker_options("AmphionLive/AmphionLive-1.0-9B", 96.0, max_sessions=8),
            (True, True, 8),
        )
        self.assertEqual(
            amphion_serving._select_batched_talker_options("AmphionLive/AmphionLive-1.0-9B", 24.0, max_sessions=8, talker_quant="nf4"),
            (False, False, 0),
        )

        # 4B/1.7B/0.6B dense models cap at 32K native slots, while 9B hybrid supports up to 256K.
        cmd_4b = amphion_serving.amphion_serve_command(
            "/opt/amphion/bin/python",
            checkpoint_dir="/models/amphionlive_4b",
            config_yaml=yaml_path,
            port=8765,
            max_slots=131072,
            model_path="AmphionLive/AmphionLive-1.0-4B",
        )
        self.assertEqual(cmd_4b[cmd_4b.index("--max-slots") + 1], "32768")
        self.assertEqual(
            amphion_serving.effective_amphion_max_slots(262144, model_path="AmphionLive/AmphionLive-1.0-9B", gpu_total_gib=180.0),
            262144,
        )
        self.assertEqual(
            amphion_serving.effective_amphion_max_slots(262144, model_path="AmphionLive/AmphionLive-1.0-9B", gpu_total_gib=96.0),
            65536,
        )

        # Switching shared_haru_server from haru_vllm -> amphion_live swaps cleanly to ManagedAmphionServer.
        cfg_haru = haru_serving.HaruServerConfig(backend="haru_vllm")
        cfg_amp = haru_serving.HaruServerConfig(backend="amphion_live", port=8765, model_path="AmphionLive/AmphionLive-1.0-4B")
        srv1 = haru_serving.shared_haru_server(self.runtime, cfg_haru)
        self.assertIsInstance(srv1, haru_serving.ManagedHaruServer)
        srv2 = haru_serving.shared_haru_server(self.runtime, cfg_amp)
        self.assertIsInstance(srv2, amphion_serving.ManagedAmphionServer)

        # Boot API exposes amphion_live backend and amphion_models alongside Haru.
        app = FastAPI()
        ws = WorkspaceStore(self.root / "ws_store")
        install_owner_cookie(app, ws)
        install_podcast_page(
            app,
            services=PodcastPageServices(runtime=lambda: self.runtime, free_gpu=lambda: None),
        )
        with mock.patch.object(JOBS, "store", ws):
            client = TestClient(app)
            boot = client.get("/podcast/api/boot").json()
            backend_ids = [b["id"] for b in boot["serving_backends"]]
            self.assertIn("amphion_live", backend_ids)
            self.assertGreaterEqual(len(boot.get("amphion_models") or []), 3)

            # Project PATCH persists amphion_live backend and reports AmphionLive VRAM estimate.
            created = client.post("/podcast/api/projects", json={"title": "Amphion Episode"}).json()
            pid = created["project"]["project_id"]
            patched = client.patch(
                f"/podcast/api/project?id={pid}",
                json={"serving": {"backend": "amphion_live", "port": 8765, "model_path": "AmphionLive/AmphionLive-1.0-4B"}},
            ).json()
            self.assertEqual(patched["project"]["serving"]["backend"], "amphion_live")
            self.assertEqual(patched["vram"]["backend"], "amphion_live")
            self.assertEqual(patched["vram"]["estimated_haru_gib"], 19.9)

    def test_live_simulator_runner_drives_amphion_live_backend(self) -> None:
        from h3_app.podcast import amphion_serving

        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        proj["serving"] = {
            **proj["serving"],
            "backend": "amphion_live",
            "port": 8765,
            "model_path": "AmphionLive/AmphionLive-1.0-9B",
        }
        preset_wav = self.root / "preset.wav"
        preset_wav.write_bytes(_tone_wav_bytes(3.0, rate=24000, freq=220.0))

        voiced = np.full(schema.FRAME_SAMPLES, 0.08, dtype=np.float32)
        silent = np.zeros(schema.FRAME_SAMPLES, dtype=np.float32)
        tick0 = haru_serving.DuplexTick(voiced, silent, "Hey Maya!", "", {"is_pad": False}, {"is_pad": True})

        class _FakeAmpPair:
            def step(self, _fa, _fb, **_kw):
                return haru_serving.DuplexTick(silent, voiced, "", "Hey Alex!", {"is_pad": True}, {"is_pad": False})

            def close(self) -> None:
                pass

        events: list[dict[str, object]] = []
        with (
            mock.patch("h3_app.podcast.live.resolve_preset_audio", return_value=preset_wav),
            mock.patch.object(amphion_serving.AmphionDuplexPair, "open", return_value=(_FakeAmpPair(), tick0)) as amp_open,
        ):
            runner = live.LiveSimulatorRunner(
                proj,
                self.runtime,
                live.LiveDirection(topic="AmphionLive Test", first_speaker="host_a"),
                on_event=events.append,
                audio_mode="pcm16",
            )
            rec = runner.run(pace_realtime=False, max_ticks=3)

        amp_open.assert_called_once()
        self.assertEqual(amp_open.call_args.kwargs.get("step_pace_s"), 0.0)
        self.assertEqual(len(rec.frames_a), 3)
        self.assertTrue(any(e.get("type") == "status" and "AmphionLive" in str(e.get("status")) for e in events))

    def test_amphion_playout_priming_prevents_mid_word_silence_holes(self) -> None:
        from h3_app.podcast import amphion_serving

        # Build a 160 ms @ 48 kHz patch (7680 samples -> 3840 @ 24 kHz) with constant 0.25 amplitude.
        patch_160ms = np.full(7680, int(0.25 * 32767), dtype="<i2").tobytes()
        events_q: list[str | bytes] = []
        closed = {"v": False}

        class _StepWs:
            def settimeout(self, _t: float) -> None:
                pass

            def send(self, _d, opcode=None) -> None:
                pass

            def recv(self):
                if closed["v"]:
                    return b""
                if events_q:
                    return events_q.pop(0)
                time.sleep(0.01)
                raise TimeoutError()

            def close(self) -> None:
                closed["v"] = True

        stream = amphion_serving._AmphionSessionStream(_StepWs(), label="prime-test")
        try:
            # Reply starts and 1st 160 ms patch arrives (3840 < 4800 prime threshold): must wait to prime, NOT pop+zero-pad.
            events_q.append(json.dumps({"type": "reply.started", "frame": 1}))
            events_q.append(patch_160ms)
            time.sleep(0.06)
            f0, _, m0 = stream.pop_tick(schema.FRAME_SAMPLES)
            self.assertTrue(m0["is_pad"])
            self.assertTrue(m0["in_reply"])
            self.assertEqual(m0["buffered_samples"], 3840)

            # 2nd 160 ms patch arrives (total 7680 >= 4800): primes and pops 2 full contiguous ticks (3200 + 3200 = 6400),
            # leaving 1280 samples intact — and while reply is still active, MUST NOT zero-pad those 1280 samples!
            events_q.append(patch_160ms)
            time.sleep(0.06)
            f1, _, m1 = stream.pop_tick(schema.FRAME_SAMPLES)
            f2, _, m2 = stream.pop_tick(schema.FRAME_SAMPLES)
            f3, _, m3 = stream.pop_tick(schema.FRAME_SAMPLES)
            self.assertFalse(m1["is_pad"])
            self.assertFalse(m2["is_pad"])
            self.assertGreater(float(np.min(np.abs(f1[100:-100]))), 0.1)
            self.assertGreater(float(np.min(np.abs(f2[100:-100]))), 0.1)
            self.assertTrue(m3["is_pad"], "Partial 1280-sample remainder mid-reply must stay buffered, not zero-padded")
            self.assertEqual(m3["buffered_samples"], 1280)

            # Once reply.done arrives, the final 1280-sample tail flushes cleanly with a fade-out.
            events_q.append(json.dumps({"type": "reply.done", "frame": 8, "reason": "eos", "text": "Hi"}))
            time.sleep(0.06)
            f4, _, m4 = stream.pop_tick(schema.FRAME_SAMPLES)
            self.assertFalse(m4["is_pad"])
            self.assertFalse(m4["in_reply"])
            self.assertEqual(m4["buffered_samples"], 0)
            self.assertGreater(float(np.max(np.abs(f4[:1000]))), 0.1)
            self.assertAlmostEqual(float(f4[-1]), 0.0, places=5)
        finally:
            stream.close()

    def test_amphion_server_wrapper_applies_sampling_rep_penalty_and_ngram_block(self) -> None:
        import torch
        from h3_app.podcast import amphion_server_wrapper as wrapper

        # Build a lightweight fake BatchedThinker whose lm_head always prefers token 14 (a repeat!)
        # over token 15, while preserving control tokens (<|pad|>=0, <|im_start|>=1, <|im_end|>=2).
        class _FakeLMHead:
            def __call__(self, h: torch.Tensor) -> torch.Tensor:
                batch = h.shape[0]
                logits = torch.full((batch, 32), -5.0, dtype=torch.float32)
                logits[:, 14] = 10.0  # greedy argmax repeat token
                logits[:, 15] = 6.0   # fresh alternative token
                logits[:, 0] = 20.0   # <|pad|> must be masked out during content sampling
                return logits

        class _FakeThinker:
            def __init__(self) -> None:
                self.model = type("M", (), {"pad_id": 0, "im_start": 1, "im_end": 2, "tool_call_ids": (3, 4)})()
                self.causal = type("C", (), {"lm_head": _FakeLMHead()})()

            def reset_row(self, r: int) -> None:
                pass

            def move_row(self, src: int, dst: int) -> None:
                pass

            def restore(self, r: int, snap: dict) -> None:
                pass

            def step(self, rows: list[dict], n_rows: int, *, graph=None):
                tok = [14] * n_rows
                for row in rows:
                    if row.get("closed"):
                        tok[row["row"]] = 0  # <|pad|>
                    elif row.get("force_eos"):
                        tok[row["row"]] = 2  # <|im_end|>
                hidden = torch.zeros((n_rows, 8), dtype=torch.float32)
                return tok, [15] * n_rows, [0.0] * n_rows, [0.0] * n_rows, hidden

        cfg = wrapper.ThinkerSamplingConfig(
            temperature=0.0,  # deterministic greedy AFTER penalties & n-gram block for reproducible assertion
            top_k=40,
            top_p=0.90,
            repetition_penalty=1.15,
            frequency_penalty=0.20,
            no_repeat_ngram_size=5,
        )
        wrapper.patch_batched_thinker_cls(_FakeThinker, cfg=cfg)
        thinker = _FakeThinker()

        # 1) Listening (closed=True), forced header (user=None, bias=0.0), and EOS (<|im_end|>=2) stay untouched.
        toks, _, _, _, _ = thinker.step(
            [
                {"row": 0, "token": 0, "closed": True, "yield_in": False, "user": torch.zeros(4), "bias": -1.5},
                {"row": 1, "token": 10, "closed": False, "yield_in": False, "user": None, "bias": 0.0},
                {"row": 2, "token": 10, "closed": False, "yield_in": False, "user": torch.zeros(4), "bias": 0.0, "force_eos": True},
            ],
            3,
        )
        self.assertEqual(toks[0], 0, "Listening <|pad|> must stay untouched")
        self.assertEqual(toks[1], 14, "Forced header slot must stay untouched")
        self.assertEqual(toks[2], 2, "Natural <|im_end|> EOS must stay untouched")

        # 2) Seed row 0 history with [10, 11, 12, 13, 14, 10, 11, 12, 13]: next token 14 would complete a
        #    repeated 5-gram (10,11,12,13,14) -> MUST be hard-blocked and pick token 15 instead (never <|pad|>=0!).
        thinker.reset_row(0)
        thinker._h3_row_hist[0].extend([10, 11, 12, 13, 14, 10, 11, 12, 13])
        toks2, _, _, _, _ = thinker.step(
            [{"row": 0, "token": 13, "closed": False, "yield_in": False, "user": torch.zeros(4), "bias": 0.0}],
            1,
        )
        self.assertEqual(toks2[0], 15, "5-gram repeat token 14 must be blocked even with highest logit")

        # 3) Stochastic sampling (temperature=0.72, top_k=40, top_p=0.90) never emits control tokens and varies across draws.
        logits = torch.full((32,), -5.0, dtype=torch.float32)
        logits[0] = 50.0  # <|pad|> control token must stay masked
        logits[16] = 4.0
        logits[17] = 4.0
        logits[18] = 4.0
        samp_cfg = wrapper.ThinkerSamplingConfig(temperature=0.72, top_k=40, top_p=0.90, repetition_penalty=1.15)
        draws = {
            wrapper.sample_content_token(logits, history=[], control_ids={0, 1, 2, 3, 4}, fallback_token=16, cfg=samp_cfg, torch_mod=torch)
            for _ in range(30)
        }
        self.assertTrue(draws.issubset({16, 17, 18}))
        self.assertGreaterEqual(len(draws), 2, "Stochastic sampling must vary across equal-logit candidates")

        # 4) move_row transfers history and reset_row clears it cleanly.
        thinker.move_row(0, 1)
        self.assertEqual(list(thinker._h3_row_hist[1])[-1], 15)
        thinker.reset_row(1)
        self.assertEqual(len(thinker._h3_row_hist[1]), 0)

    def test_amphion_timed_beats_offline_and_live_zero_teardown_injections(self) -> None:
        from h3_app.podcast import amphion_serving

        beats = [
            {"speaker": "host_a", "cue": "Hook", "text": "Tease the 122B latency myth"},
            {"speaker": "host_b", "cue": "Reveal", "text": "Only 10B active experts fire per frame"},
            {"speaker": "host_a", "cue": "Hardware", "text": "How does 122B fit on one 96GB GPU?"},
            {"speaker": "host_b", "cue": "Proof", "text": "NVFP4 packs experts into 80GB"},
        ]
        # 1) Pure schedule math: 4 beats over 120s -> beats[1:] at 30s, 60s, 90s; over 60s -> 15s, 30s, 45s.
        sched_120 = amphion_serving.schedule_amphion_beats(beats, 120.0)
        self.assertEqual([t for t, _, _ in sched_120], [30.0, 60.0, 90.0])
        self.assertEqual([i for _, i, _ in sched_120], [1, 2, 3])
        sched_60 = amphion_serving.schedule_amphion_beats(beats, 60.0)
        self.assertEqual([t for t, _, _ in sched_60], [15.0, 30.0, 45.0])

        # 2) Offline `_run_crosswired_websocket_scene` with timed_beats kicks off Beat 0 and injects Beat 1 at 5s on a 10s window.
        offline_injected: list[tuple[str, str, bool]] = []
        voiced = np.full(schema.FRAME_SAMPLES, 0.08, dtype=np.float32)
        silent = np.zeros(schema.FRAME_SAMPLES, dtype=np.float32)
        tick0 = haru_serving.DuplexTick(voiced, silent, "Teasing 122B.", "", {"is_pad": False}, {"is_pad": True})

        class _FakeTimedPair:
            def step(self, _fa, _fb, **_kw):
                return haru_serving.DuplexTick(voiced, voiced, "Talking", "Replying", {"is_pad": False}, {"is_pad": False})

            def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
                offline_injected.append((role, text, respond))

            def close(self) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                self.close()

        cfg = haru_serving.HaruServerConfig(backend="amphion_live", port=8765, beat_mode="timed")
        with mock.patch.object(amphion_serving.AmphionDuplexPair, "open", return_value=(_FakeTimedPair(), tick0)) as amp_open:
            haru_serving._run_crosswired_websocket_scene(
                cfg,
                ref_a_b64="",
                ref_b_b64="",
                card_a={"name": "Alex", "partner": "Maya", "language": "en", "is_first_speaker": True},
                card_b={"name": "Maya", "partner": "Alex", "language": "en", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=10.0,
                max_frames=45,  # 6.0 s -> Beat 1 scheduled at 5.0 s must fire
                timed_beats=beats[:2],
            )
        self.assertIn("Tease the 122B latency myth", amp_open.call_args.kwargs.get("kickoff_text_override", ""))
        self.assertEqual(len(offline_injected), 1)
        self.assertEqual(offline_injected[0][0], "host_b")
        self.assertIn("Only 10B active experts", offline_injected[0][1])
        self.assertIs(offline_injected[0][2], True)

        # 3) Live Studio zero-teardown `trigger_beat`, `nudge`, and `pivot` inject via `input.text` without reopening WS.
        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        proj["serving"] = {
            **proj["serving"],
            "backend": "amphion_live",
            "port": 8765,
            "model_path": "AmphionLive/AmphionLive-1.0-9B",
            "beat_mode": "timed",
        }
        preset_wav = self.root / "preset_timed.wav"
        preset_wav.write_bytes(_tone_wav_bytes(3.0, rate=24000, freq=220.0))

        live_injected: list[tuple[str, str, bool]] = []
        tick_counter = {"n": 0}

        class _FakeLiveAmpPair:
            def step(self, _fa, _fb, **_kw):
                tick_counter["n"] += 1
                cont = 1 if tick_counter["n"] == 4 else 0
                return haru_serving.DuplexTick(
                    silent, silent, "", "", {"is_pad": True, "continued": cont}, {"is_pad": True, "continued": 0}
                )

            def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
                live_injected.append((role, text, respond))

            def close(self) -> None:
                pass

        live_events: list[dict[str, object]] = []
        with (
            mock.patch("h3_app.podcast.live.resolve_preset_audio", return_value=preset_wav),
            mock.patch.object(amphion_serving.AmphionDuplexPair, "open", return_value=(_FakeLiveAmpPair(), tick0)) as live_open,
        ):
            runner = live.LiveSimulatorRunner(
                proj,
                self.runtime,
                live.LiveDirection(topic="Amphion Live Beats", language="en", first_speaker="host_a", beats=beats[:2]),
                on_event=live_events.append,
                audio_mode="pcm16",
                anti_loop=False,
            )
            # Queue a manual beat trigger, a fresh-angle nudge, and a mid-call twist pivot before running.
            runner.request_beat_trigger({"index": 1, "speaker": "host_b", "cue": "Reveal", "text": "Only 10B active experts fire"})
            runner.request_fresh_angle("Challenge Maya on power draw")
            runner.request_pivot({"twist": "Now compare with cloud APIs"}, immediate=True)
            runner.run(pace_realtime=False, max_ticks=10)

        # Must have opened the AmphionLive WebSocket pair ONCE — zero teardowns on beat trigger, nudge, or pivot!
        self.assertEqual(live_open.call_count, 1)
        self.assertIn("Tease the 122B latency myth", live_open.call_args.kwargs.get("kickoff_text_override", ""))
        # Beat trigger, pivot, and nudge all used `inject_text(..., respond=True)`.
        self.assertGreaterEqual(len(live_injected), 2)
        self.assertTrue(all(resp is True for _, _, resp in live_injected))
        self.assertTrue(any(e.get("type") == "beat_triggered" and e.get("speaker") == "host_b" for e in live_events))
        self.assertTrue(any(e.get("type") == "pivoted" and e.get("inline_inject") is True for e in live_events))
        self.assertTrue(any(e.get("type") == "rollover" and e.get("native_continuation") is True for e in live_events))

    def test_amphion_custom_beat_trigger_times(self) -> None:
        from h3_app.podcast import amphion_serving

        # 1) Schema & Live beat normalization preserve valid optional `at_s` and drop blank/invalid values.
        sc = schema.normalize_scene(
            {
                "scene_id": "sc_01",
                "title": "Custom Timed Beats",
                "display_script": [
                    {"speaker": "host_a", "text": "Beat 1", "at_s": 0},
                    {"speaker": "host_b", "text": "Beat 2", "at_s": "25.5"},
                    {"speaker": "host_a", "text": "Beat 3", "at_s": ""},
                    {"speaker": "host_b", "text": "Beat 4", "at_s": -5},
                ],
            },
            0,
        )
        self.assertEqual(sc["display_script"][0].get("at_s"), 0)
        self.assertEqual(sc["display_script"][1].get("at_s"), 25.5)
        self.assertNotIn("at_s", sc["display_script"][2])
        self.assertNotIn("at_s", sc["display_script"][3])

        live_beats = live.normalize_live_beats([
            {"speaker": "host_a", "cue": "Hook", "text": "Open", "at_s": 5},
            {"speaker": "host_b", "cue": "Flip", "text": "Pushback", "at_s": None},
        ])
        self.assertEqual(live_beats[0].get("at_s"), 5)
        self.assertNotIn("at_s", live_beats[1])

        # 2) Offline schedule_amphion_beats: all-custom, mixed interpolation, and explicit Beat 0 > 0.
        all_custom = [
            {"speaker": "host_a", "text": "B0", "at_s": 0},
            {"speaker": "host_b", "text": "B1", "at_s": 15},
            {"speaker": "host_a", "text": "B2", "at_s": 55},
            {"speaker": "host_b", "text": "B3", "at_s": 105},
        ]
        self.assertTrue(amphion_serving.amphion_beat0_uses_kickoff(all_custom))
        self.assertEqual(
            [(t, i) for t, i, _ in amphion_serving.schedule_amphion_beats(all_custom, 120.0)],
            [(15.0, 1), (55.0, 2), (105.0, 3)],
        )

        mixed_mid = [
            {"speaker": "host_a", "text": "B0"},
            {"speaker": "host_b", "text": "B1", "at_s": 20},
            {"speaker": "host_a", "text": "B2"},
            {"speaker": "host_b", "text": "B3", "at_s": 100},
        ]
        self.assertEqual(
            [(t, i) for t, i, _ in amphion_serving.schedule_amphion_beats(mixed_mid, 120.0)],
            [(20.0, 1), (60.0, 2), (100.0, 3)],
        )

        mixed_tail = [
            {"speaker": "host_a", "text": "B0"},
            {"speaker": "host_b", "text": "B1", "at_s": 15},
            {"speaker": "host_a", "text": "B2"},
            {"speaker": "host_b", "text": "B3"},
        ]
        self.assertEqual(
            [(t, i) for t, i, _ in amphion_serving.schedule_amphion_beats(mixed_tail, 120.0)],
            [(15.0, 1), (50.0, 2), (85.0, 3)],
        )

        delayed_b0 = [
            {"speaker": "host_a", "text": "B0", "at_s": 10},
            {"speaker": "host_b", "text": "B1"},
            {"speaker": "host_a", "text": "B2", "at_s": 90},
        ]
        self.assertFalse(amphion_serving.amphion_beat0_uses_kickoff(delayed_b0))
        self.assertEqual(
            [(t, i) for t, i, _ in amphion_serving.schedule_amphion_beats(delayed_b0, 120.0)],
            [(10.0, 0), (50.0, 1), (90.0, 2)],
        )

        # 3) Offline `_run_crosswired_websocket_scene` honors explicit `at_s` (including Beat 0 > 0) instead of 0/30/60/90.
        offline_injected: list[tuple[str, str, bool]] = []
        voiced = np.full(schema.FRAME_SAMPLES, 0.08, dtype=np.float32)
        silent = np.zeros(schema.FRAME_SAMPLES, dtype=np.float32)
        tick0 = haru_serving.DuplexTick(voiced, silent, "Opening.", "", {"is_pad": False}, {"is_pad": True})

        class _FakeTimedPair:
            def step(self, _fa, _fb, **_kw):
                return haru_serving.DuplexTick(voiced, voiced, "A", "B", {"is_pad": False}, {"is_pad": False})

            def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
                offline_injected.append((role, text, respond))

            def close(self) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                self.close()

        custom_beats = [
            {"speaker": "host_a", "cue": "Delayed Hook", "text": "Drop the 122B reveal at 1 second", "at_s": 1.0},
            {"speaker": "host_b", "cue": "Fast Follow", "text": "Counter with NVFP4 stats at 2 seconds", "at_s": 2.0},
        ]
        cfg = haru_serving.HaruServerConfig(backend="amphion_live", port=8765, beat_mode="timed")
        with mock.patch.object(amphion_serving.AmphionDuplexPair, "open", return_value=(_FakeTimedPair(), tick0)) as amp_open:
            haru_serving._run_crosswired_websocket_scene(
                cfg,
                ref_a_b64="",
                ref_b_b64="",
                card_a={"name": "Alex", "partner": "Maya", "language": "en", "is_first_speaker": True},
                card_b={"name": "Maya", "partner": "Alex", "language": "en", "is_first_speaker": False},
                guidance_scale=1.7,
                target_duration_s=120.0,
                max_frames=25,  # ~3.33 s -> both custom beats (1.0 s, 2.0 s) must fire; auto (60 s) would not!
                timed_beats=custom_beats,
            )
        self.assertNotIn("kickoff_text_override", amp_open.call_args.kwargs)
        self.assertEqual(len(offline_injected), 2)
        self.assertEqual(offline_injected[0][0], "host_a")
        self.assertIn("Drop the 122B reveal", offline_injected[0][1])
        self.assertEqual(offline_injected[1][0], "host_b")
        self.assertIn("Counter with NVFP4 stats", offline_injected[1][1])

        # 4) Live Studio `schedule_amphion_live_beats` honors custom `at_s` and auto-triggers on time.
        live_sched = amphion_serving.schedule_amphion_live_beats(
            [
                {"speaker": "host_a", "text": "B0"},
                {"speaker": "host_b", "text": "B1", "at_s": 10},
                {"speaker": "host_a", "text": "B2"},
            ],
            default_interval_s=22.0,
            start_offset_s=5.0,
        )
        self.assertEqual([(t, i) for t, i, _ in live_sched], [(15.0, 1), (37.0, 2)])

        store = schema.PodcastStore.for_runtime(self.runtime)
        proj = store.create(example=True)
        proj["serving"] = {
            **proj["serving"],
            "backend": "amphion_live",
            "port": 8765,
            "model_path": "AmphionLive/AmphionLive-1.0-9B",
            "beat_mode": "timed",
        }
        preset_wav = self.root / "preset_custom_at.wav"
        preset_wav.write_bytes(_tone_wav_bytes(3.0, rate=24000, freq=220.0))

        live_injected: list[tuple[str, str, bool]] = []

        class _FakeLiveCustomPair:
            def step(self, _fa, _fb, **_kw):
                return haru_serving.DuplexTick(silent, silent, "", "", {"is_pad": True}, {"is_pad": True})

            def inject_text(self, role: str, text: str, *, respond: bool = False) -> None:
                live_injected.append((role, text, respond))

            def close(self) -> None:
                pass

        live_events: list[dict[str, object]] = []
        with (
            mock.patch("h3_app.podcast.live.resolve_preset_audio", return_value=preset_wav),
            mock.patch.object(amphion_serving.AmphionDuplexPair, "open", return_value=(_FakeLiveCustomPair(), tick0)),
        ):
            runner = live.LiveSimulatorRunner(
                proj,
                self.runtime,
                live.LiveDirection(
                    topic="Custom Live Timing",
                    language="en",
                    first_speaker="host_a",
                    beats=[
                        {"speaker": "host_a", "text": "Opening beat"},
                        {"speaker": "host_b", "text": "Auto fire at 0.4s", "at_s": 0.4},
                        {"speaker": "host_a", "text": "Manually triggered early", "at_s": 0.8},
                    ],
                ),
                on_event=live_events.append,
                audio_mode="pcm16",
                anti_loop=False,
            )
            # Trigger Beat #3 manually before its 0.8s scheduled time -> must NOT fire a second time at 0.8s!
            runner.request_beat_trigger({"index": 2, "speaker": "host_a", "text": "Manually triggered early"})
            runner.run(pace_realtime=False, max_ticks=10)

        triggered_indices = [e.get("index") for e in live_events if e.get("type") == "beat_triggered"]
        self.assertEqual(triggered_indices.count(1), 1, f"Expected Beat 1 to auto-fire once at 0.4s: {live_events}")
        self.assertEqual(triggered_indices.count(2), 1, f"Expected manually triggered Beat 2 not to double-fire: {live_events}")


class PodcastRefineTests(unittest.TestCase):
    """Tests for Step 4 AI Auto-Cut & Refine (clause analysis, overlap protection, dual-stem splice, undo)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="h3-podcast-refine-")
        self.root = Path(self._tmp.name)
        self.store = schema.PodcastStore(self.root / "podcast_projects")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_clauses_overlap_protection_dual_stem_splice_and_undo(self) -> None:
        from h3_app.audio import pcm
        from h3_app.podcast import refine

        proj = self.store.create(example=True)
        pid = proj["project_id"]
        pdir = self.store.project_dir(pid)
        sc = proj["scenes"][0]
        sid = sc["scene_id"]

        # Create 16.0 s dual-stem audio: Host A = 220 Hz tone, Host B = 440 Hz tone (0.25 amplitude).
        sr = schema.SAMPLE_RATE_NATIVE
        total_s = 16.0
        n_samp = int(round(total_s * sr / schema.FRAME_SAMPLES)) * schema.FRAME_SAMPLES
        t = np.arange(n_samp, dtype=np.float32) / float(sr)
        stem_a = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        stem_b = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        # Carve a 2.4 s mutual dead-air gap at 12.0s–14.4s.
        stem_a[int(12.0 * sr) : int(14.4 * sr)] = 0.0
        stem_b[int(12.0 * sr) : int(14.4 * sr)] = 0.0

        wav_a = schema.resolve_project_file(pdir, sc["stems"]["host_a_wav"])
        wav_b = schema.resolve_project_file(pdir, sc["stems"]["host_b_wav"])
        wav_a.parent.mkdir(parents=True, exist_ok=True)
        pcm.write_wav(stem_a, sr, wav_a)
        pcm.write_wav(stem_b, sr, wav_b)

        # Build aligned word timeline with:
        # - 0.5–3.0s: Host A clean opening
        # - 3.2–6.0s: Host A clean explanation, OVERLAPPED at 4.0–5.2s by Host B off-topic tangent
        # - 6.5–10.5s: Repeated loop on both hosts (to ripple-delete)
        # - 12.0–14.4s: Mutual dead-air silence gap (2.4s)
        # - 14.5–15.6s: Host B clean wrap-up
        words = [
            {"id": "w_0", "speaker": "host_a", "word": "Welcome", "start_ms": 500, "end_ms": 1100},
            {"id": "w_1", "speaker": "host_a", "word": "back", "start_ms": 1150, "end_ms": 1700},
            {"id": "w_2", "speaker": "host_a", "word": "everyone.", "start_ms": 1750, "end_ms": 2600},
            {"id": "w_3", "speaker": "host_a", "word": "Only", "start_ms": 3200, "end_ms": 3700},
            {"id": "w_4", "speaker": "host_a", "word": "ten", "start_ms": 3750, "end_ms": 4300},
            {"id": "w_5", "speaker": "host_a", "word": "billion", "start_ms": 4350, "end_ms": 5000},
            {"id": "w_6", "speaker": "host_a", "word": "fire.", "start_ms": 5050, "end_ms": 5800},
            # Host B off-topic tangent overlapping Host A's clean sentence at 4.0–5.2s:
            {"id": "w_7", "speaker": "host_b", "word": "Student", "start_ms": 4000, "end_ms": 4550},
            {"id": "w_8", "speaker": "host_b", "word": "camps.", "start_ms": 4600, "end_ms": 5200},
            # Repeated loop at 6.5–10.5s:
            {"id": "w_9", "speaker": "host_a", "word": "That's", "start_ms": 6500, "end_ms": 7100},
            {"id": "w_10", "speaker": "host_a", "word": "the", "start_ms": 7150, "end_ms": 7600},
            {"id": "w_11", "speaker": "host_a", "word": "trick.", "start_ms": 7650, "end_ms": 8300},
            {"id": "w_12", "speaker": "host_b", "word": "Yes", "start_ms": 8600, "end_ms": 9200},
            {"id": "w_13", "speaker": "host_b", "word": "the", "start_ms": 9250, "end_ms": 9700},
            {"id": "w_14", "speaker": "host_b", "word": "trick.", "start_ms": 9750, "end_ms": 10500},
            # Clean wrap-up after 2.4s dead air (10.5s -> 14.5s = 4.0s gap):
            {"id": "w_15", "speaker": "host_b", "word": "See", "start_ms": 14500, "end_ms": 14900},
            {"id": "w_16", "speaker": "host_b", "word": "you", "start_ms": 14950, "end_ms": 15250},
            {"id": "w_17", "speaker": "host_b", "word": "soon!", "start_ms": 15300, "end_ms": 15800},
        ]
        sc["duration_samples"] = n_samp
        sc["words"] = words
        sc["aligned_stems_sig"] = schema.scene_stems_signature(pdir, sc)
        sc["sfx_cues"] = [
            {
                "cue_id": "sfx_01",
                "anchor_word_id": "w_15",
                "offset_ms": 0,
                "prompt": "Warm outro chime",
                "duration_s": 2.0,
                "gain_db": -12.0,
                "pan": 0.0,
                "loop": False,
                "muted": False,
                "file": f"scenes/{sid}/sfx_01.wav",
            }
        ]
        self.store.save(proj)

        # 1) Clause builder must keep Host A's overlapped sentence intact and detect the dead-air gap.
        seg = refine.build_scene_clauses(words, duration_ms=int(total_s * 1000))
        clauses = seg["clauses"]
        gaps = seg["gaps"]
        tangent_clause = next(c for c in clauses if "Student" in c["text"])
        loop_clauses = [c for c in clauses if "trick" in c["text"]]
        self.assertTrue(tangent_clause["overlaps_other"])
        self.assertEqual(len(loop_clauses), 2)
        self.assertGreaterEqual(len(gaps), 1)
        internal_gap = next(g for g in gaps if g["position"] == "internal")
        self.assertGreaterEqual(internal_gap["duration_ms"], 3000)

        # 2) Parser must auto-downgrade `delete_both` on Host B's overlapping tangent -> `mute_host(host_b)`!
        fake_llm_reply = json.dumps({
            "summary": "Muted off-topic overlap, cut repeated loop, and tightened dead air.",
            "cuts": [
                {
                    "action": "delete_both",
                    "clause_ids": [tangent_clause["clause_id"]],
                    "category": "hallucination",
                    "reason": "Off-topic tangent overlapping Host A.",
                },
                {
                    "action": "delete_both",
                    "clause_ids": [c["clause_id"] for c in loop_clauses],
                    "category": "repetition",
                    "reason": "Repeated takeaway loop.",
                },
                {
                    "action": "trim_silence",
                    "gap_id": internal_gap["gap_id"],
                    "keep_ms": 450,
                    "category": "dead_air",
                    "reason": "Tighten long silence.",
                },
            ],
        })
        parsed = refine.parse_refine_reply(fake_llm_reply, sc, seg)
        cuts = parsed["cuts"]
        self.assertEqual(len(cuts), 3)
        self.assertEqual(cuts[0]["action"], "mute_host")
        self.assertEqual(cuts[0]["speaker"], "host_b")
        self.assertEqual(cuts[1]["action"], "delete_both")
        self.assertEqual(cuts[2]["action"], "delete_both")
        self.assertEqual(cuts[2]["category"], "dead_air")

        # 3) Apply cuts: stems must shrink cleanly, stay sample-locked, mute Host B only on overlap, archive backup!
        meta = refine.apply_scene_cuts(proj, pdir, 0, cuts, summary=parsed["summary"])
        self.assertTrue(meta["backup_take_id"])
        self.assertEqual(meta["cuts_applied"], 3)
        self.assertEqual(meta["muted_spans"], 1)
        self.assertGreater(meta["removed_s"], 5.0)
        self.assertEqual(sc["take_history"][0]["label"], "Pre-cut raw")

        new_a = speakers.load_mono_24k(wav_a)
        new_b = speakers.load_mono_24k(wav_b)
        self.assertEqual(len(new_a), len(new_b))
        self.assertEqual(len(new_a), sc["duration_samples"])
        self.assertEqual(sc["duration_samples"] % schema.FRAME_SAMPLES, 0)
        self.assertLess(len(new_a), n_samp - int(5.0 * sr))

        # Around 4.3s–4.9s (where Host B was spot-muted), Host A must still have full voice energy while Host B is silent!
        chk_s0, chk_s1 = int(4.3 * sr), int(4.9 * sr)
        self.assertGreater(speakers.rms(new_a[chk_s0:chk_s1]), 0.12)
        self.assertLess(speakers.rms(new_b[chk_s0:chk_s1]), 0.005)

        # Words, transcript, aligned_stems_sig, and SFX anchor must stay synchronized!
        surviving_texts = [w["word"] for w in sc["words"]]
        self.assertIn("Welcome", surviving_texts)
        self.assertIn("billion", surviving_texts)
        self.assertIn("soon!", surviving_texts)
        self.assertNotIn("Student", surviving_texts)
        self.assertNotIn("trick.", surviving_texts)
        self.assertEqual(sc["aligned_stems_sig"], schema.scene_stems_signature(pdir, sc))
        self.assertIn("Welcome back everyone.", sc["render_transcript"]["host_a"])
        self.assertNotIn("Student", sc["render_transcript"]["host_b"])
        # SFX cue originally anchored to w_15 ("See") must now point to the remapped "See" word ID!
        see_word = next(w for w in sc["words"] if w["word"] == "See")
        self.assertEqual(sc["sfx_cues"][0]["anchor_word_id"], see_word["id"])
        self.assertLess(see_word["start_ms"], 10000)

        # 4) Undo via restore_scene_take cleanly restores original 16s stems.
        schema.restore_scene_take(proj, pdir, 0, meta["backup_take_id"])
        restored_a = speakers.load_mono_24k(wav_a)
        self.assertEqual(len(restored_a), n_samp)
        self.assertNotIn("last_refine", sc)

    def test_backend_native_beat_modes_enforced(self) -> None:
        # Haru always enforces `embed` (single unbroken session), even if stale JSON specifies `timed`.
        proj = self.store.create(example=True)
        proj["serving"]["backend"] = "haru_vllm"
        proj["serving"]["beat_mode"] = "timed"
        norm_haru = schema.normalize_project(proj)
        self.assertEqual(norm_haru["serving"]["beat_mode"], "embed")
        self.assertEqual(haru_serving.HaruServerConfig.from_project(proj).beat_mode, "embed")

        # AmphionLive always enforces `timed` (native mid-call `input.text`), even if stale JSON specifies `embed`.
        proj["serving"]["backend"] = "amphion_live"
        proj["serving"]["beat_mode"] = "embed"
        norm_amp = schema.normalize_project(proj)
        self.assertEqual(norm_amp["serving"]["beat_mode"], "timed")
        self.assertEqual(haru_serving.HaruServerConfig.from_project(proj).beat_mode, "timed")

        # Offline Haru chapter render always runs a single continuous session with all beats embedded.
        pid = norm_haru["project_id"]
        pdir = self.store.project_dir(pid)
        preset_wav = self.root / "haru_embed_preset.wav"
        preset_wav.write_bytes(_tone_wav_bytes(3.0, rate=24000, freq=220.0))
        sc = norm_haru["scenes"][0]
        sc["target_duration_s"] = 60
        sc["display_script"] = [
            {"speaker": "host_a", "cue": "Hook", "text": "Tease the 122B latency myth", "at_s": 0},
            {"speaker": "host_b", "cue": "Reveal", "text": "Only 10B active experts fire", "at_s": 20},
            {"speaker": "host_a", "cue": "Close", "text": "Wrap up single-GPU workstation takeaway", "at_s": 40},
        ]
        self.store.save(norm_haru)

        calls: list[dict[str, object]] = []

        def _fake_ws(cfg, **kwargs):
            calls.append(kwargs)
            n_s = 450 * schema.FRAME_SAMPLES  # 60.0 s
            arr = np.full(n_s, 0.05, dtype=np.float32)
            if isinstance(kwargs.get("meta_out"), dict):
                kwargs["meta_out"].update({
                    "hit_hard_cap": False,
                    "dead_air_stall": False,
                    "a_spoke_frames": 200,
                    "b_spoke_frames": 200,
                    "max_gap_s": 0.4,
                    "stop_reason": "natural_pause",
                })
            return arr, arr.copy()

        with (
            mock.patch("h3_app.podcast.haru_serving.resolve_preset_audio", return_value=preset_wav),
            mock.patch("h3_app.podcast.haru_serving._run_crosswired_websocket_scene", side_effect=_fake_ws),
        ):
            haru_serving.render_dual_stem_scene(
                norm_haru,
                pdir,
                0,
                _make_runtime(self.root),
                free_gpu=lambda: None,
                ensure_server_ready=False,
                auto_qc=False,
            )

        self.assertEqual(len(calls), 1, "Haru must render in one continuous session with embedded beats")
        self.assertIsNone(calls[0].get("timed_beats"))
        self.assertIn("Tease the 122B latency myth", calls[0]["card_a"]["instructions"])
        self.assertIn("Only 10B active experts fire", calls[0]["card_b"]["instructions"])


if __name__ == "__main__":
    unittest.main()
