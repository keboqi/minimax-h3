"""Unit and FastAPI integration tests for standalone Podcast Mode (`/podcast/`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.audio.transcribe import TranscriptionResult
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.podcast import haru_serving, live, planner, post, schema, speakers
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
        self.assertEqual(proj["scenes"][0]["target_duration_s"], 60)
        self.assertEqual(proj["scenes"][0]["sfx_cues"], [])
        self.assertEqual(proj["scenes"][0]["words"], [])
        self.assertEqual(tl_before["scenes"][0]["duration_samples"], 1440000)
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

        # Verify haru_vllm install commands & automatic deploy config selection for both NVFP4 and 4B.
        cmds = haru_serving._haru_vllm_install_commands(self.root / "venv")
        joined = " ".join(" ".join(c) for c in cmds)
        self.assertIn("vllm==0.32.0", joined)
        self.assertIn("vllm-omni==0.32.0", joined)
        self.assertIn("#subdirectory=haru", joined)
        self.assertIn("#subdirectory=haru_vllm", joined)
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-122B-A10B-Preview-NVFP4"), "haru_122b_nvfp4")
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-4B"), "haru")
        self.assertEqual(haru_serving.select_deploy_config_name("higurashi-ai/Haru-122B-A10B-Preview"), "haru_122b")
        serve_cmd = haru_serving._vllm_serve_command("/venv/bin/vllm", "/models/haru", "/cfg/haru_122b_nvfp4.yaml", 8098)
        self.assertIn("--stage-init-timeout", serve_cmd)
        self.assertIn("--init-timeout", serve_cmd)
        self.assertIn("1800", serve_cmd)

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
        self.assertGreater(socks[0].sent[0]["session"]["extra_body"]["eop_bias"], 0.0)
        self.assertFalse(socks[1].sent[0]["session"]["extra_body"]["speak_first"])
        self.assertEqual(socks[1].sent[0]["session"]["extra_body"]["eop_bias"], 0.0)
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

        # Managed local haru_vllm sleep() must stop() directly (never hit vLLM-Omni 0.32's broken /sleep endpoint),
        # and dead Stage-0 replica errors must stop the orphaned server and attach the log tail.
        log_file = self.root / "haru-stage0-crash.log"
        log_file.write_text("INFO starting\nCUDA out of memory in stage 0\n", encoding="utf-8")
        srv = haru_serving.ManagedHaruServer(self.runtime, cfg)
        srv.log_path = log_file
        stopped_calls = {"n": 0}
        srv.running = lambda: True  # type: ignore[method-assign]
        srv.stop = lambda: stopped_calls.__setitem__("n", stopped_calls["n"] + 1)  # type: ignore[method-assign]
        with mock.patch("h3_app.podcast.haru_serving.requests.post") as mock_post:
            self.assertTrue(srv.sleep())
            mock_post.assert_not_called()
        self.assertEqual(stopped_calls["n"], 1)

        prev_srv = haru_serving._HARU_SERVER
        try:
            haru_serving._HARU_SERVER = srv
            err_text = haru_serving._format_realtime_error("host_a", "stage 0 has no live replica")
        finally:
            haru_serving._HARU_SERVER = prev_srv
        self.assertEqual(stopped_calls["n"], 2)
        self.assertIn("Stopped the orphaned haru_vllm frontend", err_text)
        self.assertIn("CUDA out of memory in stage 0", err_text)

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
                page.wait_for_function("document.querySelectorAll('#writer-gemini-model option').length > 0")
                models = page.eval_on_selector_all("#writer-gemini-model option", "els => els.map(e => e.value)")
                self.assertGreaterEqual(len(models), 1)

                # Verify global dark/light setting sync via localStorage & ?__theme.
                page.goto(f"http://127.0.0.1:{port}/podcast/?__theme=dark", wait_until="networkidle")
                self.assertEqual(page.evaluate("document.documentElement.dataset.theme"), "dark")
                page.goto(f"http://127.0.0.1:{port}/podcast/?__theme=light", wait_until="networkidle")
                self.assertEqual(page.evaluate("document.documentElement.dataset.theme"), "light")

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
        # Anti-loop pivot must elevate temperature, flip speak_first, and inject avoid/nudge instructions.
        self.assertAlmostEqual(loop_updates[2]["temperature"], live.LIVE_ANTI_LOOP_TEMPERATURE, places=2)
        self.assertFalse(loop_updates[2]["extra_body"]["speak_first"])
        self.assertTrue(loop_updates[3]["extra_body"]["speak_first"])
        self.assertIn("Do NOT repeat", loop_updates[2]["instructions"])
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
        for sc in zh["scenes"]:
            self.assertTrue(sc["haru_cues"]["situation_a"])
            self.assertTrue(sc["haru_cues"]["situation_b"])
            self.assertGreaterEqual(len(sc["display_script"]), 3)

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
        self.assertIn("You speak first immediately", card_a0["instructions"])
        self.assertIn("Let Alex speak first", card_b0["instructions"])
        self.assertIn("Chapter 1/4", card_a0["instructions"])
        self.assertIn("1. [YOU · Warm show intro", card_a0["instructions"])
        self.assertIn("2. [Maya · Chuckle + 10B active MoE reveal]", card_a0["instructions"])
        self.assertIn("1. [Alex · Warm show intro", card_b0["instructions"])
        self.assertIn("2. [YOU · Chuckle + 10B active MoE reveal]", card_b0["instructions"])

        # Middle chapter forbids re-introducing the podcast and carries previous chapter summary.
        card_a1, card_b1, _ = speakers.compile_scene_cards(en_proj, 1)
        self.assertIn("do NOT re-introduce", card_a1["instructions"])
        self.assertIn("NVFP4 really keeps 122B", card_a1["instructions"])
        self.assertIn("You speak first immediately", card_b1["instructions"])

        # Closing chapter instructs wrap-up / sign-off; Chinese cards localize all new direction blocks.
        card_a3, _, _ = speakers.compile_scene_cards(en_proj, 3)
        self.assertIn("Final chapter", card_a3["instructions"])
        zh_proj = schema.example_project_payload(language="zh")
        zh_a1, zh_b1, zh_lang = speakers.compile_scene_cards(zh_proj, 1)
        self.assertEqual(zh_lang, "zh")
        self.assertIn("绝对不要重新欢迎听众", zh_a1["instructions"])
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


if __name__ == "__main__":
    unittest.main()
