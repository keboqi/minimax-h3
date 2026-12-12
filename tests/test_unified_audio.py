"""Unit and integration tests for Unified Audio (`h3_app/audio/`, `/audio/`, and `Breeze-TTS-2`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.audio import align as audio_align
from h3_app.audio import breeze_script
from h3_app.audio import breeze_tags
from h3_app.audio import library as audio_library
from h3_app.audio import pcm as audio_pcm
from h3_app.audio.serving import (
    BACKEND_COMFYUI,
    BACKEND_SGLANG_OMNI,
    BACKEND_VLLM_OMNI,
    BreezeServingSettings,
    ComfyBreezeServer,
    OmniBreezeServer,
    default_breeze_settings,
    load_breeze_settings,
    resolve_breeze_server,
    save_breeze_settings,
)
from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.workflows.breeze_tts2 import build_breeze_tts2_comfy_graph
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.audio import AudioPageServices, AudioPageState, install_audio_page


class BreezeTagsAndScriptAdapterTests(unittest.TestCase):
    def test_official_34_events_cover_english_and_simplified_chinese(self):
        self.assertEqual(len(breeze_tags.BREEZE_CANONICAL_EVENTS), 34)
        self.assertEqual(set(breeze_tags.BREEZE_TAGS_EN), set(breeze_tags.BREEZE_TAGS_ZH))
        for tag in breeze_tags.BREEZE_TAGS_EN.values():
            self.assertTrue(tag.startswith("(") and tag.endswith(")"), tag)
        for tag in breeze_tags.BREEZE_TAGS_ZH.values():
            self.assertTrue(tag.startswith("[") and tag.endswith("]"), tag)

    def test_normalize_tags_prevents_mixed_en_zh_syntax_and_strips_cleanly(self):
        en = breeze_tags.normalize_breeze_tags("Hello [叹气] world (laugh) and (clear throat)!", "en")
        self.assertEqual(en, "Hello (sighs) world (laughs) and (clears throat)!")
        self.assertEqual(breeze_tags.strip_breeze_tags(en), "Hello world and !")

        zh = breeze_tags.normalize_breeze_tags("没想到过了这么久 (sigh) 你还记得 [清嗓子] 我的声音。", "zh")
        self.assertEqual(zh, "没想到过了这么久 [叹气] 你还记得 [清嗓] 我的声音。")
        self.assertEqual(breeze_tags.strip_breeze_tags(zh), "没想到过了这么久 你还记得 我的声音。")

    def test_deterministic_and_llm_drama3_to_breeze_script_adaptation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            en_adapted = breeze_script.adapt_line_deterministic(
                " <behind_door> [hushed, uneasy] They cut channel four, [sighs] <whisper>do not answer.</whisper> <#0.6#>",
                line_id="0",
                speaker="Clara",
            )
            self.assertEqual(en_adapted.language, "en")
            self.assertIn("hushed, uneasy", en_adapted.instructions)
            self.assertIn("(sighs)", en_adapted.text)
            self.assertIn("(whispers)", en_adapted.text)
            self.assertNotIn("<behind_door>", en_adapted.text)
            self.assertNotIn("[hushed", en_adapted.text)

            zh_adapted = breeze_script.adapt_line_deterministic(
                "[压低声音，不安] 银行{yin2 hang2}信号断了，[叹气] <whisper>别回答。</whisper>",
                line_id="1",
                speaker="林克拉",
            )
            self.assertEqual(zh_adapted.language, "zh")
            self.assertIn("压低声音", zh_adapted.instructions)
            self.assertIn("银行信号断了", zh_adapted.text)
            self.assertIn("[叹气]", zh_adapted.text)
            self.assertIn("[耳语]", zh_adapted.text)
            self.assertNotIn("{yin2", zh_adapted.text)

            # LLM JSON mode + caching check
            fake_llm_reply = json.dumps({
                "items": [{
                    "id": "c1",
                    "language": "zh",
                    "instructions": "以紧张压低的语气轻声警告，带着克制的不安。",
                    "text": "第四频道失联了，[叹气] 千万别回应信标。",
                }]
            }, ensure_ascii=False)
            with patch("h3_app.audio.breeze_script.common.write_prompt", return_value=(fake_llm_reply, "Enhanced")) as mocked:
                first = breeze_script.adapt_drama3_lines_for_breeze(
                    [{"id": "c1", "speaker": "林克拉", "text": "[uneasy] 第四频道失联了，[sighs] 千万别回应信标。"}],
                    runtime=runtime,
                    writer_config={"gemini_api_key": "test-key"},
                )
                self.assertEqual(mocked.call_count, 1)
                self.assertEqual(first[0].source_mode, "llm")
                self.assertEqual(first[0].text, "第四频道失联了，[叹气] 千万别回应信标。")

                # Second call hits SHA-256 disk cache without calling LLM again
                second = breeze_script.adapt_drama3_lines_for_breeze(
                    [{"id": "c1", "speaker": "林克拉", "text": "[uneasy] 第四频道失联了，[sighs] 千万别回应信标。"}],
                    runtime=runtime,
                    writer_config={"gemini_api_key": "test-key"},
                )
                self.assertEqual(mocked.call_count, 1)
                self.assertEqual(second[0].source_mode, "cache")


class BreezeWorkflowAndServingTests(unittest.TestCase):
    def test_comfy_graph_switches_between_design_clone_and_direction(self):
        design_graph, save_id = build_breeze_tts2_comfy_graph(
            text="(sighs) Hello there.",
            instruction="Warm female alto narrator.",
        )
        self.assertEqual(design_graph["1"]["inputs"]["model"], "bf16 (best quality)")
        self.assertEqual(design_graph["3"]["class_type"], "BreezeTTS2VoiceDesign")
        self.assertEqual(design_graph[save_id]["class_type"], "SaveAudio")

        clone_graph, _ = build_breeze_tts2_comfy_graph(
            text="Hello there.",
            reference_audio="breeze_comfy/ref.wav",
            reference_transcript="Exact reference words.",
        )
        self.assertEqual(clone_graph["3"]["class_type"], "BreezeTTS2VoiceClone")

        dir_graph, _ = build_breeze_tts2_comfy_graph(
            text="(whispers) Keep quiet.",
            instruction="Whisper tensely.",
            reference_audio="breeze_comfy/ref.wav",
            reference_transcript="Exact reference words.",
        )
        self.assertEqual(dir_graph["3"]["class_type"], "BreezeTTS2VoiceDirection")

    def test_defaults_to_comfyui_and_bf16(self):
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("H3_BREEZE_")}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=True):
            root = Path(tmp)
            store = WorkspaceStore(root / "ws")
            defaults = default_breeze_settings()
            self.assertEqual(defaults.backend, BACKEND_COMFYUI)
            self.assertEqual(defaults.comfy_model, "breeze_tts2_bf16")
            self.assertEqual(BreezeServingSettings().backend, BACKEND_COMFYUI)
            self.assertEqual(BreezeServingSettings().comfy_model, "breeze_tts2_bf16")
            loaded = load_breeze_settings(store=store)
            self.assertEqual(loaded.backend, BACKEND_COMFYUI)
            self.assertEqual(loaded.comfy_model, "breeze_tts2_bf16")
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            server = resolve_breeze_server(runtime, loaded)
            self.assertIsInstance(server, ComfyBreezeServer)
            self.assertEqual(server.model_key, "breeze_tts2_bf16")

    def test_omni_payload_and_settings_roundtrip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkspaceStore(root / "ws")
            saved = save_breeze_settings(
                BreezeServingSettings(backend=BACKEND_SGLANG_OMNI, comfy_model="breeze_tts2_bf16", omni_port=8091),
                store=store,
            )
            loaded = load_breeze_settings(store=store)
            self.assertEqual(loaded, saved)
            self.assertEqual(loaded.backend_label, "SGLang-Omni")

            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            ref_wav = root / "ref.wav"
            audio_pcm.write_wav(np.zeros(2400, dtype=np.float32), 24000, ref_wav)
            srv = OmniBreezeServer(runtime, BreezeServingSettings(backend=BACKEND_VLLM_OMNI))
            payload = srv.payload(
                text="(laughs) Welcome back!",
                reference=ref_wav,
                transcript="Reference sample.",
                max_new_tokens=512,
                sampling={
                    "instructions": "Speak cheerfully.",
                    "guidance_scale": 2.5,
                    "temperature": 0.9,
                    "top_p": 0.95,
                    "top_k": 50,
                    "seed": 42,
                },
            )
            self.assertEqual(payload["model"], "BreezeBlue/Breeze-TTS-2")
            self.assertEqual(payload["instructions"], "Speak cheerfully.")
            self.assertEqual(payload["ref_text"], "Reference sample.")
            self.assertTrue(payload["ref_audio"].startswith("data:audio/wav;base64,"))
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(
                payload["extra_params"],
                {"guidance_scale": 2.5, "temperature": 0.9, "top_p": 0.95, "top_k": 50},
            )
            self.assertNotIn("guidance_scale", payload)

    def test_unsuccessful_omni_wake_leaves_server_asleep(self):
        from types import SimpleNamespace

        server = OmniBreezeServer(None, BreezeServingSettings(backend=BACKEND_VLLM_OMNI))
        server.sleeping = True
        with patch("requests.post", side_effect=[SimpleNamespace(status_code=404),
                                                 SimpleNamespace(status_code=503)]):
            self.assertFalse(server.wake())
            self.assertTrue(server.sleeping)
        with patch("requests.post", return_value=SimpleNamespace(status_code=200)) as post:
            self.assertTrue(server.wake())
            self.assertFalse(server.sleeping)
            urls = [call.args[0] for call in post.call_args_list]
            self.assertEqual(urls, [f"{server.base_url}/v1/omni/wakeup", f"{server.base_url}/resume"])

        # Tolerate /resume returning 404 (e.g. external non-dev endpoint), fail on 500.
        server.sleeping = True
        with patch("requests.post", side_effect=[SimpleNamespace(status_code=200),
                                                 SimpleNamespace(status_code=404)]):
            self.assertTrue(server.wake())
            self.assertFalse(server.sleeping)

        server.sleeping = True
        with patch("requests.post", side_effect=[SimpleNamespace(status_code=200),
                                                 SimpleNamespace(status_code=500)]):
            self.assertFalse(server.wake())
            self.assertTrue(server.sleeping)

    def test_breeze_provisioning_wired_into_requirements_setup_and_modal(self):
        import h3_requirements

        reqs = h3_requirements.BREEZE_OMNI_REQUIREMENTS
        self.assertTrue(any(r.startswith("vllm==") for r in reqs), reqs)
        self.assertTrue(
            any(r.startswith("vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@") for r in reqs),
            reqs,
        )
        self.assertFalse(any("huggingface-hub<2" in r or "<2" in r for r in reqs if "huggingface-hub" in r), reqs)

        root = Path(__file__).resolve().parents[1]
        setup_src = (root / "setup_h3.py").read_text(encoding="utf-8")
        self.assertIn("BREEZE_TTS2_COMFY_REPO", setup_src)
        self.assertIn("ComfyUI-Breeze-TTS-2", setup_src)

        modal_src = (root / "modal_h3.py").read_text(encoding="utf-8")
        self.assertIn("BREEZE_TTS2_COMFY_REPO", modal_src)
        self.assertIn("ComfyUI-Breeze-TTS-2", modal_src)
        self.assertIn("H3_VLLM_OMNI_VENV", modal_src)
        self.assertIn("H3_BREEZE_OMNI_VENV", modal_src)
        self.assertIn("vllm_omni_install_commands", modal_src)
        self.assertIn("VLLM_OMNI_TARGET_DEVICE=cuda", modal_src)

    def test_vllm_omni_install_cleans_legacy_haru_plugin_and_verifies_native_haru(self):
        import h3_requirements

        cmds = h3_requirements.vllm_omni_install_commands(Path("/opt/h3/vllm-omni-venv"))
        self.assertEqual(cmds[0][:2], ["uv", "venv"])
        self.assertEqual(cmds[1][:3], ["uv", "pip", "uninstall"])
        self.assertIn("haru-speech-vllm", cmds[1])
        self.assertIn("haru-speech", cmds[1])
        joined = " ".join(" ".join(c) for c in cmds)
        self.assertIn(f"vllm=={h3_requirements.VLLM_OMNI_VERSION}", joined)
        self.assertIn(f"vllm-omni @ git+{h3_requirements.VLLM_OMNI_REPO}@{h3_requirements.VLLM_OMNI_REF}", joined)
        self.assertNotIn("haru-speech-vllm @", joined)
        self.assertIn("find_spec('haru_vllm') is None", h3_requirements.VLLM_OMNI_SMOKE)
        self.assertIn("haru_122b_nvfp4.yaml", h3_requirements.VLLM_OMNI_SMOKE)
        self.assertIn("breeze_tts_2.yaml", h3_requirements.VLLM_OMNI_SMOKE)
        compile(h3_requirements.VLLM_OMNI_SMOKE, "<vllm-omni-smoke>", "exec")


class UnifiedAudioPageAndLibraryTests(unittest.TestCase):
    def test_audio_page_routes_voices_and_alignment_exports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            JOBS.store = store = WorkspaceStore(root / "state")
            self.addCleanup(setattr, JOBS, "store", prev_store)

            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            state = AudioPageState(
                AudioPageServices(
                    root=lambda: root / "pages",
                    runtime=lambda: runtime,
                    free_gpu=lambda: None,
                )
            )
            app = FastAPI()
            install_owner_cookie(app, store)
            install_audio_page(app, pages=state)
            client = TestClient(app)

            index_res = client.get("/audio/")
            self.assertEqual(index_res.status_code, 200)
            self.assertIn("Audio Studio", index_res.text)
            # Single-header unified shell: no nested /song/ iframe, no duplicate theme button, or leaked backend paths/venvs
            self.assertNotIn("<iframe", index_res.text)
            self.assertNotIn("btn-theme-toggle", index_res.text)
            self.assertNotIn("h3_app/audio", index_res.text)
            self.assertNotIn("-venv", index_res.text)
            self.assertNotIn(".h3-workspace", index_res.text)
            for required_id in (
                "runtime-popover",
                "runtime-breeze-controls",
                "runtime-drama3-controls",
                "runtime-info-controls",
                "tts-source-qwen",
                "tts-lang-select",
                "tts-drama3-params",
                "tts-qwen-script-tip",
                "tts-adapt-banner",
                "sm-use",
                "btn-sm-duck-toggle",
                "sm-duck-box",
                "al-word-inspector",
                "use-in-tray",
                "stage-empty",
            ):
                self.assertIn(required_id, index_res.text)

            css_res = client.get("/audio/app.css")
            self.assertEqual(css_res.status_code, 200)
            self.assertIn('html[data-framed="true"] .studio-shell { min-height: 0; }', css_res.text)

            kit_res = client.get("/page-common/audio_kit.js")
            self.assertEqual(kit_res.status_code, 200)
            self.assertIn("H3AudioKit", kit_res.text)
            self.assertIn("openMediaClipModal", kit_res.text)
            self.assertIn("bindWaveformBars", kit_res.text)
            self.assertIn("renderDrama3TagBar", kit_res.text)
            self.assertIn("wrapAtCursor", kit_res.text)

            boot = client.get("/audio/api/boot").json()
            self.assertEqual(boot["modes"], ["tts", "voice_design", "music", "sfx", "transcribe", "align"])
            self.assertEqual(client.post("/audio/api/state", json={"mode": "song"}).json()["mode"], "music")
            self.assertEqual(boot["state"]["voice_design"]["group"], "")
            self.assertEqual(len(boot["breeze_tags"]["en"]), 34)
            self.assertEqual(len(boot["qwen_languages"]), 11)
            self.assertIn("Japanese", boot["qwen_languages"])
            self.assertIn("backend_choices", boot["drama3_serving"])
            self.assertIn("sglang_models", boot["drama3_serving"])
            self.assertIn("comfy_models", boot["drama3_serving"])
            self.assertIn("experts_choices", boot["drama3_serving"])

            for kind in ("transcribe", "align"):
                response = client.post(f"/audio/api/{kind}", json={"source_path": "missing.wav"})
                self.assertEqual(response.status_code, 400)
                self.assertNotIn(kind, client.get("/audio/api/boot").json()["runs"])

            sample_wav = runtime.output_dir / "sample_voice.wav"
            audio_pcm.write_wav(np.linspace(-0.2, 0.2, 24000, dtype=np.float32), 24000, sample_wav)
            shared_svg = runtime.output_dir / "imported.svg"
            shared_svg.write_text("<svg/>", encoding="utf-8")
            for download in (False, True):
                response = client.get("/audio/api/file", params={"path": str(shared_svg), "download": download})
                self.assertEqual(response.status_code, 404)
            self.assertEqual(client.get("/audio/api/file", params={"path": str(sample_wav)}).status_code, 200)
            sliced = audio_pcm.read_wav_slice(sample_wav, 0.0, 0.1, target_rate=24000)
            self.assertEqual(len(sliced), 2400)

            save_res = client.post("/audio/api/voices/save", json={
                "name": "Clara Lin",
                "audio_path": str(sample_wav),
                "transcript": "Testing unified voice registry.",
                "description": "Calm documentary alto",
                "group": "Global",
            })
            self.assertEqual(save_res.status_code, 200)
            self.assertEqual(len(audio_library.list_voices(runtime)), 1)

            # Shared with Soundstage Voice Library: create group, update, copy, stream no-cache, and read via drama3.speakers
            from h3_app.soundstage import speakers as soundstage_speakers

            grp_res = client.post("/audio/api/voices/groups", json={"name": "Night Signal"})
            self.assertEqual(grp_res.status_code, 200)
            self.assertIn("Night Signal", soundstage_speakers.list_groups(runtime))

            clara_key = save_res.json()["saved"]["key"]
            upd_res = client.post("/audio/api/voices/update", json={
                "key": clara_key,
                "name": "Clara Lin",
                "description": "Grounded documentary alto",
                "transcript": "Testing unified voice registry.",
            })
            self.assertEqual(upd_res.status_code, 200)
            self.assertEqual(soundstage_speakers.load_speaker(clara_key, runtime).description, "Grounded documentary alto")

            copy_res = client.post("/audio/api/voices/copy", json={"key": clara_key, "group": "Night Signal"})
            self.assertEqual(copy_res.status_code, 200)
            self.assertEqual(len(soundstage_speakers.list_speakers(runtime, "Night Signal")), 1)

            voice_audio_res = client.get(f"/audio/api/voices/audio?key={clara_key}")
            self.assertEqual(voice_audio_res.status_code, 200)
            self.assertEqual(voice_audio_res.headers.get("cache-control"), "no-cache")

            del_grp_res = client.post("/audio/api/voices/groups/delete", json={"group": "Night Signal"})
            self.assertEqual(del_grp_res.status_code, 200)
            self.assertNotIn("Night Signal", soundstage_speakers.list_groups(runtime))

            srv_res = client.post("/audio/api/serving/breeze", json={"backend": BACKEND_COMFYUI, "sleep_mode": "off"})
            self.assertEqual(srv_res.status_code, 200)
            self.assertEqual(srv_res.json()["backend"], BACKEND_COMFYUI)
            self.assertEqual(srv_res.json()["sleep_mode"], "off")

            drama_srv_res = client.post(
                "/audio/api/serving/drama3",
                json={"backend": "comfyui", "comfy_experts": "in RAM"},
            )
            self.assertEqual(drama_srv_res.status_code, 200)
            self.assertEqual(drama_srv_res.json()["backend"], "comfyui")
            self.assertEqual(drama_srv_res.json()["comfy_experts"], "in RAM")

            upload_res = client.post(
                "/audio/api/upload",
                files={"file": ("clip.wav", sample_wav.read_bytes(), "audio/wav")},
            )
            self.assertEqual(upload_res.status_code, 200)
            uploaded = upload_res.json()
            stream_res = client.get(uploaded["url"])
            self.assertEqual(stream_res.status_code, 200)
            other_owner = TestClient(app)
            self.assertEqual(other_owner.get(uploaded["url"]).status_code, 404)
            denied = other_owner.post("/audio/api/voices/save", json={
                "name": "Private clip",
                "audio_path": uploaded["path"],
                "transcript": "Private recording.",
            })
            self.assertEqual(denied.status_code, 400)

            # Media clip listing returns uploaded & output clips without raw path entry
            media_res = client.get("/audio/api/media?kind=audio")
            self.assertEqual(media_res.status_code, 200)
            self.assertTrue(any(item["path"] == uploaded["path"] for item in media_res.json()["items"]))

            # Speaker-turn voice slicing from an uploaded clip
            slice_voice_res = client.post("/audio/api/voices/save", json={
                "name": "Speaker 1 Turn",
                "audio_path": uploaded["path"],
                "start": 0.1,
                "end": 0.8,
                "transcript": "Sliced turn words.",
                "group": "Cast",
            })
            self.assertEqual(slice_voice_res.status_code, 200)
            self.assertEqual(len(audio_library.list_voices(runtime)), 2)

            # Session take A/B tracking and cleanup
            owner_id = Path(uploaded["path"]).parent.parent.name
            takes_a = state.record_take(
                owner_id, kind="tts", title="Take 1", meta="Breeze-TTS-2", audio_path=sample_wav, duration_seconds=1.0,
            )
            takes_b = state.record_take(
                owner_id, kind="tts", title="Take 2", meta="Drama 3", audio_path=uploaded["path"], duration_seconds=1.0,
            )
            self.assertEqual(len(takes_b), 2)
            boot_after = client.get("/audio/api/boot").json()
            self.assertEqual(boot_after["state"]["ui"]["take_a"], takes_b[0]["id"])
            self.assertEqual(boot_after["state"]["ui"]["take_b"], takes_a[0]["id"])
            del_take = client.post("/audio/api/takes/delete", json={"id": takes_b[0]["id"]})
            self.assertEqual(del_take.status_code, 200)
            self.assertEqual(len(del_take.json()["recent_takes"]), 1)

            adapt_res = client.post(
                "/audio/api/breeze-adapt",
                json={"script": "Maya: [whispering] Hold still! [sighs]", "use_llm": False},
            )
            self.assertEqual(adapt_res.status_code, 200)
            self.assertIn("(sighs)", adapt_res.json()["items"][0]["text"])

            # Live word-boundary nudge reformatting endpoint
            fmt_res = client.post("/audio/api/align/format", json={
                "lines": [{
                    "speaker": "Speaker 1",
                    "text": "Signal locked",
                    "words": [
                        {"text": "Signal", "start": 1.02, "end": 1.48},
                        {"text": "locked", "start": 1.53, "end": 2.18},
                    ],
                }],
            })
            self.assertEqual(fmt_res.status_code, 200)
            self.assertIn("<00:00:01.530><c> locked</c>", fmt_res.json()["vtt"])
            self.assertIn("00:00:01,020 --> 00:00:02,180", fmt_res.json()["srt"])

            flat_res = client.post("/audio/api/align/format", json={
                "words": [{"text": "Signal", "start": 1.0254, "end": 1.03}, {"text": " "}],
            })
            self.assertEqual(flat_res.status_code, 200)
            flat_result = flat_res.json()
            self.assertEqual(flat_result["words"], [{"text": "Signal", "start": 1.025, "end": 1.045}])
            self.assertIn("00:00:01.025 --> 00:00:01.065\nSignal", flat_result["vtt"])
            self.assertIn("00:00:01,025 --> 00:00:01,065", flat_result["srt"])
            self.assertEqual(json.loads(flat_result["json"])["words"], flat_result["words"])

            vtt = audio_align.format_vtt([{
                "text": "Signal locked",
                "start": 1.0,
                "end": 2.2,
                "words": [
                    {"text": "Signal", "start": 1.0, "end": 1.5},
                    {"text": "locked", "start": 1.55, "end": 2.2},
                ],
            }])
            self.assertIn("<00:00:01.550><c> locked</c>", vtt)

    def test_cancel_targets_the_requested_owner_and_run(self):
        from unittest.mock import Mock
        from h3_ui.audio.run_routes import AudioRun, install_run_routes

        with TemporaryDirectory() as tmp:
            interrupt = Mock(return_value="Cancelled.")
            state = AudioPageState(AudioPageServices(
                root=lambda: Path(tmp), runtime=lambda: None, free_gpu=lambda: None,
                interrupt=interrupt,
            ))
            app = FastAPI()
            install_run_routes(app, state, "/audio/api")
            client = TestClient(app)
            old = AudioRun("owner", "tts")
            old.finished_at = 1.0
            active = AudioRun("owner", "tts")
            active.job_id = "active-job"
            state.runs["tts"].items.update({old.id: old, active.id: active})

            def cancel(kind, run):
                return client.post(f"/audio/api/runs/{kind}/{run.id}/interrupt")

            with patch("h3_ui.audio.run_routes.owner_of", return_value="different-owner"):
                self.assertEqual(cancel("tts", active).status_code, 404)
            with patch("h3_ui.audio.run_routes.owner_of", return_value="owner"):
                self.assertEqual(cancel("align", active).status_code, 404)
                self.assertEqual(cancel("tts", old).status_code, 200)
                interrupt.assert_not_called()
                self.assertEqual(cancel("tts", active).json()["message"], "Cancelled.")
                interrupt.assert_called_once()
                self.assertEqual(interrupt.call_args.kwargs, {"family": "audio_tts", "job_id": "active-job"})

    def test_synthesize_single_speech_adapts_sampling_and_language_per_model(self):
        from h3_app.audio import tts as audio_tts
        from h3_app.drama3.serving.speech import SpokenLine

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })

            # 1. Qwen3-TTS preserves all 11 explicit languages (e.g. Japanese, French)
            qwen_ref = root / "qwen_out.wav"
            audio_pcm.write_wav(np.zeros(2400, dtype=np.float32), 24000, qwen_ref)
            captured_qwen = {}

            def _fake_qwen(desc, text, lang, _rt, **_kw):
                captured_qwen["desc"] = desc
                captured_qwen["text"] = text
                captured_qwen["lang"] = lang
                return qwen_ref, text

            with patch("h3_app.audio.tts.qwen_voice_design.generate_reference", side_effect=_fake_qwen):
                res = audio_tts.synthesize_single_speech(
                    "こんにちは世界",
                    runtime,
                    engine=audio_tts.ENGINE_QWEN3_TTS,
                    instructions="Calm Japanese narrator",
                    language="Japanese",
                    align_output=False,
                    free_gpu=lambda: None,
                )
            self.assertEqual(captured_qwen["lang"], "Japanese")
            self.assertEqual(res.backend_label, "Qwen3-TTS 1.7B")

            # 2. Drama 3 on SGLang-Omni sends only temperature/top_p/top_k (no guidance_scale/instructions/seed)
            captured_drama = {}

            class _FakeDramaSglang:
                label = "SGLang-Omni"
                settings = object()  # non-None indicates SGLang-Omni

                def ready(self, *_a, **_kw):
                    return iter(())

                def speak(self, lines, *, sampling, **_kw):
                    captured_drama["lines"] = lines
                    captured_drama["sampling"] = dict(sampling)
                    yield [SpokenLine("single", b"", np.zeros(2400, dtype=np.float32), 44100, "")]

            with patch("h3_app.audio.tts.create_line_speaker", return_value=_FakeDramaSglang()):
                audio_tts.synthesize_single_speech(
                    "Channel four wakes up.",
                    runtime,
                    engine=audio_tts.ENGINE_DRAMA3,
                    instructions="hushed, uneasy",
                    guidance_scale=4.0,
                    temperature=1.0,
                    top_p=0.9,
                    top_k=0,
                    seed=123,
                    align_output=False,
                    free_gpu=lambda: None,
                )
            self.assertEqual(captured_drama["sampling"], {"temperature": 1.0, "top_p": 0.9, "top_k": 0})
            self.assertEqual(captured_drama["lines"][0][1], "[hushed, uneasy] Channel four wakes up.")

            # 3. Drama 3 on ComfyUI includes explicit seed when >= 0
            class _FakeDramaComfy(_FakeDramaSglang):
                label = "ComfyUI"
                settings = None

            with patch("h3_app.audio.tts.create_line_speaker", return_value=_FakeDramaComfy()):
                audio_tts.synthesize_single_speech(
                    "Channel four wakes up.",
                    runtime,
                    engine=audio_tts.ENGINE_DRAMA3,
                    temperature=0.7,
                    top_p=0.7,
                    top_k=30,
                    seed=42,
                    align_output=False,
                    free_gpu=lambda: None,
                )
            self.assertEqual(captured_drama["sampling"], {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "seed": 42})

    def test_audio_page_tts_and_voice_design_runs_complete_and_surface_errors(self):
        import time
        from h3_app.errors import H3Error
        from h3_app.jobs import CURRENT_JOB

        def _poll_until_done(client: TestClient, kind: str, run_id: str, timeout: float = 5.0) -> dict:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                res = client.get(f"/audio/api/runs/{kind}/{run_id}")
                self.assertEqual(res.status_code, 200)
                run = res.json()["run"]
                if not run["active"]:
                    return run
                time.sleep(0.02)
            self.fail(f"Run {kind}/{run_id} did not finish within {timeout}s")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            JOBS.store = store = WorkspaceStore(root / "state")
            self.addCleanup(setattr, JOBS, "store", prev_store)

            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            state = AudioPageState(
                AudioPageServices(
                    root=lambda: root / "pages",
                    runtime=lambda: runtime,
                    free_gpu=lambda: None,
                )
            )
            app = FastAPI()
            install_owner_cookie(app, store)
            install_audio_page(app, pages=state)
            client = TestClient(app)

            # Frontend polling must check !run.active rather than an absent run.done field.
            js_res = client.get("/audio/app.js")
            self.assertEqual(js_res.status_code, 200)
            self.assertIn("if (!run.active)", js_res.text)
            self.assertNotIn("if (run.done)", js_res.text)

            # Fake Breeze server producing a valid 1-second 24 kHz tone so both vLLM-Omni and ComfyUI paths run.
            tone = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 440, 24000, dtype=np.float32))).astype(np.float32)
            tone_wav = audio_pcm.encode_wav(tone, 24000)
            seen_jobs: list[tuple[str, str]] = []
            voice_seeds = set()

            class _FakeBreezeServer:
                label = "FakeBreeze"
                max_workers = 2
                take_engine_id = "fake:breeze"

                def ensure_ready(self, *_a, **_kw):
                    job = CURRENT_JOB.get()
                    if job is not None:
                        seen_jobs.append((job.family, job.id))

                def stage_reference(self, path):
                    return Path(path)

                def payload(self, **kwargs):
                    return kwargs

                def speech(self, payload):
                    if "seed" in payload["sampling"]:
                        voice_seeds.add(payload["sampling"]["seed"])
                    return tone_wav

            # 1. /audio/api/tts succeeds for Breeze-TTS-2 across both vLLM-Omni and ComfyUI settings.
            with patch("h3_app.audio.tts.resolve_breeze_server", return_value=_FakeBreezeServer()):
                for backend in (BACKEND_VLLM_OMNI, BACKEND_COMFYUI):
                    save_breeze_settings(BreezeServingSettings(backend=backend), store=store)
                    started = client.post("/audio/api/tts", json={
                        "engine": "breeze_tts2",
                        "text": "Hello from Breeze.",
                        "instructions": "Warm narrator.",
                        "language": "en",
                        "align_output": False,
                    })
                    self.assertEqual(started.status_code, 200)
                    run_id = started.json()["run"]["id"]
                    finished = _poll_until_done(client, "tts", run_id)
                    self.assertIsNone(finished["error"])
                    self.assertFalse(finished["active"])
                    self.assertTrue(finished["done"])
                    self.assertIsNotNone(finished["payload"])
                    self.assertEqual(finished["payload"]["engine"], "breeze_tts2")
                    audio_res = client.get(finished["payload"]["audio_url"])
                    self.assertEqual(audio_res.status_code, 200)

                # 2. /audio/api/voice-design succeeds for Breeze-TTS-2 and returns candidate takes.
                vd_started = client.post("/audio/api/voice-design", json={
                    "engine": "Breeze-TTS-2",
                    "description": "Warm documentary baritone.",
                    "preview_text": "Welcome back to Night Signal.",
                    "count": 2,
                })
                self.assertEqual(vd_started.status_code, 200)
                vd_done = _poll_until_done(client, "voice_design", vd_started.json()["run"]["id"])
                self.assertIsNone(vd_done["error"])
                self.assertFalse(vd_done["active"])
                self.assertTrue(vd_done["done"])
                cands = vd_done["payload"]["candidates"]
                self.assertEqual(len(cands), 2)
                self.assertEqual({c["seed"] for c in cands}, voice_seeds)
                self.assertTrue(all(c["audio_url"] for c in cands))
                self.assertEqual(client.get(cands[0]["audio_url"]).status_code, 200)
                # Voice Design auditions must not auto-save generated takes to Global or any group.
                self.assertEqual(client.get("/audio/api/voices").json()["voices"], [])

            self.assertIn("audio_tts", [fam for fam, _ in seen_jobs])
            self.assertIn("drama3_voice", [fam for fam, _ in seen_jobs])

            with patch("h3_app.audio.voice_design.drama3_vd.generate_drama3_references") as design:
                from h3_app.drama3.voice_design import DesignResult

                services = object()
                state.services = AudioPageServices(
                    root=lambda: root / "pages", runtime=lambda: runtime,
                    free_gpu=lambda: None, generation_services=lambda: services,
                )
                candidate = Path(vd_done["payload"]["candidates"][0]["audio_path"])
                design.return_value = iter([DesignResult(0, str(candidate), "Welcome.")])
                started = client.post("/audio/api/voice-design", json={
                    "engine": "Drama 3", "description": "A steady voice.", "preview_text": "Welcome.", "count": 1,
                })
                result = _poll_until_done(client, "voice_design", started.json()["run"]["id"])
                self.assertIsNone(result["error"])
                self.assertEqual(result["payload"]["candidates"][0]["engine"], "Drama 3")
                self.assertIs(design.call_args.args[3], services)

            with patch("h3_app.audio.music.mix_underscore_bed", return_value=candidate) as mix:
                started = client.post("/audio/api/music/duck", json={
                    "speech_path": str(candidate), "music_path": str(candidate), "volume_percent": 0,
                })
                result = _poll_until_done(client, "music_duck", started.json()["run"]["id"])
                self.assertIsNone(result["error"])
                self.assertEqual(mix.call_args.kwargs["volume_percent"], 0)
                self.assertEqual(client.get(result["payload"]["audio_url"]).status_code, 200)

            # 3. Backend errors settle cleanly (active=False, done=True) and preserve the error message.
            class _FailingBreezeServer(_FakeBreezeServer):
                def ensure_ready(self, *_a, **_kw):
                    raise H3Error("ComfyUI-Breeze-TTS-2 is not installed.")

            with patch("h3_app.audio.tts.resolve_breeze_server", return_value=_FailingBreezeServer()):
                failed_start = client.post("/audio/api/tts", json={
                    "engine": "breeze_tts2",
                    "text": "Hello from Breeze.",
                    "align_output": False,
                })
                self.assertEqual(failed_start.status_code, 200)
                failed_run = _poll_until_done(client, "tts", failed_start.json()["run"]["id"])
                self.assertFalse(failed_run["active"])
                self.assertTrue(failed_run["done"])
                self.assertEqual(failed_run["status"], "Stopped.")
                self.assertEqual(failed_run["error"], "ComfyUI-Breeze-TTS-2 is not installed.")


class AudioTranscribeBackendTests(unittest.TestCase):
    def test_alignment_refinement_updates_words_and_line_bounds(self):
        from types import SimpleNamespace

        from h3_app.dubbing import refinement

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.wav"
            source.touch()
            runtime = SimpleNamespace(generation_timeout=30)
            word = {"text": "Hello", "start": 0.2, "end": 0.8}
            refined = {**word, "start": 0.18, "end": 0.82}
            with patch.object(audio_pcm, "extract_mono_wav", return_value=source), \
                 patch.object(audio_pcm, "load_audio_file", return_value=np.ones(16000)), \
                 patch.object(audio_align.dub_tools, "models_dir", return_value=root), \
                 patch.object(audio_align.dub_tools, "run",
                              return_value={"words": [[word]], "languages": ["English"]}), \
                 patch.object(refinement, "refine", return_value=[{"words": [refined]}]) as refine:
                result = audio_align.align_audio_words(
                    source, "Hello", runtime, refine_boundaries=True, free_gpu=lambda: None,
                )
            self.assertEqual(refine.call_args.args[1][0]["language_code"], "en")
            self.assertTrue(result.refined)
            self.assertEqual(result.words, [refined])
            self.assertEqual(result.lines[0]["start"], refined["start"])
            self.assertEqual(result.lines[0]["end"], refined["end"])

    def test_diarization_and_separation_follow_worker_contracts(self):
        from types import SimpleNamespace

        from h3_app.audio import transcribe
        from h3_app.dubbing import moss, nemotron

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(output_dir=root)
            source = audio_pcm.write_wav(np.ones(16000, dtype=np.float32), 16000, root / "source.wav")
            turn = {"start": 0.1, "end": 0.8, "speaker": "S01"}
            word = {**turn, "text": "Hello"}

            def extract(_source, target, **_kwargs):
                target.write_bytes(source.read_bytes())
                return target

            def separate(op, payload, _runtime, **kwargs):
                self.assertEqual(op, "separate")
                self.assertEqual(payload["input"], str(source))
                self.assertEqual(payload["model"], "Fast (UVR-MDX-NET)")
                kwargs["report"]("Separating")
                out = Path(payload["output_dir"])
                return {stem: str(extract(source, out / f"{stem}.wav")) for stem in ("vocals", "backing")}

            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(transcribe.dub_tools, "run", side_effect=separate), \
                 patch.object(moss, "transcribe", return_value=[word]) as call_moss, \
                 patch.object(nemotron, "transcribe",
                              return_value={"segments": [{**turn, "source": "Hello"}], "words": [word]}) as call_nemotron:
                for engine in (transcribe.ASR_MOSS_DIARIZE, transcribe.ASR_NEMOTRON):
                    result = transcribe.transcribe_audio(
                        source, runtime, engine=engine, stem_separation="Fast (UVR-MDX-NET)", free_gpu=lambda: None,
                    )
                    self.assertEqual(result.text, "S01: Hello")
                    self.assertEqual(result.background_path.name, "backing.wav")
                    if engine == transcribe.ASR_NEMOTRON:
                        self.assertEqual(result.words, [word])
                for call in (call_moss, call_nemotron):
                    self.assertIs(call.call_args.args[0], runtime)
                    self.assertEqual(call.call_args.args[1].name, "vocals_16k.wav")
                    self.assertEqual(call.call_args.kwargs["duration"], 1)

    def test_qwen3_transcribe_normalizes_iso_language_codes(self):
        from types import SimpleNamespace

        from h3_app.audio import transcribe

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(output_dir=root)
            source = audio_pcm.write_wav(np.ones(16000, dtype=np.float32), 16000, root / "source.wav")
            payloads = []

            def extract(_source, target, **_kwargs):
                target.write_bytes(source.read_bytes())
                return target

            def fake_run(op, payload, _runtime, **_kwargs):
                self.assertEqual(op, "transcribe")
                payloads.append(dict(payload))
                return {
                    "segments": [{"start": 0.0, "end": 0.8, "text": "Hello"}],
                    "groups": [{"words": [{"text": "Hello", "start": 0.0, "end": 0.8}]}],
                    "language": payload.get("language") or "English",
                }

            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(transcribe.dub_tools, "run", side_effect=fake_run):
                for requested in ("en", "En", "zh", "ja", "auto", ""):
                    transcribe.transcribe_audio(source, runtime, language=requested, free_gpu=lambda: None)
            self.assertEqual([p["language"] for p in payloads], ["English", "English", "Chinese", "Japanese", None, None])

    def test_voice_isolator_stem_mode_in_transcribe_and_worker(self):
        import sys
        import types
        from types import SimpleNamespace

        from h3_app.audio import transcribe
        from h3_app.dubbing import tools_worker

        mode = tools_worker.VOICE_ISOLATOR_MODEL
        self.assertIn((mode, mode), transcribe.STEM_MODES)
        self.assertNotIn(mode, tools_worker.SEPARATOR_MODELS)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(output_dir=root)
            t = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
            source = audio_pcm.write_wav(np.sin(2.0 * np.pi * 440.0 * t) * 0.25, 16000, root / "noisy.wav")

            def extract(_source, target, **_kwargs):
                target.write_bytes(source.read_bytes())
                return target

            seen_reports: list[str] = []

            def fake_run(op, payload, _runtime, **kwargs):
                if op == "separate":
                    self.assertEqual(payload["model"], mode)
                    out = Path(payload["output_dir"])
                    return {stem: str(extract(source, out / f"{stem}.wav")) for stem in ("vocals", "backing")}
                self.assertEqual(op, "transcribe")
                self.assertEqual(Path(payload["audio"]).name, "vocals_16k.wav")
                return {
                    "segments": [{"start": 0.0, "end": 0.8, "text": "Clean speech"}],
                    "groups": [{"words": [{"text": "Clean", "start": 0.0, "end": 0.4}]}],
                    "language": "English",
                }

            with patch.object(audio_pcm, "extract_mono_wav", side_effect=extract), \
                 patch.object(transcribe.dub_tools, "run", side_effect=fake_run):
                result = transcribe.transcribe_audio(
                    source,
                    runtime,
                    stem_separation=mode,
                    free_gpu=lambda: None,
                    report=seen_reports.append,
                )
            self.assertEqual(result.text, "Clean speech")
            self.assertEqual(result.vocals_path.name, "vocals.wav")
            self.assertEqual(result.background_path.name, "backing.wav")
            self.assertTrue(any("Inworld Voice Isolator" in msg for msg in seen_reports))

            # Verify DubToolsWorker.separate (Voice Isolator mode) and isolate_voice ops directly.
            class FakeTensor:
                def __init__(self, arr):
                    self._arr = np.asarray(arr, dtype=np.float32)

                def numel(self):
                    return int(self._arr.size)

                def numpy(self):
                    return self._arr

                def to(self, **_kwargs):
                    return self

                @property
                def dtype(self):
                    return self._arr.dtype

                @property
                def device(self):
                    return "cpu"

                def __getitem__(self, item):
                    return FakeTensor(self._arr[item])

                def __sub__(self, other):
                    return FakeTensor(self._arr - other._arr)

            saved_files: list[tuple[str, int, str]] = []
            isolated_calls: list[tuple[int, int]] = []

            class FakeVoiceIsolator:
                def __init__(self, repo, device=None, precision=None, mode="offline"):
                    self.repo = repo
                    self.device = device
                    self.precision = precision
                    self.mode = mode

                def isolate(self, wav, sample_rate, output_sample_rate=None):
                    isolated_calls.append((sample_rate, output_sample_rate or sample_rate))
                    return FakeTensor(wav.numpy() * 0.6)

            fake_vi = types.ModuleType("inworld.voice_isolation")
            fake_vi.VoiceIsolator = FakeVoiceIsolator
            fake_vi.resample = lambda wav, src_sr, dst_sr: FakeTensor(
                np.interp(
                    np.linspace(0, max(1, wav.numel() - 1), int(round(wav.numel() * dst_sr / src_sr))),
                    np.arange(wav.numel()),
                    wav.numpy(),
                )
            )
            fake_vi.save_audio = lambda path, wav, sr, subtype="PCM_16": (
                saved_files.append((str(path), int(sr), subtype)),
                audio_pcm.write_wav(wav.numpy(), int(sr), Path(path)),
            )
            fake_inworld = types.ModuleType("inworld")
            fake_inworld.voice_isolation = fake_vi

            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False, empty_cache=lambda: None),
                from_numpy=lambda arr: FakeTensor(arr),
            )
            worker = tools_worker.Worker(root / "models")
            short_clip = audio_pcm.write_wav(np.ones(400, dtype=np.float32) * 0.2, 16000, root / "short.wav")
            silent_clip = audio_pcm.write_wav(np.zeros(16000, dtype=np.float32), 16000, root / "silent.wav")
            ref_out_ok = root / "out" / "clean.wav"
            ref_out_short = root / "out" / "short_clean.wav"
            ref_out_silent = root / "out" / "silent_clean.wav"

            def load_wav_tensor(path: str):
                import wave

                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                return FakeTensor(pcm), sr

            with patch.dict(sys.modules, {"inworld": fake_inworld, "inworld.voice_isolation": fake_vi}), \
                 patch.object(worker, "torch", return_value=fake_torch), \
                 patch.object(worker, "_load_mono_for_isolator", side_effect=load_wav_tensor):
                stems = worker.handle({"op": "separate", "input": str(source), "output_dir": str(root / "stems"), "model": mode})
                self.assertTrue(Path(stems["vocals"]).is_file())
                self.assertTrue(Path(stems["backing"]).is_file())

                batch = worker.handle({
                    "op": "isolate_voice",
                    "clips": [
                        {"input": str(source), "output": str(ref_out_ok)},
                        {"input": str(short_clip), "output": str(ref_out_short)},
                        {"input": str(silent_clip), "output": str(ref_out_silent)},
                    ],
                })
                self.assertEqual(batch["outputs"], [str(ref_out_ok), None, None])
                self.assertTrue(ref_out_ok.is_file())
                self.assertFalse(ref_out_short.is_file())
                self.assertFalse(ref_out_silent.is_file())
                self.assertEqual(isolated_calls, [(48000, 48000), (48000, 48000)])
                self.assertTrue(all(sr == 48000 and subtype == "PCM_16" for _, sr, subtype in saved_files))

                fail_dst = root / "out" / "failed_atomic.wav"
                with patch.object(fake_vi, "save_audio", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        worker.handle({"op": "isolate_voice", "clips": [{"input": str(source), "output": str(fail_dst)}]})
                self.assertFalse(fail_dst.exists())
                self.assertEqual(list(fail_dst.parent.glob("*.tmp.wav")), [])


class TranscriptTranslationTests(unittest.TestCase):
    def test_translate_transcript_and_subtitle_layouts(self):
        from h3_app.audio import translate as audio_translate
        from h3_app.errors import H3Error

        lines = [
            {
                "speaker": "Speaker 1",
                "start": 0.0,
                "end": 1.4,
                "text": "Hello world.",
                "words": [
                    {"text": "Hello", "start": 0.0, "end": 0.6},
                    {"text": "world.", "start": 0.7, "end": 1.4},
                ],
            },
            {
                "speaker": "Speaker 2",
                "start": 1.6,
                "end": 3.0,
                "text": "Good night.",
                "words": [
                    {"text": "Good", "start": 1.6, "end": 2.1},
                    {"text": "night.", "start": 2.2, "end": 3.0},
                ],
            },
        ]
        with patch.object(
            audio_translate.Translation,
            "translate",
            return_value=["你好世界。", "晚安。"],
        ):
            res = audio_translate.translate_transcript(
                lines=lines,
                target_language="Chinese",
                translator=audio_translate.TRANSLATOR_LLM,
            )
        self.assertEqual(res.target_language, "Chinese")
        self.assertEqual(len(res.lines), 2)
        self.assertEqual(res.lines[0]["translation"], "你好世界。")
        self.assertEqual(res.translated_text, "Speaker 1: 你好世界。\nSpeaker 2: 晚安。")

        exports = audio_align.format_subtitle_exports(res.lines, include_word_tags=True)
        self.assertIn("Hello world.", exports["original"]["srt"])
        self.assertNotIn("你好世界。", exports["original"]["srt"])
        self.assertIn("Hello world.\n你好世界。", exports["bilingual"]["srt"])
        self.assertIn("你好世界。", exports["translated"]["srt"])
        self.assertNotIn("Hello world.", exports["translated"]["srt"])
        self.assertIn("<00:00:00.700><c> world.</c>\n你好世界。", exports["bilingual"]["vtt"])
        self.assertNotIn("<c>", exports["translated"]["vtt"])

        edited = audio_align.format_edited_alignment({"lines": res.lines})
        self.assertEqual(edited["lines"][0]["translation"], "你好世界。")
        self.assertIn("bilingual", edited["layout_exports"])

        with self.assertRaises(H3Error):
            audio_translate.translate_transcript(text="", target_language="Chinese", translator="llm")
        with self.assertRaises(H3Error):
            audio_translate.translate_transcript(text="Hello", target_language="Klingon", translator="llm")

    def test_audio_translate_route_and_shared_subtitle_kit(self):
        import time
        from h3_app.audio import translate as audio_translate

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            JOBS.store = store = WorkspaceStore(root / "workspace")
            self.addCleanup(setattr, JOBS, "store", prev_store)
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "gradio_out"),
            })
            app = FastAPI()
            install_owner_cookie(app, store)
            pages = AudioPageState(AudioPageServices(
                root=lambda: root / "audio_state",
                runtime=lambda: runtime,
                free_gpu=lambda: None,
            ))
            install_audio_page(app, pages=pages)
            client = TestClient(app)

            kit_res = client.get("/page-common/subtitle_kit.js")
            self.assertEqual(kit_res.status_code, 200)
            self.assertIn("H3SubtitleKit", kit_res.text)
            self.assertIn("renderTranslatorPicker", kit_res.text)
            self.assertIn("renderLayoutPicker", kit_res.text)

            index_res = client.get("/audio/")
            for required_id in (
                "an-translate-card",
                "an-translate-lang",
                "an-translator-picker",
                "btn-an-translate",
                "an-export-layout-picker",
                "an-translation-box",
            ):
                self.assertIn(required_id, index_res.text)

            boot = client.get("/audio/api/boot").json()
            self.assertIn("Chinese", boot["translation_languages"])
            self.assertTrue(any(t["key"] == "hymt" for t in boot["translation_translators"]))
            self.assertTrue(len(boot["translation_models"]) >= 1)

            bad_empty = client.post("/audio/api/translate", json={"target_language": "Chinese", "translator": "llm", "text": ""})
            self.assertEqual(bad_empty.status_code, 400)
            bad_lang = client.post("/audio/api/translate", json={"target_language": "InvalidLang", "translator": "llm", "text": "Hi"})
            self.assertEqual(bad_lang.status_code, 400)
            self.assertNotIn("translate", client.get("/audio/api/boot").json()["runs"])

            with patch.object(audio_translate.Translation, "translate", return_value=["你好"]):
                started = client.post("/audio/api/translate", json={
                    "mode": "transcribe",
                    "target_language": "Chinese",
                    "translator": "llm",
                    "lines": [{"speaker": "Alice", "start": 0.0, "end": 1.2, "text": "Hello"}],
                })
                self.assertEqual(started.status_code, 200)
                run_id = started.json()["run"]["id"]
                payload = None
                for _ in range(50):
                    poll = client.get(f"/audio/api/runs/translate/{run_id}").json()["run"]
                    if poll["done"]:
                        self.assertIsNone(poll.get("error"))
                        payload = poll["payload"]
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(payload)
                self.assertEqual(payload["target_language"], "Chinese")
                self.assertEqual(payload["translated_text"], "Alice: 你好")
                self.assertIn("Hello\n你好", payload["layout_exports"]["bilingual"]["srt"])


def test_translation_lines_take_precedence_over_fallback_text():
    from h3_app.audio.translate import normalize_input_lines

    assert normalize_input_lines([{"text": " line ", "speaker": "A"}], "ignored") == [
        {"text": "line", "speaker": "A"}
    ]
    assert normalize_input_lines([{"text": " "}], " one\n two ") == [{"text": "one"}, {"text": "two"}]


if __name__ == "__main__":
    unittest.main()
