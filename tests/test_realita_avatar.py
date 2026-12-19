"""Tests for SenseNova-Realita V1.0 Avatar integration alongside Vidu S3."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.errors import H3Error
from h3_app.workflows.realita import (
    MODE_REF2VA,
    MODE_REFA2V,
    MODE_REFA2VA,
    REALITA_MODEL_FILENAME,
    REALITA_MODEL_KEY,
    REALITA_SHIFT_AUDIO,
    REALITA_SHIFT_VIDEO,
    build_motion_prompt_rows,
    build_realita_graph,
    compute_realita_canvas,
    snap_realita_frames,
)
from h3_models import MODEL_SPECS, SENSENOVA_REALITA_REPO, SENSENOVA_REALITA_REVISION
from h3_node_patches import _parse_unified_diff_hunks, _patch_comfy_realita_source, _REALITA_STREAMING_DIFF
from h3_ui.avatar import AvatarPageServices, install_avatar_page


def _nodes_by_class(graph: dict, class_type: str) -> list[dict]:
    return [node for node in graph.values() if node.get("class_type") == class_type]


class TestRealitaModelAndPatch(unittest.TestCase):
    def test_model_spec_registered(self):
        spec = MODEL_SPECS[REALITA_MODEL_KEY]
        self.assertEqual(spec.repo_id, SENSENOVA_REALITA_REPO)
        self.assertEqual(spec.revision, SENSENOVA_REALITA_REVISION)
        self.assertEqual(spec.folder, "diffusion_models")
        self.assertEqual(spec.local_name, REALITA_MODEL_FILENAME)
        self.assertEqual(
            spec.expected_sha256,
            "98abf2489c2b8ec98592bf93378e885cdb255dfdb3d2b7dea45e70bdcb5bb8f7",
        )

    def test_comfy_realita_patch_parsers_and_idempotency(self):
        hunks = _parse_unified_diff_hunks(_REALITA_STREAMING_DIFF)
        self.assertEqual(
            set(hunks.keys()),
            {
                "comfy/ldm/minimax/model.py",
                "comfy/model_base.py",
                "comfy_extras/nodes_minimax_h3.py",
            },
        )
        # Hunk 0 includes the ComfyUI 3345662d eager backend import context.
        minimax_hunk0_old, minimax_hunk0_new = hunks["comfy/ldm/minimax/model.py"][0]
        self.assertIn("from comfy_kitchen.backends import eager", minimax_hunk0_old)
        patched_h0, h0_changed = _patch_comfy_realita_source(
            "comfy/ldm/minimax/model.py",
            minimax_hunk0_old,
            [(minimax_hunk0_old, minimax_hunk0_new)],
        )
        self.assertTrue(h0_changed)
        self.assertIn("import comfy.memory_management", patched_h0)
        # Already-upstream source is a clean no-op
        src, changed = _patch_comfy_realita_source(
            "comfy_extras/nodes_minimax_h3.py",
            "class MiniMaxH3MotionPrompts(io.ComfyNode):\nclass SamplerMiniMaxH3Streaming(io.ComfyNode):\n",
            hunks["comfy_extras/nodes_minimax_h3.py"],
        )
        self.assertFalse(changed)
        # Unexpected source fails closed
        with self.assertRaises(RuntimeError):
            _patch_comfy_realita_source(
                "comfy/model_base.py",
                "unexpected upstream file",
                hunks["comfy/model_base.py"],
            )


class TestRealitaWorkflow(unittest.TestCase):
    def test_snap_frames_and_canvas(self):
        for dur in (1.0, 4.0, 10.0, 30.0):
            frames = snap_realita_frames(dur)
            self.assertEqual((frames - 5) % 17, 0)
            self.assertGreaterEqual(frames, 5)
            self.assertLessEqual(frames, 3592)

        w, h = compute_realita_canvas("544", (1080, 1920))
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertLess(w, h)

        w2, h2 = compute_realita_canvas("768", (1920, 1080))
        self.assertEqual(w2 % 32, 0)
        self.assertEqual(h2 % 32, 0)
        self.assertGreater(w2, h2)

    def test_motion_prompt_rows_alignment(self):
        rows = build_motion_prompt_rows([
            {"time_range": [0.0, 3.5], "prompt": "Smiles warmly and waves"},
            {"time_range": [3.5, 7.0], "prompt": ""},
            {"time_range": [7.0, 10.5], "prompt": "Nods thoughtfully"},
        ])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["frames"] % 17, 0)
            self.assertGreaterEqual(row["frames"], 17)

    def test_build_refa2v_graph(self):
        graph = build_realita_graph(
            portrait_image="realita/portrait.png",
            global_prompt="Warm studio host",
            motion_prompts=[{"prompt": "Waves at camera", "frames": 85}],
            mode=MODE_REFA2V,
            driving_audio="realita/speech.wav",
            width=544,
            height=960,
            frames=243,
            seed=7,
            text_encoder_name="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            video_vae_name="minimax_h3_video_vae_fp16.safetensors",
            audio_vae_name="minimax_h3_audio_vae_fp32.safetensors",
            available_nodes={"H3SaveVideoNVENC", "MiniMaxH3ChunkFeedForward"},
        )
        shift = _nodes_by_class(graph, "MiniMaxH3SigmaShift")[0]["inputs"]
        self.assertEqual(shift["shift_video"], REALITA_SHIFT_VIDEO)
        self.assertEqual(shift["shift_audio"], REALITA_SHIFT_AUDIO)

        sched = _nodes_by_class(graph, "BasicScheduler")[0]["inputs"]
        self.assertEqual(sched["scheduler"], "simple")
        self.assertEqual(sched["steps"], 4)

        self.assertEqual(len(_nodes_by_class(graph, "SamplerMiniMaxH3Streaming")), 1)
        self.assertEqual(len(_nodes_by_class(graph, "H3SourceAudioLatent")), 1)
        self.assertEqual(len(_nodes_by_class(graph, "VAEDecodeAudio")), 0)

        motion = _nodes_by_class(graph, "MiniMaxH3MotionPrompts")[0]["inputs"]
        self.assertEqual(motion["motion_prompts.0.prompt"], "Waves at camera")
        self.assertEqual(motion["motion_prompts.0.frames"], 85)

        ref = _nodes_by_class(graph, "MiniMaxH3ReferenceToVideo")[0]["inputs"]
        self.assertIn("<Picture 1>", ref["prompt"])
        self.assertIn("ref_images.ref_image_0", ref)

    def test_build_refa2va_and_ref2va_graphs(self):
        g_voice = build_realita_graph(
            portrait_image="realita/portrait.png",
            global_prompt="Speaks excitedly",
            mode=MODE_REFA2VA,
            reference_audio="realita/voice.wav",
            text_encoder_name="te.safetensors",
            video_vae_name="vvae.safetensors",
            audio_vae_name="avae.safetensors",
        )
        ref_inputs = _nodes_by_class(g_voice, "MiniMaxH3ReferenceToVideo")[0]["inputs"]
        self.assertIn("ref_audios.ref_audio_0", ref_inputs)
        self.assertIn("<Audio 1>", ref_inputs["prompt"])
        self.assertEqual(len(_nodes_by_class(g_voice, "H3SourceAudioLatent")), 0)
        self.assertEqual(len(_nodes_by_class(g_voice, "VAEDecodeAudio")), 1)

        g_text = build_realita_graph(
            portrait_image="realita/portrait.png",
            global_prompt="Introduces the product",
            mode=MODE_REF2VA,
            text_encoder_name="te.safetensors",
            video_vae_name="vvae.safetensors",
            audio_vae_name="avae.safetensors",
        )
        self.assertEqual(len(_nodes_by_class(g_text, "LoadAudio")), 0)
        self.assertEqual(len(_nodes_by_class(g_text, "VAEDecodeAudio")), 1)

    def test_missing_audio_raises(self):
        with self.assertRaises(H3Error):
            build_realita_graph(
                portrait_image="p.png",
                global_prompt="hi",
                mode=MODE_REFA2V,
                driving_audio=None,
                text_encoder_name="te.safetensors",
                video_vae_name="vvae.safetensors",
                audio_vae_name="avae.safetensors",
            )


class TestAvatarRealitaApi(unittest.TestCase):
    def test_boot_and_realita_ref2va_generation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = Mock()
            runtime.script_dir = root
            runtime.comfy_url = "http://127.0.0.1:8188"
            runtime.comfy_dir = root / "ComfyUI"
            runtime.input_dir = root / "input"
            runtime.output_dir = root / "output"
            runtime.outputs_dir = root / "outputs"
            runtime.generation_timeout = 60
            for d in (runtime.comfy_dir, runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
                d.mkdir(parents=True, exist_ok=True)
            portrait = runtime.input_dir / "hero.png"
            portrait.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

            from h3_app.jobs import JOBS
            from h3_app.workspace_store import WorkspaceStore, install_owner_cookie

            app = FastAPI()
            store = WorkspaceStore(runtime.outputs_dir / ".h3-workspace")
            previous_store = JOBS.store
            JOBS.store = store
            self.addCleanup(setattr, JOBS, "store", previous_store)
            install_owner_cookie(app, store)
            services = AvatarPageServices(
                runtime=lambda: runtime,
                free_gpu=lambda: None,
                gpu=True,
            )
            install_avatar_page(app, services=services)
            client = TestClient(app)

            boot = client.get("/avatar/api/boot").json()
            engine_ids = [e["id"] for e in boot["engines"]]
            self.assertEqual(engine_ids, ["vidu_s3", "sensenova_realita"])
            self.assertEqual(boot["realita"]["default_mode"], "refa2v")

            created = client.post("/avatar/api/projects", json={
                "name": "Realita Test",
                "engine": "sensenova_realita",
                "realita_mode": "ref2va",
                "realita_resolution": "768",
                "portrait": str(portrait),
                "direction_brief": "Friendly host announcing the update",
            }).json()["project"]
            pid = created["id"]
            self.assertEqual(created["engine"], "sensenova_realita")
            self.assertEqual(created["realita_mode"], "ref2va")
            self.assertEqual(created["realita_resolution"], "768")

            # RefA2V without audio should fail cleanly
            bad = client.post(f"/avatar/api/projects/{pid}/generate", json={"realita_mode": "refa2v"})
            self.assertGreaterEqual(bad.status_code, 400)

            # Ref2VA without audio should succeed and record a Realita take
            def fake_run_realita(**kwargs):
                out = Path(kwargs["output_path"])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"fake-mp4")
                return {"path": str(out), "width": 768, "height": 768, "fps": 24, "frames": 243, "mode": "ref2va"}

            with patch("h3_ui.avatar.page.run_realita_avatar", side_effect=fake_run_realita):
                res = client.post(f"/avatar/api/projects/{pid}/generate", json={"realita_mode": "ref2va"})
                self.assertEqual(res.status_code, 200)
                for _ in range(40):
                    pulse = client.get("/avatar/api/pulse").json()
                    if pulse["run"] and not pulse["run"]["active"]:
                        break
                    time.sleep(0.05)

            proj = client.get(f"/avatar/api/projects/{pid}").json()["project"]
            self.assertEqual(len(proj["takes"]), 1)
            take = proj["takes"][0]
            self.assertEqual(take["engine"], "sensenova_realita")
            self.assertEqual(take["realita_mode"], "ref2va")
            self.assertEqual(take["resolution"], "768p")


if __name__ == "__main__":
    unittest.main()
