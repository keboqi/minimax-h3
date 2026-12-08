"""Unit and FastAPI contract tests for local single-GPU Vidu S3 (Editing + Avatar + handoffs)."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import h3_requirements
import h3_workshop
from h3_app import vidu_s3
from h3_app.capabilities import ENGINES, TASKS
from h3_app.config import PROMPT_SYSTEM_FILES
from h3_app.prompt_writers.vidu_s3 import (
    enhance_vidu_s3_avatar_prompt,
    enhance_vidu_s3_editing_prompt,
    enhance_vidu_s3_editing_timeline,
    vidu_s3_avatar_context,
    vidu_s3_editing_context,
)
from h3_ui.avatar import AvatarPageServices, install_avatar_page
from h3_ui.engines.remake import (
    READY,
    VIDU_S3,
    next_run_details,
    readiness_message,
)


class ViduS3PolicyAndProvisioningTests(unittest.TestCase):
    def test_vidu_s3_requirements_pin_and_install_commands(self):
        fp = h3_requirements.vidu_s3_fingerprint()
        self.assertEqual(len(fp), 64)
        cmds = h3_requirements.vidu_s3_install_commands("/opt/h3/vidu-s3-venv")
        joined = "\n".join(" ".join(cmd) for cmd in cmds)
        self.assertIn(h3_requirements.VIDU_S3_PYTHON, joined)
        self.assertIn(h3_requirements.VIDU_S3_REPO, joined)
        self.assertIn(h3_requirements.VIDU_S3_REF, joined)
        self.assertIn("sageattention", joined)
        self.assertIn("flash_attn", joined)

    def test_worker_script_launches_standalone_by_path_without_pythonpath(self):
        import os
        import subprocess
        import sys

        worker_path = Path(__file__).resolve().parents[1] / "h3_app" / "vidu_s3" / "worker.py"
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        with TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(worker_path), "serve", tmp],
                input=json.dumps({"id": 1, "op": "ping"}) + "\n",
                capture_output=True,
                text=True,
                cwd=tmp,
                env=env,
                timeout=30,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        reply = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["id"], 1)
        self.assertEqual(reply["loaded"], [])

    def test_gpu_profile_guidance_defaults_mini_and_recommends_pro_on_large_vram(self):
        mini_rtx, pro_rtx = vidu_s3.vram_guidance("editing", env={"H3_GPU_PROFILE": "default"})
        self.assertEqual(mini_rtx.variant, "mini")
        self.assertTrue(mini_rtx.recommended)
        self.assertEqual(mini_rtx.gemm_backend, "int8")
        self.assertEqual(pro_rtx.variant, "pro")
        self.assertFalse(pro_rtx.recommended)
        self.assertTrue(pro_rtx.supported)

        for large in ("h200", "b200", "b300"):
            mini_lg, pro_lg = vidu_s3.vram_guidance("avatar", env={"H3_GPU_PROFILE": large})
            self.assertTrue(mini_lg.recommended)
            self.assertTrue(pro_lg.recommended)
            self.assertEqual(pro_lg.gemm_backend, "w4a8")
            if large == "b300":
                self.assertEqual(mini_lg.gemm_backend, "bf16")
                self.assertEqual(vidu_s3.normalize_precision("auto", variant="mini", env={"H3_GPU_PROFILE": "b300"}), "bf16")
            else:
                self.assertEqual(mini_lg.gemm_backend, "int8")

    def test_weights_ready_layout_checks(self):
        with TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.assertFalse(vidu_s3.weights_ready(models, "editing", "mini"))
            # Populate all required files for editing-mini
            te = vidu_s3.text_encoder_dir(models)
            te.mkdir(parents=True)
            (te / "config.json").write_text("{}", encoding="utf-8")
            (te / "tokenizer.json").write_text("{}", encoding="utf-8")
            (te / "model.safetensors").write_bytes(b"ok")

            vae = vidu_s3.video_vae_path(models)
            vae.parent.mkdir(parents=True)
            vae.write_bytes(b"ok")

            lvae = vidu_s3.lightvae_path(models)
            lvae.parent.mkdir(parents=True)
            lvae.write_bytes(b"ok")

            for d in (vidu_s3.backbone_dir(models, "editing", "mini"), vidu_s3.refiner_dir(models, "editing")):
                d.mkdir(parents=True)
                (d / "config.json").write_text("{}", encoding="utf-8")
                (d / "export_manifest.json").write_text('{"task": "editing", "kind": "mini"}', encoding="utf-8")
                (d / "model.safetensors").write_bytes(b"ok")

            self.assertTrue(vidu_s3.weights_ready(models, "editing", "mini"))
            # Avatar still requires wav2vec + audio_vae + avatar backbone/refiner
            self.assertFalse(vidu_s3.weights_ready(models, "avatar", "mini"))

    def test_prompt_and_reference_timeline_normalization_and_recap(self):
        self.assertEqual(vidu_s3.normalize_avatar_duration(5.2), 5.0)
        self.assertEqual(vidu_s3.normalize_avatar_duration(5.3), 5.5)

        bounds = vidu_s3.plan_segment_boundaries(12.0, reference_times=[5.0])
        self.assertEqual(bounds[0][0], 0.0)
        self.assertEqual(bounds[-1][1], 12.0)
        self.assertTrue(all(b > a for a, b in bounds))
        self.assertTrue(any(abs(a - 4.5) < 0.01 for a, _ in bounds))

        segs = vidu_s3.normalize_prompt_timeline("Single plain caption", 6.0)
        self.assertEqual(segs, [{"time_range": [0.0, 6.0], "prompt": "Single plain caption"}])

        refs = vidu_s3.normalize_reference_timeline([{"start": 0, "images": ["a.png"]}, {"start": 3, "images": []}], 6.0)
        self.assertEqual(refs, [{"start": 0.0, "images": ["a.png"]}, {"start": 3.0, "images": []}])
        with self.assertRaises(ValueError):
            vidu_s3.normalize_reference_timeline([{"start": 0, "images": ["a", "b", "c", "d"]}], 6.0)

        recap = vidu_s3.extract_recap_from_segment(
            "# Static Description\n<Subject1>: Studio host in teal jacket.\n<Scene1>: Warm podcast desk.\n"
            "# Dynamic Description\nAt 0.0-4.0 seconds, the host gestures warmly."
        )
        self.assertIn("teal jacket", recap.subject_identity)
        self.assertIn("podcast desk", recap.environment)
        ctx = vidu_s3.format_continuity_context(recap)
        self.assertIn("Persistent subject identity", ctx)

    def test_capabilities_prompt_files_and_workshop_catalog(self):
        self.assertIn("Avatar", TASKS)
        self.assertIn("avatar", {e.id for e in ENGINES})
        self.assertIn("Vidu S3 Editing", PROMPT_SYSTEM_FILES)
        self.assertIn("Vidu S3 Avatar", PROMPT_SYSTEM_FILES)
        root = Path(__file__).resolve().parents[1]
        self.assertTrue((root / "prompts" / PROMPT_SYSTEM_FILES["Vidu S3 Editing"]).is_file())
        self.assertTrue((root / "prompts" / PROMPT_SYSTEM_FILES["Vidu S3 Avatar"]).is_file())

        groups = h3_workshop.catalog_groups()
        self.assertIn("Vidu S3", groups)
        self.assertIn("vidu_s3_editing_mini", groups["Vidu S3"])
        self.assertIn("vidu_s3_avatar_pro", groups["Vidu S3"])
        presets = h3_workshop.model_presets()
        self.assertIn("Vidu S3 Editing Mini (default)", presets)
        self.assertIn("Vidu S3 Avatar Pro (H200/B200/B300)", presets)

    def test_editing_timeline_per_segment_references_and_chunk_resolution(self):
        # Single prompt backward compatibility
        single = vidu_s3.normalize_editing_timeline("Turn coat black", 8.0, fallback_references=["coat.png"])
        self.assertEqual(single, [{"time_range": [0.0, 8.0], "prompt": "Turn coat black", "references": ["coat.png"]}])

        # Multi-segment timeline: each segment independently carries 0, 1, or 2 references
        multi = vidu_s3.normalize_editing_timeline(
            [
                {"time_range": [0.0, 4.0], "prompt": "Seg 1 coat + bag", "references": ["coat.png", "bag.png"]},
                {"time_range": [4.0, 8.0], "prompt": "Seg 2 umbrella", "references": ["umbrella.png"]},
                {"time_range": [8.0, 12.0], "prompt": "Seg 3 sunset TV2V", "references": []},
            ],
            12.0,
        )
        self.assertEqual(len(multi), 3)
        self.assertEqual(multi[0]["references"], ["coat.png", "bag.png"])
        self.assertEqual(multi[1]["references"], ["umbrella.png"])
        self.assertEqual(multi[2]["references"], [])

        # Chunk-to-segment resolution (24 fps causal 4x VAE: chunk 0 = 0.0s, chunk 25 = 4.04s, chunk 49 = 8.04s)
        self.assertEqual(vidu_s3.editing_chunk_time(0), 0.0)
        self.assertEqual(vidu_s3.resolve_editing_segment_index(multi, 0), 0)
        self.assertEqual(vidu_s3.resolve_editing_segment_index(multi, 24), 0)
        self.assertEqual(vidu_s3.resolve_editing_segment_index(multi, 25), 1)
        self.assertEqual(vidu_s3.resolve_editing_segment_index(multi, 49), 2)

        # Validation rejects >2 refs in any segment or overlapping segments
        with self.assertRaises(ValueError):
            vidu_s3.normalize_editing_timeline(
                [{"time_range": [0.0, 5.0], "prompt": "Too many", "references": ["a.png", "b.png", "c.png"]}],
                5.0,
            )
        with self.assertRaises(ValueError):
            vidu_s3.normalize_editing_timeline(
                [
                    {"time_range": [0.0, 5.0], "prompt": "A"},
                    {"time_range": [4.0, 8.0], "prompt": "Overlap"},
                ],
                8.0,
            )


class ViduS3PromptWritersAndRemakeTests(unittest.TestCase):
    def test_remake_vidu_s3_readiness_and_next_run(self):
        # Text-only TV2V (0 reference images) is valid for Vidu S3-Editing!
        msg = readiness_message("clip.mp4", 0.0, 5.0, "# Multimodal Input Description\n<Video1>: source", False, {}, [], [], mode=VIDU_S3)
        self.assertTrue(msg.startswith(READY))

        # More than 2 references is rejected cleanly.
        msg_many = readiness_message("clip.mp4", 0.0, 5.0, "prompt", False, {}, ["a.png", "b.png", "c.png"], [None, None, None], mode=VIDU_S3)
        self.assertIn("at most 2", msg_many)

        # Missing prompt blocks readiness.
        msg_empty = readiness_message("clip.mp4", 0.0, 5.0, "", False, {}, [], [], mode=VIDU_S3)
        self.assertFalse(msg_empty.startswith(READY))

        details = next_run_details({}, VIDU_S3, None, 0.0, 6.0, 480, 1, False, vidu_variant="pro", vidu_resolution="512", vidu_seed=99)
        self.assertIn("Pro", details["profile"])
        self.assertIn("Powered by Vidu S3", details["context"])
        self.assertIn("IV2V", " ".join(details["context"]))

        # Timed multi-segment readiness & next_run details
        full_edit = "\n".join(f"# {s}\nBody." for s in vidu_s3.EDITING_SECTIONS)
        timed = [
            {"time_range": [0.0, 4.0], "prompt": full_edit, "references": ["a.png", "b.png"]},
            {"time_range": [4.0, 8.0], "prompt": full_edit, "references": ["c.png"]},
        ]
        msg_timed = readiness_message("clip.mp4", 0.0, 8.0, "", False, {}, [], [], mode=VIDU_S3, vidu_segments=timed)
        self.assertEqual(msg_timed, READY)
        details_timed = next_run_details({}, VIDU_S3, None, 0.0, 8.0, 480, 0, False, vidu_segments=timed)
        self.assertIn("2 timed segments", " ".join(details_timed["context"]))
        self.assertIn("3 unique refs", " ".join(details_timed["context"]))

        # Draft mode details and headroom helpers
        details_draft = next_run_details({}, VIDU_S3, None, 0.0, 8.0, 480, 0, False, vidu_draft=True)
        self.assertIn("1× draft", details_draft["output"])
        self.assertIn("Draft", details_draft["sampling"])
        self.assertLess(vidu_s3.refiner_headroom_mib("editing"), vidu_s3.load_headroom_mib("editing", "mini"))
        self.assertLess(vidu_s3.refiner_headroom_mib("avatar"), vidu_s3.load_headroom_mib("avatar", "mini"))

        # Empty prompt in segment 2 blocks readiness with a clear segment error
        bad_timed = [
            {"time_range": [0.0, 4.0], "prompt": full_edit, "references": ["a.png"]},
            {"time_range": [4.0, 8.0], "prompt": "", "references": []},
        ]
        msg_bad = readiness_message("clip.mp4", 0.0, 8.0, "", False, {}, [], [], mode=VIDU_S3, vidu_segments=bad_timed)
        self.assertFalse(msg_bad.startswith(READY))
        self.assertIn("segment 2", msg_bad.lower())

    def test_editing_and_avatar_prompt_writer_wrappers(self):
        ctx_e = vidu_s3_editing_context(duration=8.0, width=1280, height=720, reference_count=1)
        self.assertIn("IV2V", ctx_e)
        ctx_a = vidu_s3_avatar_context(duration=10.0, reference_timeline=[{"start": 5.0, "images": ["fan.png"]}], source_kind="podcast")
        self.assertIn("podcast", ctx_a.lower())
        self.assertIn("<Image1>", ctx_a)

        fake_runtime = Mock()
        fake_runtime.prompt_systems = {
            "Vidu S3 Editing": Path("prompts/prompt_vidu_s3_editing.txt"),
            "Vidu S3 Avatar": Path("prompts/prompt_vidu_s3_avatar.txt"),
        }
        full_edit = "\n".join(f"# {s}\nBody for {s}." for s in vidu_s3.EDITING_SECTIONS)
        with patch("h3_app.prompt_writers.common.write_prompt", return_value=(full_edit, "Enhanced.")):
            out, status = enhance_vidu_s3_editing_prompt(
                "Turn jacket red", None, [], model="gemini", temporary_api_key="k", runtime=fake_runtime,
            )
            self.assertEqual(out, full_edit)
            self.assertNotIn("missing", status.lower())

        with patch("h3_app.prompt_writers.common.write_prompt", return_value=(full_edit, "Enhanced.")) as mock_wp:
            out_segs, tl_status = enhance_vidu_s3_editing_timeline(
                [
                    {"time_range": [0.0, 4.0], "request": "Swap jacket", "references": ["j1.png", "j2.png"]},
                    {"time_range": [4.0, 8.0], "request": "Add umbrella", "references": ["u1.png"]},
                    {"time_range": [8.0, 12.0], "request": "Sunset grade", "references": []},
                ],
                None,
                duration=12.0,
                model="gemini",
                temporary_api_key="k",
                runtime=fake_runtime,
            )
            self.assertEqual(len(out_segs), 3)
            self.assertIn("3 timed segment", tl_status)
            self.assertEqual(mock_wp.call_count, 3)
            # Each segment passes ONLY its own 0-2 references and carries forward previous prompt continuity
            first_media = mock_wp.call_args_list[0].kwargs["media_values"]
            second_media = mock_wp.call_args_list[1].kwargs["media_values"]
            third_media = mock_wp.call_args_list[2].kwargs["media_values"]
            self.assertEqual(len(first_media), 2)
            self.assertEqual(len(second_media), 1)
            self.assertEqual(len(third_media), 0)
            self.assertIn("Previous segment prompt", mock_wp.call_args_list[1].kwargs["context"])

        full_avatar_seg = "\n".join(f"# {s}\nBody." for s in vidu_s3.AVATAR_SECTIONS)
        timeline_json = json.dumps([{"time_range": [0.0, 5.0], "prompt": full_avatar_seg}])
        with patch("h3_app.prompt_writers.common.write_prompt", return_value=(timeline_json, "Enhanced.")):
            segs, status = enhance_vidu_s3_avatar_prompt(
                "Friendly intro", None, duration=5.0, model="gemini", temporary_api_key="k", runtime=fake_runtime,
            )
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0]["time_range"], [0.0, 5.0])
            self.assertNotIn("missing", status.lower())


class AvatarPageApiTests(unittest.TestCase):
    def test_avatar_page_boot_projects_handoff_and_storyboard_return(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = Mock()
            runtime.script_dir = root
            runtime.comfy_dir = root / "ComfyUI"
            runtime.output_dir = root / "output"
            runtime.outputs_dir = root / "outputs"
            runtime.input_dir = root / "input"
            runtime.generation_timeout = 60
            for d in (runtime.comfy_dir, runtime.output_dir, runtime.outputs_dir, runtime.input_dir):
                d.mkdir(parents=True, exist_ok=True)

            portrait = root / "portrait.png"
            portrait.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            audio = root / "voice.wav"
            audio.write_bytes(b"RIFFfake")

            remake_calls = []
            sb_mock = Mock()
            sb_mock.list_storyboards.return_value = [{"id": "sb1", "name": "Demo Board"}]
            sb_mock.open_storyboard.return_value = {"id": "sb1", "scenes": [{"id": "sc1", "title": "Intro"}]}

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
                remake=lambda owner, video, label, mode=None: remake_calls.append((owner, video, label, mode)),
                storyboard_handlers=sb_mock,
                gpu=True,
            )
            install_avatar_page(app, services=services)
            client = TestClient(app)

            # First hit the static page to receive the signed owner cookie
            self.assertEqual(client.get("/avatar/").status_code, 200)
            r0 = client.get("/avatar/api/boot")
            self.assertEqual(r0.status_code, 200)
            boot_data = r0.json()
            self.assertEqual(boot_data["default_variant"], "mini")
            self.assertEqual(boot_data["attribution"], "Powered by Vidu S3")
            self.assertEqual([v["id"] for v in boot_data["variants"]], ["mini", "pro"])
            self.assertEqual(len(boot_data["storyboards"]), 1)

            # Create & save project
            created = client.post("/avatar/api/projects", json={"name": "Host A Video", "variant": "mini", "duration": 10.0})
            self.assertEqual(created.status_code, 200)
            proj = created.json()["project"]
            self.assertEqual(proj["name"], "Host A Video")

            # Plan 3-5s segments aligned to a reference event at 5.0s
            planned = client.post(
                f"/avatar/api/projects/{proj['id']}/plan-segments",
                json={"duration": 10.0, "reference_timeline": [{"start": 5.0, "images": [str(portrait)]}]},
            )
            self.assertEqual(planned.status_code, 200)
            segs = planned.json()["segments"]
            self.assertGreaterEqual(len(segs), 2)
            self.assertEqual(segs[0]["time_range"][0], 0.0)
            self.assertEqual(segs[-1]["time_range"][1], 10.0)

            # Record a fake take on disk and verify send-to-remake & send-to-storyboard
            take_file = runtime.output_dir / "h3" / "demo_avatar.mp4"
            take_file.parent.mkdir(parents=True, exist_ok=True)
            take_file.write_bytes(b"mp4bytes")
            ws_root = runtime.outputs_dir / ".h3-workspace"
            # Locate owner directory created under ws_root/avatar/
            owner_dirs = [p.name for p in (ws_root / "avatar").iterdir() if p.is_dir()]
            self.assertEqual(len(owner_dirs), 1)
            owner_id = owner_dirs[0]
            vidu_s3.record_take(
                ws_root, owner_id, proj["id"],
                video_path=take_file, variant="mini", resolution="512", duration=10.0, seed=42, width=1024, height=1024,
            )

            r_remake = client.post(f"/avatar/api/projects/{proj['id']}/send-to-remake", json={"mode": "Vidu S3"})
            self.assertEqual(r_remake.status_code, 200)
            self.assertEqual(len(remake_calls), 1)

            # Non-draft take cannot be refined (no cached draft_latent)
            r_no_refine = client.post(f"/avatar/api/projects/{proj['id']}/refine", json={})
            self.assertEqual(r_no_refine.status_code, 400)

            # Record a draft take with cached latent + KV checkpoints and verify cache & cleanup APIs
            latent_file = vidu_s3.drafts_dir(runtime.output_dir) / "demo_draft.pt"
            latent_file.write_bytes(b"x" * 2048)
            kv_dir = vidu_s3.kv_checkpoint_dir(runtime.output_dir, "demo_draft")
            kv_dir.mkdir(parents=True, exist_ok=True)
            kv_file = kv_dir / "seg_1.kv.pt"
            kv_file.write_bytes(b"k" * 4096)
            draft_video = runtime.output_dir / "h3" / "demo_avatar_draft.mp4"
            draft_video.write_bytes(b"draftmp4")
            updated = vidu_s3.record_take(
                ws_root, owner_id, proj["id"],
                video_path=draft_video, variant="mini", resolution="384", duration=10.0, seed=42, width=512, height=288,
                draft=True, draft_latent=str(latent_file),
                kv_dir=str(kv_dir), kv_checkpoints=[{"segment_index": 1, "chunk_index": 11, "start": 5.0, "path": str(kv_file)}],
            )
            self.assertTrue(updated["takes"][0]["draft"])
            self.assertEqual(updated["takes"][0]["draft_latent"], str(latent_file))
            self.assertEqual(len(updated["takes"][0]["kv_checkpoints"]), 1)

            # Cache stats & manual clear endpoint clean disk AND strip stale take cache fields
            r_cache = client.get("/avatar/api/cache")
            self.assertEqual(r_cache.status_code, 200)
            self.assertEqual(r_cache.json()["cache"]["files"], 2)

            # Resume rejects Beat 1 (index 0) and missing checkpoints
            r_bad_resume = client.post(f"/avatar/api/projects/{proj['id']}/resume", json={"segment_index": 0})
            self.assertEqual(r_bad_resume.status_code, 400)

            r_clear = client.post("/avatar/api/cache/clear", json={})
            self.assertEqual(r_clear.status_code, 200)
            self.assertEqual(r_clear.json()["cache"]["files"], 0)
            self.assertFalse(latent_file.exists())
            self.assertFalse(kv_dir.exists())
            reloaded = client.get(f"/avatar/api/projects/{proj['id']}").json()["project"]
            self.assertNotIn("draft_latent", reloaded["takes"][0])
            self.assertNotIn("kv_checkpoints", reloaded["takes"][0])

            # Path confinement check: remove_draft_artifacts never deletes outside drafts_dir
            outside = root / "keep_me.pt"
            outside.write_bytes(b"important")
            vidu_s3.remove_draft_artifacts(runtime.output_dir, draft_latent=outside)
            self.assertTrue(outside.exists())
            self.assertEqual(remake_calls[0][3], "Vidu S3")

            r_sb = client.post(
                f"/avatar/api/projects/{proj['id']}/send-to-storyboard",
                json={"storyboard_id": "sb1", "scene_id": "sc1"},
            )
            self.assertEqual(r_sb.status_code, 200)
            sb_mock.import_take.assert_called_once()


if __name__ == "__main__":
    unittest.main()
