"""Tests for PR 3: Pure read path, asset lifecycle (clone/rename/purge), and project_transfer fidelity."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.project_transfer import export_project_archive, import_project_archive
from h3_app.provenance import write_snapshot
from h3_app.soundstage.results import planning_audio
from h3_app.soundstage.visuals import STILLS_RECORD, plan_path, stills_dir
from h3_app.virtual_hosts import store as vh_store
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.page import install_soundstage_page
from h3_ui.soundstage.project_visuals import planning_export

API = "/soundstage/api"


def _tiny_png_bytes(color=(40, 80, 120, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (16, 16), color).save(buf, "PNG")
    return buf.getvalue()


def _sample_bcpuppet(name: str = "Sync Host") -> bytes:
    buf = io.BytesIO()
    model = {
        "format": "baocut-puppet",
        "version": 1,
        "name": name,
        "canvas": [512, 768],
        "profile": {"id": "anime_half", "facing": "front", "glasses": False},
        "anchors": {
            "head": {"cx": 256, "cy": 200, "rx": 90, "ry": 110},
            "neck_y": 310,
            "top_y": 10,
            "bottom_y": 767,
            "chest": {"cx": 256, "cy": 560, "rx": 140, "ry": 90},
        },
        "layers": [
            {"id": "body", "texture": "textures/body.png", "x": 0, "y": 200, "w": 512, "h": 568, "group": "body", "depth": 0},
            {"id": "face", "texture": "textures/face.png", "x": 160, "y": 90, "w": 192, "h": 220, "group": "head", "depth": 0},
            {
                "id": "mouth",
                "texture": "textures/mouth_closed.png",
                "frames": ["textures/mouth_closed.png", "textures/mouth_open.png"],
                "visemes": ["closed", "open"],
                "x": 230,
                "y": 250,
                "w": 52,
                "h": 30,
                "group": "head",
                "depth": 0,
                "role": "mouth",
            },
        ],
    }
    png = _tiny_png_bytes()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("model.json", json.dumps(model))
        zf.writestr("textures/body.png", png)
        zf.writestr("textures/face.png", png)
        zf.writestr("textures/mouth_closed.png", png)
        zf.writestr("textures/mouth_open.png", png)
    return buf.getvalue()


class SoundstageLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runtime = RuntimeConfig(
            script_dir=Path.cwd(),
            comfy_url="http://127.0.0.1:8188",
            comfy_dir=self.root / "comfy",
            models_config=self.root / "models.json",
            outputs_dir=self.root / "outputs",
        )
        self.output_dir = self.runtime.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.takes = self.root / "takes"
        self.takes.mkdir(parents=True)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.app = FastAPI()
        install_owner_cookie(self.app, self.store)
        actions = SimpleNamespace(
            generate_soundstage=None,
            remix_soundstage=None,
            regenerate_soundstage_line=None,
            repair_soundstage_words=None,
            rewrite_soundstage=None,
            generate_voice=None,
            generate_sound=None,
            transcribe_voice=None,
        )
        install_soundstage_page(
            self.app,
            actions,
            store=self.store,
            output_dir=self.output_dir,
            takes_dir=lambda: self.takes,
            runtime_config=lambda: self.runtime,
            gpu=False,
            video_export=planning_export(self.runtime),
        )
        self.client = TestClient(self.app)
        self.client.get(f"{API}/boot")

    def tearDown(self):
        self.tmp.cleanup()

    def _seed_spoken_project(self, name: str = "Harbor"):
        h3_dir = self.output_dir / "h3"
        h3_dir.mkdir(parents=True, exist_ok=True)
        mix = h3_dir / f"{name.lower()}_mix.mp3"
        mix.write_bytes(b"ID3-audio")
        write_snapshot(
            mix,
            {
                "family": "Drama 3",
                "output": str(mix),
                "settings": {
                    "title": name,
                    "text": "Mia: The tide is rising.",
                    "duration": 4.0,
                    "chunks": [
                        {
                            "name": "Mia",
                            "start": 0.0,
                            "end": 4.0,
                            "lines": [{"text": "The tide is rising.", "start": 0.0, "end": 4.0}],
                        }
                    ],
                },
            },
        )
        plan_obj = {
            "style": "Warm gouache",
            "limit": 1,
            "plan": {
                "art_style": "Warm gouache",
                "subjects": [],
                "shots": [
                    {
                        "id": "shot_1",
                        "beat": "The tide is rising.",
                        "prompt": "Lanterns along a foggy pier",
                        "transition": "Cut",
                        "start": 0.0,
                        "end": 4.0,
                        "mode": "hybrid",
                        "hyperframe": {"template": "title_card", "custom": True, "revision": 1, "alpha": True},
                    }
                ],
            },
        }
        self.store.save_soundstage_project(
            name,
            {
                "title": name,
                "text": "Mia: The tide is rising.",
                "shown_slots": 1,
                "voice_0_save_name": "Mia",
                "video_limit": 1,
                "video_style": "Warm gouache",
                "visual_plan": plan_obj,
            },
        )
        self.store.mark_soundstage_generated(name, str(mix))

        sdir = stills_dir(mix, self.output_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "shot_1.png").write_bytes(_tiny_png_bytes())
        (sdir / "portrait_mia.png").write_bytes(_tiny_png_bytes((200, 120, 80, 255)))
        (sdir / "videos").mkdir(exist_ok=True)
        (sdir / "videos" / "shot_1-clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x01" * 16)
        hf_dir = sdir / "hyperframes" / "shot_1"
        hf_dir.mkdir(parents=True, exist_ok=True)
        (hf_dir / "v1.html").write_text(
            "<!doctype html><html><body><div data-composition-id='shot_1' data-duration='4'>Hi</div></body></html>",
            encoding="utf-8",
        )
        (sdir / ".effect-masks").mkdir(exist_ok=True)
        (sdir / ".effect-masks" / f"shot_1.png.{'a' * 32}.region_0.png").write_bytes(_tiny_png_bytes())
        (sdir / ".effect-depth").mkdir(exist_ok=True)
        (sdir / ".effect-depth" / f"shot_1.png.{'b' * 16}.depth.png").write_bytes(_tiny_png_bytes())
        (sdir / ".effect-normals").mkdir(exist_ok=True)
        (sdir / ".effect-normals" / f"shot_1.png.{'c' * 16}.normal.png").write_bytes(_tiny_png_bytes())
        (sdir / STILLS_RECORD).write_text(
            json.dumps(
                {
                    "source": mix.name,
                    "revision": "rev1",
                    "total_frames": 96,
                    "shots": [
                        {
                            "id": "shot_1",
                            "index": 0,
                            "image": "shot_1.png",
                            "first_frame": 0,
                            "frames": 96,
                            "dissolve": False,
                            "prompt": "Lanterns along a foggy pier",
                            "beat": "The tide is rising.",
                        }
                    ],
                    "portraits": {"mia": {"image": "portrait_mia.png"}},
                }
            ),
            encoding="utf-8",
        )
        return mix, sdir

    def test_get_routes_never_mutate_sqlite_or_sidecar_filesystem(self):
        mix, sdir = self._seed_spoken_project("PureRead")
        # Intentionally leave .visual_plan.json absent on disk while SQLite has visual_plan,
        # so any read-time sidecar creation or SQLite rewrite would show up immediately.
        self.assertFalse(plan_path(mix).exists())
        before_files = {p.relative_to(self.output_dir) for p in self.output_dir.rglob("*")}
        before_db = self.store.soundstage_project("PureRead")
        db_file = self.root / "state" / "workspace.sqlite3"
        before_db_mtime = db_file.stat().st_mtime_ns

        # Hit GET /project, GET /video/still, GET /video/effect-mask, GET /video/effect-depth, GET /video/effect-normal
        r_proj = self.client.get(f"{API}/project", params={"name": "PureRead"})
        self.assertEqual(r_proj.status_code, 200, r_proj.text)
        self.assertEqual(len(r_proj.json()["video"]["plan"]["rows"]), 1)

        self.assertEqual(
            self.client.get(f"{API}/video/still", params={"name": "PureRead", "file": "shot_1.png"}).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(
                f"{API}/video/effect-mask",
                params={"name": "PureRead", "file": f"shot_1.png.{'a' * 32}.region_0.png"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(
                f"{API}/video/effect-depth",
                params={"name": "PureRead", "file": f"shot_1.png.{'b' * 16}.depth.png"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(
                f"{API}/video/effect-normal",
                params={"name": "PureRead", "file": f"shot_1.png.{'c' * 16}.normal.png"},
            ).status_code,
            200,
        )

        after_files = {p.relative_to(self.output_dir) for p in self.output_dir.rglob("*")}
        self.assertEqual(before_files, after_files)
        self.assertFalse(plan_path(mix).exists())
        self.assertEqual(self.store.soundstage_project("PureRead"), before_db)
        self.assertEqual(db_file.stat().st_mtime_ns, before_db_mtime)

    def test_duplicate_clones_sidecars_and_delete_purges_unreferenced_post_speech_stills(self):
        mix, sdir = self._seed_spoken_project("Original")
        # Write a saved illustrated video in Media gallery to confirm delete keeps Media files intact.
        media_mp4 = mix.parent / f"{mix.stem}_illustrated_00001.mp4"
        media_mp4.write_bytes(b"mp4-gallery")

        dup = self.client.post(f"{API}/project/duplicate", params={"name": "Original"}, json={"new_name": "Cloned"})
        self.assertEqual(dup.status_code, 200, dup.text)
        clone_audio = planning_audio("Cloned", self.output_dir)
        clone_sdir = stills_dir(clone_audio, self.output_dir)
        self.assertTrue((clone_sdir / "shot_1.png").is_file())
        self.assertTrue((clone_sdir / "portrait_mia.png").is_file())
        self.assertTrue((clone_sdir / "videos" / "shot_1-clip.mp4").is_file())
        self.assertTrue((clone_sdir / "hyperframes" / "shot_1" / "v1.html").is_file())
        self.assertTrue((clone_sdir / ".effect-masks" / f"shot_1.png.{'a' * 32}.region_0.png").is_file())
        self.assertTrue((clone_sdir / ".effect-depth" / f"shot_1.png.{'b' * 16}.depth.png").is_file())
        self.assertTrue((clone_sdir / ".effect-normals" / f"shot_1.png.{'c' * 16}.normal.png").is_file())
        rec = json.loads((clone_sdir / STILLS_RECORD).read_text(encoding="utf-8"))
        self.assertEqual(rec["source"], clone_audio.name)

        # Deleting Original purges its post-speech .soundstage/stills/<stem>/ tree while keeping Media .mp3/.mp4 and Cloned sidecars.
        deleted = self.client.delete(f"{API}/project", params={"name": "Original"})
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertFalse(sdir.exists())
        self.assertTrue(mix.is_file())
        self.assertTrue(media_mp4.is_file())
        self.assertTrue((clone_sdir / "shot_1.png").is_file())

    def test_project_transfer_bundles_media_shot_videos_and_custom_virtual_hosts(self):
        # Create a custom virtual host in source runtime and bind it to voice_0_avatar_id.
        src_vh = vh_store.VirtualHostStore.for_runtime(self.runtime)
        imported_vh = src_vh.import_custom_bcpuppet("sync_host.bcpuppet", _sample_bcpuppet("Sync Host"))
        custom_aid = imported_vh["id"]

        # Create a Media Library clip referenced with origin="media".
        media_clip = self.output_dir / "h3" / "broll_archival.mp4"
        media_clip.parent.mkdir(parents=True, exist_ok=True)
        media_clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x77" * 32)

        self.store.save_soundstage_project(
            "DocTransfer",
            {
                "title": "DocTransfer",
                "text": "Mia: Archival footage rolls.",
                "shown_slots": 1,
                "voice_0_save_name": "Mia",
                "voice_0_avatar_id": custom_aid,
                "voice_0_avatar_enabled": True,
                "video_limit": 1,
                "visual_plan": {
                    "style": "Documentary",
                    "limit": 1,
                    "plan": {
                        "art_style": "Documentary",
                        "subjects": [],
                        "shots": [
                            {
                                "id": "shot_1",
                                "beat": "Archival footage rolls.",
                                "prompt": "Harbor archive",
                                "transition": "Cut",
                                "mode": "motion",
                                "video": {
                                    "enabled": True,
                                    "state": "ready",
                                    "source": "media",
                                    "origin": "media",
                                    "media_file": "h3/broll_archival.mp4",
                                },
                            }
                        ],
                    },
                },
            },
        )

        archive_path = self.root / "doc_transfer.h3proj"
        export_project_archive("soundstage", "DocTransfer", archive_path, store=self.store, runtime=self.runtime)

        with zipfile.ZipFile(archive_path, "r") as zf:
            names = set(zf.namelist())
            proj_json = json.loads(zf.read("project.json").decode("utf-8"))
        self.assertIn("media_clips/broll_archival.mp4", names)
        self.assertIn(f"virtual_hosts/{custom_aid}.bcpuppet", names)
        self.assertEqual(proj_json["referenced_media_clips"], {"h3/broll_archival.mp4": "broll_archival.mp4"})
        self.assertEqual([v["id"] for v in proj_json["referenced_virtual_hosts"]], [custom_aid])

        # Import into a clean destination workspace that has NO copy of broll_archival.mp4 or custom_aid.
        dst_root = self.root / "dst"
        dst_store = WorkspaceStore(dst_root / "state")
        dst_runtime = RuntimeConfig(
            script_dir=Path.cwd(),
            comfy_url="http://127.0.0.1:8188",
            comfy_dir=dst_root / "comfy",
            models_config=dst_root / "models.json",
            outputs_dir=dst_root / "outputs",
        )
        dst_outputs = dst_runtime.output_dir
        dst_outputs.mkdir(parents=True, exist_ok=True)

        import_project_archive(archive_path, store=dst_store, runtime=dst_runtime)
        imported_data, _ = dst_store.soundstage_project("DocTransfer")
        shot_video = imported_data["visual_plan"]["plan"]["shots"][0]["video"]
        self.assertEqual(shot_video["origin"], "project")
        self.assertEqual(shot_video["state"], "ready")
        dst_stills = stills_dir(planning_audio("DocTransfer", dst_outputs), dst_outputs)
        self.assertTrue((dst_stills / "videos" / shot_video["media_file"]).is_file())

        # Bound custom virtual host was restored automatically in the single import pass!
        dst_vh = vh_store.VirtualHostStore.for_runtime(dst_runtime)
        self.assertIsNotNone(dst_vh.get_custom_avatar(custom_aid))
        self.assertTrue((dst_vh.custom_dir / f"{custom_aid}.bcpuppet").is_file())

    def test_publication_guard_and_layer_revisions(self):
        from h3_app.soundstage.projects import PublicationGuard, layer_revisions, stage_unapplied_output

        self._seed_spoken_project("RevProject")
        data0 = self.store.soundstage_project("RevProject")[0]
        self.assertEqual(layer_revisions(data0), {"draft_rev": 0, "performance_rev": 0, "render_rev": 0})

        # Editing settings bumps draft_rev monotonically without touching performance_rev or render_rev.
        r1 = self.client.patch(f"{API}/project/settings", params={"name": "RevProject"}, json={"temperature": 0.7})
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json()["revisions"]["draft_rev"], 1)
        self.assertEqual(r1.json()["revisions"]["performance_rev"], 0)

        # Capture guard on shot_2 while another shot is inserted before it (reordering index).
        plan_before = {
            "shots": [
                {"id": "shot_1", "beat": "A", "prompt": "Pier"},
                {"id": "shot_2", "beat": "B", "prompt": "Lighthouse"},
            ]
        }
        guard = PublicationGuard.capture(data0, shot_row=plan_before["shots"][1], shot_id="shot_2")

        # Another shot inserted before shot_2 + unrelated shot_1 edited -> shot_2 still publishes cleanly at its NEW index!
        plan_reordered = {
            "shots": [
                {"id": "shot_0", "beat": "Intro", "prompt": "Clouds"},
                {"id": "shot_1", "beat": "A edited", "prompt": "Pier rain"},
                {"id": "shot_2", "beat": "B", "prompt": "Lighthouse"},
            ]
        }
        ok, idx, reason = guard.can_publish_shot(plan_reordered, fallback_index=1)
        self.assertTrue(ok)
        self.assertEqual(idx, 2)
        self.assertEqual(reason, "ok")

        # Conflicting edit to the SAME shot_2 flags shot_modified so caller stages instead of clobbering.
        plan_conflict = {
            "shots": [
                {"id": "shot_2", "beat": "B", "prompt": "Lighthouse at dawn (edited)"},
            ]
        }
        ok2, idx2, reason2 = guard.can_publish_shot(plan_conflict, fallback_index=1)
        self.assertFalse(ok2)
        self.assertEqual(idx2, 0)
        self.assertEqual(reason2, "shot_modified")
        staged_target = {}
        stage_unapplied_output(staged_target, "shot_2", "video", {"media_file": "clip.mp4"})
        self.assertEqual(staged_target["_staged_outputs"]["shot_2"]["video"]["media_file"], "clip.mp4")


if __name__ == "__main__":
    unittest.main()
