"""End-to-end tests for Kandinsky3D integration in Media Library and Soundstage HyperFrames."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import MagicMock, patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app import catalog, gallery_store
from h3_app.catalog import KANDINSKY3D_3D, MODEL_3D_EXTENSIONS
from h3_app.jobs import JOBS
from h3_app.layered_images import create_layer_project
from h3_app.soundstage.hyperframes import (
    HYPERFRAME_TEMPLATES,
    inject_runtime_video_state,
    model3d_slot_is_planned,
    model3d_slot_is_ready,
    normalize_model3d_motion,
    normalize_model3d_slot,
    render_hyperframe_template,
    resolve_hyperframe_html,
    save_hyperframe_bundle,
    validate_hyperframe_html,
)
from h3_app.soundstage.visual_plan import compile_plan, edit_shot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.job_admission import require_owner
from h3_ui.job_bindings import owned_generation
from h3_ui.media.page import (
    IMAGE_METHODS,
    MediaPageServices,
    MediaPageState,
    install_media_page,
    method_fields,
)
from h3_ui.media_controller import MediaController, MediaServices
from h3_ui.soundstage.effects_export import _build_scene_assets, _static_shot_index
from h3_ui.soundstage.hyperframe_routes import (
    compose_model3d_concept_prompt,
    list_media_images,
    list_media_models3d,
    resolve_model3d_image_engine,
    resolve_shot_model3d_path,
)


def make_minimal_glb() -> bytes:
    """Build a valid binary glTF 2.0 (.glb) containing a single triangle."""
    positions = struct.pack("<9f", 0.0, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5, -0.5, 0.0)
    indices = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"  # 4-byte aligned
    bin_chunk = positions + indices
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0},
                "indices": 1,
                "material": 0,
            }],
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.2, 0.7, 0.95, 1.0],
                "metallicFactor": 0.1,
                "roughnessFactor": 0.5,
            },
        }],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": 6},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)
    return header + j_hdr + json_bytes + b_hdr + bin_chunk


def make_png_bytes(color=(40, 160, 220, 255), size=(32, 32)) -> bytes:
    buf = BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


class Media3DIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.out_dir = self.root / "comfy_output"
        self.outputs_dir = self.root / "outputs"
        self.thumbs_dir = self.root / "thumbs"
        for d in (self.out_dir, self.outputs_dir, self.thumbs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.runtime = SimpleNamespace(
            output_dir=self.out_dir,
            outputs_dir=self.outputs_dir,
            gallery_thumbnails_dir=self.thumbs_dir,
            thumbnail_root=self.thumbs_dir,
            gallery_limit=200,
        )

    def test_catalog_and_gallery_store_support_glb(self):
        self.assertIn(".glb", MODEL_3D_EXTENSIONS)
        self.assertIn(".glb", catalog.MEDIA_IMAGE_EXTENSIONS)
        self.assertIn(KANDINSKY3D_3D, IMAGE_METHODS)
        self.assertTrue(method_fields(KANDINSKY3D_3D)["kandinsky3d"])

        glb_dir = self.out_dir / "h3" / "kandinsky3d"
        glb_dir.mkdir(parents=True, exist_ok=True)
        glb_path = glb_dir / "kandinsky3d_demo.glb"
        glb_path.write_bytes(make_minimal_glb())

        # Fallback emblem thumbnail when no .preview sidecar exists
        thumb = gallery_store.gallery_image_thumbnail(glb_path, runtime=self.runtime)
        self.assertIsNotNone(thumb)
        self.assertTrue(thumb.is_file())
        self.assertEqual(gallery_store.generated_image_family(glb_path, runtime=self.runtime), "Kandinsky3D")
        self.assertEqual(gallery_store.gallery_image_resolution_text(glb_path), "3D GLB")

        # Preview sidecar is picked up and NOT indexed as a standalone image
        sidecar = glb_path.with_name(f"{glb_path.name}.preview")
        sidecar.write_bytes(make_png_bytes((220, 80, 40, 255), (64, 64)))
        # Bump mtime so thumbnail regenerates from preview sidecar
        thumb.unlink()
        thumb2 = gallery_store.gallery_image_thumbnail(glb_path, runtime=self.runtime)
        self.assertIsNotNone(thumb2)
        self.assertTrue(thumb2.is_file())
        indexed_images = gallery_store.gallery_image_paths(runtime=self.runtime)
        self.assertEqual([p.resolve() for p in indexed_images], [glb_path.resolve()])

    def test_finishing_kandinsky3d_reuses_ming_transparent_layer_and_writes_preview(self):
        layer_root = self.out_dir / "h3" / "input_upscale"
        layer_root.mkdir(parents=True, exist_ok=True)
        layer_a = self.root / "layer_a.png"
        layer_b = self.root / "layer_b.png"
        layer_a.write_bytes(make_png_bytes((255, 0, 0, 180), (48, 48)))
        layer_b.write_bytes(make_png_bytes((0, 0, 255, 255), (48, 48)))
        layered_img = layer_root / "ming_layers_test.png"
        create_layer_project(layered_img, [layer_a, layer_b], (48, 48))

        captured_calls = []
        preview_b64 = base64.b64encode(make_png_bytes((10, 200, 150, 255), (64, 64))).decode("ascii")

        def fake_k3d(**kwargs):
            in_path = Path(kwargs["input_path"])
            with Image.open(in_path) as im:
                pixel = im.convert("RGBA").getpixel((0, 0))
            captured_calls.append({
                "background_mode": kwargs["background_mode"],
                "with_texture": kwargs["with_texture"],
                "max_faces": kwargs["max_faces"],
                "pixel": pixel,
            })
            out_path = Path(kwargs["output_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(make_minimal_glb())
            if callable(kwargs.get("report")):
                kwargs["report"]("Geometry 50%")
            return {"output_path": str(out_path), "vertices": 1200, "faces": 2400, "preview_png_base64": preview_b64}

        snapshots = []
        services = MediaServices(
            _runtime_config=lambda: self.runtime,
            catalog_inventory=lambda mode, limit: None,
            load_model_config=lambda: {},
            ensure_ltx25_upscale_models=lambda *a, **k: False,
            ensure_seedvr2_upscale_models=lambda *a, **k: False,
            ensure_cq_image_enhance_models=lambda: False,
            ensure_model_keys=lambda *a, **k: False,
            ensure_h3_regenerate_models=lambda *a, **k: False,
            build_seedvr2_image_upscale_graph=lambda *a, **k: {},
            build_cq_image_enhance_graph=lambda *a, **k: {},
            build_upscale_graph=lambda *a, **k: {},
            object_info=lambda: {},
            submit_prompt=lambda *a, **k: "p1",
            poll_comfy_progress=lambda *a, **k: iter(()),
            stream_comfy_progress=lambda *a, **k: iter(()),
            wait_for_history=lambda *a, **k: {},
            resolve_output=lambda *a, **k: layered_img,
            resolve_seedvr2_input_upscale_outputs=lambda *a, **k: {},
            unload_comfy_models=lambda: None,
            stage_file=lambda *a, **k: "",
            input_image_upscale_dimensions=lambda *a, **k: (48, 48, 48, 48, 1.0),
            upscale_target_dimensions=lambda *a, **k: (48, 48),
            postprocess_video=lambda *a, **k: layered_img,
            probe_video_metadata=lambda *a, **k: SimpleNamespace(width=48, height=48, fps=24, duration=1.0),
            write_snapshot=lambda path, meta: snapshots.append((Path(path), meta)),
            run_kandinsky3d=fake_k3d,
        )
        ctrl = MediaController(services)
        req = SimpleNamespace(request=SimpleNamespace(base_url="http://127.0.0.1:7860/"))
        updates = list(ctrl.postprocess_selected_gallery_media(
            "Image",
            str(layered_img),
            KANDINSKY3D_3D,
            42,
            "",
            "",
            json.dumps({"with_texture": True, "max_faces": 25000, "background_mode": "auto", "layer_id": 1}),
            False,
            "1920 × 1920",
            req,
            progress=lambda *a, **k: None,
        ))
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["background_mode"], "alpha")
        self.assertEqual(captured_calls[0]["pixel"], (255, 0, 0, 180))
        self.assertEqual(captured_calls[0]["max_faces"], 25000)
        self.assertEqual(len(snapshots), 1)
        out_glb, snap_meta = snapshots[0]
        self.assertTrue(out_glb.is_file())
        self.assertEqual(out_glb.suffix.lower(), ".glb")
        self.assertTrue(out_glb.with_name(f"{out_glb.name}.preview").is_file())
        self.assertEqual(snap_meta["family"], "Kandinsky3D")
        self.assertEqual(snap_meta["settings"]["layer_id"], 1)
        self.assertEqual(updates[-1][7], str(out_glb))

    def test_media_page_3d_endpoints_snapshot_and_common_viewer_route(self):
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        store = JOBS.store = WorkspaceStore(self.root / "state")

        class FakeCtrl:
            def __init__(self, base: Path):
                self.base = base
                for k in ("Video", "Image", "Audio"):
                    (base / k).mkdir(parents=True, exist_ok=True)

            def gallery_media_download_path(self, media, mode):
                p = Path(media).resolve()
                if not p.is_relative_to((self.base / mode).resolve()):
                    raise ValueError("outside")
                return f"/files/{p.name}"

            def list_media_paths(self, mode):
                return sorted((self.base / mode).iterdir())

            def refresh_media_page(self, mode, limit, *, paths=None):
                listed = list(paths.paths)[:limit]
                return SimpleNamespace(
                    items=tuple((str(self.base / f"{p.stem}.jpg"), f"Fake · {p.name}") for p in listed),
                    paths=tuple(str(p) for p in listed),
                    total=len(listed),
                    next_cursor=None,
                    status=f"{len(listed)} shown",
                )

            def import_gallery_media(self, mode, uploaded):
                src = Path(uploaded)
                dst = self.base / mode / f"imp_{uuid.uuid4().hex[:6]}_{src.name}"
                dst.write_bytes(src.read_bytes())
                return ([], [], f"Imported `{src.name}`", None, None, None, "", str(dst), False)

            def delete_selected_gallery_media(self, mode, selected, confirmed):
                Path(selected).unlink()
                return ([], [], "Deleted", None, None, None, "", None, False)

            def empty_generated_media_gallery(self, mode, selected, confirmed):
                return ([], [], "Emptied", None, None, None, "", None, False)

        ctrl = FakeCtrl(self.root / "lib")

        class FakeIdx:
            versions = {}

            def inventory(self, mode, query="", favorite=False, *, limit=None, engine="", sort="newest"):
                paths = ctrl.list_media_paths(mode)
                recs = tuple({"path": str(p), "favorite": 0} for p in paths)
                return SimpleNamespace(paths=tuple(paths), records=recs, total=len(paths), kind=mode)

            def summary(self):
                return ({k: len(ctrl.list_media_paths(k)) for k in ("Video", "Image", "Audio")}, {"Image": ["Kandinsky3D"]})

        queued = []
        set_as = SimpleNamespace(names=["H3 · First frame"], queue=lambda owner, name, path: (queued.append((name, path)) or f"Set {name}"))
        pages = MediaPageState(MediaPageServices(
            controller=ctrl,
            index=lambda: FakeIdx(),
            set_as=lambda: set_as,
            enhance=True,
            interrupt=lambda req, fam, jid: JOBS.cancel(require_owner(req), fam, None, None, job_id=jid),
        ))
        prev_cb = JOBS.callbacks.get("gallery")
        captured_enhance = []

        def fake_enhancer(*values):
            captured_enhance.append(values)
            src = Path(values[1])
            out = src.with_name(f"{src.stem}_3d.glb")
            out.write_bytes(make_minimal_glb())
            yield ([], [], "Done", None, str(out), None, "", str(out), False, "Done")

        JOBS.callbacks["gallery"] = owned_generation(
            fake_enhancer, "gallery",
            input_names=("mode", "selected_media", "option", "seed", "seedvr2_model", "ltx25_model", "ltx25_prompt", "force_offload", "upscale_resolution"),
        )
        self.addCleanup(lambda: JOBS.callbacks.update({"gallery": prev_cb}) if prev_cb else JOBS.callbacks.pop("gallery", None))

        app = FastAPI()
        install_owner_cookie(app, store)
        install_media_page(app, pages)
        client = TestClient(app)

        # Shared offline WebGL2 GLB viewer is served cleanly on /page-common/glb_viewer.js
        viewer_js = client.get("/page-common/glb_viewer.js")
        self.assertEqual(viewer_js.status_code, 200)
        self.assertIn("H3GlbViewer", viewer_js.text)

        # Import a .glb file via Add media
        imp_res = client.post(
            "/media/api/import",
            files=[("files", ("artifact.glb", make_minimal_glb(), "model/gltf-binary"))],
        )
        self.assertEqual(imp_res.status_code, 200, imp_res.text)
        glb_path = imp_res.json()["selected"]
        self.assertTrue(glb_path.endswith(".glb"))

        # Describe flags model3d=True and /file serves model/gltf-binary
        desc = client.get("/media/api/item", params={"mode": "Image", "path": glb_path}).json()
        self.assertTrue(desc["model3d"])
        raw_glb = client.get("/media/api/file", params={"mode": "Image", "path": glb_path})
        self.assertEqual(raw_glb.status_code, 200)
        self.assertEqual(raw_glb.headers["content-type"], "model/gltf-binary")
        self.assertTrue(raw_glb.content.startswith(b"glTF"))

        # Set-as rejects raw .glb with helpful hint
        bad_set = client.post("/media/api/set-as", json={"path": glb_path, "name": "H3 · First frame"})
        self.assertEqual(bad_set.status_code, 400)
        self.assertIn("snapshot", bad_set.json()["error"].lower())

        # Save a 3D view snapshot PNG into Media and then send that PNG via Set-as
        snap_res = client.post(
            "/media/api/model3d/snapshot",
            files={"file": ("artifact-view.png", make_png_bytes(), "image/png")},
            data={"source_path": glb_path, "kind": "view"},
        )
        self.assertEqual(snap_res.status_code, 200, snap_res.text)
        snap_path = snap_res.json()["path"]
        ok_set = client.post("/media/api/set-as", json={"path": snap_path, "name": "H3 · First frame"})
        self.assertEqual(ok_set.status_code, 200, ok_set.text)
        self.assertEqual(queued, [("H3 · First frame", snap_path)])

        # Inspect & prepare a baked-checkerboard opaque RGB image into clean transparent RGBA in Media
        import numpy as np

        yy, xx = np.mgrid[0:64, 0:64]
        tiles = ((yy // 8) + (xx // 8)) % 2
        cb_arr = np.broadcast_to(np.where(tiles[..., None] == 0, 192, 214).astype(np.uint8), (64, 64, 3)).copy()
        cb_arr[16:48, 16:48] = (210, 90, 60)
        cb_buf = BytesIO()
        Image.fromarray(cb_arr, mode="RGB").save(cb_buf, format="PNG")
        imp_cb = client.post(
            "/media/api/import",
            files=[("files", ("anime_checkerboard.png", cb_buf.getvalue(), "image/png"))],
        )
        self.assertEqual(imp_cb.status_code, 200, imp_cb.text)
        cb_path = imp_cb.json()["selected"]

        insp = client.get("/media/api/kandinsky3d/inspect", params={"path": cb_path})
        self.assertEqual(insp.status_code, 200, insp.text)
        self.assertEqual(insp.json()["background_kind"], "checkerboard")
        self.assertEqual(insp.json()["recommended_mode"], "clean_bg")

        # Preview cutout without saving
        prev = client.post("/media/api/kandinsky3d/prepare", json={
            "path": cb_path,
            "background_mode": "auto",
            "save_to_media": False,
        })
        self.assertEqual(prev.status_code, 200, prev.text)
        prev_data = prev.json()
        self.assertEqual(prev_data["method_used"], "checkerboard")
        self.assertTrue(prev_data["preview_data_url"].startswith("data:image/png;base64,"))
        self.assertNotIn("saved_path", prev_data)

        # Save clean RGBA cutout to Media (and inspect the saved RGBA PNG -> background_kind="alpha")
        saved_rgba = client.post("/media/api/kandinsky3d/prepare", json={
            "path": cb_path,
            "background_mode": "clean_bg",
            "bg_tolerance": 26,
            "save_to_media": True,
        })
        self.assertEqual(saved_rgba.status_code, 200, saved_rgba.text)
        saved_path = Path(saved_rgba.json()["saved_path"])
        self.assertTrue(saved_path.is_file())
        with Image.open(saved_path) as rgba_im:
            self.assertEqual(rgba_im.mode, "RGBA")
            alpha_arr = np.asarray(rgba_im.getchannel("A"))
            self.assertEqual(int(alpha_arr[0, 0]), 0)
            self.assertEqual(int(alpha_arr[32, 32]), 255)
        insp_saved = client.get("/media/api/kandinsky3d/inspect", params={"path": str(saved_path)})
        self.assertEqual(insp_saved.status_code, 200, insp_saved.text)
        self.assertEqual(insp_saved.json()["background_kind"], "alpha")
        self.assertEqual(insp_saved.json()["recommended_mode"], "alpha")

        # Enhance a raster image with Kandinsky3D Image to 3D (GLB) including sam31_prompt & bg_tolerance
        enh_res = client.post("/media/api/enhance", json={
            "mode": "Image",
            "path": snap_path,
            "method": KANDINSKY3D_3D,
            "with_texture": False,
            "max_faces": 15000,
            "background_mode": "sam31",
            "sam31_prompt": "anime girl",
            "bg_tolerance": 28,
            "seed": 7,
        })
        self.assertEqual(enh_res.status_code, 200, enh_res.text)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            runs = client.get("/media/api/run").json()["runs"]
            if runs["enhance"] and not runs["enhance"]["active"]:
                break
            time.sleep(0.05)
        self.assertTrue(captured_enhance)
        sent_cfg = json.loads(captured_enhance[0][6])
        self.assertEqual(sent_cfg, {
            "with_texture": False,
            "max_faces": 15000,
            "background_mode": "sam31",
            "sam31_prompt": "anime girl",
            "bg_tolerance": 28.0,
        })


class SoundstageHyperFrame3DTests(unittest.TestCase):
    def test_model3d_slot_normalization_and_templates_pass_offline_validation(self):
        slot = normalize_model3d_slot({
            "enabled": True,
            "state": "planned",
            "description": "Brass astrolabe spinning gently",
            "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54},
            "window": {"start": 0.5, "end": 3.5},
            "motion": {"preset": "hero_arc", "speed": 1.5, "lighting": "warm", "wireframe": True},
        }, shot_duration=4.0)
        self.assertIsNotNone(slot)
        self.assertTrue(model3d_slot_is_planned(slot))
        self.assertFalse(model3d_slot_is_ready(slot))
        self.assertEqual(slot["motion"]["preset"], "hero_arc")
        self.assertEqual(slot["motion"]["lighting"], "warm")
        self.assertTrue(slot["motion"]["wireframe"])

        ready_slot = normalize_model3d_slot({
            **slot,
            "state": "ready",
            "media_file": "shot_1-abc12345.glb",
            "origin": "project",
        }, shot_duration=4.0)
        self.assertTrue(model3d_slot_is_ready(ready_slot))
        self.assertFalse(model3d_slot_is_planned(ready_slot))

        # Every built-in HyperFrame template (including 3d_artifact_showcase) must validate 100% offline with 0 warnings!
        self.assertIn("3d_artifact_showcase", HYPERFRAME_TEMPLATES)
        for tpl_id in HYPERFRAME_TEMPLATES:
            html_runtime = render_hyperframe_template(
                tpl_id,
                comp_id="shot_1",
                duration=4.0,
                model3d=ready_slot,
                model3d_url="/soundstage/api/video/model3d?name=demo&file=shot_1.glb&origin=project",
                has_model3d=True,
                authoring=False,
            )
            check = validate_hyperframe_html(html_runtime)
            self.assertTrue(check["ok"], f"{tpl_id} failed validation: {check['errors']}")
            self.assertEqual(check["warnings"], [], f"{tpl_id} produced warnings: {check['warnings']}")
            self.assertIn('data-has-model3d="true"', html_runtime)
            self.assertIn('class="hf-model3d-canvas"', html_runtime)
            self.assertIn("/page-common/glb_viewer.js", html_runtime)

            # Unfilled planned slot must omit data-has-model3d="true" in both runtime and authoring modes
            html_planned = render_hyperframe_template(
                tpl_id,
                comp_id="shot_1",
                duration=4.0,
                model3d=slot,
                model3d_url="",
                has_model3d=False,
                authoring=True,
            )
            self.assertNotIn('<div id="stage" data-composition-id="shot_1" data-duration="4.000" data-alpha="false" data-has-video="false" data-authoring="true" data-has-model3d="true">', html_planned)
            self.assertIn('data-authoring="true"', html_planned)
            self.assertIn("PLANNED 3D OBJECT SLOT", html_planned)

    def test_custom_hyperframe_bundle_patches_runtime_model3d_state(self):
        with TemporaryDirectory() as tmp:
            stills_folder = Path(tmp)
            base_html = render_hyperframe_template(
                "3d_artifact_showcase",
                comp_id="shot_1",
                duration=5.0,
                has_model3d=False,
                authoring=False,
            )
            saved = save_hyperframe_bundle(stills_folder, "shot_1", base_html, meta={"origin": "manual"})
            ready_slot = normalize_model3d_slot({
                "enabled": True,
                "state": "ready",
                "media_file": "artifact.glb",
                "origin": "project",
                "rect": {"preset": "pip", "x": 66, "y": 32, "w": 30, "h": 32},
                "window": {"start": 1.0, "end": 4.0},
                "motion": {"preset": "reveal_zoom", "lighting": "dramatic"},
            }, shot_duration=5.0)
            resolved, manifest = resolve_hyperframe_html(
                "shot_1",
                {"template_id": "3d_artifact_showcase", "custom": True, "revision": saved["revision"]},
                stills_folder=stills_folder,
                duration=5.0,
                model3d=ready_slot,
                model3d_url="/models3d/0.glb",
                authoring=False,
            )
            self.assertEqual(manifest["active_revision"], 1)
            self.assertIn('data-has-model3d="true"', resolved)
            self.assertIn('data-src="/models3d/0.glb"', resolved)
            self.assertIn("width:30.0%", resolved)
            self.assertIn("reveal_zoom", resolved)

    def test_visual_plan_edit_shot_and_effects_export_bundle_model3d(self):
        plan = {
            "shots": [
                {"id": "shot_1", "start": 0.0, "beat": "Artifact showcase", "prompt": "Studio table", "transition": "cut", "mode": "motion"},
            ],
        }
        updated = edit_shot(
            plan,
            0,
            model3d={
                "enabled": True,
                "state": "ready",
                "media_file": "artifact.glb",
                "origin": "project",
                "motion": {"preset": "float_inspect", "speed": 1.25},
            },
        )
        compiled = compile_plan(updated, 4.0, "Cinematic", 8)
        self.assertEqual(len(compiled), 1)
        self.assertTrue(model3d_slot_is_ready(compiled[0].model3d))
        self.assertEqual(compiled[0].model3d["motion"]["preset"], "float_inspect")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stills_folder = root / "stills"
            models_dir = stills_folder / "models3d"
            models_dir.mkdir(parents=True, exist_ok=True)
            (models_dir / "artifact.glb").write_bytes(make_minimal_glb())
            (root / "library_model.glb").write_bytes(make_minimal_glb())
            (root / "library_img.png").write_bytes(make_png_bytes())

            self.assertEqual(len(list_media_models3d(root)), 2)
            self.assertEqual(len(list_media_images(root)), 1)
            self.assertIsNotNone(resolve_shot_model3d_path("artifact.glb", "project", stills_folder=stills_folder, output_dir=root))
            self.assertIsNotNone(resolve_shot_model3d_path("library_model.glb", "media", stills_folder=stills_folder, output_dir=root))
            self.assertIsNone(resolve_shot_model3d_path("../escape.glb", "media", stills_folder=stills_folder, output_dir=root))

            # Build export scene assets for an image shot with ready 3D model and a motion shot with ready 3D model
            still_img = stills_folder / "shot_0.png"
            still_img.write_bytes(make_png_bytes())
            shots = [
                {
                    "shot_id": "shot_1",
                    "start": 0.0,
                    "end": 4.0,
                    "fade": 0.0,
                    "mode": "image",
                    "model3d": compiled[0].model3d,
                },
                {
                    "shot_id": "shot_2",
                    "start": 4.0,
                    "end": 8.0,
                    "fade": 0.0,
                    "mode": "motion",
                    "hyperframe": {"template_id": "3d_artifact_showcase"},
                    "model3d": compiled[0].model3d,
                },
            ]
            assets = _build_scene_assets(shots, [still_img, None], stills_folder=stills_folder, output_dir=root)
            self.assertIn("/models3d/0.glb", assets["models3d_by_url"])
            self.assertIn("/models3d/1.glb", assets["models3d_by_url"])
            self.assertEqual(assets["timeline"][0]["model3d_url"], "/models3d/0.glb")
            # Shot with ready 3D model must NOT be collapsed as a static frame!
            self.assertEqual(_static_shot_index(assets["timeline"], 1.0), -1)
            # Exported HyperFrame HTML must embed the local loopback /models3d/1.glb URL with authoring=false!
            hf_html = assets["hyperframes_by_url"]["/hyperframes/1.html"].decode("utf-8")
            self.assertIn('data-has-model3d="true"', hf_html)
            self.assertIn('data-authoring="false"', hf_html)
            self.assertIn('data-src="/models3d/1.glb"', hf_html)


class SoundstageModel3DRouteTests(unittest.TestCase):
    def setUp(self):
        from h3_app.provenance import write_snapshot
        from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
        from h3_ui.soundstage.bindings import SoundstageActions
        from h3_ui.soundstage.handlers import SoundstageHandlers, SoundstageServices
        from h3_ui.soundstage.page import install_soundstage_page
        from h3_ui.soundstage.visuals import VideoExport

        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        drama3 = self.root / "outputs" / "h3" / "drama3"
        drama3.mkdir(parents=True)
        self.output_dir = self.root / "outputs" / "h3"
        self.runtime = SimpleNamespace(
            outputs_dir=self.root / "outputs",
            output_dir=self.output_dir,
            input_dir=self.root / "input",
            prompt_systems={"Sound Stage visuals": Path("prompts/prompt_soundstage_visuals.txt")},
        )
        self.mix = drama3 / f"doc_20261108-120000_{uuid.uuid4().hex}.mp3"
        self.mix.write_bytes(b"ID3")
        write_snapshot(self.mix, {
            "family": SOUNDSTAGE_FAMILY,
            "settings": {
                "duration": 8.0,
                "chunks": [{"name": "Host", "text": "Inspect the recovered beacon.", "take": "a" * 32, "start": 0.0, "end": 8.0,
                            "lines": [{"text": "Inspect the recovered beacon.", "start": 0.0, "end": 8.0}]}],
                "sounds": [],
            },
        })
        deps = SimpleNamespace(
            resolve_result=lambda name: drama3 / Path(name).name,
            runtime_config=lambda: self.runtime,
            generation_services=lambda: None,
        )
        self.image_gen_calls: list[dict] = []

        def fake_image_generate(engine, mode, prompt, references, options):
            out_png = self.root / f"concept_{len(self.image_gen_calls)}_{engine}.png"
            out_png.write_bytes(make_png_bytes((225, 225, 225, 255), (64, 64)))
            self.image_gen_calls.append({
                "engine": engine,
                "mode": mode,
                "prompt": prompt,
                "references": list(references),
                "options": dict(options),
            })
            yield ([str(out_png)], f"Generated concept image with {engine}")

        controller = SimpleNamespace(
            fields={
                "qwen__steps": SimpleNamespace(value=8),
                "flux3__steps": SimpleNamespace(value=8),
            },
            generate=fake_image_generate,
        )
        self.controller = controller
        export = VideoExport(
            controller,
            deps,
            lambda *a, **k: iter(()),
            [("Qwen Image", "qwen"), ("FLUX 3", "flux3")],
        )
        handlers = SoundstageHandlers(SoundstageServices(
            runtime_config=lambda: self.runtime,
            stage_file=lambda *args: "",
            generation_services=lambda: None,
            free_gpu=lambda: None,
        ))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_soundstage_page(
            app,
            SoundstageActions.of(handlers, interrupt=lambda *args, **kwargs: ""),
            store=self.store,
            output_dir=self.root / "outputs",
            takes_dir=lambda: self.root / "takes",
            runtime_config=lambda: self.runtime,
            video_export=export,
            gpu=True,
        )
        self.client = TestClient(app)
        self.client.get("/soundstage/api/boot")
        self.store.save_soundstage_project("3D Episode", {"text": "Host: Inspect the recovered beacon.", "shown_slots": 1, "video_limit": 2})
        self.store.mark_soundstage_generated("3D Episode", str(self.mix))
        plan = {
            "shots": [
                {"id": "shot_1", "cue": 0, "offset": 0.0, "start": 0.0, "transition": "cut", "beat": "Intro", "prompt": "Harbor view", "effects": []},
                {"id": "shot_2", "cue": 0, "offset": 0.5, "start": 4.0, "transition": "cut", "beat": "Beacon 3D", "prompt": "Beacon close-up", "effects": []},
            ],
        }
        res = self.client.post("/soundstage/api/project/video/reply", params={"name": "3D Episode"}, json={"reply": json.dumps(plan)})
        self.assertEqual(res.status_code, 200, res.text)

    def test_soundstage_3d_slot_upload_picker_serve_and_generate_from_media_image(self):
        name_q = {"name": "3D Episode"}
        boot = self.client.get("/soundstage/api/boot").json()
        self.assertTrue(any(t["id"] == "3d_artifact_showcase" for t in boot["video"]["hyperframe_templates"]))
        self.assertTrue(any(m["id"] == "turntable" for m in boot["video"]["model3d_motion_presets"]))

        # Enable HyperFrame + planned 3D object slot on Shot 2
        patch_res = self.client.patch("/soundstage/api/project/video/shot", params=name_q, json={
            "index": 1,
            "mode": "motion",
            "hyperframe": {"template_id": "3d_artifact_showcase"},
            "model3d": {
                "enabled": True,
                "state": "planned",
                "description": "Brass beacon relic",
                "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54},
                "window": {"start": 0.2, "end": 3.8},
                "motion": {"preset": "turntable", "lighting": "studio"},
            },
        })
        self.assertEqual(patch_res.status_code, 200, patch_res.text)
        row2 = patch_res.json()["video"]["plan"]["rows"][1]
        self.assertEqual(row2["model3d"]["state"], "planned")
        self.assertIsNone(row2["model3d_url"])

        # Corrupt .glb upload is rejected
        bad_up = self.client.post(
            "/soundstage/api/project/video/slot-model3d/upload",
            params=name_q,
            data={"index": "1"},
            files={"file": ("broken.glb", b"NOT_A_GLB_FILE_AT_ALL_1234", "model/gltf-binary")},
        )
        self.assertEqual(bad_up.status_code, 400)

        # Valid .glb upload attaches and serves on /video/model3d and inside /video/hyperframe
        good_up = self.client.post(
            "/soundstage/api/project/video/slot-model3d/upload",
            params=name_q,
            data={"index": "1"},
            files={"file": ("beacon.glb", make_minimal_glb(), "model/gltf-binary")},
        )
        self.assertEqual(good_up.status_code, 200, good_up.text)
        row2 = good_up.json()["video"]["plan"]["rows"][1]
        self.assertEqual(row2["model3d"]["state"], "ready")
        self.assertTrue(row2["model3d_url"])

        glb_resp = self.client.get(row2["model3d_url"])
        self.assertEqual(glb_resp.status_code, 200)
        self.assertEqual(glb_resp.headers["content-type"], "model/gltf-binary")
        self.assertTrue(glb_resp.content.startswith(b"glTF"))

        hf_resp = self.client.get(row2["hyperframe_url"])
        self.assertEqual(hf_resp.status_code, 200)
        self.assertIn('data-has-model3d="true"', hf_resp.text)
        self.assertIn("/soundstage/api/video/model3d?", hf_resp.text)

        # Add a raster image to Media output_dir and generate a 3D model for Shot 1 from it
        media_img = self.output_dir / "hero_prop.png"
        media_img.write_bytes(make_png_bytes((20, 180, 240, 255), (64, 64)))
        imgs = self.client.get("/soundstage/api/video/media-images", params=name_q).json()["items"]
        self.assertTrue(any(it["name"] == "hero_prop.png" for it in imgs))

        preview_b64 = base64.b64encode(make_png_bytes()).decode("ascii")

        def fake_image_to_3d(**kwargs):
            out = Path(kwargs["output_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(make_minimal_glb())
            return {"output_path": str(out), "vertices": 3, "faces": 1, "preview_png_base64": preview_b64}

        with patch("h3_app.kandinsky3d.image_to_3d", side_effect=fake_image_to_3d) as mock_k3d, \
             patch("h3_gpu.is_cpu_only", return_value=False):
            gen_res = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 0,
                "source_kind": "media_image",
                "media_image": "hero_prop.png",
                "with_texture": True,
            })
            self.assertEqual(gen_res.status_code, 200, gen_res.text)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                proj = self.client.get("/soundstage/api/project", params=name_q).json()
                r0 = proj["video"]["plan"]["rows"][0]
                if r0.get("model3d") and r0["model3d"].get("state") == "ready":
                    break
                time.sleep(0.05)
        self.assertTrue(mock_k3d.called)
        self.assertEqual(Path(mock_k3d.call_args.kwargs["input_path"]).name, "hero_prop.png")
        proj = self.client.get("/soundstage/api/project", params=name_q).json()
        self.assertEqual(proj["video"]["plan"]["rows"][0]["model3d"]["state"], "ready")
        # Generated 3D object is ALSO discoverable in Media Library picker!
        media_models = self.client.get("/soundstage/api/video/media-models3d", params=name_q).json()["items"]
        self.assertTrue(any(it["name"].startswith("kandinsky3d_") and it["name"].endswith(".glb") for it in media_models))

    def test_model3d_image_engine_resolution_and_clean_prompt_composition(self):
        from h3_app.errors import H3Error

        engines = [("Qwen Image", "qwen"), ("FLUX 3", "flux3")]
        settings = {"engine": "qwen", "model3d_engine": "", "style": "Watercolor ink wash with golden highlights"}

        # No separate 3D model selected -> falls back to draw-shots model
        self.assertEqual(resolve_model3d_image_engine({}, settings, engines), ("qwen", "Qwen Image"))
        # Project-level 3D image model overrides draw-shots model
        self.assertEqual(
            resolve_model3d_image_engine({}, {**settings, "model3d_engine": "flux3"}, engines),
            ("flux3", "FLUX 3"),
        )
        # Per-shot image_engine overrides project-level 3D image model
        self.assertEqual(
            resolve_model3d_image_engine({"image_engine": "qwen"}, {**settings, "model3d_engine": "flux3"}, engines),
            ("qwen", "Qwen Image"),
        )
        # Explicit request parameter overrides everything
        self.assertEqual(
            resolve_model3d_image_engine({"image_engine": "qwen"}, settings, engines, requested="flux3"),
            ("flux3", "FLUX 3"),
        )
        # Unknown requested engine raises H3Error
        with self.assertRaises(H3Error):
            resolve_model3d_image_engine({}, settings, engines, requested="unknown_model")

        # Clean-background concept prompt honors match_style
        p_styled = compose_model3d_concept_prompt(
            {"description": "Brass antique astrolabe", "match_style": True},
            {"beat": "Fallback beat"},
            settings,
            0,
        )
        self.assertIn("Brass antique astrolabe", p_styled)
        self.assertIn("clean solid uniform neutral light-grey studio background", p_styled)
        self.assertIn("Watercolor ink wash with golden highlights", p_styled)

        p_plain = compose_model3d_concept_prompt(
            {"description": "Brass antique astrolabe", "match_style": False},
            {"beat": "Fallback beat"},
            settings,
            0,
        )
        self.assertIn("Brass antique astrolabe", p_plain)
        self.assertIn("clean solid uniform neutral light-grey studio background", p_plain)
        self.assertNotIn("Watercolor ink wash with golden highlights", p_plain)

    def test_soundstage_text_to_3d_uses_draw_shots_model_by_default_and_respects_overrides(self):
        name_q = {"name": "3D Episode"}
        proj0 = self.client.get("/soundstage/api/project", params=name_q).json()
        self.assertEqual(proj0["video"]["engine"], "qwen")
        self.assertEqual(proj0["video"]["model3d_engine"], "")

        # Enable Shot 1's 3D slot with a text description (no separate 3D image model selected)
        patch_res = self.client.patch("/soundstage/api/project/video/shot", params=name_q, json={
            "index": 0,
            "model3d": {
                "enabled": True,
                "state": "planned",
                "description": "Brass antique astrolabe with engraved rings",
                "match_style": True,
            },
        })
        self.assertEqual(patch_res.status_code, 200, patch_res.text)

        preview_b64 = base64.b64encode(make_png_bytes()).decode("ascii")

        def fake_image_to_3d(**kwargs):
            out = Path(kwargs["output_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(make_minimal_glb())
            return {"output_path": str(out), "vertices": 120, "faces": 240, "preview_png_base64": preview_b64}

        def wait_until_idle():
            deadline = time.time() + 5.0
            while time.time() < deadline:
                p = self.client.get("/soundstage/api/project", params=name_q).json()
                vr = p.get("video_run")
                if not vr or not vr.get("active"):
                    return p
                time.sleep(0.05)
            self.fail("3D generation background job did not finish in time")

        with patch("h3_app.kandinsky3d.image_to_3d", side_effect=fake_image_to_3d) as mock_k3d, \
             patch("h3_gpu.is_cpu_only", return_value=False):
            # 1) Default source_kind="text" with no separate 3D model -> uses draw shots model ("qwen")!
            gen1 = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 0,
            })
            self.assertEqual(gen1.status_code, 200, gen1.text)
            proj1 = wait_until_idle()
            self.assertFalse(proj1.get("video_run", {}).get("error"), proj1.get("video_run"))
            self.assertEqual(len(self.image_gen_calls), 1)
            self.assertEqual(self.image_gen_calls[0]["engine"], "qwen")
            self.assertEqual(self.image_gen_calls[0]["mode"], "Text to image")
            self.assertIn("Brass antique astrolabe with engraved rings", self.image_gen_calls[0]["prompt"])
            self.assertIn("clean solid uniform neutral light-grey studio background", self.image_gen_calls[0]["prompt"])
            self.assertTrue(mock_k3d.called)
            self.assertIn("-concept.png", Path(mock_k3d.call_args.kwargs["input_path"]).name)
            self.assertTrue(mock_k3d.call_args.kwargs["force_offload"])

            row0 = proj1["video"]["plan"]["rows"][0]
            self.assertEqual(row0["model3d"]["state"], "ready")
            self.assertTrue(row0["model3d"]["concept_image"].endswith("-concept.png"))
            self.assertTrue(row0["model3d_concept_url"])
            concept_resp = self.client.get(row0["model3d_concept_url"])
            self.assertEqual(concept_resp.status_code, 200)
            self.assertTrue(concept_resp.headers["content-type"].startswith("image/"))

            # 2) Choose a separate project-level 3D image model ("flux3") while keeping draw-shots on "qwen"
            set_m3d = self.client.patch("/soundstage/api/project/video", params=name_q, json={
                "video_model3d_engine": "flux3",
            })
            self.assertEqual(set_m3d.status_code, 200, set_m3d.text)
            self.assertEqual(set_m3d.json()["video"]["engine"], "qwen")
            self.assertEqual(set_m3d.json()["video"]["model3d_engine"], "flux3")

            gen2 = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 1,
                "prompt": "Glazed ceramic teapot",
                "match_style": False,
            })
            self.assertEqual(gen2.status_code, 200, gen2.text)
            proj2 = wait_until_idle()
            self.assertFalse(proj2.get("video_run", {}).get("error"), proj2.get("video_run"))
            self.assertEqual(len(self.image_gen_calls), 2)
            self.assertEqual(self.image_gen_calls[1]["engine"], "flux3")
            self.assertIn("Glazed ceramic teapot", self.image_gen_calls[1]["prompt"])
            self.assertNotIn(proj2["video"]["style"], self.image_gen_calls[1]["prompt"])

            # 3) Reset project-level 3D image model back to "" (inherit draw shots) and override per-shot
            clear_m3d = self.client.patch("/soundstage/api/project/video", params=name_q, json={
                "video_model3d_engine": "",
            })
            self.assertEqual(clear_m3d.status_code, 200, clear_m3d.text)
            self.assertEqual(clear_m3d.json()["video"]["model3d_engine"], "")

            bad_eng = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 1,
                "image_engine": "does_not_exist",
            })
            self.assertEqual(bad_eng.status_code, 400)

            gen3 = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 1,
                "image_engine": "flux3",
            })
            self.assertEqual(gen3.status_code, 200, gen3.text)
            proj3 = wait_until_idle()
            self.assertFalse(proj3.get("video_run", {}).get("error"), proj3.get("video_run"))
            self.assertEqual(len(self.image_gen_calls), 3)
            self.assertEqual(self.image_gen_calls[2]["engine"], "flux3")
            self.assertEqual(proj3["video"]["plan"]["rows"][1]["model3d"]["image_engine"], "flux3")

    def test_soundstage_guided_two_step_concept_prepare_rgba_and_build_from_concept(self):
        import numpy as np

        name_q = {"name": "3D Episode"}
        # Nano Banana prompt requests native transparent RGBA and forbids painted checkerboards
        nb_prompt = compose_model3d_concept_prompt(
            {"description": "Anime mage figurine", "match_style": False},
            {"beat": "Hero figurine"},
            {"style": "Cinematic"},
            0,
            image_engine="nano_banana",
        )
        self.assertIn("true empty transparent background", nb_prompt)
        self.assertIn("checkerboard", nb_prompt)

        def wait_until_idle():
            deadline = time.time() + 5.0
            while time.time() < deadline:
                p = self.client.get("/soundstage/api/project", params=name_q).json()
                vr = p.get("video_run")
                if not vr or not vr.get("active"):
                    return p
                time.sleep(0.05)
            self.fail("Soundstage 3D job did not finish in time")

        # Make our fake concept generator return a baked-checkerboard opaque RGB image
        yy, xx = np.mgrid[0:64, 0:64]
        tiles = ((yy // 8) + (xx // 8)) % 2
        cb_arr = np.broadcast_to(np.where(tiles[..., None] == 0, 192, 214).astype(np.uint8), (64, 64, 3)).copy()
        cb_arr[14:50, 18:46] = (230, 175, 130)

        def fake_cb_generate(engine, mode, prompt, references, options):
            out_png = self.root / f"cb_concept_{len(self.image_gen_calls)}_{engine}.png"
            Image.fromarray(cb_arr, mode="RGB").save(out_png)
            self.image_gen_calls.append({"engine": engine, "mode": mode, "prompt": prompt})
            yield ([str(out_png)], f"Generated checkerboard concept with {engine}")

        preview_b64 = base64.b64encode(make_png_bytes()).decode("ascii")

        def fake_image_to_3d(**kwargs):
            out = Path(kwargs["output_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(make_minimal_glb())
            return {"output_path": str(out), "vertices": 90, "faces": 180, "preview_png_base64": preview_b64}

        # Step 1: Generate concept image ONLY (does not call Kandinsky3D yet)
        with patch.object(self.controller, "generate", fake_cb_generate), \
             patch("h3_app.kandinsky3d.image_to_3d", side_effect=fake_image_to_3d) as mock_k3d, \
             patch("h3_gpu.is_cpu_only", return_value=False):
            step1 = self.client.post("/soundstage/api/project/video/slot-model3d/concept", params=name_q, json={
                "index": 0,
                "prompt": "Anime mage figurine",
                "match_style": False,
            })
            self.assertEqual(step1.status_code, 200, step1.text)
            proj1 = wait_until_idle()
            self.assertFalse(proj1.get("video_run", {}).get("error"), proj1.get("video_run"))
            self.assertEqual(len(self.image_gen_calls), 1)
            self.assertFalse(mock_k3d.called)
            row0 = proj1["video"]["plan"]["rows"][0]
            self.assertTrue(row0["model3d"]["concept_image"].endswith("-concept.png"))
            self.assertEqual(row0["model3d"]["state"], "planned")

            # Step 1b: Inspect concept -> detects baked checkerboard, then convert to clean RGBA!
            insp = self.client.post("/soundstage/api/project/video/slot-model3d/prepare", params=name_q, json={
                "index": 0,
                "source_kind": "concept",
                "inspect_only": True,
            })
            self.assertEqual(insp.status_code, 200, insp.text)
            self.assertEqual(insp.json()["background_kind"], "checkerboard")

            prep = self.client.post("/soundstage/api/project/video/slot-model3d/prepare", params=name_q, json={
                "index": 0,
                "source_kind": "concept",
                "background_mode": "auto",
                "apply_to_concept": True,
            })
            self.assertEqual(prep.status_code, 200, prep.text)
            prep_data = prep.json()
            self.assertEqual(prep_data["method_used"], "checkerboard")
            self.assertIn("clean transparent RGBA", prep_data["message"])

            # Re-inspecting Shot 1's concept now reports true transparent RGBA!
            insp2 = self.client.post("/soundstage/api/project/video/slot-model3d/prepare", params=name_q, json={
                "index": 0,
                "source_kind": "concept",
                "inspect_only": True,
            })
            self.assertEqual(insp2.status_code, 200, insp2.text)
            self.assertEqual(insp2.json()["background_kind"], "alpha")
            self.assertTrue(insp2.json()["has_alpha"])

            # Step 2: Build 3D directly from the confirmed RGBA concept image (NO second image generation!)
            step2 = self.client.post("/soundstage/api/project/video/slot-model3d/generate", params=name_q, json={
                "index": 0,
                "source_kind": "concept",
                "background_mode": "alpha",
                "sam31_prompt": "anime mage",
                "with_texture": True,
            })
            self.assertEqual(step2.status_code, 200, step2.text)
            proj2 = wait_until_idle()
            self.assertFalse(proj2.get("video_run", {}).get("error"), proj2.get("video_run"))
            self.assertEqual(len(self.image_gen_calls), 1)  # Did NOT re-generate image!
            self.assertTrue(mock_k3d.called)
            self.assertEqual(mock_k3d.call_args.kwargs["background_mode"], "alpha")
            self.assertEqual(mock_k3d.call_args.kwargs["sam31_prompt"], "anime mage")
            self.assertEqual(proj2["video"]["plan"]["rows"][0]["model3d"]["state"], "ready")


class SoundstageWorkshop3DIntegrationTests(unittest.TestCase):
    """Verify Soundstage review/validate, project transfer, and soundstage-workshop CLI for 3D objects."""

    def _make_runtime(self, workspace: Path):
        from dataclasses import replace
        from h3_app.config import RuntimeConfig

        outputs_dir = workspace / "outputs"
        output_dir = outputs_dir / "h3"
        state_dir = workspace / "state"
        input_dir = workspace / "input"
        for d in (outputs_dir, output_dir, state_dir, input_dir):
            d.mkdir(parents=True, exist_ok=True)
        store = WorkspaceStore(state_dir)
        runtime = replace(
            RuntimeConfig.from_environment(Path.cwd()),
            input_root=input_dir,
            output_root=output_dir,
            outputs_dir=outputs_dir,
            thumbnail_root=outputs_dir / ".thumbnails",
        )
        return store, runtime

    def _seed_project(self, workspace: Path, *, name: str = "Workshop 3D Demo", shots: list[dict] | None = None):
        from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
        from h3_app.provenance import write_snapshot
        from h3_app.soundstage import visuals
        from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
        from h3_ui.soundstage.project_visuals import save_project_plan

        store, runtime = self._make_runtime(workspace)
        drama3 = runtime.output_dir / "drama3"
        drama3.mkdir(parents=True, exist_ok=True)
        mix = drama3 / f"demo_20261231-100000_{uuid.uuid4().hex}.mp3"
        mix.write_bytes(b"ID3")
        write_snapshot(mix, {
            "family": SOUNDSTAGE_FAMILY,
            "settings": {
                "duration": 8.0,
                "chunks": [{
                    "name": "Host",
                    "text": "Inspect the antique astrolabe and recovered beacon.",
                    "take": "a" * 32,
                    "start": 0.0,
                    "end": 8.0,
                    "lines": [{"text": "Inspect the antique astrolabe and recovered beacon.", "start": 0.0, "end": 8.0}],
                }],
                "sounds": [],
            },
        })
        stills_folder = visuals.stills_dir(mix, runtime.output_dir)
        models_dir = stills_folder / "models3d"
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "shot_1-demo.glb").write_bytes(make_minimal_glb())
        (models_dir / "shot_1-demo-concept.png").write_bytes(make_png_bytes((225, 225, 225, 255), (64, 64)))

        lib_m3d = runtime.output_dir / "kandinsky3d" / "library_artifact.glb"
        lib_m3d.parent.mkdir(parents=True, exist_ok=True)
        lib_m3d.write_bytes(make_minimal_glb())

        data = {
            "text": "Host: [warm, steady] Inspect the antique astrolabe and recovered beacon.",
            "script_mode": DRAMA3_SCRIPT_ADVANCED,
            "shown_slots": 1,
            "voice_0_save_name": "Host",
            "voice_0_preset": "Upload voice",
            "voice_0_description": "Male documentary narrator in his 40s, warm baritone, measured pace. Clean dry studio speech, no music or noise.",
            "voice_0_preview_text": "Good evening. Tonight we examine two remarkable instruments recovered from the archive.",
            "video_engine": "qwen",
            "video_model3d_engine": "flux3",
            "video_limit": 2,
            "video_style": visuals.STYLE_PRESETS[visuals.DEFAULT_STYLE],
            "video_orientation": "landscape",
        }
        store.save_soundstage_project(name, data)
        store.mark_soundstage_generated(name, str(mix))

        plan = {
            "characters": {},
            "locations": {},
            "props": {"astrolabe": "Engraved brass astrolabe"},
            "shots": shots if shots is not None else [
                {
                    "id": "shot_1",
                    "cue": 0,
                    "offset": 0.0,
                    "start": 0.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Astrolabe 3D showcase",
                    "prompt": "Clean studio display of @astrolabe",
                    "effects": [],
                    "hyperframe": {"template_id": "3d_artifact_showcase"},
                    "model3d": {
                        "enabled": True,
                        "state": "ready",
                        "source": "generate",
                        "description": "Engraved brass antique astrolabe",
                        "media_file": "shot_1-demo.glb",
                        "origin": "project",
                        "concept_image": "shot_1-demo-concept.png",
                        "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54, "radius": 14, "fit": "cover"},
                        "window": {"start": 0.2, "end": 3.8},
                        "motion": {"preset": "turntable", "lighting": "studio"},
                    },
                },
                {
                    "id": "shot_2",
                    "cue": 0,
                    "offset": 0.5,
                    "start": 4.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Planned beacon 3D",
                    "prompt": "Beacon close-up",
                    "effects": [],
                    "hyperframe": {"template_id": "3d_artifact_showcase"},
                    "model3d": {
                        "enabled": True,
                        "state": "planned",
                        "description": "Brass harbor beacon housing",
                        "rect": {"preset": "pip", "x": 66, "y": 32, "w": 30, "h": 32, "radius": 14, "fit": "cover"},
                        "window": {"start": 0.0, "end": 3.6},
                        "motion": {"preset": "hero_arc", "lighting": "warm"},
                    },
                },
            ],
        }
        save_project_plan(store, name, mix, data["video_style"], 2, plan, runtime=lambda: runtime)
        return store, runtime, mix, stills_folder

    def test_review_validates_model3d_slots_safe_band_windows_and_glb_integrity(self):
        from h3_app.soundstage.review import review_project

        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws_ok"
            store, runtime, _mix, stills_folder = self._seed_project(ws)
            report = review_project(store, runtime, "Workshop 3D Demo")
            m3d_errors = [i for i in report["issues"] if i["severity"] == "error" and "model3d" in i["id"]]
            self.assertEqual(m3d_errors, [], f"Unexpected 3D errors: {m3d_errors}")
            # Planned 3D slot appears as a review warning but does NOT fail CLI validate (--strict)
            self.assertTrue(any(i["id"].endswith(":planned_model3d") for i in report["issues"]))
            self.assertFalse(any("3D" in e for e in report["errors"]))

            # Now seed broken 3D slots: outside safe band, invalid window, corrupt GLB, missing GLB
            (stills_folder / "models3d" / "corrupt.glb").write_bytes(b"NOT_GLTF_HEADER_DATA")
            bad_shots = [
                {
                    "id": "shot_1",
                    "cue": 0,
                    "offset": 0.0,
                    "start": 0.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Bad 3D bounds & corrupt file",
                    "prompt": "Astrolabe",
                    "effects": [],
                    "model3d": {
                        "enabled": True,
                        "state": "ready",
                        "description": "",
                        "media_file": "corrupt.glb",
                        "origin": "project",
                        "rect": {"preset": "custom", "x": 50, "y": 40, "w": 40, "h": 40},
                        "window": {"start": 3.0, "end": 1.0},
                    },
                },
                {
                    "id": "shot_2",
                    "cue": 0,
                    "offset": 0.5,
                    "start": 4.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Missing ready GLB",
                    "prompt": "Beacon",
                    "effects": [],
                    "model3d": {
                        "enabled": True,
                        "state": "ready",
                        "description": "Beacon",
                        "media_file": "does_not_exist.glb",
                        "origin": "project",
                        "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54},
                        "window": {"start": 0.0, "end": 3.5},
                    },
                },
            ]
            ws_bad = Path(tmp) / "ws_bad"
            store_b, runtime_b, _mix_b, stills_b = self._seed_project(ws_bad, shots=bad_shots)
            (stills_b / "models3d" / "corrupt.glb").write_bytes(b"NOT_GLTF_HEADER_DATA")
            rep_bad = review_project(store_b, runtime_b, "Workshop 3D Demo")
            ids = {i["id"] for i in rep_bad["issues"]}
            self.assertIn("composition:shot_1:model3d_safe_band", ids)
            safe_issue = next(i for i in rep_bad["issues"] if i["id"] == "composition:shot_1:model3d_safe_band")
            self.assertEqual(safe_issue["action"], "fit_safe_area")
            self.assertEqual(safe_issue.get("slot_kind"), "model3d")
            self.assertIn("video:shot_1:model3d_invalid_window", ids)
            self.assertIn("video:shot_1:invalid_model3d_glb", ids)
            self.assertIn("video:shot_1:missing_model3d_prompt", ids)
            self.assertIn("video:shot_2:missing_model3d_disk", ids)

    def test_project_transfer_bundles_project_and_media_model3d_assets(self):
        from h3_app.project_transfer.service import export_project_archive, import_project_archive
        from h3_app.soundstage import visuals
        from h3_app.soundstage.review import review_project

        with TemporaryDirectory() as tmp:
            src_ws = Path(tmp) / "src"
            dst_ws = Path(tmp) / "dst"
            media_shots = [
                {
                    "id": "shot_1",
                    "cue": 0,
                    "offset": 0.0,
                    "start": 0.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Project-owned 3D",
                    "prompt": "Astrolabe",
                    "effects": [],
                    "model3d": {
                        "enabled": True,
                        "state": "ready",
                        "description": "Brass astrolabe",
                        "media_file": "shot_1-demo.glb",
                        "origin": "project",
                        "concept_image": "shot_1-demo-concept.png",
                        "rect": {"preset": "split", "x": 50, "y": 10, "w": 46, "h": 54},
                        "window": {"start": 0.0, "end": 3.5},
                    },
                },
                {
                    "id": "shot_2",
                    "cue": 0,
                    "offset": 0.5,
                    "start": 4.0,
                    "transition": "cut",
                    "mode": "motion",
                    "beat": "Media-picked 3D",
                    "prompt": "Library artifact",
                    "effects": [],
                    "model3d": {
                        "enabled": True,
                        "state": "ready",
                        "description": "Recovered library artifact",
                        "media_file": "kandinsky3d/library_artifact.glb",
                        "origin": "media",
                        "rect": {"preset": "pip", "x": 66, "y": 32, "w": 30, "h": 32},
                        "window": {"start": 0.0, "end": 3.5},
                    },
                },
            ]
            src_store, src_rt, _mix, _stills = self._seed_project(src_ws, shots=media_shots)
            dst_store, dst_rt = self._make_runtime(dst_ws)

            archive_path = Path(tmp) / "export.zip"
            export_project_archive("soundstage", "Workshop 3D Demo", archive_path, store=src_store, runtime=src_rt)
            import_project_archive(archive_path, store=dst_store, runtime=dst_rt, conflict="overwrite")

            dst_data, dst_result = dst_store.soundstage_project("Workshop 3D Demo")
            self.assertIsNotNone(dst_result)
            dst_stills = visuals.stills_dir(Path(dst_result), dst_rt.output_dir)
            self.assertTrue((dst_stills / "models3d" / "shot_1-demo.glb").is_file())
            self.assertTrue((dst_stills / "models3d" / "shot_1-demo-concept.png").is_file())
            # Media-picked .glb was bundled and promoted to project-owned models3d/
            dst_shot2_m3d = dst_data["visual_plan"]["plan"]["shots"][1]["model3d"]
            self.assertEqual(dst_shot2_m3d["origin"], "project")
            self.assertTrue((dst_stills / "models3d" / dst_shot2_m3d["media_file"]).is_file())
            # Destination project passes review with zero 3D errors even though dst Media Library is empty!
            dst_rep = review_project(dst_store, dst_rt, "Workshop 3D Demo")
            self.assertFalse(any("model3d" in i["id"] and i["severity"] == "error" for i in dst_rep["issues"]), dst_rep["issues"])

    def test_workshop_sync_cli_inspect_validate_preflight_and_impact_for_3d_slots(self):
        import shutil
        import subprocess
        import sys

        cli = Path(".agents/skills/soundstage-workshop/scripts/workshop_sync.py").resolve()
        self.assertTrue(cli.is_file())

        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws_cli"
            self._seed_project(ws)

            def run_cli(*args: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [sys.executable, str(cli), *args],
                    cwd=Path.cwd(),
                    capture_output=True,
                    text=True,
                    check=False,
                )

            ins = run_cli("inspect", "--workspace", str(ws), "--project", "Workshop 3D Demo")
            self.assertEqual(ins.returncode, 0, ins.stderr)
            self.assertIn("3D object image model: flux3", ins.stdout)
            self.assertIn("3d=ready split", ins.stdout)
            self.assertIn("+concept", ins.stdout)
            self.assertIn("3d=planned pip", ins.stdout)
            self.assertIn("motion=hero_arc", ins.stdout)

            val = run_cli("validate", "--workspace", str(ws), "--project", "Workshop 3D Demo")
            self.assertEqual(val.returncode, 0, val.stdout + val.stderr)
            self.assertIn("VALIDATION PASSED!", val.stdout)

            if shutil.which("node"):
                imp = run_cli("impact", "--workspace", str(ws), "--project", "Workshop 3D Demo")
                self.assertEqual(imp.returncode, 0, imp.stderr)
                imp_data = json.loads(imp.stdout)
                self.assertEqual(imp_data["generateModel3d"], ["shot_2"])

                imp_all = run_cli("impact", "--workspace", str(ws), "--project", "Workshop 3D Demo", "--all")
                self.assertEqual(imp_all.returncode, 0, imp_all.stderr)
                self.assertEqual(json.loads(imp_all.stdout)["generateModel3d"], ["shot_1", "shot_2"])

                pf = run_cli("preflight", "--workspace", str(ws), "--project", "Workshop 3D Demo", "--json")
                self.assertEqual(pf.returncode, 0, pf.stderr)
                pf_data = json.loads(pf.stdout)
                self.assertTrue(
                    any("Shot 2 · Missing 3D object" in it.get("label", "") for it in pf_data["issues"]),
                    pf_data["issues"],
                )


class Kandinsky3DFacePresetTests(unittest.TestCase):
    def test_face_preset_resolution_and_strict_validation(self):
        from h3_app import catalog, kandinsky3d
        from h3_app.errors import H3Error

        # Default replaces old 50,000 with standard_prop (36,000)
        self.assertEqual(catalog.KANDINSKY3D_DEFAULT_FACE_PRESET, "standard_prop")
        self.assertEqual(catalog.KANDINSKY3D_DEFAULT_MAX_FACES, 36_000)
        default_opts = kandinsky3d.parse_kandinsky3d_options({})
        self.assertEqual(default_opts["face_preset"], "standard_prop")
        self.assertEqual(default_opts["max_faces"], 36_000)

        # Named presets deterministically select their triangle budget even if stale max_faces was sent
        for preset_id, expected_faces in (
            ("simple_object", 16_000),
            ("standard_prop", 36_000),
            ("complex_character", 64_000),
            ("high_detail", 100_000),
        ):
            opts = kandinsky3d.parse_kandinsky3d_options(
                {"face_preset": preset_id, "max_faces": 36_000},
                strict=True,
            )
            self.assertEqual(opts["face_preset"], preset_id)
            self.assertEqual(opts["max_faces"], expected_faces)

        # Custom preset respects explicit max_faces; omitted preset infers matching preset or custom
        custom_opts = kandinsky3d.parse_kandinsky3d_options(
            {"face_preset": "custom", "max_faces": 48_000},
            strict=True,
        )
        self.assertEqual(custom_opts["face_preset"], "custom")
        self.assertEqual(custom_opts["max_faces"], 48_000)

        inferred_char = kandinsky3d.parse_kandinsky3d_options({"max_faces": 64_000}, strict=True)
        self.assertEqual(inferred_char["face_preset"], "complex_character")
        self.assertEqual(inferred_char["max_faces"], 64_000)

        inferred_custom = kandinsky3d.parse_kandinsky3d_options({"max_faces": 22_000}, strict=True)
        self.assertEqual(inferred_custom["face_preset"], "custom")
        self.assertEqual(inferred_custom["max_faces"], 22_000)

        with self.assertRaises(H3Error):
            kandinsky3d.parse_kandinsky3d_options({"face_preset": "ultra_million"}, strict=True)

    def test_soundstage_model3d_slot_persists_face_preset(self):
        slot = normalize_model3d_slot({
            "enabled": True,
            "state": "planned",
            "description": "Armored valkyrie figurine",
            "face_preset": "complex_character",
        })
        self.assertIsNotNone(slot)
        self.assertEqual(slot["face_preset"], "complex_character")
        self.assertEqual(slot["max_faces"], 64_000)

        slot_custom = normalize_model3d_slot({
            "enabled": True,
            "state": "planned",
            "description": "Custom prop",
            "max_faces": 24_000,
        })
        self.assertIsNotNone(slot_custom)
        self.assertEqual(slot_custom["face_preset"], "custom")
        self.assertEqual(slot_custom["max_faces"], 24_000)


if __name__ == "__main__":
    unittest.main()
