"""Verification suite for Kandinsky3D Geometry & PBR Texture in unified `h3-serve`.

Covers:
1. Registry auto-detection, checkpoint completeness, aliases, footprints, spec signatures,
   Workshop snapshot specs, and System page runner catalog parity.
2. Zero-Blender native six-view orthographic rasterizer (`render_six_view_native`) including
   exact inverse-projection mathematical round-trip against `world_to_camera`, plus multi-view
   shaded turnaround & contact-sheet rendering (`render_mesh_views`) for untextured and textured meshes.
3. Conditioning RGBA + external mask compositing (SAM 3.1 / Ming-Image synergy) and FlexGEMM
   Triton 3.6+ compatibility patching.
4. `Kandinsky3DGeometryRunner` & `Kandinsky3DTextureRunner` HTTP + SSE routes (`/v1/vision/mesh3d`,
   `/v1/vision/texture3d`, `/v1/vision/mesh3d/render`), 400/403 media path & extension guards,
   `max_faces` restoration, step-level cancellation, and pinned-RAM `/sleep` -> `/wake_up` parity.
5. High-level Studio client (`h3_app.kandinsky3d`): weight layout, SAM 3.1 auto-masking,
   two-stage `image_to_3d` geometry release before texturing, and `release_for_job`.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from h3_app import kandinsky3d as k3d_client
from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models import kandinsky3d as k3d
from h3_app.serve.routes import mesh3d
from h3_app.serve.models.kandinsky3d import (
    DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
    DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
    Kandinsky3DGeometryRunner,
    Kandinsky3DTextureRunner,
    build_box_island_uv_atlas,
    patch_flex_gemm_triton_kernels,
    prepare_conditioning_rgba,
    prepare_mesh_uv_fast,
    render_mesh_views,
    render_six_view_native,
)
from h3_app.serve.registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    is_complete_checkpoint_dir,
    kind_aliases,
)


# Mirrors the module-level stage lookup used by upstream run_def.
def f2_fill():
    raise AssertionError("Expected a mocked texture fill stage")


def _make_png_bytes(
    width: int = 32,
    height: int = 32,
    mode: str = "RGBA",
    color: tuple[int, ...] = (180, 90, 60, 255),
    *,
    transparent_border: bool = True,
) -> bytes:
    if mode == "RGBA" and transparent_border:
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        arr = np.asarray(img, dtype=np.uint8).copy()
        arr[4 : height - 4, 4 : width - 4] = color[:4]
        img = Image.fromarray(arr, mode="RGBA")
    else:
        img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_unit_cube_mesh(*, textured: bool = False) -> SimpleNamespace:
    # 8 vertices of a cube centered at origin with side length 1.0 (Y-up GLB space)
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    # Outward-wound triangles
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    v_norm = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    visual = None
    if textured:
        uv = np.array(
            [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]] * 2,
            dtype=np.float32,
        )
        tex = Image.new("RGB", (16, 16), (200, 120, 40))
        visual = SimpleNamespace(
            uv=uv,
            image=tex,
            material=SimpleNamespace(baseColorTexture=tex),
        )

    def _export(file_type: str = "glb") -> bytes:
        assert file_type == "glb"
        return b"glTF\x02\x00\x00\x00FAKE_K3D_GLB_DATA"

    return SimpleNamespace(
        vertices=verts,
        faces=faces,
        vertex_normals=v_norm,
        visual=visual,
        is_watertight=True,
        export=_export,
    )


class _TinySubmodule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))


class _FakeGeometryPipeline:
    def __init__(self) -> None:
        self.image_encoder = _TinySubmodule()
        self.coarse_transformer = _TinySubmodule()
        self.coarse_vae = _TinySubmodule()
        self.transformer = _TinySubmodule()
        self.vae = _TinySubmodule()
        self.postprocess = {"n_faces": 1_500_000}
        self._stage_device = torch.device("cpu")
        self.last_call_kwargs: dict = {}
        self.observed_n_faces: list[int] = []

    def __call__(self, image, **kwargs):
        self.last_call_kwargs = dict(kwargs)
        self.observed_n_faces.append(int(self.postprocess["n_faces"]))
        cb = kwargs.get("callback_on_step_end")
        if cb is not None:
            for idx in range(2):
                cb(self, idx, 0.5, {"stage": "coarse"})
            for idx in range(2):
                cb(self, idx, 0.25, {"stage": "detail"})
        mesh = _make_unit_cube_mesh(textured=False)
        coarse = [mesh] if kwargs.get("return_intermediates") else None
        return SimpleNamespace(meshes=[mesh], coarse_meshes=coarse)


class _FakeTexturePipeline:
    def __init__(self) -> None:
        self.transformer = _TinySubmodule()
        self.vae = _TinySubmodule()
        self.hooks_removed = 0
        self.last_call_kwargs: dict = {}

    def remove_all_hooks(self) -> None:
        self.hooks_removed += 1

    def __call__(self, image, mesh, **kwargs):
        self.last_call_kwargs = dict(kwargs)
        out_mesh = _make_unit_cube_mesh(textured=True)
        albedo = Image.new("RGB", (32, 32), (210, 140, 80))
        mr = Image.new("RGB", (32, 32), (0, 180, 30))
        return SimpleNamespace(
            mesh=out_mesh,
            albedo_texture=albedo,
            metallic_roughness_texture=mr,
        )


def _create_fake_geo_dir(root: Path) -> Path:
    geo = root / "Kandinsky3D-geo"
    geo.mkdir(parents=True, exist_ok=True)
    (geo / "model_index.json").write_text(
        json.dumps({"_class_name": "Kandinsky3DGeometryPipeline"}), encoding="utf-8"
    )
    for sub in ("coarse_transformer", "coarse_vae", "transformer", "vae"):
        sub_dir = geo / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "config.json").write_text("{}", encoding="utf-8")
        (sub_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"stub")
    return geo


def _create_fake_tex_dir(root: Path) -> Path:
    tex = root / "Kandinsky3D-tex"
    tex.mkdir(parents=True, exist_ok=True)
    (tex / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Kandinsky3DTexturePipeline",
                "transformer": ["kandinsky3d.models.transformers.cogview_texture", "Kandinsky3DTextureTransformer"],
            }
        ),
        encoding="utf-8",
    )
    for sub in ("transformer", "vae"):
        sub_dir = tex / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "config.json").write_text("{}", encoding="utf-8")
        (sub_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"stub")
    return tex


class TestKandinsky3DRegistryAndCatalog(unittest.TestCase):
    def test_checkpoint_completeness_inference_and_signatures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-k3d-reg-") as td:
            root = Path(td)
            geo = _create_fake_geo_dir(root)
            tex = _create_fake_tex_dir(root)

            self.assertTrue(is_complete_checkpoint_dir(geo, "kandinsky3d_geo"))
            self.assertFalse(is_complete_checkpoint_dir(geo, "kandinsky3d_tex"))
            self.assertTrue(is_complete_checkpoint_dir(tex, "kandinsky3d_tex"))
            self.assertFalse(is_complete_checkpoint_dir(tex, "kandinsky3d_geo"))

            self.assertEqual(infer_model_kind("ai-forever/Kandinsky3D-geo", geo), "kandinsky3d_geo")
            self.assertEqual(infer_model_kind("ai-forever/Kandinsky3D-tex", tex), "kandinsky3d_tex")
            # Auto-detect by directory layout even with an arbitrary model_id
            self.assertEqual(infer_model_kind("custom-mesh-model", geo), "kandinsky3d_geo")
            self.assertEqual(infer_model_kind("custom-pbr-model", tex), "kandinsky3d_tex")

            self.assertIn("kandinsky3d-geo", kind_aliases("kandinsky3d_geo"))
            self.assertIn("kandinsky3d-tex", kind_aliases("kandinsky3d_tex"))
            self.assertAlmostEqual(default_estimated_footprint_mib("kandinsky3d_geo", geo), 18.0 * 1024.0)
            self.assertAlmostEqual(default_estimated_footprint_mib("kandinsky3d_tex", tex), 24.0 * 1024.0)

            sig_geo = effective_spec_signature(
                ModelSpec("ai-forever/Kandinsky3D-geo", "kandinsky3d_geo", geo, options={"placement": "resident"})
            )
            self.assertIn('"placement": "resident"', sig_geo)
            sig_tex = effective_spec_signature(
                ModelSpec("ai-forever/Kandinsky3D-tex", "kandinsky3d_tex", tex, options={"offload": "sequential", "renderer": "native"})
            )
            self.assertIn('"offload": "sequential"', sig_tex)
            self.assertIn('"renderer": "native"', sig_tex)

            # Incomplete directory fails completeness check
            (geo / "vae" / "diffusion_pytorch_model.safetensors").unlink()
            self.assertFalse(is_complete_checkpoint_dir(geo, "kandinsky3d_geo"))

    def test_workshop_and_system_catalog_registration(self) -> None:
        import ast

        repo_root = Path(__file__).resolve().parents[1]
        try:
            import h3_workshop
            from h3_ui.system.page import _SERVE_RUNNER_CATALOG, _UNIFIED_FAMILIES

            specs = h3_workshop.SNAPSHOT_SPECS
            self.assertIn("kandinsky3d_geo", specs)
            self.assertIn("kandinsky3d_tex", specs)
            self.assertIn("kandinsky3d_dino", specs)
            self.assertIn("Kandinsky3D", _UNIFIED_FAMILIES)
            kinds = {item["kind"] for item in _SERVE_RUNNER_CATALOG}
            self.assertIn("kandinsky3d_geo", kinds)
            self.assertIn("kandinsky3d_tex", kinds)
        except ModuleNotFoundError:
            # Minimal `h3-serve`-only venv without Gradio/websocket: verify parity statically via AST
            sys_src = (repo_root / "h3_ui" / "system" / "page.py").read_text(encoding="utf-8")
            ws_src = (repo_root / "h3_workshop.py").read_text(encoding="utf-8")
            reg_tree = ast.parse((repo_root / "h3_app" / "serve" / "registry.py").read_text(encoding="utf-8"))
            reg_kinds = [
                ast.literal_eval(kw.value)
                for node in ast.walk(reg_tree)
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ModelKindDescriptor"
                for kw in node.keywords
                if kw.arg == "kind"
            ]
            self.assertIn("kandinsky3d_geo", reg_kinds)
            self.assertIn("kandinsky3d_tex", reg_kinds)
            self.assertIn('"kind": "kandinsky3d_geo"', sys_src)
            self.assertIn('"kind": "kandinsky3d_tex"', sys_src)
            self.assertIn('"kandinsky3d_geo": SnapshotSpec(', ws_src)
            self.assertIn('"kandinsky3d_tex": SnapshotSpec(', ws_src)
            self.assertIn('"kandinsky3d_dino": SnapshotSpec(', ws_src)


class TestKandinsky3DNativeRasterizerAndPrep(unittest.TestCase):
    def test_native_six_view_inverse_projection_round_trip(self) -> None:
        cube = _make_unit_cube_mesh(textured=False)
        res = 64
        rendered, normal_maps, position_maps = render_six_view_native(cube, resolution=res)
        self.assertEqual(len(rendered), 6)
        self.assertEqual(len(normal_maps), 6)
        self.assertEqual(len(position_maps), 6)

        for view_idx in range(6):
            info = rendered[view_idx]
            pos = info["position"]
            depth = info["depth"]
            cosine = info["cosine"]
            w2c = info["world_to_camera"]
            norm = normal_maps[view_idx]

            self.assertEqual(pos.shape, (res, res, 3))
            self.assertEqual(norm.shape, (res, res, 3))
            self.assertEqual(depth.shape, (res, res))
            self.assertEqual(cosine.shape, (res, res))
            self.assertEqual(w2c.shape, (3, 4))

            # Every orthographic view of a centered unit cube must hit foreground pixels
            fg = np.linalg.norm(pos, axis=-1) > 1e-4
            self.assertGreater(int(fg.sum()), res * res // 4, f"View {view_idx} had too few foreground pixels")
            # Background depth must be 0
            bg = ~fg
            if np.any(bg):
                self.assertEqual(float(depth[bg].max()), 0.0)
                self.assertEqual(float(norm[bg].max()), 0.0)

            # Verify exact inverse-projection round-trip matching `texture_projection.inverse_projection`:
            # camera_positions = pos @ R.T + t; grid = (2 * cam_x, -2 * cam_y)
            hy, hx = np.nonzero(fg)
            pts = pos[hy, hx]
            cam_pts = pts @ w2c[:, :3].T + w2c[:, 3]
            grid_x = 2.0 * cam_pts[:, 0]
            grid_y = -2.0 * cam_pts[:, 1]
            expected_gx = ((hx + 0.5) / res) * 2.0 - 1.0
            expected_gy = ((hy + 0.5) / res) * 2.0 - 1.0
            max_err = max(
                float(np.abs(grid_x - expected_gx).max()),
                float(np.abs(grid_y - expected_gy).max()),
            )
            self.assertLess(max_err, 5e-3, f"View {view_idx} inverse-projection drift {max_err}")

            # Normal map on foreground should be unit-normalized (matching blender.py fp16 normalize)
            n_lens = np.linalg.norm(norm[fg], axis=-1)
            self.assertTrue(np.allclose(n_lens, 1.0, atol=1e-2))

    def test_render_mesh_views_untextured_and_textured(self) -> None:
        for textured in (False, True):
            cube = _make_unit_cube_mesh(textured=textured)
            out = render_mesh_views(cube, resolution=64, include_contact_sheet=True)
            self.assertEqual(out["textured"], textured)
            self.assertEqual(len(out["views"]), 6)
            self.assertEqual(out["contact_sheet_size"], [192, 128])
            sheet = Image.open(io.BytesIO(base64.b64decode(out["contact_sheet_png_base64"])))
            self.assertEqual(sheet.size, (192, 128))
            first = Image.open(io.BytesIO(base64.b64decode(out["views"][0]["png_base64"])))
            self.assertEqual(first.mode, "RGBA")
            self.assertEqual(first.size, (64, 64))

    def test_prepare_conditioning_rgba_with_external_mask(self) -> None:
        rgb_bytes = _make_png_bytes(24, 24, mode="RGB", color=(100, 150, 200))
        img_no_mask, has_alpha = prepare_conditioning_rgba(rgb_bytes)
        self.assertEqual(img_no_mask.mode, "RGB")
        self.assertFalse(has_alpha)

        mask_arr = np.zeros((24, 24), dtype=np.uint8)
        mask_arr[6:18, 6:18] = 255
        mask_buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(mask_buf, format="PNG")
        img_masked, has_alpha_m = prepare_conditioning_rgba(rgb_bytes, mask_source=mask_buf.getvalue())
        self.assertEqual(img_masked.mode, "RGBA")
        self.assertTrue(has_alpha_m)
        alpha = np.asarray(img_masked.getchannel("A"))
        self.assertEqual(int(alpha[0, 0]), 0)
        self.assertEqual(int(alpha[12, 12]), 255)

        img_inv, _ = prepare_conditioning_rgba(rgb_bytes, mask_source=mask_buf.getvalue(), invert_mask=True)
        alpha_inv = np.asarray(img_inv.getchannel("A"))
        self.assertEqual(int(alpha_inv[0, 0]), 255)
        self.assertEqual(int(alpha_inv[12, 12]), 0)

    def test_patch_flex_gemm_triton_kernels_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-flex-patch-") as td:
            pkg = Path(td) / "flex_gemm"
            hm = pkg / "kernels" / "triton" / "hashmap.py"
            hm.parent.mkdir(parents=True)
            hm.write_text(
                "import triton.language as tl\n"
                "def f(keys_ptr):\n"
                "    keys_ptr_32 = tl.cast(keys_ptr, tl.pointer_type(tl.int32))\n",
                encoding="utf-8",
            )
            sp = pkg / "kernels" / "triton" / "spconv" / "sparse_conv_implicit_gemm.py"
            sp.parent.mkdir(parents=True)
            sp.write_text("mask = idx != 0xffffffff\nval = tl.load(p, other=0xffffffff)\n", encoding="utf-8")

            fake_spec = SimpleNamespace(submodule_search_locations=[str(pkg)])
            with patch("importlib.util.find_spec", return_value=fake_spec):
                self.assertTrue(patch_flex_gemm_triton_kernels())
                self.assertFalse(patch_flex_gemm_triton_kernels())

            self.assertIn("_H3_PTR_HAS_CONST", hm.read_text(encoding="utf-8"))
            sp_txt = sp.read_text(encoding="utf-8")
            self.assertNotIn("0xffffffff", sp_txt)
            self.assertIn("!= -1", sp_txt)
            self.assertIn("other=-1", sp_txt)

    def test_medium_triangle_batch_uses_nearest_depth_and_first_tie(self):
        tri = np.array([[-.3, -.3, 0], [.3, -.3, 0], [0, .3, 0]])
        vertices = np.vstack([tri, tri + [0, 0, .25], tri + [0, 0, .25]])
        camera = np.eye(3, 4)
        camera[2, 3] = -1
        fid, bary, depth = k3d._rasterize_ortho_zbuffer(vertices, np.arange(9).reshape(3, 3), camera, 64)
        self.assertEqual(fid[32, 32], 1)
        self.assertTrue(np.all(fid[fid >= 0] == 1))
        np.testing.assert_allclose(depth[fid >= 0], .75)
        np.testing.assert_allclose(bary[fid >= 0].sum(axis=1), 1.0, atol=1e-6)

    def test_uv_seams_keep_original_normals_including_glb_export(self):
        mesh = _make_unit_cube_mesh()
        split = build_box_island_uv_atlas(mesh)
        self.assertGreater(len(split.vertices), len(mesh.vertices))
        expected = split.vertices / np.linalg.norm(split.vertices, axis=1, keepdims=True)
        np.testing.assert_allclose(split.vertex_normals, expected, atol=1e-6)
        if hasattr(split, "export"):
            loaded = k3d._load_trimesh_from_source(k3d._export_mesh_glb_bytes(split))
            np.testing.assert_allclose(loaded.vertex_normals, expected, atol=1e-6)

    def test_uv_rejects_partial_collapse_and_overlap_but_allows_shared_edges(self):
        faces = np.arange(6).reshape(2, 3)
        vertices = np.zeros((6, 3))
        for second, valid in (
            ([(1, 0), (0, 1), (1, 1)], True),
            ([(1, 0), (0, 1), (0.5, 0.5)], False),
            ([(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)], False),
            ([(1, 0), (0, 1), (0, 0)], False),
            ([(0.9, 0.9), (0.2, 0.7), (0.7, 0.2)], False),
        ):
            uv = np.array([(0, 0), (1, 0), (0, 1)] + second, dtype=np.float32)
            with self.subTest(second=second):
                self.assertEqual(k3d._validate_uv_fast(vertices, faces, uv), valid)

    def test_uv_overlap_repairs_only_bad_xatlas_faces(self):
        mesh = _make_unit_cube_mesh()
        mesh.faces = np.repeat(mesh.faces[:1], 2, axis=0)
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        with patch.object(k3d, "_run_xatlas_tuned_subprocess", return_value=(np.arange(3), mesh.faces, uv)):
            result, method = prepare_mesh_uv_fast(mesh)
        self.assertEqual(method, "xatlas_repaired")
        self.assertTrue(k3d._validate_uv_fast(result.vertices, result.faces, result.visual.uv))

    def test_box_projection_conflict_preserves_other_connected_charts(self):
        mesh = _make_unit_cube_mesh()
        mesh.faces = np.vstack([mesh.faces, mesh.faces[0]])
        with patch.object(k3d, "_run_xatlas_tuned_subprocess", side_effect=TimeoutError):
            result, method = prepare_mesh_uv_fast(mesh)
        self.assertEqual(method, "box_island_repaired")
        self.assertEqual(len(result.vertices), 6 * 4 + 3)
        self.assertTrue(k3d._validate_uv_fast(result.vertices, result.faces, result.visual.uv))
        np.testing.assert_allclose(result.vertices[result.faces], mesh.vertices[mesh.faces])

    def test_box_projection_peels_connected_overlapping_depth_layers_into_clean_charts(self):
        # Build two connected +Z quad sheets (front bow layer overlapping chest layer in XY)
        # bridged by +Z ramp triangles so all 18 triangles belong to the same +Z normal bucket.
        verts = np.array(
            [
                # Back sheet (z = 0.0): 3x2 grid (4 quads = 8 tris)
                [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], [1.0, 1.0, 0.0],
                # Bridge step (x = 1.15, z = 0.04 -> gentle slope keeping +Z dominant!)
                [1.2, 0.0, 0.04], [1.2, 1.0, 0.04],
                # Front overlapping sheet folding back over x in [0.1, 0.9] at z = 0.08
                [0.9, 0.1, 0.08], [0.5, 0.1, 0.08], [0.1, 0.1, 0.08],
                [0.9, 0.9, 0.08], [0.5, 0.9, 0.08], [0.1, 0.9, 0.08],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],  # back sheet (+Z)
                [2, 6, 7], [2, 7, 5],                        # gentle +Z bridge
                [6, 11, 7], [6, 8, 11],                      # fold into front sheet (+Z)
                [8, 9, 12], [8, 12, 11], [9, 10, 13], [9, 13, 12],  # front sheet (+Z)
                # Pad to >=16 faces with non-overlapping side quads
                [0, 3, 10], [3, 13, 10], [1, 0, 9], [0, 10, 9],
            ],
            dtype=np.int64,
        )
        mesh = SimpleNamespace(vertices=verts, faces=faces, visual=None)
        result, method = k3d._box_island_atlas(mesh, 512)
        self.assertEqual(method, "box_island")
        self.assertTrue(k3d._validate_uv_fast(result.vertices, result.faces, result.visual.uv))

    def test_fast_mode_matches_fallback_without_starting_xatlas(self):
        mesh = _make_unit_cube_mesh()
        with patch.object(k3d, "_run_xatlas_tuned_subprocess", side_effect=TimeoutError) as unwrap:
            fast, method = prepare_mesh_uv_fast(mesh, skip_xatlas=True)
            unwrap.assert_not_called()
            fallback, fallback_method = prepare_mesh_uv_fast(mesh)
            unwrap.assert_called_once()
        self.assertEqual(method, fallback_method)
        np.testing.assert_array_equal(fast.faces, fallback.faces)
        np.testing.assert_array_equal(fast.visual.uv, fallback.visual.uv)
        self.assertEqual(k3d_client.parse_kandinsky3d_options({"renderer": "fast"}, strict=True)["renderer"],
                         "fast")

    def test_uv_gutters_copy_nearest_albedo_and_material_only_outside_surface(self):
        texture = np.zeros((16, 16, 5), dtype=np.uint8)
        texture[7, 3] = [254, 0, 30, 120, 10]
        texture[7, 9] = [0, 0, 255, 10, 240]
        covered = texture.any(axis=-1)
        original = texture.copy()
        k3d._extend_uv_edges(texture, covered)
        np.testing.assert_array_equal(texture[covered], original[covered])
        np.testing.assert_array_equal(texture[7, 5], original[7, 3])
        np.testing.assert_array_equal(texture[7, 7], original[7, 9])
        np.testing.assert_array_equal(texture[0], original[0])

    def test_uv_repair_fits_more_than_4096_conflicts_in_2k_atlas(self):
        # 16px cells exhausted the strip for a 96k-face mesh with 4559 conflicts.
        count = 4559
        ids = np.arange(count)
        origins = np.column_stack((ids % 80, ids // 80))
        uv = ((origins[:, None, :] + [[0, 0], [.8, 0], [0, .8]]) / 80).reshape(-1, 2)
        vertices = np.column_stack((uv, np.zeros(len(uv))))
        faces = np.repeat(np.arange(len(uv)).reshape(-1, 3), 2, axis=0)
        mesh = SimpleNamespace(vertices=vertices, faces=faces)
        result, method = k3d._finish_uv_atlas(mesh, np.arange(len(uv)), faces, uv, 2048, "box_island")
        self.assertEqual(method, "box_island_repaired")
        self.assertTrue(k3d._validate_uv_fast(result.vertices, result.faces, result.visual.uv))
        np.testing.assert_allclose(result.vertices[result.faces], vertices[faces], atol=1e-7)

    def test_small_face_budgets_match_and_trigger_uv_decimation(self):
        for key, specs in (("max_faces", mesh3d._MESH3D_NUM_SPECS),
                           ("max_uv_faces", mesh3d._TEXTURE3D_NUM_SPECS)):
            self.assertIsNotNone(mesh3d._parse_numeric_fields({key: 99}, specs)[1])
            self.assertEqual(mesh3d._parse_numeric_fields({key: 100}, specs)[0][key], 100)
        mesh = _make_unit_cube_mesh()
        mesh.faces = np.tile(mesh.faces, (10, 1))
        with (
            patch.object(k3d, "_decimate_mesh_to_target", return_value=_make_unit_cube_mesh()) as decimate,
            patch.object(k3d, "_run_xatlas_tuned_subprocess", side_effect=TimeoutError),
        ):
            prepare_mesh_uv_fast(mesh, max_uv_faces=100)
        self.assertEqual(decimate.call_args.args[1], 100)

    def test_fast_uv_unwrap_fallback_box_island_atlas_and_cancel(self) -> None:
        # Build a multi-component mesh (two separated cubes + 2 degenerate zero-area faces)
        c1 = _make_unit_cube_mesh(textured=False)
        c2_verts = c1.vertices * np.array([0.5, 1.5, 0.4], dtype=np.float32) + np.array([2.0, 0.0, 0.0], dtype=np.float32)
        verts = np.vstack([c1.vertices, c2_verts])
        faces = np.vstack([c1.faces, c1.faces + len(c1.vertices), [[0, 0, 1], [1, 2, 2]]])
        mesh = SimpleNamespace(vertices=verts, faces=faces, visual=None)

        # 1) When xatlas times out or fails, prepare_mesh_uv_fast cleans degenerate faces and falls back cleanly
        emitted: list[tuple[str, float]] = []
        with patch(
            "h3_app.serve.models.kandinsky3d._run_xatlas_tuned_subprocess",
            side_effect=TimeoutError("xatlas timed out"),
        ):
            uv_mesh, method = prepare_mesh_uv_fast(
                mesh,
                uv_resolution=512,
                xatlas_timeout_seconds=10.0,
                emit=lambda st, fr: emitted.append((st, fr)),
            )
        self.assertEqual(method, "box_island")
        self.assertEqual(len(uv_mesh.faces), len(c1.faces) * 2)  # degenerate faces stripped
        uv = np.asarray(uv_mesh.visual.uv, dtype=np.float32)
        self.assertEqual(uv.shape, (len(uv_mesh.vertices), 2))
        self.assertTrue(np.isfinite(uv).all())
        self.assertGreaterEqual(float(uv.min()), 0.0)
        self.assertLessEqual(float(uv.max()), 1.0)
        # Every face must have positive UV area
        tri_uv = uv[uv_mesh.faces]
        e1 = tri_uv[:, 1] - tri_uv[:, 0]
        e2 = tri_uv[:, 2] - tri_uv[:, 0]
        self.assertTrue(np.all(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-9))
        self.assertTrue(any("box-atlas" in st for st, _ in emitted))

        # 2) Direct build_box_island_uv_atlas works cleanly on single meshes too
        single_uv = build_box_island_uv_atlas(c1, uv_resolution=512)
        self.assertEqual(len(single_uv.faces), len(c1.faces))
        self.assertEqual(np.asarray(single_uv.visual.uv).shape, (len(single_uv.vertices), 2))

        # 3) Cancellation aborts UV unwrap immediately without waiting for fallback
        cancel = threading.Event()
        cancel.set()
        from h3_app.serve.models.kandinsky3d import _RequestCancelledError

        with self.assertRaises(_RequestCancelledError):
            prepare_mesh_uv_fast(c1, uv_resolution=512, cancel_event=cancel)


class TestKandinsky3DHttpAndLifecycle(unittest.TestCase):
    def test_official_delegates_whole_pipeline_without_native_fallback(self):
        pipe = _FakeTexturePipeline()
        pipe.generate_texture_maps = MagicMock(side_effect=AssertionError("native pipeline selected"))
        runner = Kandinsky3DTextureRunner(pipe, device="cpu")
        self.assertEqual(k3d_client.parse_kandinsky3d_options({"renderer": "official"}, strict=True)["renderer"],
                         "official")
        with (
            patch.object(k3d, "_load_trimesh_from_source", return_value=_make_unit_cube_mesh()),
            patch.object(runner, "_resolve_blender_executable", return_value="/opt/blender") as resolve,
        ):
            args = dict(image_source=_make_png_bytes(), mesh_source=b"mesh", renderer="official", seed=42)
            reply = runner.texture_mesh_http(**args)
            resolve.assert_called_once_with("official")
            self.assertEqual(reply["renderer"], "official")
            self.assertEqual(reply["uv_method"], "upstream_xatlas")
            self.assertEqual(pipe.last_call_kwargs["xatlas_timeout_seconds"], 300)
            self.assertEqual(pipe.last_call_kwargs["generator"].initial_seed(), 42)
            self.assertEqual(pipe.last_call_kwargs["blender_path"], "/opt/blender")
            with patch.object(_FakeTexturePipeline, "__call__", side_effect=TimeoutError("xatlas")):
                with self.assertRaisesRegex(TimeoutError, "xatlas"):
                    runner.texture_mesh_http(**args)

    def test_geometry_inference_mode_is_enabled_inside_worker(self):
        modes = []

        class Pipeline(_FakeGeometryPipeline):
            def __call__(self, image, **kwargs):
                modes.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
                return super().__call__(image, **kwargs)

        runner = Kandinsky3DGeometryRunner(Pipeline(), device="cpu")
        runner.generate_mesh_http(image_source=_make_png_bytes())
        self.assertEqual(modes, [(True, False)])

    def test_texture_cancel_stops_next_forward_and_removes_hook(self):
        cancel = threading.Event()
        steps = []

        class Pipeline(_FakeTexturePipeline):
            def __call__(self, image, mesh, **kwargs):
                for step in range(3):
                    self.transformer(torch.ones(1))
                    steps.append(step)
                    cancel.set()
                raise AssertionError("diffusion continued")

        pipe = Pipeline()
        pipe.transformer = torch.nn.Identity()
        runner = Kandinsky3DTextureRunner(pipe, device="cpu")
        with patch.object(k3d, "_load_trimesh_from_source", return_value=_make_unit_cube_mesh()):
            events = list(runner.texture_mesh_stream(
                image_source=_make_png_bytes(), mesh_source=b"mesh", cancel_event=cancel))
        self.assertEqual(steps, [0])
        self.assertFalse(any(e["type"] == "done" for e in events))
        self.assertEqual(runner.active_requests, 0)
        pipe.transformer(torch.ones(1))  # cancelled request's hook must be gone

    def test_bake_cancel_between_channels_is_request_local(self):
        cancel = threading.Event()
        fill = MagicMock(side_effect=cancel.set)

        def bake():
            f2_fill()
            f2_fill()

        with patch(__name__ + ".f2_fill", fill):
            with self.assertRaises(k3d._RequestCancelledError):
                k3d._cancellable_bake(bake, cancel)
            fill.assert_called_once()
            self.assertIs(bake.__globals__["f2_fill"], fill)

    def test_closed_stream_keeps_worker_active_until_exit(self):
        runner = Kandinsky3DTextureRunner(_FakeTexturePipeline(), device="cpu")
        cancel, release = threading.Event(), threading.Event()
        workers = []

        def worker(events):
            workers.append(threading.current_thread())
            events.put({"type": "progress"})
            release.wait(10)

        stream = runner._run_stream("blocked", worker, cancel)
        next(stream)
        try:
            with patch.object(workers[0], "join"):  # simulate timed-out join
                stream.close()
            self.assertTrue(cancel.is_set())
            self.assertEqual(runner.active_requests, 1)
        finally:
            release.set()
            workers[0].join(2)
        self.assertEqual(runner.active_requests, 0)

    def test_mesh3d_and_texture3d_http_sse_policy_and_sleep_wake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-k3d-http-") as td:
            root = Path(td)
            media = root / "media"
            media.mkdir()
            rgba_path = media / "hero.png"
            rgb_path = media / "opaque.png"
            outside_path = root / "outside.png"
            out_glb = media / "generated.glb"
            outside_glb = root / "outside.glb"
            mesh_in = media / "input_mesh.glb"

            rgba_path.write_bytes(_make_png_bytes(32, 32, mode="RGBA", transparent_border=True))
            rgb_path.write_bytes(_make_png_bytes(32, 32, mode="RGB"))
            outside_path.write_bytes(_make_png_bytes(16, 16, mode="RGBA"))
            mesh_in.write_bytes(b"glTF\x02\x00\x00\x00INPUT_MESH")

            fake_geo_pipe = _FakeGeometryPipeline()
            fake_tex_pipe = _FakeTexturePipeline()
            geo_runner = Kandinsky3DGeometryRunner(
                fake_geo_pipe,
                model_id=DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
                device="cpu",
                placement="staged",
            )
            tex_runner = Kandinsky3DTextureRunner(
                fake_tex_pipe,
                model_id=DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
                device="cpu",
                offload="model",
                renderer="native",
            )

            supervisor = ModelSupervisor(device="cpu")
            supervisor.register_factory(
                DEFAULT_KANDINSKY3D_GEO_MODEL_ID, lambda: geo_runner, estimated_footprint_mib=18.0 * 1024.0
            )
            supervisor.register_factory(
                DEFAULT_KANDINSKY3D_TEX_MODEL_ID, lambda: tex_runner, estimated_footprint_mib=24.0 * 1024.0
            )

            app = build_h3_serve_app(
                supervisor,
                model_kinds={
                    DEFAULT_KANDINSKY3D_GEO_MODEL_ID: "kandinsky3d_geo",
                    DEFAULT_KANDINSKY3D_TEX_MODEL_ID: "kandinsky3d_tex",
                },
                allowed_media_dirs=[media],
                restrict_media_paths=True,
            )
            client = TestClient(app)

            # 1. Geometry JSON call with max_faces override + preview render + alias resolution
            r_geo = client.post(
                "/v1/vision/mesh3d",
                json={
                    "model": "kandinsky3d-geo",
                    "image_path": str(rgba_path),
                    "seed": 7,
                    "max_faces": 100000,
                    "render_preview": True,
                    "preview_resolution": 64,
                },
            )
            self.assertEqual(r_geo.status_code, 200, r_geo.text)
            d_geo = r_geo.json()
            self.assertEqual(d_geo["vertices"], 8)
            self.assertEqual(d_geo["faces"], 12)
            self.assertTrue(d_geo["watertight"])
            self.assertTrue(base64.b64decode(d_geo["glb_base64"]).startswith(b"glTF"))
            self.assertIn("preview_png_base64", d_geo)
            # `postprocess["n_faces"]` must be restored cleanly after the request
            self.assertEqual(fake_geo_pipe.observed_n_faces[-1], 100000)
            self.assertEqual(fake_geo_pipe.postprocess["n_faces"], 1_500_000)

            # 2. Opaque RGB without mask and remove_background=False -> 400
            r_no_alpha = client.post(
                "/v1/vision/mesh3d",
                json={"model": "kandinsky3d-geo", "image_path": str(rgb_path), "remove_background": False},
            )
            self.assertEqual(r_no_alpha.status_code, 400)

            # 3. Media policy & extension checks on mesh3d
            self.assertEqual(
                client.post("/v1/vision/mesh3d", json={"image_path": str(outside_path)}).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/v1/vision/mesh3d",
                    json={"image_path": str(rgba_path), "output_path": str(outside_glb)},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/v1/vision/mesh3d",
                    json={"image_path": str(rgba_path), "output_path": str(media / "bad.obj")},
                ).status_code,
                400,
            )

            # 4. Allowed output_path writes GLB atomically and SSE streams stage progress
            with client.stream(
                "POST",
                "/v1/vision/mesh3d",
                json={
                    "model": "kandinsky3d-geo",
                    "image_path": str(rgba_path),
                    "output_path": str(out_glb),
                    "stream": True,
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                events = [
                    json.loads(line[5:].strip())
                    for line in resp.iter_lines()
                    if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]")
                ]
            stages = [ev.get("stage") for ev in events if ev.get("type") == "progress"]
            self.assertIn("coarse", stages)
            self.assertIn("detail", stages)
            self.assertEqual(events[-1]["type"], "done")
            self.assertEqual(events[-1]["output_path"], str(out_glb.resolve()))
            self.assertTrue(out_glb.is_file())
            self.assertTrue(out_glb.read_bytes().startswith(b"glTF"))

            # 5. Texture endpoint + return_textures + media policy guards
            with patch(
                "h3_app.serve.models.kandinsky3d._load_trimesh_from_source",
                return_value=_make_unit_cube_mesh(textured=False),
            ):
                r_tex = client.post(
                    "/v1/vision/texture3d",
                    json={
                        "model": "kandinsky3d-tex",
                        "image_path": str(rgba_path),
                        "mesh_path": str(mesh_in),
                        "return_textures": True,
                        "render_preview": True,
                        "preview_resolution": 64,
                    },
                )
                self.assertEqual(r_tex.status_code, 200, r_tex.text)
                d_tex = r_tex.json()
                self.assertEqual(d_tex["renderer"], "native")
                self.assertIn("glb_base64", d_tex)
                self.assertIn("albedo_png_base64", d_tex)
                self.assertIn("metallic_roughness_png_base64", d_tex)
                self.assertIn("preview_png_base64", d_tex)

                # Turnaround render endpoint
                r_ren = client.post(
                    "/v1/vision/mesh3d/render",
                    json={
                        "mesh_path": str(mesh_in),
                        "resolution": 64,
                        "angles": [
                            {"label": "front", "azimuth_deg": 0, "elevation_deg": 10},
                            {"label": "back", "azimuth_deg": 180, "elevation_deg": 10},
                        ],
                    },
                )
                self.assertEqual(r_ren.status_code, 200, r_ren.text)
                d_ren = r_ren.json()
                self.assertEqual(len(d_ren["views"]), 2)
                self.assertIn("contact_sheet_png_base64", d_ren)

            self.assertEqual(
                client.post(
                    "/v1/vision/texture3d",
                    json={"image_path": str(rgba_path), "mesh_path": str(outside_glb)},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/v1/vision/texture3d",
                    json={"image_path": str(rgba_path), "mesh_path": str(mesh_in), "renderer": "invalid"},
                ).status_code,
                400,
            )

            # 6. Sleep -> Wake lifecycle parity for both runners
            for mid in (DEFAULT_KANDINSKY3D_GEO_MODEL_ID, DEFAULT_KANDINSKY3D_TEX_MODEL_ID):
                self.assertEqual(client.post("/sleep", params={"model": mid}).status_code, 200)
                self.assertTrue(client.get("/is_sleeping", params={"model": mid}).json()["is_sleeping"])
                self.assertEqual(client.post("/wake_up", params={"model": mid}).status_code, 200)
                self.assertFalse(client.get("/is_sleeping", params={"model": mid}).json()["is_sleeping"])

            r_geo_after = client.post(
                "/v1/vision/mesh3d",
                json={"model": "kandinsky3d-geo", "image_path": str(rgba_path), "seed": 7},
            )
            self.assertEqual(r_geo_after.status_code, 200)
            self.assertEqual(r_geo_after.json()["glb_base64"], d_geo["glb_base64"])

    def test_geometry_step_cancellation_stops_cleanly(self) -> None:
        cancel = threading.Event()
        steps_seen: list[str] = []

        class _CancellablePipe(_FakeGeometryPipeline):
            def __call__(self, image, **kwargs):
                cb = kwargs.get("callback_on_step_end")
                for idx in range(5):
                    steps_seen.append(f"coarse-{idx}")
                    if idx == 1:
                        cancel.set()
                    if cb is not None:
                        cb(self, idx, 0.5, {"stage": "coarse"})
                raise AssertionError("Should have cancelled before completing coarse steps")

        runner = Kandinsky3DGeometryRunner(_CancellablePipe(), device="cpu")
        events = list(
            runner.generate_mesh_stream(
                image_source=_make_png_bytes(16, 16, mode="RGBA", transparent_border=True),
                cancel_event=cancel,
            )
        )
        self.assertEqual(steps_seen, ["coarse-0", "coarse-1"])
        self.assertFalse(any(ev.get("type") == "done" for ev in events))
        self.assertEqual(runner.active_requests, 0)


class TestKandinsky3DStudioClient(unittest.TestCase):
    def test_weight_layout_and_release_hooks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-k3d-weights-") as td:
            models_root = Path(td)
            self.assertFalse(k3d_client.geo_weights_ready(models_root))
            self.assertFalse(k3d_client.tex_weights_ready(models_root))
            self.assertFalse(k3d_client.dino_weights_ready(models_root))
            self.assertFalse(k3d_client.rmbg_weights_ready(models_root))

            _create_fake_geo_dir(models_root / "kandinsky3d")
            _create_fake_tex_dir(models_root / "kandinsky3d")
            dino = k3d_client.dino_bundle_dir(models_root)
            dino.mkdir(parents=True, exist_ok=True)
            (dino / "config.json").write_text("{}", encoding="utf-8")
            (dino / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (dino / "model.safetensors").write_bytes(b"stub")

            self.assertTrue(k3d_client.geo_weights_ready(models_root))
            self.assertTrue(k3d_client.tex_weights_ready(models_root))
            self.assertTrue(k3d_client.dino_weights_ready(models_root))

        with patch.object(k3d_client, "stop") as mock_stop:
            k3d_client.release_for_job("kandinsky3d")
            k3d_client.release_for_job("kandinsky3d_geo")
            k3d_client.release_for_job("kandinsky3d_tex")
            mock_stop.assert_not_called()
            k3d_client.release_for_job("comfy")
            mock_stop.assert_called_once()

    def test_image_to_3d_orchestrates_sam31_geo_release_tex(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-k3d-orch-") as td:
            root = Path(td)
            comfy_dir = root / "ComfyUI"
            models_root = comfy_dir / "models"
            _create_fake_geo_dir(models_root / "kandinsky3d")
            _create_fake_tex_dir(models_root / "kandinsky3d")
            dino = k3d_client.dino_bundle_dir(models_root)
            dino.mkdir(parents=True, exist_ok=True)
            (dino / "config.json").write_text("{}", encoding="utf-8")
            (dino / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (dino / "model.safetensors").write_bytes(b"stub")

            src_rgb = root / "prop.png"
            src_rgb.write_bytes(_make_png_bytes(32, 32, mode="RGB"))
            out_glb = root / "prop_textured.glb"
            runtime = SimpleNamespace(
                comfy_dir=comfy_dir,
                script_dir=root,
                output_dir=root / "out",
                generation_timeout=600,
            )

            fake_mgr = MagicMock()
            fake_mgr.settings.endpoint_url = ""
            geo_glb_b64 = base64.b64encode(b"glTF\x02\x00\x00\x00GEO").decode("ascii")
            tex_glb_b64 = base64.b64encode(b"glTF\x02\x00\x00\x00TEX").decode("ascii")

            def _fake_post(path: str, payload: dict, timeout: float = 600.0):
                resp = MagicMock()
                resp.status_code = 200
                if path == "/v1/vision/mesh3d":
                    # SAM 3.1 mask was attached instead of falling back to RMBG
                    self.assertIn("mask", payload)
                    self.assertFalse(payload["remove_background"])
                    resp.json.return_value = {
                        "type": "done",
                        "glb_base64": geo_glb_b64,
                        "vertices": 100,
                        "faces": 200,
                        "watertight": True,
                        "elapsed_s": 1.2,
                    }
                elif path == "/v1/vision/texture3d":
                    self.assertIn("mask", payload)
                    resp.json.return_value = {
                        "type": "done",
                        "glb_base64": tex_glb_b64,
                        "renderer": "native",
                        "uv_method": "xatlas",
                        "vertices": 120,
                        "faces": 200,
                        "watertight": True,
                        "elapsed_s": 2.3,
                    }
                else:
                    raise AssertionError(f"Unexpected path: {path}")
                return resp

            fake_mgr.post_json.side_effect = _fake_post
            psutil = MagicMock()
            psutil.virtual_memory.return_value.total = 64 * 1024**3
            mask_png = _make_png_bytes(32, 32, mode="L", color=(255,), transparent_border=False)

            with (
                patch("h3_app.kandinsky3d.supports_local_gpu", return_value=True),
                patch("h3_app.kandinsky3d.extract_foreground_mask_via_sam31", return_value=mask_png),
                patch.dict("sys.modules", psutil=psutil),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
                patch("h3_app.gpu_runtime.persist_caches"),
            ):
                res = k3d_client.image_to_3d(
                    input_path=src_rgb,
                    output_path=out_glb,
                    with_texture=True,
                    runtime=runtime,
                    report=None,
                )

            self.assertTrue(res["textured"])
            self.assertEqual(res["renderer"], "native")
            self.assertEqual(res["uv_method"], "xatlas")
            self.assertTrue(out_glb.is_file())
            self.assertEqual(out_glb.read_bytes(), b"glTF\x02\x00\x00\x00TEX")
            self.assertTrue(Path(res["geometry_output"]).is_file())
            fake_mgr.unload_model.assert_called_once_with(k3d_client.GEO_MODEL_ID)
            fake_mgr.sleep_model.assert_not_called()
            psutil.virtual_memory.return_value.total = 96 * 1024**3
            with patch.dict("sys.modules", psutil=psutil):
                k3d_client._release_after_inference(fake_mgr, k3d_client.GEO_MODEL_ID)
            fake_mgr.sleep_model.assert_called_once_with(k3d_client.GEO_MODEL_ID)
            fake_mgr.unload_model.assert_called_once()

    def _make_synthetic_dinov3_pth(self, path: Path) -> dict[str, torch.Tensor]:
        dim = 4
        inter = 8
        sd: dict[str, torch.Tensor] = {
            "cls_token": torch.ones(1, 1, dim),
            "mask_token": torch.full((1, dim), 2.0),  # 2D in upstream Meta .pth -> unsqueezed to (1, 1, dim)
            "storage_tokens": torch.full((1, 4, dim), 3.0),
            "patch_embed.proj.weight": torch.randn(dim, 3, 2, 2),
            "patch_embed.proj.bias": torch.randn(dim),
            "rope_embed.periods": torch.arange(2, dtype=torch.float32),
            "norm.weight": torch.ones(dim),
            "norm.bias": torch.zeros(dim),
            "local_cls_norm.weight": torch.ones(dim),
            "projectors.0.weight": torch.ones(dim, dim),
        }
        for i in range(32):
            sd[f"blocks.{i}.norm1.weight"] = torch.ones(dim)
            sd[f"blocks.{i}.norm1.bias"] = torch.zeros(dim)
            sd[f"blocks.{i}.attn.qkv.weight"] = torch.cat(
                [torch.full((dim, dim), 1.0), torch.full((dim, dim), 2.0), torch.full((dim, dim), 3.0)], dim=0
            )
            sd[f"blocks.{i}.attn.qkv.bias"] = torch.cat(
                [torch.full((dim,), 0.1), torch.full((dim,), 0.2), torch.full((dim,), 0.3)], dim=0
            )
            sd[f"blocks.{i}.attn.qkv.bias_mask"] = torch.ones(dim * 3)
            sd[f"blocks.{i}.attn.proj.weight"] = torch.ones(dim, dim)
            sd[f"blocks.{i}.attn.proj.bias"] = torch.zeros(dim)
            sd[f"blocks.{i}.ls1.gamma"] = torch.full((dim,), 0.5)
            sd[f"blocks.{i}.norm2.weight"] = torch.ones(dim)
            sd[f"blocks.{i}.norm2.bias"] = torch.zeros(dim)
            sd[f"blocks.{i}.mlp.w1.weight"] = torch.ones(inter, dim)
            sd[f"blocks.{i}.mlp.w1.bias"] = torch.zeros(inter)
            sd[f"blocks.{i}.mlp.w2.weight"] = torch.ones(inter, dim)
            sd[f"blocks.{i}.mlp.w2.bias"] = torch.zeros(inter)
            sd[f"blocks.{i}.mlp.w3.weight"] = torch.ones(dim, inter)
            sd[f"blocks.{i}.mlp.w3.bias"] = torch.zeros(dim)
            sd[f"blocks.{i}.ls2.gamma"] = torch.full((dim,), 0.25)
        torch.save(sd, str(path))
        return sd

    def test_convert_dinov3_pth_to_hf_dir_maps_all_vith16plus_keys(self):
        from safetensors import safe_open

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pth = root / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
            self._make_synthetic_dinov3_pth(pth)
            out_dir = k3d_client.dino_bundle_dir(root)
            k3d_client.convert_dinov3_pth_to_hf_dir(pth, out_dir)

            self.assertTrue(k3d_client.dino_weights_ready(root))
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_type"], "dinov3_vit")
            self.assertEqual(cfg["hidden_size"], 1280)
            self.assertEqual(cfg["num_hidden_layers"], 32)
            self.assertTrue(cfg["use_gated_mlp"])
            self.assertFalse(cfg["key_bias"])

            pre = json.loads((out_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
            self.assertEqual(pre["image_processor_type"], "DINOv3ViTImageProcessorFast")
            self.assertEqual(pre["size"], {"height": 224, "width": 224})

            with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                self.assertEqual(f.metadata().get("format"), "pt")
                keys = set(f.keys())
                self.assertIn("embeddings.cls_token", keys)
                self.assertIn("embeddings.register_tokens", keys)
                self.assertIn("embeddings.patch_embeddings.weight", keys)
                self.assertEqual(tuple(f.get_tensor("embeddings.mask_token").shape), (1, 1, 4))
                self.assertTrue(torch.allclose(f.get_tensor("layer.0.attention.q_proj.weight"), torch.full((4, 4), 1.0)))
                self.assertTrue(torch.allclose(f.get_tensor("layer.0.attention.k_proj.weight"), torch.full((4, 4), 2.0)))
                self.assertTrue(torch.allclose(f.get_tensor("layer.0.attention.v_proj.weight"), torch.full((4, 4), 3.0)))
                self.assertIn("layer.0.attention.q_proj.bias", keys)
                self.assertIn("layer.0.attention.v_proj.bias", keys)
                self.assertNotIn("layer.0.attention.k_proj.bias", keys)
                self.assertNotIn("layer.0.attention.qkv.bias_mask", keys)
                self.assertNotIn("rope_embeddings.inv_freq", keys)
                self.assertNotIn("local_cls_norm.weight", keys)
                self.assertNotIn("projectors.0.weight", keys)
                self.assertIn("layer.31.mlp.gate_proj.weight", keys)
                self.assertIn("layer.31.mlp.up_proj.weight", keys)
                self.assertIn("layer.31.mlp.down_proj.weight", keys)
                self.assertIn("layer.31.layer_scale1.lambda1", keys)
                self.assertIn("layer.31.layer_scale2.lambda1", keys)
                self.assertIn("norm.weight", keys)

    def test_download_dino_falls_back_to_jaychempan_when_primary_gated_and_prefers_primary_when_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_pth = root / "mirror.pth"
            self._make_synthetic_dinov3_pth(src_pth)

            gated_exc = RuntimeError(
                "403 Client Error: Cannot access gated repo for url https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m"
            )
            reports: list[str] = []

            def fake_hf_hub_download(repo_id, *, filename, revision, local_dir, token=None):
                self.assertEqual(repo_id, k3d_client.DINO_FALLBACK_MODEL_ID)
                self.assertEqual(filename, k3d_client.DINO_FALLBACK_FILENAME)
                self.assertEqual(revision, k3d_client.DINO_FALLBACK_REVISION)
                dst = Path(local_dir) / filename
                dst.write_bytes(src_pth.read_bytes())
                return str(dst)

            with (
                patch("huggingface_hub.snapshot_download", side_effect=gated_exc) as mock_snap,
                patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download) as mock_fb,
            ):
                k3d_client.download_dino(root / "models_gated", token="hf_pending", report=reports.append)

            self.assertEqual(mock_snap.call_count, 1)
            self.assertEqual(mock_fb.call_count, 1)
            self.assertTrue(k3d_client.dino_weights_ready(root / "models_gated"))
            self.assertTrue(any("jaychempan/dinov3" in msg for msg in reports))

            # When primary repo is approved/accessible, fallback is NOT invoked
            def fake_approved_snapshot(repo_id, *, revision, ignore_patterns, local_dir, token=None):
                self.assertEqual(repo_id, k3d_client.DINO_MODEL_ID)
                d = Path(local_dir)
                (d / "config.json").write_text("{}", encoding="utf-8")
                (d / "preprocessor_config.json").write_text("{}", encoding="utf-8")
                (d / "model.safetensors").write_bytes(b"ok")

            with (
                patch("huggingface_hub.snapshot_download", side_effect=fake_approved_snapshot),
                patch("huggingface_hub.hf_hub_download") as mock_fb2,
            ):
                k3d_client.download_dino(root / "models_approved", token="hf_approved")

            mock_fb2.assert_not_called()
            self.assertTrue(k3d_client.dino_weights_ready(root / "models_approved"))

    def test_clean_bg_solid_and_checkerboard_and_sam31_scene_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfy_dir = root / "ComfyUI"
            models_root = comfy_dir / "models"
            # Seed dummy SAM 3.1 checkpoint at the real ModelSpec folder + local_name path
            from h3_models import MODEL_SPECS

            sam_spec = MODEL_SPECS["soundstage_sam31"]
            sam_ckpt = models_root / sam_spec.folder / sam_spec.local_name
            sam_ckpt.parent.mkdir(parents=True, exist_ok=True)
            sam_ckpt.write_bytes(b"sam31")
            bpe_merges = comfy_dir / "comfy" / "sd1_tokenizer" / "merges.txt"
            bpe_merges.parent.mkdir(parents=True, exist_ok=True)
            bpe_merges.write_text("#version: 0.2\ni n\nt h\n", encoding="utf-8")

            # Seed dummy Kandinsky3D geo + dino weights
            geo_dir = k3d_client.geo_bundle_dir(models_root)
            for sub in k3d_client.GEO_REQUIRED_SUBDIRS:
                (geo_dir / sub).mkdir(parents=True, exist_ok=True)
                (geo_dir / sub / "config.json").write_text("{}", encoding="utf-8")
                (geo_dir / sub / "model.safetensors").write_bytes(b"w")
            (geo_dir / "model_index.json").write_text("{}", encoding="utf-8")
            dino_dir = k3d_client.dino_bundle_dir(models_root)
            dino_dir.mkdir(parents=True, exist_ok=True)
            (dino_dir / "config.json").write_text("{}", encoding="utf-8")
            (dino_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (dino_dir / "model.safetensors").write_bytes(b"w")

            # A) Opaque RGB on a clean solid neutral-grey studio backdrop
            src_solid = root / "studio_prop.png"
            arr_solid = np.full((64, 64, 3), 210, dtype=np.uint8)
            arr_solid[16:48, 16:48] = (200, 40, 30)
            Image.fromarray(arr_solid, mode="RGB").save(src_solid)

            info_solid = k3d_client.inspect_conditioning_source(src_solid)
            self.assertEqual(info_solid["background_kind"], "solid")
            self.assertEqual(info_solid["recommended_mode"], "clean_bg")
            self.assertFalse(info_solid["needs_confirmation"])

            studio_mask_png, studio_kind = k3d_client.extract_clean_background_mask(src_solid)
            self.assertEqual(studio_kind, "solid")
            self.assertIsNotNone(studio_mask_png)
            with Image.open(io.BytesIO(studio_mask_png)) as m_im:
                m_arr = np.asarray(m_im.convert("L"))
                self.assertEqual(m_arr.shape, (64, 64))
                self.assertEqual(int(m_arr[0, 0]), 0)      # corner background = 0
                self.assertEqual(int(m_arr[32, 32]), 255)  # center object = 255

            # B) Opaque RGB with a baked 2-tone grey checkerboard AND an interior trapped checkerboard hole!
            src_check = root / "baked_checkerboard.jpg"
            yy, xx = np.mgrid[0:128, 0:128]
            tiles = ((yy // 8) + (xx // 8)) % 2
            arr_check = np.where(tiles[..., None] == 0, 192, 214).astype(np.uint8)
            arr_check = np.broadcast_to(arr_check, (128, 128, 3)).copy()
            # Draw an O-shaped colorful subject (ring) with trapped checkerboard hole in the middle
            arr_check[24:104, 24:104] = (220, 140, 95)
            arr_check[44:84, 44:84] = np.where(tiles[44:84, 44:84, None] == 0, 192, 214).astype(np.uint8)
            Image.fromarray(arr_check, mode="RGB").save(src_check, quality=92)

            info_check = k3d_client.inspect_conditioning_source(src_check)
            self.assertEqual(info_check["background_kind"], "checkerboard")
            self.assertEqual(info_check["recommended_mode"], "clean_bg")
            self.assertFalse(info_check["needs_confirmation"])

            prev_check = k3d_client.preview_conditioning_cutout(input_path=src_check, background_mode="auto")
            self.assertEqual(prev_check["method_used"], "checkerboard")
            with Image.open(io.BytesIO(prev_check["rgba_png_bytes"])) as out_im:
                self.assertEqual(out_im.mode, "RGBA")
                out_alpha = np.asarray(out_im.getchannel("A"))
                self.assertEqual(int(out_alpha[0, 0]), 0)      # outer checkerboard transparent
                self.assertEqual(int(out_alpha[30, 64]), 255)  # subject opaque
                self.assertEqual(int(out_alpha[64, 64]), 0)    # trapped interior checkerboard hole removed!

            # C) Real transparent RGBA PNG -> detected as alpha with zero removal
            src_rgba = root / "ready_rgba.png"
            src_rgba.write_bytes(_make_png_bytes(48, 48, mode="RGBA", transparent_border=True))
            info_rgba = k3d_client.inspect_conditioning_source(src_rgba)
            self.assertEqual(info_rgba["background_kind"], "alpha")
            self.assertEqual(info_rgba["recommended_mode"], "alpha")
            self.assertTrue(info_rgba["has_alpha"])

            # D) Complex textured RGB scene (multi-color border gradient + stripes) -> requires SAM 3.1
            src_scene = root / "complex_scene.png"
            sy, sx = np.mgrid[0:64, 0:64]
            arr_scene = np.stack(
                [
                    (sx * 4).astype(np.uint8),
                    (sy * 4).astype(np.uint8),
                    (((sx + sy) * 2) % 256).astype(np.uint8),
                ],
                axis=-1,
            )
            arr_scene[16:48, 16:48] = (230, 60, 40)
            Image.fromarray(arr_scene, mode="RGB").save(src_scene)
            info_scene = k3d_client.inspect_conditioning_source(src_scene)
            self.assertEqual(info_scene["background_kind"], "scene")
            self.assertEqual(info_scene["recommended_mode"], "sam31")
            self.assertTrue(info_scene["needs_confirmation"])

            runtime = SimpleNamespace(comfy_dir=comfy_dir, output_dir=root / "out", generation_timeout=60.0)
            fake_mgr = MagicMock()
            fake_mgr.settings = SimpleNamespace(endpoint_url="")
            sam_mask_b64 = base64.b64encode(studio_mask_png).decode("ascii")
            geo_glb_b64 = base64.b64encode(b"glTF\x02\x00\x00\x00GEO").decode("ascii")
            segment_calls: list[dict] = []

            def _fake_post(path: str, payload: dict, timeout: float = 600.0):
                resp = MagicMock()
                resp.status_code = 200
                if path == "/v1/vision/segment":
                    segment_calls.append(payload)
                    resp.json.return_value = {
                        "results": [
                            {"masks_png_base64": [sam_mask_b64], "bboxes": [], "width": 64, "height": 64},
                            {"masks_png_base64": [], "bboxes": [], "width": 64, "height": 64},
                            {"masks_png_base64": [], "bboxes": [], "width": 64, "height": 64},
                        ]
                    }
                elif path == "/v1/vision/mesh3d":
                    # Must always supply a valid foreground mask for opaque inputs even when remove_background=False
                    self.assertTrue(payload.get("mask"))
                    self.assertFalse(payload.get("remove_background"))
                    resp.json.return_value = {
                        "type": "done",
                        "glb_base64": geo_glb_b64,
                        "vertices": 100,
                        "faces": 200,
                        "watertight": True,
                        "elapsed_s": 0.5,
                    }
                else:
                    raise AssertionError(f"Unexpected path: {path}")
                return resp

            fake_mgr.post_json.side_effect = _fake_post
            with (
                patch("h3_app.kandinsky3d.supports_local_gpu", return_value=True),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
                patch("h3_app.gpu_runtime.persist_caches"),
            ):
                # 1) Baked checkerboard in auto mode uses CPU clean_bg directly — ZERO SAM 3.1 calls!
                out_glb_check = root / "out" / "check.glb"
                res_check = k3d_client.image_to_3d(
                    input_path=src_check,
                    output_path=out_glb_check,
                    with_texture=False,
                    remove_background=False,
                    background_mode="auto",
                    runtime=runtime,
                    report=None,
                )
                self.assertTrue(out_glb_check.is_file())
                self.assertEqual(res_check["vertices"], 100)
                self.assertEqual(len(segment_calls), 0)

                # 2) Clean solid studio image in auto mode ALSO uses CPU clean_bg — ZERO SAM 3.1 calls!
                out_glb_solid = root / "out" / "solid.glb"
                k3d_client.image_to_3d(
                    input_path=src_solid,
                    output_path=out_glb_solid,
                    with_texture=False,
                    remove_background=False,
                    background_mode="auto",
                    runtime=runtime,
                    report=None,
                )
                self.assertTrue(out_glb_solid.is_file())
                self.assertEqual(len(segment_calls), 0)

                # 3) Complex textured RGB scene in auto mode invokes SAM 3.1 with multi-category queries!
                out_glb_scene = root / "out" / "scene.glb"
                res_scene = k3d_client.image_to_3d(
                    input_path=src_scene,
                    output_path=out_glb_scene,
                    with_texture=False,
                    remove_background=False,
                    background_mode="auto",
                    runtime=runtime,
                    report=None,
                )
                self.assertTrue(out_glb_scene.is_file())
                self.assertEqual(res_scene["faces"], 200)
                self.assertEqual(len(segment_calls), 1)
                queries = segment_calls[0].get("queries") or []
                self.assertGreaterEqual(len(queries), 2)
                self.assertIn("person", queries[0]["text"])
                self.assertIn("anime character", queries[0]["text"])
                fake_mgr.sleep_model.assert_any_call("Comfy-Org/sam3.1")

                # 4) Explicit sam31_prompt overrides the default multi-category queries
                out_glb_custom = root / "out" / "scene_custom.glb"
                k3d_client.image_to_3d(
                    input_path=src_scene,
                    output_path=out_glb_custom,
                    with_texture=False,
                    remove_background=False,
                    background_mode="sam31",
                    sam31_prompt="anime girl",
                    runtime=runtime,
                    report=None,
                )
                self.assertEqual(len(segment_calls), 2)
                self.assertEqual(segment_calls[1]["queries"][0]["text"], "anime girl")

    def test_sam31_resolve_clip_bpe_path_handles_symlinked_modal_models_volume(self):
        import os
        from h3_app.serve.models.sam31 import SimpleCLIPTokenizer, _resolve_clip_bpe_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulate Modal layout: ComfyUI at /opt/h3/ComfyUI (with current merges.txt),
            # models on separate /data/models volume
            comfy_dir = root / "opt" / "h3" / "ComfyUI"
            merges_file = comfy_dir / "comfy" / "sd1_tokenizer" / "merges.txt"
            merges_file.parent.mkdir(parents=True, exist_ok=True)
            merges_file.write_text("#version: 0.2\ni n\nt h\na n\nr e\n", encoding="utf-8")

            vol_ckpt_dir = root / "data" / "models" / "checkpoints"
            vol_ckpt_dir.mkdir(parents=True, exist_ok=True)

            with patch.dict(os.environ, {"COMFY_DIR": str(comfy_dir)}, clear=False):
                resolved = _resolve_clip_bpe_path(explicit=None, model_dir=vol_ckpt_dir)
            self.assertEqual(resolved.resolve(), merges_file.resolve())
            tok = SimpleCLIPTokenizer(resolved)
            token_ids = tok.encode("main foreground object")[0]
            self.assertEqual(token_ids[0], SimpleCLIPTokenizer.START_TOKEN)
            self.assertEqual(len(token_ids), SimpleCLIPTokenizer.MAX_LENGTH)

            # Also verify legacy bpe_simple_vocab_16e6.txt.gz still resolves when merges.txt is absent
            merges_file.unlink()
            legacy_file = comfy_dir / "comfy" / "sd1_tokenizer" / "bpe_simple_vocab_16e6.txt.gz"
            legacy_file.write_bytes(b"fake-bpe")
            with patch.dict(os.environ, {"COMFY_DIR": str(comfy_dir)}, clear=False):
                resolved2 = _resolve_clip_bpe_path(explicit=None, model_dir=vol_ckpt_dir)
            self.assertEqual(resolved2.resolve(), legacy_file.resolve())

    def test_sam31_multi_query_merge_keeps_full_character_plus_clothing_and_drops_bg_mask(self):
        # Slot 0 = full character (head y=4..20, body y=20..44, legs y=44..60)
        # Slot 1 = dress/object only (y=20..44)
        # Slot 2 = degenerate whole-frame background mask (>96% coverage) -> must be ignored!
        char_arr = np.zeros((64, 64), dtype=np.uint8)
        char_arr[4:60, 20:44] = 255
        dress_arr = np.zeros((64, 64), dtype=np.uint8)
        dress_arr[20:44, 16:48] = 255  # wider skirt overlapping character body
        bg_arr = np.full((64, 64), 255, dtype=np.uint8)

        merged_png = k3d_client._merge_sam31_subject_masks([char_arr, dress_arr, bg_arr])
        self.assertIsNotNone(merged_png)
        with Image.open(io.BytesIO(merged_png)) as im:
            m = np.asarray(im.convert("L"))
        self.assertEqual(int(m[10, 32]), 255)  # head kept!
        self.assertEqual(int(m[52, 32]), 255)  # legs kept!
        self.assertEqual(int(m[30, 18]), 255)  # wider overlapping dress kept!
        self.assertEqual(int(m[0, 0]), 0)      # corner stays background (degenerate bg_arr ignored!)

    def test_phase_aware_checkerboard_preserves_white_and_grey_dress_interior(self):
        # Create a 128x128 baked grey/white checkerboard (8px tiles) containing a figure wearing
        # a solid white dress with soft grey shading matching both checkerboard tile colors.
        h, w, tile = 128, 128, 8
        yy, xx = np.mgrid[0:h, 0:w]
        phase = ((yy // tile) + (xx // tile)) & 1
        arr = np.where(phase[..., None] == 0, 192, 214).astype(np.uint8)
        arr = np.repeat(arr, 3, axis=-1)
        # Draw a solid dark outline around a white+grey-shaded dress interior (32..96, 40..88)
        arr[30:98, 38:90] = (70, 50, 110)  # colored border/outfit outline
        arr[34:94, 42:86] = (214, 214, 214)  # white dress matching c2
        arr[52:74, 52:76] = (192, 192, 192)  # grey shading matching c1 (non-alternating!)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "white_dress_cb.png"
            Image.fromarray(arr, mode="RGB").save(p)
            mask_bytes, bg_kind = k3d_client.extract_clean_background_mask(p)
        self.assertEqual(bg_kind, "checkerboard")
        self.assertIsNotNone(mask_bytes)
        with Image.open(io.BytesIO(mask_bytes)) as im:
            m = np.asarray(im.convert("L"))
        self.assertEqual(int(m[4, 4]), 0)       # checkerboard background removed
        self.assertEqual(int(m[40, 60]), 255)   # white dress kept intact (no hole!)
        self.assertEqual(int(m[60, 64]), 255)   # grey-shaded dress interior kept intact (no hole!)

    def test_blender_pole_camera_parity_and_auto_placement(self):
        import math
        from h3_app.serve.models.kandinsky3d import (
            _ortho_world_to_camera,
            _resolve_geo_placement,
            _resolve_tex_offload,
        )

        # Top (elev=+pi/2) and bottom (elev=3pi/2) pole matrices must match Blender 4.1.1 exactly
        w2c_top, _ = _ortho_world_to_camera(math.pi / 2.0, 0.0, 1.5)
        w2c_bot, _ = _ortho_world_to_camera(3.0 * math.pi / 2.0, 0.0, 1.5)
        np.testing.assert_allclose(w2c_top[:, :3], np.diag([-1.0, -1.0, 1.0]), atol=1e-6)
        np.testing.assert_allclose(w2c_bot[:, :3], np.diag([-1.0, 1.0, -1.0]), atol=1e-6)
        self.assertAlmostEqual(float(w2c_top[2, 3]), -1.5, places=6)
        self.assertAlmostEqual(float(w2c_bot[2, 3]), -1.5, places=6)

        with patch("h3_app.serve.models.kandinsky3d._gpu_total_gib", return_value=96.0):
            self.assertEqual(_resolve_geo_placement("auto", torch.device("cuda:0")), "resident")
            self.assertEqual(_resolve_tex_offload("auto", torch.device("cuda:0")), "none")
        with patch("h3_app.serve.models.kandinsky3d._gpu_total_gib", return_value=24.0):
            self.assertEqual(_resolve_geo_placement("auto", torch.device("cuda:0")), "staged")
            self.assertEqual(_resolve_tex_offload("auto", torch.device("cuda:0")), "model")
        with patch("h3_app.serve.models.kandinsky3d._gpu_total_gib", return_value=16.0):
            self.assertEqual(_resolve_tex_offload("auto", torch.device("cuda:0")), "sequential")

    def test_run_def_fast_vectorized_stages_dijkstra_and_cancellation(self):
        from h3_app.serve.models.kandinsky3d import (
            _RequestCancelledError,
            build_box_island_uv_atlas,
            render_six_view_native,
            run_def_fast,
        )

        # Build a closed 3D octahedron-like UV mesh with UV seams and test full 5-channel DEF bake
        nu, nv = 24, 18
        u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        v = np.linspace(0.08 * np.pi, 0.92 * np.pi, nv)
        uu, vv = np.meshgrid(u, v)
        verts = np.stack(
            [0.42 * np.sin(vv) * np.cos(uu), 0.42 * np.cos(vv), 0.42 * np.sin(vv) * np.sin(uu)],
            axis=-1,
        ).reshape(-1, 3).astype(np.float32)
        faces = np.asarray(
            [
                tri
                for r in range(nv - 1)
                for c in range(nu)
                for c2 in ((c + 1) % nu,)
                for i0, i1, i2, i3 in ((r * nu + c, r * nu + c2, (r + 1) * nu + c, (r + 1) * nu + c2),)
                for tri in ([i0, i2, i1], [i1, i2, i3])
            ],
            dtype=np.int64,
        )
        uv_mesh = build_box_island_uv_atlas(SimpleNamespace(vertices=verts, faces=faces, visual=None), uv_resolution=256)
        rendered, _, _ = render_six_view_native(uv_mesh, resolution=192)
        views = []
        for idx in range(6):
            yy, xx = np.mgrid[0:192, 0:192].astype(np.float32) / 192.0
            rgb = np.stack([0.2 + 0.5 * xx, 0.25 + 0.5 * yy, np.full_like(xx, 0.12 * idx + 0.15)], axis=-1)
            mr = np.stack([0.5 + 0.2 * xx, 0.15 + 0.1 * yy], axis=-1)
            views.append(np.concatenate([rgb, mr], axis=-1).astype(np.float32))

        baked, observed, diag = run_def_fast(uv_mesh, views, rendered, 256, "cpu", [1.0] * 6)
        self.assertEqual(baked.shape, (256, 256, 5))
        self.assertEqual(baked.dtype, np.uint8)
        self.assertEqual(observed.shape, (256, 256))
        self.assertGreater(int(diag["uv_raster"]["covered_texels"]), 500)
        self.assertGreater(int(observed.sum()), 200)
        self.assertEqual(len(diag["scalar_f2"]), 2)
        # Every covered UV surface texel gets finite non-zero RGB + roughness/metallic values
        valid_surface = diag["surface"]["valid"]
        self.assertTrue(np.all(baked[valid_surface, :3].sum(axis=-1) > 0))

        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(_RequestCancelledError):
            run_def_fast(uv_mesh, views, rendered, 256, "cpu", [1.0] * 6, cancel_event=cancel)

    def test_sanitize_rgba_despeckles_matting_dust_pads_borders_and_downscales_cleanly(self):
        from h3_app.serve.models.kandinsky3d import prepare_conditioning_rgba, sanitize_rgba_for_3d_conditioning

        # 1) External mask zeroes background RGB where alpha == 0 (no bright green halo bleed)
        neon_bg = np.full((32, 32, 3), (0, 255, 0), dtype=np.uint8)
        neon_bg[8:24, 8:24] = (200, 60, 40)
        rgb_buf = io.BytesIO()
        Image.fromarray(neon_bg, mode="RGB").save(rgb_buf, format="PNG")
        mask_arr = np.zeros((32, 32), dtype=np.uint8)
        mask_arr[8:24, 8:24] = 255
        mask_buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(mask_buf, format="PNG")

        rgba, has_alpha = prepare_conditioning_rgba(rgb_buf.getvalue(), mask_source=mask_buf.getvalue())
        self.assertTrue(has_alpha)
        arr = np.asarray(rgba)
        self.assertEqual(tuple(arr[0, 0]), (0, 0, 0, 0))
        self.assertEqual(tuple(arr[16, 16]), (200, 60, 40, 255))

        # 2) Corner alpha=2 dust speck is cleared without triggering false border padding on centered subject
        dusty = arr.copy()
        dusty[0, 0] = (0, 255, 0, 2)
        cleaned_centered = sanitize_rgba_for_3d_conditioning(Image.fromarray(dusty, mode="RGBA"))
        self.assertEqual(cleaned_centered.size, (32, 32))
        self.assertEqual(int(np.asarray(cleaned_centered)[0, 0, 3]), 0)

        # 3) Bottom-cropped bust touching y == H-1 gets transparent border margin so recenter never skips
        cropped = np.zeros((40, 40, 4), dtype=np.uint8)
        cropped[10:40, 12:28] = (180, 120, 90, 255)
        padded = sanitize_rgba_for_3d_conditioning(Image.fromarray(cropped, mode="RGBA"))
        self.assertGreater(padded.width, 40)
        self.assertGreater(padded.height, 40)
        p_alpha = np.asarray(padded.getchannel("A"))
        self.assertEqual(int(p_alpha[0, :].max()), 0)
        self.assertEqual(int(p_alpha[-1, :].max()), 0)
        self.assertEqual(int(p_alpha[:, 0].max()), 0)
        self.assertEqual(int(p_alpha[:, -1].max()), 0)

        # 4) Oversized >2048px RGBA downscales cleanly without bleeding neon background RGB
        big_arr = np.zeros((2400, 1800, 4), dtype=np.uint8)
        big_arr[..., :3] = (0, 255, 0)  # neon RGB in transparent region
        big_arr[600:1800, 500:1300] = (200, 80, 40, 255)
        big_buf = io.BytesIO()
        Image.fromarray(big_arr, mode="RGBA").save(big_buf, format="PNG", compress_level=1)
        big_out, big_has_alpha = prepare_conditioning_rgba(big_buf.getvalue())
        self.assertTrue(big_has_alpha)
        self.assertEqual(max(big_out.size), 2048)
        big_out_arr = np.asarray(big_out)
        # Interior stays pure red-orange with zero green contamination at edges
        fg_pixels = big_out_arr[big_out_arr[..., 3] > 200]
        self.assertLessEqual(int(fg_pixels[:, 1].max()), 85)

    def test_high_res_small_tile_checkerboard_cutout_avoids_moire(self):
        # 1024x1024 RGB image with fine 6px baked checkerboard (previously smeared by 640px downsampling)
        h, w, tile = 1024, 1024, 6
        yy, xx = np.mgrid[0:h, 0:w]
        phase = ((yy // tile) + (xx // tile)) & 1
        arr = np.repeat(np.where(phase[..., None] == 0, 194, 216).astype(np.uint8), 3, axis=-1)
        arr[260:780, 300:724] = (195, 75, 55)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "hires_cb.png"
            Image.fromarray(arr, mode="RGB").save(src, compress_level=1)
            mask_png, kind = k3d_client.extract_clean_background_mask(src)
        self.assertEqual(kind, "checkerboard")
        self.assertIsNotNone(mask_png)
        with Image.open(io.BytesIO(mask_png)) as im:
            m = np.asarray(im.convert("L"))
        self.assertEqual(m.shape, (1024, 1024))
        self.assertEqual(int(m[10, 10]), 0)
        self.assertEqual(int(m[512, 512]), 255)

    def test_vram_aware_footprints_local_ipc_keep_geometry_and_negative_seed(self):
        with patch("h3_app.kandinsky3d.detect_local_gpu", return_value=("RTX 4080", 16 * 1024)):
            self.assertLessEqual(k3d_client._estimate_geo_footprint_mib("auto"), 16.0 * 1024.0)
            self.assertEqual(k3d_client._estimate_tex_footprint_mib("auto"), 12.0 * 1024.0)
        with patch("h3_app.kandinsky3d.detect_local_gpu", return_value=("RTX 4090", 24 * 1024)):
            self.assertLessEqual(k3d_client._estimate_geo_footprint_mib("auto"), 16.0 * 1024.0)
            self.assertEqual(k3d_client._estimate_tex_footprint_mib("auto"), 20.0 * 1024.0)
        with patch("h3_app.kandinsky3d.detect_local_gpu", return_value=("RTX PRO 6000", 96 * 1024)):
            self.assertEqual(k3d_client._estimate_geo_footprint_mib("auto"), 32.0 * 1024.0)
            self.assertEqual(k3d_client._estimate_tex_footprint_mib("auto"), 24.0 * 1024.0)

        with tempfile.TemporaryDirectory(prefix="h3-k3d-ipc-") as td:
            root = Path(td)
            comfy_dir = root / "ComfyUI"
            models_root = comfy_dir / "models"
            _create_fake_geo_dir(models_root / "kandinsky3d")
            _create_fake_tex_dir(models_root / "kandinsky3d")
            dino = k3d_client.dino_bundle_dir(models_root)
            dino.mkdir(parents=True, exist_ok=True)
            (dino / "config.json").write_text("{}", encoding="utf-8")
            (dino / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (dino / "model.safetensors").write_bytes(b"stub")

            src_rgba = root / "hero.png"
            src_rgba.write_bytes(_make_png_bytes(32, 32, mode="RGBA", transparent_border=True))
            out_dir = root / "out" / "kandinsky3d"
            out_glb = out_dir / "kandinsky3d_item.glb"
            media_dir = root / "serve_media"
            media_dir.mkdir(parents=True, exist_ok=True)

            runtime = SimpleNamespace(
                comfy_dir=comfy_dir,
                script_dir=root,
                output_dir=root / "out",
                generation_timeout=120,
            )
            fake_mgr = MagicMock()
            fake_mgr.settings = SimpleNamespace(endpoint_url="", media_dir=media_dir)
            seen_calls: list[tuple[str, dict]] = []

            def _fake_local_post(path: str, payload: dict, timeout: float = 600.0):
                seen_calls.append((path, dict(payload)))
                resp = MagicMock()
                resp.status_code = 200
                # Real local IPC uses file paths instead of multi-MB base64 strings!
                self.assertIn("image_path", payload)
                self.assertNotIn("image", payload)
                self.assertIn("output_path", payload)
                out_p = Path(payload["output_path"])
                if path == "/v1/vision/mesh3d":
                    out_p.write_bytes(b"glTF\x02\x00\x00\x00GEO_IPC")
                    resp.json.return_value = {
                        "type": "done",
                        "output_path": str(out_p),
                        "bytes": 19,
                        "vertices": 8,
                        "faces": 12,
                        "watertight": True,
                        "seed": payload["seed"],
                        "elapsed_s": 0.4,
                    }
                elif path == "/v1/vision/texture3d":
                    self.assertIn("mesh_path", payload)
                    self.assertNotIn("mesh", payload)
                    self.assertEqual(Path(payload["mesh_path"]).read_bytes(), b"glTF\x02\x00\x00\x00GEO_IPC")
                    out_p.write_bytes(b"glTF\x02\x00\x00\x00TEX_IPC")
                    resp.json.return_value = {
                        "type": "done",
                        "output_path": str(out_p),
                        "bytes": 19,
                        "renderer": "native",
                        "uv_method": "xatlas",
                        "vertices": 24,
                        "faces": 12,
                        "watertight": True,
                        "seed": payload["seed"],
                        "elapsed_s": 0.6,
                    }
                else:
                    raise AssertionError(f"Unexpected path: {path}")
                return resp

            fake_mgr.post_json.side_effect = _fake_local_post
            with (
                patch("h3_app.kandinsky3d.supports_local_gpu", return_value=True),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
                patch("h3_app.gpu_runtime.persist_caches"),
            ):
                res = k3d_client.image_to_3d(
                    input_path=src_rgba,
                    output_path=out_glb,
                    with_texture=True,
                    keep_geometry=False,
                    seed=-1,
                    runtime=runtime,
                    report=None,
                )

            self.assertEqual(len(seen_calls), 2)
            geo_seed = seen_calls[0][1]["seed"]
            tex_seed = seen_calls[1][1]["seed"]
            self.assertGreaterEqual(geo_seed, 0)
            self.assertEqual(geo_seed, tex_seed)
            self.assertEqual(res["seed"], geo_seed)
            self.assertTrue(out_glb.is_file())
            self.assertEqual(out_glb.read_bytes(), b"glTF\x02\x00\x00\x00TEX_IPC")
            # keep_geometry=False leaves NO orphan *_geometry.glb in Media folder!
            self.assertEqual([p.name for p in out_dir.glob("*.glb")], ["kandinsky3d_item.glb"])
            self.assertNotIn("geometry_output", res)
            # IPC scratch folder is completely clean after completion
            self.assertEqual(list((media_dir / "mesh3d_ipc").glob("*")), [])

    def test_batched_cfg_texture_diffusion_halves_forwards_and_handles_oom(self):
        from h3_app.serve.models.kandinsky3d.runners import _diffuse_texture_maps_fast

        class _FakeTexTransformer:
            def __init__(self, *, fail_batch2: bool = False):
                self.dtype = torch.float32
                self.config = SimpleNamespace(out_channels=4, patch_size=2)
                self.calls: list[tuple[int, bool]] = []
                self.rope_calls = 0
                self.fail_batch2 = fail_batch2

            def rope(self, rotary_input):
                self.rope_calls += 1
                return (torch.ones(16, 4), torch.zeros(16, 4))

            def __call__(
                self,
                model_in,
                prompt,
                img_cond,
                t_b,
                orig_s,
                targ_s,
                crop,
                *,
                return_dict=False,
                image_rotary_emb=None,
            ):
                b = int(model_in.shape[0])
                if self.fail_batch2 and b == 2:
                    raise torch.cuda.OutOfMemoryError("simulated OOM on batch=2")
                self.calls.append((b, image_rotary_emb is not None))
                # Deterministic linear function of model_in + img_cond so B=2 equals 2x B=1
                lat = model_in[:, :4]
                ic = img_cond[:, :4]
                ic_pad = torch.nn.functional.interpolate(ic, size=lat.shape[-2:], mode="nearest")
                return (lat * 0.5 + ic_pad * 0.25,)

        class _FakeVAE:
            dtype = torch.float32
            config = SimpleNamespace(scaling_factor=1.0)

            def decode(self, z):
                return SimpleNamespace(sample=torch.tanh(z[:, :3]))

        class _FakeSched:
            config = SimpleNamespace(
                num_train_timesteps=1000,
                base_image_seq_len=256,
                base_shift=0.5,
                max_shift=1.15,
            )

            def set_timesteps(self, steps=None, device=None, timesteps=None, sigmas=None, mu=None):
                self.timesteps = torch.tensor(timesteps or [1000.0, 500.0, 1.0], device=device, dtype=torch.float32)

            def step(self, pred, t, latents, generator=None):
                return SimpleNamespace(prev_sample=latents - 0.1 * pred)

        def _build_pipe(fail_batch2: bool):
            tx = _FakeTexTransformer(fail_batch2=fail_batch2)
            cfg = SimpleNamespace(
                n_rows=3,
                n_cols=2,
                canvas_height=48,
                canvas_width=32,
                pbr_start=True,
                num_inference_steps=4,
                guidance_scale=2.5,
                material_guidance_scale=1.5,
            )

            class _Pipe:
                _execution_device = torch.device("cpu")
                transformer = tx
                vae = _FakeVAE()
                scheduler = _FakeSched()
                config = cfg
                vae_scale_factor = 8

                @staticmethod
                def _rgba(im, *, device):
                    arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
                    t = torch.from_numpy(arr).permute(2, 0, 1).to(device)
                    return t[:3], t[3:4]

                def _canvas(self, items, *, device):
                    tiles = []
                    for it in items:
                        t = torch.as_tensor(it, device=device, dtype=torch.float32)
                        if t.ndim == 3 and t.shape[-1] == 3:
                            t = t.permute(2, 0, 1)
                        if t.shape[0] == 1:
                            t = t.expand(3, -1, -1)
                        tiles.append(torch.nn.functional.interpolate(t[None], size=(16, 16), mode="bilinear", align_corners=False)[0])
                    rows = [torch.cat(tiles[i : i + 2], dim=2) for i in range(0, 6, 2)]
                    return torch.cat(rows, dim=1)[None]

                @staticmethod
                def _encode(img):
                    return torch.nn.functional.avg_pool2d(img[:, :2], kernel_size=8, stride=8)

                @staticmethod
                def _normal_vae_range(img):
                    return img * 2 - 1

            return _Pipe(), tx

        img = Image.open(io.BytesIO(_make_png_bytes(16, 16, mode="RGBA", transparent_border=True)))
        pos_maps = [np.zeros((16, 16, 3), dtype=np.float32) for _ in range(6)]
        nrm_maps = [np.full((16, 16, 3), 0.5, dtype=np.float32) for _ in range(6)]

        # 1) Batched B=2 runs 4 forwards (not 8!), caches RoPE once, and emits 4 step events
        pipe_fast, tx_fast = _build_pipe(fail_batch2=False)
        steps_seen: list[tuple[int, int]] = []
        out_fast = _diffuse_texture_maps_fast(
            pipe_fast,
            img,
            position_maps=pos_maps,
            normal_maps=nrm_maps,
            generator=torch.Generator().manual_seed(99),
            num_inference_steps=4,
            guidance_scale=2.5,
            material_guidance_scale=1.5,
            cancel_event=None,
            on_step=lambda s, tot: steps_seen.append((s, tot)),
        )
        self.assertEqual(tx_fast.rope_calls, 1)
        self.assertEqual(tx_fast.calls, [(2, True)] * 4)
        self.assertEqual(steps_seen, [(1, 4), (2, 4), (3, 4), (4, 4)])

        # 2) OOM on B=2 automatically falls back to B=1 and produces identical latents/textures!
        pipe_oom, tx_oom = _build_pipe(fail_batch2=True)
        out_oom = _diffuse_texture_maps_fast(
            pipe_oom,
            img,
            position_maps=pos_maps,
            normal_maps=nrm_maps,
            generator=torch.Generator().manual_seed(99),
            num_inference_steps=4,
            guidance_scale=2.5,
            material_guidance_scale=1.5,
            cancel_event=None,
            on_step=None,
        )
        self.assertEqual(tx_oom.rope_calls, 1)
        self.assertEqual(tx_oom.calls, [(1, True)] * 8)
        torch.testing.assert_close(out_fast.albedo, out_oom.albedo, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_fast.material, out_oom.material, atol=1e-6, rtol=1e-6)

    def test_solid_background_clears_enclosed_handle_and_spear_loops_while_preserving_light_garments(self) -> None:
        from h3_app.kandinsky3d.cutout import apply_mask_to_rgba_png, extract_clean_background_mask

        # Uniform light-grey studio backdrop (#E4E6EB = 228, 230, 235)
        canvas = np.zeros((256, 256, 3), dtype=np.uint8)
        canvas[:, :] = (228, 230, 235)

        # 1) Enclosed foreground ring (e.g. teapot handle / spear-arm-cloak loop) trapping real flat studio backdrop
        yy, xx = np.ogrid[:256, :256]
        ring_dist = np.sqrt((yy - 96) ** 2 + (xx - 128) ** 2)
        handle_ring = (ring_dist >= 28.0) & (ring_dist <= 44.0)
        canvas[handle_ring] = (150, 95, 45)  # bamboo/spear foreground

        # 2) Foreground body below with a shaded light-silver armor/garment patch whose center crosses close to bg_rgb
        body = (yy >= 136) & (yy <= 232) & (xx >= 72) & (xx <= 184)
        canvas[body] = (135, 35, 45)  # crimson cloak
        # Smoothly shaded silver-white breastplate (gradual shading roll-off + realistic surface gradient)
        armor = (yy >= 152) & (yy <= 204) & (xx >= 96) & (xx <= 160)
        shade = np.clip(210.0 + (xx - 96) * 0.65 + (yy - 152) * 0.35, 195.0, 252.0)
        canvas[armor, 0] = shade.astype(np.uint8)[armor]
        canvas[armor, 1] = np.clip(shade + 1.0, 0, 255).astype(np.uint8)[armor]
        canvas[armor, 2] = np.clip(shade + 5.0, 0, 255).astype(np.uint8)[armor]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "studio_loop.png"
            Image.fromarray(canvas, mode="RGB").save(src)
            mask_bytes, kind = extract_clean_background_mask(src)
            self.assertEqual(kind, "solid")
            self.assertIsNotNone(mask_bytes)
            rgba_bytes, _ = apply_mask_to_rgba_png(src, mask_bytes)
            rgba = np.asarray(Image.open(io.BytesIO(rgba_bytes)), dtype=np.uint8)

            # Enclosed flat studio backdrop inside the handle/spear loop is cleared to transparent!
            self.assertEqual(int(rgba[96, 128, 3]), 0)
            # Handle ring itself stays opaque foreground
            self.assertEqual(int(rgba[96, 92, 3]), 255)
            # Shaded silver-white breastplate stays 100% opaque foreground (zero false interior holes!)
            self.assertTrue(np.all(rgba[156:200, 100:156, 3] == 255))

    def test_sanitize_rgba_preserves_aspect_ratio_on_non_square_portrait_and_landscape(self) -> None:
        from h3_app.serve.models.kandinsky3d.mesh_io import sanitize_rgba_for_3d_conditioning

        # 9:16 portrait subject (tall slender 200x700 character inside 360x800 canvas)
        portrait = np.zeros((800, 360, 4), dtype=np.uint8)
        portrait[50:750, 80:280] = (180, 60, 70, 255)
        out = sanitize_rgba_for_3d_conditioning(Image.fromarray(portrait, mode="RGBA"))
        self.assertEqual(out.size[0], out.size[1])  # Square canvas prevents upstream prepare_canvas squash!
        alpha = np.asarray(out.getchannel("A"), dtype=np.uint8)
        ys, xs = np.nonzero(alpha > 0)
        fg_w = int(xs.max() - xs.min() + 1)
        fg_h = int(ys.max() - ys.min() + 1)
        self.assertAlmostEqual(fg_h / fg_w, 700.0 / 200.0, places=2)
        # Margin guaranteed on all 4 borders
        self.assertGreater(int(xs.min()), 4)
        self.assertGreater(int(ys.min()), 4)
        self.assertLess(int(xs.max()), out.size[0] - 5)
        self.assertLess(int(ys.max()), out.size[1] - 5)


if __name__ == "__main__":
    unittest.main()
