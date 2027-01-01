"""Zero-Blender native six-view orthographic rasterizer and multi-angle turnaround renderer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .mesh_io import (
    _DEFAULT_TURNAROUND_ANGLES,
    _SIX_VIEW_AZIMUTHS,
    _SIX_VIEW_CAMERA_RADIUS,
    _SIX_VIEW_ELEVATIONS,
    _image_to_png_b64,
    _mesh_metadata,
    _pkg,
)


def _blender_normalized_vertices_and_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match Blender's glTF Z-up axis mapping and unit-extent centering from `blender_six_view.py`.

    Returns ``(verts_world [V, 3], vert_normals [V, 3], face_normals [F, 3])`` in float32.
    """
    v = np.asarray(vertices, dtype=np.float64)[:, (0, 2, 1)].copy()
    v[:, 1] *= -1.0
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Cannot normalize an empty triangle mesh")
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    longest = float((hi - lo).max())
    if longest <= 1e-12:
        raise ValueError("Input mesh has zero spatial extent")
    v = v * (1.0 / longest)
    v = v - (v.min(axis=0) + v.max(axis=0)) * 0.5

    tri = v[f]
    raw_fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(raw_fn, axis=1, keepdims=True)
    face_normals = np.divide(raw_fn, np.maximum(fn_len, 1e-12))

    if vertex_normals is not None and len(vertex_normals) == len(v):
        vn = np.asarray(vertex_normals, dtype=np.float64)[:, (0, 2, 1)].copy()
        vn[:, 1] *= -1.0
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))
    else:
        vn = np.zeros_like(v)
        for corner in range(3):
            np.add.at(vn, f[:, corner], raw_fn)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))

    return v.astype(np.float32), vn.astype(np.float32), face_normals.astype(np.float32)


def _ortho_world_to_camera(
    elevation_rad: float,
    azimuth_rad: float,
    radius: float = _SIX_VIEW_CAMERA_RADIUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(world_to_camera [3, 4], cam_pos [3])`` matching Blender's ``(-loc).to_track_quat('-Z', 'Y')``."""
    cam_pos = np.array(
        [
            radius * math.cos(azimuth_rad) * math.cos(elevation_rad),
            radius * math.sin(azimuth_rad) * math.cos(elevation_rad),
            radius * math.sin(elevation_rad),
        ],
        dtype=np.float64,
    )
    z_axis = cam_pos / max(float(np.linalg.norm(cam_pos)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, world_up))) > 0.9999:
        if z_axis[2] > 0.0:
            x_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            y_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            x_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        x_axis = np.cross(world_up, z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)

    rot = np.stack((x_axis, y_axis, z_axis), axis=0)
    trans = -(rot @ cam_pos)
    mat = np.concatenate((rot, trans[:, None]), axis=1).astype(np.float32)
    return mat, cam_pos.astype(np.float32)


def _rasterize_ortho_zbuffer(
    verts_world: np.ndarray,
    faces: np.ndarray,
    world_to_camera: np.ndarray,
    resolution: int,
    *,
    ortho_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized orthographic z-buffer triangle rasterizer matching `texture_projection.inverse_projection`."""
    res = int(resolution)
    rot = world_to_camera[:, :3].astype(np.float64)
    trans = world_to_camera[:, 3].astype(np.float64)
    cam = verts_world.astype(np.float64) @ rot.T + trans[None, :]

    inv_scale = float(res) / float(ortho_scale)
    px = (cam[:, 0] + 0.5 * ortho_scale) * inv_scale - 0.5
    py = (0.5 * ortho_scale - cam[:, 1]) * inv_scale - 0.5
    pz = -cam[:, 2]

    f = np.asarray(faces, dtype=np.int64)
    x0, x1, x2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
    y0, y1, y2 = py[f[:, 0]], py[f[:, 1]], py[f[:, 2]]
    z0, z1, z2 = pz[f[:, 0]], pz[f[:, 1]], pz[f[:, 2]]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    xmin = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    xmax = np.minimum(res - 1, np.floor(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    ymin = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    ymax = np.minimum(res - 1, np.floor(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

    valid_tri = (np.abs(denom) > 1e-10) & (xmin <= xmax) & (ymin <= ymax)
    tri_ids = np.flatnonzero(valid_tri)

    zbuf = np.full((res, res), np.inf, dtype=np.float64)
    face_id = np.full((res, res), -1, dtype=np.int32)
    bary = np.zeros((res, res, 3), dtype=np.float32)

    if len(tri_ids) == 0:
        return face_id, bary, zbuf.astype(np.float32)

    bw = xmax[tri_ids] - xmin[tri_ids] + 1
    bh = ymax[tri_ids] - ymin[tri_ids] + 1
    areas = bw.astype(np.int64) * bh.astype(np.int64)

    large_ids = tri_ids[areas > 8192]
    for mask, budget, sort_depth in (
        (areas <= 64, 500_000, True),
        ((areas > 64) & (areas <= 8192), 65_536, False),
    ):
        small_ids = tri_ids[mask]
        if len(small_ids) == 0:
            continue
        s_areas = areas[mask]
        s_bw = bw[mask]
        s_xmin = xmin[small_ids]
        s_ymin = ymin[small_ids]
        cum = np.cumsum(s_areas)
        start = 0
        n_small = len(small_ids)
        zbuf_flat = zbuf.ravel()
        fid_flat = face_id.ravel()
        bary_flat = bary.reshape(-1, 3)

        while start < n_small:
            base = int(cum[start - 1]) if start > 0 else 0
            end = int(np.searchsorted(cum, base + budget, side="right"))
            if end <= start:
                end = start + 1
            end = min(end, n_small)

            sl = slice(start, end)
            chunk_tids = small_ids[sl]
            chunk_areas = s_areas[sl]
            total_cands = int(chunk_areas.sum())
            if total_cands > 0:
                offsets = np.cumsum(chunk_areas) - chunk_areas
                local_idx = np.arange(total_cands, dtype=np.int32) - np.repeat(offsets.astype(np.int32), chunk_areas)
                w_rep = np.repeat(s_bw[sl], chunk_areas)
                cx = np.repeat(s_xmin[sl], chunk_areas) + (local_idx % w_rep)
                cy = np.repeat(s_ymin[sl], chunk_areas) + (local_idx // w_rep)

                t_idx = np.repeat(chunk_tids, chunk_areas)
                d_val = denom[t_idx]
                w0 = ((y1[t_idx] - y2[t_idx]) * (cx - x2[t_idx]) + (x2[t_idx] - x1[t_idx]) * (cy - y2[t_idx])) / d_val
                w1 = ((y2[t_idx] - y0[t_idx]) * (cx - x2[t_idx]) + (x0[t_idx] - x2[t_idx]) * (cy - y2[t_idx])) / d_val
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if np.any(inside):
                    ix = cx[inside]
                    iy = cy[inside]
                    iw0 = w0[inside]
                    iw1 = w1[inside]
                    iw2 = w2[inside]
                    it = t_idx[inside]
                    iz = iw0 * z0[it] + iw1 * z1[it] + iw2 * z2[it]
                    pix = iy * res + ix
                    if sort_depth:
                        order = np.argsort(-iz)
                        visible = order[iz[order] < zbuf_flat[pix[order]]]
                        zbuf_flat[pix[visible]] = iz[visible]
                    else:
                        closer = iz < zbuf_flat[pix]
                        np.minimum.at(zbuf_flat, pix, iz)
                        visible = np.flatnonzero(closer & (iz == zbuf_flat[pix]))[::-1]
                    pix_c = pix[visible]
                    fid_flat[pix_c] = it[visible]
                    bary_flat[pix_c, 0] = iw0[visible]
                    bary_flat[pix_c, 1] = iw1[visible]
                    bary_flat[pix_c, 2] = iw2[visible]
            start = end

    for t_idx in large_ids:
        x_lo, x_hi = int(xmin[t_idx]), int(xmax[t_idx])
        y_lo, y_hi = int(ymin[t_idx]), int(ymax[t_idx])
        yy, xx = np.mgrid[y_lo : y_hi + 1, x_lo : x_hi + 1]
        d_val = denom[t_idx]
        w0 = ((y1[t_idx] - y2[t_idx]) * (xx - x2[t_idx]) + (x2[t_idx] - x1[t_idx]) * (yy - y2[t_idx])) / d_val
        w1 = ((y2[t_idx] - y0[t_idx]) * (xx - x2[t_idx]) + (x0[t_idx] - x2[t_idx]) * (yy - y2[t_idx])) / d_val
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue
        iz = w0 * z0[t_idx] + w1 * z1[t_idx] + w2 * z2[t_idx]
        sub_z = zbuf[y_lo : y_hi + 1, x_lo : x_hi + 1]
        hit = inside & (iz < sub_z)
        if np.any(hit):
            sub_z[hit] = iz[hit]
            face_id[y_lo : y_hi + 1, x_lo : x_hi + 1][hit] = int(t_idx)
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 0][hit] = w0[hit]
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 1][hit] = w1[hit]
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 2][hit] = w2[hit]

    return face_id, bary, zbuf.astype(np.float32)


def render_six_view_native(
    mesh: Any,
    *,
    resolution: int = 512,
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray], list[np.ndarray]]:
    """Zero-Blender native six-view orthographic conditioning renderer for `Kandinsky3DTexturePipeline`."""
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts_world, _, face_normals = _blender_normalized_vertices_and_normals(verts_in, faces)

    res = int(resolution)
    rendered: list[dict[str, np.ndarray]] = []
    normal_maps: list[np.ndarray] = []
    position_maps: list[np.ndarray] = []

    fn = np.clip(face_normals * 0.5 + 0.5, 0.0, 1.0).astype(np.float16)
    fn_norm = np.sqrt(np.sum(fn**2, axis=-1, keepdims=True)) + np.float16(1e-6)
    normal_lut = (fn / fn_norm).astype(np.float32)

    def render_view(elev: float, azim: float):
        w2c, cam_pos = _ortho_world_to_camera(elev, azim, _SIX_VIEW_CAMERA_RADIUS)
        fid, bary, raw_depth = _rasterize_ortho_zbuffer(verts_world, faces, w2c, res, ortho_scale=1.0)
        hit = fid >= 0

        position = np.zeros((res, res, 3), dtype=np.float32)
        normal = np.zeros((res, res, 3), dtype=np.float32)
        cosine = np.zeros((res, res), dtype=np.float32)

        if np.any(hit):
            hy, hx = np.nonzero(hit)
            hf = fid[hy, hx]
            hb = bary[hy, hx]
            fv = faces[hf]

            pos_h = (
                verts_world[fv[:, 0]] * hb[:, 0:1]
                + verts_world[fv[:, 1]] * hb[:, 1:2]
                + verts_world[fv[:, 2]] * hb[:, 2:3]
            )
            position[hy, hx] = pos_h.astype(np.float16).astype(np.float32)
            normal[hy, hx] = normal_lut[hf]

            view_dir = cam_pos[None, :] - pos_h
            dot_val = np.sum(face_normals[hf] * view_dir, axis=-1)
            cosine[hy, hx] = np.clip(dot_val * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

        cam_radius = float(np.linalg.norm(w2c[:, 3]))
        d_min = cam_radius - math.sqrt(3.0)
        d_max = cam_radius + math.sqrt(3.0)
        depth_raw = np.where(hit, raw_depth, d_max)
        depth_clamped = np.clip(depth_raw, d_min, d_max).astype(np.float32)
        d_span = float(depth_clamped.max() - depth_clamped.min())
        if d_span <= 1e-8:
            depth_norm = np.zeros((res, res), dtype=np.float32)
        else:
            depth_norm = (1.0 - (depth_clamped - depth_clamped.min()) / d_span).astype(np.float32)
            depth_norm[~hit] = 0.0

        return {"position": position, "depth": depth_norm, "cosine": cosine, "world_to_camera": w2c}, normal

    workers = min(os.cpu_count() or 1, 6 if res <= 512 and len(faces) <= 150_000 else 2)
    if workers <= 1:
        pairs = [render_view(e, a) for e, a in zip(_SIX_VIEW_ELEVATIONS, _SIX_VIEW_AZIMUTHS)]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="k3d-view") as pool:
            pairs = list(pool.map(render_view, _SIX_VIEW_ELEVATIONS, _SIX_VIEW_AZIMUTHS))
    for view, normal in pairs:
        rendered.append(view)
        normal_maps.append(normal)
        position_maps.append(view["position"])

    return rendered, normal_maps, position_maps


def _extract_mesh_albedo_and_uv(mesh: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract optional ``(albedo_rgb_float [H, W, 3], uv [V, 2])`` from a textured trimesh."""
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    if uv is None:
        return None, None
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2 or len(uv_arr) != len(mesh.vertices):
        return None, None
    tex_img = None
    mat = getattr(visual, "material", None)
    if mat is not None:
        tex_img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if tex_img is None:
        tex_img = getattr(visual, "image", None)
    if tex_img is None:
        return None, None
    if isinstance(tex_img, Image.Image):
        albedo = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(tex_img, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        albedo = arr[..., :3]
    return albedo, uv_arr


def render_mesh_views(
    mesh: Any,
    *,
    angles: Sequence[tuple[str, float, float]] = _DEFAULT_TURNAROUND_ANGLES,
    resolution: int = 512,
    background: tuple[int, int, int] = (244, 246, 249),
    include_contact_sheet: bool = True,
) -> dict[str, Any]:
    """Render deterministic shaded multi-angle views (and optional turnaround contact sheet) of any mesh."""
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_normals_in = getattr(mesh, "vertex_normals", None)
    verts_world, vert_normals, _face_normals = _blender_normalized_vertices_and_normals(
        verts_in, faces, v_normals_in
    )
    albedo_tex, uv_arr = _extract_mesh_albedo_and_uv(mesh)
    res = max(64, min(2048, int(resolution)))
    bg_rgb = np.array(background, dtype=np.float32) / 255.0

    key_dir = np.array([0.45, 0.55, 0.70], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.65, 0.25, 0.50], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    def _render_single(entry: tuple[str, float, float]) -> tuple[Image.Image, dict[str, Any]]:
        label, azim_deg, elev_deg = entry
        w2c, _cam_pos = _ortho_world_to_camera(
            math.radians(float(elev_deg)),
            math.radians(float(azim_deg)),
            _SIX_VIEW_CAMERA_RADIUS,
        )
        fid, bary, _depth = _rasterize_ortho_zbuffer(verts_world, faces, w2c, res, ortho_scale=1.18)
        hit = fid >= 0
        canvas = np.broadcast_to(bg_rgb[None, None, :], (res, res, 3)).copy()
        alpha = np.zeros((res, res), dtype=np.uint8)

        if np.any(hit):
            hy, hx = np.nonzero(hit)
            hf = fid[hy, hx]
            hb = bary[hy, hx]
            fv = faces[hf]

            vn_h = (vert_normals[fv] * hb[..., None]).sum(axis=1)
            vn_h /= np.maximum(np.linalg.norm(vn_h, axis=-1, keepdims=True), 1e-12)
            n_cam = vn_h @ w2c[:, :3].T
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-12)

            ndotl_key = np.clip(n_cam @ key_dir, 0.0, 1.0)
            ndotl_fill = np.clip(n_cam @ fill_dir, 0.0, 1.0)
            rim = np.power(np.clip(1.0 - np.abs(n_cam[:, 2]), 0.0, 1.0), 2.5)

            if albedo_tex is not None and uv_arr is not None:
                uv_h = (uv_arr[fv] * hb[..., None]).sum(axis=1)
                th, tw = albedo_tex.shape[:2]
                tu = np.clip(np.rint(uv_h[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
                tv = np.clip(np.rint((1.0 - uv_h[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
                base_color = albedo_tex[tv, tu]
                shade = (0.55 + 0.38 * ndotl_key + 0.14 * ndotl_fill + 0.08 * rim)[:, None]
                lit = np.clip(base_color * shade, 0.0, 1.0)
            else:
                clay = np.array([0.76, 0.78, 0.81], dtype=np.float32)[None, :]
                shade = (0.28 + 0.58 * ndotl_key + 0.20 * ndotl_fill + 0.16 * rim)[:, None]
                lit = np.clip(clay * shade, 0.0, 1.0)

            canvas[hy, hx] = lit
            alpha[hy, hx] = 255

        rgba = np.concatenate((np.rint(canvas * 255.0).astype(np.uint8), alpha[..., None]), axis=-1)
        im = Image.fromarray(rgba, mode="RGBA")
        return im, {
            "label": str(label),
            "azimuth_deg": float(azim_deg),
            "elevation_deg": float(elev_deg),
            "width": res,
            "height": res,
            "png_base64": _image_to_png_b64(im),
        }

    angle_list = list(angles)
    workers = min(len(angle_list), os.cpu_count() or 1, 6 if res <= 768 else 2)
    if workers <= 1:
        outputs = [_render_single(entry) for entry in angle_list]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="k3d-turnaround") as pool:
            outputs = list(pool.map(_render_single, angle_list))

    pil_images = [im for im, _ in outputs]
    rendered_views = [meta for _, meta in outputs]

    result: dict[str, Any] = {"views": rendered_views, "textured": albedo_tex is not None}
    if include_contact_sheet and pil_images:
        cols = min(3, len(pil_images))
        rows = math.ceil(len(pil_images) / cols)
        sheet = Image.new("RGB", (cols * res, rows * res), background)
        for idx, view_im in enumerate(pil_images):
            r, c = divmod(idx, cols)
            flat = Image.new("RGB", (res, res), background)
            flat.paste(view_im, mask=view_im.getchannel("A"))
            sheet.paste(flat, (c * res, r * res))
        result["contact_sheet_png_base64"] = _image_to_png_b64(sheet)
        result["contact_sheet_size"] = [sheet.width, sheet.height]
    return result


def render_mesh_http(
    *,
    mesh_source: Path | bytes,
    mesh_file_type: str = "glb",
    angles: Sequence[tuple[str, float, float]] | None = None,
    resolution: int = 512,
    background: tuple[int, int, int] = (244, 246, 249),
    include_contact_sheet: bool = True,
) -> dict[str, Any]:
    """Render multi-angle turnaround views & optional contact sheet directly from a mesh source."""
    mesh = _pkg()._load_trimesh_from_source(mesh_source, file_type=mesh_file_type)
    resolved_angles = tuple(angles) if angles else _DEFAULT_TURNAROUND_ANGLES
    rendered = render_mesh_views(
        mesh,
        angles=resolved_angles,
        resolution=int(resolution),
        background=background,
        include_contact_sheet=bool(include_contact_sheet),
    )
    return {**_mesh_metadata(mesh), **rendered}
