"""UV atlas validation, isolated overlap repair, box-island fallback, and cancellable xatlas worker."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

from .mesh_io import (
    _RequestCancelledError,
    _pkg,
    _remap_uv_mesh,
    _wrap_uv_mesh,
)


def _clean_mesh_for_uv(mesh: Any) -> Any:
    """Drop non-finite vertices and zero-area/duplicate triangles so UV unwrappers never stall on slivers."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) < 3 or len(faces) < 1:
        raise ValueError("Input mesh has no valid triangles for UV unwrapping")
    finite_v = np.isfinite(verts).all(axis=1)
    valid_f = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
        & (faces >= 0).all(axis=1)
        & (faces < len(verts)).all(axis=1)
    )
    if valid_f.any():
        valid_f &= finite_v[faces].all(axis=1)
    faces = faces[valid_f]
    if not len(faces):
        raise ValueError("Input mesh has no finite non-degenerate faces")
    tri = verts[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    faces = faces[area2 > 1e-12]
    if not len(faces):
        raise ValueError("Input mesh has only zero-area faces")
    used, inv = np.unique(faces, return_inverse=True)
    clean_verts = verts[used].astype(np.float32)
    clean_faces = inv.reshape(-1, 3).astype(np.int64)
    return _wrap_uv_mesh(clean_verts, clean_faces)


def _uv_interiors_overlap(tri: np.ndarray, conflicts: np.ndarray | None = None) -> bool:
    """Sweep U bounds, then test separating edges on candidate CCW triangles."""
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    order = np.argsort(lo[:, 0])
    lo, hi, tri = lo[order], hi[order], tri[order]
    ends = np.searchsorted(lo[:, 0], hi[:, 0])

    def separated(a, b):
        edge = np.roll(a, -1, axis=1) - a
        delta = b[:, None, :, :] - a[:, :, None, :]
        cross = edge[:, :, None, 0] * delta[..., 1] - edge[:, :, None, 1] * delta[..., 0]
        return (cross <= 0).all(axis=2).any(axis=1)

    for start in range(0, len(tri), 128):
        rows = np.arange(start, min(start + 128, len(tri)))[:, None]
        stop = int(ends[rows].max())
        for left in range(start + 1, stop, 1024):
            cols = np.arange(left, min(left + 1024, stop))
            candidates = (
                (rows < cols)
                & (cols < ends[rows])
                & (lo[rows, 1] < hi[cols, 1])
                & (hi[rows, 1] > lo[cols, 1])
            )
            i, j = np.nonzero(candidates)
            for offset in range(0, len(i), 8192):
                chunk = slice(offset, offset + 8192)
                a, b = tri[start + i[chunk]], tri[left + j[chunk]]
                overlaps = ~(separated(a, b) | separated(b, a))
                if overlaps.any():
                    if conflicts is None:
                        return True
                    conflicts[order[left + j[chunk][overlaps]]] = True
    return conflicts is not None and bool(conflicts.any())


def _validate_uv_fast(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    *,
    conflicts: np.ndarray | None = None,
) -> bool:
    """Fast vectorized UV validity check (milliseconds instead of per-triangle Python loops)."""
    if uv.ndim != 2 or uv.shape != (len(vertices), 2) or not len(faces):
        return False
    if not np.isfinite(uv).all():
        return False
    if float(uv.min()) < -1e-4 or float(uv.max()) > 1.0 + 1e-4:
        return False
    span = uv.max(axis=0) - uv.min(axis=0)
    if float(span[0]) <= 1e-5 or float(span[1]) <= 1e-5:
        return False
    tri_uv = uv[faces].astype(np.float64)
    e1 = tri_uv[:, 1] - tri_uv[:, 0]
    e2 = tri_uv[:, 2] - tri_uv[:, 0]
    doubled_area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    collapsed = np.abs(doubled_area) <= 1e-12
    if collapsed.any():
        if conflicts is None:
            return False
        conflicts[collapsed] = True
    clockwise = doubled_area < 0
    tri_uv[clockwise] = tri_uv[clockwise, ::-1]
    return not _uv_interiors_overlap(tri_uv, conflicts)


def _finish_uv_atlas(
    source: Any,
    mapping: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    resolution: int,
    method: str,
) -> tuple[Any, str]:
    """Keep healthy charts intact and reserve a padded strip for isolated bad faces."""
    vertices = np.asarray(source.vertices)
    conflicts = np.zeros(len(faces), dtype=bool)
    if _validate_uv_fast(vertices[mapping], faces, uv, conflicts=conflicts):
        return _remap_uv_mesh(source, mapping, faces, uv), method

    count = int(conflicts.sum())
    cell = 16 if count <= (resolution // 16) * (resolution // 64) else 12
    columns = max(1, resolution // cell)
    for _ in range(4):
        count = int(conflicts.sum())
        rows = math.ceil(count / columns)
        if not count or count == len(faces) or rows * cell > resolution // 4:
            raise ValueError(f"Unusable {method} atlas ({count} conflicting faces of {len(faces)})")
        scaled = uv.astype(np.float32, copy=True)
        scaled[:, 1] *= 1 - rows * cell / resolution
        remaining = ~conflicts
        extra = np.zeros(remaining.sum(), dtype=bool)
        if _validate_uv_fast(vertices[mapping], faces[remaining], scaled, conflicts=extra):
            break
        conflicts[remaining] = extra
    else:
        raise ValueError(f"Could not repair {method} atlas")

    used, inverse = np.unique(faces[~conflicts], return_inverse=True)
    kept = scaled[used]
    ids = np.arange(count)
    origins = np.column_stack((ids % columns * cell, resolution - (1 + ids // columns) * cell))
    patches = (origins[:, None, :] + np.array([[3, 3], [cell - 3, 3], [3, cell - 3]])) / resolution
    packed = np.vstack((kept, patches.reshape(-1, 2))).astype(np.float32)
    remap = np.concatenate((mapping[used], mapping[faces[conflicts].ravel()]))
    repaired = np.empty_like(faces)
    repaired[~conflicts] = inverse.reshape(-1, 3)
    repaired[conflicts] = np.arange(len(used), len(remap)).reshape(-1, 3)
    return _remap_uv_mesh(source, remap, repaired, packed), method + "_repaired"


def _shelf_pack_boxes(widths: np.ndarray, heights: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Shelf-pack 2D bounding boxes into a tight square canvas; returns `(xs, ys, side)`."""
    n = len(widths)
    order = np.lexsort((-widths, -heights))
    ow = widths[order]
    oh = heights[order]

    def _try_pack(side: float) -> tuple[bool, np.ndarray, np.ndarray]:
        ox = np.empty(n, dtype=np.float64)
        oy = np.empty(n, dtype=np.float64)
        cur_x = 0.0
        cur_y = 0.0
        row_h = 0.0
        for i in range(n):
            w_i = float(ow[i])
            h_i = float(oh[i])
            if w_i > side:
                return False, ox, oy
            if cur_x > 0.0 and cur_x + pad + w_i > side:
                cur_y += row_h + pad
                cur_x = 0.0
                row_h = 0.0
            if cur_y + h_i > side:
                return False, ox, oy
            ox[i] = cur_x
            oy[i] = cur_y
            cur_x += w_i + pad
            if h_i > row_h:
                row_h = h_i
        return True, ox, oy

    total_area = float(np.sum((widths + pad) * (heights + pad)))
    lo = max(float(widths.max()), float(heights.max()), math.sqrt(max(total_area, 1e-12)))
    hi = lo
    ok, best_ox, best_oy = _try_pack(hi)
    while not ok:
        hi *= 1.5
        ok, best_ox, best_oy = _try_pack(hi)
    best_side = hi
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        ok_m, ox_m, oy_m = _try_pack(mid)
        if ok_m:
            hi = mid
            best_side, best_ox, best_oy = mid, ox_m, oy_m
        else:
            lo = mid

    xs = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.float64)
    xs[order] = best_ox
    ys[order] = best_oy
    return xs, ys, max(best_side, 1e-9)


def build_box_island_uv_atlas(mesh: Any, *, uv_resolution: int = 2048) -> Any:
    """Build a six-direction atlas while keeping adjacent faces in shared charts."""
    return _box_island_atlas(mesh, uv_resolution)[0]


def _box_island_atlas(mesh: Any, uv_resolution: int) -> tuple[Any, str]:
    """Build and validate a connected-island orthographic atlas with multi-layer fold peeling."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    if not len(verts) or not n_faces:
        raise ValueError("Cannot build UV atlas for an empty mesh")

    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis0 = np.argmax(np.abs(fn), axis=1)
    sign0 = (fn[np.arange(n_faces), axis0] >= 0.0).astype(np.int64)
    buckets = axis0 * 2 + sign0

    island_labels: np.ndarray | None = None
    try:
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components

        e01 = np.sort(faces[:, [0, 1]], axis=1)
        e12 = np.sort(faces[:, [1, 2]], axis=1)
        e20 = np.sort(faces[:, [2, 0]], axis=1)
        edges = np.concatenate((e01, e12, e20), axis=0)
        eface = np.tile(np.arange(n_faces, dtype=np.int64), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        s_edges = edges[order]
        s_face = eface[order]
        same_edge = (s_edges[1:, 0] == s_edges[:-1, 0]) & (s_edges[1:, 1] == s_edges[:-1, 1])
        adj_fa = s_face[:-1][same_edge]
        adj_fb = s_face[1:][same_edge]

        def _components_for_keys(keys_arr: np.ndarray) -> np.ndarray:
            if not len(adj_fa):
                return np.arange(n_faces, dtype=np.int64)
            keep = keys_arr[adj_fa] == keys_arr[adj_fb]
            if not keep.any():
                return np.arange(n_faces, dtype=np.int64)
            adj = sparse.coo_matrix(
                (np.ones(int(keep.sum()), dtype=np.int8), (adj_fa[keep], adj_fb[keep])),
                shape=(n_faces, n_faces),
            )
            _, comp_labels = connected_components(adj, directed=False, return_labels=True)
            return comp_labels.astype(np.int64)

        group_key = buckets.copy()
        island_labels = _components_for_keys(group_key)

        # Coalesce tiny (<32-face) normal-bucket speckle islands on curved surfaces into their
        # strongest shared-edge neighbor bucket when all faces still project positively onto that axis,
        # preventing thousands of 2-pixel confetti islands from wasting UV gutter space.
        if n_faces >= 64 and len(adj_fa) > 0:
            fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
            fn_unit = fn / np.maximum(fn_norm, 1e-12)
            axis_vecs = np.array(
                [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]],
                dtype=np.float64,
            )
            for _merge_pass in range(2):
                counts = np.bincount(island_labels)
                small_isl = counts < 32
                if not small_isl.any():
                    break
                ia = island_labels[adj_fa]
                ib = island_labels[adj_fb]
                cross_mask = ia != ib
                if not cross_mask.any():
                    break
                ca = adj_fa[cross_mask]
                cb = adj_fb[cross_mask]
                cia = ia[cross_mask]
                cib = ib[cross_mask]
                # Gather candidate (small_island -> neighbor_bucket) boundary edge counts
                src_isl = np.concatenate((cia[small_isl[cia]], cib[small_isl[cib]]))
                dst_bkt = np.concatenate((buckets[cb[small_isl[cia]]], buckets[ca[small_isl[cib]]]))
                if not len(src_isl):
                    break
                pair_key = src_isl * 6 + dst_bkt
                uniq_pairs, pair_counts = np.unique(pair_key, return_counts=True)
                p_isl = uniq_pairs // 6
                p_bkt = uniq_pairs % 6
                # Pick highest boundary-count neighbor bucket per small island
                best_order = np.lexsort((pair_counts, p_isl))
                p_isl_s = p_isl[best_order]
                p_bkt_s = p_bkt[best_order]
                last_idx = np.r_[np.flatnonzero(np.diff(p_isl_s)), len(p_isl_s) - 1]
                win_isl = p_isl_s[last_idx]
                win_bkt = p_bkt_s[last_idx]
                target_bkt_per_isl = np.full(len(counts), -1, dtype=np.int64)
                target_bkt_per_isl[win_isl] = win_bkt
                cand_bkt = target_bkt_per_isl[island_labels]
                in_cand = cand_bkt >= 0
                if not in_cand.any():
                    break
                dots = np.ones(n_faces, dtype=np.float64)
                dots[in_cand] = np.sum(fn_unit[in_cand] * axis_vecs[cand_bkt[in_cand]], axis=1)
                min_dot_per_isl = np.full(len(counts), 1.0, dtype=np.float64)
                np.minimum.at(min_dot_per_isl, island_labels[in_cand], dots[in_cand])
                valid_merge = (target_bkt_per_isl >= 0) & (min_dot_per_isl > 0.12)
                if not valid_merge.any():
                    break
                merge_face_mask = valid_merge[island_labels]
                buckets[merge_face_mask] = target_bkt_per_isl[island_labels[merge_face_mask]]
                group_key = buckets.copy()
                island_labels = _components_for_keys(group_key)

        # Peel connected multi-triangle overlapping layers (e.g. bows/hair/folds in front of body)
        # into continuous sub-charts so they keep full texel density instead of 1-face micro-patches.
        if n_faces >= 16 and len(adj_fa) > 0:
            b_axis = buckets // 2
            b_sign = np.where(buckets % 2, 1.0, -1.0)[:, None]
            fu = np.where((b_axis == 0)[:, None], tri[:, :, 1], tri[:, :, 0]) * b_sign
            fv = np.where((b_axis == 2)[:, None], tri[:, :, 1], tri[:, :, 2])
            ccw_tri = np.stack((fu, fv), axis=-1)
            e1 = ccw_tri[:, 1] - ccw_tri[:, 0]
            e2 = ccw_tri[:, 2] - ccw_tri[:, 0]
            cw = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) < 0
            ccw_tri[cw] = ccw_tri[cw, ::-1]
            uv_span = max(float(ccw_tri.max() - ccw_tri.min()), 1.0) * 4.0

            dirty_mask = np.ones(n_faces, dtype=bool)
            for _peel in range(4):
                counts = np.bincount(island_labels)
                cand_ids = np.flatnonzero(dirty_mask & (counts[island_labels] > 1))
                if len(cand_ids) == 0:
                    break
                shifted = ccw_tri[cand_ids].copy()
                shifted[:, :, 0] += island_labels[cand_ids, None].astype(np.float64) * uv_span
                sub_conf = np.zeros(len(cand_ids), dtype=bool)
                _uv_interiors_overlap(shifted, sub_conf)
                if not sub_conf.any():
                    break
                conf_mask = np.zeros(n_faces, dtype=bool)
                conf_mask[cand_ids[sub_conf]] = True
                # Only peel connected conflict layers of >= 2 adjacent faces; single isolated
                # duplicate triangles stay for `_finish_uv_atlas` patch repair.
                ce_keep = conf_mask[adj_fa] & conf_mask[adj_fb] & (island_labels[adj_fa] == island_labels[adj_fb])
                if not ce_keep.any():
                    break
                peel_faces = np.zeros(n_faces, dtype=bool)
                peel_faces[adj_fa[ce_keep]] = True
                peel_faces[adj_fb[ce_keep]] = True
                affected_islands = np.zeros(int(island_labels.max()) + 1, dtype=bool)
                affected_islands[island_labels[peel_faces]] = True
                dirty_mask = affected_islands[island_labels]
                group_key[peel_faces] += int(group_key.max()) + 1
                island_labels = _components_for_keys(group_key)
    except Exception:
        island_labels = buckets.copy()

    _, labels = np.unique(island_labels, return_inverse=True)
    labels = labels.ravel()
    keys = labels[:, None] * np.int64(len(verts)) + faces
    unique, inverse = np.unique(keys, return_inverse=True)
    chart, mapping = np.divmod(unique, len(verts))
    out_faces = inverse.reshape(-1, 3)
    chart_bucket = np.empty(int(labels.max()) + 1, dtype=np.int64)
    chart_bucket[labels] = buckets
    direction = chart_bucket[chart]
    axis = direction // 2
    pts = verts[mapping]
    u = np.where(axis == 0, pts[:, 1], pts[:, 0]) * np.where(direction % 2, 1, -1)
    v = np.where(axis == 2, pts[:, 1], pts[:, 2])
    local = np.column_stack((u, v))
    starts = np.r_[0, np.flatnonzero(np.diff(chart)) + 1]
    local -= np.minimum.reduceat(local, starts, axis=0)[chart]
    widths, heights = np.maximum(np.maximum.reduceat(local, starts, axis=0), 1e-6).T
    est_side = max(widths.max(), heights.max(), math.sqrt(float(widths @ heights)))
    margin = 2.0 / max(256, uv_resolution)
    pad = est_side * 2.5 * margin
    xs, ys, side = _shelf_pack_boxes(widths, heights, pad)
    local += np.column_stack((xs, ys))[chart]
    packed = (local * ((1 - 2 * margin) / side) + margin).astype(np.float32)
    return _finish_uv_atlas(mesh, mapping, out_faces, packed, uv_resolution, "box_island")


_XATLAS_WORKER_SCRIPT = r"""
import sys
import numpy as np
import xatlas

in_path, out_path, uv_res = sys.argv[1], sys.argv[2], int(sys.argv[3])
with np.load(in_path, allow_pickle=False) as src:
    verts = np.ascontiguousarray(src["vertices"], dtype=np.float32)
    faces = np.ascontiguousarray(src["faces"], dtype=np.uint32)

atlas = xatlas.Atlas()
atlas.add_mesh(verts, faces)

chart_opts = xatlas.ChartOptions()
chart_opts.max_cost = 16.0
chart_opts.normal_deviation_weight = 0.25
chart_opts.straightness_weight = 0.5
chart_opts.normal_seam_weight = 0.5
chart_opts.max_iterations = 1

pack_res = min(int(uv_res), 1024)
pack_opts = xatlas.PackOptions()
pack_opts.resolution = pack_res
pack_opts.max_chart_size = pack_res
pack_opts.padding = max(1, int(round(2.0 * pack_res / max(int(uv_res), 1))))
pack_opts.bilinear = True
pack_opts.blockAlign = True
pack_opts.bruteForce = False
pack_opts.rotate_charts = False
pack_opts.rotate_charts_to_axis = False
pack_opts.create_image = False

atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
if atlas.atlas_count != 1 or atlas.width <= 0 or atlas.height <= 0:
    raise RuntimeError(f"xatlas produced {atlas.atlas_count} atlases ({atlas.width}x{atlas.height})")

vmapping, indices, uv = atlas[0]
np.savez(
    out_path,
    vmapping=np.asarray(vmapping, dtype=np.int64),
    faces=np.asarray(indices, dtype=np.int64),
    uv=np.asarray(uv, dtype=np.float32),
)
"""


def _stop_subprocess(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _run_xatlas_tuned_subprocess(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    uv_resolution: int,
    work_dir: Path,
    timeout_seconds: float,
    cancel_event: threading.Event | None = None,
    on_heartbeat: Callable[[float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run memory-bounded, 4x4 block-aligned xatlas in a cancellable subprocess."""
    in_npz = work_dir / "uv_in.npz"
    out_npz = work_dir / "uv_out.npz"
    np.savez(
        in_npz,
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.uint32),
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _XATLAS_WORKER_SCRIPT, str(in_npz), str(out_npz), str(int(uv_resolution))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    started = time.monotonic()
    last_beat = started
    stdout, stderr = "", ""
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _stop_subprocess(proc)
                raise _RequestCancelledError("UV unwrapping cancelled")
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= timeout_seconds:
                _stop_subprocess(proc)
                raise TimeoutError(f"xatlas timed out after {timeout_seconds:g}s")
            try:
                stdout, stderr = proc.communicate(timeout=min(0.20, max(0.02, timeout_seconds - elapsed)))
                break
            except subprocess.TimeoutExpired:
                now2 = time.monotonic()
                if on_heartbeat is not None and (now2 - last_beat) >= 2.0:
                    on_heartbeat(now2 - started)
                    last_beat = now2
    finally:
        _stop_subprocess(proc)

    if proc.returncode != 0 or not out_npz.is_file():
        detail = (stderr or stdout or "no output").strip()[-500:]
        raise RuntimeError(f"xatlas worker failed (exit {proc.returncode}): {detail}")

    with np.load(out_npz, allow_pickle=False) as res:
        vmapping = np.asarray(res["vmapping"], dtype=np.int64)
        out_faces = np.asarray(res["faces"], dtype=np.int64)
        uv = np.asarray(res["uv"], dtype=np.float32)
    return vmapping, out_faces, uv


def prepare_mesh_uv_fast(
    source_mesh: Any,
    *,
    uv_resolution: int = 2048,
    max_uv_faces: int | None = 50_000,
    work_dir: str | Path | None = None,
    xatlas_timeout_seconds: float = 60.0,
    skip_xatlas: bool = False,
    cancel_event: threading.Event | None = None,
    emit: Callable[[str, float], None] | None = None,
) -> tuple[Any, str]:
    """Prepare a validated, zero-overlap UV atlas quickly without hanging or spiking RAM."""
    if cancel_event is not None and cancel_event.is_set():
        raise _RequestCancelledError("UV unwrapping cancelled")
    cleaned = _clean_mesh_for_uv(source_mesh)
    pkg = _pkg()
    if max_uv_faces is not None and int(max_uv_faces) >= 100 and len(cleaned.faces) > int(int(max_uv_faces) * 1.05):
        if emit is not None:
            emit(f"decimate ({len(cleaned.faces):,} -> {int(max_uv_faces):,} faces)", 0.10)
        cleaned = _clean_mesh_for_uv(pkg._decimate_mesh_to_target(cleaned, int(max_uv_faces)))
    verts = np.asarray(cleaned.vertices, dtype=np.float32)
    faces = np.asarray(cleaned.faces, dtype=np.int64)
    n_faces = len(faces)
    if emit is not None:
        emit(f"uv_unwrap ({n_faces:,} faces)", 0.12)

    # Always use xatlas in Native/auto mode so organic characters and sculptures keep large,
    # continuous UV charts instead of normal-bucket fragments; only skip xatlas when `fast` mode
    # (`skip_xatlas=True`) is explicitly requested, and give >50k-face meshes up to 90s for xatlas.
    raw_timeout = float(xatlas_timeout_seconds or 60.0)
    if n_faces > 50_000 and xatlas_timeout_seconds in (None, 60.0):
        raw_timeout = 90.0
    timeout = max(5.0, min(raw_timeout, 180.0))
    if skip_xatlas:
        if emit is not None:
            emit(f"uv_unwrap (fast box-atlas · {n_faces:,} faces)", 0.22)
        return _box_island_atlas(cleaned, int(uv_resolution))
    tmp_ctx = tempfile.TemporaryDirectory(prefix="h3-uv-", dir=str(work_dir) if work_dir else None)
    try:
        with tmp_ctx as uv_tmp:
            vmapping, out_faces, uv = pkg._run_xatlas_tuned_subprocess(
                verts,
                faces,
                uv_resolution=int(uv_resolution),
                work_dir=Path(uv_tmp),
                timeout_seconds=timeout,
                cancel_event=cancel_event,
                on_heartbeat=(
                    (lambda el: emit(f"uv_unwrap ({n_faces:,} faces · {int(el)}s)", min(0.23, 0.12 + 0.10 * (el / timeout))))
                    if emit is not None
                    else None
                ),
            )
            if (
                vmapping.ndim == 1
                and out_faces.ndim == 2
                and len(out_faces) == n_faces
                and out_faces.shape[1] == 3
                and len(vmapping) > 0
                and int(vmapping.min()) >= 0
                and int(vmapping.max()) < len(verts)
                and int(out_faces.min()) >= 0
                and int(out_faces.max()) < len(vmapping)
            ):
                if not np.isfinite(uv).all() or uv.min() < -1e-4 or uv.max() > 1.0001:
                    raise ValueError("Invalid xatlas UV coordinates")
                uv_clamped = np.clip(uv, 0.0, 1.0).astype(np.float32)
                return _finish_uv_atlas(cleaned, vmapping, out_faces, uv_clamped, int(uv_resolution), "xatlas")
    except _RequestCancelledError:
        raise
    except Exception:
        pass

    if cancel_event is not None and cancel_event.is_set():
        raise _RequestCancelledError("UV unwrapping cancelled")
    if emit is not None:
        emit(f"uv_unwrap (fast box-atlas · {n_faces:,} faces)", 0.22)
    return _box_island_atlas(cleaned, int(uv_resolution))
