"""Unified `h3-serve` package for Kandinsky3D Geometry and PBR Texture (`h3_app.serve.models.kandinsky3d`).

Submodules:
- `mesh_io`      — conditioning RGBA prep/sanitization, mesh I/O, decimation, FlexGEMM & SM120 patches
- `rasterizer`   — zero-Blender native six-view orthographic rasterizer & multi-angle turnaround renderer
- `uv_atlas`     — UV overlap validator, isolated-patch repair, box-island fallback, cancellable xatlas
- `texture_bake` — vectorized DEF six-view projection, frontier-Dijkstra, and parallel PBR UV baking
- `runners`      — `Kandinsky3DGeometryRunner` & `Kandinsky3DTextureRunner` with batched CFG & cached RoPE
"""

from __future__ import annotations

from .mesh_io import (
    DEFAULT_KANDINSKY3D_DINO_MODEL_ID,
    DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
    DEFAULT_KANDINSKY3D_RMBG_MODEL_ID,
    DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
    _DEFAULT_TURNAROUND_ANGLES,
    _RequestCancelledError,
    _SIX_VIEW_AZIMUTHS,
    _SIX_VIEW_CAMERA_RADIUS,
    _SIX_VIEW_ELEVATIONS,
    _decimate_mesh_to_target,
    _export_mesh_glb_bytes,
    _gpu_free_gib,
    _gpu_total_gib,
    _has_meaningful_alpha,
    _image_to_png_b64,
    _import_kandinsky3d_error_message,
    _load_pil_image,
    _load_trimesh_from_source,
    _mesh_metadata,
    _offload_module_for_sleep,
    _pipeline_torch_modules,
    _preserve_postprocess_faces,
    _remap_uv_mesh,
    _resolve_geo_placement,
    _resolve_tex_offload,
    _trim_host_heap,
    _wrap_uv_mesh,
    _write_bytes_atomic,
    patch_flex_gemm_triton_kernels,
    patch_kandinsky3d_batched_kandi_attention,
    prepare_conditioning_rgba,
    resolve_seed,
    sanitize_rgba_for_3d_conditioning,
)
from .rasterizer import (
    _blender_normalized_vertices_and_normals,
    _extract_mesh_albedo_and_uv,
    _ortho_world_to_camera,
    _rasterize_ortho_zbuffer,
    render_mesh_http,
    render_mesh_views,
    render_six_view_native,
)
from .runners import (
    Kandinsky3DGeometryRunner,
    Kandinsky3DTextureRunner,
    _cancel_between_forwards,
)
from .texture_bake import (
    _cancellable_bake,
    _check_texture_cancel,
    _dijkstra_frontier_csr,
    _extend_uv_edges,
    _graph_fast,
    _recover_seams_fast,
    _uv_islands_fast,
    blender_normalized_geometry_fast,
    build_f2_context_fast,
    conflict_ownership_fast,
    inverse_projection_fast,
    rasterize_uv_surface_fast,
    run_def_fast,
)
from .uv_atlas import (
    _XATLAS_WORKER_SCRIPT,
    _box_island_atlas,
    _clean_mesh_for_uv,
    _finish_uv_atlas,
    _run_xatlas_tuned_subprocess,
    _shelf_pack_boxes,
    _stop_subprocess,
    _uv_interiors_overlap,
    _validate_uv_fast,
    build_box_island_uv_atlas,
    prepare_mesh_uv_fast,
)

__all__ = [
    "DEFAULT_KANDINSKY3D_DINO_MODEL_ID",
    "DEFAULT_KANDINSKY3D_GEO_MODEL_ID",
    "DEFAULT_KANDINSKY3D_RMBG_MODEL_ID",
    "DEFAULT_KANDINSKY3D_TEX_MODEL_ID",
    "Kandinsky3DGeometryRunner",
    "Kandinsky3DTextureRunner",
    "blender_normalized_geometry_fast",
    "build_box_island_uv_atlas",
    "build_f2_context_fast",
    "conflict_ownership_fast",
    "inverse_projection_fast",
    "patch_flex_gemm_triton_kernels",
    "patch_kandinsky3d_batched_kandi_attention",
    "prepare_conditioning_rgba",
    "prepare_mesh_uv_fast",
    "rasterize_uv_surface_fast",
    "render_mesh_http",
    "render_mesh_views",
    "render_six_view_native",
    "resolve_seed",
    "run_def_fast",
    "sanitize_rgba_for_3d_conditioning",
]
