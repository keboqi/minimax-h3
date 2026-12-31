"""The Media page and its JSON API, outside Gradio, as the Song and Image pages are.

Everything the Gradio Media library did, against the same services: browse by type with search,
favorites, engine and sort; preview the selected item with its Soundstage timeline, dub player or
illustrated video; tags, favorites and lineage; the settings snapshot; compare two images or two
videos; Set as an image input; enhance a copy on the GPU; import a file or download a link with
saved cookies; scan historical media; and delete with a confirmation that names what goes. The
Gradio view stays built but unseen for the published API and the modules that still read it.
"""

from __future__ import annotations

from collections import OrderedDict

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import tempfile
from threading import Event, RLock
from typing import Any, Callable
from urllib.parse import quote
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

import h3_models as models
from h3_app import catalog, media_review
from h3_app.llm import decisions
from h3_app.catalog import (
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    KANDINSKY3D_3D,
    LAYER_DECOMPOSITION,
    MEDIA_IMAGE_EXTENSIONS,
    MODEL_3D_EXTENSIONS,
    UNLIMITED_SVG,
    VIDEO_EXTENSIONS,
)
from h3_app.errors import H3Error
from h3_app.http_cache import file_version
from h3_app.jobs import JOBS, JobCancelled
from h3_app.layered_images import (
    layer_project_path, project_lock, read_layer_png, read_layer_project, save_layer_project,
)
from h3_app.provenance import read_snapshot
from h3_app.unlimited_svg import validate_unlimited_svg_temperature
from h3_app.workflows.ming_layers import (
    DEFAULT_LAYERS, MAX_LAYERS, MIN_LAYERS, layer_prompt,
)

from ..job_admission import execute_accepted
from ..library_tools import lineage_steps
from ..media_actions import DeletionIntent, capture_deletion_intent, deletion_intent_unchanged
from ..page_fields import plain
from ..page_routes import install_static_page, interrupt_active_run, owner_of, session_of as build_session
from ..page_runs import Run, Runs, guarded

from .metadata import structured_metadata

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    "app.js": "application/javascript",
    "app.css": "text/css",
    "compare.js": "application/javascript",
    "layers.js": "application/javascript",
    "remote.js": "application/javascript",
}
ROUTE = "/media"
API = f"{ROUTE}/api"
ALL_KIND = "All"
KINDS = ("Video", "Image", "Audio")
VIEW_KINDS = (ALL_KIND, *KINDS)
PAGE_SIZE = 48
IMPORT_LIMIT = 100  # Files in one Add media batch.
SORTS = (("Newest first", "newest"), ("Oldest first", "oldest"), ("Name", "name"))
EXTENSIONS = {"Video": VIDEO_EXTENSIONS, "Image": MEDIA_IMAGE_EXTENSIONS, "Audio": AUDIO_EXTENSIONS}
NOUNS = {"All": "media item", "Video": "video", "Image": "image", "Audio": "audio"}
SCAN, DOWNLOAD, ENHANCE, TRANSFER = "scan", "download", "enhance", "transfer"
BUSY = {SCAN: "A historical scan is already running.", DOWNLOAD: "A download is already running.",
        ENHANCE: "An enhancement is already running.", TRANSFER: "A remote media transfer is already running."}


def infer_mode(path: str | Path) -> str | None:
    suffix = Path(str(path or "")).suffix.lower()
    return next((kind for kind, exts in EXTENSIONS.items() if suffix in exts), None)
# The enhance methods each type offers, as the Gradio view switched them.
IMAGE_METHODS = (
    catalog.SEEDVR2_UPSCALE,
    *catalog.RELAYVSR_OPTIONS,
    *catalog.KANDINSKY_IMAGESR_OPTIONS,
    catalog.LTX25_CQ_IMAGE_ENHANCER,
    LAYER_DECOMPOSITION,
    UNLIMITED_SVG,
    KANDINSKY3D_3D,
)
LTX_OPTIONS = {catalog.LTX25_UPSCALE, catalog.LTX25_TILED_UPSCALE} | set(catalog.LTX25_SAME_RESOLUTION_OPTIONS)
METHOD_HELP = ("H3 refinement uses the current Minimax H3 settings, including text encoder, prompt and seed. "
               "Target resolution is set here.")
SEEDVR2_HELP = ("Downloaded on first use. 7B INT8 is the default quality/VRAM balance; FP16 favors fidelity, 7B Sharp "
                "favors stronger detail, and MXFP8/NVFP4 are experimental speed options.")
KANDINSKY_IMAGESR_HELP = ("Downloaded on first use. 4B INT8 ConvRot balances fidelity and VRAM; W4A8 lowers VRAM "
                          "further, and Flash 2B uses fast 31×31 local neighborhood attention.")


def method_fields(value: str) -> dict[str, Any]:
    """Which enhance settings a method uses, and the scene prompt's hint, as the Gradio view showed them."""
    ai = (
        value in catalog.AI_POSTPROCESS_OPTIONS
        or value == catalog.LTX25_CQ_IMAGE_ENHANCER
        or value in catalog.KANDINSKY_IMAGESR_OPTIONS
    )
    grouped = ai and value != catalog.H3_REFINEMENT
    prompt = (value in LTX_OPTIONS | set(catalog.H3_REGENERATE_MODELS)
              and value not in {catalog.LTX25_CQ_ENHANCER, catalog.LTX25_SDR_TO_HDR})
    hint = (
        "Uses the current Minimax H3 native upscale settings: method, upscaler precision, refinement steps and "
        "LoRA. Preserves source timing and audio." if value == catalog.H3_REFINEMENT else
        "Experimental H3 refiner + LightX2V, three Euler steps. Describe the source scene. Preserves frames, fps "
        "and audio; best tested on short 24 fps drafts. Uses the default H3 model profile."
        if value in catalog.H3_REGENERATE_MODELS else
        "Describe texture, lighting and sharpness only; named subjects can repeat across tiles. Uses spatial "
        "tiles and temporal streaming." if value == catalog.LTX25_TILED_UPSCALE else
        "Describe the source scene; focus restoration instructions are added automatically. Preserves source "
        "resolution. Uses the finishing model selected here." if value == catalog.LTX25_DEBLUR else
        "Describe the source scene; compression artifact removal instructions are added automatically. "
        "Preserves source resolution. Uses the finishing model selected here."
        if value in catalog.LTX25_RESTORATION_OPTIONS else
        "Optional but recommended. Uses the finishing model selected here."
    )
    fixed_scale = (
        value in catalog.RELAYVSR_OPTIONS
        or value in catalog.RECAVSR_OPTIONS
        or value in catalog.KANDINSKY_VSR_OPTIONS
        or value in catalog.KANDINSKY_IMAGESR_OPTIONS
    )
    return {
        "seed": grouped or value in (LAYER_DECOMPOSITION, UNLIMITED_SVG, KANDINSKY3D_3D),
        "layers": value == LAYER_DECOMPOSITION,
        "svg": value == UNLIMITED_SVG,
        "kandinsky3d": value == KANDINSKY3D_3D,
        "seedvr2": grouped and value == catalog.SEEDVR2_UPSCALE,
        "ltx_model": grouped and value in LTX_OPTIONS,
        "kandinsky_model": value in catalog.KANDINSKY_IMAGESR_OPTIONS,
        "creativity": value in catalog.KANDINSKY_IMAGESR_OPTIONS,
        "temperature": value == UNLIMITED_SVG,
        "prompt": grouped and prompt,
        "prompt_hint": hint,
        "resolution": ai and value not in catalog.LTX25_SAME_RESOLUTION_OPTIONS and not fixed_scale,
    }


def choice(value, choices, label: str, default):
    """A dropdown's value as its Gradio control allowed it: one of ``choices``, or the default when unset."""
    if value in (None, ""):
        return default
    if value not in choices:
        raise H3Error(f"Choose a {label} from the list.")
    return value


def result_css() -> str:
    """The Gradio app's rules for the dub player, illustrated video and Soundstage view, for this page."""
    from ..styles import H3_WORKSPACE_CSS as WORKSPACE
    from ..player_fullscreen import PLAYER_FULLSCREEN_CSS

    start = WORKSPACE.find("/* The dub result player")
    end = WORKSPACE.find("/* Narrower windows", start)
    if start < 0 or end < 0:
        return ""
    block = WORKSPACE[start:end].rstrip()
    if block.endswith("}") and block.count("{") < block.count("}"):
        block = block[:-1]
    return block.replace(".dark .h3-workspace ", ':root[data-theme="dark"] ').replace(".h3-workspace ", "") + PLAYER_FULLSCREEN_CSS


@dataclass(frozen=True)
class MediaPageServices:
    """What the page needs from the application.

    ``controller`` is the Media controller the Gradio library used; ``index`` its asset index.
    """

    controller: Any
    index: Callable[[], Any]
    # Download from a URL with saved cookies (the Dubbing handlers), or None.
    downloads: Any = None
    # Set as: ``names`` and ``queue(owner, name, path)``, or None.
    set_as: Callable[[], Any] = lambda: None
    # GPU enhancement; off on GPU-free deployments.
    enhance: bool = False
    # The MiniMax H3 page's values by name, for H3 refinement.
    h3_values: Callable[[str], dict[str, Any]] | None = None
    interrupt: Callable[..., str] | None = None
    seedvr2_default: str | None = None


@dataclass
class MediaRun(Run):
    """A scan, download, transfer or enhancement, and what it left for the page."""

    result: str | None = None
    mode: str | None = None
    batch_paths: tuple[str, ...] = ()
    preview_path: str | None = None
    preview_rev: int = 0
    progress: float | None = None
    direction: str | None = None
    items: list[dict[str, Any]] | None = None
    summary: dict[str, Any] | None = None
    cancel: Any = field(default=None, repr=False, compare=False)
    stop_requested: Event = field(default_factory=Event, repr=False, compare=False)

    def public(self, scene_id=None) -> dict[str, Any]:
        preview_url = (
            f"{API}/enhance/preview?run={self.id}&v={self.preview_rev}"
            if self.finished_at is None and self.preview_path and Path(self.preview_path).is_file()
            else None
        )
        payload = {
            **super().public(scene_id),
            "result": self.result,
            "mode": self.mode,
            "batch": bool(self.batch_paths),
            "stopping": self.stop_requested.is_set(),
            **({"preview_url": preview_url} if preview_url else {}),
        }
        if self.progress is not None:
            payload["progress"] = self.progress
        if self.direction is not None:
            payload["direction"] = self.direction
        if self.items is not None:
            payload["items"] = self.items
        if self.summary is not None:
            payload["summary"] = self.summary
        return payload


def media_url(path, mode: str, *, download: bool = False) -> str:
    ver = file_version(path)
    return (
        f"{API}/file?mode={mode}&path={quote(str(path), safe='')}"
        + (f"&v={ver}" if ver else "")
        + ("&download=1" if download else "")
    )


class MediaPageState:
    """The page's server side: listing, selection, annotations and deletion intents per owner."""

    @classmethod
    def from_bootstrap(
        cls,
        services,
        *,
        index: Callable[[], Any],
        set_as: Callable[[], Any],
        h3_saved: Any,
        seedvr2_default: str | None,
    ) -> MediaPageState:
        from types import SimpleNamespace

        return cls(
            MediaPageServices(
                controller=SimpleNamespace(
                    **{
                        name: getattr(services, name)
                        for name in (
                            "gallery_media_download_path",
                            "refresh_media_page",
                            "list_media_paths",
                            "import_gallery_media",
                            "delete_selected_gallery_media",
                            "empty_generated_media_gallery",
                        )
                    }
                ),
                index=index,
                downloads=services.dubbing_actions,
                set_as=set_as,
                enhance=True,
                h3_values=lambda owner: h3_saved.request_values(h3_saved.load(owner)),
                interrupt=services.interrupt,
                seedvr2_default=seedvr2_default,
            )
        )

    SEMANTIC_POOL_SIZE = 80
    SEMANTIC_LEXICAL_PREFETCH = 50
    SEMANTIC_CACHE_MAX = 64

    def __init__(self, services: MediaPageServices):
        self.services = services
        self.lock = RLock()
        self.intents: dict[str, DeletionIntent] = {}
        self._semantic_cache: OrderedDict[tuple[str, str, bool, int, str], list[tuple[str, float]]] = OrderedDict()

    @property
    def controller(self):
        return self.services.controller

    # Paths --------------------------------------------------------------------
    def view_mode_of(self, mode) -> str:
        if mode not in VIEW_KINDS:
            raise H3Error("Choose All, Video, Image or Audio.")
        return mode

    def mode_of(self, mode) -> str:
        if mode not in KINDS:
            raise H3Error("Choose Video, Image or Audio.")
        return mode

    def resolve_mode(self, mode: str, path: str | Path = "") -> str:
        if mode == ALL_KIND:
            inferred = infer_mode(path)
            if inferred is not None:
                return inferred
            raise H3Error("Could not determine the media type for this file.")
        return self.mode_of(mode)

    def managed(self, path: str, mode: str) -> Path:
        """The library file ``path``, or why it isn't one."""
        mode = self.resolve_mode(mode, path)
        if not path:
            raise H3Error(f"Select {'an' if mode != 'Video' else 'a'} {NOUNS[mode]} in the library first.")
        try:
            # The same check the download links make: only managed library files pass.
            self.controller.gallery_media_download_path(path, mode)
        except (H3Error, OSError, ValueError) as exc:
            raise H3Error("This item is unavailable in the current library. Refresh and choose another.") from exc
        found = Path(path)
        if not found.is_file():
            raise H3Error("This item is unavailable in the current library. Refresh and choose another.")
        return found

    def asset_row(self, path: Path) -> dict[str, Any] | None:
        with JOBS.store.connect() as db:
            row = db.execute(
                "SELECT a.*, COALESCE(n.tags, '[]') AS tags, COALESCE(n.favorite,0) AS favorite "
                "FROM assets a LEFT JOIN annotations n ON n.asset_id=a.id WHERE a.path=?",
                (str(path.resolve()),),
            ).fetchone()
        return dict(row) if row else None

    # Listing --------------------------------------------------------------------
    def summary(self, mode: str, engine: str) -> dict[str, Any]:
        counts, engines = self.services.index().summary()
        if mode == ALL_KIND:
            choices = sorted({eng for kind in KINDS for eng in engines.get(kind, [])})
        else:
            choices = list(engines.get(mode, []))
        return {"counts": {kind: counts.get(kind, 0) for kind in KINDS}, "engines": choices,
                "engine": engine if engine in choices else ""}

    def _inventory_for(self, index, mode: str, query: str, favorite: bool, *, limit: int, engine: str, sort: str):
        if mode != ALL_KIND:
            return index.inventory(mode, query, favorite, limit=limit, engine=engine, sort=sort)
        try:
            return index.inventory(ALL_KIND, query, favorite, limit=limit, engine=engine, sort=sort)
        except (KeyError, ValueError, OSError):
            # Fallback for lightweight test/fake indexes that only support concrete kinds.
            from types import SimpleNamespace

            all_entries: list[tuple[Path, dict[str, Any]]] = []
            total = 0
            for kind in KINDS:
                inv = index.inventory(kind, query, favorite, limit=limit, engine=engine, sort=sort)
                total += int(getattr(inv, "total", len(getattr(inv, "paths", ()))))
                rec_by_path = {
                    str(Path(rec["path"])): {**rec, "kind": rec.get("kind") or kind}
                    for rec in (getattr(inv, "records", ()) or ())
                    if isinstance(rec, dict) and rec.get("path")
                }
                for p in getattr(inv, "paths", ()) or ():
                    resolved = Path(p)
                    rec = rec_by_path.get(str(resolved)) or {"path": str(resolved), "kind": kind}
                    all_entries.append((resolved, rec))

            def _sort_key(entry: tuple[Path, dict[str, Any]]):
                p, rec = entry
                if sort == "name":
                    return (p.name.casefold(),)
                try:
                    mtime = p.stat().st_mtime_ns
                except OSError:
                    mtime = 0
                return (mtime if sort == "oldest" else -mtime, p.name.casefold())

            all_entries.sort(key=_sort_key)
            sliced = all_entries[:limit]
            return SimpleNamespace(
                paths=tuple(p for p, _ in sliced),
                records=tuple(r for _, r in sliced),
                total=total,
                kind=ALL_KIND,
            )

    def _refresh_page(self, mode: str, limit: int, matching):
        if mode != ALL_KIND:
            return self.controller.refresh_media_page(mode, limit, paths=matching)
        try:
            return self.controller.refresh_media_page(ALL_KIND, limit, paths=matching)
        except (KeyError, ValueError):
            from types import SimpleNamespace

            by_kind: dict[str, list[Path]] = {kind: [] for kind in KINDS}
            rec_by_path = {
                str(Path(rec["path"])): rec
                for rec in (getattr(matching, "records", ()) or ())
                if isinstance(rec, dict) and rec.get("path")
            }
            ordered_paths = [Path(p) for p in (getattr(matching, "paths", ()) or ())[:limit]]
            for p in ordered_paths:
                rec = rec_by_path.get(str(p)) or {}
                kind = rec.get("kind") or infer_mode(p) or "Video"
                if kind in by_kind:
                    by_kind[kind].append(p)
            rendered: dict[str, tuple[str, str]] = {}
            for kind, kpaths in by_kind.items():
                if not kpaths:
                    continue
                krec = tuple(rec_by_path[str(p)] for p in kpaths if str(p) in rec_by_path)
                sub = SimpleNamespace(paths=tuple(kpaths), records=krec, total=len(kpaths), kind=kind)
                sub_page = self.controller.refresh_media_page(kind, len(kpaths), paths=sub)
                for sp, item_pair in zip(sub_page.paths, sub_page.items):
                    rendered[str(Path(sp))] = item_pair
            items, paths = [], []
            for p in ordered_paths:
                pair = rendered.get(str(p))
                if pair is not None:
                    items.append(pair)
                    paths.append(str(p))
            total = int(getattr(matching, "total", len(paths)))
            return SimpleNamespace(
                items=tuple(items),
                paths=tuple(paths),
                total=total,
                next_cursor=limit if total > limit else None,
                status=f"{len(paths)} shown",
            )

    def items(self, mode: str, query: str, favorite: bool, engine: str, sort: str, limit: int,
              *, semantic: bool = False) -> dict[str, Any]:
        mode = self.view_mode_of(mode)
        index = self.services.index()
        summary = self.summary(mode, engine)
        limit = max(1, min(int(limit), 2000))
        sort = sort if sort in {value for _label, value in SORTS} else "newest"
        cleaned_query = " ".join(str(query or "").split())
        use_semantic = bool(semantic and cleaned_query and decisions.key_or_none("") is not None)
        version = int(index.versions.get(mode, 0)) if mode != ALL_KIND else max(
            (int(index.versions.get(k, 0)) for k in VIEW_KINDS), default=0
        )
        if use_semantic:
            pool_cap = max(limit, self.SEMANTIC_POOL_SIZE)
            seen_paths: dict[str, Path] = {}
            merged_records: dict[str, dict[str, Any]] = {}

            def _absorb(inv_res) -> None:
                for p in getattr(inv_res, "paths", ()) or ():
                    key_p = str(Path(p))
                    if key_p not in seen_paths and len(seen_paths) < pool_cap:
                        seen_paths[key_p] = Path(p)
                for rec in getattr(inv_res, "records", ()) or ():
                    if isinstance(rec, dict) and rec.get("path"):
                        merged_records.setdefault(str(Path(rec["path"])), rec)

            # Stage 1: pull exact/partial lexical & tag matches from across the entire library (regardless of age).
            _absorb(self._inventory_for(
                index, mode, cleaned_query, bool(favorite),
                limit=self.SEMANTIC_LEXICAL_PREFETCH, engine=summary["engine"], sort=sort,
            ))
            tokens = [tok for tok in cleaned_query.split() if len(tok) >= 3][:3]
            if len(tokens) > 1 and len(seen_paths) < self.SEMANTIC_LEXICAL_PREFETCH:
                for tok in tokens:
                    _absorb(self._inventory_for(
                        index, mode, tok, bool(favorite),
                        limit=max(16, self.SEMANTIC_LEXICAL_PREFETCH // len(tokens)),
                        engine=summary["engine"], sort=sort,
                    ))
            # Stage 2: backfill with recent/sorted catalog assets so pure conceptual matches without keyword overlap are evaluated.
            recent_inv = self._inventory_for(
                index, mode, "", bool(favorite),
                limit=pool_cap, engine=summary["engine"], sort=sort,
            )
            _absorb(recent_inv)
            from types import SimpleNamespace

            pooled_paths = tuple(seen_paths.values())
            pooled_records = tuple(merged_records[k] for k in seen_paths if k in merged_records)
            total_assets = max(len(pooled_paths), int(getattr(recent_inv, "total", len(pooled_paths))))
            matching = SimpleNamespace(paths=pooled_paths, records=pooled_records, total=total_assets, kind=mode)
            page = self._refresh_page(mode, max(limit, len(pooled_paths)), matching)
        else:
            matching = self._inventory_for(index, mode, query or "", bool(favorite), limit=limit, engine=summary["engine"], sort=sort)
            page = self._refresh_page(mode, limit, matching)
        rows = {str(Path(row["path"])): row for row in getattr(matching, "records", ())}
        protected_paths: set[str] = set()
        try:
            with JOBS.lock:
                active_jobs = tuple(JOBS.active.values())
            if active_jobs:
                def _collect_strings(val):
                    if isinstance(val, dict):
                        for v in val.values():
                            _collect_strings(v)
                    elif isinstance(val, list):
                        for v in val:
                            _collect_strings(v)
                    elif isinstance(val, str) and val:
                        protected_paths.add(val)

                for job in active_jobs:
                    if getattr(job, "snapshot_json", None):
                        _collect_strings(job.values())
        except Exception:
            protected_paths = set()
        items = []
        for path, (thumb, caption) in zip(page.paths, page.items):
            resolved = Path(path)
            row = rows.get(str(resolved)) or {}
            item_mode = str(row.get("kind") or infer_mode(resolved) or (mode if mode in KINDS else "Video"))
            raw_meta = row.get("metadata")
            if isinstance(raw_meta, str):
                try:
                    meta = json.loads(raw_meta)
                except ValueError:
                    meta = {}
            elif isinstance(raw_meta, dict):
                meta = raw_meta
            else:
                meta = {}
            media_meta = meta.get("_media") if isinstance(meta.get("_media"), dict) else {}
            raw_tags = row.get("tags")
            try:
                parsed_tags = json.loads(raw_tags) if isinstance(raw_tags, str) else list(raw_tags or ())
            except ValueError:
                parsed_tags = []
            is_layered = False
            if item_mode == "Image":
                try:
                    proj = layer_project_path(resolved.resolve())
                    is_layered = proj.is_file() and not proj.is_symlink()
                except OSError:
                    is_layered = False
            rev = media_review.public(resolved)
            rev_score = (
                (rev.get("score") if rev.get("score") is not None else rev.get("fit"))
                if rev and rev.get("status") == media_review.DONE
                else None
            )
            settings_meta = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
            res_val = (
                meta.get("resolution")
                or settings_meta.get("resolution")
                or meta.get("upscale_resolution")
                or settings_meta.get("upscale_resolution")
            )
            if not res_val:
                w = meta.get("width") or settings_meta.get("width")
                h = meta.get("height") or settings_meta.get("height")
                if w and h:
                    res_val = f"{w}×{h}"
            fps_val = meta.get("fps") or settings_meta.get("fps") or settings_meta.get("frame_rate")
            dur_val = meta.get("duration") or settings_meta.get("duration") or settings_meta.get("seconds")
            spec_parts = []
            if res_val:
                spec_parts.append(str(res_val))
            if fps_val:
                spec_parts.append(f"{fps_val}fps")
            if dur_val is not None and dur_val != "":
                spec_parts.append(f"{dur_val}s" if isinstance(dur_val, (int, float)) else str(dur_val))
            seed_val = meta.get("seed") if meta.get("seed") not in (None, "") else settings_meta.get("seed")
            size_bytes = media_meta.get("size")
            if protected_paths:
                try:
                    is_protected = str(path) in protected_paths or str(resolved.resolve()) in protected_paths
                except OSError:
                    is_protected = str(path) in protected_paths
            else:
                is_protected = False
            items.append({
                "path": str(path), "mode": item_mode, "name": resolved.name, "caption": caption,
                "favorite": bool(row.get("favorite")),
                "asset_id": row.get("id"),
                "engine": str(media_meta.get("family") or meta.get("family") or ""),
                "tags": [str(tag).strip() for tag in parsed_tags if str(tag).strip()],
                "layered": is_layered,
                "svg": item_mode == "Image" and resolved.suffix.lower() == ".svg",
                "model3d": item_mode == "Image" and resolved.suffix.lower() in MODEL_3D_EXTENSIONS,
                "specs": " · ".join(spec_parts),
                "seed": "" if seed_val in (None, "") else str(seed_val),
                "size_bytes": int(size_bytes) if isinstance(size_bytes, (int, float)) else None,
                "protected": is_protected,
                "thumb": f"/media-previews/{Path(thumb).name}?v={file_version(thumb) or version}",
                "review": rev,
                "review_score": rev_score,
            })
        reranked = False
        has_more_pooled = False
        if use_semantic and len(items) > 1:
            cache_key = (mode, str(summary["engine"] or ""), bool(favorite), version, cleaned_query.lower())
            scored: list[tuple[str, float]] | None = None
            with self.lock:
                cached_scores = self._semantic_cache.get(cache_key)
                if cached_scores is not None:
                    self._semantic_cache.move_to_end(cache_key)
                    scored = list(cached_scores)
            if scored is None:
                candidates = [
                    (
                        it["path"],
                        f"{it['name']} {it['engine']} {it['caption']} {' '.join(it['tags'])}".strip(),
                    )
                    for it in items[:self.SEMANTIC_POOL_SIZE]
                ]
                try:
                    scored = media_review.rerank_media_by_query(
                        candidates,
                        cleaned_query,
                        limit=min(len(candidates), self.SEMANTIC_POOL_SIZE),
                    )
                except Exception:
                    scored = []
                if scored:
                    with self.lock:
                        self._semantic_cache.pop(cache_key, None)
                        while len(self._semantic_cache) >= self.SEMANTIC_CACHE_MAX:
                            self._semantic_cache.popitem(last=False)
                        self._semantic_cache[cache_key] = list(scored)
            if scored:
                by_path = {it["path"]: it for it in items}
                ordered = []
                for aid, sc in scored:
                    entry = by_path.pop(aid, None)
                    if entry is not None:
                        entry["semantic_score"] = round(float(sc), 3)
                        ordered.append(entry)
                for it in items:
                    if it["path"] in by_path:
                        ordered.append(it)
                has_more_pooled = len(ordered) > limit
                items = ordered[:limit]
                reranked = True
            elif len(items) > limit:
                has_more_pooled = True
                items = items[:limit]
        status = f"{page.total} matching assets · {page.status}" + (
            " · Use Scan historical media to add older or externally created outputs." if page.total == 0 else "")
        return {"items": items, "total": page.total, "more": bool(page.next_cursor is not None or has_more_pooled),
                "status": status, "semantic": reranked, **summary}

    # The selected item -----------------------------------------------------------
    def describe(self, mode: str, path: str) -> dict[str, Any]:
        mode = self.resolve_mode(mode, path)
        file = self.managed(path, mode)
        row = self.asset_row(file)
        # Match the grid's catalog path even for job results using a Windows short path.
        if row is not None:
            file = Path(row["path"])
        snapshot = read_snapshot(file)
        found: dict[str, Any] = {
            "path": str(file), "name": file.name, "mode": mode,
            "url": media_url(file, mode), "download": media_url(file, mode, download=True),
            "settings": json.dumps(snapshot, indent=2, ensure_ascii=False) if snapshot
            else "Settings unavailable for this output.",
            "asset_id": None, "tags": "", "favorite": False, "lineage": [], "identity": None,
        }
        sources = []
        copies = []
        metadata: dict[str, Any] = {}
        if row is not None:
            metadata = json.loads(row["metadata"])
            sources, copies = JOBS.store.asset_lineage(row["id"])
            known_targets: dict[str, tuple[str, str]] = {}
            for candidate_path, _ in [*sources, *copies]:
                candidate = Path(candidate_path)
                cand_mode = next((k for k, exts in EXTENSIONS.items() if candidate.suffix.lower() in exts), None)
                if cand_mode is None:
                    continue
                try:
                    valid = self.managed(str(candidate), cand_mode)
                    known_targets[valid.name] = (str(valid), cand_mode)
                except H3Error:
                    continue
            lineage_items = []
            for name, note, current in lineage_steps(row["path"], metadata, sources, copies):
                step_entry: dict[str, Any] = {"name": name, "note": note, "current": current}
                if not current and name in known_targets:
                    step_entry["target_path"], step_entry["target_mode"] = known_targets[name]
                lineage_items.append(step_entry)
            found.update(
                asset_id=row["id"], tags=", ".join(json.loads(row["tags"])), favorite=bool(row["favorite"]),
                lineage=lineage_items,
                identity=json.dumps({"asset_id": row["id"], "filename": file.name,
                                     "settings_and_lineage": {key: value for key, value in metadata.items()
                                                              if key != "_media"}},
                                    indent=2, ensure_ascii=False),
            )
        found["views"] = self.views(file, mode, snapshot)
        if mode == "Image" and file.suffix.lower() == ".svg":
            found["svg"] = True
        if mode == "Image" and file.suffix.lower() in MODEL_3D_EXTENSIONS:
            found["model3d"] = True
        project = layer_project_path(file.resolve())
        is_layered = mode == "Image" and project.is_file() and not project.is_symlink()
        if is_layered:
            found["layered"] = True
            proj_ver = file_version(project)
            found["url"] = (
                f"{API}/layers/png?path={quote(str(file), safe='')}"
                + (f"&v={proj_ver}" if proj_ver else "")
            )
            found["download"] = f"{found['url']}&download=1"
            for source, _ in sources:
                try:
                    original = self.managed(source, "Image")
                except H3Error:
                    continue
                if original.resolve() != file.resolve():
                    found["layer_source"] = {"name": original.name, "url": media_url(original, "Image")}
                    break
        prompt, parameters, item_summary = structured_metadata(
            file, mode, snapshot, metadata, layered=is_layered
        )
        found["prompt"] = prompt
        found["parameters"] = parameters
        found["summary"] = item_summary
        found["review"] = media_review.public(file)
        found["llm_review"] = media_review.public_llm(file)
        return found

    def refresh_image_preview(self, image: Path) -> None:
        """Invalidate the cached JPEG thumbnail and re-index updated image pixels."""
        from h3_app import gallery_store
        from h3_app.media_catalog import get_media_catalog

        resolved = image.resolve()
        media_catalog = getattr(self.services.index(), "catalog", None) or get_media_catalog()
        runtime = None
        if media_catalog is not None:
            runtime = media_catalog.runtime()
        else:
            for provider in (
                getattr(self.controller, "_runtime", None),
                getattr(getattr(self.controller, "services", None), "_runtime_config", None),
            ):
                if callable(provider):
                    runtime = provider()
                    break
        if runtime is not None:
            gallery_store.gallery_image_thumbnail_path(resolved, runtime=runtime).unlink(missing_ok=True)
            gallery_store.gallery_placeholder_path(resolved, kind="Image", runtime=runtime).unlink(missing_ok=True)
        if media_catalog is not None:
            metadata = dict(read_snapshot(resolved) or {})
            row = self.asset_row(resolved)
            if row is not None:
                try:
                    existing = json.loads(row["metadata"])
                except (TypeError, ValueError):
                    existing = {}
                if isinstance(existing, dict):
                    for key, value in existing.items():
                        if key != "_media" and key not in metadata:
                            metadata[key] = value
            media_catalog.register(resolved, metadata)

    def views(self, item: Path, mode: str, snapshot: dict | None) -> dict[str, Any]:
        """The Soundstage view, dub player and illustrated video for the selected item, as Media showed them.

        The same views as ``result_view_values``, with their media served by this page for this item only.
        """
        from h3_app.soundstage.results import SOUNDSTAGE_FAMILY
        from h3_app.dubbing.results import DUB_FAMILY, TRACKS, load_player
        from h3_ui.soundstage.stage_video import ILLUSTRATED_FAMILY, latest_export, stage_video_html
        from h3_ui.dubbing.player import player_html
        from ..result_views import soundstage_html

        found = {"soundstage": "", "dub": "", "stage": "", "switch": False}
        family = (snapshot or {}).get("family")
        item_query = f"mode={mode}&path={quote(str(item), safe='')}"

        def stage_url(stage_path) -> str:
            # The item names its illustrated video, so one address serves it.
            ver = file_version(stage_path) if stage_path else ""
            return f"{API}/stage?{item_query}" + (f"&v={ver}" if ver else "")

        try:
            if family == SOUNDSTAGE_FAMILY:
                latest = latest_export(item)
                found.update(soundstage=soundstage_html(item, snapshot.get("settings") or {}),
                             stage=stage_video_html(latest, url=stage_url) if latest else "",
                             switch=latest is not None)
            elif family == ILLUSTRATED_FAMILY:
                mix = item.with_name(Path(str((snapshot.get("settings") or {}).get("source") or "")).name)
                found.update(soundstage=soundstage_html(mix) if mix.name and mix.is_file() else "",
                             stage=stage_video_html(item, url=stage_url))
            elif family == DUB_FAMILY and (player := load_player(item)) is not None:
                urls = {}
                for track in TRACKS:
                    track_path = getattr(player, track, None)
                    if track_path:
                        ver = file_version(track_path)
                        urls[track_path] = f"{API}/track?{item_query}&name={track}" + (f"&v={ver}" if ver else "")
                found["dub"] = player_html(player, key=f"media-{player.original.parent.name}", url=urls.__getitem__)
        except (OSError, TypeError, ValueError, KeyError):
            return {"soundstage": "", "dub": "", "stage": "", "switch": False}
        return found

    def track(self, mode: str, path: str, name: str) -> Path:
        from h3_app.dubbing.results import TRACKS, load_player

        file = self.managed(path, mode)
        player = load_player(file)
        location = getattr(player, name, None) if player is not None and name in TRACKS else None
        if not location or not Path(location).is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return Path(location)

    def stage(self, mode: str, path: str) -> Path:
        from h3_ui.soundstage.stage_video import latest_export

        file = self.managed(path, mode)
        found = latest_export(file) if mode == "Audio" else file if mode == "Video" else None
        if not found or not Path(found).is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return Path(found)

    # Annotations ------------------------------------------------------------------
    def annotate(self, mode: str, path: str, tags: str | None, favorite: bool | None) -> dict[str, Any]:
        file = self.managed(path, mode)
        row = self.asset_row(file)
        if row is None:
            raise H3Error("This item isn't in the library index yet. Use Scan historical media first.")
        current_tags = json.loads(row["tags"])
        JOBS.store.annotate(
            row["id"],
            tags=str(tags).split(",") if tags is not None else current_tags,
            favorite=bool(row["favorite"]) if favorite is None else bool(favorite),
        )
        return self.describe(mode, path)

    def annotate_batch(
        self,
        entries: list[tuple[str, str]],
        *,
        add_tags: list[str] = (),
        remove_tags: list[str] = (),
        set_tags: list[str] | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any]:
        if not entries:
            raise H3Error("Select at least one media item first.")
        if len(entries) > IMPORT_LIMIT:
            raise H3Error(f"Batch annotate supports up to {IMPORT_LIMIT} items at once.")
        remove_lower = {t.casefold() for t in remove_tags if t.strip()}
        add_clean = [t.strip() for t in add_tags if t.strip()]
        updated: list[dict[str, Any]] = []
        failed: list[dict[str, str]] = []
        for item_mode, item_path in entries:
            try:
                resolved_mode = self.resolve_mode(item_mode, item_path)
                file = self.managed(item_path, resolved_mode)
                row = self.asset_row(file)
                if row is None:
                    raise H3Error("Item is not indexed yet; scan historical media first.")
                current = json.loads(row["tags"]) if isinstance(row.get("tags"), str) else list(row.get("tags") or ())
                if set_tags is not None:
                    next_tags = [t.strip() for t in set_tags if t.strip()]
                else:
                    next_tags = [t for t in current if str(t).strip().casefold() not in remove_lower]
                    for tag in add_clean:
                        if all(str(existing).strip().casefold() != tag.casefold() for existing in next_tags):
                            next_tags.append(tag)
                next_fav = bool(row["favorite"]) if favorite is None else bool(favorite)
                JOBS.store.annotate(row["id"], tags=next_tags, favorite=next_fav)
                refreshed = self.asset_row(file)
                saved_tags = json.loads(refreshed["tags"]) if refreshed and isinstance(refreshed.get("tags"), str) else next_tags
                updated.append({
                    "path": str(file),
                    "mode": resolved_mode,
                    "tags": saved_tags,
                    "favorite": bool(refreshed["favorite"]) if refreshed else next_fav,
                })
            except (H3Error, OSError, ValueError) as exc:
                failed.append({"path": item_path, "error": str(exc)})
        if not updated and failed:
            raise H3Error(failed[0]["error"])
        noun = "item" if len(updated) == 1 else "items"
        msg = f"Updated {len(updated)} {noun}."
        if failed:
            msg += f" {len(failed)} failed."
        return {"updated": updated, "failed": failed, "message": msg}

    def delete_batch(self, entries: list[tuple[str, str]], *, batch_paths=frozenset()) -> dict[str, Any]:
        if not entries:
            raise H3Error("Select at least one media item to delete.")
        if len(entries) > IMPORT_LIMIT:
            raise H3Error(f"Batch delete supports up to {IMPORT_LIMIT} items at once.")
        deleted: list[dict[str, str]] = []
        protected: list[dict[str, str]] = []
        failed: list[dict[str, str]] = []
        for item_mode, item_path in entries:
            try:
                resolved_mode = self.resolve_mode(item_mode, item_path)
                file = self.managed(item_path, resolved_mode)
                resolved_str = str(file.resolve())
                if resolved_str in batch_paths or JOBS.references_path(resolved_str):
                    protected.append({"path": str(file), "name": file.name, "reason": "Used by a queued or active job."})
                    continue
                with project_lock:
                    result = self.controller.delete_selected_gallery_media(resolved_mode, str(file), True)
                msg_text = plain(result[2])
                if msg_text.lower().startswith("delete failed:"):
                    failed.append({"path": str(file), "name": file.name, "error": msg_text})
                else:
                    deleted.append({"path": str(file), "name": file.name, "mode": resolved_mode})
            except (H3Error, OSError, ValueError) as exc:
                failed.append({"path": item_path, "name": Path(item_path).name, "error": str(exc)})
        if not deleted and protected and not failed:
            raise H3Error("Selected media is used by a queued or active job. Cancel or finish that job first.")
        if not deleted and failed:
            raise H3Error(failed[0]["error"])
        noun = "item" if len(deleted) == 1 else "items"
        parts = [f"Deleted {len(deleted)} {noun}."]
        if protected:
            parts.append(f"{len(protected)} protected by active jobs.")
        if failed:
            parts.append(f"{len(failed)} failed.")
        return {"deleted": deleted, "protected": protected, "failed": failed, "message": " ".join(parts)}

    # Deletion -------------------------------------------------------------------
    def prepare_deletion(self, owner: str, mode: str, selected: str | None, action: str) -> str:
        mode = self.mode_of(mode)
        paths = tuple(str(path) for path in self.controller.list_media_paths(mode))
        if action == "selected":
            if not selected or str(selected) not in paths:
                raise H3Error("Select an item in this library first.")
            paths = (str(selected),)
        elif action != "library":
            raise H3Error("Choose what to delete.")
        if not paths:
            raise H3Error("This library is empty.")
        names = ", ".join(Path(path).name for path in paths[:3])
        remainder = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
        intent = capture_deletion_intent(mode, selected, action, paths)
        with self.lock:
            self.intents[owner] = intent
        return (f"Permanently delete {len(paths)} {mode.lower()} item(s) from the generated library? "
                f"{names}{remainder}. Settings sidecars and previews are removed too.")

    def confirm_deletion(self, owner: str, mode: str, selected: str | None, *, batch_paths=frozenset()) -> str:
        with self.lock:
            intent = self.intents.pop(owner, None)
        if intent is None or intent.mode != mode or intent.selected != selected:
            raise H3Error("The selection changed. Review the deletion again.")
        paths = tuple(str(path) for path in self.controller.list_media_paths(mode))
        current = (str(selected),) if intent.action == "selected" and selected in paths else paths
        if current != intent.paths:
            raise H3Error("The library changed. Review the deletion again.")
        if any(str(Path(path).resolve()) in batch_paths or JOBS.references_path(path) for path in intent.paths):
            raise H3Error("A queued or active job uses this media. Cancel or finish that job first.")
        with project_lock:
            if not deletion_intent_unchanged(intent, current):
                raise H3Error("The media changed. Review the deletion again.")
            result = (self.controller.delete_selected_gallery_media(mode, selected, True) if intent.action == "selected"
                      else self.controller.empty_generated_media_gallery(mode, selected, True))
        return plain(result[2])

    def cancel_deletion(self, owner: str) -> None:
        with self.lock:
            self.intents.pop(owner, None)

    # Import ---------------------------------------------------------------------
    def import_file(self, upload: Path, filename: str) -> dict[str, Any]:
        """One uploaded file into the library under its own type, or why not."""
        name = Path(filename).name
        suffix = Path(name).suffix.lower()
        mode = next((kind for kind, extensions in EXTENSIONS.items() if suffix in extensions), None)
        if mode is None:
            raise H3Error(f"{name or 'This file'} is not a video, image, or audio file.")
        named = upload.with_name(name)
        upload.replace(named)
        result = self.controller.import_gallery_media(mode, str(named))
        selected = result[7]
        if not selected or not isinstance(selected, str):
            raise H3Error(plain(result[2]))
        return {"name": name, "mode": mode, "selected": selected, "status": plain(result[2])}

    def import_files(self, uploads: list[tuple[Path, str]], *, tags: str = "") -> dict[str, Any]:
        """Each uploaded file under its own type; one that fails leaves the others imported."""
        if not uploads:
            raise H3Error("Choose a video, image, or audio file.")
        batch_tags = [tag.strip() for tag in str(tags or "").split(",") if tag.strip()]
        imported, failed = [], []
        for upload, filename in uploads:
            try:
                entry = self.import_file(upload, filename)
                if batch_tags:
                    row = self.asset_row(Path(entry["selected"]))
                    if row is not None:
                        existing = json.loads(row["tags"]) if isinstance(row.get("tags"), str) else []
                        JOBS.store.annotate(
                            row["id"],
                            tags=[*existing, *batch_tags],
                            favorite=bool(row.get("favorite")),
                        )
                imported.append(entry)
            except (H3Error, OSError, ValueError) as exc:
                failed.append({"name": Path(filename).name, "error": str(exc)})
        if not imported:
            raise H3Error(" ".join(item["error"] for item in failed))
        counts = {}
        for item in imported:
            counts[item["mode"]] = counts.get(item["mode"], 0) + 1
        added = ", ".join(f"{count} {NOUNS[mode]}{'s' if count > 1 and mode != 'Audio' else ''}"
                          for mode, count in counts.items())
        status = (imported[0]["status"] if len(imported) == 1 and not failed
                  else f"Added {len(imported)} file{'s' if len(imported) > 1 else ''} ({added}).")
        if failed:
            status += f" Not added: {', '.join(item['name'] for item in failed)}."
        # The page shows the last file added, under its type.
        return {"imported": imported, "failed": failed, "status": status,
                "mode": imported[-1]["mode"], "selected": imported[-1]["selected"]}

