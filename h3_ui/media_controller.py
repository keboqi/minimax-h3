"""Media controller with explicit runtime dependencies."""

from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any, Callable
import uuid

from h3_app.policy import normalize_paths
from typing import Iterable
from h3_app.catalog import INPUT_IMAGE_UPSCALE_SLOTS, MAX_REFERENCE_IMAGES
import gradio as gr
import websocket
from h3_app import gallery_store
from h3_app.catalog import (
    AUDIO_EXTENSIONS,
    COMFY_POSTPROCESS_OPTIONS,
    H3_REFINEMENT,
    H3_REGENERATE_MODELS,
    IMAGE_EXTENSIONS,
    INPUT_IMAGE_KANDINSKY_OPTIONS,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_OPTIONS,
    KANDINSKY_VSR_OPTIONS,
    KANDINSKY_VSR_SCALES,
    LAYER_DECOMPOSITION,
    LAYER_STAGING,
    LTX25_CQ_IMAGE_ENHANCER,
    LTX25_POSTPROCESS_MODELS,
    LTX25_SAME_RESOLUTION_OPTIONS,
    MEDIA_IMAGE_EXTENSIONS,
    POSTPROCESS_OPTIONS,
    RECAVSR_OPTIONS,
    RELAYVSR_OPTIONS,
    SEEDVR2_UPSCALE,
    UNLIMITED_SVG,
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UPSCALE_RESOLUTION_PRESETS,
    VIDEO_EXTENSIONS,
)
from h3_app.errors import H3Error
from h3_app.kandinsky_imagesr import check_kandinsky_imagesr_size
from h3_app.unlimited_svg import validate_unlimited_svg_temperature
from h3_app.workflows.kandinsky_vsr import check_kandinsky_vsr_size, kandinsky_vsr_model_keys
from h3_app.workflows.recavsr import check_recavsr_size, recavsr_model_keys
from h3_app.workflows.relayvsr import (
    build_relayvsr_graph, check_relayvsr_size, relayvsr_model_keys, required_relayvsr_nodes,
)
from h3_app.jobs import check_cancelled, record_failure
from h3_app.layered_images import (
    create_layer_project, layer_project_path, layer_project_revision, project_lock,
)
from h3_app.media import history_output_candidates
from h3_app.provenance import copy_media, score_path, snapshot_path
from h3_app.media_review import review_path
from h3_app.status import progress_status
from h3_app.workflows.upscale import (
    required_cq_image_enhance_nodes,
    required_seedvr2_image_upscale_nodes,
    required_upscale_nodes,
)
from h3_app.workflows.ming_layers import (
    LAYER_MODEL, LAYER_MODEL_KEYS, build_ming_layers_graph, layer_prompt,
)
from dataclasses import dataclass


from h3_app.gallery_store import AssetInventory, AssetPage
from .media_previews import preview_results
from .presentation import error_markdown

# How deletion messages name one item and a count of items of each type.
MEDIA_NOUNS = {"Video": ("a video", "video"), "Image": ("an image", "image"), "Audio": ("an audio clip", "audio clip")}
GalleryMediaMutationResult = tuple[
    list[tuple[str, str]], list[str], str, Any, Any, Any, Any, str | None, bool
]
GalleryMediaPostprocessResult = tuple[
    list[tuple[str, str]], list[str], str, Any, Any, Any, Any, str | None, bool, str
]


@dataclass(frozen=True)
class MediaServices:
    """Runtime, configuration and effects the Media library and its finishing jobs use."""

    _runtime_config: Callable[[], Any]
    catalog_inventory: Callable[[str, int], Any]
    load_model_config: Callable[[], Any]
    ensure_ltx25_upscale_models: Callable[..., bool]
    ensure_seedvr2_upscale_models: Callable[..., bool]
    ensure_cq_image_enhance_models: Callable[[], bool]
    ensure_model_keys: Callable[..., bool]
    ensure_h3_regenerate_models: Callable[..., bool]
    build_seedvr2_image_upscale_graph: Callable[..., dict]
    build_cq_image_enhance_graph: Callable[..., dict]
    build_upscale_graph: Callable[..., dict]
    object_info: Callable[[], dict]
    submit_prompt: Callable[..., str]
    poll_comfy_progress: Callable[..., Any]
    stream_comfy_progress: Callable[..., Any]
    wait_for_history: Callable[..., dict]
    resolve_output: Callable[..., Path]
    resolve_seedvr2_input_upscale_outputs: Callable[..., Any]
    unload_comfy_models: Callable[[], None]
    stage_file: Callable[..., str]
    input_image_upscale_dimensions: Callable[..., Any]
    upscale_target_dimensions: Callable[..., Any]
    postprocess_video: Callable[..., Path]
    probe_video_metadata: Callable[..., Any]
    write_snapshot: Callable[..., Any]
    run_kandinsky_imagesr: Callable[..., Any] | None = None
    run_unlimited_svg: Callable[..., Any] | None = None


class MediaController:
    @staticmethod
    def _retained_input(value):
        from h3_app.jobs import CURRENT_JOB

        job = CURRENT_JOB.get()
        path = Path(value).resolve()
        if job and job.family == "gallery" and job.has_gpu and job.input_lease:
            root = Path(job.input_lease).resolve()
            if path.is_file() and path.is_relative_to(root):
                return path
        return None

    def __init__(self, services: MediaServices):
        self.services = services

    def _runtime(self):
        return self.services._runtime_config()

    def _managed_path(self, media: str | Path, resolver: Callable[..., Path], *, require_file: bool = True) -> Path:
        retained = self._retained_input(media)
        if retained is not None:
            return retained
        return resolver(media, require_file=require_file, runtime=self._runtime())

    def video_download_path(self, video: str | Path) -> str:
        return gallery_store.video_download_path(video, runtime=self._runtime())

    def managed_video_path(self, video: str | Path, *, require_file: bool = True) -> Path:
        return self._managed_path(video, gallery_store.managed_video_path, require_file=require_file)

    def absolute_video_url(
        self, video: str | Path, request: gr.Request, *, download: bool = False
    ) -> str:
        relative_url = self.video_download_path(video)
        base_url = str(request.request.base_url).rstrip("/")
        url = f"{base_url}{relative_url}"
        return f"{url}?download=1" if download else url

    def absolute_video_download_url(self, video: str | Path, request: gr.Request) -> str:
        return self.absolute_video_url(video, request, download=True)

    def gallery_video_paths(self, *, limit: int | None = 200) -> list[Path]:
        return gallery_store.gallery_video_paths(limit=limit, runtime=self._runtime())

    def gallery_thumbnail(self, video: Path) -> Path | None:
        return gallery_store.gallery_thumbnail(video, runtime=self._runtime())

    def gallery_thumbnail_path(self, video: str | Path) -> Path:
        return gallery_store.gallery_thumbnail_path(video, runtime=self._runtime())

    def gallery_resolution_text(self, video: Path) -> str:
        return gallery_store.gallery_resolution_text(video, runtime=self._runtime())

    def generated_video_family(self, video: str | Path) -> str:
        return gallery_store.generated_video_family(video, runtime=self._runtime())

    def forget_gallery_metadata(self, video: str | Path | None = None) -> None:
        from h3_app.media_catalog import get_media_catalog
        catalog = get_media_catalog()
        if video is not None and catalog is not None:
            catalog.store.forget_asset(video)
        return gallery_store.forget_gallery_metadata(video)

    def managed_gallery_image_path(self, image: str | Path, *, require_file: bool = True) -> Path:
        return self._managed_path(image, gallery_store.managed_image_path, require_file=require_file)

    def gallery_image_paths(self, *, limit: int | None = 200) -> list[Path]:
        return gallery_store.gallery_image_paths(limit=limit, runtime=self._runtime())

    def gallery_image_resolution_text(self, image: Path) -> str:
        return gallery_store.gallery_image_resolution_text(image)

    def managed_gallery_audio_path(self, audio: str | Path, *, require_file: bool = True) -> Path:
        return self._managed_path(audio, gallery_store.managed_audio_path, require_file=require_file)

    def gallery_audio_paths(self, *, limit: int | None = 200) -> list[Path]:
        return gallery_store.gallery_audio_paths(limit=limit, runtime=self._runtime())

    def gallery_media_mode(self, mode: str) -> str:
        return str(mode) if str(mode) in {"Video", "Image", "Audio"} else "Video"

    def gallery_media_download_path(self, media: str | Path, mode: str) -> str:
        media_mode = self.gallery_media_mode(mode)
        if media_mode == "Image":
            return gallery_store.image_download_path(media, runtime=self._runtime())
        if media_mode == "Audio":
            return gallery_store.audio_download_path(media, runtime=self._runtime())
        return self.video_download_path(media)

    def absolute_gallery_media_download_url(
        self, media: str | Path, mode: str, request: gr.Request
    ) -> str:
        relative_url = self.gallery_media_download_path(media, mode)
        base_url = str(request.request.base_url).rstrip("/")
        return f"{base_url}{relative_url}?download=1"

    def import_gallery_media(self, mode: str, uploaded_media: str | None):
        media_mode = self.gallery_media_mode(mode)
        if not uploaded_media:
            return self.gallery_media_mutation_result(
                media_mode,
                f"Choose a local {media_mode.lower()} first.",
                clear_selection=False,
            )
        source = Path(uploaded_media).expanduser().resolve()
        extensions = {
            "Video": VIDEO_EXTENSIONS,
            "Image": MEDIA_IMAGE_EXTENSIONS,
            "Audio": AUDIO_EXTENSIONS,
        }[media_mode]
        if not source.is_file() or source.suffix.lower() not in extensions:
            return self.gallery_media_mutation_result(
                media_mode,
                f"The selected file is not a supported {media_mode.lower()}.",
                clear_selection=False,
            )
        destination_dir = self._runtime().outputs_dir / "imports"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = (
            destination_dir
            / f"import_{int(time.time())}_{uuid.uuid4().hex[:8]}{source.suffix.lower()}"
        )
        copy_media(source, destination)
        return self.gallery_media_mutation_result(
            media_mode,
            f"Imported `{source.name}`",
            selected_media=str(destination),
            clear_selection=False,
        )

    def _scan_media_page(
        self,
        kind: str,
        noun: str,
        list_fn: Callable[..., list[Path]],
        family_fn: Callable[[Path], str],
        thumbnails_fn: Callable[[list[Path]], Iterable[tuple[Path | None, bool]]],
        limit: int,
        paths: Any = None,
        *,
        use_placeholder: bool = False,
    ) -> AssetPage:
        if isinstance(paths, AssetInventory) and paths.kind != kind:
            raise ValueError("Gallery inventory does not match the media type.")
        all_files = (
            list(paths.paths)
            if isinstance(paths, AssetInventory) and paths.kind == kind
            else list_fn(limit=None)
        )
        if paths is not None and not isinstance(paths, AssetInventory):
            selected = {Path(path).resolve() for path in paths}
            all_files = [path for path in all_files if path.resolve() in selected]
        shown = all_files[: max(0, limit)]
        items: list[tuple[str, str]] = []
        selectable_paths: list[str] = []
        failed = 0
        runtime = self._runtime()
        for item, (thumbnail, _pending) in zip(shown, thumbnails_fn(shown)):
            if thumbnail is None:
                failed += 1
                if use_placeholder:
                    thumbnail = gallery_store.gallery_placeholder(item, kind=kind, runtime=runtime)
            if thumbnail is None:
                continue
            try:
                stat = item.stat()
            except OSError:
                continue
            timestamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
            size_mb = stat.st_size / (1024 * 1024)
            caption = f"{family_fn(item)} · {item.name} · {timestamp} · {size_mb:.1f} MB"
            items.append((str(thumbnail), caption))
            selectable_paths.append(str(item))
        return AssetPage.from_scan(items, selectable_paths, len(all_files), limit, noun, failed)

    def refresh_gallery_page(self, limit: int = 48, *, paths=None) -> AssetPage:
        cache_root = self._runtime().gallery_thumbnails_dir
        return self._scan_media_page(
            "Video",
            "videos",
            self.gallery_video_paths,
            self.generated_video_family,
            lambda shown: preview_results(shown, self.gallery_thumbnail, kind="Video", cache_root=cache_root),
            limit,
            paths,
            use_placeholder=True,
        )

    def list_media_paths(self, mode):
        return {
            "Video": gallery_store.gallery_video_paths,
            "Image": gallery_store.gallery_image_paths,
            "Audio": gallery_store.gallery_audio_paths,
        }[self.gallery_media_mode(mode)](
            limit=None, runtime=self._runtime(), strict=True,
        )

    def refresh_media_page(
        self, mode: str = "Video", limit: int = 48, *, paths=None
    ) -> AssetPage:
        """Refresh the active gallery from the media catalog, scanning only when it has no inventory."""
        if paths is None:
            paths = self.services.catalog_inventory(mode, limit)
        if isinstance(paths, AssetInventory) and paths.total is not None:
            if paths.kind != self.gallery_media_mode(mode):
                raise ValueError("Gallery inventory does not match the media type.")
            items, selected = [], []
            failed = 0
            root = self._runtime().gallery_thumbnails_dir
            for row in paths.records[:max(0, limit)]:
                info = row["metadata"]["_media"]
                name = info.get("thumbnail")
                if name and Path(name).name == name:
                    items.append((str(root / name), info["caption"]))
                    selected.append(row["path"])
                    failed += int(not info.get("preview_available", True))
            kind = {"Video": "videos", "Image": "images", "Audio": "audio files"}[paths.kind]
            return AssetPage.from_scan(items, selected, paths.total, limit, kind, failed)
        media_mode = self.gallery_media_mode(mode)
        if isinstance(paths, AssetInventory) and paths.kind != media_mode:
            raise ValueError("Gallery inventory does not match the media type.")
        if media_mode == "Video":
            return self.refresh_gallery_page(limit, paths=paths)
        runtime = self._runtime()
        if media_mode == "Audio":
            return self._scan_media_page(
                "Audio",
                "audio files",
                self.gallery_audio_paths,
                lambda audio: gallery_store.generated_audio_family(audio, runtime=runtime),
                lambda shown: ((gallery_store.gallery_audio_thumbnail(audio, runtime=runtime), False) for audio in shown),
                limit,
                paths,
            )
        return self._scan_media_page(
            "Image",
            "images",
            self.gallery_image_paths,
            lambda image: gallery_store.generated_image_family(image, runtime=runtime),
            lambda shown: preview_results(
                shown,
                lambda image: gallery_store.gallery_image_thumbnail(image, runtime=runtime),
                kind="Image",
                cache_root=runtime.gallery_thumbnails_dir,
            ),
            limit,
            paths,
            use_placeholder=True,
        )

    def refresh_media_gallery(self, mode: str = "Video", limit: int = 48):
        """Preserve the public tuple contract while the UI consumes typed pages."""
        return self.refresh_media_page(mode, limit).as_ui_values()

    def gallery_preview_updates(
        self,
        mode: str,
        *,
        video: str | None = None,
        image: str | None = None,
        audio: str | None = None,
    ) -> tuple[Any, Any, Any]:
        """Always update all preview visibility flags with the selected media."""
        media_mode = self.gallery_media_mode(mode)
        return (
            gr.update(value=video, visible=media_mode == "Video"),
            gr.update(value=image, visible=media_mode == "Image"),
            gr.update(value=audio, visible=media_mode == "Audio"),
        )

    def select_gallery_media(
        self, mode: str, paths: list[str], request: gr.Request, evt: gr.SelectData
    ) -> tuple[Any, Any, Any, str, str | None]:
        index = evt.index
        if isinstance(index, (tuple, list)):
            index = index[0]
        try:
            media = paths[int(index)]
        except (IndexError, TypeError, ValueError):
            return (*self.gallery_preview_updates(mode), "", None)
        media_mode = self.gallery_media_mode(mode)
        if media_mode == "Image":
            resolved = self.managed_gallery_image_path(media, require_file=False)
            source_info = resolved.stat()
            download_url = self.absolute_gallery_media_download_url(
                media, media_mode, request
            )
            preview_url = download_url.removesuffix("?download=1") + f"?v={source_info.st_mtime_ns}-{source_info.st_size}"
            return (
                *self.gallery_preview_updates(mode, image=preview_url),
                f"[Download original image]({download_url})",
                media,
            )
        if media_mode == "Audio":
            resolved = self.managed_gallery_audio_path(media)
            download_url = self.absolute_gallery_media_download_url(
                resolved, media_mode, request
            )
            return (
                *self.gallery_preview_updates(mode, audio=download_url.removesuffix("?download=1")),
                f"[Download audio]({download_url})",
                media,
            )
        video = self.managed_video_path(media)
        preview_url = self.absolute_video_url(video, request)
        download_url = self.absolute_video_download_url(video, request)
        return (
            *self.gallery_preview_updates(mode, video=preview_url),
            f"[Download video]({download_url})",
            media,
        )

    def gallery_media_mutation_result(
        self,
        mode: str,
        message: str,
        *,
        selected_media: str | None = None,
        clear_selection: bool,
    ) -> GalleryMediaMutationResult:
        items, paths, detail = self.refresh_media_gallery(mode)
        video = None if clear_selection else gr.skip()
        image = None if clear_selection else gr.skip()
        audio = None if clear_selection else gr.skip()
        download = "" if clear_selection else gr.skip()
        selected = None if clear_selection else selected_media
        return (
            items,
            paths,
            f"{message} · {detail}",
            video,
            image,
            audio,
            download,
            selected,
            False,
        )

    def gallery_media_progress_result(
        self, message: str
    ) -> GalleryMediaPostprocessResult:
        return (
            gr.skip(),
            gr.skip(),
            message,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            message,
        )

    def gallery_media_processed_result(
        self, mode: str, result: Path, option: str, elapsed: float, request: gr.Request
    ) -> GalleryMediaPostprocessResult:
        items, paths, detail = self.refresh_media_gallery(mode)
        download_url = self.absolute_gallery_media_download_url(
            result, mode, request
        )
        if str(mode) == "Image":
            resolution = self.gallery_image_resolution_text(result)
            video, image, audio, noun = (None, str(result), None, "image")
        else:
            resolution = self.gallery_resolution_text(result)
            video, image, audio, noun = (str(result), None, None, "video")
        return (
            items,
            paths,
            f"Completed {option} in {elapsed:.1f}s · {detail}",
            *self.gallery_preview_updates(
                mode, video=video, image=image, audio=audio
            ),
            f"**Resolution:** {resolution} · [Download processed {noun}]({download_url})",
            str(result),
            False,
            f"Completed {option} in {elapsed:.1f}s",
        )

    def _postprocess_selected_video(
        self,
        selected_video: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        ltx25_model: str,
        ltx25_prompt: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *, h3_refinement=None,
    ):
        """Create a new post-processed output from one selected gallery video."""
        started = time.monotonic()
        ws: websocket.WebSocket | None = None
        try:
            if not selected_video:
                raise H3Error("Select a gallery video first.")
            if option not in POSTPROCESS_OPTIONS and option not in H3_REGENERATE_MODELS:
                raise H3Error("Choose a post-processing method.")
            source = self.managed_video_path(selected_video)
            if option == H3_REFINEMENT:
                from h3_app.refinement import refinement_settings
                h3_settings = refinement_settings(h3_refinement)
                seed = h3_settings["seed"]
                ltx25_prompt = h3_settings.get("prompt", "")
                force_offload = h3_settings.get("generation_force_offload", h3_settings["upscale_force_offload"])
            actual_seed = (
                random.randrange(0, 2**63 - 1)
                if int(seed) < 0
                else int(seed)
            )
            progress(0, desc=f"Preparing {option}")
            yield self.gallery_media_progress_result(
                f"Preparing `{source.name}` for {option}"
            )
            if option not in COMFY_POSTPROCESS_OPTIONS:
                result = self.services.postprocess_video(source, option)
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Video", result, option, time.monotonic() - started, request
                )
                return
            standalone_sr = (
                option in RELAYVSR_OPTIONS
                or option in RECAVSR_OPTIONS
                or option in KANDINSKY_VSR_OPTIONS
            )
            models = None if standalone_sr else self.services.load_model_config()
            if option == H3_REFINEMENT:
                metadata = self.services.probe_video_metadata(source)
                target_width, target_height = self.services.upscale_target_dimensions(
                    metadata.width, metadata.height, upscale_resolution)
                h3_refinement = {**(h3_refinement or {}),
                                 "_attention_backend": self.services._runtime_config().attention_backend,
                                 "_source_duration": metadata.duration,
                                 "_target_width": target_width, "_target_height": target_height}
            available = set(self.services.object_info())
            missing = (required_upscale_nodes(option, models, h3_refinement or {})
                       if option == H3_REFINEMENT else required_upscale_nodes(option, models)) - available
            if missing:
                raise H3Error(
                    f"{option} is unavailable. Missing ComfyUI nodes: "
                    + ", ".join(sorted(missing))
                )
            if option in H3_REGENERATE_MODELS or option == H3_REFINEMENT:
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_h3_regenerate_models(
                    models, option, **({"refinement": h3_refinement or {}} if option == H3_REFINEMENT else {})
                )
                stage_bucket = "h3_regenerate"
            elif option in RELAYVSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_relayvsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(relayvsr_model_keys(option))
                stage_bucket = "relayvsr_upscale"
            elif option in RECAVSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_recavsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(recavsr_model_keys(option))
                stage_bucket = "recavsr_upscale"
            elif option in KANDINSKY_VSR_OPTIONS:
                metadata = self.services.probe_video_metadata(source)
                check_kandinsky_vsr_size(option, metadata.width, metadata.height)
                yield self.gallery_media_progress_result(f"Checking {option} models")
                downloaded = self.services.ensure_model_keys(kandinsky_vsr_model_keys(option))
                stage_bucket = "kandinsky_vsr_upscale"
            elif option == SEEDVR2_UPSCALE:
                model_status = f"SeedVR2 {seedvr2_model}"
                yield self.gallery_media_progress_result(
                    f"Checking {model_status} models"
                )
                downloaded = self.services.ensure_seedvr2_upscale_models(
                    models, seedvr2_model
                )
                stage_bucket = "seedvr2_upscale"
            else:
                model_status = f"{option} with {ltx25_model}"
                yield self.gallery_media_progress_result(
                    f"Checking {model_status} models"
                )
                downloaded = self.services.ensure_ltx25_upscale_models(
                    ltx25_model, option=option
                )
                stage_bucket = (
                    LTX25_POSTPROCESS_MODELS[option]
                    if option in LTX25_SAME_RESOLUTION_OPTIONS
                    else "ltx25_upscale"
                )
            if downloaded:
                yield self.gallery_media_progress_result(
                    f"{option} models downloaded"
                )
            if option != H3_REFINEMENT and not standalone_sr:
                metadata = self.services.probe_video_metadata(source)
            if option in RELAYVSR_OPTIONS:
                scale = RELAYVSR_OPTIONS[option]
                target_width, target_height = metadata.width * scale, metadata.height * scale
                ltx25_prompt = ""
            elif option in RECAVSR_OPTIONS:
                scale = RECAVSR_OPTIONS[option]
                target_width, target_height = metadata.width * scale, metadata.height * scale
                ltx25_prompt = ""
            elif option in KANDINSKY_VSR_OPTIONS:
                scale = KANDINSKY_VSR_SCALES[option]
                target_width, target_height = round(metadata.width * scale), round(metadata.height * scale)
                ltx25_prompt = ""
            elif option in LTX25_SAME_RESOLUTION_OPTIONS:
                target_width, target_height = metadata.width, metadata.height
            else:
                target_width, target_height = self.services.upscale_target_dimensions(
                    metadata.width, metadata.height, upscale_resolution
                )

            def completed_video(result):
                # Snapshot publication also indexes the finished asset and prepares
                # its preview before the gallery reads the catalog again.
                self.services.write_snapshot(result, {
                    "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                    "settings": {
                        **({key: value for key, value in h3_settings.items() if not key.startswith("_")}
                           if option == H3_REFINEMENT else {}),
                        "source": source.name,
                        "method": option,
                        "seed": actual_seed,
                        "prompt": ltx25_prompt,
                        "source_resolution": f"{metadata.width}×{metadata.height}",
                        "target_resolution": f"{target_width}×{target_height}",
                        **({"seedvr2_model": seedvr2_model} if option == SEEDVR2_UPSCALE else {}),
                        **({"ltx25_model": ltx25_model} if option in LTX25_POSTPROCESS_MODELS else {}),
                        **((h3_refinement or {}) if option == H3_REFINEMENT else {}),
                    },
                })
                return self.gallery_media_processed_result(
                    "Video", result, option, time.monotonic() - started, request
                )

            staged_source = self.services.stage_file(str(source), stage_bucket)
            if force_offload:
                yield self.gallery_media_progress_result(
                    f"Unloading resident models before {option}"
                )
                self.services.unload_comfy_models()
            graph, configured_steps = self.services.build_upscale_graph(
                option=option,
                source_video=staged_source,
                seed=actual_seed,
                models=models,
                seedvr2_model=seedvr2_model,
                ltx25_model=ltx25_model,
                prompt=ltx25_prompt,
                width=metadata.width,
                height=metadata.height,
                target_width=target_width,
                target_height=target_height,
                fps=metadata.fps,
                **({"refinement": h3_refinement or {}} if option == H3_REFINEMENT else {}),
            )
            client_id = str(uuid.uuid4())
            ws = None
            queued_at = time.time()
            prompt_id = self.services.submit_prompt(graph, client_id)
            yield self.gallery_media_progress_result(
                progress_status(
                    f"{option} queued",
                    started=started,
                    detail=f"Job `{prompt_id}` · seed {actual_seed}",
                )
            )
            updates = (
                self.services.stream_comfy_progress(ws, prompt_id, graph, started)
                if ws is not None
                else self.services.poll_comfy_progress(prompt_id, graph)
            )
            for stage, completed_nodes, total_nodes, step, step_total in updates:
                if stage == "Generating video and audio":
                    stage = f"Processing with {option}"
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total_nodes:
                    progress((completed_nodes, total_nodes), desc=stage)
                yield self.gallery_media_progress_result(
                    progress_status(
                        stage,
                        started=started,
                        completed_nodes=completed_nodes,
                        total_nodes=total_nodes,
                        step=step,
                        step_total=step_total,
                        configured_steps=configured_steps if step is not None else None,
                        detail=f"Post-process job `{prompt_id}`",
                    )
                )
            result = self.services.resolve_output(
                self.services.wait_for_history(prompt_id), queued_at
            )
            progress(1, desc="Complete")
            yield completed_video(result)
        except Exception as exc:
            record_failure(exc)
            yield self.gallery_media_progress_result(
                error_markdown("Post-processing failed", exc)
            )
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def _decompose_gallery_image(self, source, settings, seed, force_offload, request, progress):
        from PIL import Image, ImageOps
        import json

        started = time.monotonic()
        settings = json.loads(settings)
        count, plan = settings["count"], settings["plan"]
        prompt = layer_prompt(count, plan)
        with Image.open(source) as still:
            width, height = ImageOps.exif_transpose(still).size
        scale = 1024 / max(width, height)
        width, height = (max(16, round(value * scale / 16) * 16) for value in (width, height))
        token = f"ming_layers_{uuid.uuid4().hex}"
        seed = int(seed)
        seed = random.randrange(2**63) if seed < 0 else seed
        yield self.gallery_media_progress_result(f"Preparing {count} layers with {LAYER_MODEL}")
        staged = self.services.stage_file(str(source), "gallery_image_layers", reuse=True)
        graph = build_ming_layers_graph(source=staged, width=width, height=height,
                                        count=count, prompt=prompt, seed=seed, token=token)
        missing = {node["class_type"] for node in graph.values()} - set(self.services.object_info())
        if missing:
            raise H3Error(f"{LAYER_MODEL} requires current ComfyUI nodes: {', '.join(sorted(missing))}")
        yield self.gallery_media_progress_result(f"Checking {LAYER_MODEL} weights")
        self.services.ensure_model_keys(LAYER_MODEL_KEYS)
        if force_offload:
            self.services.unload_comfy_models()
        check_cancelled()
        output_root = self._runtime().output_dir
        staging = output_root / "h3" / LAYER_STAGING
        try:
            prompt_id = self.services.submit_prompt(graph, str(uuid.uuid4()))
            for stage, completed, total, step, step_total in self.services.poll_comfy_progress(prompt_id, graph):
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total:
                    progress((completed, total), desc=stage)
                yield self.gallery_media_progress_result(progress_status(
                    stage, started=started, completed_nodes=completed, total_nodes=total,
                    step=step, step_total=step_total, detail=LAYER_MODEL,
                ))
            history = self.services.wait_for_history(prompt_id)
            candidates = history_output_candidates(output_root, history, frozenset({".png"}), directory=staging)
            frames = []
            for index in range(1, count + 1):
                matches = {path for path in candidates if path.name.startswith(f"{token}_{index:02d}_")}
                if len(matches) != 1:
                    raise H3Error(f"Ming did not return exactly one image for layer {index}.")
                frames.append(matches.pop())
            check_cancelled()
            result = (output_root / "h3" / "input_upscale" / f"{token}.png").resolve()
            result.parent.mkdir(parents=True, exist_ok=True)
            create_layer_project(result, frames, (width, height))
            self.services.write_snapshot(result, {
                "job_id": prompt_id, "family": LAYER_DECOMPOSITION,
                "settings": {"model": LAYER_MODEL, "layer_count": count, "prompt": prompt,
                             "seed": seed, "target_resolution": f"{width}×{height}"},
            })
        finally:
            for frame in staging.glob(f"{token}_*.png"):
                frame.unlink(missing_ok=True)
        progress(1, desc="Complete")
        yield self.gallery_media_processed_result(
            "Image", result, LAYER_DECOMPOSITION, time.monotonic() - started, request,
        )

    def postprocess_selected_gallery_image(
        self,
        selected_image: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *,
        creativity: int = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
        temperature: float = UNLIMITED_SVG_DEFAULT_TEMPERATURE,
        layer_settings: str = "",
    ):
        """Enhance one selected gallery still and retain its original."""
        started = time.monotonic()
        try:
            if not selected_image:
                raise H3Error("Select a gallery image first.")
            source = self.managed_gallery_image_path(selected_image)
            if source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise H3Error("Select a raster image (PNG, JPG, or WebP) to process.")
            if option == LAYER_DECOMPOSITION:
                yield from self._decompose_gallery_image(
                    source, layer_settings, seed, force_offload, request, progress,
                )
                return
            if option == UNLIMITED_SVG:
                from PIL import Image, ImageOps

                if self.services.run_unlimited_svg is None:
                    raise H3Error("Unlimited-SVG worker is not configured.")
                checked_temp = validate_unlimited_svg_temperature(temperature)
                actual_seed = int(seed)
                if actual_seed < 0 and checked_temp > 0.0:
                    actual_seed = random.randrange(0, 2**63 - 1)
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                mode_note = "greedy" if checked_temp == 0.0 else f"temp {checked_temp:g}"
                yield self.gallery_media_progress_result(
                    f"Converting `{source.name}` to SVG with {UNLIMITED_SVG} ({mode_note})"
                )
                output_token = uuid.uuid4().hex
                output_dir = (self._runtime().output_dir / "h3" / "input_upscale").resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                result = output_dir / f"unlimited_svg_{output_token}_gallery.svg"
                reply = self.services.run_unlimited_svg(
                    input_path=source,
                    output_path=result,
                    temperature=checked_temp,
                    seed=actual_seed,
                    force_offload=bool(force_offload),
                )
                out_w = int((reply or {}).get("width") or source_width)
                out_h = int((reply or {}).get("height") or source_height)
                self.services.write_snapshot(
                    result,
                    {
                        "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                        "family": UNLIMITED_SVG,
                        "settings": {
                            "source": source.name,
                            "source_resolution": f"{source_width}×{source_height}",
                            "target_resolution": f"{out_w}×{out_h}",
                            "model": "baidu/Unlimited-SVG",
                            "method": UNLIMITED_SVG,
                            "temperature": checked_temp,
                            "seed": actual_seed if checked_temp > 0.0 else "deterministic",
                        },
                    },
                )
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Image",
                    result,
                    UNLIMITED_SVG,
                    time.monotonic() - started,
                    request,
                )
                return
            cq_image = option == LTX25_CQ_IMAGE_ENHANCER
            relay = option in RELAYVSR_OPTIONS
            kandinsky_img = option in KANDINSKY_IMAGESR_OPTIONS
            if option not in (
                {SEEDVR2_UPSCALE, LTX25_CQ_IMAGE_ENHANCER}
                | set(RELAYVSR_OPTIONS)
                | set(KANDINSKY_IMAGESR_OPTIONS)
            ):
                raise H3Error(
                    f"Unsupported image enhancement method: {option}"
                )
            if kandinsky_img:
                from PIL import Image, ImageOps

                if self.services.run_kandinsky_imagesr is None:
                    raise H3Error("Kandinsky ImageSR 2.0 worker is not configured.")
                creativity_level = int(creativity)
                if not 0 <= creativity_level <= 8:
                    raise H3Error("Kandinsky ImageSR creativity must be between 0 and 8.")
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                check_kandinsky_imagesr_size(option, source_width, source_height)
                scale_by = KANDINSKY_IMAGESR_OPTIONS[option]
                target_width, target_height = source_width * scale_by, source_height * scale_by
                yield self.gallery_media_progress_result(
                    f"Running {option} (creativity {creativity_level}) on `{source.name}`"
                )
                output_token = uuid.uuid4().hex
                output_dir = (self._runtime().output_dir / "h3" / "input_upscale").resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                result = output_dir / f"kandinsky_imagesr_{output_token}_gallery.png"
                reply = self.services.run_kandinsky_imagesr(
                    input_path=source,
                    output_path=result,
                    upscale_factor=scale_by,
                    creativity=creativity_level,
                    force_offload=bool(force_offload),
                )
                out_w = int((reply or {}).get("width") or target_width)
                out_h = int((reply or {}).get("height") or target_height)
                self.services.write_snapshot(
                    result,
                    {
                        "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source.resolve().as_uri()).hex],
                        "family": option,
                        "settings": {
                            "source": source.name,
                            "source_resolution": f"{source_width}×{source_height}",
                            "target_resolution": f"{out_w}×{out_h}",
                            "model": "Kandinsky ImageSR 2.0",
                            "method": option,
                            "creativity": creativity_level,
                        },
                    },
                )
                progress(1, desc="Complete")
                yield self.gallery_media_processed_result(
                    "Image",
                    result,
                    option,
                    time.monotonic() - started,
                    request,
                )
                return
            if relay:
                from PIL import Image, ImageOps

                family = model_name = option
                with Image.open(source) as still:
                    source_width, source_height = ImageOps.exif_transpose(still).size
                check_relayvsr_size(option, source_width, source_height)
                scale_by = RELAYVSR_OPTIONS[option]
                target_width, target_height = source_width * scale_by, source_height * scale_by
            else:
                family = "CQ image enhancement" if cq_image else "SeedVR2 image upscale"
                model_name = "LTX-2.5 Dev INT8 + CQ image LoRA" if cq_image else seedvr2_model
                try:
                    frame_width, frame_height = UPSCALE_RESOLUTION_PRESETS[str(upscale_resolution)]
                except KeyError as exc:
                    raise H3Error(f"Unknown upscale resolution preset: {upscale_resolution}") from exc
                source_width, source_height, target_width, target_height, scale_by = (
                    self.services.input_image_upscale_dimensions(source, frame_width, frame_height)
                )
            if cq_image:
                scale_by = min(frame_width / source_width, frame_height / source_height)
                target_width = max(1, min(frame_width, round(source_width * scale_by)))
                target_height = max(1, min(frame_height, round(source_height * scale_by)))
            if scale_by <= 1.0 and not cq_image:
                raise H3Error(
                    f"`{source.name}` is already {source_width}×{source_height}; choose a larger target resolution."
                )
            actual_seed = (
                random.randrange(0, 2**63 - 1)
                if int(seed) < 0
                else int(seed)
            )
            yield self.gallery_media_progress_result(
                f"Preparing `{source.name}` for {family}"
            )
            available = set(self.services.object_info())
            if relay:
                required = required_relayvsr_nodes(image=True)
            elif cq_image:
                required = required_cq_image_enhance_nodes()
            else:
                required = required_seedvr2_image_upscale_nodes()
            missing = required - available
            if missing:
                raise H3Error(
                    f"{family} requires current ComfyUI nodes: "
                    + ", ".join(sorted(missing))
                )
            models = None
            if relay:
                downloaded = self.services.ensure_model_keys(relayvsr_model_keys(option))
            elif cq_image:
                downloaded = self.services.ensure_cq_image_enhance_models()
            else:
                models = self.services.load_model_config()
                downloaded = self.services.ensure_seedvr2_upscale_models(models, seedvr2_model)
            if downloaded:
                yield self.gallery_media_progress_result(
                    f"{family} models downloaded"
                )
            if force_offload:
                yield self.gallery_media_progress_result(
                    f"Unloading resident models before {family}"
                )
                self.services.unload_comfy_models()
            staged = self.services.stage_file(
                str(source), "gallery_image_upscale", reuse=True
            )
            output_token = uuid.uuid4().hex
            if cq_image:
                output_token = f"cq_image_{output_token}"
            if relay:
                graph = build_relayvsr_graph(
                    option=option, source=staged, seed=actual_seed, image=True,
                    output_token=output_token,
                )
            elif cq_image:
                graph = self.services.build_cq_image_enhance_graph(
                    source_image=staged, seed=actual_seed,
                    target_width=target_width, target_height=target_height,
                    output_token=output_token,
                )
            else:
                graph = self.services.build_seedvr2_image_upscale_graph(
                    source_images=[("gallery", staged, scale_by)],
                    seed=actual_seed, models=models, model_choice=seedvr2_model,
                    output_token=output_token,
                )
            queued_at = time.time()
            prompt_id = self.services.submit_prompt(
                graph, str(uuid.uuid4())
            )
            yield self.gallery_media_progress_result(
                f"{family} queued · job `{prompt_id}` · seed {actual_seed}"
            )
            for (
                stage,
                completed,
                total,
                step,
                step_total,
            ) in self.services.poll_comfy_progress(prompt_id, graph):
                if step is not None and step_total:
                    progress((step, step_total), desc=stage)
                elif total:
                    progress((completed, total), desc=stage)
                yield self.gallery_media_progress_result(
                    progress_status(
                        stage,
                        started=started,
                        completed_nodes=completed,
                        total_nodes=total,
                        step=step,
                        step_total=step_total,
                        configured_steps=(8 if cq_image else 1) if step is not None else None,
                        detail=f"{family} job `{prompt_id}`",
                    )
                )
            history = self.services.wait_for_history(prompt_id)
            result = self.services.resolve_seedvr2_input_upscale_outputs(
                history, queued_at, output_token, ["gallery"]
            )["gallery"]
            self.services.write_snapshot(
                result,
                {
                    "job_id": prompt_id,
                    "family": family,
                    "settings": {
                        "source": source.name,
                        "source_resolution": f"{source_width}×{source_height}",
                        "target_resolution": f"{target_width}×{target_height}",
                        "model": model_name,
                        "method": option,
                        "seed": actual_seed,
                    },
                },
            )
            progress(1, desc="Complete")
            yield self.gallery_media_processed_result(
                "Image",
                result,
                option,
                time.monotonic() - started,
                request,
            )
        except Exception as exc:
            record_failure(exc)
            yield self.gallery_media_progress_result(
                error_markdown("Layer decomposition failed" if option == LAYER_DECOMPOSITION
                               else "Image enhancement failed", exc)
            )

    def postprocess_selected_gallery_media(
        self,
        mode: str,
        selected_media: str | None,
        option: str,
        seed: int,
        seedvr2_model: str,
        ltx25_model: str,
        ltx25_prompt: str,
        force_offload: bool,
        upscale_resolution: str,
        request: gr.Request,
        progress=gr.Progress(track_tqdm=False),
        *, h3_refinement=None,
    ):
        """Dispatch gallery enhancement according to the active media library."""
        media_mode = self.gallery_media_mode(mode)
        if media_mode == "Audio":
            yield self.gallery_media_progress_result(
                "Audio gallery outputs are available for playback and download."
            )
            return
        if media_mode == "Image":
            creativity = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY
            if option in KANDINSKY_IMAGESR_OPTIONS and str(ltx25_prompt or "").strip().isdigit():
                creativity = int(str(ltx25_prompt).strip())
            temperature = UNLIMITED_SVG_DEFAULT_TEMPERATURE
            if option == UNLIMITED_SVG and str(ltx25_prompt or "").strip():
                temperature = validate_unlimited_svg_temperature(str(ltx25_prompt).strip())
            yield from self.postprocess_selected_gallery_image(
                selected_media,
                option,
                seed,
                seedvr2_model,
                force_offload,
                upscale_resolution,
                request,
                progress,
                creativity=creativity,
                temperature=temperature,
                layer_settings=ltx25_prompt if option == LAYER_DECOMPOSITION else "",
            )
            return
        yield from self._postprocess_selected_video(
            selected_media,
            option,
            seed,
            seedvr2_model,
            ltx25_model,
            ltx25_prompt,
            force_offload,
            upscale_resolution,
            request,
            progress,
            h3_refinement=h3_refinement,
        )

    _UNCHECKED_LAYER_REVISION = object()

    def _delete_generated_media(
        self, selected_media, mode, *, expected_layer_revision=_UNCHECKED_LAYER_REVISION
    ):
        """Delete only managed outputs and retire their catalog entries immediately."""
        store = gallery_store
        runtime = self.services._runtime_config()
        media = {
            "Video": store.managed_video_path,
            "Image": store.managed_image_path,
            "Audio": store.managed_audio_path,
        }[mode](selected_media, runtime=runtime)
        thumbnail = {
            "Video": store.gallery_thumbnail_path,
            "Image": store.gallery_image_thumbnail_path,
            "Audio": store.gallery_audio_thumbnail_path,
        }[mode](media, runtime=runtime)
        placeholder = store.gallery_placeholder_path(media, kind=mode, runtime=runtime)
        with project_lock:
            if (
                mode == "Image"
                and expected_layer_revision is not self._UNCHECKED_LAYER_REVISION
                and layer_project_revision(media) != expected_layer_revision
            ):
                raise H3Error("The layer project changed. Review the deletion again.")
            media.unlink()
            # Retire the catalog entry even if removing a sidecar fails.
            self.forget_gallery_metadata(media)
            if mode == "Image":
                layer_project_path(media).unlink(missing_ok=True)
        snapshot_path(media).unlink(missing_ok=True)
        score_path(media).unlink(missing_ok=True)
        review_path(media).unlink(missing_ok=True)
        thumbnail.unlink(missing_ok=True)
        placeholder.unlink(missing_ok=True)
        return media.name

    def delete_selected_gallery_media(
        self,
        mode: str,
        selected_media: str | None,
        confirmed: bool,
        *,
        expected_layer_revision=_UNCHECKED_LAYER_REVISION,
    ) -> GalleryMediaMutationResult:
        media_mode = self.gallery_media_mode(mode)
        if not confirmed:
            return self.gallery_media_mutation_result(
                media_mode,
                "Confirm permanent deletion first.",
                selected_media=selected_media,
                clear_selection=False,
            )
        if not selected_media:
            return self.gallery_media_mutation_result(
                media_mode, f"Select {MEDIA_NOUNS[media_mode][0]} to delete.", clear_selection=True,
            )
        try:
            name = self._delete_generated_media(
                selected_media, media_mode, expected_layer_revision=expected_layer_revision,
            )
            message = f"Deleted `{name}`."
        except (H3Error, OSError) as exc:
            message = f"Delete failed: {exc}"
        return self.gallery_media_mutation_result(
            media_mode, message, clear_selection=True,
        )

    def empty_generated_media_gallery(
        self,
        mode: str,
        selected_media: str | None,
        confirmed: bool,
        *,
        expected_layer_revisions: dict[str, str | None] | None = None,
    ) -> GalleryMediaMutationResult:
        media_mode = self.gallery_media_mode(mode)
        if not confirmed:
            return self.gallery_media_mutation_result(
                media_mode,
                "Confirm permanent deletion first.",
                selected_media=selected_media,
                clear_selection=False,
            )
        expected_by_resolved = (
            {str(Path(path).resolve()): rev for path, rev in expected_layer_revisions.items()}
            if expected_layer_revisions is not None else None
        )
        deleted = failed = 0
        for candidate in self.list_media_paths(media_mode):
            expected = (
                expected_by_resolved.get(str(Path(candidate).resolve()), self._UNCHECKED_LAYER_REVISION)
                if expected_by_resolved is not None else self._UNCHECKED_LAYER_REVISION
            )
            try:
                self._delete_generated_media(candidate, media_mode, expected_layer_revision=expected)
                deleted += 1
            except (H3Error, OSError):
                failed += 1
        noun = MEDIA_NOUNS[media_mode][1]
        message = f"Deleted {deleted} generated {noun}{'s' if deleted != 1 else ''}."
        if failed:
            message += f" {failed} file{'s' if failed != 1 else ''} could not be deleted."
        return self.gallery_media_mutation_result(
            media_mode, message, clear_selection=True,
        )

    def upscale_selected_input_images(
        self,
        selected_slots: Iterable[str],
        model_choice: str,
        seed: int,
        force_offload: bool,
        frame_width: int,
        frame_height: int,
        first_image: Any,
        last_image: Any,
        ref_image_1: Any,
        ref_image_2: Any,
        ref_image_3: Any,
        ref_image_4: Any,
        ref_image_5: Any,
        ref_image_6: Any,
        ref_image_7: Any,
        ref_image_8: Any,
        ref_image_9: Any,
        progress=gr.Progress(track_tqdm=False),
    ):
        """Upscale selected H3 stills and replace their UI values."""
        slot_labels = list(INPUT_IMAGE_UPSCALE_SLOTS)
        slot_keys = [
            "first",
            "last",
            *(f"picture_{index}" for index in range(1, MAX_REFERENCE_IMAGES + 1)),
        ]
        image_values = (
            first_image,
            last_image,
            ref_image_1,
            ref_image_2,
            ref_image_3,
            ref_image_4,
            ref_image_5,
            ref_image_6,
            ref_image_7,
            ref_image_8,
            ref_image_9,
        )
        selected = list(dict.fromkeys((str(value) for value in selected_slots or [])))
        if not selected:
            raise gr.Error("Select at least one start, end, or reference image to upscale.")
        unknown = sorted(set(selected) - set(slot_labels))
        if unknown:
            raise gr.Error("Unknown input image selection: " + ", ".join(unknown))
        values_by_label = dict(zip(slot_labels, image_values))
        keys_by_label = dict(zip(slot_labels, slot_keys))
        kandinsky = model_choice in INPUT_IMAGE_KANDINSKY_OPTIONS
        kandinsky_sources: dict[str, Path] = {}
        staged: list[tuple[str, str, float]] = []
        unchanged_results: dict[str, Path] = {}
        dimension_notes: list[str] = []
        for label in selected:
            paths = normalize_paths(values_by_label[label])
            if not paths:
                raise gr.Error(f"Upload {label} before selecting it for upscaling.")
            source_path = Path(paths[0]).resolve()
            slot_key = keys_by_label[label]
            if kandinsky:
                from PIL import Image, ImageOps

                try:
                    with Image.open(source_path) as still:
                        width, height = ImageOps.exif_transpose(still).size
                    check_kandinsky_imagesr_size(model_choice, width, height)
                except Exception as exc:
                    raise gr.Error(f"Could not prepare {label}: {exc}") from exc
                scale = KANDINSKY_IMAGESR_OPTIONS[model_choice]
                kandinsky_sources[slot_key] = source_path
                dimension_notes.append(f"{label}: {width}×{height} → {width * scale}×{height * scale}")
                continue
            try:
                source_width, source_height, dest_width, dest_height, scale_by = (
                    self.services.input_image_upscale_dimensions(
                        str(source_path), frame_width, frame_height
                    )
                )
            except Exception as exc:
                raise gr.Error(f"Could not prepare {label}: {exc}") from exc
            if scale_by > 1.0:
                staged.append(
                    (
                        slot_key,
                        self.services.stage_file(str(source_path), "input_image_upscale", reuse=True),
                        scale_by,
                    )
                )
                dimension_notes.append(
                    f"{label}: {source_width}×{source_height} → {dest_width}×{dest_height}"
                )
            else:
                unchanged_results[slot_key] = source_path
                dimension_notes.append(f"{label}: {source_width}×{source_height} unchanged")
        generated_keys = set(kandinsky_sources) | {slot_key for slot_key, _path, _scale in staged}
        results = dict(unchanged_results)
        try:
            if kandinsky:
                if self.services.run_kandinsky_imagesr is None:
                    raise H3Error("Kandinsky ImageSR 2.0 worker is not configured.")
                output_dir = self._runtime().output_dir / "h3" / "input_upscale"
                output_dir.mkdir(parents=True, exist_ok=True)
                output_token = uuid.uuid4().hex
                for index, (slot_key, source_path) in enumerate(kandinsky_sources.items()):
                    check_cancelled()
                    progress((index, len(kandinsky_sources)), desc=f"Upscaling inputs with {model_choice}")
                    output = output_dir / f"kandinsky_imagesr_{output_token}_{slot_key}.png"
                    self.services.run_kandinsky_imagesr(
                        input_path=source_path,
                        output_path=output,
                        upscale_factor=KANDINSKY_IMAGESR_OPTIONS[model_choice],
                        creativity=KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
                        force_offload=bool(force_offload) and index == 0,
                    )
                    results[slot_key] = output
            elif staged:
                actual_seed = random.randrange(0, 2**63 - 1) if int(seed) < 0 else int(seed)
                progress(0, desc="Checking SeedVR2 input upscaler")
                available = set(self.services.object_info())
                missing = required_seedvr2_image_upscale_nodes() - available
                if missing:
                    raise H3Error(
                        "SeedVR2 input upscaling requires current ComfyUI nodes: "
                        + ", ".join(sorted(missing))
                    )
                models = self.services.load_model_config()
                self.services.ensure_seedvr2_upscale_models(models, model_choice)
                if force_offload:
                    progress(0, desc="Unloading resident models")
                    self.services.unload_comfy_models()
                output_token = uuid.uuid4().hex
                graph = self.services.build_seedvr2_image_upscale_graph(
                    source_images=staged,
                    seed=actual_seed,
                    models=models,
                    model_choice=model_choice,
                    output_token=output_token,
                )
                client_id = str(uuid.uuid4())
                queued_at = time.time()
                prompt_id = self.services.submit_prompt(graph, client_id)
                for stage, completed, total, step, step_total in self.services.poll_comfy_progress(
                    prompt_id, graph
                ):
                    if step is not None and step_total:
                        progress((step, step_total), desc=f"Upscaling inputs: {stage}")
                    elif total:
                        progress((completed, total), desc=f"Upscaling inputs: {stage}")
                history = self.services.wait_for_history(prompt_id)
                results.update(
                    self.services.resolve_seedvr2_input_upscale_outputs(
                        history, queued_at, output_token, generated_keys
                    )
                )
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(f"Input image upscaling failed: {exc}") from exc
        component_updates: list[Any] = []
        downloads: list[str] = []
        for slot_key in slot_keys:
            if slot_key in generated_keys:
                path = str(results[slot_key])
                component_updates.append(gr.update(value=path))
            else:
                component_updates.append(gr.update())
            if slot_key in results:
                downloads.append(str(results[slot_key]))
        progress(1, desc="Input images ready")
        summary = (
            f"Upscaled {len(kandinsky_sources)} selected inputs with {model_choice}."
            if kandinsky else
            f"Fit selected images into a {int(frame_width)}×{int(frame_height)} frame: {len(staged)} upscaled with "
            f"SeedVR2 {model_choice}, {len(unchanged_results)} already large enough. Aspect ratios were preserved."
        ) + "\n\n" + "  \n".join(dimension_notes)
        return (*component_updates, downloads, summary)
