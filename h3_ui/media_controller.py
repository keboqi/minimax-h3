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
from h3_app.unlimited_svg import validate_unlimited_svg_temperature
from h3_app.workflows.kandinsky_imagesr import check_kandinsky_imagesr_size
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
    run_unlimited_svg: Callable[..., Any] | None = None
    run_kandinsky3d: Callable[..., Any] | None = None


from .media.finishing import MediaFinishingMixin


class MediaController(MediaFinishingMixin):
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
            expected_kind = "All" if mode == "All" else self.gallery_media_mode(mode)
            if paths.kind != expected_kind:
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
            kind = {"All": "media items", "Video": "videos", "Image": "images", "Audio": "audio files"}[paths.kind]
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
        media.with_name(f"{media.name}.preview").unlink(missing_ok=True)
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
