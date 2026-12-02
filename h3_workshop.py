"""Prism Workshop: full Prism Studio UI/UX plus Models manager on CPU without ComfyUI or a GPU."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from threading import RLock
from functools import partial

from h3_models import (
    DEFAULT_LTX25_MODEL,
    DEFAULT_MUSIC3_MODEL,
    DEFAULT_QWEN_IMAGE21_MODEL,
    DEFAULT_QWEN_IMAGE21_TEXT_ENCODER,
    DEFAULT_YUE2_MODEL,
    LTX25_ICLORA_MODEL_KEYS,
    LTX25_MODEL_CHOICES,
    LTX25_SHARED_MODEL_KEYS,
    MODEL_SPECS,
    MUSIC3_MODEL_CHOICES,
    MUSIC3_SHARED_MODEL_KEYS,
    PRELOAD_MODEL_KEYS,
    QWEN_IMAGE21_MODEL_CHOICES,
    QWEN_IMAGE21_TEXT_ENCODER_CHOICES,
    RECAVSR_MODEL_KEYS,
    DEFAULT_FIBO2_PRECISION,
    DEFAULT_MOSS_IMAGE_MODEL,
    FIBO2_MODEL_CHOICES,
    FIBO2_TEXT_ENCODERS,
    DEFAULT_MOSS_IMAGE_TEXT_ENCODER,
    DEFAULT_MOSS_IMAGE_VAE,
    MOSS_IMAGE_MODEL_CHOICES,
    MOSS_IMAGE_TEXT_ENCODER_CHOICES,
    MOSS_IMAGE_TURBO_MODES,
    MOSS_IMAGE_VAE_CHOICES,
    YUE2_MODEL_CHOICES,
    build_model_config,
    model_file_matches_manifest,
    model_manifest_key,
    model_manifest_lock,
    read_json,
    sync_models,
    write_json_atomic,
)


AUDIO_TOOLS_FAMILY = "Qwen VoiceDesign / Stable Audio"


@dataclass(frozen=True)
class SnapshotSpec:
    """A whole Hugging Face repository that its runtime downloads on first use."""

    family: str
    repo_id: str
    description: str
    # Each callable takes the models root, so the manager and runtime share one layout.
    path: Callable[[Path], Path]
    ready: Callable[[Path], bool]
    download: Callable[[Path], None]


def _audio_tools_path(model: str, root: Path) -> Path:
    from h3_app import audio_tools_worker

    if model == "voice_design":
        return audio_tools_worker.voice_design_cache(root)
    return audio_tools_worker.stable_audio_dir(root)


def _audio_tools_ready(model: str, root: Path) -> bool:
    from h3_app import audio_tools_worker

    return audio_tools_worker.weights_ready(model, root)


def _audio_tools_download(model: str, root: Path) -> None:
    from h3_app import audio_tools_worker

    # Stable Audio is gated; huggingface_hub reads HF_TOKEN from the Modal Secret.
    audio_tools_worker.download(model, str(root))


def _drama3_settings(root: Path, checkpoint: str = "fp8"):
    from h3_app.drama3.serving.server import ServerSettings

    # Match the GPU endpoint's H3_DRAMA3_SGLANG_MODELS and H3_DRAMA3_SGLANG_DATA.
    return ServerSettings(venv=Path(), data_dir=root.parent / "drama3-serving",
                          model_root=root / "drama3_serving", checkpoint=checkpoint)


def _drama3_path(checkpoint: str, root: Path) -> Path:
    return _drama3_settings(root, checkpoint).model_dir


def _drama3_ready(checkpoint: str, root: Path) -> bool:
    return (_drama3_path(checkpoint, root) / ".h3-complete").is_file()


def _drama3_download(checkpoint: str, root: Path) -> None:
    from h3_app.drama3.serving.server import ensure_model

    ensure_model(_drama3_settings(root, checkpoint), token=os.environ.get("HF_TOKEN"),
                 log=lambda message: print(f"[workshop] {message}", flush=True))


def _drama3_spec(checkpoint: str, description: str) -> SnapshotSpec:
    from h3_app.drama3.serving.server import CHECKPOINTS

    pin = CHECKPOINTS[checkpoint]
    return SnapshotSpec(
        "Drama 3", pin.repo, f"{description} (~{pin.download_gb:.0f} GB)",
        partial(_drama3_path, checkpoint), partial(_drama3_ready, checkpoint),
        partial(_drama3_download, checkpoint),
    )


def _snapshot_specs() -> dict[str, SnapshotSpec]:
    return {
        "drama3_sglang_checkpoint": _drama3_spec("fp8", "Drama 3 official FP8 checkpoint for SGLang-Omni"),
        "drama3_sglang_int4": _drama3_spec(
            "int4", "Drama 3 official int4 checkpoint (H3_DRAMA3_SGLANG_CHECKPOINT=int4)",
        ),
        "qwen_voice_design": SnapshotSpec(
            AUDIO_TOOLS_FAMILY, "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen3-TTS VoiceDesign",
            partial(_audio_tools_path, "voice_design"), partial(_audio_tools_ready, "voice_design"),
            partial(_audio_tools_download, "voice_design"),
        ),
        "stable_audio3_medium": SnapshotSpec(
            AUDIO_TOOLS_FAMILY, "stabilityai/stable-audio-3-medium", "Stable Audio 3 Medium (gated)",
            partial(_audio_tools_path, "stable_audio"), partial(_audio_tools_ready, "stable_audio"),
            partial(_audio_tools_download, "stable_audio"),
        ),
    }


SNAPSHOT_SPECS = _snapshot_specs()


def _directory_size(path: Path) -> int:
    """Count regular files once; the Hugging Face cache links snapshots to blobs."""
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            file = os.path.join(folder, name)
            if not os.path.islink(file):
                total += os.path.getsize(file)
    return total


def _catalog_location(key: str, root: Path = Path("models")) -> tuple[str, str]:
    """Folder and file (or repository directory) shown for one catalog entry."""
    if key in MODEL_SPECS:
        return MODEL_SPECS[key].folder, MODEL_SPECS[key].local_name
    relative = SNAPSHOT_SPECS[key].path(root).relative_to(root)
    folder = relative.parent.as_posix()
    return ("" if folder == "." else folder), relative.name + "/"


def catalog_groups() -> dict[str, tuple[str, ...]]:
    """Group every model and its adapters under the family that uses them."""
    prefixes = {
        "MiniMax H3": (),
        "Qwen Image 2.1": ("qwen_image21_",),
        "LTX 2.5": ("ltx25_",),
        "Music 3": ("music3_",),
        "YuE2": ("yue2_",),
        "FLUX 3 Image Klein": ("flux3_",),
        "MOSS-Image": ("moss_image_",),
        "Fibo 2.0": ("fibo2_",),
        "Drama 3": ("drama3_",),
        "Breeze-TTS-2": ("breeze_tts2_",),
        AUDIO_TOOLS_FAMILY: (),
        "SeedVR2": ("seedvr2_",),
    }
    groups = {family: [] for family in prefixes}
    for key in MODEL_SPECS:
        family = next(
            (name for name, starts in prefixes.items() if starts and key.startswith(starts)),
            "MiniMax H3",
        )
        groups[family].append(key)
    for key, spec in SNAPSHOT_SPECS.items():
        groups[spec.family].append(key)
    return {family: tuple(keys) for family, keys in groups.items()}


def grouped_inventory(rows) -> list[list]:
    by_key = {row[0]: row for row in rows}
    return [[by_key[key] for key in keys if key in by_key]
            for keys in catalog_groups().values()]


def select_catalog(family: str, selected) -> list[str]:
    return list(dict.fromkeys([*(selected or []), *catalog_groups()[family]]))


def model_presets() -> dict[str, tuple[str, ...]]:
    qwen = (
        QWEN_IMAGE21_MODEL_CHOICES[DEFAULT_QWEN_IMAGE21_MODEL],
        QWEN_IMAGE21_TEXT_ENCODER_CHOICES[DEFAULT_QWEN_IMAGE21_TEXT_ENCODER],
        "qwen_image21_vae",
    )
    ltx = (LTX25_MODEL_CHOICES[DEFAULT_LTX25_MODEL], *LTX25_SHARED_MODEL_KEYS)
    moss = (
        MOSS_IMAGE_MODEL_CHOICES[DEFAULT_MOSS_IMAGE_MODEL],
        MOSS_IMAGE_TEXT_ENCODER_CHOICES[DEFAULT_MOSS_IMAGE_TEXT_ENCODER],
        MOSS_IMAGE_VAE_CHOICES[DEFAULT_MOSS_IMAGE_VAE],
    )
    fibo = (FIBO2_MODEL_CHOICES["Dev"][DEFAULT_FIBO2_PRECISION], FIBO2_TEXT_ENCODERS["generate"], "flux3_vae")
    return {
        "MiniMax H3 defaults": tuple(dict.fromkeys((
            *PRELOAD_MODEL_KEYS, "turbo_lora", "turbo_fusion_8step_full_lora",
            "video_vae_int8", "semantic_bridge_v1", *RECAVSR_MODEL_KEYS,
        ))),
        "Qwen Image 2.1 defaults": qwen,
        "Qwen Image 2.1 + Turbo LoRAs": (
            *qwen, "qwen_image21_official_turbo_lora",
            "qwen_image21_lightning_lora",
            "qwen_image21_pruna_v02_lora", "qwen_image21_pruna_v02_upsampled_lora",
            "qwen_image21_pruna_v01_5_lora", "qwen_image21_pruna_v01_8_lora",
            "qwen_image21_viggle_v02_lora", "qwen_image21_viggle_v03_lora",
        ),
        "LTX 2.5 defaults": ltx,
        "LTX 2.5 + IC-LoRAs": (*ltx, *LTX25_ICLORA_MODEL_KEYS),
        "Music 3 defaults": (
            MUSIC3_MODEL_CHOICES[DEFAULT_MUSIC3_MODEL], *MUSIC3_SHARED_MODEL_KEYS,
        ),
        "YuE2 defaults": (YUE2_MODEL_CHOICES[DEFAULT_YUE2_MODEL],),
        "FLUX 3 defaults": ("flux3_nvfp4", "flux3_text_encoder", "flux3_vae", "flux3_upsampler"),
        "MOSS-Image defaults": moss,
        "MOSS-Image + Turbo LoRAs": (
            *moss, *dict.fromkeys(key for key, _steps in MOSS_IMAGE_TURBO_MODES.values()),
        ),
        "Fibo 2.0 defaults": fibo,
        "Fibo 2.0 + editing": (
            *fibo, FIBO2_MODEL_CHOICES["Edit Turbo"][DEFAULT_FIBO2_PRECISION], FIBO2_TEXT_ENCODERS["edit"],
        ),
        "Drama 3 SGLang-Omni checkpoint": ("drama3_sglang_checkpoint",),
        "Drama 3 SGLang-Omni int4 checkpoint": ("drama3_sglang_int4",),
        "Drama 3 ComfyUI (FP8 + codec)": ("drama3_comfy_fp8", "drama3_comfy_codec"),
        "Drama 3 ComfyUI (W4A8 + codec)": ("drama3_comfy_w4a8", "drama3_comfy_codec"),
        "Qwen VoiceDesign + Stable Audio": ("qwen_voice_design", "stable_audio3_medium"),
    }


def preset_selection(names) -> list[str]:
    presets = model_presets()
    return list(dict.fromkeys(key for name in (names or []) for key in presets[name]))


class ModelManager:
    def __init__(self, data: Path, volume):
        self.data = Path(data)
        self.root = self.data / "models"
        self.manifest = self.data / "h3_model_manifest.json"
        self.config = self.data / "h3_models.json"
        self.volume = volume
        # One model operation at a time; each commits what it changed.
        self.lock = RLock()

    def _keys(self, keys) -> tuple[str, ...]:
        selected = tuple(dict.fromkeys(keys or []))
        unknown = set(selected) - MODEL_SPECS.keys() - SNAPSHOT_SPECS.keys()
        if unknown:
            raise ValueError("Unknown models: " + ", ".join(sorted(unknown)))
        # Some profiles refer to the same physical checkpoint. Manage it once.
        unique = {}
        for key in selected:
            unique.setdefault(model_manifest_key(MODEL_SPECS[key]) if key in MODEL_SPECS else key, key)
        return tuple(unique.values())

    def _path(self, key: str) -> Path:
        if key in SNAPSHOT_SPECS:
            path = SNAPSHOT_SPECS[key].path(self.root)
            resolved, root = path.resolve(), self.root.resolve()
            # A repository directory is removed recursively, so never the root itself.
            if resolved == root or not resolved.is_relative_to(root):
                raise ValueError("Model path escapes the models directory")
            return path
        spec = MODEL_SPECS[key]
        path = self.root / spec.folder / spec.local_name
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Model path escapes the models directory")
        return path

    def _inventory(self):
        manifest = read_json(self.manifest, {"files": {}})
        if not isinstance(manifest, dict):
            manifest = {"files": {}}
        rows = []
        for key, spec in MODEL_SPECS.items():
            path = self._path(key)
            exists = path.is_file()
            ready = model_file_matches_manifest(self.root, manifest, spec)
            rows.append([
                key, spec.folder, spec.local_name,
                "Installed" if ready else "Unverified / incomplete" if exists else "Missing",
                round(path.stat().st_size / 1024**3, 3) if exists else 0,
                spec.repo_id,
            ])
        for key, spec in SNAPSHOT_SPECS.items():
            path = self._path(key)
            exists = path.is_dir()
            folder, name = _catalog_location(key, self.root)
            rows.append([
                key, folder, name,
                "Installed" if spec.ready(self.root) else "Unverified / incomplete" if exists else "Missing",
                round(_directory_size(path) / 1024**3, 3) if exists else 0,
                spec.repo_id,
            ])
        return rows

    def refresh(self):
        with self.lock:
            return self._inventory()

    def download(self, keys, progress=lambda *_args, **_kwargs: None):
        selected = self._keys(keys)
        with self.lock:
            if not selected:
                return "Select models to download.", self._inventory()
            for key in selected:
                self._path(key)
            failures = []
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                write_json_atomic(self.config, build_model_config(self.manifest.name))
                self.volume.commit()
                for index, key in enumerate(selected):
                    progress(index / len(selected), desc=f"Checking / downloading {key}")
                    try:
                        if key in SNAPSHOT_SPECS:
                            # The runtime's own downloader keeps its layout and completion marker.
                            SNAPSHOT_SPECS[key].download(self.root)
                        else:
                            # One worker keeps resource use modest on default CPU/RAM.
                            # Each file retains the shared resumable/version-aware logic.
                            sync_models(
                                root=self.root, manifest_path=self.manifest,
                                model_keys=(key,), download_workers=1, metadata_workers=1,
                                log_prefix="[workshop]",
                            )
                    except Exception as exc:
                        failures.append(f"{key}: {exc}")
                    # Completed files survive a later timeout or container stop.
                    self.volume.commit()
            finally:
                # Preserve successful files even if another download failed.
                self.volume.commit()
            progress(1, desc="Batch complete")
            status = f"Batch complete: {len(selected) - len(failures)}/{len(selected)} files ready."
            if failures:
                status += "\n\nFailed (select and retry):\n" + "\n".join(failures)
            return status, self._inventory()

    def remove(self, keys, confirmed):
        selected = self._keys(keys)
        with self.lock:
            if not selected or not confirmed:
                return "Select models and confirm removal first.", self._inventory()
            # Validate every destination before changing any files.
            paths = [(key, self._path(key)) for key in selected]
            with model_manifest_lock(self.manifest):
                manifest = read_json(self.manifest, {"schema_version": 1, "files": {}})
                if not isinstance(manifest, dict):
                    manifest = {"schema_version": 1, "files": {}}
                if not isinstance(manifest.get("files"), dict):
                    manifest["files"] = {}
                try:
                    for key, path in paths:
                        if key in SNAPSHOT_SPECS:
                            # Repository snapshots are tracked by their own markers.
                            if path.is_dir():
                                shutil.rmtree(path)
                            continue
                        path.unlink(missing_ok=True)
                        # Forget a file only after it is really gone.
                        manifest["files"].pop(model_manifest_key(MODEL_SPECS[key]), None)
                finally:
                    write_json_atomic(self.manifest, manifest)
                    # Persist whatever was removed, even after a mid-batch error.
                    self.volume.commit()
            return f"Removed {len(selected)} selected model files.", self._inventory()


TITLE = "Prism Workshop"


def build_ui(manager: ModelManager | None, media=None, *, commit_workspace_import: bool = True):
    """Full Prism Studio UI on CPU, plus the Models tab when ``manager`` is given."""
    from h3_ui import application as studio_app

    runtime, store = media if media is not None else (None, None)
    build_models = (lambda ui: _build_models(ui, manager)) if manager is not None else None
    on_import = (
        manager.volume.commit
        if commit_workspace_import and manager is not None and manager.volume is not None
        else None
    )
    ui = studio_app.build_ui(
        runtime=runtime, store=store, build_models=build_models, on_workspace_import=on_import,
    )
    return ui.queue(default_concurrency_limit=1, max_size=8)


def _build_models(ui, manager: ModelManager):
    import gradio as gr

    groups = catalog_groups()
    choices = [
        (f"{family} · {' / '.join(filter(None, _catalog_location(key, manager.root)))} ({key})", key)
        for family, keys in groups.items() for key in keys
    ]
    gr.Markdown(
        "## Models\n"
        "Prepare models and LoRAs on CPU before opening a GPU Studio endpoint. "
        "Files are saved to the shared Modal volume. Gated models require accepting "
        "their Hugging Face licenses and a valid HF_TOKEN in the Modal Secret.\n\n"
        "Stop the GPU endpoints before downloading or removing models, or before changing "
        "shared media or projects; start them again afterwards so they see the latest files."
    )
    presets = gr.Dropdown(
        list(model_presets()), label="Presets", multiselect=True,
        value=["MiniMax H3 defaults"],
    )
    apply = gr.Button("Select preset models")
    selected = gr.Dropdown(
        choices, label="Models / LoRAs to manage", multiselect=True,
        value=preset_selection(["MiniMax H3 defaults"]),
        elem_id="model-selection",
    )
    with gr.Row():
        download = gr.Button("Download / update selected", variant="primary")
        refresh = gr.Button("Refresh inventory")
        select_installed = gr.Button("Select installed files")
        clear = gr.Button("Clear selection")
    with gr.Row():
        confirm = gr.Checkbox(label="Confirm deletion of selected files", value=False)
        remove = gr.Button("Remove selected", variant="stop")
    status = gr.Textbox(label="Batch status", interactive=False, lines=5)
    gr.Markdown("## Model catalog\nBrowse checkpoints, encoders, VAEs, and LoRAs by model family.")
    inventories = []
    family_buttons = []
    with gr.Tabs():
        for family, keys in groups.items():
            with gr.Tab(family):
                gr.Markdown(f"**{len(keys)} catalog entries**")
                family_buttons.append((family, gr.Button(f"Select all {family} models")))
                inventories.append(gr.Dataframe(
                    headers=["Key", "Folder", "File", "Status", "Size (GiB)", "Hugging Face repository"],
                    datatype=["str", "str", "str", "str", "number", "str"],
                    interactive=False, label=f"{family} inventory",
                ))

    def refresh_catalog():
        return grouped_inventory(manager.refresh())

    def download_selected(keys, progress=gr.Progress(track_tqdm=True)):
        message, rows = manager.download(keys, progress)
        return message, *grouped_inventory(rows)

    def remove_selected(keys, confirmed):
        message, rows = manager.remove(keys, confirmed)
        return message, *grouped_inventory(rows), False

    # Every volume operation shares a queue as well as the process lock.
    operation = dict(concurrency_id="model-volume", concurrency_limit=1)
    apply.click(preset_selection, presets, selected)
    clear.click(lambda: [], outputs=selected)
    for family, button in family_buttons:
        button.click(partial(select_catalog, family), selected, selected)
    download.click(download_selected, selected, [status, *inventories], **operation)
    remove.click(remove_selected, [selected, confirm], [status, *inventories, confirm], **operation)
    refresh.click(refresh_catalog, outputs=inventories, **operation)
    select_installed.click(
        lambda: [row[0] for row in manager.refresh() if row[3] != "Missing"],
        outputs=selected, **operation,
    )
    ui.load(refresh_catalog, outputs=inventories, **operation)


def _install_dubbing_reload(app, queue, volume) -> None:
    """Refresh the Modal mount while no Workshop request or task is using it."""
    from asyncio import Event, wait_for
    from logging import getLogger

    from fastapi import HTTPException
    from starlette.concurrency import run_in_threadpool

    from h3_app.workspace_activity import idle_workspace

    active_requests = 0
    drained = Event()
    drained.set()
    ready = Event()
    ready.set()
    busy = "Workshop is using the shared volume. Try refreshing when the current work finishes."

    class VolumeRequests:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            nonlocal active_requests
            if scope["type"] not in ("http", "websocket"):
                return await self.app(scope, receive, send)
            await ready.wait()
            path = scope.get("path", "")
            # The queue relay can keep an idle heartbeat or spare socket open for
            # the life of the page. Queued work is checked separately below.
            if (scope["type"] == "websocket" or scope.get("method") == "GET") and (
                path == "/gradio_api/queue/data" or path.startswith("/gradio_api/heartbeat/")
            ):
                return await self.app(scope, receive, send)
            active_requests += 1
            if active_requests > 1:
                drained.clear()
            try:
                await self.app(scope, receive, send)
            finally:
                active_requests -= 1
                if active_requests <= 1:
                    drained.set()

    def reload_if_idle():
        with idle_workspace() as idle:
            if not idle:
                raise HTTPException(status_code=409, detail=busy)
            try:
                volume.reload()
            except Exception as exc:
                getLogger(__name__).warning("Shared volume reload failed", exc_info=True)
                raise HTTPException(
                    status_code=503, detail="Could not reload the shared volume. Try refreshing again."
                ) from exc

    @app.post("/dubbing/api/reload-volume", include_in_schema=False)
    async def reload_volume():
        if not ready.is_set() or len(queue) or any(queue.active_jobs):
            raise HTTPException(status_code=409, detail=busy)
        ready.clear()
        try:
            try:
                await wait_for(drained.wait(), timeout=2)
            except TimeoutError as exc:
                raise HTTPException(status_code=409, detail=busy) from exc
            # A request completing during the drain may have submitted work.
            if len(queue) or any(queue.active_jobs):
                raise HTTPException(status_code=409, detail=busy)
            await run_in_threadpool(reload_if_idle)
        finally:
            ready.set()
        return {"reloaded": True}

    app.state.dubbing_volume_reload = True
    app.add_middleware(VolumeRequests)


def _server(ui, runtime, *, host: str, port: int, volume=None):
    """The main application's file routes around ``ui``, without ComfyUI."""
    import uvicorn

    from h3_app import server as server_routes
    from h3_app.catalog import (
        AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, LTX25_WORKFLOWS, UVICORN_WEBSOCKET_OPTIONS, VIDEO_EXTENSIONS,
    )
    from h3_ui.styles import H3_SETUP_CSS, H3_WORKSPACE_CSS

    if volume is not None:
        ui.h3_routes = (*ui.h3_routes, partial(_install_dubbing_reload, queue=ui._queue, volume=volume))
    app = server_routes.build_server(
        ui,
        [str(runtime.output_dir.resolve()), str(runtime.outputs_dir.resolve())],
        server_routes.ServerConfig(
            # No ComfyUI runs here; its proxy routes report it as unavailable.
            runtime.comfy_url, runtime.output_dir, runtime.outputs_dir, LTX25_WORKFLOWS,
            runtime.workflow_dir, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS,
            AUDIO_EXTENSIONS, H3_SETUP_CSS + H3_WORKSPACE_CSS, runtime.gallery_thumbnails_dir,
        ),
    )
    return uvicorn.Server(uvicorn.Config(
        app, host=host, port=port, log_level="warning",
        proxy_headers=True, forwarded_allow_ips="*", **UVICORN_WEBSOCKET_OPTIONS,
    ))


def link_studio_media(runtime) -> None:
    """Resolve Studio's saved absolute media paths in the CPU-only Workshop too.

    Studio links ComfyUI's input/output to the shared volume. Saved projects and
    provenance can retain those aliases, even though Workshop installs no ComfyUI.
    Never replace an existing directory or a link to another location.
    """
    for name, shared in (("input", runtime.input_dir), ("output", runtime.output_dir)):
        alias = runtime.comfy_dir / name
        shared = Path(shared).resolve()
        if alias.resolve() == shared:
            continue
        if alias.exists() or alias.is_symlink():
            raise RuntimeError(f"Workshop media path {alias} already exists and does not point to {shared}.")
        shared.mkdir(parents=True, exist_ok=True)
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(shared, target_is_directory=True)


def _start_private_project_transfer(runtime, store, on_imported=None):
    if not (os.getenv("tailscale_persistent") or os.getenv("TAILSCALE_PERSISTENT")):
        return

    from fastapi import FastAPI
    from h3_app.project_transfer.tailscale import start_workshop
    from h3_ui.project_transfer import install_project_transfer_routes

    private_app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    install_project_transfer_routes(
        private_app, store=store, runtime_config=lambda: runtime,
        on_imported=on_imported, private_workshop=True,
    )
    start_workshop(private_app, store.database.parent / "tailscale-workshop.state", on_ready=on_imported)


def serve(data: Path, volume, *, port: int, script_dir: Path, workspace_data: Path | None = None) -> None:
    """Serve the full CPU Studio UI and model manager on the shared Modal volume, without ComfyUI."""
    import threading
    from dataclasses import replace

    from h3_app.workspace_store import WorkspaceStore
    from h3_ui.media_console import media_runtime

    os.environ["H3_CPU_ONLY"] = "1"
    manager = ModelManager(data, volume)
    runtime = media_runtime(data, script_dir)
    if workspace_data is not None:
        workspace_data = workspace_data.resolve()
        if workspace_data.is_relative_to(Path(data).resolve()) or Path(data).resolve().is_relative_to(workspace_data):
            raise ValueError("The local Workshop workspace must be separate from the deployment volume.")
        runtime = replace(
            runtime,
            input_root=workspace_data / "input",
            output_root=workspace_data / "output",
            outputs_dir=workspace_data / "output",
        )
        os.environ["GRADIO_OUTPUT_DIR"] = str(runtime.outputs_dir)
        os.environ["H3_WORKSPACE_DIR"] = str(workspace_data / "h3-workspace")
        os.environ.pop("H3_MODAL_COMMIT_VOLUME", None)
    for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    link_studio_media(runtime)
    store = WorkspaceStore((workspace_data or Path(data)) / "h3-workspace")
    ui = build_ui(manager, (runtime, store), commit_workspace_import=workspace_data is None)
    volume.commit()
    if workspace_data is None:
        _start_private_project_transfer(runtime, store, volume.commit)
    server = _server(ui, runtime, host="0.0.0.0", port=port, volume=volume if workspace_data is None else None)
    threading.Thread(target=server.run, name="workshop", daemon=True).start()


def main() -> None:
    """Serve the full CPU Studio UI on Colab/local without models or ComfyUI.

    Uses the Studio's folders and workspace store (run_h3.sh exports COMFY_DIR and
    GRADIO_OUTPUT_DIR), and the same Gradio Share / Cloudflare public URL settings.
    """
    import threading

    from gradio import networking as gradio_networking

    from h3_app.config import RuntimeConfig
    from h3_app.public_url import launch_cloudflare, public_url_settings, start_gradio_share, stop_cloudflare
    from h3_app.workspace_store import default_store

    previous_cpu_only = os.environ.get("H3_CPU_ONLY")
    os.environ["H3_CPU_ONLY"] = "1"
    try:
        script_dir = Path(__file__).resolve().parent
        runtime = RuntimeConfig.from_environment(script_dir)
        for folder in (runtime.input_dir, runtime.output_dir, runtime.outputs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        store = default_store(runtime.outputs_dir)
        ui = build_ui(None, (runtime, store))
        _start_private_project_transfer(runtime, store)
        port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
        server = _server(ui, runtime, host=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"), port=port)
        cloudflare_enabled, share_enabled = public_url_settings()
        cache_dir = script_dir / ".cache" / "cloudflared"
        stopped = threading.Event()
        tunnel = None

        def publish():
            nonlocal tunnel
            while not server.started:
                if stopped.wait(0.1):
                    return
            print(f"[workshop] {TITLE} is ready at http://127.0.0.1:{port}", flush=True)
            if cloudflare_enabled:
                tunnel = launch_cloudflare(port, cache_dir=cache_dir)
            if share_enabled and not stopped.is_set():
                share_url = start_gradio_share(
                    lambda: gradio_networking.setup_tunnel(
                        local_host="127.0.0.1", local_port=port, share_token=ui.share_token,
                        share_server_address=getattr(ui, "share_server_address", None),
                        share_server_tls_certificate=getattr(ui, "share_server_tls_certificate", None),
                    ),
                    stop=stopped,
                )
                if share_url is None and tunnel is None and not stopped.is_set():
                    print("[workshop] Gradio Share is unavailable; opening a Cloudflare URL instead", flush=True)
                    tunnel = launch_cloudflare(port, cache_dir=cache_dir)

        publisher = threading.Thread(target=publish, name="workshop-public-url", daemon=True)
        publisher.start()
        try:
            # uvicorn handles SIGINT/SIGTERM in the main thread and returns on shutdown.
            server.run()
        finally:
            stopped.set()
            publisher.join()
            stop_cloudflare(tunnel)
    finally:
        if previous_cpu_only is None:
            os.environ.pop("H3_CPU_ONLY", None)
        else:
            os.environ["H3_CPU_ONLY"] = previous_cpu_only


if __name__ == "__main__":
    main()
