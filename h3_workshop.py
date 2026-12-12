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
    DEFAULT_IDEOGRAM46_MODEL,
    DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    DEFAULT_MOSS_IMAGE_MODEL,
    FIBO2_MODEL_CHOICES,
    FIBO2_TEXT_ENCODERS,
    IDEOGRAM46_MODEL_CHOICES,
    IDEOGRAM46_TEXT_ENCODER_CHOICES,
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
from h3_model_catalog import (
    MING_IMAGE_LAYER_MODEL_KEYS,
    MING_IMAGE_MODEL_KEYS,
    NEMOTRON_IMAGE_MODEL_KEYS,
    SOUNDSTAGE_DEPTH_MODEL_KEYS,
    SOUNDSTAGE_DEPTH_FOCAL_KEY,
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


def _haru_path(checkpoint: str, root: Path) -> Path:
    from h3_app.podcast import haru_serving

    _, folder, _ = haru_serving.HARU_CHECKPOINTS[checkpoint]
    return root / "haru_serving" / folder


def _haru_ready(checkpoint: str, root: Path) -> bool:
    from h3_app.podcast import haru_serving

    return (_haru_path(checkpoint, root) / haru_serving.HARU_COMPLETE_MARKER).is_file()


def _haru_download(checkpoint: str, root: Path) -> None:
    from h3_app.podcast import haru_serving

    haru_serving.ensure_haru_checkpoint_local(
        checkpoint,
        root,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _haru_spec(checkpoint: str, description: str) -> SnapshotSpec:
    from h3_app.podcast import haru_serving

    repo_id, _folder, gb = haru_serving.HARU_CHECKPOINTS[checkpoint]
    return SnapshotSpec(
        "Podcast (Haru)",
        repo_id,
        f"{description} (~{gb:.0f} GB)",
        partial(_haru_path, checkpoint),
        partial(_haru_ready, checkpoint),
        partial(_haru_download, checkpoint),
    )


def _vidu_s3_path(task: str, variant: str, root: Path) -> Path:
    from h3_app import vidu_s3

    return vidu_s3.backbone_dir(root, task, variant)


def _vidu_s3_ready(task: str, variant: str, root: Path) -> bool:
    from h3_app import vidu_s3

    return vidu_s3.weights_ready(root, task, variant)


def _vidu_s3_download(task: str, variant: str, root: Path) -> None:
    from h3_app import vidu_s3

    vidu_s3.ensure_vidu_s3_models_local(
        root,
        task,
        variant,
        token=os.environ.get("HF_TOKEN"),
        log=lambda message: print(f"[workshop] {message}", flush=True),
    )


def _vidu_s3_spec(task: str, variant: str, description: str) -> SnapshotSpec:
    from h3_app import vidu_s3

    gb = vidu_s3.CHECKPOINT_SIZES_GB[(task, variant)]
    return SnapshotSpec(
        "Vidu S3",
        "GensPI/Vidu-S3",
        f"{description} (~{gb:.0f} GB + shared T5Gemma/VAE)",
        partial(_vidu_s3_path, task, variant),
        partial(_vidu_s3_ready, task, variant),
        partial(_vidu_s3_download, task, variant),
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
        "haru_122b_nvfp4": _haru_spec("nvfp4", "Haru-122B-A10B-Preview NVFP4 for Podcast Mode (haru_vllm)"),
        "haru_4b": _haru_spec("4b", "Haru-4B lightweight checkpoint for Podcast Mode (haru_vllm)"),
        "vidu_s3_editing_mini": _vidu_s3_spec("editing", "mini", "Vidu S3-Editing Mini (INT8, default single-GPU)"),
        "vidu_s3_editing_pro": _vidu_s3_spec("editing", "pro", "Vidu S3-Editing Pro (W4A8 MoE, H200/B200/B300)"),
        "vidu_s3_avatar_mini": _vidu_s3_spec("avatar", "mini", "Vidu S3-Avatar Mini (INT8, default single-GPU)"),
        "vidu_s3_avatar_pro": _vidu_s3_spec("avatar", "pro", "Vidu S3-Avatar Pro (W4A8 MoE, H200/B200/B300)"),
    }


SNAPSHOT_SPECS = _snapshot_specs()


def _directory_size(path: Path) -> int:
    """Count regular files once; the Hugging Face cache links snapshots to blobs."""
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            file = os.path.join(folder, name)
            if not os.path.islink(file):
                try:
                    total += os.path.getsize(file)
                except FileNotFoundError:
                    continue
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
        "Ideogram 4.6 Dev": ("ideogram46_",),
        "Drama 3": ("drama3_",),
        "Breeze-TTS-2": ("breeze_tts2_",),
        AUDIO_TOOLS_FAMILY: (),
        "Podcast (Haru)": (),
        "Vidu S3": (),
        "SeedVR2": ("seedvr2_",),
    }
    groups = {family: [] for family in prefixes}
    additional_families = {
        "Soundstage": ("soundstage_sam31", *SOUNDSTAGE_DEPTH_MODEL_KEYS.values(), SOUNDSTAGE_DEPTH_FOCAL_KEY),
        "Ming Image": (*MING_IMAGE_MODEL_KEYS, *MING_IMAGE_LAYER_MODEL_KEYS),
        "Nemotron Image": NEMOTRON_IMAGE_MODEL_KEYS,
    }
    groups.update({family: [] for family in additional_families})
    families_by_key = {
        key: family for family, keys in additional_families.items() for key in keys
    }
    for key in MODEL_SPECS:
        family = families_by_key.get(key) or next(
            (name for name, starts in prefixes.items() if starts and key.startswith(starts)),
            "MiniMax H3",
        )
        groups[family].append(key)
    for key, spec in SNAPSHOT_SPECS.items():
        groups[spec.family].append(key)
    return {family: tuple(keys) for family, keys in groups.items()}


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
    ideogram46 = (
        IDEOGRAM46_MODEL_CHOICES[DEFAULT_IDEOGRAM46_MODEL],
        IDEOGRAM46_TEXT_ENCODER_CHOICES[DEFAULT_IDEOGRAM46_TEXT_ENCODER],
        "flux3_vae",
        "ideogram46_magic_prompt_lora",
    )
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
        "Ideogram 4.6 Dev defaults": ideogram46,
        "Drama 3 SGLang-Omni checkpoint": ("drama3_sglang_checkpoint",),
        "Drama 3 SGLang-Omni int4 checkpoint": ("drama3_sglang_int4",),
        "Drama 3 ComfyUI (FP8 + codec)": ("drama3_comfy_fp8", "drama3_comfy_codec"),
        "Drama 3 ComfyUI (W4A8 + codec)": ("drama3_comfy_w4a8", "drama3_comfy_codec"),
        "Qwen VoiceDesign + Stable Audio": ("qwen_voice_design", "stable_audio3_medium"),
        "Podcast Haru-122B NVFP4": ("haru_122b_nvfp4",),
        "Podcast Haru-4B": ("haru_4b",),
        "Vidu S3 Editing Mini (default)": ("vidu_s3_editing_mini",),
        "Vidu S3 Avatar Mini (default)": ("vidu_s3_avatar_mini",),
        "Vidu S3 Editing Pro (H200/B200/B300)": ("vidu_s3_editing_pro",),
        "Vidu S3 Avatar Pro (H200/B200/B300)": ("vidu_s3_avatar_pro",),
    }


def preset_selection(names) -> list[str]:
    presets = model_presets()
    return list(dict.fromkeys(key for name in (names or []) for key in presets[name]))


@dataclass
class ModelBatch:
    message: str
    rows: list[list]
    failed: tuple[str, ...] = ()


class ModelManager:
    def __init__(self, data: Path, volume):
        self.data = Path(data)
        self.root = self.data / "models"
        self.manifest = self.data / "h3_model_manifest.json"
        self.config = self.data / "h3_models.json"
        self.volume = volume
        # One model operation at a time; each commits what it changed.
        self.lock = RLock()
        self._snapshot_sizes: dict[str, int] = {}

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
                path.stat().st_size if exists else 0,
                spec.repo_id,
            ])
        for key, spec in SNAPSHOT_SPECS.items():
            path = self._path(key)
            exists = path.is_dir()
            folder, name = _catalog_location(key, self.root)
            rows.append([
                key, folder, name,
                "Installed" if spec.ready(self.root) else "Unverified / incomplete" if exists else "Missing",
                self._snapshot_sizes.get(key) if exists else 0,
                spec.repo_id,
            ])
        return rows

    def refresh(self, *, measure_snapshots: bool = False):
        with self.lock:
            if measure_snapshots:
                self._snapshot_sizes.clear()
                for key in SNAPSHOT_SPECS:
                    path = self._path(key)
                    if path.is_dir():
                        self._snapshot_sizes[key] = _directory_size(path)
            return self._inventory()

    def download(self, keys, progress=lambda *_args, **_kwargs: None):
        selected = self._keys(keys)
        with self.lock:
            if not selected:
                return ModelBatch("Select models to download.", self._inventory())
            for key in selected:
                self._path(key)
            failures = {}
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                if not self.config.exists():
                    write_json_atomic(self.config, build_model_config(self.manifest.name))
                    self.volume.commit()
                for index, key in enumerate(selected):
                    progress(index / len(selected), desc=f"Checking / downloading {key}")
                    try:
                        if key in SNAPSHOT_SPECS:
                            self._snapshot_sizes.pop(key, None)
                            # The runtime's own downloader keeps its layout and completion marker.
                            SNAPSHOT_SPECS[key].download(self.root)
                            path = self._path(key)
                            if path.is_dir():
                                self._snapshot_sizes[key] = _directory_size(path)
                        else:
                            # One worker keeps resource use modest on default CPU/RAM.
                            # Each file retains the shared resumable/version-aware logic.
                            sync_models(
                                root=self.root, manifest_path=self.manifest,
                                model_keys=(key,), download_workers=1, metadata_workers=1,
                                log_prefix="[workshop]",
                            )
                    except Exception as exc:
                        failures[key] = str(exc)
                    # Completed files survive a later timeout or container stop.
                    self.volume.commit()
            finally:
                # Preserve successful files even if another download failed.
                self.volume.commit()
            progress(1, desc="Batch complete")
            status = f"Download complete. {len(selected) - len(failures)}/{len(selected)} items succeeded."
            if failures:
                status += "\n\nFailed\n" + "\n".join(f"{key}: {error}" for key, error in failures.items())
            return ModelBatch(status, self._inventory(), tuple(failures))

    def removal_targets(self, keys):
        return tuple((key, self._path(key)) for key in self._keys(keys))

    def review_removal(self, keys):
        with self.lock:
            targets = self.removal_targets(keys)
            entries = []
            for key, path in targets:
                if key in SNAPSHOT_SPECS:
                    size = _directory_size(path) if path.is_dir() else 0
                else:
                    size = path.stat().st_size if path.is_file() else 0
                entries.append((key, path.relative_to(self.root).as_posix(), size))
            return self.removal_signature(targets), entries

    @staticmethod
    def removal_signature(targets):
        return tuple((key, str(path.resolve())) for key, path in targets)

    def remove(self, keys, confirmed, *, reviewed=None):
        selected = self._keys(keys)
        with self.lock:
            if not selected or not confirmed:
                return ModelBatch("Select models and review removal first.", self._inventory())
            # Validate every destination before changing any files.
            paths = self.removal_targets(selected)
            if reviewed is not None and self.removal_signature(paths) != reviewed:
                return ModelBatch("Selection changed. Review removal again.", self._inventory())
            removed, absent, failures = [], [], {}
            with model_manifest_lock(self.manifest):
                manifest = read_json(self.manifest, {"schema_version": 1, "files": {}})
                if not isinstance(manifest, dict):
                    manifest = {"schema_version": 1, "files": {}}
                if not isinstance(manifest.get("files"), dict):
                    manifest["files"] = {}
                try:
                    for key, path in paths:
                        try:
                            if key in SNAPSHOT_SPECS:
                                self._snapshot_sizes.pop(key, None)
                                shutil.rmtree(path)
                            else:
                                path.unlink()
                        except FileNotFoundError as exc:
                            if path.exists():
                                failures[key] = str(exc)
                                continue
                            absent.append(key)
                        except OSError as exc:
                            failures[key] = str(exc)
                            continue
                        else:
                            removed.append(key)
                        if key in MODEL_SPECS:
                            manifest["files"].pop(model_manifest_key(MODEL_SPECS[key]), None)
                finally:
                    write_json_atomic(self.manifest, manifest)
                    # Persist whatever was removed, even after a mid-batch error.
                    self.volume.commit()
            sections = [f"Removed {len(removed)} · Already absent {len(absent)} · Failed {len(failures)}"]
            if removed:
                sections.append("Removed\n" + "\n".join(removed))
            if absent:
                sections.append("Already absent\n" + "\n".join(absent))
            if failures:
                sections.append("Failed\n" + "\n".join(f"{key}: {error}" for key, error in failures.items()))
            return ModelBatch("\n\n".join(sections), self._inventory(), tuple(failures))


TITLE = "Prism Workshop"


def build_ui(manager: ModelManager | None, media=None, *, commit_workspace_import: bool = True):
    """Full Prism Studio UI on CPU, plus the Models tab when ``manager`` is given."""
    from h3_ui import application as studio_app

    runtime, store = media if media is not None else (None, None)
    build_models = (lambda _ui, tab: _build_models(tab, manager)) if manager is not None else None
    on_import = (
        manager.volume.commit
        if commit_workspace_import and manager is not None and manager.volume is not None
        else None
    )
    ui = studio_app.build_ui(
        runtime=runtime, store=store, build_models=build_models, on_workspace_import=on_import,
    )
    return ui.queue(default_concurrency_limit=1, max_size=8)


def _build_models(tab, manager: ModelManager):
    import gradio as gr

    groups = catalog_groups()
    family_by_key = {key: family for family, keys in groups.items() for key in keys}
    presets_by_key = {}
    for name, keys in model_presets().items():
        for key in manager._keys(keys):
            identity = model_manifest_key(MODEL_SPECS[key]) if key in MODEL_SPECS else key
            presets_by_key.setdefault(identity, []).append(name)

    gr.Markdown(
        "## Models\n"
        "Prepare models on CPU for the shared Modal volume. Stop GPU endpoints before "
        "changing models and restart them afterward to load the changes. "
        "For gated models, accept the Hugging Face terms and set HF_TOKEN in your Modal Secret."
    )
    with gr.Row():
        presets = gr.Dropdown(list(model_presets()), label="Presets", multiselect=True)
        add_preset = gr.Button("Add presets to selection")
    with gr.Row():
        search = gr.Textbox(label="Search the catalog", placeholder="Name, file, repository or preset")
        family = gr.Dropdown(["All families", *groups], value="All families", label="Family")
        presence = gr.Dropdown(
            ["Any status", "Installed", "Missing", "Unverified / incomplete"],
            value="Any status", label="Status",
        )
    summary = gr.Textbox(label="Selection", value="Open the Models tab to load inventory.", interactive=False)
    with gr.Row():
        download = gr.Button("Download / update selected", variant="primary")
        review = gr.Button("Review removal")
        refresh = gr.Button("Refresh inventory and sizes")
    with gr.Row():
        select_installed = gr.Button("Select visible installed")
        select_incomplete = gr.Button("Select visible incomplete")
        clear = gr.Button("Clear selection")
        retry = gr.Button("Select failed items", interactive=False)
    status = gr.Textbox(label="Batch status", interactive=False, lines=2)
    preview = gr.Textbox(label="Removal review", interactive=False, visible=False, max_lines=14)
    remove = gr.Button("Confirm removal", variant="stop", visible=False)
    catalog = gr.CheckboxGroup(label="Model catalog", choices=[], interactive=True)
    inventory = gr.State(None)
    selection = gr.State([])
    visible = gr.State([])
    approved = gr.State(None)
    failed = gr.State(())

    def used_by(key):
        identity = model_manifest_key(MODEL_SPECS[key]) if key in MODEL_SPECS else key
        return presets_by_key.get(identity, [])

    def selected_now(keys, shown, checked):
        shown = set(shown)
        return [*(key for key in keys if key not in shown), *(checked or [])]

    def render(rows, keys, query, chosen_family, chosen_status):
        keys = list(dict.fromkeys(keys))
        terms = (query or "").casefold().split()
        choices = []
        for key, folder, name, state, size, repo in rows:
            group = family_by_key[key]
            if chosen_family != "All families" and group != chosen_family:
                continue
            if chosen_status != "Any status" and state != chosen_status:
                continue
            search_text = " ".join((key, folder, name, repo, group, *used_by(key))).casefold()
            if not all(term in search_text for term in terms):
                continue
            path = "/".join(filter(None, (folder, name)))
            size_label = "size pending refresh" if size is None else f"{size / 1024**3:.3f} GiB local"
            choices.append((f"{path} · {group} · {state} · {size_label} · {repo} [{key}]", key))
        shown = [key for _, key in choices]
        shown_set = set(shown)
        unique = manager._keys(keys)
        by_key = {row[0]: row[3] for row in rows}
        missing = sum(by_key.get(key) == "Missing" for key in unique)
        incomplete = sum(by_key.get(key) == "Unverified / incomplete" for key in unique)
        description = (
            f"{len(unique)} items selected · {missing} missing · {incomplete} incomplete"
            f" · {sum(key not in shown_set for key in keys)} selections outside filters"
            f" · {len(shown)} catalog matches"
        )
        return (
            gr.update(choices=choices, value=[key for key in keys if key in shown_set]),
            keys, shown, description, None, gr.update(visible=False, value=""), gr.update(visible=False),
        )

    filters = [search, family, presence]
    selected_inputs = [selection, visible, catalog]
    selection_outputs = [catalog, selection, visible, summary, approved, preview, remove]
    operation = dict(concurrency_id="model-volume", concurrency_limit=1, api_name=False)

    def load(rows, keys, query, group, presence_filter, *, measure=False):
        if rows is None or measure:
            rows = manager.refresh(measure_snapshots=measure)
        return rows, *render(rows, keys, query, group, presence_filter)

    def update_selection(rows, keys, shown, checked, query, group, presence_filter, extra=None, *, action="keep"):
        rows = rows if rows is not None else manager.refresh()
        keys = selected_now(keys, shown, checked)
        if action == "preset":
            keys.extend(preset_selection(extra))
        elif action == "clear":
            keys = []
        elif action == "retry":
            keys = list(extra)
        elif action in ("Installed", "Unverified / incomplete"):
            shown = set(shown)
            keys.extend(row[0] for row in rows if row[0] in shown and row[3] == action)
        return rows, *render(rows, keys, query, group, presence_filter)

    def review_selected(keys, shown, checked):
        targets, entries = manager.review_removal(selected_now(keys, shown, checked))
        if not entries:
            return None, gr.update(visible=True, value="Select items to review first."), gr.update(visible=False)
        size = sum(size for _, _, size in entries)
        lines = [f"{len(entries)} items · {size / 1024**3:.3f} GiB local"]
        for key, path, size in entries:
            uses = ", ".join(used_by(key))
            line = f"{path} · {size / 1024**3:.3f} GiB"
            if uses:
                line += f" · Used by {uses}"
            lines.append(line)
        return targets, gr.update(visible=True, value="\n".join(lines)), gr.update(visible=True)

    def batch(keys, shown, checked, query, group, presence_filter, targets=None,
              progress=gr.Progress(track_tqdm=True), *, deleting=False):
        keys = selected_now(keys, shown, checked)
        if deleting and not targets:
            result = ModelBatch("Selection changed. Review removal again.", manager.refresh())
        elif deleting:
            result = manager.remove(keys, True, reviewed=targets)
        else:
            result = manager.download(keys, progress)
        return (
            result.message, result.failed, gr.update(interactive=bool(result.failed)), result.rows,
            *render(result.rows, keys, query, group, presence_filter),
        )

    load_inputs = [inventory, selection, *filters]
    catalog_outputs = [inventory, *selection_outputs]
    update_inputs = [inventory, *selected_inputs, *filters]
    tab.select(load, load_inputs, catalog_outputs, **operation)
    refresh.click(partial(load, measure=True), load_inputs, catalog_outputs, **operation)
    for event in (search.input, family.input, presence.input, catalog.input):
        event(update_selection, update_inputs, catalog_outputs, **operation)
    add_preset.click(partial(update_selection, action="preset"), [*update_inputs, presets], catalog_outputs, **operation)
    for button, action in ((clear, "clear"), (select_installed, "Installed"),
                           (select_incomplete, "Unverified / incomplete")):
        button.click(partial(update_selection, action=action), update_inputs, catalog_outputs, **operation)
    retry.click(partial(update_selection, action="retry"), [*update_inputs, failed], catalog_outputs, **operation)
    review.click(review_selected, selected_inputs, [approved, preview, remove], **operation)
    batch_inputs = [*selected_inputs, *filters]
    batch_outputs = [status, failed, retry, *catalog_outputs]
    download.click(batch, batch_inputs, batch_outputs, **operation)
    remove.click(partial(batch, deleting=True), [*batch_inputs, approved], batch_outputs, **operation)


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
    @app.post("/podcast/api/reload-volume", include_in_schema=False)
    @app.post("/avatar/api/reload-volume", include_in_schema=False)
    @app.post("/remake/api/reload-volume", include_in_schema=False)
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
    app.state.podcast_volume_reload = True
    app.state.commit_volume = volume.commit
    app.add_middleware(VolumeRequests)


def _warm_host_textures(runtime) -> None:
    try:
        from h3_app.virtual_hosts.store import VirtualHostStore

        result = VirtualHostStore.for_runtime(runtime).prepare_compact_library()
        for failure in result["failures"]:
            print(f"[workshop] Compact textures skipped for {failure['id']}: {failure['error']}", flush=True)
    except Exception as exc:
        print(f"[workshop] Could not prepare compact host textures: {exc}", flush=True)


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
    from threading import Thread
    from h3_app.workspace_activity import workspace_task

    Thread(target=workspace_task(_warm_host_textures), args=(runtime,), name="workshop-host-textures", daemon=True).start()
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
    state = store.database.parent / "tailscale-workshop.state"
    has_saved_state = isinstance(state, Path) and state.is_file() and state.stat().st_size > 0
    if not (os.getenv("tailscale_persistent") or os.getenv("TAILSCALE_PERSISTENT")) and not has_saved_state:
        return

    from fastapi import FastAPI
    from h3_app.project_transfer.tailscale import start_workshop
    from h3_ui.project_transfer import install_project_transfer_routes

    private_app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    install_project_transfer_routes(
        private_app, store=store, runtime_config=lambda: runtime,
        on_imported=on_imported, private_workshop=True,
    )
    start_workshop(private_app, state, on_ready=on_imported)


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
                tunnel = launch_cloudflare(port, cache_dir=cache_dir, stop=stopped)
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
                    tunnel = launch_cloudflare(port, cache_dir=cache_dir, stop=stopped)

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
