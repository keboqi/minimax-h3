"""The MiniMax H3 page and its JSON API, outside Gradio, as Remake's and Storyboard's are.

The page holds no policy. Every settings change goes through the same pure transitions the old
Gradio view used (``transition_modes`` and ``resolve_settings``), kept per owner on disk so a
browser reopens where it left off. A run takes the same job path as every other generation, in a
thread here, and the page polls it. Remake and Storyboard follow the settings saved here.
"""

from __future__ import annotations

from h3_app.llm import gemini as _llm_gemini

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
from typing import Any, Callable
import uuid

from fastapi import Body, FastAPI, File, Form, Request, UploadFile

from h3_app import catalog, media_review, take_review
from h3_app.capabilities import engines_for_task
from h3_app.config import RuntimeConfig
from h3_gpu import (
    attention_choices, migrate_h3_gpu_values, requires_bf16_stage_offload, uses_pytorch_attention,
)
from h3_models import (
    H3_LATENT_UPSCALER_MODEL_CHOICES, H3_TEXT_ENCODER_CHOICES, LTX25_MODEL_CHOICES, SEEDVR2_MODEL_CHOICES,
)
from h3_app.contracts import GENERATION_FIELDS
from h3_app.decoder_intent import VideoDecoder
from h3_app.errors import H3Error
from h3_app.generation.requests import H3Request
from h3_app.jobs import JOBS
from h3_app.provenance import render_snapshot
from h3_app.reference_bindings import KINDS, ReferenceBinding, ReferenceMap
from h3_app.reference_metadata import describe_reference
from h3_app.settings import DEFAULT_PRESET, PRESET_CHOICES, transition_modes
from h3_app.storyboard import PROFILE_FIELDS
from h3_app.storyboard.model import request_defaults
from h3_app.tela_sidecar import (
    H3_BACKEND_CHOICES,
    TELA_CAPABILITIES,
    describe_h3_backend_routing,
    set_h3_backend_mode,
)

from ..job_admission import execute_accepted
from ..page_fields import (
    global_llm_summary, library_source, path_of as _path_of, plain,
    quote_path as _quote, spool_upload as _spool, update_value as _update_value,
)
from ..page_routes import (
    install_media_routes, install_static_page, interrupt_active_run,
    media_file_url, owner_of, session_of, validate_ui_patch,
)
from ..page_runs import Run, Runs, guarded
from ..page_state import OwnerPageState, private_page_root
from ..presentation import generation_readiness
from ..storyboard.handlers import WRITER_FIELDS
from . import layout

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {"app.js": "application/javascript", "app.css": "text/css"}
ROUTE = "/h3"
API = f"{ROUTE}/api"
RUN_KEY = "h3"
GENERATE, ENHANCE, UPSCALE, COMPILE, REVIEW, SCORE = (
    "generate", "enhance", "input-upscale", "compile", "review", "score",
)
BUSY = {GENERATE: "A generation is already running.", ENHANCE: "The prompt writer is already running.",
        UPSCALE: "Inputs are already being upscaled.", COMPILE: "The TensorRT engine is already compiling.",
        REVIEW: "A take review is already running.", SCORE: "A take score is already running."}

IMAGE_SLOTS = ("first_image", "last_image", *(f"ref_image_{i}" for i in range(1, 10)))
VIDEO_SLOTS = tuple(f"ref_video_{i}" for i in range(1, 4))
AUDIO_SLOTS = (*(f"ref_audio_{i}" for i in range(1, 4)), *(f"fl2va_audio_{i}" for i in range(1, 4)))
MEDIA_FIELDS = (*IMAGE_SLOTS, *VIDEO_SLOTS, *AUDIO_SLOTS)
FRAME_SLOTS = ("first_image", "last_image", "fl2va_audio_1", "fl2va_audio_2", "fl2va_audio_3")
REFERENCE_SLOTS = tuple(name for name in MEDIA_FIELDS if name.startswith("ref_"))
# Everything a run takes that is neither the prompt nor media, plus the recipe and the variant count.
SETTING_FIELDS = (*(name for name in GENERATION_FIELDS if name not in MEDIA_FIELDS and name != "prompt"),
                  "preset", "batch_count")
INTEGER_FIELDS = frozenset({"width", "height", "steps", "seed", "sol_dense_steps", "sol_sink_tokens",
                            "fbcache_max_hits", "latent_upscale_refine_steps", "temporal_latent_upscale_steps",
                            "batch_count", "image_frames", "local_prompt_max_tokens", "local_prompt_seed",
                            "codecopsd_drop_rate"})
DECODER_FLAGS = ("use_int8_vae", "use_lynnreal_vae", "use_trt_vae", "lightvae_decoder", "use_sol_vae", "use_crisp_vae")
FBCACHE_VALUES = ("fbcache_threshold", "fbcache_start", "fbcache_end", "fbcache_max_hits")
# ``upscale_selected_input_images`` answers with these eleven pictures, then the files and a status.
UPSCALE_OUTPUTS = IMAGE_SLOTS


@dataclass(frozen=True)
class H3PageServices:
    """What the page needs from the application; ``root`` is where owners' uploads and settings live."""

    root: Callable[[], Path]
    resolve: Callable[[dict], Any]
    describe: Callable[[dict], str]
    enhance: Callable[..., tuple[str, str]]
    interrupt: Callable[..., str] | None = None
    compile_trt: Callable[[], str] | None = None
    library: Callable[[], Any] = lambda: None
    followers: tuple = ()
    attention_backend: str = "sol"
    runtime: Callable[[], Any] | None = None

    @classmethod
    def from_bootstrap(cls, catalog_cfg, services, *, library: Callable[[], Any], followers: tuple) -> H3PageServices:
        return cls(
            root=lambda: services.engine_deps.runtime_config().outputs_dir / ".h3-page",
            resolve=services.resolve_request_settings,
            describe=services.describe_settings,
            enhance=services.enhance_h3_prompt,
            interrupt=services.interrupt,
            compile_trt=services.compile_trt_video_vae,
            library=library,
            followers=followers,
            attention_backend=catalog_cfg.SERVER_ATTENTION_BACKEND,
            runtime=services.engine_deps.runtime_config,
        )


@dataclass
class H3Run(Run):
    """A step of the page: what it is doing, and what it left for the page to fetch."""

    results: dict[int, str] = field(default_factory=dict)
    suggestion: str | None = None
    original: str | None = None
    files: list[str] = field(default_factory=list)
    target_path: str | None = None
    review: dict[str, Any] | None = None

    def public(self, scene_id=None) -> dict[str, Any]:
        return {**super().public(scene_id), "suggestion": self.suggestion, "original": self.original,
                "target_path": self.target_path, "review": self.review}


class Followed(dict):
    """Another page's per-owner copy of these settings, read from disk for an owner not yet seen."""

    def __init__(self, load: Callable[[str], Any]):
        super().__init__()
        self.load = load

    def get(self, key, default=None):
        if key not in self and (loaded := self.load(key)) is not None:
            self[key] = loaded
        return super().get(key, default)


def writer_defaults() -> dict[str, Any]:
    try:
        from h3_prompt_rewriter import DEFAULT_BASE_MODEL_LABEL as local_model
    except Exception:  # The local writer is optional where no GPU runs.
        local_model = ""
    return {
        "prompt_writer_backend": catalog.DEFAULT_PROMPT_WRITER_BACKEND, "local_prompt_base_model": local_model,
        "local_prompt_max_tokens": 4096, "local_prompt_temperature": 0.7, "local_prompt_top_p": 0.8,
        "local_prompt_greedy": True, "local_prompt_seed": 42,
        "gemini_prompt_model": catalog.DEFAULT_GEMINI_PROMPT_MODEL, "gemini_api_key": "", "openai_api_key": "",
        "openai_model": catalog.DEFAULT_OPENAI_PROMPT_MODEL, "openai_base_url": "",
        # Score each video against its prompt and tag it with Gemini Decision; Storyboard follows it.
        "review": True,
    }


def setting_defaults() -> dict[str, Any]:
    values = {**request_defaults(), "preset": DEFAULT_PRESET,
              "batch_count": catalog.DEFAULT_VIDEO_BATCH_COUNT, "result_format": "Video"}
    return {name: values[name] for name in SETTING_FIELDS}


def coerce(name: str, value: Any, default: Any) -> Any:
    """``value`` as the kind its default has; a browser sends 6 for 6.0 and may send text for a number."""
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise H3Error(f"{name} must be on or off.")
        return value
    if isinstance(default, (int, float)):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise H3Error(f"{name} must be a number.") from exc
        if number != number or number in (float("inf"), float("-inf")):
            raise H3Error(f"{name} must be a number.")
        return int(round(number)) if name in INTEGER_FIELDS else number
    return "" if value is None else str(value)


def private_h3_root(runtime, workspace: Path) -> Path:
    """Keep owner drafts outside the served roots, including on upgrades."""
    return private_page_root(runtime, workspace, "h3", migrate_from=".h3-page")


def readiness_line(ready) -> str:
    """The readiness card as one line: what is missing, or that nothing is."""
    if ready.ready:
        return "Ready to generate."
    missing = re.search(r"<span>(.*?)</span>", ready.html)
    return f"Before generating: {plain(missing[1]) if missing else plain(ready.html)}"


def _map_from(saved) -> ReferenceMap:
    try:
        return ReferenceMap(int(saved["version"]), tuple(ReferenceBinding(**item) for item in saved["bindings"]))
    except (KeyError, TypeError, ValueError):
        return ReferenceMap()


def _map_to(mapping: ReferenceMap) -> dict:
    return {"version": mapping.version,
            "bindings": [{"asset_id": b.asset_id, "kind": b.kind, "slot": b.slot, "path": b.path,
                          "engine_ordinal": b.engine_ordinal, "unresolved": b.unresolved} for b in mapping.bindings]}


class H3PageState(OwnerPageState):
    """Each owner's settings, prompt and media, saved as one JSON file."""

    def load(self, owner: str) -> dict[str, Any]:
        defaults = setting_defaults()
        saved = self.read_saved(owner)
        values = dict(defaults)
        for name, value in (saved.get("values") or {}).items():
            if name in defaults:
                try:
                    values[name] = coerce(name, value, defaults[name])
                except H3Error:
                    continue
        migrate_h3_gpu_values(values)
        values["result_format"] = "Video"
        memory = saved.get("memory") or None
        if isinstance(memory, dict) and isinstance(memory.get("modes"), dict):
            modes = {}
            for mode_name, snapshot in memory["modes"].items():
                if isinstance(snapshot, dict):
                    migrated = dict(snapshot)
                    migrate_h3_gpu_values(migrated)
                    modes[mode_name] = migrated
                else:
                    modes[mode_name] = snapshot
            memory = {**memory, "modes": modes}
        writer = self.load_writer(owner, saved, writer_defaults())
        media = {name: path for name, path in (saved.get("media") or {}).items()
                 if name in MEDIA_FIELDS and path and Path(path).is_file()}
        results = [path for path in saved.get("results") or [] if path and Path(path).is_file()]
        raw_context = saved.get("result_context")
        result_context = (
            {path: ctx for path, ctx in raw_context.items() if path in results and isinstance(ctx, dict)}
            if isinstance(raw_context, dict) else {}
        )
        return {"values": values, "memory": memory, "writer": writer, "media": media,
                "prompt": str(saved.get("prompt") or ""), "references": saved.get("references") or {},
                "results": results, "result_context": result_context,
                "storyboard_edit": saved.get("storyboard_edit"),
                "storyboard_edits": saved.get("storyboard_edits") or {},
                "ui": saved.get("ui") if isinstance(saved.get("ui"), dict) else {}}

    def start_storyboard_edit(
        self, owner, storyboard_id, scene_id, video, *, size, duration, prefix_frames,
        latent_upscale: bool | None = None,
    ):
        with self.lock, ExitStack() as rollback:
            state = self.load(owner)
            try:
                source = self.keep(owner, video, rollback)
            except FileNotFoundError as exc:
                raise H3Error("This take's video isn't available on disk.") from exc
            state["media"] = {slot: path for slot, path in state["media"].items() if slot not in REFERENCE_SLOTS}
            state["media"]["ref_video_1"] = source
            state.update(prompt="", references={}, storyboard_edit={
                "board": storyboard_id, "scene": scene_id, "source": source, "prefix_frames": prefix_frames,
            })
            width, height = size
            duration = min(catalog.H3_MAX_DURATION_SECONDS, max(catalog.H3_MIN_DURATION_SECONDS, round(duration * 2) / 2))
            changes: dict[str, Any] = {
                "mode": "Reference media", "width": width, "height": height, "duration": duration,
            }
            if width % 64 or height % 64:
                changes["latent_upscale"] = False
            elif latent_upscale is not None:
                changes["latent_upscale"] = bool(latent_upscale)
            self.apply(state, "width", changes)
            self.save(owner, state)
            rollback.pop_all()

    @staticmethod
    def active_storyboard_edit(state):
        edit = state["storyboard_edit"]
        if (edit and state["values"]["mode"] == "Reference media"
                and state["media"].get("ref_video_1") == edit["source"]):
            return edit
        return None

    def storyboard_edit_results(self, owner, storyboard_id, scene_id):
        with self.lock:
            state = self.load(owner)
            return [
                {**item, "url": media_file_url(API, self.grant(owner, item["path"]))}
                for item in state["storyboard_edits"].get(storyboard_id, {}).get(scene_id, [])
                if Path(item["path"]).is_file()
            ]

    def save(self, owner: str, state: dict[str, Any]) -> None:
        self.references(state)
        self.write_saved(owner, state)
        self.follow(owner, state)

    def follow(self, owner: str, state: dict[str, Any]) -> None:
        """Hand Remake and Storyboard the settings they render with."""
        for follower in self.services.followers:
            follower.settings[owner] = self.followed(follower, state)

    @staticmethod
    def followed(follower, state: dict[str, Any]):
        profile = {name: state["values"][name] for name in PROFILE_FIELDS if name in state["values"]}
        if hasattr(follower, "capture_settings"):
            return {"profile": profile, "writer": {name: state["writer"].get(name) for name in WRITER_FIELDS},
                    "review": bool(state["writer"].get("review", True))}
        return profile

    # Requests --------------------------------------------------------------
    @staticmethod
    def request_values(state: dict[str, Any]) -> dict[str, Any]:
        """Every ``generate`` value by name, for the resolver, the writer and a run."""
        values = {**request_defaults(), **state["values"], **{name: None for name in MEDIA_FIELDS},
                  **state["media"], "prompt": state["prompt"]}
        values["result_format"] = "Video"
        return values

    def references(self, state: dict[str, Any], *, repair=False) -> ReferenceMap:
        mapping = _map_from(state.get("references")).update(state["media"], repair=repair)
        state["references"] = _map_to(mapping)
        return mapping

    # Transitions -----------------------------------------------------------
    def apply(self, state: dict[str, Any], action: str, changes: dict[str, Any], size: dict | None = None) -> None:
        """One settings edit, with the same policy the Gradio view applied."""
        defaults = setting_defaults()
        values = state["values"]
        before = dict(values)
        for name, value in changes.items():
            if name not in defaults or name == "result_format":
                raise H3Error(f"Unknown setting: {name}")
            values[name] = coerce(name, value, defaults[name])
        if action.startswith("decoder:"):
            values.update(VideoDecoder(action.removeprefix("decoder:")).workflow_flags())
        memory = state.get("memory") or {"active": before["generation_mode"], "modes": {}}
        if action == "generation_mode":
            # The outgoing mode keeps the settings it had before this edit.
            _memory, _current = transition_modes(memory, before, "edit")
            memory = {**memory, **_memory}
        new_memory, current = transition_modes(memory, values, action)
        if action == "text_encoder":
            if current["text_encoder"] == "BF16" and requires_bf16_stage_offload():
                new_memory["offload_preference"] = before["stage_model_offload"]
                current["stage_model_offload"] = True
            elif "offload_preference" in memory:
                current["stage_model_offload"] = memory["offload_preference"]
        elif "offload_preference" in memory:
            new_memory["offload_preference"] = memory["offload_preference"]
        if action == "fbcache_preset":
            for name, update in zip(FBCACHE_VALUES, layout.fbcache_preset_defaults(current["fbcache_preset"])):
                if "value" in update:
                    current[name] = update["value"]
        latent = bool(current["latent_upscale"])
        width, height = current["width"], current["height"]
        first = state["media"].get("first_image") if current["mode"] == "First / last frame" else None
        if size and size.get("tier"):
            width, height, _info = layout.resolution_choice_updates(size.get("name"), size["tier"], latent, "Video")
        elif action in {"first_image", "auto_megapixels", "mode"} and first:
            width, height, info = layout.auto_resolution_from_start_frame(
                first, width, height, "Video", latent, current["auto_megapixels"])
            if info.startswith("⚠"):
                raise H3Error(plain(info))
        elif action == "latent_upscale":
            _group, width, height, _info = layout.latent_upscale_layout_updates(latent, width, height, "Video")
        elif action in {"width", "height"}:
            width, height, _info = layout.resolution_control_updates(width, height, latent, "Video")
        current.update(width=int(width), height=int(height), result_format="Video")
        state["values"] = {name: current[name] for name in SETTING_FIELDS}
        state["memory"] = new_memory

    def describe(self, owner: str, state: dict[str, Any]) -> dict[str, Any]:
        """What the page shows: the values, what policy made of them, and the references."""
        values = state["values"]
        request = {**self.request_values(state), "_settings_ready": True}
        locked, inactive, issues, differences = {}, [], [], {}
        try:
            plan = self.services.resolve(request)
        except (ValueError, TypeError, RuntimeError, H3Error) as exc:
            issues = [str(exc)]
        else:
            inactive, issues = sorted(plan.inactive), list(plan.issues)
            differences = {key: [before, after] for key, (before, after) in plan.differences().items()}
            for name in ("steps", "scheduler", "turbo_variant"):
                if name in plan.inactive and (name != "turbo_variant" or plan.effective.generation_mode == "Turbo"):
                    locked[name] = getattr(plan.effective.sampling, name)
            if "generation_mode" in plan.inactive:
                locked["generation_mode"] = plan.effective.generation_mode
            if plan.effective.finishing.latent_upscale:
                for name in ("latent_upscale_refine_lora", "latent_upscale_method"):
                    if name in plan.inactive:
                        locked[name] = getattr(plan.effective.finishing, name)
            if "stage_model_offload" in plan.inactive:
                locked["stage_model_offload"] = True
            if "semantic_bridge" in plan.inactive:
                locked["semantic_bridge"] = False
            if "codecopsd" in plan.inactive and plan.effective.mode == "Reference media":
                locked["codecopsd"] = False
            if "temporal_latent_upscale" in plan.inactive:
                locked["temporal_latent_upscale"] = False
            if "silent_acting" in plan.inactive:
                locked["silent_acting"] = False
        references = [name for name in REFERENCE_SLOTS if state["media"].get(name)]
        ready = generation_readiness(values["mode"], state["prompt"], state["media"].get("first_image"),
                                     state["media"].get("last_image"), references)
        mapping = self.references(state)
        try:
            decoder = VideoDecoder.from_flags(values["use_int8_vae"], values["use_lynnreal_vae"],
                                              values["use_trt_vae"], values["lightvae_decoder"],
                                              values["use_sol_vae"], values["use_crisp_vae"]).value
        except ValueError:
            decoder = ""
        latent = bool(values["latent_upscale"])
        edit = self.active_storyboard_edit(state)
        rt = (
            self.services.runtime()
            if callable(self.services.runtime)
            else RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])
        )
        try:
            routing = describe_h3_backend_routing(
                H3Request.from_values(request),
                rt,
                requested_values=request,
            )
        except Exception:
            routing = {
                "mode": "auto",
                "active_backend": "comfyui",
                "blocked": False,
                "tela_available": False,
                "headline": "ComfyUI",
                "reason": "Inspecting current settings…",
                "adaptations": [],
                "capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
            }
        backend_blocked = bool(routing.get("blocked"))
        readiness_msg = (
            " ".join(issues)
            or (str(routing["reason"]) if backend_blocked else readiness_line(ready))
        )
        return {
            "values": values, "writer": state["writer"], "global_llm": global_llm_summary(owner),
            "prompt": state["prompt"], "ui": state["ui"],
            "storyboard_edit": {"board": edit["board"], "scene": edit["scene"]} if edit else None,
            "media": {name: self.media_item(name, path) for name, path in state["media"].items()},
            "references": [{"tag": b.tag, "engine": b.engine_tag, "kind": b.kind, "slot": b.slot,
                            "unresolved": b.unresolved, "active": bool(b.engine_ordinal)}
                           for b in mapping.bindings],
            "reference_version": mapping.version,
            "locked": locked, "inactive": inactive, "issues": issues, "differences": differences,
            "decoder": decoder, "summary": self.services.describe({**request, "_backend_routing": routing}),
            "backend_routing": routing,
            "resolution": ("Latent upscale 64-pixel alignment · " if latent else "")
            + plain(layout.resolution_summary(values["width"], values["height"])),
            "readiness": {"ready": ready.ready and not issues and not backend_blocked,
                          "message": readiness_msg},
            "results": self.results(owner, state),
        }

    @staticmethod
    def media_item(name: str, path: str) -> dict[str, Any]:
        kind = "Picture" if name in IMAGE_SLOTS else "Video" if name in VIDEO_SLOTS else "Audio"
        # Uploads are kept under a random prefix; people see the name they chose.
        detail = re.sub(r"^[0-9a-f]{12}-", "", describe_reference(path, kind))
        return {"path": path, "kind": kind, "detail": detail,
                "url": media_file_url(API, path)}

    def capture_result_context(self, state: dict[str, Any]) -> dict[str, Any]:
        """Snapshot the active prompt, mode, timing, and references that produced a generation batch."""
        values = state["values"]
        mode = values["mode"]
        active = REFERENCE_SLOTS if mode == "Reference media" else FRAME_SLOTS if mode == "First / last frame" else ()
        return {
            "prompt": state["prompt"],
            "mode": mode,
            "duration": values["duration"],
            "width": values["width"],
            "height": values["height"],
            "media": {name: state["media"][name] for name in active if state["media"].get(name)},
            "references": state.get("references") or {},
        }

    def take_input(
        self,
        state: dict[str, Any],
        path: str,
        *,
        advice: str = "",
        context: dict[str, Any] | None = None,
    ) -> tuple[take_review.TakeReviewInput, ReferenceMap | None]:
        """Assemble the shared ``TakeReviewInput`` (take + prompt + refs + advice) for one H3 video."""
        saved = context if context is not None else (state.get("result_context") or {}).get(path)
        if isinstance(saved, dict):
            mode = str(saved.get("mode") or state["values"]["mode"])
            media = {name: item for name, item in (saved.get("media") or {}).items()
                     if name in MEDIA_FIELDS and item and Path(str(item)).is_file()}
            values = {
                **request_defaults(),
                "mode": mode,
                "duration": saved.get("duration", state["values"]["duration"]),
                "width": saved.get("width", state["values"]["width"]),
                "height": saved.get("height", state["values"]["height"]),
                "prompt": str(saved.get("prompt") or ""),
                **{name: None for name in MEDIA_FIELDS},
                **media,
            }
            mapping = _map_from(saved.get("references")).update(media, repair=True) if mode == "Reference media" else None
        else:
            values = self.request_values(state)
            mode = values["mode"]
            mapping = self.references(state) if mode == "Reference media" else None
        if mode == "Reference media" and mapping is not None:
            try:
                values = mapping.dense_values(values)
            except H3Error:
                mapping = ReferenceMap().update(values, repair=True)
                values = mapping.dense_media(values)
        return take_review.h3_take_input(path, values, advice=advice), mapping

    def results(self, owner: str, state: dict[str, Any]) -> dict[str, Any]:
        paths = [self.grant(owner, path) for path in state["results"]]
        videos = []
        for path in paths:
            take_input, _ = self.take_input(state, path)
            videos.append({
                "path": path,
                "name": Path(path).name,
                "url": media_file_url(API, path),
                "review": media_review.public(path),
                "llm_review": media_review.public_llm(path),
                "ref_count": len(take_input.references),
            })
        return {"videos": videos, "settings": render_snapshot(paths) if paths else ""}


def install_h3_page(app: FastAPI, services: H3PageServices, *, gpu: bool = True,
                    pages: H3PageState | None = None) -> H3PageState:
    """Serve the page at ``/h3/`` and its API under ``/h3/api``."""
    pages = pages if pages is not None else H3PageState(services)
    runs = {kind: Runs(busy=message) for kind, message in BUSY.items()}
    for follower in services.followers:
        def load(owner, follower=follower):
            if not (pages.services.root() / re.sub(r"[^\w-]", "_", owner) / "settings.json").is_file():
                return None
            return pages.followed(follower, pages.load(owner))

        follower.settings = Followed(load)

    def require_gpu():
        if not gpu:
            raise H3Error("Open MiniMax H3 in Studio to generate on the GPU.")

    def answer(owner: str, state: dict[str, Any], **extra) -> dict[str, Any]:
        return {"state": pages.describe(owner, state), "runs": run_payloads(owner), **extra}

    def run_payloads(owner: str) -> dict[str, Any]:
        return {kind: items.latest_public(owner, RUN_KEY) for kind, items in runs.items()}

    def edit(request: Request, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        return pages.edit(owner_of(request), change, answer)

    # The page --------------------------------------------------------------
    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        with pages.lock:
            state = pages.load(owner)
            pages.follow(owner, state)
            described = answer(owner, state)
        try:
            from h3_prompt_rewriter import BASE_MODEL_CHOICES as local_models
        except Exception:
            local_models = ()
        return {
            **described, "gpu": gpu, "defaults": setting_defaults(),
            "engines": [
                {"id": engine.id, "label": engine.label, "description": engine.description}
                for engine in engines_for_task("Video")
            ],
            "choices": {
                "h3_backend": [[label, val] for label, val in H3_BACKEND_CHOICES],
                "preset": list(PRESET_CHOICES),
                "mode": ["Text to video", "First / last frame", "Reference media"],
                "model_profile": list(catalog.MODEL_PROFILE_CHOICES),
                "generation_mode": ["Normal", "Turbo"],
                "turbo_variant": list(catalog.TURBO_SETTINGS),
                "scheduler": ["simple", "beta", "normal"],
                "auto_megapixels": list(catalog.AUTO_RESOLUTION_MEGAPIXEL_PRESETS),
                "attention_mode": attention_choices(),
                "sla_preset": list(catalog.SLA_PRESET_INPUTS),
                "sol_thresh_type": ["diag", "exact"],
                "sol_exact_mode": ["off", "exact_kv", "exact_kv_and_rows"],
                "cache_mode": list(catalog.CACHE_MODE_CHOICES),
                "accelerator_preset": list(catalog.H3_ACCELERATOR_PRESETS),
                "codecopsd_pruning": list(catalog.CODECOPSD_PRUNING_CHOICES),
                "fbcache_preset": ["Safe", "Fast", "Aggressive", "Custom"],
                "text_encoder": list(H3_TEXT_ENCODER_CHOICES),
                "video_encoder": ["Original", "LightVAE Lite"],
                "video_decoder": [item.value for item in VideoDecoder],
                "latent_upscaler_model": list(H3_LATENT_UPSCALER_MODEL_CHOICES),
                "latent_upscale_refine_lora": list(catalog.REFINEMENT_LORA_CHOICES),
                "latent_upscale_method": list(catalog.H3_LATENT_UPSCALE_METHODS),
                "temporal_latent_upscale_mode": list(catalog.H3_TEMPORAL_UPSCALE_MODES),
                "postprocess": list(catalog.GENERATION_POSTPROCESS_OPTIONS),
                "upscale_resolution": list(catalog.UPSCALE_RESOLUTION_PRESETS),
                "seedvr2_model": list(SEEDVR2_MODEL_CHOICES),
                "ltx25_model": list(LTX25_MODEL_CHOICES),
                "ref_image_size": ["match", "max"],
                "prompt_writer_backend": list(catalog.PROMPT_WRITER_BACKENDS),
                "local_prompt_base_model": list(local_models),
                "gemini_prompt_model": list(catalog.GEMINI_PROMPT_MODELS),
                "openai_model": list(catalog.OPENAI_PROMPT_MODELS),
                "input_slots": list(catalog.INPUT_IMAGE_UPSCALE_SLOTS),
                "input_preset": list(catalog.INPUT_IMAGE_FRAME_PRESETS),
                "input_model": list(catalog.INPUT_IMAGE_UPSCALE_MODELS),
            },
            "resolutions": {"draft": list(catalog.DRAFT_RESOLUTIONS), "fast": list(catalog.FAST_RESOLUTIONS),
                            "large": list(catalog.LARGE_RESOLUTIONS)},
            "input_presets": {name: size for name, size in catalog.INPUT_IMAGE_FRAME_PRESETS.items()},
            "limits": {"batch": [catalog.MIN_VIDEO_BATCH_COUNT, catalog.MAX_VIDEO_BATCH_COUNT],
                       "duration": [catalog.H3_MIN_DURATION_SECONDS, catalog.H3_MAX_DURATION_SECONDS],
                       "single_window_max": catalog.H3_SINGLE_WINDOW_MAX_SECONDS,
                       "face_refine_strength": list(catalog.FACE_REFINE_STRENGTH_RANGE),
                       "codecopsd_drop_rate": list(catalog.CODECOPSD_DROP_RATE_RANGE),
                       "silent_acting_strength": list(catalog.SILENT_ACTING_STRENGTH_RANGE)},
            "postprocess_kinds": {"ai": sorted(catalog.AI_POSTPROCESS_OPTIONS), "seedvr2": catalog.SEEDVR2_UPSCALE,
                                  "fixed_scale": list(catalog.RECAVSR_OPTIONS),
                                  "ltx": [catalog.LTX25_UPSCALE, catalog.LTX25_TILED_UPSCALE],
                                  "regenerate": list(catalog.H3_REGENERATE_MODELS)},
            "attention_locked": services.attention_backend not in {"sol", "sla"},
            "uses_pytorch_attention": uses_pytorch_attention(),
            "input_kandinsky_models": list(catalog.INPUT_IMAGE_KANDINSKY_OPTIONS),
            "default_input_model": catalog.DEFAULT_INPUT_IMAGE_UPSCALE_MODEL,
            "tela_capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
        }

    @app.post(f"{API}/backend", include_in_schema=False)
    @guarded
    def set_backend(request: Request, body: dict = Body(...)):
        rt = services.runtime() if callable(services.runtime) else None
        set_h3_backend_mode(str((body or {}).get("mode") or ""), runtime=rt)
        owner = owner_of(request)
        with pages.lock:
            state = pages.load(owner)
            return answer(owner, state)

    # Settings --------------------------------------------------------------
    @app.post(f"{API}/settings", include_in_schema=False)
    @guarded
    def change_settings(request: Request, body: dict = Body(...)):
        action = str(body.get("action") or "edit")
        changes = body.get("changes") or {}
        if not isinstance(changes, dict):
            raise H3Error("Send the changed settings by name.")
        return edit(request, lambda state: pages.apply(state, action, changes, body.get("size")))

    @app.post(f"{API}/writer", include_in_schema=False)
    @guarded
    def change_writer(request: Request, body: dict = Body(...)):
        defaults = writer_defaults()
        override_keys = {"gemini_prompt_model", "gemini_api_key", "openai_api_key", "openai_model", "openai_base_url"}

        changes = body.get("changes") or {}
        if not isinstance(changes, dict):
            raise H3Error("Send the changed writer settings by name.")

        def change(state):
            for name, value in changes.items():
                if name not in defaults:
                    raise H3Error(f"Unknown writer setting: {name}")
                if name == "prompt_writer_backend" and str(value or "").strip().lower() in {"global", "system"}:
                    state["writer"][name] = catalog.DEFAULT_PROMPT_WRITER_BACKEND
                    state["writer"].pop("_explicit_override", None)
                    continue
                state["writer"][name] = coerce(name, value, defaults[name])
                if name == "prompt_writer_backend" and value in {"Gemini", "OpenAI-compatible", "Local (Basalt)"}:
                    state["writer"]["_explicit_override"] = True
                elif name == "prompt_writer_backend" and value == "Local MiniMax-H3 8B":
                    state["writer"].pop("_explicit_override", None)
                elif name in override_keys:
                    state["writer"]["_explicit_override"] = True

        return edit(request, change)

    @app.post(f"{API}/empty", include_in_schema=False)
    @guarded
    def empty_draft(request: Request):
        def change(state):
            state.update(prompt="", media={}, references={}, storyboard_edit=None)
            pages.apply(state, "mode", {"mode": "Text to video"})

        return edit(request, change)

    @app.post(f"{API}/prompt", include_in_schema=False)
    @guarded
    def change_prompt(request: Request, body: dict = Body(...)):
        return edit(request, lambda state: state.update(prompt=str(body.get("prompt") or "")))

    @app.post(f"{API}/ui", include_in_schema=False)
    @guarded
    def change_ui(request: Request, body: dict = Body(...)):
        """What only the page reads: the open Fine-tune group, the chosen ratio and size."""
        ui = validate_ui_patch(body)
        return edit(request, lambda state: state.update(ui=ui))

    # Media -----------------------------------------------------------------
    def slot_of(name) -> str:
        if name not in MEDIA_FIELDS:
            raise H3Error("Unknown media slot.")
        return name

    def allowed(slot: str):
        if slot in IMAGE_SLOTS:
            return catalog.IMAGE_EXTENSIONS
        return catalog.VIDEO_EXTENSIONS if slot in VIDEO_SLOTS else catalog.AUDIO_EXTENSIONS

    def forget_references(state, tags):
        mapping = _map_from(state.get("references"))
        state["references"] = _map_to(ReferenceMap(mapping.version + 1,
            tuple(binding for binding in mapping.bindings if binding.tag not in tags)))
        for tag in tags:
            state["prompt"] = state["prompt"].replace(tag, "")
        state["prompt"] = state["prompt"].strip()

    def leave_empty_reference_mode(state):
        if state["values"]["mode"] == "Reference media" and not any(state["media"].get(slot) for slot in REFERENCE_SLOTS):
            pages.apply(state, "mode", {"mode": "Text to video"})

    def place(request: Request, slot: str, path: str | None,
              *, guide=False, prompt=None, expected_prompt="", expected_path="") -> dict[str, Any]:
        def change(state):
            if guide:
                if (state["media"].get(slot) or "") != expected_path:
                    raise H3Error("Video references changed. Reopen the guide and choose a slot.")
                if prompt is not None and state["prompt"].replace("\r\n", "\n") != expected_prompt:
                    raise H3Error("The prompt changed. Reopen the guide to review it.")
                if state["values"]["mode"] != "Reference media":
                    pages.apply(state, "mode", {"mode": "Reference media"})
                if prompt is not None:
                    state["prompt"] = prompt
            if path:
                state["media"][slot] = path
            else:
                state["media"].pop(slot, None)
                for kind, prefix, _limit in KINDS:
                    if slot.startswith(f"{prefix}_"):
                        forget_references(state, {f"<{kind} {slot.removeprefix(prefix + '_')}>"})
                        leave_empty_reference_mode(state)
            pages.apply(state, slot, {})

        return edit(request, change)

    @app.post(f"{API}/media/upload", include_in_schema=False)
    @guarded
    def upload_media(request: Request, slot: str, file: UploadFile = File(...), guide: bool = Form(False),
                     prompt: str | None = Form(None), expected_prompt: str = Form(""),
                     expected_path: str = Form("")):
        owner = owner_of(request)
        name = slot_of(slot)
        # Browsers serialize multipart text fields with CRLF.
        expected_prompt = expected_prompt.replace("\r\n", "\n")
        if prompt is not None:
            prompt = prompt.replace("\r\n", "\n")
        if guide and not name.startswith("ref_video_"):
            raise H3Error("Choose a video reference for the motion guide.")
        return place(request, name, str(_spool(file, pages.uploads(owner), allowed(name))),
                     guide=guide, prompt=prompt, expected_prompt=expected_prompt, expected_path=expected_path)

    @app.post(f"{API}/media/library", include_in_schema=False)
    @guarded
    def media_from_library(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        name = slot_of(body.get("slot"))
        if name not in IMAGE_SLOTS:
            raise H3Error("The media library isn't available here.")
        source = library_source(services.library(), str(body.get("source") or ""))
        return place(request, name, pages.keep(owner, source))

    @app.post(f"{API}/media/clear", include_in_schema=False)
    @guarded
    def clear_media(request: Request, body: dict = Body(...)):
        return place(request, slot_of(body.get("slot")), None)

    @app.post(f"{API}/references/confirm", include_in_schema=False)
    @guarded
    def confirm_references(request: Request):
        def change(state):
            mapping = pages.references(state)
            missing = [binding.tag for binding in mapping.bindings
                       if not binding.engine_ordinal and binding.tag in state["prompt"]]
            if missing:
                forget_references(state, set(missing))
                leave_empty_reference_mode(state)
            pages.references(state, repair=True)

        return edit(request, change)

    install_media_routes(app, API, pages)

    # Long work -------------------------------------------------------------
    def start(owner: str, kind: str, work: Callable[[H3Run], None]) -> dict[str, Any]:
        run = H3Run(owner, RUN_KEY, kind)
        run.status = "Starting…"
        runs[kind].start(run, work)
        return {"runs": run_payloads(owner)}

    def job_values(state: dict[str, Any]) -> tuple[list[Any], tuple[int, ...]]:
        """The positional request and its media positions, as the Generate button captured them."""
        names = ("batch_count", *GENERATION_FIELDS, "preset")
        captured = pages.request_values(state)
        mode = captured["mode"]
        if mode == "Reference media":
            captured = pages.references(state).dense_values(captured)
        active = REFERENCE_SLOTS if mode == "Reference media" else FRAME_SLOTS if mode == "First / last frame" else ()
        for name in MEDIA_FIELDS:
            if name not in active:
                captured[name] = None
        plan = services.resolve(captured)
        if plan.issues:
            raise H3Error(" ".join(plan.issues))
        ready = generation_readiness(mode, captured["prompt"], captured["first_image"], captured["last_image"],
                                     [captured[name] for name in REFERENCE_SLOTS])
        if not ready.ready:
            raise H3Error(readiness_line(ready))
        return ([captured[name] for name in names],
                tuple(index for index, name in enumerate(names) if name in active and captured[name]))

    @app.post(f"{API}/generate", include_in_schema=False)
    @guarded
    def generate(request: Request):
        require_gpu()
        owner = owner_of(request)
        session = session_of(request)
        with pages.lock:
            state = pages.load(owner)
            values, media_indices = job_values(state)
            edit = pages.active_storyboard_edit(state)
        count = int(values[0])

        def work(run: H3Run):
            job = JOBS.accept(owner, "h3", values, callback=JOBS.callbacks["h3"], key=uuid.uuid4().hex,
                              media_indices=media_indices, output_indices=(0, 1, 2, 3))
            run.job_id = job.id
            for update in execute_accepted(job.id, session):
                for index in range(min(4, len(update))):
                    sets, value = _update_value(update[index])
                    if sets:
                        path = _path_of(value)
                        if path:
                            run.results[index] = path
                        else:
                            run.results.pop(index, None)
                status = _update_value(update[7])[1] if len(update) > 7 else None
                if isinstance(status, str) and status:
                    run.status = status
                    if re.match(r"^(?:Video \d+/\d+ · )?Error:\s*", status):
                        headline = status.splitlines()[0].strip()
                        run.error = headline if not run.error else f"{run.error}\n{headline}"
                run.revision += 1
            finished = [run.results[index] for index in sorted(run.results) if index < count]
            captured_context = pages.capture_result_context(state)
            for path in finished:
                # In the background: score with prompt + active references and add library tags.
                take_input, _ = pages.take_input(state, path, context=captured_context)
                take_review.schedule_take_score(
                    take_input,
                    api_key=state["writer"].get("gemini_api_key") or "",
                    enabled=bool(state["writer"].get("review", True)),
                )
            if finished:
                with pages.lock:
                    latest = pages.load(owner)
                    latest["results"] = finished
                    latest["result_context"] = {path: captured_context for path in finished}
                    if edit:
                        candidates = latest["storyboard_edits"].setdefault(edit["board"], {})
                        previous = candidates.get(edit["scene"], [])
                        known_paths = {item["path"] for item in previous}
                        candidates[edit["scene"]] = [
                            {"id": uuid.uuid4().hex, "path": path, "name": Path(path).name,
                             "prefix_frames": edit["prefix_frames"]}
                            for path in dict.fromkeys(finished) if path not in known_paths and Path(path).is_file()
                        ] + [item for item in previous if Path(item["path"]).is_file()]
                    pages.save(owner, latest)

        return start(owner, GENERATE, work)

    @app.post(f"{API}/enhance", include_in_schema=False)
    @guarded
    def enhance(request: Request):
        owner = owner_of(request)
        with pages.lock:
            state = pages.load(owner)
            original = pages.request_values(state)
            mapping = pages.references(state)
            writer = dict(state["writer"])
        current = mapping.dense_values(original) if original["mode"] == "Reference media" else original
        use_local_8b = writer["prompt_writer_backend"] == "Local MiniMax-H3 8B"
        effective_backend = (
            writer["prompt_writer_backend"]
            if use_local_8b or writer.get("_explicit_override")
            else "global"
        )
        arguments = [
            current["prompt"], effective_backend, writer["local_prompt_base_model"],
            writer["local_prompt_max_tokens"], writer["local_prompt_temperature"], writer["local_prompt_top_p"],
            writer["local_prompt_greedy"], writer["local_prompt_seed"], writer["gemini_prompt_model"],
            writer["gemini_api_key"], writer["openai_api_key"], current["mode"], current["first_image"],
            current["last_image"], *(current[name] for name in REFERENCE_SLOTS), current["duration"],
            current["width"], current["height"], "Video", current["image_frames"],
            *(current[f"fl2va_audio_{i}"] for i in range(1, 4)),
        ]

        def work(run: H3Run):
            run.status = "Writing…"
            suggestion, status = services.enhance(*arguments, openai_model=writer["openai_model"],
                                                  openai_base_url=writer["openai_base_url"] or None)
            if original["mode"] == "Reference media":
                suggestion = mapping.restore_prompt(suggestion)
            run.original = original["prompt"]
            if suggestion == original["prompt"]:
                run.status = status
                return
            run.suggestion = suggestion
            run.status = f"{status} Preview ready; choose Accept or Keep original."

        return start(owner, ENHANCE, work)

    def resolve_runtime() -> RuntimeConfig:
        if services.runtime is not None:
            return services.runtime()
        return RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])

    def owned_result_path(state: dict[str, Any], raw_path: Any) -> str:
        path = str(raw_path or "").strip()
        if not path or path not in state["results"]:
            raise H3Error("Choose a generated video from the current results first.")
        if not Path(path).is_file():
            raise H3Error("This generated video is no longer available on disk.")
        return path

    def restore_reference_tags(prompt: str, mapping: ReferenceMap | None) -> str:
        return mapping.restore_known_tags(prompt) if mapping is not None else prompt

    @app.post(f"{API}/take/review", include_in_schema=False)
    @guarded
    def review_take(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        advice = str(body.get("advice") or "").strip()
        requested_model = str(body.get("model") or "").strip()
        with pages.lock:
            state = pages.load(owner)
            path = owned_result_path(state, body.get("path"))
            take_input, mapping = pages.take_input(state, path, advice=advice)
            writer = dict(state["writer"])
        model = requested_model or writer.get("gemini_prompt_model") or catalog.DEFAULT_GEMINI_PROMPT_MODEL
        if model not in catalog.GEMINI_PROMPT_MODELS:
            raise H3Error(f"Unsupported Gemini model: {model}")

        def work(run: H3Run):
            run.target_path = path
            run.status = f"Reviewing take with {model}…"
            reviewed = take_review.review_take_with_gemini(
                take_input,
                model=model,
                api_key=writer.get("gemini_api_key") or "",
                runtime=resolve_runtime(),
                save=True,
                transform_prompt=lambda prompt: restore_reference_tags(prompt, mapping),
            )
            run.review = reviewed
            run.status = f"Reviewed with {reviewed['model']} using {reviewed['ref_count']} reference(s)."

        return start(owner, REVIEW, work)

    @app.post(f"{API}/take/score", include_in_schema=False)
    @guarded
    def score_take(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        advice = str(body.get("advice") or "").strip()
        with pages.lock:
            state = pages.load(owner)
            path = owned_result_path(state, body.get("path"))
            take_input, _ = pages.take_input(state, path, advice=advice)
            writer = dict(state["writer"])

        def work(run: H3Run):
            run.target_path = path
            run.status = "Scoring take with Gemini Decision…"
            scored = take_review.score_take(
                take_input,
                api_key=writer.get("gemini_api_key") or "",
                save=True,
            )
            run.review = scored
            value = scored.get("score") if scored.get("score") is not None else scored.get("fit")
            label = scored.get("score_label") or scored.get("label") or ""
            run.status = f"Scored {value} · {label}." if label else f"Scored {value}."

        return start(owner, SCORE, work)

    @app.post(f"{API}/takes/rank", include_in_schema=False)
    @guarded
    def rank_takes(request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        with pages.lock:
            state = pages.load(owner)
            raw_paths = body.get("paths") or state.get("results") or []
            seen: set[str] = set()
            valid_paths: list[str] = []
            for p in raw_paths:
                sp = str(p or "").strip()
                if not sp or sp in seen:
                    continue
                valid = owned_result_path(state, sp)
                seen.add(valid)
                valid_paths.append(valid)
            if not valid_paths:
                raise H3Error("Choose at least one generated video take to rank.")
            take_input, _ = pages.take_input(state, valid_paths[0])
            writer = dict(state.get("writer") or {})
        api_key = str(body.get("gemini_api_key") or writer.get("gemini_api_key") or "")
        prompt = str(body.get("prompt") or take_input.prompt or state.get("prompt") or "")
        with _llm_gemini.owner_context(owner):
            ranked = take_review.rank_takes_comparative(
                valid_paths,
                prompt=prompt,
                references=list(take_input.references)[:4],
                api_key=api_key,
            )
        return {"ranking": ranked}

    @app.post(f"{API}/input-upscale", include_in_schema=False)
    @guarded
    def input_upscale(request: Request, body: dict = Body(...)):
        require_gpu()
        owner = owner_of(request)
        session = session_of(request)
        with pages.lock:
            media = pages.load(owner)["media"]
        slots = [slot for slot in body.get("slots") or [] if slot in catalog.INPUT_IMAGE_UPSCALE_SLOTS]
        if not slots:
            raise H3Error("Choose at least one image to upscale.")
        model = str(body.get("model") or catalog.DEFAULT_INPUT_IMAGE_UPSCALE_MODEL)
        if model not in catalog.INPUT_IMAGE_UPSCALE_MODELS:
            raise H3Error("Choose an input upscaler from the list.")
        values = [slots, model,
                  int(body.get("seed", -1)), bool(body.get("force_offload")), int(body.get("width") or 1920),
                  int(body.get("height") or 1920), *(media.get(name) for name in IMAGE_SLOTS)]
        media_indices = tuple(6 + index for index, name in enumerate(IMAGE_SLOTS) if media.get(name))

        def work(run: H3Run):
            job = JOBS.accept(owner, "h3-input", values, callback=JOBS.callbacks["h3-input"], key=uuid.uuid4().hex,
                              media_indices=media_indices, output_indices=tuple(range(len(UPSCALE_OUTPUTS))))
            run.job_id = job.id
            replaced: dict[str, str] = {}
            for update in execute_accepted(job.id, session):
                for index, name in enumerate(UPSCALE_OUTPUTS):
                    sets, value = _update_value(update[index]) if index < len(update) else (False, None)
                    if sets and (path := _path_of(value)) and path != media.get(name):
                        replaced[name] = path
                if len(update) > len(UPSCALE_OUTPUTS):
                    sets, files = _update_value(update[len(UPSCALE_OUTPUTS)])
                    if sets and files:
                        run.files = [pages.grant(owner, _path_of(item)) for item in files if _path_of(item)]
                status = _update_value(update[-1])[1]
                if isinstance(status, str) and status:
                    run.status = plain(status)
                run.revision += 1
            if replaced:
                with pages.lock:
                    latest = pages.load(owner)
                    for name, path in replaced.items():
                        # A completed job may update only the input it started with.
                        if not media.get(name) or latest["media"].get(name) != media[name]:
                            continue
                        target = pages.uploads(owner) / f"{uuid.uuid4().hex[:12]}-{Path(path).name}"
                        shutil.copy2(path, target)
                        latest["media"][name] = str(target)
                    pages.save(owner, latest)

        return start(owner, UPSCALE, work)

    @app.post(f"{API}/compile-trt", include_in_schema=False)
    @guarded
    def compile_trt(request: Request):
        require_gpu()
        owner = owner_of(request)
        if services.compile_trt is None:
            raise H3Error("TensorRT isn't available here.")

        def work(run: H3Run):
            run.status = "Compiling the TensorRT VAE engine…"
            with JOBS.maintenance("trt-compile"):
                run.status = plain(services.compile_trt())

        return start(owner, COMPILE, work)

    @app.get(f"{API}/run", include_in_schema=False)
    @guarded
    def read_runs(request: Request, state: bool = False):
        owner = owner_of(request)
        found: dict[str, Any] = {"runs": run_payloads(owner)}
        generation = runs[GENERATE].latest(owner, RUN_KEY)
        if generation is not None:
            found["progress"] = [{"index": index, "path": path, "name": Path(path).name,
                                  "url": media_file_url(API, pages.grant(owner, path))}
                                 for index, path in sorted(generation.results.items())]
        upscaled = runs[UPSCALE].latest(owner, RUN_KEY)
        if upscaled is not None:
            found["files"] = [{"name": Path(path).name, "url": media_file_url(API, path, download=True)}
                              for path in upscaled.files]
        if state:
            with pages.lock:
                found["state"] = pages.describe(owner, pages.load(owner))
        return found

    @app.post(f"{API}/interrupt", include_in_schema=False)
    @guarded
    def stop(request: Request, body: dict = Body(default={})):
        require_gpu()
        owner = owner_of(request)
        kind = body.get("kind") or GENERATE
        if kind not in (GENERATE, UPSCALE):
            raise H3Error("Unknown step.")
        run = runs[kind].active(owner, RUN_KEY)
        family = "h3" if kind == GENERATE else "h3-input"
        message = interrupt_active_run(request, run, family, services.interrupt)
        return {"message": message, "runs": run_payloads(owner)}

    return pages
