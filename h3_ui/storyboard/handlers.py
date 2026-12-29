"""Storyboard actions behind the page: create, write prompts, switch takes, join and run takes on the GPU."""

from __future__ import annotations

import json
import logging
import random
import struct
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from time import monotonic
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from h3_app import media_review, storyboard as sb, take_review
from h3_app.catalog import (
    DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL, DEFAULT_PROMPT_WRITER_BACKEND,
)
from h3_app.errors import H3Error
from h3_app.generation.construct_graph import StoryboardGraph
from h3_app.jobs import CURRENT_JOB, JobCancelled
from h3_app.llm import decisions
from h3_app.staging import stage_file
from h3_app.storyboard import clip, subtitles
from h3_app.storyboard.text import parse_scenes
from h3_app.storyboard.writer import rewrite_story
from h3_ui.job_admission import require_owner

from .api import StoryboardApiHandlers
from .payload import clock

# The prompt writer settings come from the MiniMax H3 tab, in enhance_h3_prompt's order.
REFERENCE_FIELDS = (
    *(f"ref_image_{number}" for number in range(1, 10)),
    *(f"ref_video_{number}" for number in range(1, 4)),
    *(f"ref_audio_{number}" for number in range(1, 4)),
    *(f"fl2va_audio_{number}" for number in range(1, 4)),
)
WRITER_FIELDS = (
    "prompt_writer_backend", "local_prompt_base_model", "local_prompt_max_tokens", "local_prompt_temperature",
    "local_prompt_top_p", "local_prompt_greedy", "local_prompt_seed", "gemini_prompt_model", "gemini_api_key",
    "openai_api_key", "openai_model", "openai_base_url",
)
# What a writer setting is when neither the MiniMax H3 tab nor the page gave one.
WRITER_DEFAULTS = {
    "prompt_writer_backend": DEFAULT_PROMPT_WRITER_BACKEND, "gemini_prompt_model": DEFAULT_GEMINI_PROMPT_MODEL,
    "gemini_api_key": "", "openai_api_key": "", "openai_model": DEFAULT_OPENAI_PROMPT_MODEL, "openai_base_url": None,
    "local_prompt_base_model": "", "local_prompt_max_tokens": 512, "local_prompt_temperature": 0.7,
    "local_prompt_top_p": 0.9, "local_prompt_greedy": False, "local_prompt_seed": 0,
}
RETRY_SCENE = "quality_retry"
GENERATE_SCENE, GENERATE_REMAINING, SWITCH_AND_REGENERATE = "scene", "remaining", "switch"
GENERATE_WITH_H3_SETTINGS = "scene_h3_settings"
GENERATE_SUBTITLES = "subtitles"
LOG = logging.getLogger(__name__)
# Video tails staged in ComfyUI's input for the scene that continues them.
TAIL_CATEGORY = "storyboard_tails"


@dataclass(frozen=True)
class StoryboardServices:
    """The storyboard store, one H3 take generator, request defaults, Media and the prompt writer."""

    service: Callable[[], sb.StoryboardService]
    # (generate values, StoryboardGraph, outputs dict) → GenerationUpdate iterator
    generate_take: Callable[..., Iterator[Any]] | None
    request_defaults: Callable[[], dict[str, Any]]
    publish: Callable[[Path, dict[str, Any]], None]
    # enhance_h3_prompt(**values) → (prompt, status)
    enhance_prompt: Callable[..., tuple[str, str]] | None = None
    free_gpu: Callable[[], Any] | None = None


@dataclass(frozen=True)
class MediaLibrary:
    """The media library's image index, for picking scene pictures."""

    index: Any
    refresh_page: Callable[..., Any]
    validate_path: Callable[..., Any]


def made(scene) -> str:
    """What a run did to a scene: a video from Media is prepared, any other scene generated."""
    return "prepared" if sb.is_media(scene) else "generated"


def latent_prefix_frames(path: Path) -> int:
    """``h3_prefix_frames`` from a safetensors header, without loading tensors."""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > 1 << 24:
            raise H3Error(f"{path.name} is not a storyboard latent.")
        header = json.loads(handle.read(length))
    return int(header.get("__metadata__", {}).get("h3_prefix_frames", 0))


def _continuation_writer_inputs(service: sb.StoryboardService, board, index, backend, directory: Path) -> dict[str, Any]:
    previous = board["scenes"][index - 1]
    take = sb.active_take(board, previous)
    raw_video = Path(take["video"]) if take and take.get("video") else None
    video = (raw_video if raw_video.is_absolute() else service.output_path(raw_video)) if raw_video else None
    if sb.is_media(previous) and (
        not video or not video.is_file() or take["inputs"] != sb.scene_inputs(board, index - 1)
    ):
        source = previous.get("video")
        video = None
        if source:
            raw_source = Path(source)
            source_path = raw_source if raw_source.is_absolute() else service.output_path(raw_source)
            if source_path.is_file():
                start, end = sb.video_range(previous)
                width, height = sb.canvas(board["profile"])
                video = clip.conform(
                    source_path, directory / "previous-scene.mp4", start=start, end=end,
                    fit=previous.get("fit", sb.RESIZE), width=width, height=height,
                    has_audio=bool((previous.get("video_info") or {}).get("audio")),
                )

    context = (
        "This storyboard scene continues directly from the preceding scene through an inherited opening overlap. "
        "Carry forward the subjects, positions, camera, and ongoing action at the preceding scene's ending. "
        "Then develop the new action requested below. Do not replay the preceding scene or add a cut at the join. "
        "The preceding scene is context for the rewrite only. Do not assign it a generation reference label."
    )
    media = None
    if video and video.is_file():
        media = video if backend == "Gemini" else clip.still(video, None, directory / "previous-scene.jpg")
    elif previous.get("prompt", "").strip():
        context += "\n\nPreceding scene's written prompt (no video available):\n" + previous["prompt"].strip()
    return {"continuation_context": context, "continuation_media": media}


class StoryboardHandlers(StoryboardApiHandlers):
    def __init__(self, services: StoryboardServices):
        self.services = services
        self.library: MediaLibrary | None = None
        # owner → the MiniMax H3 tab's values when that browser last opened Storyboard. The page
        # sits outside Gradio, so it can't read them; API keys here stay in memory only.
        self.settings: dict[str, dict[str, dict[str, Any]]] = {}
        # storyboard id → the scene a run is generating now (shared across browser owners).
        self.running_scene: dict[str, str] = {}
        # storyboard ids asked to stop gracefully after the currently running scene finishes.
        self.stop_after_current: set[str] = set()

    @property
    def service(self) -> sb.StoryboardService:
        return self.services.service()

    def capture_settings(self, owner, profile_values: dict[str, Any], writer_values: dict[str, Any]):
        self.settings[owner] = {"profile": profile_values, "writer": writer_values}

    def _profile_for(self, owner) -> dict[str, Any]:
        defaults = self.services.request_defaults()
        captured = self.settings.get(owner, {}).get("profile", {})
        return sb.make_profile({**defaults, **captured}, defaults)

    # Storyboards -----------------------------------------------------------
    def rewrite_story(self, story, connect, seconds, count, writer: dict[str, Any]) -> str:
        return rewrite_story(story, connect, seconds, count, runtime=self.service.runtime(), **writer)

    def create(self, owner, name, story, connect, seconds) -> str:
        link = sb.CUT if connect == sb.CUT else sb.FLOW
        scenes = []
        for number, (text, length) in enumerate(parse_scenes(story), 1):
            if length is not None and length not in sb.SCENE_SECONDS:
                raise H3Error(f"Scene {number} asks for {length} s; a scene is {sb.SCENE_SECONDS[0]} "
                              f"to {sb.SCENE_SECONDS[-1]} seconds.")
            scenes.append(sb.new_scene(sb.title_from(text), text, seconds=length or int(seconds), link=link))
        return self.service.create(owner, name, self._profile_for(owner), scenes=scenes)

    def create_from_soundstage(self, owner: str, project_name: str, *, usual_seconds: int = 8) -> str:
        """Create a Storyboard from a saved Soundstage project using its visual shot plan and cast."""
        from h3_app.storyboard.bridge import soundstage_plan

        store = getattr(self.service, "store", None)
        if store is None or not hasattr(store, "soundstage_project"):
            raise H3Error("Soundstage projects aren't available in this workspace.")
        try:
            project_data, result = store.soundstage_project(str(project_name or "").strip())
        except ValueError as exc:
            raise H3Error(str(exc)) from exc
        spec, cast_files = soundstage_plan(str(project_name).strip(), project_data,
                                          for_import=True, usual_seconds=int(usual_seconds),
                                          runtime=self.service.runtime(), result=result)
        if not spec["scenes"]:
            raise H3Error(f'Soundstage project "{project_name}" has no visual shots or script text to import.')
        cast = [(member["name"], path) for member, path in zip(spec["cast"], cast_files, strict=True)]
        storyboard_id, _ = self._create_from_plan(owner, spec, [], self._profile_for(owner), local_cast=cast)
        return storyboard_id

    def request_stop_after_current(self, storyboard_id: str) -> None:
        self.stop_after_current.add(storyboard_id)

    def current_h3_profile(self, owner):
        if "profile" not in self.settings.get(owner, {}):
            raise H3Error("Open MiniMax H3 in Studio first so Storyboard can read your current settings.")
        return self._profile_for(owner)

    def apply_profile(self, owner, storyboard_id, *, skip_resolution: bool = False):
        return self.service.apply_profile(
            owner,
            storyboard_id,
            self.current_h3_profile(owner),
            skip_resolution=skip_resolution,
        )

    def enhance(self, owner, storyboard_id, scene_id, writer: dict[str, Any] | None = None) -> str:
        """Improve the scene's prompt with the MiniMax H3 prompt writer and its settings."""
        if self.services.enhance_prompt is None:
            raise H3Error("The prompt writer isn't available here.")
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        # Checked before cast tags are added, which would otherwise pass for a prompt.
        if not board["scenes"][index]["prompt"].strip():
            raise H3Error("Write a prompt first, then improve it.")
        values = sb.scene_request_values(board, index, self.services.request_defaults(), seed=0)
        settings = dict(WRITER_DEFAULTS)
        # The MiniMax H3 tab's choices win; the page's fill what it left blank.
        for chosen in (writer or {}, self.settings.get(owner, {}).get("writer") or {}):
            settings.update({name: value for name, value in chosen.items() if value not in (None, "")})
        backend = settings["prompt_writer_backend"]
        with ExitStack() as stack:
            continuation = {}
            if sb.flows_from_previous(board, index):
                directory = Path(stack.enter_context(TemporaryDirectory(prefix="storyboard-rewrite-")))
                continuation = _continuation_writer_inputs(self.service, board, index, backend, directory)
            prompt, status = self.services.enhance_prompt(
                prompt=values["prompt"], backend=backend,
                local_base_model=settings["local_prompt_base_model"],
                local_max_new_tokens=settings["local_prompt_max_tokens"],
                local_temperature=settings["local_prompt_temperature"], local_top_p=settings["local_prompt_top_p"],
                local_greedy=settings["local_prompt_greedy"], local_seed=settings["local_prompt_seed"],
                gemini_model=settings["gemini_prompt_model"], gemini_api_key=settings["gemini_api_key"],
                openai_api_key=settings["openai_api_key"], mode=values["mode"],
                first_image=values["first_image"], last_image=values["last_image"],
                **{key: values[key] for key in REFERENCE_FIELDS},
                duration=values["duration"], width=values["width"], height=values["height"],
                openai_model=settings["openai_model"], openai_base_url=settings["openai_base_url"],
                **continuation,
            )
        # The writer reports failures in its status and hands back the original prompt.
        if "failed" in str(status).lower() or not str(prompt).strip():
            raise H3Error(f"Prompt unchanged. {status or 'The prompt writer returned nothing.'}")
        # Cast tags are added at generation; keep the writer's text without them.
        for tag in (f"{name} is <Picture {n}>." for n, name in enumerate(board["scenes"][index]["cast"], 1)):
            prompt = prompt.replace(tag, "").strip()
        self.service.update_scene(owner, storyboard_id, scene_id, prompt=prompt)
        return str(status)

    def _gemini_review_settings(self, owner, overrides: dict[str, Any] | None = None) -> tuple[str, str]:
        """Resolve (gemini_model, gemini_api_key) for Gemini-only take review and scoring."""
        captured = (self.settings.get(owner, {}) or {}).get("writer") or {}
        chosen = overrides or {}
        model = (
            str(chosen.get("model") or chosen.get("gemini_prompt_model") or "").strip()
            or str(captured.get("gemini_prompt_model") or "").strip()
            or DEFAULT_GEMINI_PROMPT_MODEL
        )
        key = (
            str(chosen.get("gemini_api_key") or "").strip()
            or str(captured.get("gemini_api_key") or "").strip()
        )
        return model, key

    def review_take(
        self,
        owner,
        storyboard_id,
        scene_id,
        take_id,
        *,
        advice: str = "",
        model: str = "",
        gemini_api_key: str = "",
    ) -> dict[str, Any]:
        """Review one generated take with Gemini (video+audio) and produce a finetuned prompt."""
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        take_input, cast_names = take_review.storyboard_take_input(
            board, index, take_id, cast_dir=self.service.cast_dir(storyboard_id), advice=advice,
        )
        chosen_model, chosen_key = self._gemini_review_settings(
            owner, {"model": model, "gemini_api_key": gemini_api_key},
        )
        return take_review.review_take_with_gemini(
            take_input,
            model=chosen_model,
            api_key=chosen_key,
            runtime=self.service.runtime(),
            save=True,
            transform_prompt=lambda prompt: take_review.strip_cast_tags(prompt, cast_names),
        )

    def score_take(
        self,
        owner,
        storyboard_id,
        scene_id,
        take_id,
        *,
        advice: str = "",
        gemini_api_key: str = "",
    ) -> dict[str, Any]:
        """Score one generated take with Gemini Decision using the same take + prompt + refs + advice."""
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        take_input, _ = take_review.storyboard_take_input(
            board, index, take_id, cast_dir=self.service.cast_dir(storyboard_id), advice=advice,
        )
        _, chosen_key = self._gemini_review_settings(owner, {"gemini_api_key": gemini_api_key})
        return take_review.score_take(take_input, api_key=chosen_key, save=True)

    def _schedule_batch_scores(
        self,
        owner,
        storyboard_id: str,
        board: dict[str, Any],
        targets: list[tuple[int, str]],
        *,
        gemini_api_key: str = "",
    ) -> dict[str, int]:
        """Schedule background Gemini Decision scoring for unscored (or previously failed) takes."""
        if not decisions.enabled():
            raise H3Error("Gemini Decision scoring is turned off (H3_DECISION=0).")
        _, chosen_key = self._gemini_review_settings(owner, {"gemini_api_key": gemini_api_key})
        resolved_key = decisions.key_or_none(chosen_key)
        if resolved_key is None:
            raise H3Error("Set GEMINI_API_KEY or GEMINI_FREE_API_KEY, or enter a Gemini key in System.")

        scheduled = 0
        already_scored = 0
        pending = 0
        skipped = 0
        cast_dir = self.service.cast_dir(storyboard_id)
        seen_takes: set[str] = set()

        for scene_index, take_id in targets:
            if not take_id or take_id in seen_takes:
                continue
            seen_takes.add(take_id)
            scene = board["scenes"][scene_index]
            take = (board.get("takes") or {}).get(take_id)
            if (
                sb.is_media(scene)
                or take is None
                or take_id not in scene.get("takes", ())
                or sb.is_imported_take(take)
            ):
                skipped += 1
                continue
            video = take.get("video")
            if not video or not Path(video).is_file():
                skipped += 1
                continue
            existing = media_review.public(video)
            status = existing.get("status") if existing else None
            if status == media_review.DONE:
                already_scored += 1
                continue
            if status == media_review.PENDING:
                pending += 1
                continue
            try:
                take_input, _ = take_review.storyboard_take_input(
                    board, scene_index, take_id, cast_dir=cast_dir,
                )
            except H3Error:
                skipped += 1
                continue
            if not take_input.prompt.strip() and not take_input.references:
                skipped += 1
                continue
            if take_review.schedule_take_score(take_input, api_key=resolved_key, enabled=True):
                scheduled += 1
            else:
                skipped += 1

        return {
            "scheduled": scheduled,
            "already_scored": already_scored,
            "pending": pending,
            "skipped": skipped,
        }

    def score_scene_takes(
        self,
        owner,
        storyboard_id: str,
        scene_id: str,
        *,
        gemini_api_key: str = "",
    ) -> dict[str, int]:
        """Batch-score every unscored generated take in one scene."""
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        if sb.is_media(scene):
            raise H3Error("Scoring applies to generated takes, not Video from Media scenes.")
        targets = [(index, take_id) for take_id in scene.get("takes", ())]
        return self._schedule_batch_scores(
            owner, storyboard_id, board, targets, gemini_api_key=gemini_api_key,
        )

    def score_board_in_use_takes(
        self,
        owner,
        storyboard_id: str,
        *,
        gemini_api_key: str = "",
    ) -> dict[str, int]:
        """Batch-score every unscored in-use generated take across the storyboard."""
        board = self.service.load(owner, storyboard_id)
        targets = [
            (index, scene["in_use"])
            for index, scene in enumerate(board["scenes"])
            if not sb.is_media(scene)
            and scene.get("in_use")
            and not sb.is_imported_take((board.get("takes") or {}).get(scene["in_use"]))
        ]
        return self._schedule_batch_scores(
            owner, storyboard_id, board, targets, gemini_api_key=gemini_api_key,
        )

    # Takes -----------------------------------------------------------------
    def depends_on(self, board, index) -> list[int]:
        """Later scenes that have a take made from this scene's take, through unbroken continues."""
        return [later for later in sb.affected_by(board, index) if board["scenes"][later]["in_use"]]

    def take_switch_question(self, board, index) -> str | None:
        """What to ask before switching this scene's take, or None when nothing depends on it."""
        affected = self.depends_on(board, index)
        if not affected:
            return None
        numbers = " and ".join(str(later + 1) for later in affected)
        after = sb.affected_by(board, index)[-1] + 1
        stop = (f" Scene {after + 1} starts fresh, so it and the scenes after it stay as they are."
                if after < len(board["scenes"]) else "")
        return (f"Scene {numbers} continue{'s' if len(affected) == 1 else ''} from this scene and will need "
                f"regenerating.{stop}")

    def use_take(self, owner, storyboard_id, scene_id, take_id, *, confirmed=False) -> str | None:
        """Switch, or return the question to ask first when later scenes continue from this one."""
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        if board["scenes"][index]["in_use"] == take_id:
            return None
        question = None if confirmed else self.take_switch_question(board, index)
        if question is None:
            self.service.use_take(owner, storyboard_id, scene_id, take_id)
        return question

    # Joining ---------------------------------------------------------------
    def play_all(self, owner, storyboard_id, include_outdated) -> Path:
        board = self.service.load(owner, storyboard_id)
        path = self.service.preview_path(storyboard_id)
        return self.service.render(board, path, include_outdated=bool(include_outdated),
                                   subtitle_preview=path.with_suffix(".vtt"))

    def export(self, owner, storyboard_id, include_outdated, *, burn_subtitles=False,
               translation: subtitles.Translation | None = None,
               subtitle_options: subtitles.SubtitleExportOptions | None = None, report=None) -> Path:
        service = self.service
        with service.export_source(owner, storyboard_id) as board:
            translation_args = {}
            if translation is not None:
                service.clips(board, include_outdated=bool(include_outdated))
                if report:
                    report("Translating subtitles…")
                takes = [board["takes"][scene["in_use"]] for scene in board["scenes"]]
                translated = service.translate_subtitles(
                    owner, storyboard_id, takes, translation,
                    free_gpu=getattr(self.services, "free_gpu", None), report=report,
                )
                if translated:
                    translation_args = {"translations": translated, "translation_language": translation.language}
                if report:
                    report("Exporting to Media…")
            render_opts = {"subtitle_options": subtitle_options} if subtitle_options is not None else {}
            path = service.render(board, service.export_path(board, burn_subtitles=burn_subtitles),
                                  include_outdated=bool(include_outdated), burn_subtitles=burn_subtitles,
                                  **translation_args, **render_opts)
            self.services.publish(path, {
                "storyboard": {"id": storyboard_id, "name": board["name"], "scenes": len(board["scenes"])},
                "settings": {**board["profile"], "burned_subtitles": burn_subtitles,
                             **({"subtitle_language": translation.language} if translation_args else {})},
            })
            service.save_version(owner, storyboard_id, f"Exported {path.name}", source=board)
        return path

    # Generation ------------------------------------------------------------
    def _take(self, owner, storyboard_id, scene_id, seed, *, profile=None, take_id=None, retry_of=None):
        """Generate one take of the selected scene and yield status text."""
        service = self.service
        board = service.load(owner, storyboard_id)
        index = service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        sb.check_scene(board, index)
        if retry_of and (scene["in_use"] != retry_of or sb.scene_states(board)[index] != sb.DONE):
            raise H3Error("The scene changed during review. Check its selected take.")
        source = None
        if sb.flows_from_previous(board, index):
            source = board["takes"][board["scenes"][index - 1]["in_use"]]
        take_id = take_id or sb.new_id()
        prefix = service.take_prefix(storyboard_id, scene["id"], take_id)
        tail = None
        reencoded_source = False
        if source is not None and not source.get("latent"):
            # A scene from Media: this take's graph encodes the clip's ending itself.
            if source.get("tail") and Path(source["tail"]).is_file():
                tail = stage_file(source["tail"], TAIL_CATEGORY, reuse=True, runtime=service.runtime())
            elif source.get("omitted"):
                raise H3Error(
                    f"Scene {index}'s continuation data wasn't transferred. "
                    f"Regenerate scene {index} or re-import with takes in use."
                )
            elif source.get("video") and Path(source["video"]).is_file():
                # Cut the continuation tail lazily for Media clips or Tela-generated takes without saved latents.
                total = clip.video_frame_total(source["video"])
                if total < sb.TAIL_FRAMES:
                    raise H3Error(
                        f"Scene {index}'s take is too short to continue from (needs at least "
                        f"{sb.TAIL_FRAMES / sb.model.FPS:.1f} s)."
                    )
                with TemporaryDirectory(prefix="storyboard-tail-") as directory:
                    ending = clip.cut_tail(source["video"], Path(directory) / "tail.mp4", frames=total)
                    tail = stage_file(str(ending), TAIL_CATEGORY, reuse=True, runtime=service.runtime())
            elif sb.is_media(board["scenes"][index - 1]):
                raise H3Error(f"Scene {index} has no ending to continue from. Prepare it again.")
            else:
                raise H3Error(
                    f"Scene {index}'s take is too short to continue from (needs at least "
                    f"{sb.TAIL_FRAMES / sb.model.FPS:.1f} s)."
                )
        elif source is not None and (profile is not None or source.get("profile_override") is not None):
            source_profile = source.get("profile_override", board["profile"])
            target_profile = profile if profile is not None else board["profile"]
            if (sb.model.generation_canvas(source_profile) != sb.model.generation_canvas(target_profile)
                    or (target_profile.get("latent_upscale") and not source.get("stage_latent"))):
                # Re-encode the preceding video at the sizes the new sampler needs.
                video = source.get("video")
                if not video or not Path(video).is_file():
                    raise H3Error(f"Scene {index}'s video is needed to continue at these settings.")
                with TemporaryDirectory(prefix="storyboard-tail-") as directory:
                    ending = clip.cut_tail(video, Path(directory) / "tail.mkv", frames=clip.video_frame_total(video))
                    tail = stage_file(str(ending), TAIL_CATEGORY, reuse=True, runtime=service.runtime())
                reencoded_source = True
        tela_continuation_video = None
        if source is not None:
            if source.get("tail") and Path(source["tail"]).is_file():
                tela_continuation_video = str(Path(source["tail"]).resolve())
            elif tail:
                tela_continuation_video = str((service.runtime().input_dir / tail).resolve())
            elif source.get("video") and Path(source["video"]).is_file():
                tela_continuation_video = str(Path(source["video"]).resolve())
        graph = StoryboardGraph(
            output_prefix=prefix,
            latent_output_prefix=prefix,
            continuation_source=source["latent"] if source and not tail else None,
            continuation_stage_source=source.get("stage_latent") if source and not tail else None,
            continuation_video=tail,
            continuation_frames=int(scene["overlap"]),
            tela_continuation_video=tela_continuation_video,
        )
        # Scene freshness follows the storyboard's inputs. The per-take profile is saved separately.
        inputs = sb.scene_inputs(board, index)
        values = sb.scene_request_values(board, index, self.services.request_defaults(), seed, profile=profile)
        outputs: dict[str, str] = {}
        video = None
        for update in self.services.generate_take(values, graph, outputs):
            if update.status.startswith("Error:"):
                raise H3Error(update.status.removeprefix("Error:").strip().split("\n\n")[0])
            video = update.output or video
            yield f"Scene {index + 1} · {update.status.splitlines()[0]}"
        has_comfy_latent = bool(outputs.get("latent"))
        is_tela_take = outputs.get("backend") == "tela"
        if video is None or (not has_comfy_latent and not is_tela_take):
            raise H3Error(f"Scene {index + 1} finished without a saved take.")
        if is_tela_take and not has_comfy_latent:
            outputs["prefix_frames"] = int(scene["overlap"]) if source else 0
            reencoded_source = bool(reencoded_source or source is not None)
            try:
                total_frames = clip.video_frame_total(video)
                if total_frames >= sb.TAIL_FRAMES:
                    tail_dest = service.output_path(f"{prefix}_tail.mp4")
                    tail_dest.parent.mkdir(parents=True, exist_ok=True)
                    clip.cut_tail(video, tail_dest, frames=total_frames)
                    outputs["tail"] = str(tail_dest)
            except Exception:
                LOG.warning("Could not cut continuation tail for Tela storyboard take %s", take_id, exc_info=True)
        else:
            outputs["prefix_frames"] = latent_prefix_frames(service.output_path(outputs["latent"])) if source else 0
        job = CURRENT_JOB.get()
        saved = service.record_take(owner, storyboard_id, scene["id"], take_id, video=video, latents=outputs,
                                    seed=seed, inputs=inputs, job_id=job.id if job else None,
                                    profile_override=profile, reencoded_source=reencoded_source, retry_of=retry_of)
        if retry_of and saved["scenes"][service.scene_index(saved, scene_id)]["in_use"] != take_id:
            raise H3Error("The scene changed during the retry. The new take is in its history.")
        if saved.get("auto_score"):
            # Score asynchronously in the background with prompt + active refs so generation never waits.
            captured = self.settings.get(owner, {})
            try:
                take_input, _ = take_review.storyboard_take_input(
                    saved, index, take_id, cast_dir=service.cast_dir(storyboard_id),
                )
                take_review.schedule_take_score(
                    take_input,
                    api_key=(captured.get("writer") or {}).get("gemini_api_key") or "",
                    enabled=True,
                )
            except H3Error:
                pass
        if saved.get("auto_subtitles"):
            from h3_app.dubbing import tools

            yield f"Scene {index + 1} · Transcribing and timing subtitles"
            try:
                self._subtitle_take(owner, storyboard_id, take_id, video)
            finally:
                # The next H3 take in this job needs the GPU back.
                tools.stop()

    def _subtitle_take(self, owner, storyboard_id, take_id, video) -> bool:
        job = CURRENT_JOB.get()

        def report(message):
            if job is not None:
                job.check()
                job.stage = message
                job.persist()

        lines = None
        error = None
        try:
            lines = subtitles.transcribe(str(video), self.service.runtime(),
                                         free_gpu=self.services.free_gpu, report=report)
            if any(not line["words"] for line in lines):
                error = "Some lines could only be timed as whole lines."
        except JobCancelled:
            raise
        except Exception:
            LOG.exception("Subtitle generation failed for storyboard take %s", take_id)
            error = "Audio subtitle generation failed."
        if job is not None:
            job.check()
        self.service.save_subtitles(owner, storyboard_id, take_id, lines, error=error)
        return error is None

    def resolve_subtitle_targets(
        self,
        board: dict[str, Any],
        *,
        scene_id: str | None = None,
        take_id: str | None = None,
    ) -> list[tuple[int, str, dict[str, Any]]]:
        """Validate and return ``(scene_number, scene_id, take)`` targets for subtitle transcription."""
        if scene_id is not None:
            if not isinstance(scene_id, str) or not scene_id:
                raise H3Error("Choose a valid scene to transcribe.")
            index = self.service.scene_index(board, scene_id)
            scene = board["scenes"][index]
            target_take_id = take_id or scene.get("in_use")
            if take_id is not None and take_id not in scene.get("takes", ()):
                raise H3Error("That take belongs to another scene.")
            take = board["takes"].get(target_take_id) if target_take_id else None
            if take is None or not take.get("video") or not Path(take["video"]).is_file():
                if sb.is_media(scene):
                    raise H3Error("Prepare this video clip first to transcribe its subtitles.")
                raise H3Error("Generate or upload a take for this scene first.")
            return [(index + 1, scene["id"], take)]
        if take_id is not None:
            if not isinstance(take_id, str) or take_id not in board["takes"]:
                raise H3Error("That take is no longer available in this storyboard.")
            take = board["takes"][take_id]
            if not take.get("video") or not Path(take["video"]).is_file():
                raise H3Error("This take's video isn't available on disk.")
            owner_scene = next(
                ((i, s) for i, s in enumerate(board["scenes"], 1) if take_id in s.get("takes", ())),
                None,
            )
            number = owner_scene[0] if owner_scene else 1
            sid = owner_scene[1]["id"] if owner_scene else take.get("scene", "")
            return [(number, sid, take)]
        return [
            (index, scene["id"], take)
            for index, scene in enumerate(board["scenes"], 1)
            if (take := board["takes"].get(scene["in_use"]))
            and take.get("video") and Path(take["video"]).is_file()
        ]

    def generate_subtitles(self, owner, storyboard_id, *, force: bool = False,
                           scene_id: str | None = None, take_id: str | None = None):
        board = self.service.load(owner, storyboard_id)
        takes = self.resolve_subtitle_targets(board, scene_id=scene_id, take_id=take_id)
        if not takes:
            raise H3Error("Generate or prepare at least one scene to create audio subtitles.")
        pending = takes if force else [
            (index, sid, take) for index, sid, take in takes if "subtitles" not in take or take.get("subtitle_error")
        ]
        failed = []
        for index, sid, take in pending:
            if sid:
                self.running_scene[storyboard_id] = sid
            yield f"Scene {index} · Transcribing and timing subtitles", None
            if not self._subtitle_take(owner, storyboard_id, take["id"], take["video"]):
                failed.append(str(index))
            yield f"Scene {index} · Subtitle analysis finished", True
        if failed:
            yield f"Word timing was unavailable for some speech in scenes {', '.join(failed)}.", None
        elif pending:
            yield "Subtitle analysis finished for the storyboard.", None
        else:
            yield "The takes in use have already been analyzed.", None

    def prepare_scene(self, owner, storyboard_id, scene_id) -> Iterator[str]:
        """Fit a scene from Media to the canvas and cut its ending; CPU only, so the Workshop can too."""
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        yield f"Scene {index + 1} · Preparing the video"
        self.service.prepare_media_scene(owner, storyboard_id, scene_id)
        yield f"Scene {index + 1} prepared."

    def _run_scene(self, owner, storyboard_id, scene_id, *, profile=None, take_id=None):
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        self.running_scene[storyboard_id] = scene["id"]
        if sb.is_media(scene):
            if profile is not None:
                raise H3Error("Choose a generated scene to use MiniMax H3 settings.")
            yield from self.prepare_scene(owner, storyboard_id, scene_id)
            if self.services.free_gpu is not None:
                refreshed = self.service.load(owner, storyboard_id)
                prepared_scene = refreshed["scenes"][self.service.scene_index(refreshed, scene_id)]
                prepared_take = refreshed["takes"].get(prepared_scene.get("in_use"))
                if refreshed.get("auto_subtitles") and prepared_take and prepared_take.get("video"):
                    from h3_app.dubbing import tools

                    yield f"Scene {index + 1} · Transcribing and timing subtitles"
                    try:
                        self._subtitle_take(owner, storyboard_id, prepared_take["id"], prepared_take["video"])
                    finally:
                        tools.stop()
            return
        count = 1 if profile is not None else int(scene["takes_per_run"])
        base = int(scene["seed"])
        seeds = [random.randrange(0, 2**63 - 1) if base < 0 else base + number for number in range(count)]
        for number, seed in enumerate(seeds, 1):
            job = CURRENT_JOB.get()
            if job is not None:
                job.check()
            for status in self._take(owner, storyboard_id, scene_id, seed, profile=profile, take_id=take_id):
                yield (f"Take {number}/{count} · " if count > 1 else "") + status

    def generate_scene(self, storyboard_id, scene_id, request=None, *, profile=None):
        """Yields (status, the new take's video once done)."""
        owner = require_owner(request)
        if not storyboard_id or not scene_id:
            raise H3Error("Select a scene first.")
        take_id = sb.new_id() if profile is not None else None
        for status in self._run_scene(owner, storyboard_id, scene_id, profile=profile, take_id=take_id):
            yield status, None
        board = self.service.load(owner, storyboard_id)
        index = self.service.scene_index(board, scene_id)
        take = board["takes"].get(take_id or board["scenes"][index]["in_use"])
        yield f"Scene {index + 1} {made(board['scenes'][index])}.", take["video"] if take else None

    def generate_remaining(self, storyboard_id, request=None):
        """Every scene without a current take, in order; scenes that still need input are skipped.

        Yields (status, a new value each time a scene finishes).
        """
        owner = require_owner(request)
        if not storyboard_id:
            raise H3Error("Create a storyboard first.")
        board = self.service.load(owner, storyboard_id)
        yield from self._generate_pending(owner, storyboard_id, board, range(len(board["scenes"])))

    def _generate_pending(self, owner, storyboard_id, board, indices):
        started = monotonic()
        selected = [board["scenes"][index]["id"] for index in indices]
        queue, skipped, _ = self._plan_queue(board, selected)
        if not queue:
            yield ("Nothing to generate. " + (f"Scene {', '.join(str(i + 1) for i in skipped)} still need input."
                                              if skipped else "All selected scenes are done.")), None
            return
        # Saved so a restart shows what was waiting; nothing resumes on its own.
        self.stop_after_current.discard(storyboard_id)
        self.service.set_queue(owner, storyboard_id, queue)
        stopped_gracefully = False
        try:
            while queue:
                board = self.service.load(owner, storyboard_id)
                # Scenes stay editable during a run: drop queued ones since deleted, made current,
                # or left needing input, instead of failing the rest of the run on them.
                retained, newly_skipped, index = self._plan_queue(board, queue)
                skipped.extend(newly_skipped)
                if retained != queue:
                    queue = retained
                    self.service.set_queue(owner, storyboard_id, queue)
                if index is None:
                    break
                scene_id = board["scenes"][index]["id"]
                for status in self._run_scene(owner, storyboard_id, scene_id):
                    yield f"{len(queue)} left · {status}", None
                queue.remove(scene_id)
                self.service.set_queue(owner, storyboard_id, queue)
                yield f"Scene {index + 1} {made(board['scenes'][index])} · {len(queue)} left.", sb.new_id()
                if storyboard_id in self.stop_after_current:
                    stopped_gracefully = True
                    break
        finally:
            self.stop_after_current.discard(storyboard_id)
        if stopped_gracefully:
            left_note = f" {len(queue)} scene(s) remain queued." if queue else ""
            yield f"Stopped after the current scene. Total generation time {clock(monotonic() - started)}.{left_note}", None
            return
        waiting = f" {len(queue)} scene(s) wait for a scene that needs input." if queue else ""
        if skipped:
            waiting += f" Skipped scene {', '.join(str(i + 1) for i in skipped)}: still need input."
        yield f"Generated the remaining scenes. Total generation time {clock(monotonic() - started)}.{waiting}", None

    @staticmethod
    def _plan_queue(board, queue):
        """Keep queue order across live edits and pick the first scene ready to run now."""
        readiness = sb.model.scene_readiness(board)
        positions = {scene["id"]: index for index, scene in enumerate(board["scenes"])}
        retained, skipped = [], []
        next_index = None
        for scene_id in queue:
            index = positions.get(scene_id)
            if index is None or readiness[index] == sb.DONE:
                continue
            if readiness[index] == sb.model.NEEDS_INPUT:
                skipped.append(index)
                continue
            retained.append(scene_id)
            if next_index is None and readiness[index] == sb.model.READY:
                next_index = index
        return retained, skipped, next_index

    def switch_and_regenerate(self, storyboard_id, scene_id, take_id, request=None):
        """Use the chosen take, then regenerate the scenes that continue from it."""
        owner = require_owner(request)
        board = self.service.use_take(owner, storyboard_id, scene_id, take_id)
        index = self.service.scene_index(board, scene_id)
        affected = self.depends_on(board, index)
        yield from self._generate_pending(owner, storyboard_id, board, affected)

    def _quality_retry(self, owner, storyboard_id, scene_id, expected_take):
        """Generate one fresh sample and select it only if the reviewed take is still current."""
        service = self.service
        if not expected_take:
            raise H3Error("Select a take to retry.")
        self.running_scene[storyboard_id] = scene_id
        take_id = sb.new_id()
        for status in self._take(owner, storyboard_id, scene_id, random.randrange(2**63 - 1),
                                 take_id=take_id, retry_of=expected_take):
            yield status, None
        saved = service.load(owner, storyboard_id)
        index = service.scene_index(saved, scene_id)
        yield f"Scene {index + 1} retried.", saved["takes"][take_id]["video"]

    def run_job(self, action, storyboard_id, scene_id, selection, request=None):
        """Run a retained job. Selection holds the take ID for a switch or the captured H3 profile."""
        if action == GENERATE_SCENE:
            yield from self.generate_scene(storyboard_id, scene_id, request)
        elif action == RETRY_SCENE:
            yield from self._quality_retry(require_owner(request), storyboard_id, scene_id, selection)
        elif action == GENERATE_WITH_H3_SETTINGS:
            yield from self.generate_scene(storyboard_id, scene_id, request, profile=selection)
        elif action == GENERATE_REMAINING:
            yield from self.generate_remaining(storyboard_id, request)
        elif action == SWITCH_AND_REGENERATE:
            yield from self.switch_and_regenerate(storyboard_id, scene_id, selection, request)
        elif action == GENERATE_SUBTITLES:
            if self.services.free_gpu is None:
                raise H3Error("Audio subtitles are generated on the GPU endpoint.")
            force = bool(selection.get("force", False)) if isinstance(selection, dict) else bool(selection)
            take_id = selection.get("take_id") if isinstance(selection, dict) else None
            yield from self.generate_subtitles(
                require_owner(request), storyboard_id, force=force, scene_id=scene_id, take_id=take_id,
            )
        else:
            raise H3Error(f"Unknown storyboard action {action!r}.")
