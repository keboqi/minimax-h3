"""Shared storyboard operations over the workspace store, plus export."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, Callable, Iterable
from weakref import WeakValueDictionary

from h3_app.burned_subtitles import font_size, word_pieces
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.gallery_store import gallery_thumbnail_path
from h3_app.media_review import review_path
from h3_app.media_tools import BT709_VUI_ARGS, bt709_normalize_filter
from h3_app.processes import run_media_process
from h3_app.smear import run_stream_copy

from . import clip, model, subtitles

TAKE_FOLDER = "h3/.storyboard"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
# Scene fields a sync sets from the plan; the rest are the storyboard's own (takes, take in use).
SYNC_FIELDS = ("title", "prompt", "seconds", "link", "mode", "cast", "overlap", "seed", "takes_per_run",
               "silent_acting", "silent_acting_strength")
_TRANSLATION_POOL = ThreadPoolExecutor(max_workers=10, thread_name_prefix="storyboard-translation")


def take_files(take: dict[str, Any]) -> set[str]:
    """Every file a take owns: its video, saved latents, and for a scene from Media its tail clip."""
    return {value for value in (take.get("video"), take.get("latent"), take.get("stage_latent"), take.get("tail"))
            if value}


def _file_sig(path: str | Path) -> list[int] | None:
    try:
        st = Path(path).stat()
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return None


def _current_video_meta(take: dict[str, Any]) -> dict[str, Any]:
    meta = take.get("video_meta")
    if isinstance(meta, dict) and meta.get("sig") and meta["sig"] == _file_sig(take["video"]):
        return meta
    return {}


def _bt709_video_meta(path: str | Path, *, frames: int, width: int, height: int) -> dict[str, Any] | None:
    sig = _file_sig(path)
    if sig is None:
        return None
    return {
        "sig": sig,
        "frames": int(frames),
        "audio": True,
        "color": {
            "width": int(width),
            "height": int(height),
            "color_space": "bt709",
            "color_transfer": "bt709",
            "color_primaries": "bt709",
            "color_range": "tv",
            "pix_fmt": "yuv420p",
        },
    }


def file_digest(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class SceneFiles:
    """Stores scene media once per storyboard.

    An incoming file is the stored file it is named after (the editor hands back
    Gradio's cached copies of files it shows), else a used file with the same content,
    else a new copy. A branch's scenes point at the original's media folder, so any
    file the storyboard uses counts. ``discard`` removes the copies made so far.
    """

    def __init__(self, directory: Path, board: dict[str, Any]):
        self.directory = directory
        self.used = {Path(path).name: path for scene in board["scenes"] for path in model.media_paths(scene)}
        self.digests: dict[str, str] | None = None
        self.copied: list[Path] = []

    def keep(self, item) -> str:
        if isinstance(item, dict):
            item = item.get("path") or item.get("name")
        source = Path(str(item))
        if source.name in self.used and Path(self.used[source.name]).is_file():
            return self.used[source.name]
        stored = self.directory / source.name
        if stored.is_file():
            return str(stored)
        if not source.is_file():
            raise H3Error(f"{source.name} is no longer available. Add it again.")
        digest = file_digest(source)
        if self.digests is None:
            self.digests = {}
            for path in self.used.values():
                if Path(path).is_file():
                    self.digests.setdefault(file_digest(path), path)
        if digest in self.digests:
            return self.digests[digest]
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / f"{model.new_id()}{source.suffix.lower()}"
        shutil.copy2(source, destination)
        self.copied.append(destination)
        self.used[destination.name] = self.digests[digest] = str(destination)
        return str(destination)

    def value(self, field, value):
        """A frame field's stored path, or a reference field's list of them."""
        if field in ("first_image", "last_image"):
            return self.keep(value) if value else None
        items = value if isinstance(value, (list, tuple)) else [value] if value else []
        return [self.keep(item) for item in items if item]

    def discard(self):
        for path in self.copied:
            path.unlink(missing_ok=True)


class StoryboardService:
    def __init__(self, store, runtime: Callable[[], RuntimeConfig]):
        self.store = store
        self.runtime = runtime
        # One process edits a storyboard at a time; each change is read-modify-write.
        # Share the lock per WorkspaceStore so transient StoryboardService helpers
        # (e.g. cleanup/transfer) serialize against the live server instance.
        lock = getattr(store, "_storyboard_service_lock", None)
        if lock is None:
            lock = RLock()
            try:
                setattr(store, "_storyboard_service_lock", lock)
            except AttributeError:
                pass
        self.lock = lock
        self._export_media: dict[int, set[str]] = {}
        self._translation_locks = WeakValueDictionary()

    # Paths -----------------------------------------------------------------
    def cast_dir(self, storyboard_id: str) -> Path:
        return self.store.root / "storyboards" / storyboard_id / "cast"

    def media_dir(self, storyboard_id: str) -> Path:
        """Scene frames and references; served like takes, so the editor can show them."""
        return self.output_path(f"{TAKE_FOLDER}/{storyboard_id}/media")

    def take_prefix(self, storyboard_id: str, scene_id: str, take_id: str) -> str:
        """Output-relative prefix shared by a take's video and latents."""
        return f"{TAKE_FOLDER}/{storyboard_id}/{scene_id[:8]}_{take_id[:8]}"

    def output_path(self, relative: str) -> Path:
        root = self.runtime().output_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise H3Error("A storyboard file is outside the output directory.")
        return path

    # Documents -------------------------------------------------------------
    def list(self, owner: str) -> list[dict[str, Any]]:
        return self.store.storyboards(owner)

    def list_with_payloads(self, owner: str) -> list[tuple[str, str, dict[str, Any]]]:
        """Return ``(id, name, board_dict)`` for all storyboards in a single SQL query."""
        with self.store.connect() as db:
            rows = db.execute("SELECT id, name, payload FROM storyboards ORDER BY updated DESC").fetchall()
        results: list[tuple[str, str, dict[str, Any]]] = []
        for row in rows:
            try:
                results.append((str(row["id"]), str(row["name"]), json.loads(row["payload"])))
            except (ValueError, TypeError, KeyError):
                continue
        return results

    def load(self, owner: str, storyboard_id: str) -> dict[str, Any]:
        return self.store.storyboard(owner, storyboard_id)

    def save(self, owner: str, storyboard_id: str, board: dict[str, Any]) -> dict[str, Any]:
        for scene in board["scenes"]:
            model.validate_scene(scene)
        if not board["scenes"]:
            raise H3Error("A storyboard keeps at least one scene.")
        self.store.save_storyboard(owner, storyboard_id, board)
        return board

    def change(self, owner: str, storyboard_id: str, edit: Callable[[dict[str, Any]], Any]):
        """Apply ``edit`` to the stored document under the lock and save it."""
        with self.lock:
            board = self.load(owner, storyboard_id)
            result = edit(board)
            if result is not False:
                self.save(owner, storyboard_id, board)
            return board, result

    def create(self, owner, name, profile, *, scenes=(), cast=()) -> str:
        """A new storyboard; ``cast`` is (name, picture) pairs copied into it."""
        storyboard_id = model.new_id()
        board = model.new_storyboard(name, profile, scenes)
        for member_name, image in cast:
            board["cast"].append(self._copy_cast(storyboard_id, member_name, image))
        self.save(owner, storyboard_id, board)
        return storyboard_id

    def _copy_cast(self, storyboard_id, name, image, *, from_branch_source=False) -> dict[str, str]:
        name = str(name).strip()
        source = Path(image)
        if not name:
            raise H3Error("Give each cast picture a name.")
        if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
            raise H3Error("Cast pictures are PNG, JPEG or WebP images.")
        directory = self.cast_dir(storyboard_id)
        directory.mkdir(parents=True, exist_ok=True)
        filename = source.name if from_branch_source else f"{model.new_id()}{source.suffix.lower()}"
        destination = directory / filename
        shutil.copy2(source, destination)
        return {"name": name, "image": str(destination)}

    def add_cast(self, owner, storyboard_id, name, image):
        def edit(board):
            if len(board["cast"]) >= model.MAX_CAST:
                raise H3Error(f"A storyboard has at most {model.MAX_CAST} cast pictures.")
            if any(member["name"] == str(name).strip() for member in board["cast"]):
                raise H3Error("That cast name is already used.")
            board["cast"].append(self._copy_cast(storyboard_id, name, image))
        return self.change(owner, storyboard_id, edit)[0]

    def remove_cast(self, owner, storyboard_id, name):
        def edit(board):
            board["cast"] = [member for member in board["cast"] if member["name"] != name]
            for scene in board["scenes"]:
                scene["cast"] = [member for member in scene["cast"] if member != name]
        return self.change(owner, storyboard_id, edit)[0]

    def update_cast(self, owner, storyboard_id, name, *, new_name=None, image=None):
        """Rename a cast member and/or replace their portrait while keeping scene assignments."""
        old_name = str(name)
        cleaned_new = str(new_name).strip()[:80] if new_name is not None else None
        if cleaned_new is not None and not cleaned_new:
            raise H3Error("Give each cast picture a name.")

        with self.lock:
            board = self.load(owner, storyboard_id)
            member = next((item for item in board["cast"] if item["name"] == old_name), None)
            if member is None:
                raise H3Error("That cast member is no longer in this storyboard.")
            target_name = cleaned_new if cleaned_new is not None else old_name
            if target_name != old_name and any(item["name"] == target_name for item in board["cast"]):
                raise H3Error("That cast name is already used.")

            old_image = member["image"]
            copied_path: Path | None = None
            try:
                if image is not None:
                    copied = self._copy_cast(storyboard_id, target_name, image)
                    copied_path = Path(copied["image"])
                    member["image"] = copied["image"]
                if target_name != old_name:
                    member["name"] = target_name
                    for scene in board["scenes"]:
                        scene["cast"] = [target_name if entry == old_name else entry for entry in scene["cast"]]
                self.save(owner, storyboard_id, board)
            except Exception:
                if copied_path is not None:
                    copied_path.unlink(missing_ok=True)
                raise

            if copied_path is not None and old_image != member["image"]:
                still_used = any(
                    item.get("image") == old_image
                    for snapshot in (board, *board.get("versions", ()))
                    for item in snapshot.get("cast", ())
                )
                if not still_used:
                    old_path = Path(old_image)
                    if old_path.parent == self.cast_dir(storyboard_id):
                        old_path.unlink(missing_ok=True)
            return board

    def rename(self, owner, storyboard_id, name):
        def edit(board):
            board["name"] = (str(name).strip() or board["name"])[:120]
        return self.change(owner, storyboard_id, edit)[0]

    def set_subtitle_settings(
        self,
        owner,
        storyboard_id,
        *,
        auto_subtitles=None,
        subtitle_language=None,
        subtitle_options=None,
    ):
        def edit(board):
            if auto_subtitles is not None:
                board["auto_subtitles"] = auto_subtitles
            if subtitle_language is not None:
                board["subtitle_language"] = subtitle_language
            if subtitle_options is not None:
                parsed = subtitles.SubtitleExportOptions.from_request(subtitle_options)
                board["subtitle_options"] = parsed.to_dict()
        return self.change(owner, storyboard_id, edit)[0]

    def set_score_settings(self, owner, storyboard_id, *, auto_score: bool):
        def edit(board):
            board["auto_score"] = bool(auto_score)
        return self.change(owner, storyboard_id, edit)[0]

    def apply_profile(self, owner, storyboard_id, profile, *, skip_resolution: bool = False):
        def edit(board):
            updated = dict(profile)
            if skip_resolution:
                for field in ("width", "height"):
                    if field in board["profile"]:
                        updated[field] = board["profile"][field]
            board["profile"] = updated
        return self.change(owner, storyboard_id, edit)[0]

    def set_resolution(self, owner, storyboard_id, width, height):
        """Set the storyboard's canvas width and height (snapped to the H3 32px grid)."""
        try:
            raw_w = float(width)
            raw_h = float(height)
        except (TypeError, ValueError) as exc:
            raise H3Error("Resolution width and height must be numbers.") from exc
        if not (256 <= raw_w <= 4096 and 256 <= raw_h <= 4096):
            raise H3Error("Resolution width and height must be between 256 and 4096 pixels.")
        resolved_w = model.on_grid(raw_w)
        resolved_h = model.on_grid(raw_h)

        def edit(board):
            board["profile"] = {**board["profile"], "width": resolved_w, "height": resolved_h}
        return self.change(owner, storyboard_id, edit)[0]

    # Scenes ----------------------------------------------------------------
    @staticmethod
    def scene_index(board, scene_id) -> int:
        for index, scene in enumerate(board["scenes"]):
            if scene["id"] == scene_id:
                return index
        raise H3Error("That scene is no longer in this storyboard.")

    def update_scene(self, owner, storyboard_id, scene_id, **fields):
        allowed = {"title", "prompt", "seconds", "link", "cast", "overlap", "seed", "takes_per_run",
                   "silent_acting", "silent_acting_strength",
                   "mode", *model.VIDEO_FIELDS}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown scene fields: {sorted(unknown)}")
        mode = fields.pop("mode", None)
        if mode is not None and mode not in model.MODES:
            raise H3Error(f"Unknown scene mode {mode!r}.")

        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            if set(fields) & set(model.VIDEO_FIELDS) and not model.is_media(scene):
                raise H3Error("Only a scene from Media has In, Out and Fit.")
            for name in ("video_in", "video_out"):
                if name in fields and fields[name] is not None:
                    fields[name] = round(max(0.0, float(fields[name])), 3)
            scene.update(fields)
            if mode is not None:
                self._apply_mode(board, scene, mode)
            names = {member["name"] for member in board["cast"]}
            scene["cast"] = [name for name in scene["cast"] if name in names]
        return self.change(owner, storyboard_id, edit)[0]

    def add_scene(self, owner, storyboard_id, after=None):
        def edit(board):
            position = len(board["scenes"]) if after is None else self.scene_index(board, after) + 1
            previous = board["scenes"][position - 1] if position else None
            # A new scene continues the one before it, in the same mode and with the same cast.
            scene = model.new_scene(
                f"Scene {len(board['scenes']) + 1}",
                seconds=previous["seconds"] if previous else 5,
                cast=previous["cast"] if previous else (),
                mode=model.scene_media(previous)["mode"] if previous else model.TEXT,
            )
            board["scenes"].insert(position, scene)
            return scene["id"]
        return self.change(owner, storyboard_id, edit)

    def add_media_scene(self, owner, storyboard_id, after=None):
        """A scene that plays a video from Media, after ``after`` or at the end; returns (board, id)."""
        def edit(board):
            position = len(board["scenes"]) if after is None else self.scene_index(board, after) + 1
            scene = model.new_media_scene()
            board["scenes"].insert(position, scene)
            return scene["id"]
        return self.change(owner, storyboard_id, edit)

    def set_scene_video(self, owner, storyboard_id, scene_id, source):
        """Copy a video into the storyboard as a Media scene's clip; In and Out start at its ends."""
        info = clip.probe(source)
        with self.lock:
            board = self.load(owner, storyboard_id)
            scene = board["scenes"][self.scene_index(board, scene_id)]
            if not model.is_media(scene):
                raise H3Error("Only a scene from Media plays a video.")
            files = SceneFiles(self.media_dir(storyboard_id), board)
            before = self._scene_files(board)
            try:
                stored = files.keep(source)
                if stored == scene.get("video"):
                    return board
                scene.update(video=stored, video_info=info, video_in=0.0, video_out=None,
                             title=scene["title"] if scene["title"] != "Video from Media"
                             else model.title_from(Path(str(source)).stem.replace("_", " "), 5) or scene["title"])
                self.save(owner, storyboard_id, board)
            except Exception:
                files.discard()
                raise
            self._collect_media(before - self._scene_files(board))
            return board

    def match_video_shape(self, owner, storyboard_id, scene_id):
        """Give the storyboard this Media scene's shape, so its video fits without stretching or cropping."""
        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            info = scene.get("video_info") if model.is_media(scene) else None
            if not info:
                raise H3Error("Choose a video first.")
            if model.generated_takes(board):
                raise H3Error("Scenes are already generated at the storyboard's size, so it stays as it is.")
            width, height = model.shaped_like(board["profile"], info["width"], info["height"])
            board["profile"] = {**board["profile"], "width": width, "height": height}
        return self.change(owner, storyboard_id, edit)[0]

    def match_video_resolution(self, owner, storyboard_id, scene_id):
        """Set the storyboard's resolution to this Media scene's video resolution (aligned to the H3 32px grid)."""
        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            if not model.is_media(scene):
                raise H3Error("Only a video scene from Media can set the storyboard's resolution.")
            info = scene.get("video_info")
            if not info or not info.get("width") or not info.get("height"):
                raise H3Error("Choose a video first.")
            width = model.on_grid(info["width"])
            height = model.on_grid(info["height"])
            board["profile"] = {**board["profile"], "width": width, "height": height}
        return self.change(owner, storyboard_id, edit)[0]

    def _conform_take(self, cleanup, storyboard_id, scene_id, take_id, source, *,
                      start, end, fit, width, height, has_audio, cut_tail: bool = True):
        """Prepare the video and optional continuation tail. The caller keeps the files after saving."""
        prefix = self.output_path(self.take_prefix(storyboard_id, scene_id, take_id))
        prefix.parent.mkdir(parents=True, exist_ok=True)
        video = prefix.with_name(prefix.name + ".mp4")
        tail = prefix.with_name(prefix.name + "_tail.mp4")
        for path in (video, tail):
            cleanup.callback(path.unlink, missing_ok=True)
        clip.conform(source, video, start=start, end=end, fit=fit, width=width, height=height, has_audio=has_audio)
        frames = clip.video_frame_total(video)
        if frames < 1:
            raise H3Error("Couldn't read any video frames from this clip.")
        meta = _bt709_video_meta(video, frames=frames, width=width, height=height)
        tail_color = meta["color"] if meta else None
        tail_path = (
            clip.cut_tail(video, tail, frames=frames, color=tail_color)
            if cut_tail and frames >= model.TAIL_FRAMES
            else None
        )
        return {
            "id": take_id, "scene": scene_id, "video": str(video), "frames": frames,
            "latent": None, "stage_latent": None, "tail": str(tail_path) if tail_path else None,
            "job_id": None, **({"video_meta": meta} if meta else {}),
        }

    def prepare_media_scene(self, owner, storyboard_id, scene_id):
        """Fit a Media scene's clip to the canvas and cut its tail; the result is the scene's take."""
        board = self.load(owner, storyboard_id)
        index = self.scene_index(board, scene_id)
        scene = board["scenes"][index]
        if not model.is_media(scene):
            raise H3Error("Only a scene from Media is prepared.")
        model.check_scene(board, index)
        inputs = model.scene_inputs(board, index)
        start, end = model.video_range(scene)
        width, height = model.canvas(board["profile"])
        take_id = model.new_id()

        def edit(current):
            target = current["scenes"][self.scene_index(current, scene_id)]
            previous = current["takes"].get(target["in_use"]) if target.get("in_use") else None
            carried = {}
            if previous and all(
                (previous.get("inputs") or {}).get(k) == inputs.get(k)
                for k in ("kind", "video", "in", "out")
            ):
                for key in ("subtitles", "subtitle_translations", "subtitle_revision", "subtitle_error"):
                    if key in previous:
                        carried[key] = copy.deepcopy(previous[key])
            current["takes"][take_id] = {
                **take, "created": time.time(), "prefix_frames": 0, "seed": 0, "inputs": inputs, **carried,
            }
            # A Media scene keeps one take: the clip as it is prepared now.
            replaced = [item for item in target["takes"] if item != take_id]
            target["takes"] = [take_id]
            target["in_use"] = take_id
            kept = self._referenced_take_ids(current)
            return [current["takes"].pop(item) for item in replaced if item not in kept and item in current["takes"]]

        needs_tail = index + 1 < len(board["scenes"]) and model.flows_from_previous(board, index + 1)
        with ExitStack() as cleanup:
            take = self._conform_take(cleanup, storyboard_id, scene_id, take_id, scene["video"],
                                      start=start, end=end, fit=scene.get("fit", model.RESIZE), width=width,
                                      height=height, has_audio=bool((scene.get("video_info") or {}).get("audio")),
                                      cut_tail=needs_tail)
            with self.lock:
                board, dropped = self.change(owner, storyboard_id, edit)
                cleanup.pop_all()
                self._collect_take_files(dropped)
        return board

    def set_mode(self, owner, storyboard_id, scene_id, mode):
        """Switch a scene's conditioning; References starts with the whole cast ticked."""
        if mode not in model.MODES:
            raise H3Error(f"Unknown scene mode {mode!r}.")

        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            self._apply_mode(board, scene, mode)
        return self.change(owner, storyboard_id, edit)[0]

    @staticmethod
    def _apply_mode(board, scene, mode):
        if scene.get("mode", model.TEXT) != mode and mode == model.REFERENCES and not scene["cast"]:
            scene["cast"] = [member["name"] for member in board["cast"]]
        scene["mode"] = mode

    def set_scene_media(self, owner, storyboard_id, scene_id, field, value, *, guide_slot=None,
                        expected_path="", guide_prompt=None, expected_prompt=None):
        """Replace one of a scene's frames or reference lists, copying new files in.

        The editor hands back Gradio's cached copies of files it already shows; their
        names match the stored ones, so those are kept instead of copied again. A
        branch's scenes still point at the original's media folder, so any stored file
        the storyboard already uses counts. Returns False when nothing changed.
        """
        if field not in model.MEDIA_FIELDS:
            raise ValueError(f"Unknown scene media {field!r}.")

        with self.lock:
            board = self.load(owner, storyboard_id)
            files = SceneFiles(self.media_dir(storyboard_id), board)
            before = self._scene_files(board)
            try:
                scene = board["scenes"][self.scene_index(board, scene_id)]
                if guide_slot is not None:
                    # Replace in place so every other <Video N> keeps its meaning.
                    current = list(model.scene_media(scene)["ref_videos"])
                    if (model.is_media(scene) or field != "ref_videos" or len(value) != 1
                            or not 1 <= guide_slot <= min(len(current) + 1, model.MAX_REFERENCE_VIDEOS)):
                        raise H3Error("Choose an existing video slot or the next free slot.")
                    index = guide_slot - 1
                    if (current[index] if index < len(current) else "") != expected_path:
                        raise H3Error("Video references changed. Reopen the guide and choose a slot.")
                    if guide_prompt is not None and scene["prompt"].replace("\r\n", "\n") != expected_prompt:
                        raise H3Error("The scene prompt changed. Reopen the guide to review it.")
                    current[index:index + 1] = value
                    value = current
                    self._apply_mode(board, scene, model.REFERENCES)
                    if guide_prompt is not None:
                        scene["prompt"] = guide_prompt
                stored = files.value(field, value)
                if guide_slot is None and model.scene_media(scene)[field] == stored:
                    return False
                scene[field] = stored
                self.save(owner, storyboard_id, board)
            except Exception:
                files.discard()
                raise
            self._collect_media(before - self._scene_files(board))
            return True

    def mutate_scene_media(
        self, owner, storyboard_id, scene_id, field, *, add=(), remove=None, single: bool = False,
    ) -> dict[str, Any]:
        """Atomically append to or remove from a scene's media field in one lock/save, returning ``board``."""
        if field not in model.MEDIA_FIELDS:
            raise ValueError(f"Unknown scene media {field!r}.")
        with self.lock:
            board = self.load(owner, storyboard_id)
            files = SceneFiles(self.media_dir(storyboard_id), board)
            before = self._scene_files(board)
            try:
                scene = board["scenes"][self.scene_index(board, scene_id)]
                current_raw = model.scene_media(scene)[field]
                current = [current_raw] if isinstance(current_raw, str) else list(current_raw or [])
                if remove is not None:
                    kept = [item for item in current if item != remove]
                    value = (kept[0] if kept else None) if single else kept
                else:
                    value = add[-1] if single else [*current, *add]
                stored = files.value(field, value)
                if model.scene_media(scene)[field] != stored:
                    scene[field] = stored
                    self.save(owner, storyboard_id, board)
            except Exception:
                files.discard()
                raise
            self._collect_media(before - self._scene_files(board))
            return board

    def use_previous_frame_image(self, owner, storyboard_id, scene_id, image_path: str) -> dict[str, Any]:
        """Atomically switch a scene to Start fresh (First / last frame) with ``image_path`` as first_image."""
        with self.lock:
            board = self.load(owner, storyboard_id)
            files = SceneFiles(self.media_dir(storyboard_id), board)
            before = self._scene_files(board)
            try:
                scene = board["scenes"][self.scene_index(board, scene_id)]
                stored = files.value("first_image", image_path)
                scene["link"] = model.CUT
                self._apply_mode(board, scene, model.FRAMES)
                scene["first_image"] = stored
                self.save(owner, storyboard_id, board)
            except Exception:
                files.discard()
                raise
            self._collect_media(before - self._scene_files(board))
            return board

    def toggle_link(self, owner, storyboard_id, scene_id):
        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            scene["link"] = model.CUT if scene["link"] == model.FLOW else model.FLOW
        return self.change(owner, storyboard_id, edit)[0]

    def duplicate_scene(self, owner, storyboard_id, scene_id):
        def edit(board):
            index = self.scene_index(board, scene_id)
            scene = copy.deepcopy(board["scenes"][index])
            scene.update(id=model.new_id(), title=f"{scene['title']} (copy)", takes=[], in_use=None)
            board["scenes"].insert(index + 1, scene)
            return scene["id"]
        return self.change(owner, storyboard_id, edit)

    def move_scene(self, owner, storyboard_id, scene_id, offset):
        def edit(board):
            index = self.scene_index(board, scene_id)
            target = max(0, min(len(board["scenes"]) - 1, index + int(offset)))
            board["scenes"].insert(target, board["scenes"].pop(index))
        return self.change(owner, storyboard_id, edit)[0]

    def delete_scene(self, owner, storyboard_id, scene_id):
        with self.lock:
            board = self.load(owner, storyboard_id)
            if len(board["scenes"]) == 1:
                raise H3Error("A storyboard keeps at least one scene.")
            before = self._scene_files(board)
            removed_scene = board["scenes"].pop(self.scene_index(board, scene_id))
            board["queue"] = [item for item in board["queue"] if item != scene_id]
            kept_takes = self._referenced_take_ids(board)
            dropped_takes = [
                board["takes"].pop(tid)
                for tid in list(removed_scene.get("takes") or ())
                if tid not in kept_takes and tid in board["takes"]
            ]
            self.save(owner, storyboard_id, board)
            self._collect_media(before - self._scene_files(board))
            self._collect_take_files(dropped_takes)
            return board

    def sync(self, owner, storyboard_id, scenes, *, name=None, profile=None, cast=None) -> dict[str, Any]:
        """Make the storyboard match planned ``scenes``, keeping the takes of scenes that stay.

        Each planned scene is a dict of ``SYNC_FIELDS``, an optional ``key`` and ``media``
        (media field → uploaded file or files). A scene whose key matches a stored one keeps
        its id, takes and take in use, gets the given fields and exactly the given media;
        fields it leaves out keep their values. Stored scenes the plan leaves out are removed
        (their takes stay recorded), and scenes follow the plan's order. ``name``, ``profile``
        and ``cast`` ((name, picture) pairs) replace the storyboard's only when given. Whether
        a scene is out of date then follows from its inputs as always. Returns what changed.
        """
        keys = [item["key"] for item in scenes if item.get("key")]
        if len(keys) != len(set(keys)):
            raise H3Error("Each scene key can be used only once.")
        with self.lock:
            board = self.load(owner, storyboard_id)
            files = SceneFiles(self.media_dir(storyboard_id), board)
            before = self._scene_files(board)
            try:
                changes = self._sync(board, storyboard_id, scenes, name, profile, cast, files)
                self.save(owner, storyboard_id, board)
            except Exception:
                files.discard()
                raise
            self._collect_media(before - self._scene_files(board))
        return changes

    def _sync(self, board, storyboard_id, scenes, name, profile, cast, files):
        if name is not None:
            board["name"] = (str(name).strip() or board["name"])[:120]
        settings_changed = profile is not None and profile != board["profile"]
        if settings_changed:
            board["profile"] = profile
        if cast is not None:
            board["cast"] = self._sync_cast(board, storyboard_id, cast, files)
        names = {member["name"] for member in board["cast"]}
        stored = {scene["key"]: scene for scene in board["scenes"] if scene.get("key")}
        planned, added, updated = [], [], []
        for number, item in enumerate(scenes, 1):
            key = item.get("key")
            scene = stored.pop(key, None) if key else None
            before = copy.deepcopy(scene)
            is_media_item = item.get("kind") == model.MEDIA
            if scene is None:
                title = (
                    item.get("title")
                    or (model.VIDEO_FROM_MEDIA if is_media_item else model.title_from(item.get("prompt", "")))
                    or f"Scene {number}"
                )
                scene = model.new_media_scene(title) if is_media_item else model.new_scene(title)
                if key:
                    scene["key"] = key
            media = item.get("media") or {}
            if is_media_item:
                scene["kind"] = model.MEDIA
                scene["link"] = model.CUT
                if "title" in item:
                    scene["title"] = item["title"]
                for field in model.VIDEO_FIELDS:
                    if field in item:
                        value = item[field]
                        if field in ("video_in", "video_out") and value is not None:
                            value = round(max(0.0, float(value)), 3)
                        scene[field] = value
                if media.get("video"):
                    stored_video = files.keep(media["video"])
                    if stored_video != scene.get("video") or not scene.get("video_info"):
                        scene["video_info"] = clip.probe(stored_video)
                    scene["video"] = stored_video
                elif "video" in media:
                    scene["video"] = None
                    scene["video_info"] = None
            else:
                scene.pop("kind", None)
                for field in SYNC_FIELDS:
                    if field in item:
                        scene[field] = list(item[field]) if field == "cast" else item[field]
                for field in model.MEDIA_FIELDS:
                    scene[field] = files.value(field, media.get(field))
                scene["cast"] = [member for member in scene["cast"] if member in names]
            label = key or scene["title"]
            if before is None:
                added.append(label)
            elif before != scene:
                updated.append(label)
            planned.append(scene)
        kept = {scene["id"] for scene in planned}
        removed = [scene.get("key") or scene["title"] for scene in board["scenes"] if scene["id"] not in kept]
        board["scenes"] = planned
        board["queue"] = [scene_id for scene_id in board["queue"] if scene_id in kept]
        return {"added": added, "updated": updated, "removed": removed, "settings_changed": settings_changed}

    def _sync_cast(self, board, storyboard_id, cast, files):
        """The planned cast; a member whose name and picture are unchanged keeps its stored picture."""
        if len(cast) > model.MAX_CAST:
            raise H3Error(f"A storyboard has at most {model.MAX_CAST} cast pictures.")
        stored = {member["name"]: member for member in board["cast"]}
        members = []
        for member_name, image in cast:
            member_name = str(member_name).strip()
            if any(member["name"] == member_name for member in members):
                raise H3Error("That cast name is already used.")
            current = stored.get(member_name)
            if (current and Path(current["image"]).is_file() and Path(image).is_file()
                    and file_digest(current["image"]) == file_digest(image)):
                members.append(current)
                continue
            member = self._copy_cast(storyboard_id, member_name, image)
            files.copied.append(Path(member["image"]))
            members.append(member)
        return members

    # Takes -----------------------------------------------------------------
    def record_take(self, owner, storyboard_id, scene_id, take_id, *, video, latents, seed, inputs, job_id=None,
                    profile_override=None, reencoded_source=False, retry_of=None):
        prefix_frames = int(latents.get("prefix_frames", 0))

        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            board["takes"][take_id] = {
                "id": take_id, "scene": scene_id, "created": time.time(), "video": str(video),
                "latent": latents.get("latent"), "stage_latent": latents.get("stage_latent"),
                **({"tail": latents["tail"]} if latents.get("tail") else {}),
                **({"backend": latents["backend"]} if latents.get("backend") else {}),
                "prefix_frames": prefix_frames, "seed": int(seed), "job_id": job_id, "inputs": inputs,
            }
            if profile_override is not None:
                board["takes"][take_id]["profile_override"] = profile_override
            if reencoded_source:
                board["takes"][take_id]["reencoded_source"] = True
            scene["takes"].append(take_id)
            # An experiment preserves the selected take. Regular generation replaces stale inputs.
            current = board["takes"].get(scene["in_use"]) if scene["in_use"] else None
            if retry_of is not None:
                # Preserve a concurrent edit or take switch, keeping the retry in history.
                index = self.scene_index(board, scene_id)
                if (scene["in_use"] == retry_of and current and current["inputs"] == inputs
                        and model.scene_states(board)[index] == model.DONE):
                    scene["in_use"] = take_id
            elif current is None or current.get("omitted") or (
                profile_override is None and current["inputs"] != inputs
            ):
                scene["in_use"] = take_id
        return self.change(owner, storyboard_id, edit)[0]

    def add_manual_take(
        self,
        owner,
        storyboard_id,
        scene_id,
        source,
        *,
        source_kind="upload",
        source_name=None,
        fit=model.RESIZE,
        edit_result_id=None,
        edit_prefix_frames=0,
    ) -> tuple[dict[str, Any], str]:
        """Conform an external video to the canvas and add it as a scene's new take."""
        if source_kind not in model.MANUAL_TAKE_SOURCES:
            raise ValueError(f"Unknown manual take source {source_kind!r}.")
        if fit not in model.FITS:
            raise H3Error("Fit is resize or crop.")
        board = self.load(owner, storyboard_id)
        scene = board["scenes"][self.scene_index(board, scene_id)]
        if model.is_media(scene):
            raise H3Error("A scene from Media uses its Video input instead of extra takes.")

        def existing_edit(current, target):
            if edit_result_id:
                return next((key for key in target["takes"]
                             if current["takes"].get(key, {}).get("edit_result_id") == edit_result_id), None)
            return None

        if existing := existing_edit(board, scene):
            return board, existing
        width, height = model.canvas(board["profile"])
        info = clip.probe(source)
        if clip.frame_count(0.0, info["seconds"]) < 1:
            raise H3Error("This video is too short to use as a take.")

        take_id = model.new_id()
        with ExitStack() as cleanup:
            take = self._conform_take(cleanup, storyboard_id, scene_id, take_id, source,
                                      start=0.0, end=info["seconds"], fit=fit, width=width, height=height,
                                      has_audio=bool(info.get("audio")))
            actual_frames = take["frames"]

            def edit(current):
                index = self.scene_index(current, scene_id)
                target = current["scenes"][index]
                if model.is_media(target):
                    raise H3Error("A scene from Media uses its Video input instead of extra takes.")
                if existing := existing_edit(current, target):
                    return existing
                inputs = model.scene_inputs(current, index)
                flow = model.flows_from_previous(current, index)
                current_take = model.active_take(current, target)
                inherited = int(current_take.get("prefix_frames") or 0) if current_take else 0
                if edit_result_id:
                    inherited = edit_prefix_frames
                prefix_frames = inherited if flow and inherited > 0 and actual_frames > inherited else 0
                current["takes"][take_id] = {
                    **take, "created": time.time(), "prefix_frames": prefix_frames, "seed": None, "inputs": inputs,
                    "source": source_kind,
                    "source_name": Path(str(source_name or source)).name,
                    "duration": round(actual_frames / model.FPS, 3),
                }
                if edit_result_id:
                    current["takes"][take_id]["edit_result_id"] = edit_result_id
                target["takes"].append(take_id)
                if current_take is None or (not edit_result_id and
                                            (current_take["inputs"] != inputs or current_take.get("omitted"))):
                    target["in_use"] = take_id
                return take_id

            saved, recorded_id = self.change(owner, storyboard_id, edit)
            if recorded_id == take_id:
                cleanup.pop_all()
        return saved, recorded_id

    def set_take_overlap(self, owner, storyboard_id, scene_id, take_id, trim_overlap: bool) -> dict[str, Any]:
        """Toggle whether an imported take skips the continuing scene's opening overlap frames."""
        def edit(board):
            index = self.scene_index(board, scene_id)
            scene = board["scenes"][index]
            if model.is_media(scene):
                raise H3Error("Only imported takes can toggle opening overlap trim.")
            if take_id not in scene["takes"]:
                raise H3Error("That take belongs to another scene.")
            take = board["takes"].get(take_id)
            if not model.is_imported_take(take):
                raise H3Error("Only imported takes can toggle opening overlap trim.")
            if not trim_overlap:
                take["prefix_frames"] = 0
                return
            if not model.flows_from_previous(board, index):
                raise H3Error("Only a continuing scene has an opening overlap to trim.")
            overlap = int(scene["overlap"])
            frames = int(take.get("frames") or 0)
            if not frames and take.get("video") and Path(take["video"]).is_file():
                frames = clip.video_frame_total(take["video"])
            if frames <= overlap:
                raise H3Error("This take isn't longer than the scene's opening overlap.")
            take["prefix_frames"] = overlap

        return self.change(owner, storyboard_id, edit)[0]

    def use_take(self, owner, storyboard_id, scene_id, take_id):
        def edit(board):
            scene = board["scenes"][self.scene_index(board, scene_id)]
            if take_id not in scene["takes"]:
                raise H3Error("That take belongs to another scene.")
            scene["in_use"] = take_id
        return self.change(owner, storyboard_id, edit)[0]

    def mark_take_current(self, owner, storyboard_id, scene_id, take_id):
        """Mark the selected take as matching the scene's current inputs and profile."""
        def edit(board):
            index = self.scene_index(board, scene_id)
            scene = board["scenes"][index]
            if model.is_media(scene):
                raise H3Error("Media scenes are prepared from their clip, not takes.")
            if take_id not in scene["takes"]:
                raise H3Error("That take belongs to another scene.")
            if scene.get("in_use") != take_id:
                raise H3Error("Select this take for the scene before marking it up to date.")
            take = board["takes"].get(take_id)
            if take is None:
                raise H3Error("That take is no longer available.")
            if take.get("omitted"):
                raise H3Error("This take's video isn't available on disk.")
            video = take.get("video")
            if not video or not Path(video).is_file():
                raise H3Error("This take's video isn't available on disk.")
            states = model.scene_states(board)
            if model.flows_from_previous(board, index) and states[index - 1] != model.DONE:
                raise H3Error(f"Scene {index} isn't done yet. Mark or generate scene {index} first.")
            take["inputs"] = model.scene_inputs(board, index)
            if scene_id in board.get("queue", []):
                board["queue"] = [sid for sid in board["queue"] if sid != scene_id]
        return self.change(owner, storyboard_id, edit)[0]

    def set_approved_take(self, owner, storyboard_id, scene_id, take_id: str | None):
        """Mark a take as editorially approved (or pass None to unlock)."""
        def edit(board):
            index = self.scene_index(board, scene_id)
            scene = board["scenes"][index]
            if take_id is None:
                scene.pop("approved_take", None)
                return
            if take_id not in scene["takes"]:
                raise H3Error("That take belongs to another scene.")
            if take_id not in board["takes"]:
                raise H3Error("That take is no longer available.")
            scene["approved_take"] = take_id
        return self.change(owner, storyboard_id, edit)[0]

    def save_subtitles(self, owner, storyboard_id, take_id, lines, *, error=None):
        def edit(board):
            take = board["takes"].get(take_id)
            if take is None:
                return
            if lines is not None:
                take["subtitles"] = lines
                take["subtitle_revision"] = time.time_ns()
            take["subtitle_error"] = error
        self.change(owner, storyboard_id, edit)

    def edit_take_subtitles(self, owner, storyboard_id, take_id, cues: list[dict], *, language: str | None = None):
        """Save user-edited subtitle cues and optional translations for one take, preserving word timings when text still fits."""
        if not isinstance(cues, list):
            raise H3Error("Provide a list of subtitle cues.")

        def edit(board):
            take = board["takes"].get(take_id)
            if take is None:
                raise H3Error("That take is no longer available in this storyboard.")
            existing = subtitles.take_lines(take)
            updated_lines = []
            translations = []
            has_any_translation = False
            for idx, cue in enumerate(cues):
                if not isinstance(cue, dict):
                    raise H3Error("Each subtitle cue must be an object.")
                text = " ".join(str(cue.get("text") or "").split())
                if not text:
                    continue
                prior = existing[idx] if idx < len(existing) else {}
                try:
                    start = float(cue["start"]) if "start" in cue and cue["start"] is not None else float(prior.get("start", 0.0))
                    end = float(cue["end"]) if "end" in cue and cue["end"] is not None else float(prior.get("end", start + 1.0))
                except (TypeError, ValueError) as exc:
                    raise H3Error("Cue timestamps must be numbers.") from exc
                if end <= start:
                    end = start + 0.1
                prior_words = prior.get("words") or []
                explicit_words = cue.get("words") if isinstance(cue.get("words"), list) else []
                if explicit_words and word_pieces(text, explicit_words):
                    words = explicit_words
                elif prior_words and word_pieces(text, prior_words):
                    words = prior_words
                else:
                    words = []
                speaker = " ".join(str(cue.get("speaker") if "speaker" in cue else prior.get("speaker") or "").split())
                entry = {"text": text, "start": round(start, 3), "end": round(end, 3), "words": words}
                if speaker:
                    entry["speaker"] = speaker
                updated_lines.append(entry)
                trans = " ".join(str(cue.get("translation") or "").split())
                if trans:
                    has_any_translation = True
                translations.append(trans)
            take["subtitles"] = updated_lines
            take["subtitle_revision"] = time.time_ns()
            take["subtitle_error"] = None
            if language and updated_lines and has_any_translation and all(translations):
                cache = take.setdefault("subtitle_translations", {})
                cache[language] = {
                    "source": subtitles.source_digest(updated_lines),
                    "texts": translations,
                    "model": "manual",
                }
        return self.change(owner, storyboard_id, edit)[0]

    def reset_take_subtitles(self, owner, storyboard_id, take_id):
        """Clear saved/edited audio subtitles so the take falls back to prompt-estimated captions."""
        def edit(board):
            take = board["takes"].get(take_id)
            if take is None:
                raise H3Error("That take is no longer available in this storyboard.")
            take.pop("subtitles", None)
            take["subtitle_error"] = None
            take["subtitle_revision"] = time.time_ns()
        return self.change(owner, storyboard_id, edit)[0]

    def translate_subtitles(self, owner, storyboard_id, takes, translation: subtitles.Translation, *,
                            force=False, free_gpu=None, report=None):
        """Translate the supplied take snapshot in board order, reusing its cached caption text."""
        with self.lock:
            locks = [self._translation_locks.setdefault((storyboard_id, take_id, translation.language), RLock())
                     for take_id in sorted({take["id"] for take in takes})]
        with ExitStack() as stack:
            for lock in locks:
                stack.enter_context(lock)
            return self._translate_subtitles(owner, storyboard_id, takes, translation, force,
                                             free_gpu=free_gpu, report=report)

    def _translate_subtitles(self, owner, storyboard_id, takes, translation, force, *, free_gpu=None, report=None):
        # Another scene preview or export may have saved these captions while we waited.
        current = self.load(owner, storyboard_id)["takes"]
        results, pending, texts = {}, {}, []
        for take in takes:
            lines = subtitles.take_lines(take)
            if not lines:
                continue
            take_id = take["id"]
            cached = None if force else subtitles.cached_translation(current.get(take_id, take), translation.language, lines)
            if cached is not None:
                results[take_id] = cached
                continue
            pending[take_id] = (subtitles.source_digest(lines), len(texts), len(lines))
            texts.extend(line["text"] for line in lines)
        if not pending:
            return results

        if translation.translator == subtitles.TRANSLATOR_HYMT:
            translated = translation.translate(texts, runtime=self.runtime(), free_gpu=free_gpu, report=report)
        else:
            from h3_app.llm import gemini as llm_gemini

            batch_size = subtitles.TRANSLATION_BATCH
            batches = [texts[start:start + batch_size] for start in range(0, len(texts), batch_size)]

            def run_batch(batch: list[str]) -> list[str]:
                with llm_gemini.owner_context(owner):
                    if translation.translator == subtitles.TRANSLATOR_LLM:
                        return translation.translate(
                            batch, runtime=self.runtime(), free_gpu=free_gpu, report=report,
                        )
                    return translation.translate(batch)

            # map returns results in submission order even when requests finish out of order.
            translated = list(chain.from_iterable(_TRANSLATION_POOL.map(run_batch, batches)))

        def save(board):
            for take_id, (source, start, count) in pending.items():
                lines = translated[start:start + count]
                results[take_id] = lines
                take = board["takes"].get(take_id)
                if take is None or subtitles.source_digest(subtitles.take_lines(take)) != source:
                    continue
                cache = take.setdefault("subtitle_translations", {})
                cache[translation.language] = {"source": source, "texts": lines, "model": translation.model}

        self.change(owner, storyboard_id, save)
        return results

    def delete_take(self, owner, storyboard_id, scene_id, take_id):
        with self.lock:
            board = self.load(owner, storyboard_id)
            scene = board["scenes"][self.scene_index(board, scene_id)]
            if take_id not in scene["takes"]:
                raise H3Error("That take belongs to another scene.")
            if scene["in_use"] == take_id:
                raise H3Error("Switch to another take before deleting this one.")
            scene["takes"] = [item for item in scene["takes"] if item != take_id]
            in_version = any(
                take_id in item.get("takes", ()) or item.get("in_use") == take_id
                for version in board.get("versions", ())
                for item in version.get("scenes", ())
            )
            removed = None if in_version else board["takes"].pop(take_id, None)
            self.save(owner, storyboard_id, board)
            if removed is not None:
                self._collect_take_files([removed])
            return board

    def _resolve_owner(self, owner: str | None, storyboard_id: str) -> str:
        if owner:
            return str(owner)
        with self.store.connect() as db:
            row = db.execute("SELECT owner FROM storyboards WHERE id=?", (storyboard_id,)).fetchone()
        return str(row["owner"]) if row and row["owner"] else "local"

    @staticmethod
    def _prune_board_history_takes(board: dict[str, Any]) -> tuple[set[str], list[dict[str, Any]], bool]:
        takes = board.get("takes") if isinstance(board.get("takes"), dict) else {}
        in_use_ids = {
            str(scene["in_use"])
            for scene in (board.get("scenes") or ())
            if isinstance(scene, dict) and scene.get("in_use") and str(scene["in_use"]) in takes
        }
        dropped_ids = [tid for tid in list(takes) if str(tid) not in in_use_ids]
        dropped_takes: list[dict[str, Any]] = []
        changed = bool(dropped_ids)
        for tid in dropped_ids:
            dropped = takes.pop(tid)
            if isinstance(dropped, dict):
                dropped_takes.append(dropped)

        for snapshot in (board, *(board.get("versions") or ())):
            if not isinstance(snapshot, dict):
                continue
            for scene in snapshot.get("scenes") or ():
                if not isinstance(scene, dict):
                    continue
                previous = list(scene.get("takes") or ())
                filtered = [tid for tid in previous if str(tid) in in_use_ids]
                if filtered != previous:
                    scene["takes"] = filtered
                    changed = True
                if scene.get("in_use") and str(scene["in_use"]) not in in_use_ids:
                    scene["in_use"] = None
                    changed = True

        partial = board.get("_partial_takes")
        if isinstance(partial, dict):
            if partial.get("omitted_takes"):
                partial["omitted_takes"] = []
                changed = True
            if not partial.get("omitted_versions") and not any(
                isinstance(t, dict) and t.get("omitted") for t in takes.values()
            ):
                board.pop("_partial_takes", None)
                changed = True

        return in_use_ids, dropped_takes, changed

    def _resolved_take_paths(self, values: Iterable[str]) -> set[Path]:
        resolved_paths: set[Path] = set()
        for value in values:
            try:
                raw_path = Path(value)
                resolved_paths.add((raw_path if raw_path.is_absolute() else self.output_path(value)).resolve())
            except (OSError, H3Error):
                continue
        return resolved_paths

    @staticmethod
    def _unlink_file(path: Path) -> tuple[int, int]:
        try:
            if not path.is_file() or path.is_symlink():
                return 0, 0
            size = path.stat().st_size
            path.unlink(missing_ok=True)
            return 1, size
        except OSError:
            return 0, 0

    def _unlink_take_artifacts(self, path: Path, *, runtime, has_thumbs: bool) -> tuple[int, int]:
        targets = [path, Path(f"{path}.settings.json"), review_path(path)]
        if has_thumbs:
            try:
                targets.append(gallery_thumbnail_path(path, runtime=runtime))
            except OSError:
                pass
        removed_files = 0
        freed_bytes = 0
        for target in targets:
            count, size = self._unlink_file(target)
            removed_files += count
            freed_bytes += size
        return removed_files, freed_bytes

    def clear_history_takes(self, owner: str | None, storyboard_id: str) -> dict[str, Any]:
        """Remove alternate takes and unused take files, keeping only each scene's take in use."""
        with self.lock:
            board = self.load(owner, storyboard_id)
            sb_owner = self._resolve_owner(owner, storyboard_id)
            in_use_ids, dropped_takes, changed = self._prune_board_history_takes(board)
            if changed:
                self.save(sb_owner, storyboard_id, board)

            take_dir = self.output_path(f"{TAKE_FOLDER}/{storyboard_id}")
            try:
                dir_entries = list(take_dir.iterdir()) if take_dir.is_dir() else []
            except OSError:
                dir_entries = []
            candidates = {path for take in dropped_takes for path in take_files(take)}
            candidates.update(str(entry) for entry in dir_entries if not entry.is_dir() and not entry.is_symlink())
            used = self._used_take_files(candidates) if candidates else set()
            used_resolved = self._resolved_take_paths(used)
            rt = self.runtime()
            has_thumbs = getattr(rt, "gallery_thumbnails_dir", None) is not None
            removed_files = 0
            freed_bytes = 0

            for take in dropped_takes:
                for value in take_files(take):
                    try:
                        raw_path = Path(value)
                        path = raw_path if raw_path.is_absolute() else self.output_path(value)
                        resolved = path.resolve()
                    except (OSError, H3Error):
                        continue
                    if value not in used and resolved not in used_resolved:
                        count, size = self._unlink_take_artifacts(path, runtime=rt, has_thumbs=has_thumbs)
                        removed_files += count
                        freed_bytes += size

            if dir_entries:
                keep_resolved = set(used_resolved)
                take_dir_resolved = take_dir.resolve()
                for p in used_resolved:
                    if p.parent == take_dir_resolved:
                        keep_resolved.add(Path(f"{p}.settings.json").resolve())
                        keep_resolved.add(review_path(p).resolve())
                keep_resolved.add((take_dir / "preview.mp4").resolve())
                keep_resolved.add((take_dir / "preview.vtt").resolve())
                for entry in dir_entries:
                    try:
                        if not entry.is_dir() and not entry.is_symlink() and entry.resolve() not in keep_resolved:
                            count, size = self._unlink_file(entry)
                            removed_files += count
                            freed_bytes += size
                    except OSError:
                        continue

            return {
                "board": board,
                "name": str(board.get("name") or storyboard_id),
                "kept_takes": len(in_use_ids),
                "removed_takes": len(dropped_takes),
                "removed_files": removed_files,
                "freed_bytes": freed_bytes,
            }

    def set_queue(self, owner, storyboard_id, scene_ids):
        def edit(board):
            board["queue"] = list(scene_ids)
        return self.change(owner, storyboard_id, edit)[0]

    # Versions --------------------------------------------------------------
    @contextmanager
    def export_source(self, owner, storyboard_id):
        """Keep the export's scene media alive until its version has been saved."""
        with self.lock:
            board = self.load(owner, storyboard_id)
            paths = {path for scene in board["scenes"] for path in model.media_paths(scene)}
            self._export_media[id(board)] = paths
        try:
            yield board
        finally:
            with self.lock:
                del self._export_media[id(board)]
                self._collect_media(paths)

    def save_version(self, owner, storyboard_id, label="", *, source=None):
        """Save the supplied document's scene list, or the current one for a manual version."""
        def edit(board):
            version = {
                "id": model.new_id(), "created": time.time(),
                "label": (str(label).strip() or f"Version {len(board['versions']) + 1}")[:80],
                **model.snapshot(board if source is None else source),
            }
            board["versions"].append(version)
            return version["id"]
        return self.change(owner, storyboard_id, edit)

    def branch(self, owner, storyboard_id, version_id=None, name=None) -> str:
        """A new storyboard from a saved version (or the current one), sharing take files."""
        # Publish the branch's file references before deletion can collect shared files.
        with self.lock:
            return self._branch(owner, storyboard_id, version_id, name)

    def delete_version(self, owner, storyboard_id, version_id) -> dict[str, Any]:
        """Remove a saved version and reclaim any takes or scene media only that version pinned."""
        with self.lock:
            board = self.load(owner, storyboard_id)
            versions = board.get("versions") or []
            if not any(v.get("id") == version_id for v in versions):
                raise H3Error("That version is no longer saved.")
            before = self._scene_files(board)
            board["versions"] = [v for v in versions if v.get("id") != version_id]
            kept_takes = self._referenced_take_ids(board)
            dropped_takes = [
                board["takes"].pop(tid)
                for tid in list(board["takes"])
                if tid not in kept_takes
            ]
            self.save(owner, storyboard_id, board)
            self._collect_media(before - self._scene_files(board))
            self._collect_take_files(dropped_takes)
            return board

    def restore_version(self, owner, storyboard_id, version_id) -> dict[str, Any]:
        """Restore a saved version's scenes and cast in place on this storyboard."""
        def edit(board):
            version = next((v for v in (board.get("versions") or ()) if v.get("id") == version_id), None)
            if version is None:
                raise H3Error("That version is no longer saved.")
            restored_scenes = copy.deepcopy(version["scenes"])
            known_takes = set(board.get("takes") or ())
            for scene in restored_scenes:
                scene["takes"] = [tid for tid in (scene.get("takes") or ()) if tid in known_takes]
                if scene.get("in_use") and scene["in_use"] not in known_takes:
                    scene["in_use"] = None
            board["scenes"] = restored_scenes
            board["cast"] = [
                member for member in copy.deepcopy(version.get("cast") or ())
                if isinstance(member, dict) and member.get("image") and Path(member["image"]).is_file()
            ]
            board["queue"] = []

        return self.change(owner, storyboard_id, edit)[0]

    def _branch(self, owner, storyboard_id, version_id, name):
        board = self.load(owner, storyboard_id)
        source = board
        if version_id is not None:
            source = next((v for v in board["versions"] if v["id"] == version_id), None)
            if source is None:
                raise H3Error("That version is no longer saved.")
        branch_id = model.new_id()
        branched = model.new_storyboard(name or f"{board['name']} (copy)", copy.deepcopy(board["profile"]),
                                        copy.deepcopy(source["scenes"]))
        # Copy only takes actually referenced by the branched scenes, avoiding orphaned history duplicates.
        referenced = {
            str(tid)
            for scene in branched["scenes"]
            for tid in (*(scene.get("takes") or ()), scene.get("in_use"))
            if tid
        }
        branched["takes"] = {
            tid: copy.deepcopy(take)
            for tid, take in board["takes"].items()
            if str(tid) in referenced
        }
        branched["auto_subtitles"] = board.get("auto_subtitles", False)
        branched["auto_score"] = bool(board.get("auto_score", False))
        if "subtitle_language" in board:
            branched["subtitle_language"] = board["subtitle_language"]
        if "subtitle_options" in board:
            branched["subtitle_options"] = dict(board["subtitle_options"])
        for member in source["cast"]:
            branched["cast"].append(self._copy_cast(branch_id, member["name"], member["image"], from_branch_source=True))
        self.save(owner, branch_id, branched)
        return branch_id

    @staticmethod
    def _referenced_take_ids(board: dict[str, Any]) -> set[str]:
        return {
            str(tid)
            for snapshot in (board, *(board.get("versions") or ()))
            for scene in (snapshot.get("scenes") or ())
            for tid in (*(scene.get("takes") or ()), scene.get("in_use"))
            if tid
        }

    def disk_usage(self, board: dict[str, Any]) -> dict[str, int]:
        """Compute on-disk footprint of takes, unused history takes, scene media, and cast."""
        in_use_ids = {
            str(scene["in_use"])
            for scene in (board.get("scenes") or ())
            if isinstance(scene, dict) and scene.get("in_use")
        }
        seen_all: set[Path] = set()
        media_bytes = 0
        cast_bytes = 0
        output_root = self.runtime().output_dir.resolve()

        def file_size(raw: str | Path) -> int:
            try:
                p = Path(raw)
                if p.is_absolute():
                    resolved = p.resolve()
                else:
                    resolved = (output_root / str(p)).resolve()
                    if not resolved.is_relative_to(output_root):
                        return 0
                if resolved in seen_all or not resolved.is_file() or resolved.is_symlink():
                    return 0
                seen_all.add(resolved)
                return int(resolved.stat().st_size)
            except OSError:
                return 0

        def take_size(take):
            return sum(file_size(path) for value in take_files(take)
                       for path in (value, f"{value}.settings.json", review_path(value)))

        takes = board.get("takes") or {}
        # Count shared files against active takes before measuring reclaimable history.
        active_bytes = sum(take_size(takes[tid]) for tid in in_use_ids if isinstance(takes.get(tid), dict))
        unused = [take for tid, take in takes.items() if str(tid) not in in_use_ids and isinstance(take, dict)]
        unused_take_bytes = sum(take_size(take) for take in unused)
        take_bytes = active_bytes + unused_take_bytes

        for raw in self._scene_files(board):
            media_bytes += file_size(raw)
        for member in board.get("cast") or ():
            if isinstance(member, dict) and member.get("image"):
                cast_bytes += file_size(member["image"])

        return {
            "total_bytes": take_bytes + media_bytes + cast_bytes,
            "take_bytes": take_bytes,
            "unused_take_bytes": unused_take_bytes,
            "media_bytes": media_bytes,
            "cast_bytes": cast_bytes,
            "total_takes": len(takes),
            "unused_takes": len(unused),
        }

    @staticmethod
    def _scene_files(board):
        return {path for snapshot in (board, *board.get("versions", ()))
                for scene in snapshot["scenes"] for path in model.media_paths(scene)}

    def delete(self, owner, storyboard_id):
        with self.lock:
            board = self.load(owner, storyboard_id)
            self.store.delete_storyboard(owner, storyboard_id)
            shutil.rmtree(self.store.root / "storyboards" / storyboard_id, ignore_errors=True)
            # Branches share take and scene media files, so keep any another storyboard still uses.
            media = self.media_dir(storyboard_id)
            candidates = set(self._scene_files(board))
            for take in board["takes"].values():
                candidates |= take_files(take)
            if media.is_dir():
                candidates.update(str(p) for p in media.iterdir() if p.is_file())
            used = set().union(*self._export_media.values())
            for other in self._matching_boards(candidates):
                for take in other["takes"].values():
                    used |= take_files(take)
                used.update(self._scene_files(other))
            for value in self._scene_files(board) - used:
                Path(value).unlink(missing_ok=True)
            for take in board["takes"].values():
                self._unlink_take_files(take, used)
            # Media this storyboard dropped earlier but a branch still kept also lives here.
            if media.is_dir():
                for path in media.iterdir():
                    if path.is_file() and str(path) not in used:
                        path.unlink(missing_ok=True)
            preview = self.preview_path(storyboard_id)
            preview.unlink(missing_ok=True)
            preview.with_suffix(".vtt").unlink(missing_ok=True)
            for folder in (media, preview.parent):
                try:
                    folder.rmdir()  # Only when no branch still keeps takes or media there.
                except OSError:
                    pass

    def _collect_media(self, dropped: set[str]) -> None:
        """Remove scene media no storyboard, saved version or branch uses any more."""
        if not dropped:
            return
        used = set().union(*self._export_media.values())
        for other in self._matching_boards(dropped):
            used.update(self._scene_files(other))
        for value in dropped - used:
            path = Path(value).resolve()
            # Only files this feature stored; anything else was never ours to remove.
            if path.parent.name == "media" and path.parent.parent.parent == self.output_path(TAKE_FOLDER):
                path.unlink(missing_ok=True)

    def _used_take_files(self, candidates: Iterable[str] | None = None) -> set[str]:
        used = set()
        boards = self._matching_boards(candidates) if candidates is not None else self._all_boards()
        for other in boards:
            for take in other["takes"].values():
                used |= take_files(take)
        return used

    def _collect_take_files(self, dropped):
        """Reclaim files after saving, preserving references from other boards."""
        if dropped:
            used = self._used_take_files({path for take in dropped for path in take_files(take)})
            for take in dropped:
                self._unlink_take_files(take, used)

    def _unlink_take_files(self, take: dict[str, Any], used: set[str]) -> None:
        for value in take_files(take):
            if value not in used:
                path = Path(value) if Path(value).is_absolute() else self.output_path(value)
                path.unlink(missing_ok=True)
                Path(str(path) + ".settings.json").unlink(missing_ok=True)
                review_path(path).unlink(missing_ok=True)

    def _all_boards(self) -> list[dict[str, Any]]:
        with self.store.connect() as db:
            rows = db.execute("SELECT payload FROM storyboards").fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def _matching_boards(self, candidates: Iterable[str]) -> list[dict[str, Any]]:
        """Return storyboard dicts whose JSON payload mentions any candidate filename, in one SQL query."""
        names = sorted({Path(str(value)).name for value in candidates if value})
        if not names:
            return []
        # Non-ASCII names may be \uXXXX-escaped in json.dumps; fall back to full scan for those or large batches.
        if len(names) > 40 or not all(name.isascii() for name in names):
            return self._all_boards()
        clause = " OR ".join("instr(payload, ?) > 0" for _ in names)
        with self.store.connect() as db:
            rows = db.execute(f"SELECT payload FROM storyboards WHERE {clause}", names).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    # Export ----------------------------------------------------------------
    def clips(self, board, *, include_outdated=True) -> list[dict[str, Any]]:
        """The take in use per scene with the frames to drop at its start."""
        states = model.scene_states(board)
        clips = []
        for index, (scene, state) in enumerate(zip(board["scenes"], states)):
            take = board["takes"].get(scene["in_use"]) if scene["in_use"] else None
            if take is None:
                raise H3Error(f"Scene {index + 1} has no take yet.")
            if state == model.OUTDATED and not include_outdated:
                raise H3Error(f"Scene {index + 1} is outdated. Regenerate it or include outdated scenes.")
            video = take.get("video")
            if not video or not Path(video).is_file():
                if take.get("omitted"):
                    raise H3Error(f"Scene {index + 1}'s take wasn't transferred to this server.")
                raise H3Error(f"Scene {index + 1}'s take is missing from disk.")
            flows = model.flows_from_previous(board, index)
            trim = take["prefix_frames"] if flows else 0
            # A take continuing a video from Media or an imported take redraws the clip's ending
            # through the VAE, so its overlap is blended in from the real frames rather than cut to:
            # fine detail such as eyes would otherwise jump at the join.
            prev_scene = board["scenes"][index - 1] if index > 0 else None
            prev_take = model.active_take(board, prev_scene) if prev_scene else None
            blend = bool(flows and trim and (
                take.get("reencoded_source")
                or model.is_media(prev_scene)
                or not take.get("latent")
                or (prev_take and not prev_take.get("latent"))
            ))
            clips.append({"video": take["video"], "trim_frames": trim, "blend": blend})
        return clips

    def _take_total_frames(self, take: dict[str, Any]) -> int:
        """Exact frame count of a take's video, matching ``render()`` so subtitle timelines never drift."""
        video = take.get("video")
        if video and Path(video).is_file():
            meta = _current_video_meta(take)
            if int(meta.get("frames") or 0) > 0:
                return int(meta["frames"])
            frames = clip.video_frame_total(video)
            if frames > 0:
                return int(frames)
        if int(take.get("frames") or 0) > 0:
            return int(take["frames"])
        seconds = float(take.get("duration") or (take.get("inputs") or {}).get("seconds") or 0)
        return max(0, round(seconds * model.FPS))

    def board_captions(self, board, *, translation_language: str = "") -> list[dict]:
        """Collect timeline-shifted subtitle cues across all scenes, matching ``render()`` frame-for-frame."""
        captions: list[dict] = []
        elapsed_frames = 0
        for index, scene in enumerate(board["scenes"]):
            take = board["takes"].get(scene["in_use"]) if scene.get("in_use") else None
            if take is None:
                continue
            flows = model.flows_from_previous(board, index)
            trim_frames = int(take.get("prefix_frames", 0)) if flows else 0
            total_frames = self._take_total_frames(take)
            if total_frames <= trim_frames:
                continue
            lines = subtitles.take_lines(take)
            if translation_language and lines:
                cached = subtitles.cached_translation(take, translation_language, lines)
                if cached:
                    lines = subtitles.with_translation(lines, cached)
            if lines:
                captions.extend(subtitles.shifted_lines(
                    lines,
                    trim_frames / model.FPS,
                    total_frames / model.FPS,
                    (elapsed_frames - trim_frames) / model.FPS,
                ))
            elapsed_frames += total_frames - trim_frames
        return captions

    def _probe_render_clips(self, board) -> tuple[list[int], list[dict[str, Any]], list[bool]]:
        """Collect ``(frames, color, has_audio)`` per scene in parallel for any uncached clips."""
        scenes_list = board["scenes"]
        totals: list[int] = [0] * len(scenes_list)
        colors: list[dict[str, Any]] = [{}] * len(scenes_list)
        has_audios: list[bool] = [True] * len(scenes_list)
        uncached: list[tuple[int, int, str]] = []
        for idx, scene in enumerate(scenes_list):
            take = board["takes"][scene["in_use"]]
            meta = _current_video_meta(take)
            if (
                isinstance(meta.get("color"), dict)
                and int(meta.get("frames") or 0) > 0
                and isinstance(meta.get("audio"), bool)
            ):
                totals[idx] = int(meta["frames"])
                colors[idx] = meta["color"]
                has_audios[idx] = bool(meta["audio"])
            else:
                uncached.append((idx, idx + 1, take["video"]))

        def probe_one(item: tuple[int, int, str]):
            idx, number, video = item
            try:
                return idx, clip.take_probe(video)
            except H3Error as exc:
                raise H3Error(f"Scene {number}: {exc}") from exc

        if len(uncached) == 1:
            idx, (frames, color, has_audio) = probe_one(uncached[0])
            totals[idx], colors[idx], has_audios[idx] = frames, color, has_audio
        elif len(uncached) > 1:
            workers = min(6, len(uncached))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="storyboard-probe") as pool:
                for idx, (frames, color, has_audio) in pool.map(probe_one, uncached):
                    totals[idx], colors[idx], has_audios[idx] = frames, color, has_audio
        return totals, colors, has_audios

    @staticmethod
    def _write_soft_subtitles(
        temporary: ExitStack,
        *,
        clips_count: int,
        captions: list[dict],
        srt_text: str,
        has_translations: bool,
        opts: subtitles.SubtitleExportOptions,
        translation_language: str,
        width: int,
    ) -> tuple[list[str], list[str]]:
        """Write temporary SRT track file(s) and return ``(ffmpeg_inputs, map_and_codec_args)``."""
        folder = temporary.enter_context(TemporaryDirectory(prefix="h3-storyboard-captions-"))
        srt = Path(folder) / "storyboard.srt"
        srt.write_text(srt_text, encoding="utf-8")
        extra_inputs = ["-i", str(srt)]
        tracks = ["-map", f"{clips_count}:s:0", "-c:s", "mov_text", "-disposition:s:0", "0"]
        if has_translations and opts.layout != "original":
            bilingual = Path(folder) / "bilingual.srt"
            size = font_size(opts.size, width)
            bilingual.write_text(
                subtitles.subtitle_text(
                    captions, web=False,
                    translation_size=(size, round(size * 0.75)) if opts.layout == "bilingual" else None,
                    layout=opts.layout,
                ),
                encoding="utf-8",
            )
            extra_inputs += ["-i", str(bilingual)]
            label = translation_language if opts.layout == "translated" else f"Original + {translation_language}"
            tracks += [
                "-map", f"{clips_count + 1}:s:0", "-disposition:s:1", "0",
                "-metadata:s:s:0", "handler_name=Original subtitles",
                "-metadata:s:s:1", f"handler_name={label}",
            ]
        return extra_inputs, tracks

    def render(self, board, destination: Path, *, include_outdated=True, timeout=3600,
               subtitle_preview: Path | None = None, burn_subtitles: bool = False,
               translations: dict[str, list[str]] | None = None, translation_language: str = "",
               subtitle_options: subtitles.SubtitleExportOptions | None = None,
               fast_preview: bool | None = None) -> Path:
        """Join the takes, trimming repeated overlap and optionally burning captions into the picture."""
        clips = self.clips(board, include_outdated=include_outdated)
        # Media and experimental takes can have different dimensions from regular generated takes.
        width, height = model.canvas(board["profile"])
        mixed = any(
            model.is_media(scene) or ((take := model.active_take(board, scene)) and not take.get("latent"))
            for scene in board["scenes"]
        )
        totals, colors, has_audios = self._probe_render_clips(board)
        generation_size = model.generation_canvas(board["profile"])
        resize = mixed or any(
            (color.get("width"), color.get("height")) != generation_size for color in colors
        )
        translations = translations or {}
        take_lines = [subtitles.with_translation(subtitles.take_lines(board["takes"][scene["in_use"]]),
                                                 translations.get(scene["in_use"]))
                      for scene in board["scenes"]]
        with_subtitles = any(take_lines)
        captions: list[dict] = []
        total_rendered_frames = 0
        for index, (item, total) in enumerate(zip(clips, totals)):
            start = int(item["trim_frames"])
            if with_subtitles and take_lines[index]:
                captions.extend(subtitles.shifted_lines(
                    take_lines[index], start / model.FPS, total / model.FPS, (total_rendered_frames - start) / model.FPS,
                ))
            total_rendered_frames += max(0, total - start)
        opts = subtitle_options or subtitles.SubtitleExportOptions.from_request(board.get("subtitle_options"))
        rich_opts = opts.rich_options()
        use_rich_overlay = bool(burn_subtitles and rich_opts.uses_canvas_overlay)
        srt_text = subtitles.subtitle_text(captions, web=False, layout="original")
        has_translations = any(line.get("translation") for line in captions)
        if burn_subtitles and not srt_text:
            raise H3Error("The takes in use have no subtitles to burn in.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.stem}.{model.new_id()[:8]}.partial{destination.suffix}")

        # Fast lossless remux when a single clip needs no trimming, scaling, color conversion, or burn-in.
        single_copy_size = (width, height) if mixed else generation_size
        can_copy_single = (
            len(clips) == 1
            and int(clips[0]["trim_frames"]) == 0
            and not burn_subtitles
            and not resize
            and has_audios[0]
            and clip.can_stream_copy(clips[0]["video"], width=single_copy_size[0], height=single_copy_size[1])
        )

        with ExitStack() as temporary:
            cwd = None
            if can_copy_single:
                arguments = ["-i", str(clips[0]["video"])]
                tracks: list[str] = []
                if srt_text:
                    sub_inputs, tracks = self._write_soft_subtitles(
                        temporary, clips_count=1, captions=captions, srt_text=srt_text,
                        has_translations=has_translations, opts=opts,
                        translation_language=translation_language, width=width,
                    )
                    arguments += sub_inputs
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments,
                    "-map", "0:v:0", "-map", "0:a:0", *tracks,
                    "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", str(partial.resolve()),
                ]
            else:
                audio_norm = (
                    f"aresample={clip.AUDIO_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    if mixed
                    else "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                )
                # Real audio (48 kHz) into H3's BigVGAN overlap (32 kHz) has uncorrelated waveform phase, so a
                # 250 ms equal-power crossfade (qsin) smooths the timbre/bandwidth shift without a volume dip or
                # extended phasing. Latent-to-latent joins share the same decoder and only need a 50 ms de-click.
                # Hard cuts use a zero-shift 8 ms edge micro-fade so cuts never click or drift A/V sync.
                blend_audio_fade = 6 / model.FPS
                flow_audio_fade = 0.05
                cut_audio_declick = 0.008
                arguments, chains, videos = [], [], ""
                audio_run: list[str] = []
                prev_kept_frames = 0

                def cut(label, output, start_f, end_f=None, *, norm=",format=yuv420p"):
                    until = f":end_frame={end_f}" if end_f is not None else ""
                    return f"{label}trim=start_frame={start_f}{until},setpts=PTS-STARTPTS{norm}[{output}]"

                for index, (item, color, total, has_audio) in enumerate(zip(clips, colors, totals, has_audios)):
                    video = Path(item["video"]).resolve() if burn_subtitles else item["video"]
                    arguments += ["-i", str(video)]
                    clip_norm = (
                        f",{bt709_normalize_filter(**color, target_size=f'{width}:{height}')},setsar=1"
                        if resize
                        else f",{bt709_normalize_filter(**color)}"
                    )
                    start = int(item["trim_frames"])
                    following = clips[index + 1] if index + 1 < len(clips) else None
                    hand_off = int(following["trim_frames"]) if following and following.get("blend") else 0
                    if start and total <= start:
                        raise H3Error(f"Scene {index + 1}'s clip is shorter than its overlap.")
                    if hand_off and (total <= hand_off or total - start < hand_off):
                        raise H3Error(f"Scene {index + 1}'s clip is shorter than the overlap the next scene continues.")
                    body_end = total - hand_off if hand_off else None
                    has_body = body_end is None or start < body_end
                    parts = (
                        ([f"b{index}"] if has_body else [])
                        + ([f"h{index}"] if item.get("blend") else [])
                        + ([f"t{index}"] if hand_off else [])
                    )
                    source = f"[{index}:v]"
                    if len(parts) > 1:
                        chains.append(source + f"split={len(parts)}" + "".join(f"[s{part}]" for part in parts))
                        source = None
                    if has_body:
                        chains.append(cut(source or f"[sb{index}]", f"b{index}", start, body_end, norm=clip_norm))
                    if item.get("blend"):
                        chains.append(cut(source or f"[sh{index}]", f"h{index}", 0, start, norm=clip_norm))
                        # Ease from the real frames (A) into the redrawn overlap (B); the frame after it is all new.
                        d = start + 1
                        chains.append(
                            f"[t{index - 1}][h{index}]blend=all_expr=A+(B-A)*(N+1)*(N+1)*({3 * d}-2*(N+1))/{d ** 3}"
                            f"[x{index}]"
                        )
                        videos += f"[x{index}]"
                    if hand_off:
                        chains.append(cut(source or f"[st{index}]", f"t{index}", total - hand_off, norm=clip_norm))
                    if has_body:
                        videos += f"[b{index}]"
                    fade = 0.0
                    if index > 0 and start > 0 and prev_kept_frames > 0:
                        target_fade = blend_audio_fade if item.get("blend") else flow_audio_fade
                        fade = min(target_fade, start / model.FPS, prev_kept_frames / model.FPS)
                    audio_start = max(0.0, start / model.FPS - fade)
                    audio_end = total / model.FPS
                    audio_dur = max(0.0, audio_end - audio_start)
                    cut_fades = []
                    if index > 0 and fade == 0.0 and audio_dur >= cut_audio_declick * 4:
                        cut_fades.append(f"afade=t=in:d={cut_audio_declick:.6f}")
                    next_is_cut = following is not None and int(following["trim_frames"]) == 0
                    if next_is_cut and audio_dur >= cut_audio_declick * 4:
                        cut_fades.append(f"afade=t=out:st={audio_dur - cut_audio_declick:.6f}:d={cut_audio_declick:.6f}")
                    declick = ("," + ",".join(cut_fades)) if cut_fades else ""
                    if has_audio:
                        # Trim every clip's audio to its exact video span (discarding AAC trailing padding).
                        chains.append(
                            f"[{index}:a]{audio_norm}apad,atrim=start={audio_start:.6f}:end={audio_end:.6f},"
                            f"asetpts=PTS-STARTPTS{declick}[a{index}]"
                        )
                    else:
                        # Resilient silent fallback when a take lacks an audio stream.
                        chains.append(
                            f"anullsrc=r={clip.AUDIO_RATE}:cl=stereo,"
                            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                            f"atrim=duration={audio_dur:.6f},asetpts=PTS-STARTPTS[a{index}]"
                        )
                    if not audio_run:
                        audio_run = [f"a{index}"]
                    elif fade > 0:
                        if len(audio_run) == 1:
                            prev_audio = audio_run[0]
                        else:
                            prev_audio = f"ac{index}"
                            chains.append(
                                "".join(f"[{lbl}]" for lbl in audio_run)
                                + f"concat=n={len(audio_run)}:v=0:a=1[{prev_audio}]"
                            )
                        curve = "qsin" if item.get("blend") else "hsin"
                        chains.append(f"[{prev_audio}][a{index}]acrossfade=d={fade:.6f}:c1={curve}:c2={curve}[aj{index}]")
                        audio_run = [f"aj{index}"]
                    else:
                        audio_run.append(f"a{index}")
                    prev_kept_frames = max(0, total - start)

                if len(audio_run) == 1:
                    joined_audio = audio_run[0]
                else:
                    joined_audio = "aj_end"
                    chains.append(
                        "".join(f"[{lbl}]" for lbl in audio_run)
                        + f"concat=n={len(audio_run)}:v=0:a=1[{joined_audio}]"
                    )
                count = videos.count("[")
                graph = ";".join(chains) + f";{videos}concat=n={count}:v=1:a=0[v]"
                tracks = []
                if burn_subtitles and use_rich_overlay:
                    overlay_idx = len(clips)
                    arguments += ["-f", "image2pipe", "-vcodec", "png", "-r", str(model.FPS), "-i", "pipe:0"]
                    graph += f";[v][{overlay_idx}:v]overlay=0:0:shortest=1:format=auto[burned]"
                elif burn_subtitles:
                    # A relative filter path works on Windows as well as Unix.
                    cwd = temporary.enter_context(TemporaryDirectory(prefix="h3-storyboard-captions-"))
                    script = subtitles.render_ass(captions, width=width, height=height, options=opts)
                    (Path(cwd) / "subtitles.ass").write_text(script, encoding="utf-8")
                    graph += ";[v]ass=subtitles.ass[burned]"
                elif srt_text:
                    sub_inputs, tracks = self._write_soft_subtitles(
                        temporary, clips_count=len(clips), captions=captions, srt_text=srt_text,
                        has_translations=has_translations, opts=opts,
                        translation_language=translation_language, width=width,
                    )
                    arguments += sub_inputs
                use_fast = fast_preview if fast_preview is not None else (subtitle_preview is not None)
                preset, crf = ("veryfast", "20") if use_fast else ("medium", "18")
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments,
                    "-filter_complex", graph, "-map", "[burned]" if burn_subtitles else "[v]",
                    "-map", f"[{joined_audio}]", *tracks,
                    "-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p",
                    *BT709_VUI_ARGS,
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(partial.resolve()),
                ]
            try:
                if burn_subtitles and use_rich_overlay:
                    from h3_app.rich_subtitle_overlay import run_ffmpeg_with_rich_overlay

                    process = run_ffmpeg_with_rich_overlay(
                        cmd,
                        runtime=self.runtime(),
                        lines=subtitles.build_rich_lines(captions, opts, portrait=height > width),
                        options=rich_opts,
                        width=width,
                        height=height,
                        fps=float(model.FPS),
                        duration=max(0.05, total_rendered_frames / float(model.FPS)),
                        timeout=timeout,
                        cwd=cwd,
                    )
                elif can_copy_single and not srt_text:
                    process = run_stream_copy(run_media_process, cmd, timeout=timeout, partial_outputs=(partial,))
                else:
                    process = run_media_process(cmd, timeout=timeout, partial_outputs=(partial,), cwd=cwd)
            except FileNotFoundError as exc:
                partial.unlink(missing_ok=True)
                raise H3Error("FFmpeg isn't installed in this environment.") from exc
        if process.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
            partial.unlink(missing_ok=True)
            raise H3Error(f"Joining the scenes failed: {process.stderr.strip()[-600:] or 'ffmpeg reported no output'}")
        partial.replace(destination)
        if subtitle_preview is not None and srt_text:
            partial_track = partial.with_suffix(".vtt")
            try:
                partial_track.write_text(subtitles.subtitle_text(captions, web=True), encoding="utf-8")
                partial_track.replace(subtitle_preview)
            finally:
                partial_track.unlink(missing_ok=True)
        elif subtitle_preview is not None:
            subtitle_preview.unlink(missing_ok=True)
        return destination

    def preview_path(self, storyboard_id) -> Path:
        return self.output_path(f"{TAKE_FOLDER}/{storyboard_id}/preview.mp4")

    def export_path(self, board, *, burn_subtitles=False) -> Path:
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in board["name"])[:60] or "storyboard"
        suffix = "_subtitled" if burn_subtitles else ""
        return self.output_path(f"h3/storyboard_{stem}_{time.strftime('%Y%m%d_%H%M%S')}{suffix}.mp4")
