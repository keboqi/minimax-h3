"""A long Remake: its windows, each one's frames, prompt and take, saved beside the renders."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, NamedTuple

from h3_app.catalog import VIDEO_EXTENSIONS
from h3_app.errors import H3Error
from h3_app.media_review import review_path
from h3_app.media_tools import probe_video_metadata
from h3_app.provenance import snapshot_path
from h3_app.staging import file_content_sha256

from .model import FPS, MAX_PICTURES
from .windows import carried_frame

FOLDER = "h3/.remake"
PENDING, DONE, CHANGED, OUTDATED, FAILED = "pending", "done", "changed", "outdated", "failed"
STATE_NAMES = {PENDING: "Not generated", DONE: "Done", CHANGED: "Changed", OUTDATED: "Earlier window changed",
               FAILED: "Failed"}
RENDERED = frozenset({DONE, OUTDATED})
OPTION_DEFAULTS = {"mode": "Swap", "pinned": True, "smart": True, "auto_prompts": True, "request": ""}
_LOCK = threading.Lock()
# Cache parsed project.json payloads by resolved path + (mtime_ns, size) to avoid re-reading every project on poll/save.
_JSON_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}


def _read_project_json(path: Path) -> tuple[float, dict[str, Any]] | None:
    try:
        stat = path.stat()
    except OSError:
        _JSON_CACHE.pop(path, None)
        return None
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _JSON_CACHE.get(path)
    if cached is not None and cached[0] == stamp:
        return stat.st_mtime, json.loads(json.dumps(cached[1]))
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if len(_JSON_CACHE) > 256:
        _JSON_CACHE.clear()
    _JSON_CACHE[path] = (stamp, data)
    return stat.st_mtime, json.loads(json.dumps(data))


def project_lock():
    """Shared lock serializing Remake project folder mutations."""
    return _LOCK


def _copy(source: str | Path, target: Path) -> None:
    """Copy whole or not at all: an existing file is taken to be complete."""
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
    shutil.copy2(source, partial)
    partial.replace(target)


def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode("utf-8")).hexdigest()[:20]


class Selection(NamedTuple):
    """What identifies a long Remake: the same values reopen the same windows.

    ``mix`` is 0 now. Only a project made before held frames has another value, which it keeps
    so that it reopens and joins as it was split.
    """

    sha: str | None
    start: float
    end: float
    short_edge: int
    mix: int
    max_window: int

    @property
    def key(self) -> str:
        return fingerprint(self.sha, float(self.start or 0), float(self.end or 0), int(self.short_edge),
                           int(self.mix), int(self.max_window))


def new_window(index: int, plan: dict[str, Any]) -> dict[str, Any]:
    return {**plan, "index": index, "state": PENDING, "pictures": [], "pins": [], "prompt": "", "prompt_auto": False,
            "prompt_pictures": 0, "take": None, "takes": [], "carried": None, "carried_pin": None, "use_carried": True}


def window_takes(window: dict[str, Any]) -> list[str]:
    """Ordered list of existing takes for ``window``, ensuring the active take is included."""
    raw = list(window.get("takes") or ())
    active = window.get("take")
    if active and active not in raw:
        raw.append(active)
    seen: set[str] = set()
    kept: list[str] = []
    for item in raw:
        if not item or item in seen:
            continue
        if Path(str(item)).is_file():
            seen.add(str(item))
            kept.append(str(item))
    return kept


class Projects:
    """Saved Remake projects shared across the workspace, keyed by selection.

    Workshop and Studio run on different origins and therefore have different
    browser owners, so projects are listed and loaded across owners just like
    Storyboards, Dubbing projects, and Media. ``owner`` records the creator and
    keeps existing ``<owner_hash>/<key>`` folders in place.
    """

    def __init__(self, output_dir: Path):
        self.root = Path(output_dir) / FOLDER

    def folder(self, owner: str, key: str) -> Path:
        return self.root / hashlib.sha256(str(owner).encode("utf-8")).hexdigest()[:16] / key

    def load(self, owner: str | None, key: str) -> dict[str, Any] | None:
        if owner is not None and key and Path(str(key)).name == str(key) and key != "..":
            direct = self.folder(owner, key) / "project.json"
            loaded = _read_project_json(direct)
            if loaded is not None:
                mtime, data = loaded
                if (data.get("key") or direct.parent.name) == key:
                    return {**data, "folder": str(direct.parent), "updated": mtime}
        projects = self.list(owner)
        match = next((project for project in projects if project.get("key") == key), None)
        if match is not None:
            return match
        return next((project for project in projects if key in project.get("aliases", ())), None)

    def list(self, owner: str | None = None) -> list[dict[str, Any]]:
        """Saved projects in this workspace, most recently changed first."""
        if not self.root.is_dir():
            return []
        found: list[tuple[float, Path]] = []
        for path in self.root.glob("*/*/project.json"):
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue
        found.sort(key=lambda item: item[0], reverse=True)
        projects: list[dict[str, Any]] = []
        seen: set[str] = set()
        for _mtime, path in found:
            loaded = _read_project_json(path)
            if loaded is None:
                continue
            mtime, data = loaded
            key = data.get("key") or path.parent.name
            if key in seen:
                continue
            seen.add(key)
            projects.append({**data, "folder": str(path.parent), "updated": mtime})
        return projects

    def delete(self, project: dict[str, Any]) -> None:
        folder = Path(project["folder"]) if project.get("folder") else self.folder(project["owner"], project["key"])
        with _LOCK:
            _JSON_CACHE.pop(folder / "project.json", None)
            shutil.rmtree(folder)

    def clear_history_takes(self, project: dict[str, Any]) -> dict[str, Any]:
        """Remove superseded or orphaned render takes in ``project``, keeping active window takes."""
        with _LOCK:
            folder = (
                Path(project["folder"]).resolve()
                if project.get("folder")
                else self.folder(project["owner"], project["key"]).resolve()
            )
            path = folder / "project.json"
            if not path.is_file():
                raise H3Error(f'Remake project "{project.get("key") or folder.name}" no longer exists.')
            current = {**json.loads(path.read_text("utf-8")), "folder": str(folder)}

            keep_files: set[Path] = {path.resolve()}
            if current.get("source"):
                try:
                    keep_files.add(Path(str(current["source"])).resolve())
                except OSError:
                    pass
            kept_takes = 0
            takes_pruned = False
            for window in current.get("windows") or ():
                if not isinstance(window, dict):
                    continue
                active_take = window.get("take")
                expected_list = [str(active_take)] if active_take else []
                if window.get("takes") not in (None, expected_list):
                    window["takes"] = expected_list
                    takes_pruned = True
                if not active_take:
                    continue
                kept_takes += 1
                try:
                    tp = Path(str(active_take)).resolve()
                    keep_files.add(tp)
                    keep_files.add(snapshot_path(tp).resolve())
                    keep_files.add(review_path(tp).resolve())
                except OSError:
                    continue

            removed_takes = 0
            removed_files = 0
            freed_bytes = 0
            video_exts = VIDEO_EXTENSIONS | {".m4v"}

            def prune_dir(directory: Path) -> None:
                nonlocal removed_takes, removed_files, freed_bytes
                if not directory.is_dir() or directory.is_symlink():
                    return
                try:
                    entries = list(directory.iterdir())
                except OSError:
                    return
                for entry in entries:
                    try:
                        if entry.is_dir() or entry.is_symlink():
                            continue
                        if entry.resolve() in keep_files:
                            continue
                        size = entry.stat().st_size
                        entry.unlink(missing_ok=True)
                        removed_files += 1
                        freed_bytes += size
                        if entry.suffix.lower() in video_exts:
                            removed_takes += 1
                    except OSError:
                        continue

            prune_dir(folder)
            takes_dir = folder / "takes"
            prune_dir(takes_dir)
            if takes_dir.is_dir():
                try:
                    takes_dir.rmdir()
                except OSError:
                    pass
            if takes_pruned:
                self._write(current)

            return {
                "name": str(current.get("name") or current.get("key") or folder.name),
                "kept_takes": kept_takes,
                "removed_takes": removed_takes,
                "removed_files": removed_files,
                "freed_bytes": freed_bytes,
            }

    def create(self, owner: str, key: str, source: str, data: dict[str, Any], plans: list[dict]) -> dict[str, Any]:
        folder = self.folder(owner, key)
        (folder / "pictures").mkdir(parents=True, exist_ok=True)
        stored = folder / f"source{Path(source).suffix.lower() or '.mp4'}"
        if not stored.exists():
            _copy(source, stored)
        project = {**data, "key": key, "owner": owner, "source": str(stored), "folder": str(folder),
                   "windows": [new_window(index, plan) for index, plan in enumerate(plans)]}
        self._write(project)
        return project

    @staticmethod
    def write(project: dict[str, Any]) -> None:
        folder = Path(project["folder"])
        target = folder / "project.json"
        partial = folder / f"project.{uuid.uuid4().hex}.tmp"
        partial.write_text(
            json.dumps({k: v for k, v in project.items() if k not in {"folder", "updated"}}, indent=1),
            "utf-8",
        )
        partial.replace(target)
        _JSON_CACHE.pop(target, None)

    _write = write

    def edit(self, project: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Apply ``change`` to the saved project: the run and the tab both write while a job runs."""
        with _LOCK:
            folder = Path(project["folder"]) if project.get("folder") else self.folder(project["owner"], project["key"])
            path = folder / "project.json"
            if path.is_file():
                current = {**json.loads(path.read_text("utf-8")), "folder": str(folder)}
            else:
                current = self.load(project["owner"], project["key"])
            change(current)
            self._write(current)
            return current


def with_selection(projects: Projects, project: dict[str, Any]) -> dict[str, Any]:
    """Make sure a project records the selection it reopens with.

    Earlier projects kept only its fingerprint, so they gain these values and answer to the new
    fingerprint too. Their folders don't move, because their renders are recorded by path.
    """
    if "selection" in project:
        return project
    lengths = [window["render"][1] - window["render"][0] for window in project["windows"]]
    selection = Selection(
        file_content_sha256(Path(project["source"])), project["start"], project["start"] + project["frames"] / FPS,
        min(project["width"], project["height"]), project["mix"], max(lengths),
    )

    def adopt(current):
        current.update(selection=selection._asdict(), aliases=[selection.key], name=Path(project["source"]).stem)

    return projects.edit(project, adopt)


def store_picture(project: dict[str, Any], path: str | Path) -> str:
    """Keep a picture with the project, named by content so an unchanged one compares equal."""
    source = Path(path)
    target = Path(project["folder"]) / "pictures" / f"{file_content_sha256(source)[:24]}{source.suffix.lower()}"
    if not target.exists():
        _copy(source, target)
    return str(target)


def save_editor(window: dict[str, Any], pictures: list[str], pins: list[int | None], prompt: str,
                use_carried: bool) -> None:
    """Record the editor's values; a rendered window that really changed needs generating again."""
    # The editor may not have received a prompt Smart wrote; empty means "as it is" there.
    prompt = prompt or (window["prompt"] if window["prompt_auto"] else "")
    changed = (pictures != window["pictures"] or pins != window["pins"] or prompt != window["prompt"]
               or bool(use_carried) != window["use_carried"])
    if not changed:
        return
    if prompt != window["prompt"]:
        window["prompt_auto"] = False
    window.update(pictures=pictures, pins=pins, prompt=prompt, use_carried=bool(use_carried))
    if window["state"] in RENDERED:
        window["state"] = CHANGED


def save_options(project: dict[str, Any], options: dict[str, Any]) -> None:
    """Queue takes affected by changed conditioning or automatic prompt settings."""
    if "keep_rest" in options:
        options = {**options, "keep_rest": bool(options["keep_rest"])}
    changed = {key for key, default in OPTION_DEFAULTS.items()
               if key in options and options[key] != project.get(key, default)}
    conditioning = bool(changed & {"mode", "pinned", "smart"})
    for window in project["windows"]:
        if window["state"] in RENDERED and (conditioning or (changed and window["prompt_auto"])):
            window["state"] = CHANGED
    project.update(options)


def _mark_downstream_outdated(windows: list[dict[str, Any]], index: int) -> None:
    """Flag the next window (and any contiguous continuing chain after it) as outdated."""
    following = index + 1
    if following < len(windows) and windows[following]["state"] in RENDERED:
        windows[following]["state"] = OUTDATED
    cursor = following + 1
    while cursor < len(windows) and windows[cursor].get("continues"):
        if windows[cursor]["state"] in RENDERED:
            windows[cursor]["state"] = OUTDATED
        cursor += 1


def record_take(project: dict[str, Any], index: int, take: str, *, current_inputs: bool) -> None:
    """A new take: keep previous takes for switching, and flag what continues from it as outdated."""
    windows = project["windows"]
    window = windows[index]
    takes = list(window.get("takes") or ())
    previous = window.get("take")
    if previous and previous not in takes:
        takes.append(previous)
    if take and take not in takes:
        takes.append(take)
    window.update(take=take, takes=takes, state=DONE if current_inputs else CHANGED)
    _mark_downstream_outdated(windows, index)


def select_take(project: dict[str, Any], index: int, take: str) -> None:
    """Switch a window's active take to one of its saved history takes."""
    windows = project["windows"]
    if not 0 <= index < len(windows):
        raise H3Error("That window is no longer part of this project.")
    window = windows[index]
    available = window_takes(window)
    if take not in available:
        raise H3Error("That take is no longer available for this window.")
    if window.get("take") == take:
        return
    meta = probe_video_metadata(Path(take))
    width, height = project["width"], project["height"]
    upscale = project.get("latent_upscale")
    compatible = (
        (upscale is not True and (meta.width, meta.height) == (width, height))
        or (upscale is not False and (meta.width, meta.height) == (2 * width, 2 * height))
    )
    window.update(take=take, takes=available, state=DONE if compatible else CHANGED)
    _mark_downstream_outdated(windows, index)


def mark_chain(project: dict[str, Any], index: int) -> list[int]:
    """Queue ``index`` and any following outdated continuing windows for regeneration."""
    windows = project["windows"]
    if not 0 <= index < len(windows):
        raise H3Error("That window is no longer part of this project.")
    marked = [index]
    windows[index]["state"] = CHANGED
    cursor = index + 1
    while cursor < len(windows) and windows[cursor].get("continues"):
        if windows[cursor]["state"] in (OUTDATED, DONE, FAILED, PENDING, CHANGED):
            windows[cursor]["state"] = CHANGED
            marked.append(cursor)
        cursor += 1
    return marked


def resize_project(
    project: dict[str, Any],
    *,
    short_edge: int,
    width: int,
    height: int,
    latent_upscale: bool | None,
    alias: str | None = None,
) -> None:
    """Update a saved project's render resolution in-place, queueing rendered windows."""
    changed = (
        int(project.get("width") or 0) != int(width)
        or int(project.get("height") or 0) != int(height)
        or project.get("latent_upscale") != latent_upscale
        or int((project.get("selection") or {}).get("short_edge", -1)) != int(short_edge)
    )
    if not changed:
        return
    project["width"] = int(width)
    project["height"] = int(height)
    project["latent_upscale"] = latent_upscale
    selection = project.get("selection")
    if isinstance(selection, dict):
        selection["short_edge"] = int(short_edge)
        if alias is None and selection.get("sha"):
            alias = Selection(selection["sha"], selection.get("start"), selection.get("end"), short_edge,
                              selection.get("mix") or 0, selection.get("max_window") or 0).key
    aliases = project.get("aliases") or []
    if alias and alias != project.get("key") and alias not in aliases:
        project["aliases"] = [*aliases, alias]
    for window in project["windows"]:
        if window["state"] in RENDERED:
            window["state"] = CHANGED


def window_inputs(project: dict[str, Any], index: int, *, pinned: bool, smart: bool,
                  window: dict[str, Any] | None = None) -> tuple[list[str], list]:
    """The pictures and pins a window renders with: yours first, so their tags stay put.

    Smart adds the frame carried from the previous window and, when a window has nothing of
    its own, the first window's picture to hold the identity across a chain.
    """
    if window is None:
        window = project["windows"][index]
    pictures = list(window["pictures"])
    pins = [pin if pinned else None for pin in window["pins"]]
    if smart and index:
        if window["use_carried"] and window["carried"]:
            pictures.append(window["carried"])
            pins.append(window["carried_pin"])
        first = project["windows"][0]["pictures"]
        if not window["pictures"] and first:
            pictures.append(first[0])
            pins.append(None)
    return pictures[:MAX_PICTURES], pins[:MAX_PICTURES]


def carry_position(project: dict[str, Any], index: int) -> tuple[int, int | None]:
    return carried_frame(project["windows"][index - 1], project["windows"][index])
