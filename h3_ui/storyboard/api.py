"""API-only Storyboard endpoints, for scripted clients that plan a storyboard elsewhere.

The page's own controls are browser-only. A client imports a whole storyboard in one
call (scenes with their modes, frames, references and cast pictures), updates it from
a revised plan later (scenes matched by key keep their takes), and lists storyboards
or reads one's scene states and what each scene still needs. Generating
stays on the page: open the storyboard on the GPU endpoint and generate its scenes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gradio as gr

from h3_app import storyboard as sb
from h3_app.errors import H3Error
from h3_ui.job_admission import require_owner

SCENE_KEYS = frozenset({"key", "title", "prompt", "seconds", "link", "mode", "cast", "overlap", "seed",
                        "takes_per_run", "silent_acting", "silent_acting_strength",
                        "kind", "video", *sb.model.VIDEO_FIELDS, *sb.MEDIA_FIELDS})
BOARD_KEYS = frozenset({"name", "settings", "cast", "scenes"})


def _uploads(files) -> dict[str, str]:
    """Uploaded files by their file name, the name the spec refers to them by."""
    named = {}
    for item in files or []:
        if isinstance(item, dict):
            item = item.get("path") or item.get("name")
        path = Path(str(item))
        if path.name in named:
            raise H3Error(f"Two uploaded files are named {path.name}; give each file its own name.")
        named[path.name] = str(path)
    return named


def _spec(spec) -> dict[str, Any]:
    data = json.loads(spec) if isinstance(spec, str) else spec
    if not isinstance(data, dict) or not data.get("scenes"):
        raise H3Error("The spec is a JSON object with at least one scene.")
    _unknown(data, BOARD_KEYS, "storyboard")
    return data


def _unknown(keys, allowed, where):
    extra = sorted(set(keys) - allowed)
    if extra:
        raise H3Error(f"Unknown {where} field(s): {', '.join(extra)}.")


def _media_plan(item):
    planned = {"kind": sb.MEDIA}
    for field in ("video_in", "video_out"):
        if field in item:
            planned[field] = None if item[field] is None else float(item[field])
    if "fit" in item:
        planned["fit"] = str(item["fit"])
    return planned


def _generated_plan(item, number, names):
    prompt = str(item.get("prompt") or "").strip()
    missing = sorted(set(item.get("cast") or []) - names)
    if missing:
        raise H3Error(f"Scene {number} casts {', '.join(missing)}, who is not in the cast.")
    seconds = item.get("seconds", 5)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds != int(seconds):
        raise H3Error(f"Scene {number}: a scene is {sb.SCENE_SECONDS[0]} to {sb.SCENE_SECONDS[-1]} "
                      "whole seconds long.")
    planned = {"prompt": prompt, "seconds": int(seconds), "link": item.get("link", sb.FLOW),
               "mode": item.get("mode", sb.TEXT), "cast": list(item.get("cast") or ())}
    for field in ("overlap", "seed", "takes_per_run"):
        if item.get(field) is not None:
            planned[field] = int(item[field])
    if "silent_acting" in item and item["silent_acting"] is not None:
        planned["silent_acting"] = bool(item["silent_acting"])
    if "silent_acting_strength" in item and item["silent_acting_strength"] is not None:
        planned["silent_acting_strength"] = round(float(item["silent_acting_strength"]), 2)
    return planned


class StoryboardApiHandlers:
    """Import or update a storyboard, list storyboards and read one's scene states."""

    def storyboard_import(self, spec, files, request: gr.Request = None):
        """Create a storyboard from a JSON spec; media fields name files uploaded in ``files``."""
        owner = require_owner(request)
        try:
            return self._import(owner, spec, files)
        except (H3Error, ValueError, TypeError, KeyError) as exc:
            raise gr.Error(f"Couldn't import the storyboard: {exc}") from exc

    def storyboard_update(self, storyboard_id, spec, files, request: gr.Request = None):
        """Make a storyboard match a JSON spec, keeping the takes of scenes matched by ``key``."""
        owner = require_owner(request)
        try:
            return self._update(owner, str(storyboard_id or ""), spec, files)
        except (H3Error, ValueError, TypeError, KeyError) as exc:
            raise gr.Error(f"Couldn't update the storyboard: {exc}") from exc

    def _import(self, owner, spec, files):
        data = _spec(spec)
        profile = self._profile(data.get("settings") or {})
        storyboard_id, changes = self._create_from_plan(owner, data, files, profile)
        return {**self._details(owner, storyboard_id), "changes": changes}

    def _create_from_plan(self, owner, data, files, profile, *, local_cast=None):
        cast, scenes = self._plan(data, files, (), local_cast=local_cast)
        storyboard_id = self.service.create(owner, str(data.get("name") or ""), profile)
        try:
            changes = self.service.sync(owner, storyboard_id, scenes, cast=cast)
        except Exception:
            # Nothing half-imported is left behind.
            self.service.delete(owner, storyboard_id)
            raise
        return storyboard_id, changes

    def _update(self, owner, storyboard_id, spec, files):
        data = _spec(spec)
        board = self.service.load(owner, storyboard_id)
        profile = self._profile(data["settings"]) if "settings" in data else None
        cast, scenes = self._plan(data, files, [member["name"] for member in board["cast"]])
        changes = self.service.sync(owner, storyboard_id, scenes, name=data.get("name"), profile=profile,
                                    cast=cast if "cast" in data else None)
        return {**self._details(owner, storyboard_id), "changes": changes}

    def _profile(self, settings):
        if not isinstance(settings, dict):
            raise H3Error("Settings are a JSON object of H3 setting names.")
        _unknown(settings, set(sb.PROFILE_FIELDS), "settings")
        defaults = self.services.request_defaults()
        return sb.make_profile({**defaults, **settings}, defaults)

    @staticmethod
    def _plan(data, files, stored_cast, *, local_cast=None):
        """(cast pairs, planned scenes) from the spec; the cast is ``stored_cast`` when the spec has none.

        A planned scene always sets its prompt, length, link, mode, cast and media; its
        title, overlap, seed and takes per run only when the spec gives them.
        """
        uploads = _uploads(files)

        def upload(name):
            name = Path(str(name)).name
            if name not in uploads:
                raise H3Error(f"{name} is named in the spec but was not uploaded.")
            return uploads[name]

        # Local Virtual Hosts can share the basename base.png. Only uploads need filename lookup.
        cast = local_cast if local_cast is not None else [
            (member["name"], upload(member["image"])) for member in data.get("cast") or []]
        if len(cast) > sb.model.MAX_CAST:
            raise H3Error(f"A storyboard has at most {sb.model.MAX_CAST} cast pictures.")
        names = {str(name).strip() for name, _ in cast} if "cast" in data else set(stored_cast)
        scenes, keys = [], set()
        for number, item in enumerate(data["scenes"], 1):
            _unknown(item, SCENE_KEYS, f"scene {number}")
            key = item.get("key")
            if key is not None:
                if not isinstance(key, str) or not key.strip() or len(key) > 120:
                    raise H3Error(f"Scene {number}: a key is a short piece of text.")
                if key in keys:
                    raise H3Error(f"Scene {number}: the key {key!r} is already used by another scene.")
                keys.add(key)
            kind = item.get("kind")
            if kind == sb.MEDIA:
                planned = _media_plan(item)
                defaults = sb.new_media_scene()
                media_fields = ("video",)
            elif kind in (None, "generated"):
                planned = _generated_plan(item, number, names)
                defaults = sb.new_scene()
                media_fields = sb.MEDIA_FIELDS
            else:
                raise H3Error(f"Scene {number}: unknown scene kind {kind!r}.")
            if item.get("title"):
                planned["title"] = str(item["title"])[:120]
            if key is not None:
                planned["key"] = key
            try:
                sb.model.validate_scene({**defaults, **planned})
            except ValueError as exc:
                raise H3Error(f"Scene {number}: {exc}") from exc
            planned["media"] = {
                field: ([upload(name) for name in item[field]] if field != "video" and isinstance(item[field], list)
                        else upload(item[field]))
                for field in media_fields if item.get(field)
            }
            scenes.append(planned)
        return cast, scenes

    def storyboard_list(self, request: gr.Request = None):
        """Every storyboard on the deployment, newest first."""
        owner = require_owner(request)
        return [{"id": row["id"], "name": row["name"], "updated": row["updated"], "generated": bool(row["generated"])} for row in self.service.list(owner)]

    def storyboard_details(self, storyboard_id, request: gr.Request = None):
        """A storyboard's scenes: how each starts, its state and what it still needs."""
        owner = require_owner(request)
        try:
            return self._details(owner, str(storyboard_id or ""))
        except (H3Error, ValueError) as exc:
            raise gr.Error(str(exc)) from exc

    def _details(self, owner, storyboard_id) -> dict[str, Any]:
        board = self.service.load(owner, storyboard_id)
        states = sb.scene_states(board)
        scenes = [{
            "id": scene["id"], "key": scene.get("key"), "number": index + 1, "title": scene["title"],
            "seconds": round(sb.new_seconds(board, index), 3) if sb.is_media(scene) else int(scene["seconds"]),
            "kind": sb.MEDIA if sb.is_media(scene) else "generated", "link": scene["link"] if index else None, "runs_as": sb.runs_as(board, index),
            "cast": list(scene["cast"]), "state": states[index], "issues": sb.scene_issues(board, index, states),
            "takes": len(scene["takes"]),
        } for index, scene in enumerate(board["scenes"])]
        return {"id": storyboard_id, "name": board["name"], "settings": sb.profile_summary(board["profile"]),
                "cast": [member["name"] for member in board["cast"]],
                "total_seconds": sb.total_seconds(board), "scenes": scenes}
