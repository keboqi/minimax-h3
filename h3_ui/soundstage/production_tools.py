"""Local production checkpoints, stock video lookup and regeneration protection."""
from __future__ import annotations

import filecmp
import shutil
import uuid
from pathlib import Path

from fastapi import Body, Request

from h3_app.errors import H3Error
from h3_app.soundstage import stock, visuals
from h3_app.soundstage.visual_plan import edit_shot
from ..page_runs import guarded
from .page_common import file_response
from .page_store import editing, project_lock


def unlocked(rows, data, targets, expected=None):
    if any(type(i) is not int or not 0 <= i < len(rows) for i in targets):
        raise H3Error("Select shots from the current plan.")
    ids = [rows[i].get("shot_id") or rows[i].get("id") or f"shot_{i + 1}" for i in targets]
    if expected is not None and ids != expected:
        raise H3Error("Shot order changed. Reopen Production and review the selection.")
    locks = set(data.get("protected_shots") or ())
    return [i for i, shot_id in zip(targets, ids) if shot_id not in locks]


def stock_path(filename):
    clip = next((c for c in stock.load_catalog()["clips"] if c["filename"] == filename), None)
    if not clip or Path(filename).name != filename or not filename.endswith(".mp4"):
        raise H3Error("Choose an available catalog clip.")
    path = stock.clip_file_path(filename, pack=clip.get("pack"), rel_path=clip.get("rel_path")).resolve()
    if not path.is_relative_to(stock.STOCK_DIR.resolve()) or not path.is_file():
        raise H3Error("This stock clip is unavailable on this server.")
    return path


def install_asset_tools(app, api, owner_of, store, runs, check_available, read_mix, edit_plan, export, payload):
    @app.get(f"{api}/video/stock", include_in_schema=False)
    @guarded
    def catalog(request: Request, q: str = "", style: str = "", slot: str = "", brightness: str = ""):
        owner_of(request)
        if not stock.CATALOG_PATH.is_file():
            raise H3Error("The stock library is not installed on this server.")
        rows = stock.match_stock_clips(query=q, style=style, slot=slot, brightness=brightness,
                                       ready_only=True, include_neutral=True, limit=48)
        fields = ("filename", "title", "brightness", "recommended_duration_s", "avoid_when", "styles")
        return {"items": [{k: row.get(k) for k in fields} for row in rows]}

    @app.get(f"{api}/video/stock/clip", include_in_schema=False)
    @guarded
    def clip(request: Request, file: str):
        owner_of(request)
        return file_response(stock_path(file), request=request, media_type="video/mp4", immutable=True)

    @app.post(f"{api}/project/video/protect", include_in_schema=False)
    @guarded
    def protect(request: Request, name: str, body: dict = Body(...)):
        owner = owner_of(request)
        with runs.lock, project_lock(name):
            check_available(owner, name)
            _, _, _, saved = read_mix(name)
            rows = (saved or {}).get("plan", {}).get("shots", [])
            valid = {row.get("id") or f"shot_{i + 1}" for i, row in enumerate(rows)}
            ids = set(body.get("ids") or [])
            if not ids or not ids <= valid or type(body.get("locked")) is not bool:
                raise H3Error("Select shots from the current plan.")
            with editing(store, name, bump=None) as data:
                current = set(data.get("protected_shots") or [])
                data["protected_shots"] = sorted(current | ids if body["locked"] else current - ids)
        return payload(owner, name)

    @app.post(f"{api}/project/video/stock", include_in_schema=False)
    @guarded
    def attach(request: Request, name: str, body: dict = Body(...)):
        owner = owner_of(request)
        source = stock_path(str(body.get("filename") or ""))
        prompt = str(body.get("description") or "").strip()
        if not prompt:
            raise H3Error("Keep a generation prompt for this clip.")
        with runs.lock, project_lock(name):
            check_available(owner, name)
            audio, _, _, _ = read_mix(name)
            folder = visuals.stills_dir(audio, export.deps.runtime_config().output_dir) / "videos"

            def bind(plan):
                rows = plan["shots"]
                index = next((i for i, row in enumerate(rows)
                              if (row.get("id") or f"shot_{i + 1}") == body.get("shot_id")), None)
                if index is None:
                    raise H3Error("The shot has changed. Reopen the shot inspector.")
                for i in (index - 1, index + 1):
                    if 0 <= i < len(rows) and (rows[i].get("video") or {}).get("media_file") == source.name:
                        raise H3Error("Choose a different clip from the neighboring shot.")
                video = (rows[index].get("video") or {})
                if video.get("media_file") != body.get("previous") and (video.get("media_file") or body.get("previous")):
                    raise H3Error("The attached video changed. Review it before replacing.")
                preset = body.get("preset")
                rect = {"rect": {"preset": preset}} if not video.get("rect") and preset in ("full", "pip", "split", "inset") else {}
                updated = edit_shot(plan, index, video={
                    **rect,
                    "enabled": True, "state": "ready", "description": prompt, "source": "upload",
                    "origin": "project", "media_file": source.name, "match_style": True,
                    "window": {**(video.get("window") or {}), "trim_start": 0, "muted": True},
                })
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / source.name
                if not target.exists():
                    temp = folder / f".{uuid.uuid4().hex}.part"
                    try:
                        shutil.copyfile(source, temp)
                        temp.replace(target)
                    finally:
                        temp.unlink(missing_ok=True)
                elif target.is_symlink() or not filecmp.cmp(source, target, shallow=False):
                    raise H3Error("A different project video already uses that filename.")
                return updated

            return edit_plan(name, bind)(request)


def install_checkpoints(app, api, owner_of, store, runtime_config, lock, busy):
    from h3_app.soundstage.checkpoints import list_checkpoints, save_checkpoint, restore_checkpoint

    @app.get(f"{api}/project/checkpoints", include_in_schema=False)
    @guarded
    def list_points(request: Request, name: str):
        owner_of(request)
        return {"items": list_checkpoints(store, name)}

    @app.post(f"{api}/project/checkpoints", include_in_schema=False)
    @guarded
    def checkpoint(request: Request, name: str, body: dict = Body(...)):
        owner = owner_of(request)
        with lock, project_lock(name):
            if busy(owner, name):
                raise H3Error("Wait for active jobs to finish before checkpointing.")
            if body.get("restore"):
                target = restore_checkpoint(store, runtime_config(), name, body["restore"], owner=owner)
                return {"name": target, "projects": [
                    {"name": n, "generated": g} for n, g in store.soundstage_projects()]}
            return {"id": save_checkpoint(store, runtime_config(), name, body.get("label"))}


def install_review_routes(app, api, owner_of, store, runtime_config):
    from h3_app.soundstage.review import (
        mutate_review_approval,
        mutate_review_ignored,
        mutate_review_note,
        review_project,
    )

    @app.get(f"{api}/project/review", include_in_schema=False)
    @guarded
    def get_review(request: Request, name: str):
        owner_of(request)
        return review_project(store, runtime_config(), name)

    @app.post(f"{api}/project/review/notes", include_in_schema=False)
    @guarded
    def update_notes(request: Request, name: str, body: dict = Body(...)):
        owner_of(request)
        with project_lock(name):
            with editing(store, name, bump=None) as data:
                mutate_review_note(data, body)
        return review_project(store, runtime_config(), name)

    @app.post(f"{api}/project/review/ignore", include_in_schema=False)
    @guarded
    def update_ignore(request: Request, name: str, body: dict = Body(...)):
        owner_of(request)
        if type(body.get("ignored")) is not bool:
            raise H3Error("Specify whether to ignore or restore this warning.")
        with project_lock(name):
            with editing(store, name, bump=None) as data:
                mutate_review_ignored(data, str(body.get("id") or ""), body["ignored"])
        return review_project(store, runtime_config(), name)

    @app.post(f"{api}/project/review/approval", include_in_schema=False)
    @guarded
    def update_approval(request: Request, name: str, body: dict = Body(...)):
        owner_of(request)
        with project_lock(name):
            with editing(store, name, bump=None) as data:
                mutate_review_approval(data, str(body.get("status") or ""), str(body.get("note") or ""))
        return review_project(store, runtime_config(), name)
