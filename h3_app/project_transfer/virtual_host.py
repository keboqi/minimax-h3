"""Virtual Host (`.bcpuppet`) export and import adapter for Persistent Workshop / cross-server sync."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from h3_app.errors import H3Error

from .archive import (
    _ArchiveSource,
    _ExportPlan,
    _StagingTransaction,
    _contained_path,
    _transfer_result,
    _unique_name,
)

_THUMB_EXTS = (".webp", ".png", ".jpg")


def _export_virtual_host(plan_out: _ExportPlan, avatar_id: str, *, runtime) -> str:
    from h3_app.virtual_hosts import store as podcast_avatars

    store = podcast_avatars.VirtualHostStore.for_runtime(runtime)
    entry = store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f'Virtual Host "{avatar_id}" no longer exists.')
    pkg = store.custom_dir / f"{entry['id']}.bcpuppet"
    if not pkg.is_file():
        raise H3Error(f'Virtual Host package "{avatar_id}" is missing on disk.')

    plan_out.add_file(pkg, "puppet.bcpuppet")
    thumb_ext = ""
    for ext in _THUMB_EXTS:
        cand = store.custom_dir / f"{entry['id']}{ext}"
        if cand.is_file() and cand.stat().st_size > 0:
            plan_out.add_file(cand, f"thumb{ext}")
            thumb_ext = ext
            break

    default_voice_key = str(entry.get("default_voice_key") or "").strip()
    default_voice_meta: dict[str, Any] | None = None
    if default_voice_key:
        try:
            from h3_app.audio import library as voice_library

            preset = voice_library.load_voice(default_voice_key, runtime)
            if preset.audio.is_file():
                ext = preset.audio.suffix.lower() or ".wav"
                plan_out.add_file(preset.audio, f"default_voice{ext}")
                default_voice_meta = {
                    "key": preset.key,
                    "name": preset.name,
                    "group": preset.group,
                    "transcript": preset.transcript,
                    "description": preset.description,
                    "ext": ext,
                }
        except Exception:
            default_voice_meta = None

    source_ref_ext = ""
    resolved_ref = store.resolve_source_ref_path(entry["id"])
    if resolved_ref is not None:
        ref_path, _ = resolved_ref
        source_ref_ext = ref_path.suffix.lower()
        plan_out.add_file(ref_path, f"source_ref{source_ref_ext}")

    portable_meta = {
        "id": entry["id"],
        "name": entry["name"],
        "style": entry.get("style") or "custom",
        "gender": entry.get("gender") or "",
        "look": entry.get("look") or "Custom .bcpuppet package",
        "thumb_ext": thumb_ext,
        "default_voice_key": default_voice_key,
        "source_prompt": str(entry.get("source_prompt") or "").strip(),
        "source_ref_ext": source_ref_ext,
    }
    if default_voice_meta is not None:
        portable_meta["default_voice"] = default_voice_meta
    plan_out.writestr("virtual_host.json", json.dumps(portable_meta, ensure_ascii=False, indent=2))
    return str(entry.get("name") or avatar_id)


def _new_virtual_host_id(orig_id: str, existing_ids: set[str]) -> str:
    base = orig_id[:44].rstrip("_-")
    if not base.startswith("custom-"):
        base = f"custom-{base or 'host'}"
    candidate = f"{base}-{uuid.uuid4().hex[:6]}"
    while candidate in existing_ids:
        candidate = f"{base}-{uuid.uuid4().hex[:6]}"
    return candidate


def _import_virtual_host(
    src: _ArchiveSource,
    *,
    runtime,
    conflict: str,
    source_id: str,
    source_name: str,
) -> dict[str, Any]:
    from h3_app.virtual_hosts import store as podcast_avatars

    raw_meta = json.loads(src.read_bytes("virtual_host.json"))
    if not isinstance(raw_meta, dict):
        raise H3Error("Invalid Virtual Host archive metadata.")

    puppet_bytes = src.read_bytes("puppet.bcpuppet")
    model = podcast_avatars.validate_bcpuppet_bytes(puppet_bytes)

    orig_id = podcast_avatars.normalize_avatar_id(raw_meta.get("id") or source_id)
    if not orig_id or not orig_id.startswith("custom-"):
        orig_id = f"custom-host-{uuid.uuid4().hex[:6]}"
    orig_name = (
        " ".join(str(raw_meta.get("name") or source_name or model.get("name") or orig_id).split())[:60]
        or orig_id
    )

    store = podcast_avatars.VirtualHostStore.for_runtime(runtime)
    with store._meta_lock:
        existing_list = store.list_custom_avatars()
        existing_ids = {str(item["id"]) for item in existing_list}
        existing_names = {str(item["name"]) for item in existing_list}
        existing = next((item for item in existing_list if item["id"] == orig_id), None)
        if existing is None:
            existing = next((item for item in existing_list if item["name"] == orig_name), None)

        if existing is not None:
            if conflict == "skip":
                return _transfer_result(
                    "virtual_host",
                    orig_id,
                    orig_name,
                    str(existing["id"]),
                    str(existing["name"]),
                    "skipped",
                )
            if conflict == "overwrite":
                target_id = str(existing["id"])
                target_name = orig_name
                status = "overwritten"
            else:
                target_id = _new_virtual_host_id(orig_id, existing_ids)
                target_name = _unique_name(orig_name, existing_names)
                status = "renamed"
        else:
            target_id = orig_id
            if conflict == "rename" and orig_name in existing_names:
                target_name = _unique_name(orig_name, existing_names)
                status = "renamed"
            else:
                target_name = orig_name
                status = "imported"

        pkg_dest = _contained_path(store.custom_dir, store.custom_dir / f"{target_id}.bcpuppet")
        thumb_ext = str(raw_meta.get("thumb_ext") or "").strip().lower()
        thumb_bytes: bytes | None = None
        if thumb_ext in _THUMB_EXTS and src.has_entry(f"thumb{thumb_ext}"):
            thumb_bytes = src.read_bytes(f"thumb{thumb_ext}")
        source_ref_ext = str(raw_meta.get("source_ref_ext") or "").strip().lower()
        source_ref_bytes: bytes | None = None
        if source_ref_ext in (".png", ".webp", ".jpg", ".jpeg") and src.has_entry(f"source_ref{source_ref_ext}"):
            source_ref_bytes = src.read_bytes(f"source_ref{source_ref_ext}")

        with _StagingTransaction() as tx:
            staged_pkg = tx.stage_file(pkg_dest)
            staged_pkg.write_bytes(puppet_bytes)
            if thumb_bytes is not None:
                thumb_dest = _contained_path(store.custom_dir, store.custom_dir / f"{target_id}{thumb_ext}")
                staged_thumb = tx.stage_file(thumb_dest)
                staged_thumb.write_bytes(thumb_bytes)
            if source_ref_bytes is not None:
                ref_dest = _contained_path(store.custom_dir, store.custom_dir / f"{target_id}.ref{source_ref_ext}")
                staged_ref = tx.stage_file(ref_dest)
                staged_ref.write_bytes(source_ref_bytes)
            # Restore editable layer sources if bundled in the export archive
            src_names = [n for n in src.prefix_entries("sources/") if "/" not in n[len("sources/"):]]
            if src_names:
                src_dest_dir = _contained_path(store.custom_dir, store.custom_dir / f"{target_id}.sources")
                src_dest_dir.mkdir(parents=True, exist_ok=True)
                for sname in src_names:
                    fname = sname[len("sources/"):]
                    if Path(fname).suffix.lower() not in {".png", ".json"}:
                        continue
                    s_dest = _contained_path(src_dest_dir, src_dest_dir / fname)
                    staged_s = tx.stage_file(s_dest)
                    staged_s.write_bytes(src.read_bytes(sname))
            tx.commit()

        default_voice_key = str(raw_meta.get("default_voice_key") or "").strip()
        raw_voice = raw_meta.get("default_voice")
        if default_voice_key and isinstance(raw_voice, dict):
            try:
                from tempfile import TemporaryDirectory
                from h3_app.audio import library as voice_library

                try:
                    voice_library.load_voice(default_voice_key, runtime)
                except Exception:
                    v_ext = str(raw_voice.get("ext") or ".wav").strip().lower()
                    arc_voice = f"default_voice{v_ext}"
                    if src.has_entry(arc_voice):
                        with TemporaryDirectory(prefix="h3_vh_voice_") as tmp_dir:
                            tmp_audio = Path(tmp_dir) / f"voice{v_ext}"
                            tmp_audio.write_bytes(src.read_bytes(arc_voice))
                            saved = voice_library.save_voice(
                                str(raw_voice.get("name") or target_name),
                                tmp_audio,
                                str(raw_voice.get("transcript") or ""),
                                runtime,
                                description=str(raw_voice.get("description") or ""),
                                group=str(raw_voice.get("group") or "Virtual Hosts"),
                            )
                            default_voice_key = saved.key
            except Exception:
                pass
        elif not default_voice_key and existing:
            default_voice_key = str(existing.get("default_voice_key") or "").strip()

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry = {
            "id": target_id,
            "name": target_name,
            "style": str(raw_meta.get("style") or (model.get("profile") or {}).get("id") or "custom")[:32],
            "gender": str(raw_meta.get("gender") or ""),
            "look": str(raw_meta.get("look") or f"Custom .bcpuppet ({len(model.get('layers') or [])} layers)"),
            "created_at": str(existing.get("created_at") or now) if existing else now,
            "updated_at": now,
        }
        source_prompt = str(raw_meta.get("source_prompt") or "").strip()
        if not source_prompt and existing:
            source_prompt = str(existing.get("source_prompt") or "").strip()
        if default_voice_key:
            entry["default_voice_key"] = default_voice_key
        if source_prompt:
            entry["source_prompt"] = source_prompt
        if source_ref_bytes is not None:
            entry["source_ref"] = f"{target_id}.ref{source_ref_ext}"
        store.upsert_custom_avatar_entry(entry)

    return _transfer_result("virtual_host", orig_id, orig_name, target_id, target_name, status, src=src, tx=tx)
