"""Soundstage project asset lifecycle, three-layer revision tokens, and publication guards."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Iterable

from h3_app.soundstage.results import planning_audio, resolve_result
from h3_app.soundstage.visuals import STILLS_RECORD, plan_path, stills_dir
from h3_models import write_json_atomic

DRAFT_REV_KEY = "draft_rev"
PERFORMANCE_REV_KEY = "performance_rev"
RENDER_REV_KEY = "render_rev"
_LAYER_KEY_MAP = {
    "draft": DRAFT_REV_KEY,
    "performance": PERFORMANCE_REV_KEY,
    "render": RENDER_REV_KEY,
}


def layer_revisions(data: dict[str, Any] | None) -> dict[str, int]:
    """Return monotonic three-layer revision tokens for a project dict (lazy-defaulting legacy projects to 0)."""
    src = data if isinstance(data, dict) else {}
    return {
        DRAFT_REV_KEY: int(src.get(DRAFT_REV_KEY) or 0),
        PERFORMANCE_REV_KEY: int(src.get(PERFORMANCE_REV_KEY) or 0),
        RENDER_REV_KEY: int(src.get(RENDER_REV_KEY) or 0),
    }


def bump_revision(data: dict[str, Any], layer: str) -> int:
    """Increment the revision counter for ``layer`` ('draft', 'performance', or 'render') in place."""
    key = _LAYER_KEY_MAP.get(layer)
    if key is None:
        raise ValueError(f"Unknown Soundstage state layer: {layer!r}")
    nxt = int(data.get(key) or 0) + 1
    data[key] = nxt
    return nxt


def shot_input_fingerprint(row: dict[str, Any] | None) -> str:
    """Stable content digest of a shot's creative inputs so concurrent edits to other shots never block publish."""
    if not isinstance(row, dict):
        return ""
    video = row.get("video") if isinstance(row.get("video"), dict) else {}
    hf = row.get("hyperframe") if isinstance(row.get("hyperframe"), dict) else {}
    canonical = {
        "id": str(row.get("id") or ""),
        "beat": str(row.get("beat") or ""),
        "prompt": str(row.get("prompt") or ""),
        "transition": str(row.get("transition") or ""),
        "mode": str(row.get("mode") or "image"),
        "video_desc": str(video.get("description") or ""),
        "video_match_style": True if video.get("match_style") is None else bool(video.get("match_style")),
        "hf_brief": str(hf.get("brief") or ""),
        "hf_template": str(hf.get("template") or ""),
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class PublicationGuard:
    """Captures layer revisions and optional shot identity at async job start to prevent stale overwrites."""

    draft_rev: int
    performance_rev: int
    render_rev: int
    shot_id: str | None = None
    shot_fingerprint: str | None = None

    @classmethod
    def capture(
        cls,
        data: dict[str, Any] | None,
        *,
        shot_row: dict[str, Any] | None = None,
        shot_id: str | None = None,
    ) -> "PublicationGuard":
        revs = layer_revisions(data)
        resolved_id = shot_id or (str(shot_row.get("id") or "") if isinstance(shot_row, dict) else None) or None
        fp = shot_input_fingerprint(shot_row) if isinstance(shot_row, dict) else None
        return cls(
            draft_rev=revs[DRAFT_REV_KEY],
            performance_rev=revs[PERFORMANCE_REV_KEY],
            render_rev=revs[RENDER_REV_KEY],
            shot_id=resolved_id,
            shot_fingerprint=fp,
        )

    def draft_changed(self, current_data: dict[str, Any] | None) -> bool:
        return layer_revisions(current_data)[DRAFT_REV_KEY] != self.draft_rev

    def performance_changed(self, current_data: dict[str, Any] | None) -> bool:
        return layer_revisions(current_data)[PERFORMANCE_REV_KEY] != self.performance_rev

    def resolve_shot_target(
        self,
        plan: dict[str, Any] | None,
        fallback_index: int | None = None,
    ) -> tuple[int, dict[str, Any]] | None:
        """Locate the target shot by stable shot_id first, falling back to index only if shot_id is absent."""
        shots = (plan or {}).get("shots") if isinstance(plan, dict) else None
        if not isinstance(shots, list):
            return None
        if self.shot_id:
            for idx, row in enumerate(shots):
                if isinstance(row, dict) and (row.get("id") or f"shot_{idx + 1}") == self.shot_id:
                    return idx, row
            return None
        if fallback_index is not None and 0 <= fallback_index < len(shots) and isinstance(shots[fallback_index], dict):
            return fallback_index, shots[fallback_index]
        return None

    def can_publish_shot(
        self,
        plan: dict[str, Any] | None,
        fallback_index: int | None = None,
    ) -> tuple[bool, int | None, str]:
        """Verify target shot still exists and its inputs weren't modified concurrently."""
        target = self.resolve_shot_target(plan, fallback_index=fallback_index)
        if target is None:
            return False, None, "shot_removed"
        idx, row = target
        if self.shot_fingerprint and shot_input_fingerprint(row) != self.shot_fingerprint:
            return False, idx, "shot_modified"
        return True, idx, "ok"


def stage_unapplied_output(data: dict[str, Any], shot_id: str, kind: str, artifact: dict[str, Any]) -> None:
    """Preserve generated GPU/LLM work as a staged candidate when a concurrent edit touched the same shot."""
    staged = data.setdefault("_staged_outputs", {})
    if not isinstance(staged, dict):
        staged = {}
        data["_staged_outputs"] = staged
    bucket = staged.setdefault(str(shot_id), {})
    if not isinstance(bucket, dict):
        bucket = {}
        staged[str(shot_id)] = bucket
    bucket[str(kind)] = dict(artifact)


def _update_stills_source(stills_folder: Path, source_name: str) -> None:
    record_path = stills_folder / STILLS_RECORD
    if not record_path.is_file():
        return
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(record, dict):
        record["source"] = source_name
        write_json_atomic(record_path, record)


def _active_sidecar_audio(name: str, result: str | Path | None, output_dir: str | Path) -> Path:
    root = Path(output_dir)
    if result:
        resolved = resolve_result(result, root)
        if resolved is not None:
            cand_plan = plan_path(resolved)
            cand_stills = stills_dir(resolved, root)
            if cand_plan.is_file() or cand_stills.is_dir():
                return resolved
    return planning_audio(name, root)


def rename_project_assets(old_name: str, new_name: str, output_dir: str | Path) -> None:
    """Move pre-speech plan and stills sidecars when renaming a Soundstage project."""
    if not old_name or not new_name or old_name == new_name:
        return
    root = Path(output_dir)
    old_audio = planning_audio(old_name, root)
    new_audio = planning_audio(new_name, root)
    old_plan, old_stills = plan_path(old_audio), stills_dir(old_audio, root)
    new_plan, new_stills = plan_path(new_audio), stills_dir(new_audio, root)
    if old_plan.is_file() and not new_plan.exists():
        new_plan.parent.mkdir(parents=True, exist_ok=True)
        try:
            old_plan.replace(new_plan)
        except OSError:
            shutil.move(str(old_plan), str(new_plan))
    if old_stills.is_dir() and not new_stills.exists():
        new_stills.parent.mkdir(parents=True, exist_ok=True)
        try:
            old_stills.replace(new_stills)
        except OSError:
            shutil.move(str(old_stills), str(new_stills))
        _update_stills_source(new_stills, new_audio.name)


def clone_project_assets(
    source_name: str,
    source_result: str | Path | None,
    target_name: str,
    output_dir: str | Path,
) -> None:
    """Deep-copy plan, stills, portraits, HyperFrames, videos, and VFX sidecars into a cloned project."""
    if not source_name or not target_name or source_name == target_name:
        return
    root = Path(output_dir)
    src_audio = _active_sidecar_audio(source_name, source_result, root)
    dst_audio = planning_audio(target_name, root)
    src_plan = plan_path(src_audio)
    dst_plan = plan_path(dst_audio)
    if src_plan.is_file():
        dst_plan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_plan, dst_plan)
    src_stills = stills_dir(src_audio, root)
    dst_stills = stills_dir(dst_audio, root)
    if src_stills.is_dir():
        if dst_stills.exists():
            shutil.rmtree(dst_stills, ignore_errors=True)
        dst_stills.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_stills, dst_stills, ignore=shutil.ignore_patterns(".thumbs", "*.part"))
        _update_stills_source(dst_stills, dst_audio.name)


def purge_project_assets(
    name: str,
    result: str | Path | None,
    output_dir: str | Path,
    *,
    other_project_results: Iterable[str | Path | None] = (),
) -> None:
    """Clean up pre-speech and unreferenced post-speech sidecar trees when deleting a project.

    Media gallery files (the mixed audio file and saved illustrated MP4s) are preserved; only the
    ``.soundstage/stills/<stem>/`` sidecar folder and ``.<stem>.visual_plan.json`` are purged when
    no other Soundstage project references that result stem.
    """
    root = Path(output_dir)
    # 1. Always remove pre-speech draft sidecars for this project name.
    draft_audio = planning_audio(name, root)
    plan_path(draft_audio).unlink(missing_ok=True)
    draft_stills = stills_dir(draft_audio, root)
    if draft_stills.is_dir():
        shutil.rmtree(draft_stills, ignore_errors=True)

    # 2. Remove post-speech sidecars if no other project shares the same result stem.
    if not result:
        return
    resolved = resolve_result(result, root) or Path(str(result))
    target_stem = resolved.stem
    other_stems: set[str] = set()
    for other in other_project_results:
        if not other:
            continue
        other_resolved = resolve_result(other, root) or Path(str(other))
        other_stems.add(other_resolved.stem)
    if target_stem in other_stems:
        return
    plan_path(resolved).unlink(missing_ok=True)
    post_stills = stills_dir(resolved, root)
    if post_stills.is_dir():
        shutil.rmtree(post_stills, ignore_errors=True)
