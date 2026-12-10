"""Gemini Decision quality control for Remake windows, seam continuity, and frame alignment."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Mapping, Sequence

from h3_app import media_review
from h3_app.errors import H3Error
from h3_app.llm import decisions

from .media import extract_frame

SEAM_LEVELS = (
    "Severe seam break: glaring jump cut, lighting snap, or body/object teleport.",
    "Weak seam: clear continuity mismatch or abrupt color/exposure jump.",
    "Fair seam: small transition shift at the boundary, mostly watchable.",
    "Good seam: smooth boundary preserving pose, palette, and motion continuity.",
    "Seamless boundary: continuous transition matching carried frames naturally.",
)

EDIT_ADHERENCE_LEVELS = (
    "Edit missing: requested change did not happen or targeted the wrong subject.",
    "Weak edit: faint change with heavy bleed into untouched regions.",
    "Partial edit: main change visible, but details or reference fidelity lag.",
    "Good edit: cleanly applies the requested replacement/swap matching references.",
    "Exact edit: faithful replacement/action preserving untouched scene context.",
)


def _score_pct(answer: Mapping[str, Any] | None) -> int | None:
    return decisions.score_pct(answer)


def score_remake_window(
    take_path: str | Path,
    *,
    source_clip: str | Path | None = None,
    carried_frame: str | Path | None = None,
    pictures: Sequence[str | Path] = (),
    prompt: str = "",
    mode: str = "Swap",
    window_index: int = 0,
    api_key: str = "",
    save: bool = True,
) -> dict[str, Any] | None:
    """Evaluate a rendered Remake window on edit adherence, seam continuity & identity in ONE Decision call."""
    take = Path(take_path)
    if not take.is_file():
        raise H3Error("Remake window video file does not exist.")
    key = decisions.key_or_none(api_key)
    if key is None:
        return None

    header = [
        f"Evaluate Remake Window {int(window_index) + 1} (mode: {mode}).",
        f"Edit / continuation prompt: {' '.join(str(prompt or '').split())[:1500] or '(none)'}",
    ]
    raw_items: list[Any] = [decisions.text("\n".join(header))]
    has_carried = bool(carried_frame and Path(carried_frame).is_file())
    if source_clip and Path(source_clip).is_file():
        raw_items.append(decisions.text("Original trimmed source window:"))
        raw_items.append(decisions.media_spec(Path(source_clip), resolution="low"))
    if has_carried and carried_frame is not None:
        raw_items.append(decisions.text("Carried boundary frame from previous window:"))
        raw_items.append(decisions.media_spec(Path(carried_frame), resolution="high"))
    for idx, pic in enumerate(pictures or (), start=1):
        if pic and Path(pic).is_file():
            raw_items.append(decisions.text(f"Reference image {idx}:"))
            raw_items.append(decisions.media_spec(Path(pic), resolution="high"))
            if idx >= 4:
                break
    raw_items.append(decisions.text("Rendered Remake window take:"))
    raw_items.append(decisions.media_spec(take, resolution="medium"))

    questions: dict[str, dict[str, Any]] = {
        "edit_adherence": decisions.score(
            "How faithfully does the rendered take perform the requested edit / prompt using the reference images?",
            EDIT_ADHERENCE_LEVELS,
        ),
        "visual_quality": decisions.score(
            "How clean and artifact-free are the visuals, motion, and lighting?",
            media_review.VISUAL_LEVELS,
        ),
        "background_preservation": decisions.yes_no(
            "Does the untouched background and scene lighting stay faithful to the source window?",
            yes="Untouched scenery, lighting, and camera motion remain consistent.",
            no="Noticeable unintended background morphing, flicker, or relighting.",
        ),
    }
    if has_carried:
        questions["seam_continuity"] = decisions.score(
            "How seamlessly does the window continue from the carried boundary frame?",
            SEAM_LEVELS,
        )

    with ExitStack() as stack:
        blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="medium")
        answers = decisions.decide(questions, blocks, key=key, timeout=150)

    edit_pct = _score_pct(answers.get("edit_adherence"))
    vis_pct = _score_pct(answers.get("visual_quality"))
    seam_pct = _score_pct(answers.get("seam_continuity")) if has_carried else None
    bg_p = decisions.yes_probability(answers.get("background_preservation"))

    scores: dict[str, int] = {}
    for k, v in (("edit", edit_pct), ("visuals", vis_pct), ("seam", seam_pct)):
        if v is not None:
            scores[k] = v
    if bg_p is not None:
        scores["background"] = round(bg_p * 100)
    vals = list(scores.values())
    overall = round(sum(vals) / len(vals)) if vals else 75
    passed = overall >= 65 and (seam_pct is None or seam_pct >= 50)
    label = media_review.label_for(overall, media_review.OVERALL_LABELS)
    payload: dict[str, Any] = {
        "status": media_review.DONE,
        "window_index": int(window_index),
        "score": overall,
        "fit": edit_pct if edit_pct is not None else overall,
        "score_label": label,
        "label": label,
        "scores": scores,
        "pass": passed,
        "tags": [],
        "model": decisions.MODEL,
        "finished": time.time(),
    }
    if save:
        media_review.save_decision(take, payload)
    return payload



def schedule_remake_window_review(
    take_path: str | Path,
    *,
    source_clip: str | Path | None = None,
    carried_frame: str | Path | None = None,
    pictures: Sequence[str | Path] = (),
    prompt: str = "",
    mode: str = "Swap",
    window_index: int = 0,
    api_key: str = "",
) -> bool:
    """Queue non-blocking Remake window QC on the shared bounded Decision review executor."""
    target = Path(take_path)
    pics_copy = tuple(pictures or ())
    return media_review.schedule_custom(
        target,
        lambda resolved_key: score_remake_window(
            target,
            source_clip=source_clip,
            carried_frame=carried_frame,
            pictures=pics_copy,
            prompt=prompt,
            mode=mode,
            window_index=window_index,
            api_key=resolved_key,
            save=False,
        ),
        api_key=api_key,
    )


def verify_alignment(
    video_path: str | Path,
    picture_path: str | Path,
    *,
    frame: int = 0,
    pin_info: Any = None,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Verify whether a Remake reference picture aligns cleanly with the source video frame in pose & scale."""
    vid = Path(video_path)
    pic = Path(picture_path)
    if not vid.is_file() or not pic.is_file():
        raise H3Error("Source video and reference picture must both exist to verify alignment.")
    key = decisions.key_or_none(api_key)
    if key is None:
        return None

    with ExitStack() as stack:
        tmp_dir = Path(stack.enter_context(TemporaryDirectory(prefix="remake-align-qc-")))
        frame_img = tmp_dir / "source_frame.png"
        try:
            extract_frame(str(vid), max(0, int(frame)), frame_img)
            source_block_path = frame_img if frame_img.is_file() else vid
            source_res = "high" if frame_img.is_file() else "low"
        except Exception:
            source_block_path = vid
            source_res = "low"

        pin_desc = f" (pin frame={pin_info})" if pin_info is not None else ""
        raw_items = [
            decisions.text(f"Check visual subject alignment between Source Video Frame{pin_desc} and Edited/Reference Picture."),
            decisions.text("Source video frame:"),
            decisions.media_spec(source_block_path, resolution=source_res),
            decisions.text("Reference picture to pin/apply:"),
            decisions.media_spec(pic, resolution="high"),
        ]
        questions = {
            "pose_match": decisions.yes_no(
                "Do subject pose, framing scale, camera angle, and screen position match well between the source frame and reference picture?",
                yes="Subject scale, pose, and placement align cleanly for compositing/remake.",
                no="Significant scale mismatch, shifted subject location, or incompatible angle.",
            ),
            "scene_compatible": decisions.yes_no(
                "Are lighting direction and perspective compatible between the reference picture and source frame?",
                yes="Compatible perspective and lighting.",
                no="Jarring perspective or lighting mismatch.",
            ),
        }
        blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="high")
        answers = decisions.decide(questions, blocks, key=key, timeout=60)

    pose_p = decisions.yes_probability(answers.get("pose_match"))
    scene_p = decisions.yes_probability(answers.get("scene_compatible"))
    vals = [round(p * 100) for p in (pose_p, scene_p) if p is not None]
    score = round(sum(vals) / len(vals)) if vals else 75
    aligned = (pose_p is None or pose_p >= 0.55) and (scene_p is None or scene_p >= 0.5)
    return {
        "model": decisions.MODEL,
        "aligned": aligned,
        "score": score,
        "scores": {
            "pose_match": round(pose_p * 100) if pose_p is not None else None,
            "scene_compatible": round(scene_p * 100) if scene_p is not None else None,
        },
        "note": "Alignment looks consistent." if aligned else "Subject pose/scale or perspective differs from source frame; consider adjusting pin frame or alignment.",
    }
