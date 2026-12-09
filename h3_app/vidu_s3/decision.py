"""Gemini Decision quality control for Vidu S3-Avatar takes & beat checkpoints."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Mapping, Sequence

from h3_app import media_review
from h3_app.audio import decision_qc
from h3_app.errors import H3Error
from h3_app.llm import decisions

AVATAR_LIPSYNC_LEVELS = (
    "Severe mismatch: mouth rarely moves with speech or speaks on silent gaps.",
    "Poor sync: noticeable timing lag, dropped words, or awkward mouth shapes.",
    "Acceptable sync: generally matches speech with occasional sluggish syllables.",
    "Good sync: believable mouth timing matching phonemes and pauses closely.",
    "Studio sync: natural, tight, expressive lip-sync throughout the take.",
)

AVATAR_IDENTITY_LEVELS = (
    "Wrong identity: face drifts into a different person or severely warps.",
    "Weak match: recognizable intermittently, but unstable facial structure.",
    "Partial match: keeps general look with minor facial proportion or hairline drift.",
    "Good match: consistent identity preserving portrait likeness clearly.",
    "Faithful match: preserves portrait likeness, lighting, and costume seamlessly.",
)

AVATAR_EXPRESSION_LEVELS = (
    "Frozen or distorted: robotic stare, jittery eyes, or broken expressions.",
    "Stiff delivery: repetitive nodding or unnatural micro-expressions.",
    "Acceptable delivery: steady head/face motion matching baseline mood.",
    "Expressive delivery: believable facial animation, blinking, and natural emotion.",
    "Compelling performance: lifelike gesture, gaze, breath, and vocal emotion.",
)

AVATAR_VISUAL_LEVELS = (
    "Broken video: severe flicker, warped jaw/teeth, or background tearing.",
    "Weak visuals: distracting blur, haloing, or temporal shimmer.",
    "Fair visuals: coherent motion with visible compression or minor artifacts.",
    "Good visuals: clean sharp frames and smooth temporal consistency.",
    "Clean broadcast video: sharp textures, steady framing, and artifact-free motion.",
)

SEAM_LEVELS = (
    "Broken seam: jarring jump cut, abrupt pose teleport, or lighting snap.",
    "Noticeable seam: visible stutter or sudden expression reset at the transition.",
    "Acceptable transition: slight shift at beat boundary, mostly coherent.",
    "Smooth transition: continuous pose, gaze, and lighting across the beat.",
    "Seamless transition: indistinguishable continuous performance across the checkpoint.",
)


def _score_pct(answer: Mapping[str, Any] | None) -> int | None:
    frac = decisions.score_fraction(answer)
    return round(frac * 100) if frac is not None else None


def score_avatar_take(
    video_path: str | Path,
    *,
    portrait_path: str | Path | None = None,
    audio_path: str | Path | None = None,
    prompt_timeline: Sequence[Mapping[str, Any]] = (),
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    beat_index: int | None = None,
    api_key: str = "",
    save: bool = True,
) -> dict[str, Any] | None:
    """Evaluate a Vidu S3-Avatar video against portrait, driving audio & beat prompts in ONE Decision call."""
    target = Path(video_path)
    if not target.is_file():
        raise H3Error("Avatar video file does not exist.")
    key = decisions.key_or_none(api_key)
    if key is None:
        return None

    prompts_summary = [
        f"Beat {i + 1} ({seg.get('time_range', ['?', '?'])[0]}-{seg.get('time_range', ['?', '?'])[1]}s): "
        f"{str(seg.get('prompt') or '')[:200]}"
        for i, seg in enumerate(prompt_timeline or ())
        if isinstance(seg, Mapping) and str(seg.get("prompt") or "").strip()
    ]
    header = ["Evaluate the generated Vidu S3-Avatar talking-head performance video."]
    if beat_index is not None:
        header.append(f"Focus beat index: Beat {int(beat_index) + 1}")
    if prompts_summary:
        header.append("Action & direction timeline:\n" + "\n".join(prompts_summary[:8]))

    raw_items: list[Any] = [decisions.text("\n".join(header))]
    has_portrait = False
    if portrait_path and Path(portrait_path).is_file():
        has_portrait = True
        raw_items.append(decisions.text("Target character portrait reference:"))
        raw_items.append(decisions.media_spec(Path(portrait_path), resolution="high"))

    seen_refs: set[str] = set()
    for ev in reference_timeline or ():
        if not isinstance(ev, Mapping):
            continue
        for img in ev.get("images") or ():
            if img and Path(img).is_file() and str(img) not in seen_refs and len(seen_refs) < 3:
                seen_refs.add(str(img))
                raw_items.append(decisions.text(f"Timeline appearance/outfit reference ({len(seen_refs)}):"))
                raw_items.append(decisions.media_spec(Path(img), resolution="high"))

    with ExitStack() as stack:
        if audio_path and Path(audio_path).is_file():
            tmp_dir = Path(stack.enter_context(TemporaryDirectory(prefix="h3-avatar-qc-")))
            compact_audio = decision_qc.write_compact_audio(
                Path(audio_path), dst=tmp_dir / "driving.mp3", max_seconds=45.0,
            )
            raw_items.append(decisions.text("Original driving vocal track:"))
            raw_items.append(decisions.media_spec(compact_audio))

        raw_items.append(decisions.text("Generated Avatar video take:"))
        raw_items.append(decisions.media_spec(target, resolution="medium"))

        questions: dict[str, dict[str, Any]] = {
            "lip_sync": decisions.score(
                "How accurately do mouth shapes and timing synchronize with the audible dialogue and pauses?",
                AVATAR_LIPSYNC_LEVELS,
            ),
            "identity": decisions.score(
                "How faithfully does the video preserve the portrait character's facial identity and appearance?"
                if has_portrait
                else "How consistent is the speaker's facial identity across the video?",
                AVATAR_IDENTITY_LEVELS,
            ),
            "expression": decisions.score(
                "How natural, expressive, and aligned with the prompt timeline are the head motion and expressions?",
                AVATAR_EXPRESSION_LEVELS,
            ),
            "visual_quality": decisions.score(
                "How clean, stable, and free of jaw/teeth warping or flicker are the video frames?",
                AVATAR_VISUAL_LEVELS,
            ),
            "clean_take": decisions.yes_no(
                "Is this take free of severe glitches (silent frozen frame, multi-face hallucination, broken jaw/teeth)?",
                yes="Clean, usable talking-head take.",
                no="Broken frames, frozen silence, or disturbing artifacts.",
            ),
        }
        blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="medium")
        answers = decisions.decide(questions, blocks, key=key, timeout=180)

    scores: dict[str, int] = {}
    for qk, sk in (("lip_sync", "lip_sync"), ("identity", "identity"), ("expression", "expression"), ("visual_quality", "visuals")):
        val = _score_pct(answers.get(qk))
        if val is not None:
            scores[sk] = val
    clean_p = decisions.yes_probability(answers.get("clean_take"))
    overall = round(sum(scores.values()) / len(scores)) if scores else 70
    if clean_p is not None and clean_p < 0.5:
        overall = min(overall, 45)
    passed = overall >= 65 and (clean_p is None or clean_p >= 0.55)
    label = media_review.label_for(overall, media_review.OVERALL_LABELS)
    payload: dict[str, Any] = {
        "status": media_review.DONE,
        "score": overall,
        "fit": overall,
        "score_label": label,
        "label": label,
        "scores": scores,
        "pass": passed,
        "tags": [],
        "clean_prob": round(clean_p, 3) if clean_p is not None else None,
        "model": decisions.MODEL,
        "finished": time.time(),
    }
    if save:
        media_review.save_decision(target, payload)
    return payload


def schedule_avatar_review(
    video_path: str | Path,
    *,
    portrait_path: str | Path | None = None,
    audio_path: str | Path | None = None,
    prompt_timeline: Sequence[Mapping[str, Any]] = (),
    reference_timeline: Sequence[Mapping[str, Any]] = (),
    api_key: str = "",
) -> bool:
    """Run ``score_avatar_take`` in a background daemon thread when a Decision key is configured."""
    target = Path(video_path)
    key = decisions.key_or_none(api_key)
    if key is None or not target.is_file():
        return False

    def _run() -> None:
        try:
            score_avatar_take(
                target,
                portrait_path=portrait_path,
                audio_path=audio_path,
                prompt_timeline=prompt_timeline,
                reference_timeline=reference_timeline,
                api_key=key,
                save=True,
            )
        except Exception as exc:
            media_review.save_decision(
                target,
                {"status": media_review.FAILED, "error": str(exc)[:300], "finished": time.time()},
            )

    threading.Thread(target=_run, name=f"avatar-qc-{target.name}", daemon=True).start()
    return True


def score_beat_transition(
    video_path: str | Path,
    *,
    beat_index: int,
    prompt: str = "",
    prev_prompt: str = "",
    api_key: str = "",
) -> dict[str, Any] | None:
    """Audit seam continuity and transition smoothness at an Avatar KV-resumed beat boundary."""
    target = Path(video_path)
    key = decisions.key_or_none(api_key)
    if key is None or not target.is_file():
        return None
    header = [
        f"Audit the transition into Beat {int(beat_index) + 1} in this generated Avatar take.",
        f"Previous beat prompt: {prev_prompt[:300] or '(n/a)'}",
        f"Resumed beat prompt: {prompt[:300] or '(n/a)'}",
    ]
    raw_items = [decisions.text("\n".join(header)), decisions.media_spec(target, resolution="medium")]
    questions = {
        "seam": decisions.score(
            f"How smooth and continuous is posture, gaze, and lighting across Beat {int(beat_index) + 1}?",
            SEAM_LEVELS,
        ),
        "identity": decisions.score("How consistent is the speaker's identity across the beat boundary?", AVATAR_IDENTITY_LEVELS),
        "lip_sync": decisions.score("How accurate is lip-sync fidelity around the resumed beat?", AVATAR_LIPSYNC_LEVELS),
    }
    with ExitStack() as stack:
        blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="medium")
        answers = decisions.decide(questions, blocks, key=key, timeout=120)
    seam_pct = _score_pct(answers.get("seam"))
    id_pct = _score_pct(answers.get("identity"))
    sync_pct = _score_pct(answers.get("lip_sync"))
    vals = [v for v in (seam_pct, id_pct, sync_pct) if v is not None]
    score = round(sum(vals) / len(vals)) if vals else 75
    return {
        "model": decisions.MODEL,
        "beat_index": int(beat_index),
        "score": score,
        "pass": score >= 65 and (seam_pct is None or seam_pct >= 50),
        "scores": {"seam": seam_pct, "identity": id_pct, "lip_sync": sync_pct},
    }
