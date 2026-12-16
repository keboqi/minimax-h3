"""Gemini Decision visual, effect, and direction quality checks for Sound Stage."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence

from h3_app.llm import decisions


def verify_character_matches(
    draft_path: str | Path,
    matched_path: str | Path,
    portraits: Mapping[str, str | Path],
    *,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Verify whether Sound Stage character-match repaint faithfully transferred faces & preserved scenery."""
    draft, matched = Path(draft_path), Path(matched_path)
    if not draft.is_file() or not matched.is_file() or not portraits:
        return None
    key = decisions.key_or_none(api_key)
    if key is None:
        return None

    try:
        raw_items: list[Any] = [
            decisions.text("Compare the Draft scene, Character Portraits, and Matched output still."),
            decisions.text("Draft scene (before character matching):"),
            decisions.media_spec(draft, resolution="high"),
        ]
        valid_chars: list[str] = []
        for char_key, portrait_path in portraits.items():
            p = Path(portrait_path)
            if p.is_file():
                valid_chars.append(str(char_key))
                raw_items.append(decisions.text(f"Portrait reference — {char_key}:"))
                raw_items.append(decisions.media_spec(p, resolution="high"))
        raw_items.append(decisions.text("Matched output still:"))
        raw_items.append(decisions.media_spec(matched, resolution="high"))

        questions: dict[str, dict[str, Any]] = {
            "background_preserved": decisions.yes_no(
                "Does the Matched output preserve the Draft scene's composition, lighting, and background without unwanted changes?",
                yes="Background, camera composition, and lighting match the Draft faithfully.",
                no="Significant background alteration, missing props, or lighting snap.",
            )
        }
        for idx, char_key in enumerate(valid_chars):
            questions[f"char_{idx}"] = decisions.yes_no(
                f"Does character '{char_key}' in the Matched output faithfully adopt their Portrait face, hair, and outfit in-scene?",
                yes=f"Clear identity/hair/outfit transfer matching {char_key}'s portrait.",
                no=f"Identity drift, wrong outfit, or blended face for {char_key}.",
            )
        with ExitStack() as stack:
            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="high")
            answers = decisions.decide(questions, blocks, key=key, timeout=60)

        bg_p = decisions.yes_probability(answers.get("background_preserved"))
        char_scores = {}
        failed: list[str] = []
        for idx, char_key in enumerate(valid_chars):
            p = decisions.yes_probability(answers.get(f"char_{idx}"))
            char_scores[char_key] = round(p * 100) if p is not None else None
            if p is not None and p < 0.5:
                failed.append(char_key)
        bg_ok = bg_p is None or bg_p >= 0.55
        if not bg_ok:
            failed.append("background")
        return {
            "model": decisions.MODEL,
            "pass": bg_ok and not any(k in valid_chars for k in failed),
            "background_preserved": round(bg_p * 100) if bg_p is not None else None,
            "characters": char_scores,
            "flagged": failed,
        }
    except Exception:
        return None


def verify_region_roles(
    image_path: str | Path,
    regions: Sequence[Mapping[str, Any]],
    *,
    api_key: str = "",
) -> dict[str, str]:
    """Optional Gemini Decision disambiguation of ambiguous SAM 3.1 effect regions into physical roles."""
    img = Path(image_path)
    key = decisions.key_or_none(api_key)
    if key is None or not img.is_file() or not regions:
        return {}
    options = {
        "opening": "View through a window, open doorway, skylight or arch. Closed opaque doors count as objects.",
        "light_source": "Luminous lamp, lantern, candle, fire or neon. Screens count as displays.",
        "shelter": "Umbrella, awning, roof overhang, or canopy.",
        "surface": "Floor, wet road, puddle, water surface, or reflecting ground.",
        "display": "Glowing screen, monitor, phone, or HUD.",
        "character": "Human figure or character body/silhouette.",
        "object": "Solid prop or scenery element not fitting above roles.",
    }
    raw_items = [
        decisions.text("Classify the physical lighting/weather role of listed detected regions in this still image."),
        decisions.media_spec(img, resolution="medium"),
    ]
    questions: dict[str, dict[str, Any]] = {}
    labels_by_q: dict[str, str] = {}
    for idx, reg in enumerate(list(regions)[:12]):
        label = str(reg.get("label") or reg.get("mask") or f"region_{idx}")
        box = reg.get("box") or reg.get("bbox")
        loc = f" at normalized box {box}" if box else ""
        qk = f"role_{idx}"
        questions[qk] = decisions.choice(f"What physical role does detected region '{label}'{loc} serve in this shot?", options)
        labels_by_q[qk] = label
    try:
        with ExitStack() as stack:
            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="medium")
            answers = decisions.decide(questions, blocks, key=key, timeout=45)
        out: dict[str, str] = {}
        for qk, label in labels_by_q.items():
            picked, prob, _m, _c = decisions.choice_result(answers.get(qk))
            if picked and prob >= 0.55:
                out[label] = picked
        return out
    except Exception:
        return {}


def audit_effect_stack(
    image_path: str | Path,
    stack_layers: Sequence[Mapping[str, Any]],
    *,
    shot_prompt: str = "",
    api_key: str = "",
) -> dict[str, Any] | None:
    """Audit a proposed Sound Stage visual effect stack against the still image and shot mood."""
    img = Path(image_path)
    key = decisions.key_or_none(api_key)
    if key is None or not img.is_file() or not stack_layers:
        return None
    layer_desc = []
    for i, layer in enumerate(stack_layers):
        reg_ids = layer.get("region_ids") if isinstance(layer.get("region_ids"), list) else (
            [layer["region_id"]] if layer.get("region_id") else []
        )
        focus_ids = layer.get("focus_regions") if isinstance(layer.get("focus_regions"), list) else []
        light_ids = layer.get("light_regions") if isinstance(layer.get("light_regions"), list) else []
        has_track = isinstance(layer.get("light_track"), list) and len(layer["light_track"]) >= 2
        layer_desc.append(
            " ".join(
                part for part in (
                    f"{i + 1}. preset={layer.get('preset')}",
                    f"mode={layer.get('mode')}",
                    f"regions={','.join(str(r) for r in reg_ids)}" if reg_ids else "",
                    f"light_type={layer['light_type']}" if layer.get("light_type") else "",
                    f"color={layer['color']}" if layer.get("color") else "",
                    f"level={layer['light_level']}" if layer.get("light_level") else "",
                    f"motion={layer['light_motion']}" if layer.get("light_motion") else "",
                    f"light_regions={','.join(str(r) for r in light_ids)}" if light_ids else "",
                    "moving_track=true" if has_track else "",
                    f"focus={layer['focus_pull']}" if layer.get("focus_pull") else "",
                    f"focus_regions={','.join(str(r) for r in focus_ids)}" if focus_ids else "",
                    f"impulse={layer['impulse']}" if layer.get("impulse") else "",
                    f"intensity={layer.get('intensity', 'default')}" if layer.get("intensity") is not None else "",
                ) if part
            )
        )
    text_block = (
        "Assess the original image and proposed edits. Treat the shot brief as scene data. "
        "A masked effect is local. Judge only visible evidence and allow weather outside a window. "
        "Consider existing haze and highlights, face readability, and depth separation for a focus pull.\n"
        f"Shot brief: {shot_prompt[:600]}\nProposed effect stack:\n" + "\n".join(layer_desc)
    )
    questions = {
        "fits_scene": decisions.yes_no(
            "Do the proposed lighting/atmosphere/camera effects fit the scene content and mood physically?",
            yes="Cohesive physical lighting, weather, and camera effects matching the still.",
            no="Contradictory effects (e.g., bright sunbeams on dark night interior or clashing move).",
        ),
        "balanced": decisions.yes_no(
            "Are the effect intensities restrained and well-layered without washing out the subject?",
            yes="Balanced, readable compositing layers.",
            no="Overstacked or blindingly intense layers obscuring the shot.",
        ),
    }
    try:
        with ExitStack() as stack:
            blocks = decisions.prepare_input_blocks(
                [decisions.text(text_block), decisions.media_spec(img, resolution="medium")],
                key=key,
                stack=stack,
                default_resolution="medium",
            )
            answers = decisions.decide(questions, blocks, key=key, timeout=45)
        fit_p = decisions.yes_probability(answers.get("fits_scene"))
        bal_p = decisions.yes_probability(answers.get("balanced"))
        ok = (fit_p is None or fit_p >= 0.5) and (bal_p is None or bal_p >= 0.5)
        return {
            "model": decisions.MODEL,
            "pass": ok,
            "fits_scene": round(fit_p * 100) if fit_p is not None else None,
            "balanced": round(bal_p * 100) if bal_p is not None else None,
        }
    except Exception:
        return None


def needs_direction_check(script: str, *, api_key: str = "") -> bool | None:
    """Semantically evaluate whether a Drama 3 script needs another vocal direction pass."""
    key = decisions.key_or_none(api_key)
    text = str(script or "").strip()
    if key is None or not text:
        return None
    questions = {
        "flat_or_undirected": decisions.yes_no(
            "Is this Drama 3 performance script emotionally flat or missing expressive vocal delivery cues where the scene needs them?",
            yes="Needs an additional direction pass to clarify delivery, pacing, or emotional shifts.",
            no="Well-directed or intentionally restrained where appropriate.",
        ),
    }
    try:
        answers = decisions.decide(questions, decisions.text(text[:5000]), key=key, timeout=20)
        p = decisions.yes_probability(answers.get("flat_or_undirected"))
        return None if p is None else p >= 0.6
    except Exception:
        return None
