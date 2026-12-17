"""Safe-band layout contract for Soundstage overlays, HyperFrames, subtitles, and Virtual Hosts.

Overlays, titles, lower-thirds, and inset B-roll rects must remain within the ``y = 10%..64%``
vertical safe band when styled dialogue boxes (``vn``, ``rpg``, ``cinema``) or `.bcpuppet` hosts
are active so nothing collides with the bottom subtitle/avatar dock or top player chrome.
"""

from __future__ import annotations

from typing import Any

DEFAULT_DIALOGUE_STYLE = "cinema"

SAFE_BAND_TOP_PCT = 10.0
SAFE_BAND_BOTTOM_PCT = 64.0
SAFE_BAND_LEFT_PCT = 4.0
SAFE_BAND_RIGHT_PCT = 96.0


def safe_band_spec(*, dialogue_style: str = DEFAULT_DIALOGUE_STYLE, portrait: bool = False) -> dict[str, float]:
    """Return normalized percentage bounds for the active layout safe band."""
    style = str(dialogue_style or DEFAULT_DIALOGUE_STYLE).strip().lower()
    if style in ("vn", "rpg", "cinema"):
        bottom = 60.0 if portrait else SAFE_BAND_BOTTOM_PCT
    else:
        bottom = 82.0 if portrait else 84.0
    return {
        "top_pct": SAFE_BAND_TOP_PCT,
        "bottom_pct": bottom,
        "left_pct": SAFE_BAND_LEFT_PCT,
        "right_pct": SAFE_BAND_RIGHT_PCT,
    }


def check_rect_safe_band(
    rect: dict[str, Any] | None,
    *,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    portrait: bool = False,
) -> list[str]:
    """Return human-readable collision warnings if ``rect`` protrudes outside the active safe band."""
    if not isinstance(rect, dict):
        return []
    preset = str(rect.get("preset") or "").strip().lower()
    if preset == "full":
        return []
    try:
        x = float(rect.get("x", 0.0))
        y = float(rect.get("y", 0.0))
        w = float(rect.get("w", 0.0))
        h = float(rect.get("h", 0.0))
    except (TypeError, ValueError):
        return []
    if w >= 92.0 and h >= 92.0:
        return []
    band = safe_band_spec(dialogue_style=dialogue_style, portrait=portrait)
    warnings: list[str] = []
    if y < band["top_pct"] - 0.5:
        warnings.append(f"Top edge ({y:.1f}%) enters top chrome safe margin (< {band['top_pct']:.0f}%).")
    if y + h > band["bottom_pct"] + 0.5:
        warnings.append(
            f"Bottom edge ({y + h:.1f}%) overlaps subtitle/avatar zone (> {band['bottom_pct']:.0f}%)."
        )
    return warnings


def audit_shot_layout(
    shots: list[dict[str, Any]],
    *,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    portrait: bool = False,
) -> list[dict[str, Any]]:
    """Audit every shot's inset video rect against the active safe band contract."""
    issues: list[dict[str, Any]] = []
    for idx, shot in enumerate(shots or ()):
        if not isinstance(shot, dict):
            continue
        video = shot.get("video")
        if not isinstance(video, dict) or not video.get("enabled"):
            continue
        warnings = check_rect_safe_band(video.get("rect"), dialogue_style=dialogue_style, portrait=portrait)
        if warnings:
            issues.append(
                {
                    "index": idx,
                    "shot_id": str(shot.get("id") or f"shot_{idx + 1}"),
                    "warnings": warnings,
                }
            )
    return issues
