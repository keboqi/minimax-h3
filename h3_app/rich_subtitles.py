"""Shared rich subtitle style specification, defaults, and option validation.

Single source of truth for the 9 subtitle styles (classic, vn, rpg, cinema, ensemble,
bubble, kinetic, lower_third, caption) and unified appearance/avatar/speaker options
used across Soundstage, Storyboard, and Dubbing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from h3_app.errors import H3Error

SUBTITLE_STYLES: tuple[tuple[str, str], ...] = (
    ("classic", "Classic"),
    ("vn", "Visual Novel"),
    ("rpg", "RPG Box"),
    ("cinema", "Cinematic"),
    ("ensemble", "Ensemble Lanes"),
    ("bubble", "Speech Bubble"),
    ("kinetic", "Kinetic Pop"),
    ("lower_third", "Lower-Third"),
    ("caption", "Broadcast CC"),
)
SUBTITLE_STYLE_IDS: tuple[str, ...] = tuple(key for key, _ in SUBTITLE_STYLES)
AVATAR_FREE_STYLES: frozenset[str] = frozenset()

DEFAULT_SOUNDSTAGE_SUBTITLE_STYLE = "cinema"
DEFAULT_VIDEO_SUBTITLE_STYLE = "classic"
DEFAULT_SUBTITLE_SIZE = 100
DEFAULT_AVATAR_SIZE = 50
DEFAULT_AVATAR_HOLD = 18
AVATAR_HOLD_RANGE = (0, 86400)
DEFAULT_DIALOGUE_OPACITY = 30
DEFAULT_CLASSIC_OPACITY = 66
DEFAULT_SPEAKER_NAME = "Narrator"

SUBTITLE_SIZES: tuple[int, int, int] = (50, 200, 10)
AVATAR_SIZES: tuple[int, int, int] = (50, 160, 10)
DIALOGUE_OPACITIES: tuple[int, int, int] = (0, 100, 5)
AVATAR_MODES: tuple[str, ...] = ("per_speaker", "single")


def normalize_subtitle_style(value: Any, *, default: str = DEFAULT_VIDEO_SUBTITLE_STYLE) -> str:
    key = str(value or "").strip().lower()
    if key in SUBTITLE_STYLE_IDS:
        return key
    return default if default in SUBTITLE_STYLE_IDS else DEFAULT_VIDEO_SUBTITLE_STYLE


def style_supports_avatars(style: str) -> bool:
    return normalize_subtitle_style(style) not in AVATAR_FREE_STYLES


def subtitle_styles_payload() -> list[dict[str, str]]:
    return [{"id": key, "label": label} for key, label in SUBTITLE_STYLES]


def clamp_int(value: Any, *, default: int, low: int, high: int, error_message: str) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3Error(error_message) from exc
    return max(low, min(high, parsed))


@dataclass(frozen=True)
class RichSubtitleOptions:
    """Unified rich subtitle rendering options shared across studios."""

    style: str = DEFAULT_VIDEO_SUBTITLE_STYLE
    size: int = DEFAULT_SUBTITLE_SIZE
    opacity: int = DEFAULT_CLASSIC_OPACITY
    karaoke: bool = True
    show_speaker: bool = False
    default_speaker: str = DEFAULT_SPEAKER_NAME
    show_avatar: bool = False
    avatar_mode: str = "single"
    avatar_id: str = ""
    avatar_flip_x: bool = False
    avatar_size: int = DEFAULT_AVATAR_SIZE
    speaker_avatars: dict[str, str] = field(default_factory=dict)
    avatar_hold: int = DEFAULT_AVATAR_HOLD

    @property
    def uses_canvas_overlay(self) -> bool:
        """True when burn-in requires the Canvas overlay renderer rather than plain FFmpeg libass."""
        return self.style != "classic" or self.has_active_avatar

    @property
    def has_active_avatar(self) -> bool:
        if not self.show_avatar or not style_supports_avatars(self.style):
            return False
        if self.avatar_mode == "single":
            return bool(self.avatar_id.strip())
        return bool(self.speaker_avatars)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        default_style: str = DEFAULT_VIDEO_SUBTITLE_STYLE,
        default_opacity: int | None = None,
        default_show_speaker: bool = False,
        default_show_avatar: bool = False,
    ) -> "RichSubtitleOptions":
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise H3Error("Invalid subtitle options.")

        raw_style = raw.get("style", raw.get("subtitle_style"))
        if raw_style is not None and str(raw_style).strip():
            style_key = str(raw_style).strip().lower()
            if style_key not in SUBTITLE_STYLE_IDS:
                raise H3Error(f"Choose a valid subtitle style ({', '.join(SUBTITLE_STYLE_IDS)}).")
            style = style_key
        else:
            style = normalize_subtitle_style(default_style)

        size = clamp_int(
            raw.get("size", raw.get("subtitle_size")),
            default=DEFAULT_SUBTITLE_SIZE,
            low=SUBTITLE_SIZES[0],
            high=SUBTITLE_SIZES[1],
            error_message="Subtitle size must be a percentage.",
        )

        # Backwards compatibility: map legacy boolean `backdrop: false` to opacity 0.
        raw_opacity = raw.get("opacity", raw.get("dialogue_opacity"))
        if raw_opacity is None and "backdrop" in raw:
            raw_opacity = DEFAULT_CLASSIC_OPACITY if raw.get("backdrop") else 0
        fallback_opacity = (
            default_opacity
            if default_opacity is not None
            else (DEFAULT_CLASSIC_OPACITY if style == "classic" else DEFAULT_DIALOGUE_OPACITY)
        )
        opacity = clamp_int(
            raw_opacity,
            default=fallback_opacity,
            low=DIALOGUE_OPACITIES[0],
            high=DIALOGUE_OPACITIES[1],
            error_message="Subtitle opacity must be between 0 and 100.",
        )

        karaoke = bool(raw.get("karaoke", True))
        show_speaker = bool(raw.get("show_speaker", default_show_speaker))
        default_speaker = str(raw.get("default_speaker") or DEFAULT_SPEAKER_NAME).strip() or DEFAULT_SPEAKER_NAME
        show_avatar = bool(raw.get("show_avatar", default_show_avatar))
        avatar_mode = str(raw.get("avatar_mode") or "single").strip().lower()
        if avatar_mode not in AVATAR_MODES:
            avatar_mode = "single"
        avatar_id = str(raw.get("avatar_id") or "").strip()
        assignments = raw.get("speaker_avatars", {})
        if not isinstance(assignments, dict) or any(
            not isinstance(name, str) or not isinstance(host, str) for name, host in assignments.items()
        ):
            raise H3Error("Choose a virtual host for each speaker.")
        speaker_avatars = {
            name.strip(): host.strip() for name, host in assignments.items() if name.strip() and host.strip()
        }
        avatar_flip_x = bool(raw.get("avatar_flip_x", False))
        avatar_size = clamp_int(
            raw.get("avatar_size"),
            default=DEFAULT_AVATAR_SIZE,
            low=AVATAR_SIZES[0],
            high=AVATAR_SIZES[1],
            error_message="Avatar size must be a percentage.",
        )
        return cls(
            style=style,
            size=size,
            opacity=opacity,
            karaoke=karaoke,
            show_speaker=show_speaker,
            default_speaker=default_speaker,
            show_avatar=show_avatar,
            avatar_mode=avatar_mode,
            avatar_id=avatar_id,
            speaker_avatars=speaker_avatars,
            avatar_flip_x=avatar_flip_x,
            avatar_size=avatar_size,
            avatar_hold=clamp_int(
                raw.get("avatar_hold"), default=DEFAULT_AVATAR_HOLD,
                low=AVATAR_HOLD_RANGE[0], high=AVATAR_HOLD_RANGE[1],
                error_message="Avatar hold must be a number of seconds.",
            ),
        )


def resolve_speaker_label(
    speaker: Any,
    *,
    show_speaker: bool,
    default_speaker: str = DEFAULT_SPEAKER_NAME,
) -> str | None:
    """Return the display speaker name, falling back to `default_speaker` when speaker is on."""
    if not show_speaker:
        return None
    name = str(speaker or "").strip()
    return name or default_speaker or DEFAULT_SPEAKER_NAME
