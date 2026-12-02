"""Plain records for probed video metadata."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    width: int
    height: int
    duration: float = 0.0
    frame_count: int = 0
    has_audio: bool = False
    color_space: str = ""
    color_transfer: str = ""
    color_primaries: str = ""
    color_range: str = ""
    pix_fmt: str = ""
    rotation: float = 0.0

    @property
    def display_size(self) -> tuple[int, int]:
        if abs(self.rotation) % 180 == 90:
            return self.height, self.width
        return self.width, self.height
