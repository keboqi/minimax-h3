"""Visual continuity state tracker inspired by Vidu S3's Director Recap engine.

Separates persistent scene state (character identity, worn attire, active props,
and environment) from transient segment gestures/expressions so multi-segment
Avatar timelines and multi-scene Storyboards carry persistent changes forward
while explicitly releasing temporary poses at segment boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class RecapState:
    """Persistent visual baseline carried between consecutive segments or scenes."""

    subject_identity: str = ""
    attire: str = ""
    environment: str = ""
    active_props: tuple[str, ...] = ()
    camera_framing: str = ""
    ending_pose_to_release: str = ""
    active_references: tuple[str, ...] = ()
    segment_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_identity": self.subject_identity,
            "attire": self.attire,
            "environment": self.environment,
            "active_props": list(self.active_props),
            "camera_framing": self.camera_framing,
            "ending_pose_to_release": self.ending_pose_to_release,
            "active_references": list(self.active_references),
            "segment_index": self.segment_index,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "RecapState":
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            subject_identity=str(data.get("subject_identity") or "").strip(),
            attire=str(data.get("attire") or "").strip(),
            environment=str(data.get("environment") or "").strip(),
            active_props=tuple(str(x).strip() for x in (data.get("active_props") or ()) if str(x or "").strip()),
            camera_framing=str(data.get("camera_framing") or "").strip(),
            ending_pose_to_release=str(data.get("ending_pose_to_release") or "").strip(),
            active_references=tuple(str(x).strip() for x in (data.get("active_references") or ()) if str(x or "").strip()),
            segment_index=int(data.get("segment_index") or 0),
        )


def plan_segment_boundaries(
    duration: float,
    *,
    reference_times: Sequence[float] = (),
    target_segment_seconds: float = 4.5,
) -> list[tuple[float, float]]:
    """Split ``duration`` into consecutive 3–5 s Avatar segments aligned with reference events.

    Follows Vidu S3's official segmentation rules:
    - ``<= 5.0 s`` stays a single segment.
    - ``> 5.0 s`` splits into 3–5 s segments summing to ``duration``, placing a
      ``0.5 s`` lead-in boundary before mid-clip reference replacements when space allows.
    """
    total = round(max(1.0, float(duration)) * 2.0) / 2.0
    if total <= 5.0:
        return [(0.0, total)]

    anchors: list[float] = [0.0, total]
    for ts in sorted(set(float(t) for t in reference_times)):
        if 1.0 <= ts < total - 1.0:
            lead = round(max(0.0, ts - 0.5) * 2.0) / 2.0
            anchors.append(lead if lead >= 2.5 else round(ts * 2.0) / 2.0)
    anchors = sorted(set(anchors))

    # Subdivide any span longer than 5.0 s into balanced 3–5 s segments.
    points: list[float] = [0.0]
    for idx in range(len(anchors) - 1):
        start, end = anchors[idx], anchors[idx + 1]
        span = end - start
        if span <= 5.0:
            points.append(end)
            continue
        count = max(2, int(round(span / max(3.0, min(5.0, target_segment_seconds)))))
        while span / count > 5.0:
            count += 1
        while count > 1 and span / count < 3.0:
            count -= 1
        step = span / count
        for k in range(1, count):
            candidate = round((start + step * k) * 2.0) / 2.0
            if candidate > points[-1] + 0.5 and candidate < end - 0.5:
                points.append(candidate)
        points.append(end)

    segments: list[tuple[float, float]] = []
    for a, b in zip(points, points[1:]):
        if b > a:
            segments.append((round(a, 2), round(b, 2)))
    return segments or [(0.0, total)]


def format_continuity_context(state: RecapState) -> str:
    """Format a persistent visual-state handoff block for LLM prompt writers (Avatar & Storyboard)."""
    lines: list[str] = []
    if state.subject_identity:
        lines.append(f"Persistent subject identity: {state.subject_identity}")
    if state.attire:
        lines.append(f"Current persistent attire: {state.attire}")
    if state.environment:
        lines.append(f"Current persistent environment: {state.environment}")
    if state.active_props:
        lines.append("Currently visible / held props: " + ", ".join(state.active_props))
    if state.camera_framing:
        lines.append(f"Previous ending camera framing: {state.camera_framing}")
    if state.ending_pose_to_release:
        lines.append(
            f"Ending posture to release smoothly at 0.0 s (do NOT freeze in Static Description): "
            f"{state.ending_pose_to_release}"
        )
    if state.active_references:
        lines.append("Active reference bindings: " + ", ".join(state.active_references))
    return "\n".join(lines)


def extract_recap_from_segment(prompt: str, *, previous: RecapState | None = None) -> RecapState:
    """Heuristically extract persistent state from a 7-section Avatar or 6-section prompt."""
    base = previous or RecapState()
    lines = [line.strip() for line in str(prompt or "").splitlines() if line.strip()]
    section = ""
    subjects: list[str] = []
    scenes: list[str] = []
    dynamic_lines: list[str] = []
    for line in lines:
        if line.startswith("#"):
            section = line.lstrip("#").strip().lower()
            continue
        if section == "static description":
            if line.startswith("<Subject"):
                subjects.append(line)
            elif line.startswith("<Scene"):
                scenes.append(line)
        elif section in {"dynamic description", "shot overview"}:
            dynamic_lines.append(line)

    subject_identity = subjects[0] if subjects else base.subject_identity
    environment = scenes[0] if scenes else base.environment
    props = tuple(subjects[1:]) if len(subjects) > 1 else base.active_props
    ending_hint = dynamic_lines[-1][:220] if dynamic_lines else base.ending_pose_to_release
    return RecapState(
        subject_identity=subject_identity,
        attire=base.attire,
        environment=environment,
        active_props=props,
        camera_framing=base.camera_framing,
        ending_pose_to_release=ending_hint,
        active_references=base.active_references,
        segment_index=base.segment_index + 1,
    )
