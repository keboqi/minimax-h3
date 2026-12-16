"""Soundstage Auto & stage-grouped batch orchestration strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

STRATEGY_PROJECT_SEQUENTIAL = "project_sequential"
STRATEGY_STAGE_GROUPED = "stage_grouped"
BATCH_STRATEGIES = (STRATEGY_STAGE_GROUPED, STRATEGY_PROJECT_SEQUENTIAL)

STAGE_PREPARE = "prepare"
STAGE_CAST_AND_AUDIO = "cast_and_audio"
STAGE_SPEECH = "speech"
STAGE_ILLUSTRATE = "illustrate"
STAGE_ORDER = (STAGE_PREPARE, STAGE_CAST_AND_AUDIO, STAGE_SPEECH, STAGE_ILLUSTRATE)


@dataclass(frozen=True)
class StageStep:
    stage: str
    project_name: str
    illustrate: bool = False


def normalize_batch_strategy(raw: Any, *, project_count: int = 1) -> str:
    """Resolve batch execution strategy (defaulting to stage_grouped for multi-project batches)."""
    val = str(raw or "").strip().lower()
    if val in BATCH_STRATEGIES:
        return val
    return STRATEGY_STAGE_GROUPED if project_count > 1 else STRATEGY_PROJECT_SEQUENTIAL


def plan_stage_grouped_batches(
    project_names: Iterable[str],
    *,
    illustrate: bool = True,
    strategy: str | None = None,
) -> list[StageStep]:
    """Order multi-project batch work to keep each GPU model family resident across projects.

    In ``stage_grouped`` mode, all projects complete (1) LLM rewrites/plans, (2) VoiceDesign &
    Stable Audio clips, (3) Drama 3 / S2-Pro speech + alignment, and (4) ComfyUI stills/geometry/video
    in contiguous residency windows instead of thrashing VRAM on every project.
    """
    names = list(dict.fromkeys(str(n) for n in project_names if str(n).strip()))
    if not names:
        return []
    resolved = normalize_batch_strategy(strategy, project_count=len(names))
    stages = STAGE_ORDER if illustrate else (STAGE_PREPARE, STAGE_CAST_AND_AUDIO, STAGE_SPEECH)
    if resolved == STRATEGY_PROJECT_SEQUENTIAL:
        return [StageStep(stage=stage, project_name=name, illustrate=illustrate) for name in names for stage in stages]
    return [StageStep(stage=stage, project_name=name, illustrate=illustrate) for stage in stages for name in names]
