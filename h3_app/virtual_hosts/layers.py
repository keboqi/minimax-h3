"""Resolve the physical edits and logical inputs for the portrait slicer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .prompts import EXPRESSION_PRESETS, EXPRESSION_PROMPTS, MOUTH_PROMPTS, PROCEDURAL_EXPRESSIONS


@dataclass(frozen=True)
class LayerPlan:
    pipeline: str
    lids: str
    mouths: dict[str, str]
    expressions: dict[str, str]

    @property
    def keys(self) -> list[str]:
        # A multiplexed edit supplies multiple inputs but is rendered only once.
        return list(dict.fromkeys(("partmap", "bald", self.lids, *self.mouths.values(), *self.expressions.values())))

    def source_key(self, key: str) -> str:
        if key.startswith("mouth_"):
            return self.mouths.get(key.removeprefix("mouth_"), key)
        return key

    def slice_inputs(self, directory: Path) -> dict[str, Any]:
        inputs = {
            "pipeline": self.pipeline,
            "base_path": directory / "base.png",
            "partmap_path": directory / "partmap.png",
            "bald_path": directory / "bald.png",
            "lids_path": directory / f"{self.lids}.png",
            "mouth_paths": {k: directory / f"{v}.png" for k, v in self.mouths.items()},
            "expression_paths": {k: directory / f"{v}.png" for k, v in self.expressions.items()},
        }
        if self.pipeline in ("compact", "fast_sheet"):
            inputs.update(
                mux_expressions=set(self.expressions),
                procedural_expressions=PROCEDURAL_EXPRESSIONS if self.expressions else (),
                synthesize_half_mouth=True,
            )
        return inputs


def layer_plan(pipeline: str, preset: str = "standard", *, saved_dir: Path | None = None) -> LayerPlan:
    """Plan new edits or discover saved edits, including mixed multiplexed and standalone mouths."""
    def exists(key: str) -> bool:
        return saved_dir is None or (saved_dir / f"{key}.png").is_file()

    if pipeline in ("compact", "fast_sheet") and exists("mux_lids_open"):
        mouths = {"open": "mux_lids_open"}
        expressions = {}
        for mouth, expr in (("wide", "smile"), ("round", "surprised")):
            mux = f"mux_{expr}_{mouth}"
            if (saved_dir is not None or preset != "none") and exists(mux):
                mouths[mouth] = expressions[expr] = mux
            elif exists(f"mouth_{mouth}"):
                mouths[mouth] = f"mouth_{mouth}"
        return LayerPlan(pipeline, "mux_lids_open", mouths, expressions)

    exprs = EXPRESSION_PRESETS.get(preset, EXPRESSION_PRESETS["standard"]) if saved_dir is None else EXPRESSION_PROMPTS
    return LayerPlan(
        "classic", "lids",
        {k: f"mouth_{k}" for k in MOUTH_PROMPTS if exists(f"mouth_{k}")},
        {k: f"expr_{k}" for k in exprs if exists(f"expr_{k}")},
    )
