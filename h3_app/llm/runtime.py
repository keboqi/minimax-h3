"""Late-bound process defaults for callers without explicit Studio services."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from h3_app.config import RuntimeConfig


def _environment() -> RuntimeConfig:
    return RuntimeConfig.from_environment(Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class RuntimeServices:
    runtime: Callable[[], RuntimeConfig] = _environment
    free_gpu: Callable[[], object] = lambda: None


services = RuntimeServices()
