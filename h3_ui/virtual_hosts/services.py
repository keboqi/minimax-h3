"""Shared late-bound generation dependencies for pages with virtual hosts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from h3_app.config import RuntimeConfig
from h3_gpu import is_cpu_only

if TYPE_CHECKING:
    from h3_app.generation.services import GenerationServices
    from ..contracts import BootstrapServices


@dataclass(frozen=True)
class HostServices:
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    generation_services: Callable[[], GenerationServices] | None
    gpu: bool

    @classmethod
    def from_bootstrap(cls, app: BootstrapServices) -> HostServices:
        dubbing = getattr(getattr(app, "dubbing_actions", None), "services", None)
        return cls(
            runtime=app.engine_deps.runtime_config,
            free_gpu=getattr(dubbing, "free_gpu", None) or (lambda: None),
            generation_services=getattr(app.engine_deps, "generation_services", None),
            gpu=bool(getattr(dubbing, "gpu", not is_cpu_only())),
        )

    def hf_token(self) -> str | None:
        generation = self.generation_services() if callable(self.generation_services) else None
        token = getattr(generation, "hf_token", None)
        if callable(token):
            token = token()
        if token:
            return str(token)
        from h3_models import resolve_hf_token

        return resolve_hf_token()
