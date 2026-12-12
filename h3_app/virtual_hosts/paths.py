"""Resolve library locations without opening a store or migrating files."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def default_virtual_hosts_root(runtime: Any | None = None) -> Path:
    """Shared top-level Virtual Host (`.bcpuppet`) library root under the H3 workspace."""
    ws_env = str(os.environ.get("H3_WORKSPACE_DIR") or "").strip()
    if ws_env:
        base = Path(ws_env)
    elif runtime is not None and getattr(runtime, "outputs_dir", None) is not None:
        base = Path(runtime.outputs_dir) / ".h3-workspace"
    else:
        base = Path.cwd() / "gradio_outputs" / ".h3-workspace"
    return base.resolve() / "virtual_hosts"


def legacy_library(root: Path) -> Path:
    return root.parent / "podcast_projects" / "_avatars"
