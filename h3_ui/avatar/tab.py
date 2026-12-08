"""The top-level Avatar tab: hosts the standalone `/avatar/` Vidu S3-Avatar workspace."""

from __future__ import annotations

import gradio as gr

FRAME = (
    '<iframe class="h3-avatar-frame" src="/avatar/" title="Avatar" '
    'allow="fullscreen; clipboard-write"></iframe>'
)


def build_avatar_tab(root) -> None:
    """Fill the top-level Avatar tab with the standalone `/avatar/` workspace."""
    with root:
        gr.HTML(FRAME)
