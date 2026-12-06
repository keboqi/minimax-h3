"""The top-level Podcast tab: hosts the standalone `/podcast/` 3-track workstation page."""

from __future__ import annotations

import gradio as gr

FRAME = (
    '<iframe class="h3-podcast-frame" src="/podcast/" title="Podcast" '
    'allow="fullscreen; clipboard-write"></iframe>'
)


def build_podcast_tab(root) -> None:
    """Fill the top-level Podcast tab with the standalone `/podcast/` workstation."""
    with root:
        gr.HTML(FRAME)
