"""Global pytest safety guards — prevent tests from ever downloading Hugging Face models locally."""

from __future__ import annotations

import os
import pytest


def _blocked_hf_download(*args, **kwargs):
    raise RuntimeError(
        "Blocked unmocked Hugging Face download during pytest! "
        "Mock the downloader in the test (or set H3_ALLOW_TEST_HF_DOWNLOAD=1 explicitly)."
    )


@pytest.fixture(autouse=True)
def _block_unmocked_hf_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.getenv("H3_ALLOW_TEST_HF_DOWNLOAD") == "1":
        return
    try:
        import huggingface_hub
    except ImportError:
        return
    for attr in ("snapshot_download", "hf_hub_download"):
        if hasattr(huggingface_hub, attr):
            monkeypatch.setattr(huggingface_hub, attr, _blocked_hf_download)
