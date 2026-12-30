"""Browser E2E verification for Remote Media Management & Fast Transfer UX."""

from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.media_catalog import MediaCatalog
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.asset_index import AssetIndex
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from h3_ui.media_console import media_controller
from h3_ui.project_transfer import install_project_transfer_routes


def _make_runtime(root: Path) -> RuntimeConfig:
    outputs = root / "outputs"
    output = root / "output"
    inp = root / "input"
    for folder in (outputs, output, inp):
        folder.mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        script_dir=root,
        comfy_dir=root / "comfy",
        comfy_url="http://127.0.0.1:8188",
        outputs_dir=outputs,
        models_config=root / "models.json",
        input_root=inp,
        output_root=output,
    )


def run() -> None:
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        root = Path(directory)

        # Remote server (mounted via install_project_transfer_routes with private_workshop=True)
        remote_rt = _make_runtime(root / "remote_rt")
        remote_store = WorkspaceStore(root / "remote_state")
        remote_catalog = MediaCatalog(remote_store, lambda: remote_rt)
        for name, color, prompt in (
            ("remote_alpha.png", "navy", "Harbor crane in morning fog"),
            ("remote_beta.png", "teal", "Lantern alley in pouring rain"),
            ("remote_gamma.png", "crimson", "Red desert canyon at dusk"),
        ):
            p = remote_rt.outputs_dir / name
            Image.new("RGB", (128, 80), color).save(p, format="PNG")
            write_snapshot(p, {"family": "FLUX 3", "settings": {"prompt": prompt}}, record_job=False)
            remote_catalog.register(p, {"family": "FLUX 3"})

        remote_app = FastAPI()
        install_project_transfer_routes(
            remote_app,
            store=remote_store,
            runtime_config=lambda: remote_rt,
            private_workshop=True,
        )

        # Local server
        local_rt = _make_runtime(root / "local_rt")
        local_store = WorkspaceStore(root / "local_state")
        local_catalog = MediaCatalog(local_store, lambda: local_rt)
        local_ctrl = media_controller(local_rt)
        local_index = AssetIndex(local_store, local_ctrl.list_media_paths, catalog=local_catalog)
        local_app = FastAPI()
        install_owner_cookie(local_app, local_store)
        install_media_page(
            local_app,
            MediaPageState(MediaPageServices(controller=local_ctrl, index=lambda: local_index, enhance=False)),
        )

        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(8000)

        with (
            TestClient(local_app, base_url="http://test.local") as client,
            patch.object(JOBS, "store", local_store),
            patch("h3_ui.media.remote_routes.httpx.Client", side_effect=lambda *a, **kw: TestClient(remote_app)),
        ):
            def route(req):
                url = urlsplit(req.request.url)
                response = client.request(
                    req.request.method,
                    url.path,
                    params=parse_qs(url.query, keep_blank_values=True),
                    content=req.request.post_data_buffer,
                    headers=dict(req.request.headers),
                )
                req.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("http://test.local/**", route)
            page.goto("http://test.local/media/")

            # 1. Click Remote source -> opens dialog -> connect via URL -> auto-switches to remote library
            page.locator("#source-remote").click()
            expect(page.locator("#remote-dialog")).to_be_visible()
            page.locator("#remote-url-input").fill("https://workshop.example")
            page.locator("#remote-url-connect").click()

            expect(page.locator("#remote-banner")).to_be_visible()
            expect(page.locator("#remote-banner-title")).to_contain_text("Manage & Transfer")
            expect(page.locator("#remote-banner-scan")).to_be_visible()
            expect(page.locator("#grid .card")).to_have_count(3)

            # 2. Star a remote card directly + inspect & edit tags on remote
            page.get_by_role("button", name="Star remote_alpha.png").click()
            expect(page.get_by_role("button", name="Remove star from remote_alpha.png")).to_have_attribute("aria-pressed", "true")

            page.locator("#grid .card").filter(has_text="remote_alpha.png").locator(".card-main").click()
            expect(page.locator("#prompt-text")).to_contain_text("Harbor crane")
            expect(page.locator("#tags")).to_be_enabled()
            page.locator("#tags").fill("keeper, fog")
            page.locator("#tags").press("Enter")
            expect(page.locator("#tag-chips")).to_contain_text("#keeper")
            expect(page.locator("#tag-chips")).to_contain_text("#fog")

            # 3. Single-item delete on remote with inline confirmation
            page.locator("#grid .card").filter(has_text="remote_gamma.png").locator(".card-main").click()
            expect(page.locator("#delete-selected")).to_have_text("Delete remote item…")
            page.locator("#delete-selected").click()
            expect(page.locator("#confirm")).to_be_visible()
            page.locator("#confirm-yes").click()
            expect(page.locator("#grid .card")).to_have_count(2)

            # 4. Batch mode on remote: Batch tag + Fast Pull with live Transfer Progress Card & Queue
            page.locator("#mode-batch").click()
            page.locator("#batch-select-all").click()
            expect(page.locator("#batch-organize-box")).to_be_visible()
            page.locator("#batch-tags-input").fill("synced")
            page.locator("#batch-tags-add").click()
            expect(page.locator("#toast")).to_contain_text("Updated 2 remote items")

            page.locator("#batch-transfer-run").click()
            expect(page.locator("#transfer-progress")).to_be_visible()
            expect(page.locator("#transfer-status")).to_contain_text("Imported 2 items")
            page.locator("#transfer-details-toggle").click()
            expect(page.locator("#transfer-items .transfer-item-row")).to_have_count(2)

            # 5. Switch back to Local -> verify 2 imported items exist, then push with Skip existing -> dedup skip!
            page.locator("#source-local").click()
            expect(page.locator("#grid .card")).to_have_count(2)
            page.locator("#mode-batch").click()
            page.locator("#batch-select-all").click()
            expect(page.locator("#batch-conflict")).to_have_value("skip")
            page.locator("#batch-transfer-run").click()
            expect(page.locator("#transfer-status")).to_contain_text(re.compile(r"already on workshop\.example"))
            expect(page.locator("#transfer-items")).to_contain_text("Already on remote")

            # Dismiss completed transfer card
            page.locator("#transfer-dismiss").click()
            expect(page.locator("#transfer-progress")).to_be_hidden()

        browser.close()


if __name__ == "__main__":
    run()
