"""Browser verification for the redesigned Media page UX flows."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from h3_app.catalog import LAYER_DECOMPOSITION
from h3_app.jobs import JOBS
from h3_app.layered_images import create_layer_project
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from tests.test_media_page import FakeController


class StoreBackedFakeIndex:
    """Fake index exposing tags, favorites and metadata from WorkspaceStore."""

    def __init__(self, controller, store):
        self.controller = controller
        self.store = store
        self.versions = {}

    def inventory(self, mode, query="", favorite=False, *, limit=None, engine="", sort="newest"):
        rows, total = self.store.catalog_page(
            kind=mode,
            query=query.strip(),
            favorite=favorite,
            limit=limit,
            roots=(self.controller.root.resolve(),),
            engine=engine,
            sort=sort,
        )
        paths = tuple(Path(row["path"]) for row in rows)
        from types import SimpleNamespace
        return SimpleNamespace(paths=paths, records=tuple(rows), total=total, kind=mode)

    def summary(self):
        return self.store.catalog_summary(roots=(self.controller.root.resolve(),))

    def rebuild(self):
        yield "Historical scan complete: 3 files."


def run():
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        root = Path(directory)
        store = WorkspaceStore(root / "state")
        controller = FakeController(root / "library")

        img_a = controller.add("Image", "draft_pier.png")
        Image.new("RGB", (160, 90), "navy").save(img_a)
        Image.new("RGB", (80, 45), "navy").save(controller.root / "draft_pier.webp")
        write_snapshot(img_a, {
            "family": "FLUX 3",
            "method": "Base draft",
            "resolution": "960x540",
            "seed": 48109244,
            "prompt": "Rainy pier at dusk under warm sodium lamps.",
        })
        src_id = uuid.uuid5(uuid.NAMESPACE_URL, img_a.resolve().as_uri()).hex

        img_b = controller.add("Image", "upscaled_pier.png")
        Image.new("RGB", (320, 180), "teal").save(img_b)
        Image.new("RGB", (80, 45), "teal").save(controller.root / "upscaled_pier.webp")
        write_snapshot(img_b, {
            "family": "Kandinsky ImageSR",
            "method": "Kandinsky ImageSR 4x",
            "resolution": "1920x1080",
            "seed": 48109244,
            "prompt": "Rainy pier at dusk under warm sodium lamps.",
        })

        store.index_assets([
            (img_a, "Image", {"family": "FLUX 3", "_media": {"family": "FLUX 3", "registered_ns": 1}}),
            (img_b, "Image", {
                "family": "Kandinsky ImageSR",
                "source_asset_ids": [src_id],
                "_media": {"family": "Kandinsky ImageSR", "registered_ns": 2},
            }),
        ])

        app = FastAPI()
        install_owner_cookie(app, store)
        services = MediaPageServices(
            controller=controller,
            index=lambda: StoreBackedFakeIndex(controller, store),
            enhance=True,
        )
        install_media_page(app, MediaPageState(services))

        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(5000)

        with TestClient(app, base_url="http://test.local") as client, patch.object(JOBS, "store", store):
            def route(req):
                url = urlsplit(req.request.url)
                method = req.request.method
                body = req.request.post_data_buffer
                headers = dict(req.request.headers)
                response = client.request(
                    method,
                    url.path,
                    params=parse_qs(url.query, keep_blank_values=True),
                    content=body,
                    headers=headers,
                )
                req.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("http://test.local/**", route)
            page.goto("http://test.local/media/")

            # Switch to Image catalog and verify integrated Search button + Reset filters
            page.locator("#kinds").get_by_role("button", name=re.compile(r"^Image\b")).click()
            expect(page.locator("#grid .card")).to_have_count(2)
            page.locator("#query").fill("upscaled")
            page.get_by_role("button", name="Search", exact=True).click()
            expect(page.locator("#grid .card")).to_have_count(1)
            expect(page.locator("#reset-filters")).to_be_visible()
            page.locator("#reset-filters").click()
            expect(page.locator("#grid .card")).to_have_count(2)

            # A temporary listing error keeps the grid usable and allows a retry.
            page.route("**/media/api/items?*", lambda req: req.fulfill(status=503), times=1)
            page.locator("#refresh").click()
            expect(page.locator("#status")).to_contain_text("retry")
            expect(page.locator("#grid .card")).to_have_count(2)
            page.locator("#refresh").click()
            expect(page.locator("#status")).to_contain_text("2 matching")

            # Direct on-card starring without opening inspector first
            star_btn = page.get_by_role("button", name="Star upscaled_pier.png")
            first_thumbnail = page.locator("#grid .thumb img").first.element_handle()
            star_btn.click()
            expect(page.get_by_role("button", name="Remove star from upscaled_pier.png")).to_have_attribute("aria-pressed", "true")

            # Inspect upscaled_pier.png: verify structured prompt, parameter tiles, tag chips, and lineage jump
            page.locator("#grid .card").filter(has_text="upscaled_pier.png").locator(".card-main").click()
            expect(page.locator("#prompt-text")).to_contain_text("Rainy pier at dusk")
            expect(page.locator("#param-grid")).to_contain_text("1920x1080")
            expect(page.locator("#param-grid")).to_contain_text("48109244")
            expect(page.locator("#raw-json-box")).not_to_have_attribute("open", "")

            assert first_thumbnail.evaluate("img => img.isConnected")
            expect(page.locator("#grid .card-main[aria-pressed=true]")).to_be_focused()

            # Toggling a favorite must preserve unsaved tags and the current preview.
            page.locator("#tags").fill("unsaved")
            page.locator("#favorite").click()
            expect(page.locator("#favorite")).to_have_attribute("aria-pressed", "false")
            expect(page.locator("#tags")).to_have_value("unsaved")
            expect(star_btn).to_have_attribute("aria-pressed", "false")

            # Add tags & remove one via interactive tag chip
            page.locator("#tags").fill("noir, keeper")
            page.locator("#tags").press("Enter")
            expect(page.locator("#tag-chips")).to_contain_text("#noir")
            expect(page.locator("#tag-chips")).to_contain_text("#keeper")
            page.get_by_role("button", name="Remove tag noir").click()
            expect(page.locator("#tag-chips")).not_to_contain_text("#noir")
            expect(page.locator("#tag-chips")).to_contain_text("#keeper")

            # Hold a tag response until after the lineage jump to the ancestor.
            pending_saves = []
            page.route("**/media/api/annotate", lambda req: pending_saves.append(req), times=1)
            page.locator("#tags").fill("keeper, late")
            with page.expect_request("**/media/api/annotate"):
                page.locator("#tags-save").click()
            page.locator("#lineage").get_by_role("button", name="Inspect →").click()
            expect(page.locator("#item-name")).to_have_text("draft_pier.png")
            with page.expect_request_finished(lambda req: req.url.endswith("/media/api/annotate")):
                route(pending_saves.pop())
            expect(page.locator("#tags")).not_to_have_value("keeper, late")
            expect(page.locator("#item-name")).to_have_text("draft_pier.png")

            # Direct on-card A/B assignment + Sticky Compare Dock -> Full-Stage Compare & Parameter Diff
            page.get_by_role("button", name="Assign draft_pier.png to compare slot A").click()
            expect(page.locator("#compare-dock")).to_be_visible()
            page.get_by_role("button", name="Assign upscaled_pier.png to compare slot B").click()
            page.locator("#compare-run").click()

            expect(page.locator("#tray")).to_be_visible()
            expect(page.locator("#browse-workarea")).to_be_hidden()
            expect(page.locator("#compare-diff-rows .diff-row")).to_have_count(6)
            page.locator("#compare-diff-only").click()
            # Seed matches (48109244 == 48109244), so Changed only hides Seed!
            expect(page.locator("#compare-diff-rows")).not_to_contain_text("Seed")
            expect(page.locator("#compare-diff-rows")).to_contain_text("1920x1080")

            # Swap A/B & Zoom 200%
            page.locator("#compare-zoom-200").click()
            expect(page.locator("#compare-view .slider")).to_have_attribute("data-zoom", "200")
            page.locator("#compare-swap").click()
            expect(page.locator("#slots .slot").first).to_contain_text("upscaled_pier.png")
            page.locator("#compare-back").click()
            expect(page.locator("#browse-workarea")).to_be_visible()

            # Dedicated Batch GPU Workspace with numbered badges
            page.locator("#mode-batch").click()
            expect(page.locator("#batch-toolbar")).to_be_visible()
            page.locator("#batch-select-all").click()
            expect(page.locator("#grid .batch-check").first).to_have_text("#1")
            expect(page.locator("#grid .batch-check").nth(1)).to_have_text("#2")
            page.locator("#mode-browse").click()

            # Decomposition closes its dialog while the page polls, then opens the resulting asset.
            plate = root / "plate.png"
            Image.new("RGBA", (320, 180), "teal").save(plate)
            create_layer_project(img_b, [plate], (320, 180))
            pending = {"id": "layers-fixture", "active": True, "status": "Decomposing…"}
            finished = {**pending, "active": False, "status": "Layers ready.", "mode": "Image", "result": str(img_b)}
            page.route("**/media/api/enhance", lambda req: req.fulfill(json={"runs": {"enhance": pending}}))
            page.route("**/media/api/run", lambda req: req.fulfill(json={"runs": {"enhance": finished}}))
            page.route("**/media/api/run", lambda req: req.fulfill(status=503), times=1)
            page.locator("#grid .card").filter(has_text="draft_pier.png").locator(".card-main").click()
            page.locator("#tab-enhance").click()
            page.locator("#method").select_option(LAYER_DECOMPOSITION)
            page.locator("#enhance-run").click()
            page.locator('[data-layer-mode="bbox"]').click()
            overlay = page.locator("#decompose-bbox-overlay")
            bounds = overlay.bounding_box()
            page.mouse.move(bounds["x"] + 10, bounds["y"] + 10)
            page.mouse.down()
            page.mouse.move(bounds["x"] + 70, bounds["y"] + 50)
            expect(overlay.locator(".bbox-rect.draft")).to_be_visible()
            page.mouse.up()
            box = overlay.locator(".bbox-rect").bounding_box()
            assert abs(box["width"] - 60) < 1 and abs(box["height"] - 40) < 1, box
            page.locator("#decompose-run").click()
            expect(page.locator("#decompose-dialog")).to_be_hidden()
            expect(page.locator("#item-name")).to_have_text("upscaled_pier.png")
            page.locator("#layers-open").click()
            expect(page.locator("#layers-dialog")).to_be_visible()
            page.locator("#layer-name").fill("Water")
            page.locator("#layers-save").click()
            expect(page.locator("#layers-status")).to_have_text("Layer edits saved.")
            page.locator("#layers-close").click()
            page.locator("#layers-open").click()
            expect(page.locator("#layer-name")).to_have_value("Water")
            page.locator("#layers-close").click()

            # Quarantined Upkeep sheet: Empty library is only inside Library upkeep, not single-item manage
            expect(page.locator("#manage #empty-library")).to_have_count(0)
            page.locator("#upkeep-open").click()
            expect(page.locator("#add-dialog")).to_be_visible()
            expect(page.locator("#empty-library")).to_be_visible()
            page.locator("#empty-library").click()
            expect(page.locator("#upkeep-confirm")).to_be_visible()
            page.locator("#upkeep-confirm-no").click()
            expect(page.locator("#upkeep-confirm")).to_be_hidden()
            page.locator("#add-done").click()

            # Mobile viewport check: zero horizontal overflow and sticky mobile bar
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#dock-clear").click()
            page.locator("#grid .card").first.locator(".card-main").click()
            expect(page.locator("#mobile-bar")).to_be_visible()
            overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert overflow <= 1, f"Horizontal overflow on mobile: {overflow}px"

        browser.close()


if __name__ == "__main__":
    run()
