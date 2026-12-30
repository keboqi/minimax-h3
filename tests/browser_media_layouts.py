"""Browser E2E verification for Media multi-layout workspace, adaptive resizable inspector, pinned scrolling, and infinite auto-load."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from h3_app.jobs import JOBS
from h3_app.provenance import write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from tests.browser_media_redesign import StoreBackedFakeIndex
from tests.test_media_page import FakeController


def _seed_items(controller: FakeController, store: WorkspaceStore, count: int = 60) -> None:
    """Create ``count`` indexed assets (> page_size=48) with thumbs, specs, seeds, and tags."""
    records = []
    colors = ("navy", "teal", "maroon", "olive", "indigo", "slategray")
    engines = ("FLUX 3", "Kandinsky ImageSR", "Ming-Image", "MiniMax H3")
    for idx in range(count):
        num = idx + 1
        name = f"take_{num:03d}.png"
        path = controller.add("Image", name)
        color = colors[idx % len(colors)]
        Image.new("RGB", (240, 135), color).save(path)
        Image.new("RGB", (80, 45), color).save(controller.root / f"take_{num:03d}.webp")
        engine = engines[idx % len(engines)]
        seed = 500000 + num
        resolution = "1920x1080" if num % 2 == 0 else "1280x720"
        if num in (1, 35, 60):
            write_snapshot(path, {
                "family": engine,
                "method": "Studio render",
                "resolution": resolution,
                "seed": seed,
                "prompt": f"Cinematic keyframe #{num:03d} in moody tungsten studio light.",
            })
        records.append((path, "Image", {
            "family": engine,
            "resolution": resolution,
            "seed": seed,
            "_media": {
                "family": engine,
                "size": 1_500_000 + num * 42_000,
                "registered_ns": 1_000_000 + num,
            },
        }))
    store.index_assets(records)
    # Annotate top item so tags render cleanly in Table & Inspector
    top_path = controller.root / "Image" / f"take_{count:03d}.png"
    top_id = uuid.uuid5(uuid.NAMESPACE_URL, top_path.resolve().as_uri()).hex
    store.annotate(top_id, favorite=True, tags=["hero", "approved", "cut-a"])


def run() -> None:
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        root = Path(directory)
        store = WorkspaceStore(root / "state")
        controller = FakeController(root / "library")
        _seed_items(controller, store, count=60)

        app = FastAPI()
        install_owner_cookie(app, store)
        services = MediaPageServices(
            controller=controller,
            index=lambda: StoreBackedFakeIndex(controller, store),
            enhance=True,
        )
        install_media_page(app, MediaPageState(services))

        @app.get("/framed-host", response_class=HTMLResponse)
        def framed_host():
            return (
                "<!doctype html><html><body style='margin:0;padding:48px 16px 16px'>"
                "<iframe id='media-frame' src='/media/' style='width:100%;border:0'></iframe>"
                "</body></html>"
            )

        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(7000)

        with TestClient(app, base_url="http://test.local") as client, patch.object(JOBS, "store", store):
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

            # 1. Initial load renders page_size=48 items with infinite sentinel in "more" state
            expect(page.locator("#grid .card")).to_have_count(48)
            expect(page.locator("#infinite-sentinel")).to_have_attribute("data-state", "more")
            expect(page.locator("#infinite-status")).to_contain_text("48 of 60")

            # 2. Viewport-locked independent scroll + pinned right column (no scroll-to-top needed)
            scroll_metrics = page.evaluate("""() => {
                const sc = document.getElementById('browse-scroll');
                const insp = document.getElementById('inspector').getBoundingClientRect();
                return {
                    appH: document.getElementById('app').getBoundingClientRect().height,
                    scrollH: sc.scrollHeight,
                    clientH: sc.clientHeight,
                    inspTop: insp.top,
                    inspBottom: insp.bottom,
                };
            }""")
            assert scroll_metrics["appH"] <= 961, scroll_metrics
            assert scroll_metrics["scrollH"] > scroll_metrics["clientH"] + 200, scroll_metrics
            assert scroll_metrics["inspTop"] < 160 and scroll_metrics["inspBottom"] <= 961, scroll_metrics

            # Scroll deep into #browse-scroll (without hitting auto-load bottom yet) & click a deep item
            page.evaluate("""() => {
                const sc = document.getElementById('browse-scroll');
                sc.scrollTop = 900;
            }""")
            expect(page.locator("#scroll-top-btn")).to_be_visible()
            # Click take_035.png while scrolled down
            deep_card = page.locator("#grid .card").filter(has_text="take_035.png").locator(".card-main")
            deep_card.scroll_into_view_if_needed()
            scroll_before_click = page.evaluate("document.getElementById('browse-scroll').scrollTop")
            assert scroll_before_click > 300, scroll_before_click
            deep_card.click()
            expect(page.locator("#item-name")).to_have_text("take_035.png")
            expect(page.locator("#prompt-text")).to_contain_text("#035")

            # Right column must still be pinned in view, and left pane must NOT have jumped to top
            after_click = page.evaluate("""() => {
                const insp = document.getElementById('inspector').getBoundingClientRect();
                return {
                    inspTop: insp.top,
                    inspBottom: insp.bottom,
                    scrollTop: document.getElementById('browse-scroll').scrollTop,
                    winScrollY: window.scrollY,
                };
            }""")
            assert after_click["inspTop"] < 160 and after_click["inspBottom"] <= 961, after_click
            assert after_click["scrollTop"] > 250, after_click
            assert after_click["winScrollY"] == 0, after_click

            # 3. Automatic infinite scroll when scrolling to the bottom of #browse-scroll
            page.evaluate("""() => {
                const sc = document.getElementById('browse-scroll');
                sc.scrollTop = sc.scrollHeight;
            }""")
            expect(page.locator("#grid .card")).to_have_count(60)
            expect(page.locator("#infinite-sentinel")).to_have_attribute("data-state", "done")
            expect(page.locator("#more")).to_be_hidden()

            # Scroll-to-top button resets #browse-scroll back to 0
            page.locator("#scroll-top-btn").click()
            page.wait_for_function("document.getElementById('browse-scroll').scrollTop < 10")
            expect(page.locator("#scroll-top-btn")).to_be_hidden()

            # 4. Storyboard/Soundstage-style draggable resizer + adaptive right column container queries
            resizer = page.locator("#workarea-resizer")
            rbox = resizer.bounding_box()
            assert rbox is not None
            page.mouse.move(rbox["x"] + rbox["width"] / 2, rbox["y"] + rbox["height"] / 2)
            page.mouse.down()
            page.mouse.move(rbox["x"] - 170, rbox["y"] + rbox["height"] / 2, steps=8)
            page.mouse.up()

            wide_state = page.evaluate("""() => {
                const insp = document.getElementById('inspector');
                const ov = document.querySelector('.inspector-overview-grid');
                const img = document.querySelector('#preview img');
                return {
                    width: Math.round(insp.getBoundingClientRect().width),
                    saved: localStorage.getItem('h3_media_split_width_catalog'),
                    pinLabel: document.getElementById('inspector-pin-label').textContent,
                    ovDisplay: getComputedStyle(ov).display,
                    ovCols: getComputedStyle(ov).gridTemplateColumns.split(' ').length,
                    imgMaxH: getComputedStyle(img).maxHeight,
                };
            }""")
            assert wide_state["width"] >= 550, wide_state
            assert wide_state["saved"] == str(wide_state["width"]), wide_state
            assert "Wide" in wide_state["pinLabel"], wide_state
            assert wide_state["ovDisplay"] == "grid" and wide_state["ovCols"] == 2, wide_state
            assert wide_state["imgMaxH"] == "360px", wide_state

            # Compact preset (S = 340px): single-column param-grid, icon-only favorite, 185px preview max-height
            page.locator('#inspector-width-presets button[data-width-preset="compact"]').click()
            compact_state = page.evaluate("""() => {
                const insp = document.getElementById('inspector');
                const pg = document.getElementById('param-grid');
                const favLbl = document.getElementById('favorite-label');
                const img = document.querySelector('#preview img');
                return {
                    width: Math.round(insp.getBoundingClientRect().width),
                    pinLabel: document.getElementById('inspector-pin-label').textContent,
                    paramCols: getComputedStyle(pg).gridTemplateColumns.trim().split(/\\s+/).length,
                    favDisplay: getComputedStyle(favLbl).display,
                    imgMaxH: getComputedStyle(img).maxHeight,
                };
            }""")
            assert 336 <= compact_state["width"] <= 344, compact_state
            assert "Compact" in compact_state["pinLabel"], compact_state
            assert compact_state["paramCols"] == 1, compact_state
            assert compact_state["favDisplay"] == "none", compact_state
            assert compact_state["imgMaxH"] == "185px", compact_state

            # Double-click resizer resets to default 430px (Balanced)
            resizer.dblclick()
            balanced_state = page.evaluate("""() => {
                const insp = document.getElementById('inspector');
                const pg = document.getElementById('param-grid');
                const favLbl = document.getElementById('favorite-label');
                return {
                    width: Math.round(insp.getBoundingClientRect().width),
                    pinLabel: document.getElementById('inspector-pin-label').textContent,
                    paramCols: getComputedStyle(pg).gridTemplateColumns.trim().split(/\\s+/).length,
                    favDisplay: getComputedStyle(favLbl).display,
                };
            }""")
            assert 426 <= balanced_state["width"] <= 434, balanced_state
            assert "Balanced" in balanced_state["pinLabel"], balanced_state
            assert balanced_state["paramCols"] == 2, balanced_state
            assert balanced_state["favDisplay"] != "none", balanced_state

            # Keyboard resize via ArrowLeft (+24px)
            resizer.focus()
            resizer.press("ArrowLeft")
            after_key = page.evaluate("Math.round(document.getElementById('inspector').getBoundingClientRect().width)")
            assert 450 <= after_key <= 458, after_key

            # 5. Layout 2: Stage (Hero screening, single canonical #preview mount, stepping, zoom, rail toggle)
            page.locator('#layout-switch button[data-layout="stage"]').click()
            expect(page.locator("#stage-workspace")).to_be_visible()
            expect(page.locator("#browse-scroll")).to_be_hidden()
            expect(page.locator("#stage-empty")).to_be_hidden()
            stage_check = page.evaluate("""() => {
                const mount = document.getElementById('stage-hero-mount');
                const previews = document.querySelectorAll('#preview');
                const img = mount.querySelector('#preview img');
                const card = document.querySelector('.stage-card').getBoundingClientRect();
                const imgRect = img ? img.getBoundingClientRect() : null;
                return {
                    previewCount: previews.length,
                    inMount: mount.contains(document.getElementById('preview')),
                    imgW: imgRect ? imgRect.width : 0,
                    imgH: imgRect ? imgRect.height : 0,
                    fitsCard: imgRect ? (imgRect.bottom <= card.bottom + 2 && imgRect.top >= card.top - 2) : false,
                };
            }""")
            assert stage_check["previewCount"] == 1 and stage_check["inMount"], stage_check
            assert stage_check["imgW"] > 100 and stage_check["imgH"] > 50 and stage_check["fitsCard"], stage_check

            # Step next / prev in Stage
            before_name = page.locator("#item-name").text_content()
            page.locator("#stage-next").click()
            expect(page.locator("#item-name")).not_to_have_text(before_name)
            page.locator("#stage-prev").click()
            expect(page.locator("#item-name")).to_have_text(before_name)

            # 200% zoom & collapsible finishing rail
            page.locator("#stage-zoom-200").click()
            expect(page.locator("#stage-hero-mount")).to_have_attribute("data-zoom", "200")
            page.locator("#inspector-toggle").click()
            expect(page.locator("#inspector")).to_be_hidden()
            page.locator("#inspector-toggle").click()
            expect(page.locator("#inspector")).to_be_visible()

            # 6. Layout 3: Table (Metadata audit, inline checkboxes, filename quick-inspect, Stage jump)
            page.locator('#layout-switch button[data-layout="table"]').click()
            expect(page.locator("#table-view")).to_be_visible()
            expect(page.locator("#grid")).to_be_hidden()
            expect(page.locator("#table-body tr")).to_have_count(60)
            row_60 = page.locator("#table-body tr").filter(has_text="take_060.png")
            expect(row_60).to_contain_text("#approved")
            expect(row_60).to_contain_text("+1")
            expect(row_60).to_contain_text("1920x1080")
            expect(row_60).to_contain_text("Seed 500060")

            # Check 2 rows via inline checkboxes -> batch toolbar + batch selection drawer open
            page.locator("#table-body tr").nth(0).locator('input[type="checkbox"]').check()
            page.locator("#table-body tr").nth(1).locator('input[type="checkbox"]').check()
            expect(page.locator("#batch-toolbar")).to_be_visible()
            expect(page.locator("#batch-selection")).to_be_visible()
            expect(page.locator("#batch-count")).to_contain_text("2")
            indeterminate = page.evaluate("document.getElementById('table-select-all').indeterminate")
            assert indeterminate is True

            # Click a row filename -> clears inline batch and opens Quick Inspect on that file
            page.locator("#table-body tr").filter(has_text="take_001.png").locator(".table-asset-btn").click()
            expect(page.locator("#selection")).to_be_visible()
            expect(page.locator("#batch-toolbar")).to_be_hidden()
            expect(page.locator("#item-name")).to_have_text("take_001.png")

            # Row quick-action Stage button jumps to Stage layout with that file
            page.locator("#table-body tr").filter(has_text="take_060.png").get_by_role("button", name="Stage").click()
            expect(page.locator("#stage-workspace")).to_be_visible()
            expect(page.locator("#item-name")).to_have_text("take_060.png")

            # Reload persists saved layout ("stage")
            page.reload()
            expect(page.locator("#stage-workspace")).to_be_visible()
            expect(page.locator("#stage-filmstrip-items .strip-card")).to_have_count(48)

            # Keyboard shortcuts 3 -> Table, 1 -> Catalog
            page.keyboard.press("3")
            expect(page.locator("#table-view")).to_be_visible()
            page.keyboard.press("1")
            expect(page.locator("#grid")).to_be_visible()

            # 7. Framed Gradio-iframe mode locks iframe height to parent viewport instead of stretching
            framed = browser.new_page(viewport={"width": 1440, "height": 960})
            framed.set_default_timeout(7000)
            framed.route("http://test.local/**", route)
            framed.goto("http://test.local/framed-host")
            frame_loc = framed.frame_locator("#media-frame")
            expect(frame_loc.locator("#grid .card")).to_have_count(48)
            frame_h = framed.evaluate("document.getElementById('media-frame').getBoundingClientRect().height")
            assert 660 <= frame_h <= 960, f"Framed media iframe stretched instead of viewport-locking: {frame_h}px"
            framed.close()

            # 8. Mobile (390x844) zero horizontal overflow across all 3 layouts
            page.set_viewport_size({"width": 390, "height": 844})
            for layout_name in ("catalog", "stage", "table"):
                page.locator(f'#layout-switch button[data-layout="{layout_name}"]').click()
                page.wait_for_timeout(120)
                overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
                assert overflow <= 1, f"Horizontal overflow on mobile in {layout_name} layout: {overflow}px"

        browser.close()


if __name__ == "__main__":
    run()
