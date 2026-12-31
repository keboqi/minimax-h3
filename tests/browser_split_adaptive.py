"""Playwright E2E tests for resizable split columns and container-adaptive layouts across
MiniMax H3, Storyboard, and Dubbing Review Lines.

Run with: python -m tests.browser_split_adaptive
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

from tests.test_dub_page import PageTests as DubPageFixture
from tests.test_h3_page import H3PageTests
from tests.test_storyboard_page import StoryboardPageTests

ROOT = Path(__file__).resolve().parents[1]


def _chrome_kwargs() -> dict:
    chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    return {"executable_path": str(chrome)} if chrome.exists() else {}


def _grid_col_count(locator) -> int:
    return int(locator.evaluate("""(el) => {
        const cs = getComputedStyle(el);
        if (!cs.display.includes('grid')) return 1;
        return cs.gridTemplateColumns.split(' ').filter(Boolean).length;
    }"""))


def _drag_sash(page, selector: str, delta_x: int) -> None:
    box = page.locator(selector).bounding_box()
    assert box is not None, f"Missing resizer {selector}"
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + min(box["height"] / 2, 160)
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + delta_x, cy, steps=8)
    page.mouse.up()


def verify_h3(browser) -> None:
    fixture = H3PageTests()
    fixture.setUp()
    try:
        fixture.change("mode", mode="Reference media")
        fixture.upload("ref_image_1", "ref1.png")
        fixture.upload("ref_image_2", "ref2.png")
        fixture.upload("first_image", "first.png")
        fixture.upload("last_image", "last.png")
        fixture.client.post("/h3/api/prompt", json={"prompt": "Storm helm <Picture 1> <Picture 2>"})

        static = ROOT / "h3_ui" / "h3" / "page"
        common = ROOT / "h3_ui" / "page_static"

        def route(req):
            url = urlsplit(req.request.url)
            path = url.path
            if path.startswith("/h3/api/"):
                target = path + (f"?{url.query}" if url.query else "")
                res = fixture.client.request(
                    req.request.method,
                    target,
                    content=req.request.post_data_buffer,
                    headers=dict(req.request.headers),
                )
                req.fulfill(status=res.status_code, headers=dict(res.headers), body=res.content)
            elif path.startswith("/page-common/"):
                f = common / Path(path).name
                if f.exists():
                    ctype = {".js": "application/javascript", ".css": "text/css"}.get(f.suffix, "text/plain")
                    req.fulfill(body=f.read_bytes(), content_type=ctype)
                else:
                    req.abort()
            elif path.startswith("/h3/"):
                name = "index.html" if path.endswith("/") else Path(path).name
                f = (common / name) if not (static / name).exists() else (static / name)
                if f.exists():
                    ctype = {".html": "text/html", ".js": "application/javascript", ".css": "text/css"}.get(f.suffix, "text/plain")
                    req.fulfill(body=f.read_bytes(), content_type=ctype)
                else:
                    req.abort()
            else:
                req.abort()

        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.route("**/*", route)
        page.goto("http://test.local/h3/")
        expect(page.locator("#editor")).to_be_visible()
        expect(page.locator("#workarea-resizer")).to_be_visible()

        # Default Balanced tier (480px)
        expect(page.locator("#inspector-width-readout")).to_have_text("480px")
        expect(page.locator("#inspector-pin-label")).to_contain_text("Balanced")
        assert _grid_col_count(page.locator("#reference-list")) == 1
        assert page.locator(".output-adaptive-grid").evaluate("el => getComputedStyle(el).display") == "flex"

        # Click L preset -> 660px Wide tier: 2-col Reference cards & 2-col Output cockpit
        page.locator('#inspector-width-presets button[data-width-preset="wide"]').click()
        expect(page.locator("#inspector-width-readout")).to_have_text("660px")
        expect(page.locator("#inspector-pin-label")).to_contain_text("Wide")
        assert page.locator("#inspector").bounding_box()["width"] >= 650
        assert _grid_col_count(page.locator("#reference-list")) == 2
        assert _grid_col_count(page.locator(".output-adaptive-grid")) == 2

        # Drag sash right (+280px) -> shrinks right column into Compact tier (<420px)
        _drag_sash(page, "#workarea-resizer", 280)
        compact_w = page.locator("#inspector").bounding_box()["width"]
        assert 340 <= compact_w <= 410, compact_w
        expect(page.locator("#inspector-pin-label")).to_contain_text("Compact")
        assert _grid_col_count(page.locator("#reference-list")) == 1
        assert _grid_col_count(page.locator("#preset")) == 2
        assert page.locator(".output-col-format .setting").first.evaluate("el => getComputedStyle(el).flexDirection") == "column"

        # Switch to First / last frame at Compact -> 1-col frame grid; at Balanced -> 2-col
        page.locator("#mode").get_by_role("button", name="First / last frame", exact=True).click()
        expect(page.locator("#frames")).to_be_visible()
        assert _grid_col_count(page.locator("#frame-list")) == 1

        # Double-click sash resets to 480px Balanced -> 2-col frame grid
        page.locator("#workarea-resizer").dblclick()
        expect(page.locator("#inspector-width-readout")).to_have_text("480px")
        assert _grid_col_count(page.locator("#frame-list")) == 2

        # Keyboard resizing + persistence across reload
        page.locator("#workarea-resizer").focus()
        page.keyboard.press("End")
        expect(page.locator("#inspector-width-readout")).to_have_text("660px")
        page.reload()
        expect(page.locator("#inspector-width-readout")).to_have_text("660px")

        # Opening Fine-tune must keep its full height (not flex-shrink to 0) and allow .main to scroll down
        page.locator("#fine-toggle").click()
        expect(page.locator("#fine")).to_be_visible()
        fine_metrics = page.evaluate("""() => {
            const main = document.querySelector('.main');
            const fine = document.getElementById('fine');
            main.scrollTop = main.scrollHeight;
            return {
                mainClientH: main.clientHeight,
                mainScrollH: main.scrollHeight,
                mainScrollTop: main.scrollTop,
                fineClientH: fine.clientHeight,
                fineScrollH: fine.scrollHeight,
            };
        }""")
        assert fine_metrics["fineClientH"] >= 300, fine_metrics
        assert fine_metrics["fineClientH"] >= fine_metrics["fineScrollH"] - 2, fine_metrics
        assert fine_metrics["mainScrollH"] > fine_metrics["mainClientH"], fine_metrics
        assert fine_metrics["mainScrollTop"] > 0, fine_metrics
        expect(page.locator("#fine-rows .fine-row").last).to_be_in_viewport()
        page.locator("#fine-close").click()
        expect(page.locator("#fine")).to_be_hidden()

        # Mobile stack <= 920px hides resizer and presets cleanly
        page.set_viewport_size({"width": 820, "height": 900})
        expect(page.locator("#workarea-resizer")).to_be_hidden()
        expect(page.locator("#inspector-head-bar")).to_be_hidden()

        assert not errors, errors
        page.close()
        print("PASS: MiniMax H3 resizable split + Compact/Balanced/Wide container queries")
    finally:
        fixture.doCleanups()


def verify_storyboard(browser) -> None:
    fixture = StoryboardPageTests()
    fixture.setUp()
    try:
        board = fixture.create(
            "---5---\nScene 1 prompt.\n\n---\nScene 2 prompt.",
        )
        board_id = board["id"]
        scene2_id = board["scenes"][1]["id"]
        # Put scene 2 into Reference media mode so Media tab renders .split
        fixture.client.patch(
            f"/storyboard/api/boards/{board_id}/scenes/{scene2_id}",
            json={"mode": "Reference media"},
        )

        static = ROOT / "h3_ui" / "storyboard" / "page"
        common = ROOT / "h3_ui" / "page_static"

        def route(req):
            url = urlsplit(req.request.url)
            path = url.path
            if path.startswith("/storyboard/api/"):
                target = path + (f"?{url.query}" if url.query else "")
                res = fixture.client.request(
                    req.request.method,
                    target,
                    content=req.request.post_data_buffer,
                    headers=dict(req.request.headers),
                )
                req.fulfill(status=res.status_code, headers=dict(res.headers), body=res.content)
            elif path.startswith("/page-common/"):
                f = common / Path(path).name
                if f.exists():
                    ctype = {".js": "application/javascript", ".css": "text/css"}.get(f.suffix, "text/plain")
                    req.fulfill(body=f.read_bytes(), content_type=ctype)
                else:
                    req.abort()
            elif path.startswith("/storyboard/"):
                name = "index.html" if path.endswith("/") else Path(path).name
                f = (common / name) if not (static / name).exists() else (static / name)
                if f.exists():
                    ctype = {".html": "text/html", ".js": "application/javascript", ".css": "text/css"}.get(f.suffix, "text/plain")
                    req.fulfill(body=f.read_bytes(), content_type=ctype)
                else:
                    req.abort()
            else:
                req.abort()

        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.route("**/*", route)
        page.goto(f"http://test.local/storyboard/?board={board_id}&scene={scene2_id}")
        expect(page.locator("#editor")).to_be_visible()
        expect(page.locator("#inspector-resizer")).to_be_visible()
        expect(page.locator("#sb-inspector-width-readout")).to_have_text("460px")

        # Balanced: Prompt config grid is 1-col stack
        assert page.locator(".sb-prompt-config-grid").evaluate("el => getComputedStyle(el).display") == "flex"

        # Wide (L = 660px): Prompt config grid becomes 2-col, Timing grid becomes 2-col
        page.locator('#sb-inspector-width-presets button[data-width-preset="wide"]').click()
        expect(page.locator("#sb-inspector-width-readout")).to_have_text("660px")
        expect(page.locator("#sb-inspector-pin-label")).to_contain_text("Wide")
        assert _grid_col_count(page.locator(".sb-prompt-config-grid")) == 2

        page.locator("#inspector-tab-timing").click()
        assert _grid_col_count(page.locator(".sb-timing-grid")) == 2

        # Compact (S = 360px): Timing grid stacks to 1-col and inner .split collapses to 1-col!
        page.locator('#sb-inspector-width-presets button[data-width-preset="compact"]').click()
        expect(page.locator("#sb-inspector-width-readout")).to_have_text("360px")
        expect(page.locator("#sb-inspector-pin-label")).to_contain_text("Compact")
        assert page.locator(".sb-timing-grid").evaluate("el => getComputedStyle(el).display") == "flex"
        assert _grid_col_count(page.locator("#inspector .split").first) == 1

        # Media tab at Compact: .split collapses to 1-col; at Balanced (dblclick reset): .split is 2-col
        page.locator("#inspector-tab-media").click()
        assert _grid_col_count(page.locator("#inspector .split").first) == 1
        page.locator("#inspector-resizer").dblclick()
        expect(page.locator("#sb-inspector-width-readout")).to_have_text("460px")
        assert _grid_col_count(page.locator("#inspector .split").first) == 2

        # Drag sash left (-160px) -> widens past 560px into Wide tier and persists
        _drag_sash(page, "#inspector-resizer", -160)
        wide_w = page.locator("#inspector").bounding_box()["width"]
        assert wide_w >= 600, wide_w
        expect(page.locator("#sb-inspector-pin-label")).to_contain_text("Wide")

        page.reload()
        expect(page.locator("#sb-inspector-pin-label")).to_contain_text("Wide")

        assert not errors, errors
        page.close()
        print("PASS: Storyboard upgraded resizer + Compact/Balanced/Wide adaptive tabs")
    finally:
        fixture.doCleanups()


def verify_dubbing_review(browser) -> None:
    fixture = DubPageFixture()
    fixture.gpu = True
    fixture.setUp()
    try:
        session = fixture.session([
            {"start": 0.2, "end": 1.8, "speaker": "Ren", "source": "電車が来る前に、これだけは渡したくて。", "translation": "Before the train arrives, I wanted to give you this."},
            {"start": 2.0, "end": 3.5, "speaker": "Hana", "source": "そんな急に言われても、まだ心の準備ができてないよ。", "translation": "You can't just spring that on me, I'm not emotionally ready yet!"},
            {"start": 3.8, "end": 5.0, "speaker": "Ren", "source": "返事は今じゃなくていいから。", "translation": "You don't have to answer right now."},
        ], target_language="English")

        def serve(route):
            request = route.request
            url = urlsplit(request.url)
            path = url.path + ("?" + url.query if url.query else "")
            content_type = request.headers.get("content-type") or "application/json"
            response = fixture.client.request(
                request.method,
                path,
                content=request.post_data_buffer,
                headers={"content-type": content_type},
            )
            route.fulfill(
                status=response.status_code,
                content_type=response.headers.get("content-type"),
                body=response.content,
            )

        page = browser.new_page(viewport={"width": 1320, "height": 940})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.route("http://dubbing.test/**", serve)
        state = {"screen": "review", "sessionId": session.id}
        page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
        page.goto("http://dubbing.test/dubbing/")

        expect(page.locator("#review-workarea")).to_be_visible()
        expect(page.locator("#review-resizer")).to_be_visible()
        expect(page.locator("#review-width-readout")).to_have_text("460px")
        expect(page.locator("#review-tier-label")).to_contain_text("Balanced")

        # Balanced (460px, left ~790px >= 740px):
        # Left board is full 7-col (Time cell visible); Right inspector has 3-col time grid & stacked text pair
        assert page.locator(".line-row[data-line-row='0'] > :nth-child(3)").is_visible()
        assert not page.locator(".line-row[data-line-row='0'] .board-inline-time").is_visible()
        assert _grid_col_count(page.locator(".review-time-grid")) == 3
        assert page.locator(".review-text-pair").evaluate("el => getComputedStyle(el).display") == "flex"

        # Click L preset -> 640px Wide right inspector (~610px left board -> Medium 5-col!)
        page.locator('#review-width-presets button[data-width-preset="wide"]').click()
        expect(page.locator("#review-width-readout")).to_have_text("640px")
        expect(page.locator("#review-tier-label")).to_contain_text("Wide")
        # Dual-side adaptation check:
        # 1. Right inspector: side-by-side Original <-> Translation + 2-col audio players
        assert _grid_col_count(page.locator(".review-text-pair")) == 2
        assert _grid_col_count(page.locator(".review-inspector .players")) == 2
        # 2. Left board: auto-compacted from 7-col to 5-col (standalone Time hidden, inline time visible!)
        assert not page.locator(".line-row[data-line-row='0'] > :nth-child(3)").is_visible()
        assert page.locator(".line-row[data-line-row='0'] .board-inline-time").is_visible()

        # Speech Tags tab at Wide -> 2-col markup + tag palette
        page.locator('.inspector-tab[data-tab="enhance"]').click()
        assert _grid_col_count(page.locator(".review-enhance-grid")) == 2
        page.locator('.inspector-tab[data-tab="edit"]').click()

        # Switching focused line preserves dragged/preset width (640px)!
        page.locator('.line-row[data-line-row="1"] .line-text').click()
        expect(page.locator(".review-inspector .card-head h2")).to_have_text("Line 2")
        expect(page.locator("#review-width-readout")).to_have_text("640px")
        assert _grid_col_count(page.locator(".review-text-pair")) == 2

        # Click S preset -> 360px Compact right inspector (~890px wide left board!)
        page.locator('#review-width-presets button[data-width-preset="compact"]').click()
        expect(page.locator("#review-width-readout")).to_have_text("360px")
        expect(page.locator("#review-tier-label")).to_contain_text("Compact")
        assert _grid_col_count(page.locator(".review-time-grid")) == 2
        assert _grid_col_count(page.locator(".inspector-audition")) == 2
        assert page.locator(".line-row[data-line-row='1'] > :nth-child(3)").is_visible()

        # Drag sash left (-220px) -> widens smoothly & double-click resets to 460px
        _drag_sash(page, "#review-resizer", -220)
        dragged_w = page.locator(".review-inspector").bounding_box()["width"]
        assert dragged_w >= 560, dragged_w
        page.reload()
        expect(page.locator("#review-tier-label")).to_contain_text("Wide")
        page.locator("#review-resizer").dblclick()
        expect(page.locator("#review-width-readout")).to_have_text("460px")

        # Mobile stack <= 920px hides resizer and presets
        page.set_viewport_size({"width": 840, "height": 900})
        expect(page.locator("#review-resizer")).to_be_hidden()
        expect(page.locator("#review-width-bar")).to_be_hidden()

        assert not errors, errors
        page.close()
        print("PASS: Dubbing Review Lines resizable split + dual-side container queries")
    finally:
        fixture.doCleanups()


def run() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**_chrome_kwargs())
        try:
            verify_h3(browser)
            verify_storyboard(browser)
            verify_dubbing_review(browser)
        finally:
            browser.close()
    print("ALL SPLIT-ADAPTIVE BROWSER CHECKS PASSED")


if __name__ == "__main__":
    run()
