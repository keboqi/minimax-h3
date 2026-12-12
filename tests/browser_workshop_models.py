"""Browser smoke test for the Models tab with an isolated, offline volume."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import gradio as gr
from playwright.sync_api import expect, sync_playwright

from h3_workshop import ModelManager, _build_models


def main():
    with TemporaryDirectory() as folder, patch("h3_workshop.sync_models", side_effect=RuntimeError("offline")):
        manager = ModelManager(Path(folder), Mock())
        path = manager._path("turbo_lora")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        with gr.Blocks() as demo:
            with gr.Tab("Home"):
                gr.Markdown("Home")
            with gr.Tab("Models") as tab:
                _build_models(tab, manager)
        _, url, _ = demo.queue().launch(prevent_thread_lock=True, quiet=True)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
                page = browser.new_page()
                page.on("pageerror", lambda error: print("Page error", error))
                requests = []
                page.on("request", lambda req: requests.append(req.url) if "/queue/join" in req.url else None)
                page.goto(url)
                page.get_by_role("tab", name="Models").click()
                ui = page.locator("#workshop-models")
                expect(ui.locator("#totals")).to_contain_text("1 incomplete", timeout=15000)
                count = len(requests)
                assert count > 0
                ui.locator("#preset").select_option(label="MiniMax H3 defaults")
                ui.locator("#add").click()
                expect(ui.locator("#clear")).to_be_enabled()
                ui.locator("#clear").click()
                ui.locator("#query").fill("turbo_lora")
                ui.get_by_label("turbo_lora", exact=True).check()
                ui.locator("#family").select_option(label="Soundstage")
                expect(ui.locator("#empty")).to_be_visible()
                expect(ui.locator("#summary")).to_contain_text("1 outside filters")
                ui.locator("#reset").click()
                expect(ui.get_by_label("turbo_lora", exact=True)).to_be_checked()
                assert len(requests) == count
                ui.locator("#refresh").click()
                expect(ui.locator("#refresh")).to_be_enabled()
                expect(ui.get_by_label("turbo_lora", exact=True)).to_be_checked()
                ui.locator("#review").click()
                expect(ui.locator("#preview")).to_contain_text(path.name)
                ui.locator("#cancel").click()
                assert path.exists()
                ui.locator("#download").click()
                expect(ui.locator("#message")).to_contain_text("offline")
                ui.locator("#retry").click()
                expect(ui.locator("#only")).to_be_checked()
                ui.locator("#review").click()
                ui.locator("#remove").click()
                expect(ui.locator("#message")).to_contain_text("Removed 1")
                assert not path.exists()
                ui.locator("#clear").click()
                ui.get_by_label("moss_image_text_w4a8", exact=True).check()
                ui.locator("#download").click()
                expect(ui.locator("#message")).to_contain_text("moss_image_text_w4a8: offline")
                page.set_viewport_size({"width": 390, "height": 844})
                ui.locator("#measure").click()
                expect(ui.locator("#message")).to_contain_text("Local sizes updated")
                assert ui.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
                browser.close()
        finally:
            demo.close()


if __name__ == "__main__":
    main()
