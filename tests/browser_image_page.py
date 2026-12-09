"""Backend-free regressions for draft saves and generated images in the Image page."""

import io
from pathlib import Path
import time

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def run():
    static = Path(__file__).resolve().parents[1] / "h3_ui/image/page"
    images = [{"path": f"{index}.png", "name": f"{index}.png", "url": f"/fixture/{index}.png"}
              for index in range(4)]
    state = dict(engine="qwen", mode="Text to image", editing=False, generate_only=False,
                 prompt="", ui={}, options={}, references=[], fields=[], changed={},
                 preset=None, batch=None, edit_size=None, separate=None, layout=None,
                 width=1024, height=1024, seed=-1, guidance="", readiness={"ready": True, "message": "Ready"},
                 can_enhance=False, writer="", results={"images": images, "settings": ""})
    boot = dict(state=state, runs={}, gpu=True, modes=[["Generate", "Text to image"], ["Edit", "Image edit"]],
                engines=[{"id": engine, "label": label} for engine, label in (
                    ("h3", "MiniMax H3"), ("qwen", "Qwen Image 2.1"), ("flux3", "FLUX 3 Image Klein"),
                    ("moss_image", "MOSS-Image"), ("fibo2", "Fibo 2.0"), ("gpt_image", "GPT Image"),
                    ("nano_banana", "Nano Banana"), ("mai_image", "MAI-Image"),
                )], sizes={}, groups=[])
    colors = ["red", "green", "blue", "yellow"]
    writes = []
    held = []
    delay_prompt = False

    def save_prompt(request):
        writes.append("prompt")
        body = request.request.post_data_json
        state["prompt"] = body["prompt"]
        if "layout" in body:
            assert body["layout"]["name"] == state["layout"]["name"]
            state["layout"]["value"] = body["layout"]["value"]
        request.fulfill(json={"state": state, "runs": {}})

    def route(request):
        path = request.request.url.split("test.local", 1)[1]
        if path == "/image/api/boot":
            request.fulfill(json=boot)
        elif path == "/image/api/prompt":
            if delay_prompt:
                held.append(request)
            else:
                save_prompt(request)
        elif path == "/image/api/settings":
            writes.append("settings")
            changes = request.request.post_data_json["changes"]
            if state["engine"] == "flux3":
                assert state["layout"]["value"] == "A box around the bird"
            if "engine" in changes:
                state["engine"] = changes["engine"]
                state["layout"] = (dict(name="flux3__layout", value="", hint="", placeholder="")
                                   if state["engine"] == "flux3" else None)
            elif "gpt_image__endpoints" in changes:
                state["gpt_endpoints"]["value"] = changes["gpt_image__endpoints"]
            elif "nano_banana__aspect_ratio" in changes:
                state["hosted_aspect_ratio"]["value"] = changes["nano_banana__aspect_ratio"]
            elif "nano_banana__match_first_aspect" in changes:
                state["match_first_aspect"]["value"] = changes["nano_banana__match_first_aspect"]
                state.update(matched_aspect_ratio="9:16", width=768, height=1376)
            elif "nano_banana__task" in changes:
                task = changes["nano_banana__task"]
                state["hosted_task"]["value"] = task
                upscaling = task == "upscale"
                state.update(prompt_optional=upscaling, aspect_disabled=upscaling,
                             size_note="Preserves each input image's aspect ratio." if upscaling else "")
                state["hosted_background"]["disabled"] = upscaling
                state["hosted_thinking"]["disabled"] = upscaling
                state["hosted_grounding"]["disabled"] = upscaling or task == "svg_layering"
            request.fulfill(json={"state": state, "runs": {}})
        elif path == "/image/api/empty":
            writes.append("empty")
            state.update(prompt="", references=[], mode="Text to image")
            request.fulfill(json={"state": state, "runs": {}})
        elif path.startswith("/fixture/"):
            index = int(Path(path).stem)
            data = io.BytesIO()
            Image.new("RGB", (40, 40), colors[index]).save(data, format="PNG")
            request.fulfill(body=data.getvalue(), content_type="image/png")
        elif path in ("/image/", "/image/app.js", "/image/app.css", "/image/common.js"):
            name = Path(path).name if not path.endswith("/") else "index.html"
            file = (static.parents[1] / "page_static" / "common.js") if name == "common.js" else (static / name)
            content_type = {".html": "text/html", ".js": "application/javascript", ".css": "text/css"}[file.suffix]
            request.fulfill(body=file.read_bytes(), content_type=content_type)
        else:
            request.abort()

    with sync_playwright() as playwright:
        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", route)
        page.goto("http://test.local/image/")
        toolbar = page.get_by_role("region", name="Image controls")
        expect(toolbar.get_by_role("button")).to_have_count(12)
        expect(page.locator("#resolution")).not_to_contain_text("undefined")
        for width in (1500, 1280, 390):
            page.set_viewport_size({"width": width, "height": 800})
            toolbar_width, content_width, centers = toolbar.evaluate("""bar => [
                bar.clientWidth, bar.scrollWidth,
                [...bar.querySelectorAll('#mode button, #models button, #steps, #readiness, #refresh, #run')]
                    .map(control => {
                        const {top, height} = control.getBoundingClientRect();
                        return top + height / 2;
                    })
            ]""")
            assert max(centers) - min(centers) <= 1, centers
            assert (content_width > toolbar_width) == (width < 1500), (width, toolbar_width, content_width)
        page.set_viewport_size({"width": 1280, "height": 800})

        def switch_with_delayed_save(label, text, layout=None):
            nonlocal delay_prompt
            delay_prompt = True
            page.locator("#prompt").fill(text)
            if layout is not None:
                page.locator("#layout-box").evaluate("node => { node.open = true; }")
                page.locator("#layout").fill(layout)
            before = writes.count("settings")
            page.get_by_role("button", name=label, exact=True).click()
            # Hold blur saves while the settings click is processed.
            page.wait_for_timeout(100)
            assert held, "Expected a pending draft save"
            assert writes.count("settings") == before, "Settings overtook the draft save"
            expect(page.locator("#prompt")).to_have_value(text)
            if layout is not None:
                expect(page.locator("#layout")).to_have_value(layout)
            deadline = time.monotonic() + 5
            while writes.count("settings") == before and time.monotonic() < deadline:
                if held:
                    save_prompt(held.pop(0))
                page.wait_for_timeout(10)
            assert writes.count("settings") == before + 1
            delay_prompt = False
            expect(page.locator("#prompt")).to_have_value(text)
            assert state["prompt"] == text

        switch_with_delayed_save("FLUX 3 Image Klein", "A new prompt")
        switch_with_delayed_save("Qwen Image 2.1", "An edited prompt", "A box around the bird")
        page.reload()
        expect(page.locator("#prompt")).to_have_value("An edited prompt")
        for index in (0, 1, 2, 3, 0, 3, 1):
            page.get_by_role("button", name=f"Image {index + 1}", exact=True).click()
            picture = page.locator("#result-image")
            expect(picture).to_have_attribute("src", images[index]["url"])
            page.wait_for_function("() => { const img = document.getElementById('result-image'); return img.complete && img.naturalWidth > 0; }")
            pixel = picture.evaluate("""img => {
                const canvas = document.createElement('canvas');
                const context = canvas.getContext('2d');
                context.drawImage(img, 0, 0);
                return Array.from(context.getImageData(0, 0, 1, 1).data).slice(0, 3);
            }""")
            assert pixel == list(Image.new("RGB", (1, 1), colors[index]).getpixel((0, 0))), pixel
            expect(page.locator("#result-link")).to_have_attribute("href", images[index]["url"])
        page.locator("#prompt").fill("A draft to discard")
        page.get_by_role("button", name="Empty", exact=True).click()
        expect(page.locator("#prompt")).to_have_value("")
        assert writes[-1] == "empty", writes
        page.reload()
        expect(page.locator("#prompt")).to_have_value("")
        expect(page.locator("#result-image")).to_be_visible()
        boot["gpu"] = False
        boot["engines"] = [{"id": "gpt_image", "label": "GPT Image", "description": "API images", "api": True}]
        state.update(engine="gpt_image", prompt="A bird without a GPU", primary_available=True, failback_available=True,
                     gpt_models={"name": "gpt_image__models", "value": ["gpt-image-2.5-flare"],
                                 "choices": [["gpt-image-2.5-flare", "gpt-image-2.5-flare"]]},
                     gpt_price_hint="~$0.00444/image · OpenAI output estimate.",
                     gpt_endpoints={"name": "gpt_image__endpoints", "value": ["primary"],
                                    "choices": [["Primary", "primary"], ["Failback", "failback"]]})
        page.reload()
        expect(page.locator("#prompt")).to_have_value("A bird without a GPU")
        expect(page.locator("#run")).to_be_enabled()
        expect(page.locator("#workshop-note")).to_be_visible()
        expect(page.locator("#gpt-price-hint")).to_contain_text("$0.00444/image")
        endpoints = page.get_by_role("group", name="GPT Image endpoints")
        primary = endpoints.get_by_role("button", name="Primary")
        failback = endpoints.get_by_role("button", name="Failback")
        expect(primary).to_have_attribute("aria-pressed", "true")
        failback.click()
        expect(failback).to_have_attribute("aria-pressed", "true")
        primary.click()
        expect(primary).to_have_attribute("aria-pressed", "false")
        expect(failback).to_have_attribute("aria-pressed", "true")
        boot["engines"] = [{"id": "nano_banana", "label": "Nano Banana", "api": True}]
        state.update(
            engine="nano_banana", width=1024, height=1024, requests_per_minute=10, gpt_endpoints=None, gpt_models=None,
            hosted_model={"name": "nano_banana__model_choice", "value": "gemini-3.1-flash-lite-image",
                          "choices": [["gemini-3.1-flash-lite-image", "gemini-3.1-flash-lite-image"]]},
            hosted_resolution={"name": "nano_banana__resolution", "value": "1K",
                               "choices": [["1K · ~$0.0336/image", "1K"]]},
            hosted_aspect_ratio={"name": "nano_banana__aspect_ratio", "value": "1:1",
                                 "choices": [["1:1", "1:1"], ["9:16", "9:16"]]},
        )
        page.reload()
        expect(page.get_by_role("button", name="1K · ~$0.0336/image")).to_be_visible()
        expect(page.get_by_role("group", name="Size", exact=True).get_by_role("button")).to_have_count(1)
        portrait = page.get_by_role("group", name="Aspect ratio").get_by_role("button", name="9:16")
        portrait.click()
        expect(portrait).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#open-size")).to_be_hidden()
        expect(page.locator("#run")).to_be_enabled()
        expect(page.get_by_role("checkbox", name="Match first image")).to_be_hidden()
        state.update(editing=True, mode="Image edit", match_first_aspect={
            "name": "nano_banana__match_first_aspect", "value": False,
        })
        page.reload()
        page.get_by_role("checkbox", name="Match first image").check()
        expect(page.locator("#resolution")).to_contain_text("768 × 1376")
        expect(page.locator("#resolution")).to_contain_text("9:16 from first image")
        expect(portrait).to_be_disabled()
        state.update(
            prompt="", editing=True, mode="Image edit",
            references=[
                {"path": "base.png", "url": "/fixture/0.png", "detail": "base.png", "tag": None},
                {"path": "mask.png", "url": "/fixture/1.png", "detail": "mask.png", "tag": None},
            ],
            hosted_model={"name": "nano_banana__model_choice", "value": "gemini-nano-banana-3",
                          "choices": [["gemini-nano-banana-3", "gemini-nano-banana-3"]]},
            hosted_resolution={"name": "nano_banana__resolution", "value": "4K",
                               "choices": [["2K · ~$0.0504/image", "2K"], ["4K · ~$0.113/image", "4K"], ["8K · ~$0.3402/image", "8K"]]},
            hosted_task={"name": "nano_banana__task", "value": "standard",
                         "choices": [["Standard", "standard"], ["Direct upscale", "upscale"], ["Layered SVG", "svg_layering"], ["Hard mask edit", "hard_mask"]]},
            hosted_background={"name": "nano_banana__background", "value": "auto", "disabled": False,
                               "choices": [["Auto", "auto"], ["Transparent", "transparent"], ["Opaque", "opaque"]]},
            hosted_thinking={"name": "nano_banana__thinking_level", "value": "medium", "disabled": False,
                             "choices": [["Minimal", "minimal"], ["Medium", "medium"], ["High", "high"]]},
            hosted_grounding={"name": "nano_banana__grounding", "value": "off", "disabled": False,
                              "choices": [["Off", "off"], ["Web search", "web"], ["Web + Image", "web_image"]]},
            match_first_aspect=None, matched_aspect_ratio=None,
            results={"images": [
                {"path": "preview.png", "name": "preview.png", "url": "/fixture/0.png", "svg": False},
                {"path": "layered.svg", "name": "layered.svg", "url": "/fixture/1.png", "svg": True},
            ], "settings": ""},
        )
        page.reload()
        page.get_by_role("group", name="Nano Banana 3 task").get_by_role("button", name="Direct upscale").click()
        expect(page.locator("#run")).to_be_enabled()
        expect(page.locator("#run-label")).to_have_text("Upscale images")
        expect(page.locator("#resolution")).to_contain_text("Target 4K")
        expect(page.get_by_role("group", name="Background").get_by_role("button", name="Transparent")).to_be_disabled()
        page.get_by_role("group", name="Nano Banana 3 task").get_by_role("button", name="Hard mask edit").click()
        expect(page.locator("#reference-list")).to_contain_text("base image")
        expect(page.locator("#reference-list")).to_contain_text("mask (white = edit)")
        page.get_by_role("button", name="SVG 2", exact=True).click()
        expect(page.locator("#use-result")).to_be_hidden()
        assert not errors, errors
        browser.close()
    print("Image page: toolbar layout, delayed draft saves, model switching, preview pixels and Empty passed.")


if __name__ == "__main__":
    run()
