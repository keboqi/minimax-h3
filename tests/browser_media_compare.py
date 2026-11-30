"""Browser regression for Media's overlapping image and synchronized video comparisons."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from unittest.mock import patch

import av
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from h3_app.jobs import JOBS
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.media.page import MediaPageServices, MediaPageState, install_media_page
from tests.test_media_page import FakeController, FakeIndex


def write_clip(path, size, color, seconds):
    with av.open(str(path), "w") as clip:
        stream = clip.add_stream("libx264", rate=24)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        frame = Image.new("RGB", size, color)
        for _ in range(24 * seconds):
            clip.mux(stream.encode(av.VideoFrame.from_image(frame)))
        clip.mux(stream.encode())


def run():
    with TemporaryDirectory() as directory, sync_playwright() as playwright:
        root = Path(directory)
        store = WorkspaceStore(root / "state")
        controller = FakeController(root / "library")
        assets = []
        for name, size, color, seconds in (("a", (80, 120), "red", 3), ("b", (160, 240), "blue", 4)):
            video = controller.add("Video", f"{name}.mp4")
            write_clip(video, size, color, seconds)
            image = controller.add("Image", f"{name}.png")
            Image.new("RGB", size, color).save(image)
            Image.new("RGB", (40, 60), color).save(controller.root / f"{name}.webp")
            assets.extend(((video, "Video", {}), (image, "Image", {})))
        store.index_assets(assets)

        app = FastAPI()
        install_owner_cookie(app, store)
        install_media_page(app, MediaPageState(MediaPageServices(controller, lambda: FakeIndex(controller))))
        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        page.set_default_timeout(5000)

        with TestClient(app, base_url="http://test.local") as client, patch.object(JOBS, "store", store):
            def route(request):
                url = urlsplit(request.request.url)
                response = client.get(url.path, params=url.query, headers=request.request.headers)
                request.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("http://test.local/**", route)
            page.emulate_media(color_scheme="light")
            page.add_init_script("localStorage.setItem('h3_studio_theme', 'dark')")
            page.goto("http://test.local/media/")
            expect(page.locator("html")).to_have_attribute("data-theme", "dark")

            def compare(extension):
                for name in ("a", "b"):
                    page.locator("#grid .card").filter(has_text=f"{name}.{extension}").click()
                    page.get_by_role("button", name=f"Add to compare {name.upper()}").click()
                page.get_by_role("button", name="Compare selected outputs").click()

            compare("mp4")
            range_input = page.get_by_role("slider", name="Comparison video A / B")
            expect(range_input).to_have_value("50")
            slider = page.locator(".video-slider")
            expect(page.locator("#compare-view [role=status]")).to_contain_text("Shared timeline: 3.00 seconds")
            a = slider.locator(".over video")
            b = slider.locator(":scope > video")
            frame = a.bounding_box()
            assert frame == b.bounding_box()
            assert abs(frame["width"] / frame["height"] - 2 / 3) < 0.01
            range_input.press("Home")
            expect(slider.locator(".over")).to_have_css("clip-path", "inset(0px 100% 0px 0px)")
            range_input.press("End")
            expect(slider.locator(".over")).to_have_css("clip-path", "inset(0px 0% 0px 0px)")
            range_input.fill("50")
            range_input.scroll_into_view_if_needed()
            box = range_input.bounding_box()
            x, y = box["x"], box["y"] + box["height"] / 2
            page.mouse.move(x + box["width"] * 0.5, y)
            page.mouse.down()
            page.mouse.move(x + box["width"] * 0.35, y, steps=5)
            page.mouse.up()
            split = int(range_input.input_value())
            assert 30 <= split <= 40
            expect(slider.locator(".over")).to_have_css("clip-path", f"inset(0px {100 - split}% 0px 0px)")

            # A browser can emit waiting before the first play() promise resolves.
            b.evaluate("""video => video.addEventListener('play', () => {
                video.dispatchEvent(new Event('waiting'));
            }, {once: true})""")
            page.get_by_role("button", name="Play both").click()
            page.wait_for_function("""() => {
                const videos = [...document.querySelectorAll('.video-slider video')];
                return videos.every(video => !video.paused && video.currentTime > 0.15);
            }""", timeout=3000)
            # Seeking an unbuffered frame must pause the peer until playback can resume.
            waiting = b.evaluate("""video => new Promise(resolve => {
                const peer = document.querySelector('.video-slider .over video');
                video.addEventListener('waiting', () => {
                    resolve({seeking: video.seeking, peerPaused: peer.paused});
                }, {once: true});
                video.currentTime = 1.5;
                setTimeout(() => resolve(null), 1000);
            })""")
            assert waiting == {"seeking": True, "peerPaused": True}
            page.wait_for_function("""() => {
                const videos = [...document.querySelectorAll('.video-slider video')];
                return videos.every(video => !video.paused && video.currentTime > 1.55)
                    && Math.abs(videos[0].currentTime - videos[1].currentTime) < 0.08;
            }""", timeout=3000)
            page.get_by_role("button", name="Pause both").click()

            page.get_by_role("slider", name="Comparison time").fill("1.25")
            for video in (a, b):
                expect(video).to_have_js_property("currentTime", 1.25)
            page.get_by_role("button", name="Play both").click()
            expect(page.get_by_role("button", name="Pause both")).to_be_visible()
            range_input.press("ArrowRight")
            expect(page.get_by_role("button", name="Pause both")).to_be_visible()
            page.get_by_role("button", name="Pause both").click()
            page.get_by_role("combobox", name="Comparison audio").select_option("b")
            expect(a).to_have_js_property("muted", True)
            expect(b).to_have_js_property("muted", False)

            page.get_by_role("button", name="Fullscreen", exact=True).click()
            expect(page.locator(":fullscreen .video-slider")).to_be_visible()
            expect(range_input).to_have_value(str(split + 1))
            page.get_by_role("button", name="Exit fullscreen").click()
            page.set_viewport_size({"width": 390, "height": 800})
            assert a.bounding_box() == b.bounding_box()

            page.get_by_role("button", name=re.compile(r"^Image\b")).click()
            compare("png")
            img_range = page.get_by_role("slider", name="Comparison image A / B")
            expect(img_range).to_have_value("50")
            expect(slider).to_have_count(0)
            page.get_by_role("button", name="Fullscreen", exact=True).click()
            expect(page.locator(":fullscreen .image-slider")).to_be_visible()
            img_a = page.locator(":fullscreen .image-slider .over img")
            img_b = page.locator(":fullscreen .image-slider > img")
            assert img_a.bounding_box() == img_b.bounding_box()
            img_range.press("ArrowRight")
            expect(img_range).to_have_value("51")
            page.get_by_role("button", name="Exit fullscreen").click()
            expect(page.locator(":fullscreen .image-slider")).to_have_count(0)
        browser.close()


if __name__ == "__main__":
    run()
