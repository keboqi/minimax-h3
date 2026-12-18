"""Play a generated ZIP at a Pages-style project path using only a static HTTP server."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
from zipfile import ZipFile

from PIL import Image
from playwright.sync_api import sync_playwright

from h3_ui.soundstage import static_site
from h3_app.virtual_hosts.store import VirtualHostStore
from h3_ui.soundstage.effects_export import DEPTH_FOLDER, MASK_FOLDER, NORMAL_FOLDER


def check_download(browser, root):
    from tests.test_soundstage_page_video import SoundstagePageVideoTests

    project = SoundstagePageVideoTests()
    project.setUp()
    page = browser.new_page()
    page.set_default_timeout(8000)
    try:
        project.draw()
        page.add_init_script("window.showSaveFilePicker = undefined")

        def serve(route):
            req = route.request
            url = urlsplit(req.url)
            if url.path == "/soundstage/api/audio":
                route.fulfill(path=root / "mix.mp3", content_type="audio/mpeg")
                return
            res = project.client.request(req.method, url.path + "?" + url.query, content=req.post_data_buffer,
                                         headers={"content-type": req.headers.get("content-type", "application/json")})
            route.fulfill(status=res.status_code, content_type=res.headers.get("content-type"), body=res.content)

        page.route("**/*", serve)
        page.goto("https://studio.invalid/soundstage/")
        page.locator("#step-timeline").click()
        page.locator(".stage-more-menu summary").click()
        with page.expect_download() as download:
            page.locator("#export-site").click()
        with ZipFile(download.value.path()) as archive:
            assert "index.html" in archive.namelist()
        print("Stage menu download passed")
    finally:
        page.close()
        project.doCleanups()


class StaticFiles(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def fixture(root):
    folder = root / "stills"
    (folder / "videos").mkdir(parents=True)
    Image.new("RGB", (320, 180), "#98421a").save(folder / "still.png")
    for subdir in (MASK_FOLDER, DEPTH_FOLDER, NORMAL_FOLDER):
        (folder / subdir).mkdir(exist_ok=True)
        Image.new("RGB", (320, 180), "#8080ff").save(folder / subdir / "map.png")
    hosts = VirtualHostStore(root / "hosts")
    with ZipFile(hosts.custom_dir / "custom-test.bcpuppet", "w") as puppet:
        puppet.writestr("model.json", json.dumps({
            "format": "baocut-puppet", "version": 1, "canvas": [320, 180],
            "layers": [{"name": "body", "texture": "body.png", "x": 0, "y": 0, "w": 320, "h": 180}],
        }))
        puppet.write(folder / "still.png", "body.png")
    audio = root / "mix.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=6", audio], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:duration=2",
                    "-c:v", "libx264", folder / "videos" / "clip.mp4"], check=True)
    slot = {"enabled": True, "state": "ready", "media_file": "clip.mp4", "origin": "project",
            "window": {"start": 0, "end": 2}, "rect": {"x": 50, "y": 10, "w": 45, "h": 70}}
    still = {"index": 0, "start": 0, "end": 2, "effects": ["push_in"], "url": "/still?file=still.png"}
    shots = [still, {**still, "index": 1, "start": 2, "end": 4, "video": slot},
             {"index": 2, "start": 4, "end": 6, "effects": [], "mode": "motion", "video": slot,
              "hyperframe": {"template_id": "split_chart_video"}}]
    video = {"stills": {"shots": shots, "orientation": "landscape"}, "effects_enabled": True,
             "effects_override_reduced_motion": False}
    for split in (False, True):
        name = "parts" if split else "regular"
        dialogue = {"subtitles": True, "subtitle_style": "classic",
                    "lines": [{"speaker": "Mia", "start": 0, "end": 2, "text": "Good morning"}]}
        if split:
            dialogue.update(subtitle_style="cinema", speakers=[
                {"name": "Mia", "slot": 0, "avatar": {"avatar_id": "custom-test", "enabled": True}},
            ])
            still.update(depth_file="map.png", depth_meta={}, normal_file="map.png",
                         regions=[{"mask": "map.png", "id": "object"}])
        with patch.object(static_site, "PART_SIZE", 16384 if split else static_site.PART_SIZE), \
                patch.object(VirtualHostStore, "for_runtime", return_value=hosts):
            static_site.build_site(root / "site.zip", title="Local show", audio=audio, video=video,
                                   timeline={
                                       "duration": 6.0,
                                       "speakers": [{"name": "Mia", "tone": 0, "pan": -0.3}],
                                       "sounds": [{"name": "rain", "loop": True, "start": 0, "end": 6}],
                                       "music": {"start": 0, "end": 6},
                                   }, dialogue=dialogue,
                                   folder=folder, runtime=SimpleNamespace(output_dir=root, outputs_dir=root))
        with ZipFile(root / "site.zip") as archive:
            if split:
                shot = json.loads(archive.read("scene.json"))["shots"][0]
                for path in (shot["depth_url"], shot["normal_url"], shot["regions"][0]["url"]):
                    assert path in archive.namelist()
                assert "avatars/host-0/model.json" in archive.namelist()
            archive.extractall(root / "public" / name)


def main():
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        root = Path(temp)
        fixture(root)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(StaticFiles, directory=root / "public"))
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome")
        try:
            check_download(browser, root)
            for name in ("regular", "parts"):
                base = f"http://127.0.0.1:{server.server_port}/{name}/"
                page = browser.new_page()
                errors = []
                early_clips = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.on("response", lambda res: errors.append(res.url) if res.status >= 400 else None)

                def local_only(route):
                    if ".mp4" in route.request.url and not playable:
                        early_clips.append(route.request.url)
                    if route.request.url.startswith((base, "blob:", "data:")):
                        route.continue_()
                    else:
                        errors.append(route.request.url)
                        route.abort()

                playable = False
                page.route("**/*", local_only)
                page.goto(base)
                try:
                    page.wait_for_function("!document.querySelector('#toggle').disabled", timeout=6000)
                    playable = True
                    assert not early_clips, early_clips
                    # Play via center toggle, pause via header play button
                    page.locator("#toggle").click()
                    page.wait_for_function("document.querySelector('audio').currentTime > 0.15")
                    page.locator("#play").click()
                    assert page.locator("audio").evaluate("a => a.paused")
                    assert page.locator("#still-back").evaluate("el => el.naturalWidth === 320 && el.width > 200")
                    assert page.locator("#dialogue").evaluate("""c => c.getContext('2d')
                        .getImageData(0,0,c.width,c.height).data.some(v => v)""")
                    # Subtitle controls: toggle off/on, style switch, size A+/A-
                    page.locator("#subtitles-on").click()
                    assert page.locator("#dialogue").is_hidden()
                    page.locator("#subtitles-on").click()
                    assert page.locator("#dialogue").is_visible()
                    page.locator("#subtitle-style").select_option("kinetic")
                    assert page.locator("#dialogue-avatar-control").is_visible()
                    page.locator("#subtitle-size button[data-step='1']").click()
                    assert page.locator("#subtitle-size-value").text_content() == "115%"
                    # Playback speed & interactive 3D controls
                    page.locator("#player-rate").click()
                    assert page.locator("#player-rate").text_content() == "1.25×"
                    assert page.locator("#stage-focus").get_attribute("aria-pressed") == "false"
                    page.locator("#stage-focus").click()
                    assert page.locator("#stage-focus").get_attribute("aria-pressed") == "true"
                    page.locator("#stage-focus").click()
                    assert page.locator("#stage-focus").get_attribute("aria-pressed") == "false"
                    page.locator("#stage-3d-light").click()
                    assert page.locator("#stage-light-controls").is_visible()
                    page.locator("#stage-3d-light").click()
                    assert page.locator("#stage-light-controls").is_hidden()
                    # Compact & full timeline layout switching + track toggles + zoom
                    assert page.locator("#compact-scrub").is_visible()
                    assert page.locator("#timeline-wrap").is_hidden()
                    page.locator("#stage-layout-stack").click()
                    assert page.locator("#timeline-wrap").is_visible()
                    assert page.locator("#lanes .shot-clip").count() == 3
                    assert page.locator("#lanes .video-slot-clip").count() == 2
                    assert page.locator("#lanes .effect-clip").count() == 2
                    assert page.locator("#lanes .clip[data-line]").count() == 1
                    assert page.locator("#lanes .clip[data-sound]").count() == 1
                    assert page.locator("#lanes .clip[data-music]").count() == 1
                    page.locator(".timeline-zoom button", has_text="2×").click()
                    assert page.locator("#timeline").evaluate("el => el.style.minWidth === '200%'")
                    page.locator(".timeline-track-toggles button[data-group-toggle='shots']").click()
                    assert page.locator("#lanes .shot-lane").is_hidden()
                    page.locator(".timeline-track-toggles button[data-group-toggle='shots']").click()
                    assert page.locator("#lanes .shot-lane").is_visible()
                    page.locator("#stage-layout-split").click()
                    assert page.locator("#player").get_attribute("data-stage-layout") == "split"
                    page.locator("#stage-layout-theater").click()
                    assert page.locator("#compact-scrub").is_visible()
                    # Fullscreen mode + auto-hide controls after idle + wake on mouse move
                    if page.locator("#player-fullscreen").is_visible():
                        page.locator("#player-fullscreen").click()
                        page.wait_for_function("document.fullscreenElement === document.querySelector('#player')", timeout=3000)
                        assert page.locator("#player-head #compact-scrub").count() == 1
                        # Move pointer away from chrome so idle timer triggers
                        page.mouse.move(10, 200)
                        page.wait_for_function("document.querySelector('#player').classList.contains('is-fs-idle')", timeout=4500)
                        page.mouse.move(120, 220)
                        page.wait_for_function("!document.querySelector('#player').classList.contains('is-fs-idle')", timeout=2000)
                        page.locator("#player-fullscreen").click()
                        page.wait_for_function("document.fullscreenElement === null", timeout=3000)
                        assert page.locator("#player-deck > #compact-scrub").count() == 1
                    # Video slot & HyperFrame playback via seek
                    page.locator("audio").evaluate("a => a.currentTime = 2.5")
                    page.wait_for_function("document.querySelector('#still-video').currentTime > 0.4", timeout=5000)
                    page.locator("audio").evaluate("a => a.currentTime = 4.5")
                    page.wait_for_function("""document.querySelector('iframe').contentDocument
                        ?.querySelector('video')?.currentTime > 0.4""", timeout=5000)
                    page.wait_for_function("""document.querySelector('iframe').contentWindow
                        .__timelines && Object.values(document.querySelector('iframe').contentWindow.__timelines)[0].time() > 0.4""")
                    page.set_viewport_size({"width": 390, "height": 844})
                    assert page.locator("#stage").evaluate("el => el.clientWidth > 300 && el.clientWidth <= 390")
                    assert not errors, errors
                    print(f"{name} passed")
                except Exception:
                    print(errors, page.locator("#status").text_content())
                    print(page.evaluate("""() => [...document.querySelectorAll('audio, video')].map(
                      m => [m.src,m.currentTime,m.duration,m.readyState,m.error?.message,m.seekable.length])"""))
                    raise
                finally:
                    page.close()
        finally:
            browser.close()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
