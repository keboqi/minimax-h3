"""Offline MP4 smoke test. Run with Playwright, Chrome and ffprobe installed."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
import wave

from playwright.sync_api import sync_playwright


PAGE = Path(__file__).resolve().parents[1] / "h3_ui" / "soundstage" / "page"


def serve(route):
    name = urlsplit(route.request.url).path.lstrip("/")
    if not name:
        route.fulfill(content_type="text/html", body='<!doctype html><link rel="stylesheet" href="app.css"><body>')
    elif name == "mix.wav":
        buf = BytesIO()
        with wave.open(buf, "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", ""))
            audio.writeframes(b"\0\0" * 88201)
        route.fulfill(content_type="audio/wav", body=buf.getvalue())
    elif Path(name).name == name and name.endswith((".js", ".css")):
        route.fulfill(path=PAGE / name, content_type="text/css" if name.endswith(".css") else "application/javascript")
    else:
        route.abort()


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(device_scale_factor=2)
        page.route("**/*", serve)
        page.goto("https://soundstage.invalid/")
        with page.expect_download(timeout=180000) as download:
            elapsed = page.evaluate("""async () => {
              const {renderMP4} = await import("./browser_export.js");
              const NativeFrame = window.VideoFrame;
              let gpuFrames = 0, holds = 0;
              window.VideoFrame = class extends NativeFrame {
                constructor(source, init) {
                  if (source instanceof NativeFrame) holds++;
                  else if (source.getContext("webgpu")) gpuFrames++;
                  else throw Error("Export used a non-WebGPU frame source");
                  super(source, init);
                }
              };
              const image = document.createElement("canvas");
              image.width = 90;
              image.height = 160;
              function still(color) {
                const ctx = image.getContext("2d");
                ctx.fillStyle = color;
                ctx.fillRect(0, 0, 90, 160);
                return image.toDataURL();
              }
              const shots = [
                {index: 0, start: 0, end: 1, effects: ["push_in"], url: still("red")},
                {index: 1, start: 1, end: 2, fade: 0.5, effects: [], url: still("blue")},
              ];
              const options = {enabled: true, audioUrl: "/mix.wav",
                video: {stills: {orientation: "portrait", shots}, subtitles: true, subtitle_size: 100, subtitle_style: "classic"},
                result: {lines: [{speaker: "A", text: "Caption", start: 0, end: 0.5}]}};
              const cancel = new AbortController();
              try {
                await renderMP4({...options, signal: cancel.signal, onProgress: () => cancel.abort()});
                throw Error("Expected cancellation");
              } catch (error) {
                if (error.name !== "AbortError") throw error;
              }
              gpuFrames = holds = 0;
              const dialogue = {...options.video, subtitle_style: "vn",
                stills: {orientation: "portrait", shots: [{...shots[0], effects: [], end: 2}]}};
              await renderMP4({...options, video: dialogue, signal: new AbortController().signal});
              if (gpuFrames !== 2 || !holds) throw Error("Expected held dialogue and a clean frame after the caption");
              gpuFrames = holds = 0;
              const start = performance.now();
              const reports = [];
              const blob = await renderMP4({...options, signal: new AbortController().signal,
                onProgress: (percent, seconds) => reports.push([percent, seconds])});
              if (reports[0][1] !== 1 / 24 || reports.at(-1)[0] !== 100 ||
                  Math.abs(reports.at(-1)[1] - 2) > 0.001) throw Error("Incorrect rendered duration");
              if (gpuFrames < 36 || !holds) throw Error("Missing WebGPU frames or cached holds");
              if (document.querySelector(".video-stage")) throw Error("Leaked stage");
              const link = document.createElement("a");
              link.download = "test.mp4";
              link.href = URL.createObjectURL(blob);
              link.click();
              return performance.now() - start;
            }""")
        path = download.value.path()
        streams = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        ))["streams"]
        video, audio = streams
        assert (video["codec_name"], video["width"], video["height"]) == ("h264", 720, 1280)
        assert audio["codec_name"] == "aac" and audio["channels"] == 1
        assert video["r_frame_rate"] == "24/1"
        assert all(abs(float(stream["duration"]) - 2) < 0.05 for stream in streams)
        assert all(float(stream["start_time"]) == 0 for stream in streams)
        for time, expected in [("0.25", 0), ("1.75", 2)]:
            rgb = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-ss", time, "-i", path,
                                           "-frames:v", "1", "-vf", "scale=1:1", "-pix_fmt", "rgb24",
                                           "-f", "rawvideo", "-"])
            assert rgb[expected] > 200, rgb
        caption = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-ss", "0.25", "-i", path,
                                           "-frames:v", "1", "-vf", "crop=240:80:240:1150", "-pix_fmt", "gray",
                                           "-f", "rawvideo", "-"])
        assert max(caption) > 175 and min(caption) < 50, "Missing caption text or background"
        print(f"2 s WebGPU portrait export in {elapsed:.0f} ms")
        page.reload()
        page.evaluate("""async () => {
          Object.defineProperty(navigator, "gpu", {value: undefined});
          const {requireExportGPU} = await import("./effects_webgpu.js");
          for (const effects of [false, true]) {
            try {
              await requireExportGPU(effects);
              throw Error("Unexpected fallback");
            } catch (error) {
              if (!error.message.includes("WebGPU")) throw error;
            }
          }
        }""")
        browser.close()


if __name__ == "__main__":
    main()
