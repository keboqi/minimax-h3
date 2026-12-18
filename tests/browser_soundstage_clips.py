"""Benchmark attached clips in both Soundstage WebCodecs exporters with local Chrome."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from browser_soundstage_export import PAGE, serve, sync_playwright

# Run from the repository root with PYTHONPATH=.
from h3_app.soundstage.hyperframes import render_hyperframe_template


def main():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=4",
            "-vf", "drawbox=0:0:320:320:blue:t=fill,drawbox=0:0:320:320:red:t=fill:enable='gte(t,2)'",
            "-c:v", "libx264", "-preset", "veryfast", "-g", "96", "-movflags", "+faststart", path,
        ], check=True)
        clip = path.read_bytes()
    output = bytearray()

    def route(r):
        url = urlsplit(r.request.url)
        if url.path == "/clip.mp4":
            start, _, end = r.request.headers.get("range", "bytes=0-").split("=")[1].partition("-")
            lo, hi = int(start), min(int(end or len(clip)-1), len(clip)-1)
            r.fulfill(status=206, headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes {lo}-{hi}/{len(clip)}"},
                      body=clip[lo:hi+1], content_type="video/mp4")
        elif url.path == "/hf":
            html = render_hyperframe_template(
                "split_chart_video", comp_id="clip", duration=3, has_video=True, video_url="/clip.mp4",
                video={"rect": {"x": 0, "y": 0, "w": 100, "h": 100}, "window": {"trim_start": 3}},
            )
            r.fulfill(body=html, content_type="text/html")
        elif url.path == "/export_stage.html":
            r.fulfill(path=PAGE / "export_stage.html", content_type="text/html")
        elif url.path == "/avatar.js":
            r.fulfill(body="", content_type="application/javascript")
        elif url.path == "/upload":
            pos = int(parse_qs(url.query)["pos"][0])
            data = r.request.post_data_buffer
            output[pos:pos+len(data)] = data
            r.fulfill(body="ok")
        else:
            serve(r)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.route("**/*", route)
        page.goto("https://soundstage.invalid/export_stage.html")
        page.add_init_script("""if (window !== window.top) {
          document.addEventListener("seeked", () => window.top.iframeSeeks++, true);
        }""")
        for mode in ("browser", "server", "hyperframe"):
            for fast in (False, True):
                output.clear()
                elapsed, seeks = page.evaluate("""async ([mode, fast]) => {
                  const {renderMP4} = await import("./browser_export.js");
                  const url = document.createElement("canvas").toDataURL();
                  const shot = {index:0, start:0, end:3, url, effects:[], video_url:"/clip.mp4",
                    video:{enabled:true, state:"ready", rect:{w:100,h:100}, window:{trim_start:3}}};
                  window.iframeSeeks = 0;
                  if (mode === "hyperframe") Object.assign(shot, {mode:"motion", hyperframe_url:"/hf"});
                  const decoder = window.VideoDecoder;
                  if (!fast) window.VideoDecoder = undefined;
                  let seeks = 0;
                  const count = () => seeks++;
                  document.addEventListener("seeked", count, true);
                  const start = performance.now();
                  let blob;
                  if (mode === "server") {
                    const result = await window.renderWebCodecsMP4({shots:[shot], sounds:[],
                      totalFrames:48, fps:24, uploadUrl:"/upload?test=1"});
                    if (!result.supported) throw Error(result.reason);
                  } else {
                    blob = await renderMP4({enabled:true, audioUrl:"/mix.wav",
                      settings:{height:1080,fps:24,quality:"high"},
                      video:{stills:{orientation:"landscape",shots:[shot]}},
                      result:{lines:[]}, signal:new AbortController().signal});
                  }
                  const elapsed = performance.now() - start;
                  if (blob) await fetch("/upload?pos=0", {method:"POST",body:blob});
                  document.removeEventListener("seeked", count, true);
                  window.VideoDecoder = decoder;
                  return [elapsed, seeks + window.iframeSeeks];
                }""", [mode, fast])
                print(f"{mode} sequential={fast} {elapsed:.0f} ms, {seeks} seeks", flush=True)
                assert (seeks == 0 if fast else seeks > 40), seeks
                for time, channel in [("0.25", 0), ("1.75", 2)]:
                    pixel = subprocess.check_output([
                        "ffmpeg", "-v", "error", "-i", "pipe:0", "-ss", time, "-frames:v", "1",
                        "-vf", "crop=48:48:20:20,scale=1:1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
                    ], input=output)
                    assert pixel[channel] > 200, pixel
        browser.close()


if __name__ == "__main__":
    main()
