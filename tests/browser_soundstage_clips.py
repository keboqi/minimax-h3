"""Benchmark attached clips in both Soundstage WebCodecs exporters with local Chrome."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from browser_soundstage_export import PAGE, serve, sync_playwright

# Run from the repository root with PYTHONPATH=.
from h3_app.soundstage.hyperframes import render_hyperframe_template


def check_overlay_cache(page):
    page.evaluate("""async () => {
      const {createDynamicCompositor} = await import("./browser_export.js");
      const hyperframe = document.createElement("iframe");
      document.body.append(hyperframe);
      const doc = hyperframe.contentDocument;
      doc.body.innerHTML = '<div id="stage" style="background:red;width:100vw;height:100vh"><b>1</b></div>';
      const stage = doc.querySelector("#stage");
      const compositor = createDynamicCompositor(64, 64);
      async function check(expectedChange, channel) {
        const {canvas, changed} = await compositor.render({hyperframe}, {mode:"motion"});
        const pixel = canvas.getContext("2d").getImageData(48,48,1,1).data;
        if (changed !== expectedChange || pixel[channel] < 240) throw Error("Stale overlay: " + pixel);
      }
      await check(true, 0);
      stage.firstChild.textContent = "1";
      await check(false, 0);
      stage.style.background = "blue";
      await check(true, 2);
      stage.firstChild.textContent = "2";
      await check(true, 2);
      stage.innerHTML = '<div style="width:100%;height:100%;background:lime"></div>';
      await check(true, 1);
      compositor.close();
      hyperframe.remove();
    }""")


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
        check_overlay_cache(page)
        page.add_init_script("""if (window !== window.top) {
          document.addEventListener("seeked", () => window.top.iframeSeeks++, true);
        }""")
        for mode in ("browser", "server", "hyperframe", "cuts"):
            for fast in ((True,) if mode == "cuts" else (False, True)):
                output.clear()
                elapsed, seeks, profile = page.evaluate("""async ([mode, fast]) => {
                  const {renderMP4} = await import("./browser_export.js");
                  const url = document.createElement("canvas").toDataURL();
                  const shot = {index:0, start:0, end:3, url, effects:[], video_url:"/clip.mp4",
                    video:{enabled:true, state:"ready", rect:{w:100,h:100}, window:{trim_start:3}}};
                  window.iframeSeeks = 0;
                  if (mode === "hyperframe") Object.assign(shot, {mode:"motion", hyperframe_url:"/hf"});
                  const shots = [shot];
                  if (mode === "cuts") {
                    shot.end = 1;
                    shot.video.rect = {x:0,y:0,w:75,h:75};
                    shots.push({...shot, index:1, start:1, end:3, video_url:"/clip.mp4?second",
                      video:{...shot.video, window:{trim_start:0}}});
                  }
                  const decoder = window.VideoDecoder;
                  if (!fast) window.VideoDecoder = undefined;
                  let seeks = 0;
                  const count = () => seeks++;
                  document.addEventListener("seeked", count, true);
                  const start = performance.now();
                  let blob, profile;
                  if (mode === "server") {
                    const result = await window.renderWebCodecsMP4({shots:[shot], sounds:[],
                      totalFrames:48, fps:24, uploadUrl:"/upload?test=1"});
                    if (!result.supported) throw Error(result.reason);
                    profile = result.timings;
                  } else {
                    blob = await renderMP4({enabled:true, audioUrl:"/mix.wav",
                      settings:{height:1080,fps:mode === "cuts" ? 30 : 24,quality:"high"},
                      onProfile: timings => { profile = timings; },
                      video:{stills:{orientation:"landscape",shots}},
                      result:{lines:[]}, signal:new AbortController().signal});
                  }
                  const elapsed = performance.now() - start;
                  if (blob) await fetch("/upload?pos=0", {method:"POST",body:blob});
                  document.removeEventListener("seeked", count, true);
                  window.VideoDecoder = decoder;
                  return [elapsed, seeks + window.iframeSeeks, profile];
                }""", [mode, fast])
                print(f"{mode} sequential={fast} {elapsed:.0f} ms, {seeks} seeks, {profile}", flush=True)
                assert 0 < profile["total"] <= elapsed + 1
                assert abs(sum(profile.values()) - 2 * profile["total"]) < 6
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
