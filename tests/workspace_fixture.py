"""Local backend-free server used only by browser_workspace.py."""

import uvicorn
from starlette.routing import Mount
import sys
import time
import inspect
import subprocess
from PIL import Image
import gradio as gr
from h3_ui import application as app
from h3_app.remake import runner as remake_runner
from h3_app.jobs import CURRENT_JOB, JOBS, record_failure
from threading import Event

RELEASE_A = Event()


def fake_generation(batch_count, *args):
    from h3_app.contracts import GENERATION_FIELDS

    values = dict(zip(GENERATION_FIELDS, args, strict=True))
    job = CURRENT_JOB.get()
    job.variant_seeds[0] = 314159 if int(values["seed"]) < 0 else int(values["seed"])
    job.state = "running"
    job.stage = "Mock generation: " + values["prompt"]
    yield (*(gr.skip() for _ in range(7)), job.stage)
    if values["prompt"] == "Request A":
        while not RELEASE_A.wait(0.05):
            job.check()
    for _ in range(40):
        job.check()
        time.sleep(0.1)
    if "fail" in values["prompt"]:
        record_failure(RuntimeError("Fixture variant failed"))
    yield (*(gr.skip() for _ in range(7)), "Mock generation finished")


def fake_remake_take(values, remake, progress):
    """A window's take: its trimmed source, saved where the graph would save it."""
    from h3_app.generation.results import GenerationUpdate

    target = app.OUTPUT_DIR / f"{remake.output_prefix or 'h3/remake_fixture'}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((app._runtime_config().input_dir / remake.source_video).read_bytes())
    yield GenerationUpdate(str(target), "Fixture remake completed")


def fake_qwen_take(request, progress):
    """A quick edit: the picture, in the real output location."""
    from h3_app.generation.results import GenerationUpdate

    target = app.OUTPUT_DIR / "qwen_image21" / f"quick_edit_{time.time_ns()}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 704), "orange").save(target)
    yield GenerationUpdate([str(target)], "Qwen Image 2.1 image 1/1 completed")


app._remake_take = fake_remake_take
app._qwen_take = fake_qwen_take
remake_runner.enhance_remake_prompt = lambda *args, **kwargs: ("summary:\nFixture window.", "Enhanced.")
app.backend_status = lambda: "Connected browser test fixture"
app.H3.generate_for_ui = fake_generation


def fake_engine(original, family):
    signature = inspect.signature(original)
    names = [
        name for name in signature.parameters if name not in {"request", "progress"}
    ]

    def run(*args, **kwargs):
        job = CURRENT_JOB.get()
        values = dict(zip(names, args))
        job.variant_seeds[0] = int(values.get("seed", 123))
        job.state = "running"
        job.stage = f"Fixture {family} generation"
        yield gr.skip(), job.stage
        time.sleep(0.3)
        yield gr.skip(), f"Fixture {family} completed"

    run.__signature__ = signature
    run.__name__ = original.__name__
    return run


from h3_ui.engines.ltx import LtxHandlers
from h3_ui.engines.music import MusicHandlers
from h3_ui.engines.qwen import QwenHandlers
from h3_ui.engines.yue2 import YuE2Handlers

for handlers, callback, family in (
    (LtxHandlers, "generate_ltx25", "ltx"),
    (MusicHandlers, "generate_music3", "music"),
    (QwenHandlers, "generate_qwen_image21", "qwen_image21"),
    (YuE2Handlers, "generate_yue2", "yue2"),
):
    setattr(handlers, callback, fake_engine(getattr(handlers, callback), family))

def fake_voice_clip():
    """A tone clip in the real output location."""
    import math
    import struct
    import wave

    target = app.OUTPUT_DIR / "drama3_voices" / f"Fixture_{time.time_ns()}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as clip:
        clip.setnchannels(1), clip.setsampwidth(2), clip.setframerate(16000)
        clip.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 8))) for i in range(16000)))
    return str(target)


def fake_drama3_voice(description, preview_text, *args):
    yield gr.skip(), gr.skip(), "Fixture voice generation"
    time.sleep(0.3)
    yield fake_voice_clip(), gr.update(value=preview_text, interactive=True), "Fixture voice generated"


def fake_drama3_references(briefs, request, *args, **kwargs):
    from h3_app.drama3.voice_design import DesignResult
    from h3_app.generation.results import GenerationUpdate

    yield GenerationUpdate(None, f"Fixture batch of {len(briefs)}, {request.parallel} at a time")
    time.sleep(0.3)
    for key, (_description, preview) in briefs.items():
        yield DesignResult(key, fake_voice_clip(), preview)


fake_drama3_voice.__signature__ = inspect.signature(app.soundstage_handlers.generate_soundstage_voice)
app.soundstage_handlers.generate_soundstage_voice = fake_drama3_voice
from h3_app.drama3 import voice_design as drama3_voice_design  # noqa: E402

drama3_voice_design.generate_drama3_references = fake_drama3_references

app.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
for name, color in (("alpha.png", "red"), ("beta.png", "blue")):
    Image.new("RGB", (320, 256), color).save(app.OUTPUTS_DIR / name)
for name, rate, duration, color in (
    ("alpha.mp4", 24, 1, "red"),
    ("beta.mp4", 30, 2, "blue"),
):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x240:r={rate}:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(app.OUTPUTS_DIR / name),
        ],
        check=True,
        timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
app.PROMPTS.enhance_h3_prompt = lambda *args, **kwargs: (
    (args[0] if args else kwargs.get("prompt", "")) + " Enhanced fixture.",
    "Enhancement finished.",
)
demo = app.build_ui().queue(default_concurrency_limit=1, max_size=8)
for name in ("alpha.png", "beta.png", "alpha.mp4", "beta.mp4"):
    app.write_snapshot(app.OUTPUTS_DIR / name, {"family": "Browser fixture"})
server = app.build_server(
    demo, [str(app.OUTPUT_DIR.resolve()), str(app.OUTPUTS_DIR.resolve())]
)


@server.get("/test/jobs")
def jobs():
    return [
        {
            "id": job.id,
            "owner": job.owner,
            "family": job.family,
            "state": job.state,
            "values": job.values(),
            "seeds": {str(i): seed for i, seed in job.variant_seeds.items()},
            "retry_of": job.retry_of,
        }
        for job in JOBS.records.values()
        if job.snapshot_json
    ]


@server.post("/test/queue/{limit}")
def queue_capacity(limit: int):
    demo._queue.max_size = limit
    return {"limit": limit}


@server.post("/test/release-a")
def release_a():
    RELEASE_A.set()
    return {"released": True}


server.router.routes.sort(key=lambda route: isinstance(route, Mount))
uvicorn.run(server, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
