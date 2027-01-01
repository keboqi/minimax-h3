"""Single runner benchmark. Use a new process per model to isolate GPU memory."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.registry import ModelSpec, register_model_spec
from scripts.benchmark_serve_speech import LONG


def workload(kind, audio):
    speech = {
        "qwen_aligner": "align", "wespeaker": "embeddings", "voice_isolator": "separate",
        "sr_corrnet": "separate", "moss": "transcriptions", "cohere_transcribe": "transcriptions",
        "nemotron_transcribe": "transcriptions", "nemotron_diar": "diarize",
    }
    if kind in speech:
        return "audio/" + speech[kind], dict(audio=base64.b64encode(audio.read_bytes()).decode(),
                                            language="English", text=LONG, response_format="verbose_json")
    if kind in ("hymt2", "fish_realtime"):
        prompt = "Translate the following into Chinese. " + LONG
        return "chat/completions", dict(messages=[dict(role="user", content=prompt)], temperature=0.7, top_p=0.9)
    image = Image.new("RGBA", (512, 512), (255, 255, 255, 0)) if kind.startswith("kandinsky3d_") else Image.new(
        "RGB", (512, 512), "white",
    )
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 100, 412, 412), fill="orange")
    draw.ellipse((150, 140, 230, 220), fill="gold")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    if kind == "kandinsky3d_tex":
        import trimesh

        mesh = trimesh.creation.icosphere(subdivisions=3).export(file_type="glb")
        return "vision/texture3d", dict(image=base64.b64encode(buf.getvalue()).decode(),
                                        mesh=base64.b64encode(mesh).decode(), renderer="native")
    route = {"moge3": "geometry", "depth_pro2": "geometry", "kandinsky_imagesr": "upscale",
             "sam31": "segment", "unlimited_svg": "svg", "kandinsky3d_geo": "mesh3d"}[kind]
    return "vision/" + route, dict(image=base64.b64encode(buf.getvalue()).decode(), text="orange ball")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    kind = args.kind
    endpoint, body = workload(kind, args.audio)
    supervisor = ModelSupervisor("cuda:0")
    spec = ModelSpec(kind, kind, args.folder.resolve(), options=args.options)
    register_model_spec(supervisor, spec, stamp=print)
    start = perf_counter()
    supervisor.acquire(kind)
    torch.cuda.synchronize()
    print(kind, "load_s", round(perf_counter() - start, 3), flush=True)
    try:
        with TestClient(build_h3_serve_app(supervisor, model_kinds={kind: kind})) as client:
            for i in range(args.runs + 1):
                seed = 100 + i
                torch.manual_seed(seed)
                start = perf_counter()
                response = client.post("/v1/" + endpoint, json=dict(body, model=kind, seed=seed))
                elapsed = perf_counter() - start
                if not response.is_success:
                    raise RuntimeError(response.text[:500])
                result = response.content
                if "json" in response.headers.get("content-type", ""):
                    obj = response.json()
                    if not obj or obj.get("error") or any(obj.get("errors") or []):
                        raise RuntimeError(str(obj)[:300])
                    if endpoint == "chat/completions":
                        result = obj["choices"][0]["message"]["content"].encode()
                    if i == 0:
                        print(str(obj)[:180])
                if not result:
                    raise ValueError("Empty result")
                print(json.dumps(dict(model=kind, run=i, seed=seed, seconds=round(elapsed, 5),
                                      size=len(result), sha256=hashlib.sha256(result).hexdigest())), flush=True)
    finally:
        supervisor.stop_all()


if __name__ == "__main__":
    main()
