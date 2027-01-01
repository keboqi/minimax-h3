"""Exercise Unified Serve WebSocket turns in process with real audio outputs."""

import argparse
import base64
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import soundfile as sf
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.registry import ModelSpec, register_model_spec


def turn(client, kind, audio, seed):
    torch.manual_seed(seed)
    pcm = bytearray()
    prompt = "Tell me what you would pack for a morning train trip."
    start = time.perf_counter()
    with client.websocket_connect(f"/v1/realtime?model={kind}") as ws:
        if kind == "haru":
            ws.send_json(dict(type="session.update", session=dict(seed=seed)))
            ws.send_json(dict(type="input_audio_buffer.append", audio=""))
            ws.send_json(dict(type="input_audio_buffer.append", audio=audio))
            ws.send_json(dict(type="session.close"))
            stop = "session.closed"
        elif kind == "amphion_live":
            ws.send_json(dict(type="session.start", offline=True))
            ws.send_json(dict(type="input.text", text=prompt, respond=True))
            stop = "reply.done"
        else:
            ws.send_json(dict(type="session.update", session=dict(generate_audio=True, speak_threshold=0.0)))
            ws.send_json(dict(type="unit.step", text=prompt, force_listen=False))
            stop = "unit.done"
        while True:
            message = ws.receive()
            if message.get("bytes"):
                pcm.extend(message["bytes"])
                continue
            if not message.get("text"):
                raise RuntimeError(str(message)[:300])
            event = json.loads(message["text"])
            if event["type"] == "error":
                raise RuntimeError(event)
            if event["type"] == "response.output_audio.delta":
                pcm.extend(base64.b64decode(event["delta"]))
            if event["type"] == "unit.done" and not event["end_of_turn"]:
                if event["unit_index"] >= 32:
                    raise RuntimeError("MiniCPM turn did not finish in 32 units")
                silence_1s = base64.b64encode(bytes(16000 * 2)).decode("ascii")
                ws.send_json(dict(type="unit.step", audio=silence_1s, force_listen=False))
                continue
            if event["type"] == stop:
                break
    if not any(pcm):
        raise ValueError("No audible output")
    return dict(seconds=round(time.perf_counter() - start, 5), pcm_bytes=len(pcm))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["haru", "amphion_live", "minicpm_o"])
    parser.add_argument("root", type=Path)
    parser.add_argument("speech", type=Path)
    args = parser.parse_args()
    samples, rate = sf.read(args.speech, dtype="float32")
    if rate != 24000:
        parser.error("Expected 24 kHz Qwen speech")
    audio = base64.b64encode(samples.tobytes()).decode()
    sup = ModelSupervisor("cuda:0")
    kind = args.kind
    if kind == "amphion_live":
        register_model_spec(sup, ModelSpec("fishaudio/s2-pro", "s2pro", args.root / "s2pro"), stamp=print)
        sup.acquire("fishaudio/s2-pro")
    register_model_spec(sup, ModelSpec(kind, kind, args.root / kind), stamp=print)
    sup.acquire(kind)
    try:
        with TestClient(build_h3_serve_app(sup, model_kinds={kind: kind})) as client:
            for i in range(4):
                print(json.dumps(dict(model=kind, run=i, **turn(client, kind, audio, 100 + i))), flush=True)
    finally:
        sup.stop_all()


if __name__ == "__main__":
    main()
