"""Benchmark real Unified Serve requests via ASGI. Run as python -m scripts.benchmark_serve_generation."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from fastapi.testclient import TestClient
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.hymt2 import HyMT2ModelRunner
from h3_app.serve.models.qwen_asr import QwenASRModelRunner


LINES = [
    "The last train leaves the station at seven thirty tomorrow morning.",
    "Please leave the blue umbrella by the door when you come inside.",
    "We walked along the river until the lights came on across the bridge.",
    "She checked the map twice before turning north toward the mountains.",
    "The coffee shop on the corner serves fresh bread every Friday.",
    "After the storm the children found a small boat on the beach.",
    "Could you call the office and ask when the next meeting begins?",
    "I put the keys on the kitchen table next to your green notebook.",
]


def speech():
    clips = []
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "sample.wav"
        for text in LINES:
            subprocess.run(["espeak-ng", "-w", str(wav), text], check=True)
            clips.append({"audio": base64.b64encode(wav.read_bytes()).decode("ascii")})
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hymt2", type=Path)
    parser.add_argument("--qwen-asr", type=Path)
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()
    if not (args.hymt2 or args.qwen_asr) or args.runs < 1:
        parser.error("Provide a model directory and a positive run count")
    print(torch.cuda.get_device_name(), torch.__version__)
    for kind, folder, cls in (
        ("hymt2", args.hymt2, HyMT2ModelRunner),
        ("qwen_asr", args.qwen_asr, QwenASRModelRunner),
    ):
        if not folder:
            continue
        is_asr = kind == "qwen_asr"
        items = speech() if is_asr else LINES
        url = "/v1/audio/transcriptions" if is_asr else "/v1/text/translate"
        supervisor = ModelSupervisor("cuda:0")
        start = time.perf_counter()
        runner = cls.load(folder)
        torch.cuda.synchronize()
        print(kind, "load_s", round(time.perf_counter() - start, 3))
        decoded = []
        decode = runner.decode_fn

        def trace_decode(ids):
            decoded.append(list(ids))
            return decode(ids)

        runner.decode_fn = trace_decode
        supervisor.register_runner(kind, runner)
        try:
            with TestClient(build_h3_serve_app(supervisor, model_kinds={kind: kind})) as client:
                for count in (1, len(items)):
                    body = {"clips": items[:count]} if is_asr else {"texts": items[:count], "target_language": "Chinese"}
                    body["model"] = kind
                    timings = []
                    for i in range(args.runs + 2):
                        decoded.clear()
                        start = time.perf_counter()
                        response = client.post(url, json=body)
                        elapsed = (time.perf_counter() - start) * 1000
                        if not response.is_success:
                            raise RuntimeError(response.text)
                        output = response.json()
                        digest = hashlib.sha256(json.dumps(decoded).encode()).hexdigest()
                        if i == 0:
                            reference = output
                            reference_digest = digest
                        elif output != reference or digest != reference_digest:
                            raise ValueError(f"Unstable output for {kind} at batch {count}: {output}")
                        if i >= 2:
                            timings.append(round(elapsed, 2))
                    print(json.dumps(dict(model=kind, count=count, median_ms=statistics.median(timings),
                                          samples_ms=timings, token_hash=digest, output=reference), ensure_ascii=False), flush=True)
        finally:
            supervisor.stop_all()


if __name__ == "__main__":
    main()
