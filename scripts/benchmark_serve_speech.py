"""Run from the repository root with python -m scripts.benchmark_serve_speech KIND MODEL_DIR."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.registry import ModelSpec, register_model_spec


SHORT = "The last train leaves the station at seven thirty tomorrow morning."
LONG = (
    "At sunrise the little station was almost empty. A woman in a green coat stood near the clock, "
    "turning a folded map over in her hands. When the first train finally arrived, she smiled. "
    "She had waited nearly twenty years to make this trip. Beyond the window, the river curved "
    "through a field of yellow flowers, and for the first time in weeks she felt completely at home."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["qwen_voice", "s2pro", "drama3", "zonos3"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 83, 109])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    supervisor = ModelSupervisor("cuda:0")
    kind = args.kind
    register_model_spec(supervisor, ModelSpec(kind, kind, args.folder.resolve()), stamp=print)
    start = perf_counter()
    supervisor.acquire(kind)
    torch.cuda.synchronize()
    print(kind, "load_s", round(perf_counter() - start, 3), flush=True)
    try:
        with TestClient(build_h3_serve_app(supervisor, model_kinds={kind: kind})) as client:
            for label, text, seeds in [("warmup", SHORT, [11]), ("short", SHORT, args.seeds), ("long", LONG, args.seeds)]:
                for seed in seeds:
                    torch.manual_seed(seed)
                    body = dict(model=kind, input=text, seed=seed, response_format="wav")
                    if kind == "qwen_voice":
                        body.update(instruct="A calm adult narrator with a warm clear voice.", language="English")
                    start = perf_counter()
                    response = client.post("/v1/audio/speech", json=body)
                    elapsed = perf_counter() - start
                    if not response.is_success:
                        raise RuntimeError(response.text[:1000])
                    wav = response.content
                    samples, rate = sf.read(io.BytesIO(wav), dtype="float32")
                    if not len(samples) or not np.isfinite(samples).all() or not samples.any():
                        raise ValueError("Empty, silent or nonfinite speech")
                    duration = len(samples) / rate
                    (args.out / f"{kind}-{label}-{seed}.wav").write_bytes(wav)
                    print(json.dumps(dict(model=kind, case=label, seed=seed, seconds=round(elapsed, 4),
                                          audio_s=round(duration, 4), rtf=round(elapsed / duration, 5),
                                          sha256=hashlib.sha256(wav).hexdigest())), flush=True)
    finally:
        supervisor.stop_all()


if __name__ == "__main__":
    main()
