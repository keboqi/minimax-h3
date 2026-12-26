"""Standalone entry point: run only with the isolated audio tools interpreter.

``serve`` keeps Qwen VoiceDesign and Stable Audio 3 Medium resident: each model
loads on its first request (or a ``load`` request) and stays in VRAM until the
parent stops the process.
Requests arrive one JSON line at a time on stdin; replies go to the original
stdout, and everything the libraries print goes to stderr (the log). Serving runs
with HF_HUB_OFFLINE=1; ``download`` fetches missing weights once beforehand.

The parent imports this module for the weight locations, so keep heavy imports
inside functions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import sys

VOICE_DESIGN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
STABLE_AUDIO_ID = "stabilityai/stable-audio-3-medium"
T5GEMMA_ID = "google/t5gemma-b-b-ul2"
# The Stable Audio 3 Medium repo bundles its T5Gemma text encoder in this folder.
T5GEMMA_SUBFOLDER = "t5gemma-b-b-ul2"
VOICE_DESIGN_MARKER = ".h3-complete-qwen3-tts-voice-design"
STABLE_AUDIO_FILES = ("model_config.json", "model.safetensors",
                      f"{T5GEMMA_SUBFOLDER}/config.json", f"{T5GEMMA_SUBFOLDER}/model.safetensors",
                      f"{T5GEMMA_SUBFOLDER}/tokenizer.json")
MAX_SOUND_SECONDS = 47
# Local GPUs get a decoded sample budget of two full-length beds including padding.
PADDING_SECONDS = 6
LOCAL_BATCH_SECONDS = 2 * (MAX_SOUND_SECONDS + PADDING_SECONDS)


def voice_design_cache(models_dir: Path) -> Path:
    """Hugging Face cache layout, so earlier per-clip worker downloads are reused."""
    return Path(models_dir) / "qwen3_tts"


def stable_audio_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "stable_audio3" / "medium"


def weights_ready(model: str, models_dir: Path) -> bool:
    if model == "voice_design":
        return (voice_design_cache(models_dir) / VOICE_DESIGN_MARKER).is_file()
    if model == "stable_audio":
        root = stable_audio_dir(models_dir)
        return all((root / name).is_file() for name in STABLE_AUDIO_FILES)
    raise ValueError(f"Unknown audio tools model: {model}")


def download(model: str, models_dir: str) -> None:
    """Fetch one model's weights (hf_xet when the repo supports it) and mark them complete."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    if model == "voice_design":
        cache = voice_design_cache(models)
        snapshot_download(VOICE_DESIGN_ID, cache_dir=str(cache))
        (cache / VOICE_DESIGN_MARKER).write_text(VOICE_DESIGN_ID, encoding="utf-8")
    elif model == "stable_audio":
        # Gated: the parent passes HF_TOKEN. Files land atomically, so their presence marks completion.
        snapshot_download(STABLE_AUDIO_ID, local_dir=str(stable_audio_dir(models)))
    else:
        raise ValueError(f"Unknown audio tools model: {model}")
    if not weights_ready(model, models):
        raise RuntimeError(f"{model} download finished without its model files.")


def patch_stable_audio_config(model_config: dict, model_dir: Path) -> dict:
    """Point Hub references in the shipped config at the local snapshot."""
    text_encoder = model_dir / T5GEMMA_SUBFOLDER

    def patch(node):
        if isinstance(node, dict):
            subfolder = node.get("subfolder")
            if node.get("repo_id") == STABLE_AUDIO_ID and subfolder and (model_dir / subfolder).exists():
                node["model_path"] = str(model_dir)
                node.pop("repo_id", None)
            elif node.get("model_name") == T5GEMMA_ID and not node.get("model_path") and text_encoder.is_dir():
                node.pop("repo_id", None)
                if subfolder and (model_dir / subfolder).exists():
                    node["model_path"] = str(model_dir)
                else:
                    node["model_path"] = str(text_encoder)
                    node.pop("subfolder", None)
            for key in ("ckpt_path", "pretransform_ckpt_path"):
                value = node.get(key)
                if isinstance(value, str):
                    candidate = model_dir / Path(value).name
                    if candidate.is_file():
                        node[key] = str(candidate)
                    else:
                        del node[key]
            for value in node.values():
                patch(value)
        elif isinstance(node, list):
            for entry in node:
                patch(entry)

    patch(model_config)
    return model_config


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.voice_design = None
        self.stable_audio = None
        self._flash = None

    @property
    def loaded(self) -> list[str]:
        return [name for name in ("voice_design", "stable_audio") if getattr(self, name) is not None]

    def torch(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen VoiceDesign and Stable Audio 3 Medium need an available CUDA GPU.")
        return torch

    def dtype(self):
        torch = self.torch()
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    _DATACENTER_PROFILES = frozenset({"l4", "l40s", "a100", "h100", "h200", "b200", "b300"})

    def flash_attention(self) -> bool:
        if self._flash is None:
            profile = os.environ.get("H3_GPU_PROFILE", "").strip().lower()
            if profile in self._DATACENTER_PROFILES:
                # Hopper/Blackwell datacenter GPUs use PyTorch SDPA (cuDNN fused attention),
                # which is faster and avoids FA2 2.8.3 kernel mismatches on SM100/SM103.
                print(
                    f"[audio-tools] {profile.upper()}: using PyTorch SDPA (cuDNN) instead of FlashAttention 2",
                    file=sys.stderr,
                    flush=True,
                )
                self._flash = False
                return self._flash
            try:
                import flash_attn  # noqa: F401  (loads the CUDA extension)

                if hasattr(flash_attn, "flash_attn_func"):
                    torch = self.torch()
                    if hasattr(torch, "empty") and hasattr(torch, "device"):
                        with torch.inference_mode():
                            q = torch.empty((1, 16, 4, 64), device=torch.device("cuda:0"), dtype=self.dtype())
                            flash_attn.flash_attn_func(q, q, q)
                self._flash = True
            except Exception as exc:  # a broken wheel or unsupported SM must not block generation
                print(f"[audio-tools] FlashAttention unavailable, using SDPA: {exc}", file=sys.stderr, flush=True)
                self._flash = False
        return self._flash

    def handle(self, request: dict, *, emit=None) -> dict:
        op = request.get("op")
        if op == "voice_design":
            return self.design_voice(request)
        if op == "stable_audio":
            return self.generate_sounds(request)
        if op == "load":
            # Preload ahead of the first request; the reply's ``loaded`` confirms it.
            {"voice_design": self.load_voice_design, "stable_audio": self.load_stable_audio}[request["model"]]()
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown audio tools request: {op!r}")

    def load_voice_design(self):
        if self.voice_design is None:
            from huggingface_hub import snapshot_download
            from h3_app.audio_serving import read_ahead

            model_dir = snapshot_download(VOICE_DESIGN_ID, cache_dir=str(voice_design_cache(self.models_dir)),
                                          local_files_only=True)
            with read_ahead(Path(model_dir).rglob("*.safetensors")):
                from qwen_tts import Qwen3TTSModel

                self.torch()
                attention = "flash_attention_2" if self.flash_attention() else "sdpa"
            self.voice_design = Qwen3TTSModel.from_pretrained(
                model_dir, device_map="cuda:0", dtype=self.dtype(),
                attn_implementation=attention,
            )
        return self.voice_design

    def design_voice(self, request: dict) -> dict:
        from h3_app.audio_serving import batch_limit, serve_batches

        items = request.get("items", [request])
        limit = batch_limit("H3_QWEN_VOICE_BATCH_SIZE")
        if not items:
            return {"outputs": [], "errors": []}
        model = self.load_voice_design()

        def infer(batch):
            def field(key):
                return batch[0][key] if len(batch) == 1 else [item[key] for item in batch]

            with self.torch().inference_mode():
                wavs, rate = model.generate_voice_design(
                    text=field("text"), language=field("language"), instruct=field("description"),
                    max_new_tokens=4096,
                )
                return [(wav, rate) for wav in wavs]

        reply = serve_batches(
            items, plan=lambda item: (None, limit, len(item["text"])),
            infer=infer, write=self.write_voice, keep_going="items" in request,
        )
        return reply if "items" in request else {"outputs": reply["outputs"]}

    @staticmethod
    def write_voice(item, result):
        import numpy as np
        import soundfile as sf

        wav, rate = result
        samples = np.asarray(wav)
        if not samples.size or not np.isfinite(samples).all():
            raise RuntimeError("Qwen VoiceDesign returned empty or invalid audio.")
        sf.write(item["output"], samples, rate, subtype="PCM_16")
        return item["output"]

    def load_stable_audio(self):
        if self.stable_audio is None:
            from h3_app.audio_serving import read_ahead

            model_dir = stable_audio_dir(self.models_dir)
            with read_ahead(model_dir.rglob("*.safetensors")):
                from stable_audio_tools.models.factory import create_model_from_config
                from stable_audio_tools.models.utils import copy_state_dict, load_ckpt_state_dict

                torch = self.torch()
                self.flash_attention()
            model_config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
            model_config = patch_stable_audio_config(model_config, model_dir)

            model = create_model_from_config(model_config)
            state_dict = load_ckpt_state_dict(str(model_dir / "model.safetensors"))
            ema_prefix = "diffusion_ema.ema_model."
            ema_state = {key[len(ema_prefix):]: value for key, value in state_dict.items()
                         if key.startswith(ema_prefix)}
            if ema_state and hasattr(model, "model"):
                copy_state_dict(model.model, ema_state)
            else:
                copy_state_dict(model, state_dict)
            del state_dict, ema_state

            # Avoid staging the whole fp32 model in VRAM before casting it.
            model.to(device=torch.device("cuda:0"), dtype=self.dtype()).eval().requires_grad_(False)
            if getattr(model, "pretransform", None) is not None and not getattr(model.pretransform, "enable_half", False):
                model.pretransform.to(torch.float32)
            self.stable_audio = (model, int(model_config["sample_rate"]), int(model_config["sample_size"]))
        return self.stable_audio

    def generate_sounds(self, request: dict) -> dict:
        import numpy as np
        import soundfile as sf
        from h3_app.audio_serving import batch_limit, serve_batches
        from h3_gpu import has_full_studio

        model, sample_rate, sample_size = self.load_stable_audio()
        from stable_audio_tools.inference.generation import generate_diffusion_cond_inpaint

        torch = self.torch()
        limit = batch_limit("H3_STABLE_AUDIO_BATCH_SIZE")
        full_studio = has_full_studio()

        def duration(item):
            return max(1, min(int(item.get("duration", 5)), MAX_SOUND_SECONDS))

        def plan(item):
            seconds = duration(item)
            key = (int(item.get("steps", 8)), float(item.get("cfg_scale", 1.0)))
            # The sampler seeds the whole batch. Preserve explicit seeds as independent calls.
            if int(item.get("seed", -1)) != -1:
                return key, 1, seconds
            if full_studio:
                return key, limit, seconds
            return key, min(limit, LOCAL_BATCH_SECONDS // (seconds + PADDING_SECONDS)), seconds

        def infer(batch):
            item = batch[0]
            # Upstream's random seed uses np.random.randint(2**32 - 1), which
            # exceeds the default int32 range on Windows with NumPy 1.x.
            seed = int(item.get("seed", -1))
            if seed == -1:
                seed = secrets.randbelow(2**32 - 1)
            conditioning = [{"prompt": str(row["prompt"]).strip(), "seconds_start": 0,
                             "seconds_total": duration(row)} for row in batch]
            output = generate_diffusion_cond_inpaint(
                model, steps=int(item.get("steps", 8)), cfg_scale=float(item.get("cfg_scale", 1.0)),
                conditioning=conditioning, batch_size=len(batch), sample_size=sample_size,
                sigma_max=1.0, sampler_type="pingpong", device="cuda:0",
                seed=seed, apg_scale=1.0,
            )
            # Drop the shared padding before transferring the batch to the CPU.
            if len(output) != len(batch):
                raise RuntimeError("Stable Audio returned an unexpected batch size.")
            end = max(row["seconds_total"] for row in conditioning) * sample_rate
            return output[..., :end].float().cpu().numpy()

        def write(item, result):
            prompt = str(item["prompt"]).strip()
            audio = result[..., :duration(item) * sample_rate]
            peak = np.max(np.abs(audio), initial=0)
            if peak > 0:
                audio = np.clip(audio / peak, -1.0, 1.0)
            # Channels-first (C, N) -> (N, C): Drama 3 mixes in stereo, so the model's
            # stereo image is kept; a mono result stays mono.
            audio = np.asarray(audio.T if audio.ndim == 2 else audio.reshape(-1), dtype=np.float32)
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError(f"Stable Audio 3 Medium returned empty or invalid audio for '{prompt}'.")
            sf.write(item["output"], audio, sample_rate, subtype="PCM_16")
            return item["output"]

        with torch.inference_mode():
            return serve_batches(request["items"], plan=plan, infer=infer, write=write,
                                 keep_going=bool(request.get("keep_going")))


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.workers.protocol import serve_worker

    serve_worker(Worker, models_dir, requests, replies)


if __name__ == "__main__":
    # The isolated interpreter launches this file by path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if sys.argv[1] == "download":
        download(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
