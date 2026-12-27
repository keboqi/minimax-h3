"""Weight directory layout and offline readiness/download helpers for Qwen3-TTS VoiceDesign and Stable Audio 3 Medium.

Inference for both models runs in-process inside unified `h3-serve` (`QwenVoiceDesignRunner` and
`StableAudio3Runner`). `audio-tools-venv` is reserved exclusively for Lip-Sync (MuseTalk / LatentSync / TBDub)
and Kandinsky ImageSR 2.0 Flash.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

VOICE_DESIGN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
STABLE_AUDIO_ID = "stabilityai/stable-audio-3-medium"
T5GEMMA_ID = "google/t5gemma-b-b-ul2"
T5GEMMA_SUBFOLDER = "t5gemma-b-b-ul2"
VOICE_DESIGN_MARKER = ".h3-complete-qwen3-tts-voice-design"
STABLE_AUDIO_FILES = (
    "model_config.json",
    "model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/config.json",
    f"{T5GEMMA_SUBFOLDER}/model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/tokenizer.json",
)
MAX_SOUND_SECONDS = 47
PADDING_SECONDS = 6
LOCAL_BATCH_SECONDS = 2 * (MAX_SOUND_SECONDS + PADDING_SECONDS)


def voice_design_cache(models_dir: Path) -> Path:
    """Hugging Face cache layout, so earlier downloads are reused."""
    return Path(models_dir) / "qwen3_tts"


def stable_audio_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "stable_audio3" / "medium"


def audio_tools_cache_dir(models_dir: Path) -> Path:
    return Path(models_dir) / ".audio_tools_cache"


def is_complete_voice_design_snapshot(folder: Path) -> bool:
    """True when ``folder`` holds all required Qwen3-TTS 12Hz VoiceDesign configs and weights."""
    return (
        folder.is_dir()
        and (folder / "config.json").is_file()
        and (folder / "model.safetensors").is_file()
        and (folder / "speech_tokenizer" / "config.json").is_file()
        and (folder / "speech_tokenizer" / "model.safetensors").is_file()
    )


def resolve_voice_design_snapshot(cache_dir: Path) -> Path | None:
    """Resolve a cached Qwen3-TTS VoiceDesign snapshot directory purely from disk without importing Hub."""
    slug = "models--" + VOICE_DESIGN_ID.replace("/", "--")
    repo_dir = Path(cache_dir) / slug
    if not repo_dir.is_dir():
        return None
    candidates: list[Path] = []
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                candidates.append(repo_dir / "snapshots" / sha)
        except OSError:
            pass
    snaps = repo_dir / "snapshots"
    if snaps.is_dir():
        try:
            for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if child not in candidates:
                    candidates.append(child)
        except OSError:
            pass
    for cand in candidates:
        if is_complete_voice_design_snapshot(cand):
            return cand.resolve()
    return None


def weights_ready(model: str, models_dir: Path) -> bool:
    if model == "voice_design":
        cache = voice_design_cache(models_dir)
        return (cache / VOICE_DESIGN_MARKER).is_file() or resolve_voice_design_snapshot(cache) is not None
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
        snapshot_download(STABLE_AUDIO_ID, local_dir=str(stable_audio_dir(models)))
    else:
        raise ValueError(f"Unknown audio tools model: {model}")
    if not weights_ready(model, models):
        raise RuntimeError(f"{model} download finished without its model files.")


def patch_stable_audio_config(model_config: dict, model_dir: Path) -> dict:
    """Point Hub references in the shipped Stable Audio 3 config at the local snapshot."""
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


def _serve(models_dir: str) -> None:
    del models_dir
    out = sys.__stdout__
    sys.stdout = sys.stderr
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        try:
            op = req.get("op")
            raise ValueError(f"Unsupported audio_tools_worker op {op!r}; VoiceDesign and Stable Audio 3 run in h3-serve.")
        except Exception as exc:
            tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
            out.write(json.dumps({"id": req_id, "ok": False, "error": tb}) + "\n")
            out.flush()


def main(argv: list[str]) -> None:
    if len(argv) == 3 and argv[0] == "download":
        download(argv[1], argv[2])
        return
    if len(argv) == 2 and argv[0] == "serve":
        _serve(argv[1])
        return
    raise SystemExit("Usage: audio_tools_worker.py download <model> <models_dir> | serve <models_dir>")


if __name__ == "__main__":
    main(sys.argv[1:])
