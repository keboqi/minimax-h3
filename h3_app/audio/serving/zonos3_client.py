"""OpenAI-compatible client & managed unified `h3-serve` ZONOS3-Small client.

Supports two deployment modes:
1. Managed local unified `h3-serve` (`Zonos3SmallRunner` — pure PyTorch + Triton across SM80–SM120
   supporting NVFP4, Q8, and BF16 checkpoints, CoW voice prefix cache, lockstep CFG twins, and `<0.5s`
   pinned-RAM `/sleep` & `/wake_up`).
2. Any remote OpenAI-compatible `h3-serve` / `zonos3-serve` endpoint or Zyphra Inference Cloud API
   (`Authorization: Bearer`).

Exposes all ZONOS3-Small capabilities from one server:
- TTS, Voice Design, and Voice Cloning (`POST /v1/audio/speech`, `POST /v1/audio/voices`)
- Transcription with speaker separation & optional descriptive audio tags (`POST /v1/audio/transcriptions`)
- Direct speech-to-text translation across 195 languages (`POST /v1/audio/translations`)
- Freeform Audio QA / Analysis and single-call structured JSON transcribe+translate (`POST /v1/chat/completions`)
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Callable
import wave

import requests
from requests.adapters import HTTPAdapter

from h3_app.drama3.serving.server import SpeechRequestError
from h3_app.errors import H3Error
from h3_app.gpu_runtime import persist_caches
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import ZONOS3_HF_REPO

from .config import (
    BACKEND_ZONOS3_SERVE,
    Zonos3ServingSettings,
    load_zonos3_settings,
)

COEXISTING_FAMILIES = frozenset({
    "zonos3_small",
    "drama3",
    "drama3_voice",
    "drama3_sound",
    "drama3_prepare",
    "drama3_preload",
    "dubbing_lines",
    "dubbing",
    "audio_tts",
})

ZONOS3_AUDIO_RATE = 44100
ZONOS3_FRAME_RATE = 15.0
ZONOS3_TRANSCRIBE_WINDOW_SECONDS = 300.0
ZONOS3_DEFAULT_TEMPERATURE = 0.75
ZONOS3_DEFAULT_TOP_P = 0.69
ZONOS3_DEFAULT_TOP_K = 80
ZONOS3_DEFAULT_REPETITION_PENALTY = 2.4
ZONOS3_STUDIO_INSTRUCTION = ""
ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION = ""
ZONOS3_ASR_INSTRUCTION_TOKENS = 256
ZONOS3_SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."
ZONOS3_TRANSLATE_INSTRUCTION = "Translate the speech into {language}."
ZONOS3_EARLIER_INSTRUCTION = "Earlier in this recording: \u201c{context}\u201d"
ZONOS3_COMPLETE_MARKER = ".h3-complete"

SHARED_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "lm_dense.safetensors",
    "refcomp.safetensors",
    "codec_decoder.safetensors",
)
EXPERT_FILE_BY_PRECISION: dict[str, str] = {
    "q8": "lm_experts_q8.safetensors",
    "bf16": "lm_experts_bf16.safetensors",
    "nvfp4": "lm_experts_nvfp4.safetensors",
}

# Official 43 opt-in languages supported by `zyphra_textnorm` (`zonos3/textnorm.py`)
_ZONOS3_TEXTNORM_CODES: frozenset[str] = frozenset({
    "ar", "bg", "bn", "cs", "da", "de", "el", "en", "es", "fi", "fr", "gu", "he", "hi", "hu",
    "id", "it", "ja", "ka", "kn", "ko", "ml", "mr", "ms", "nb", "nl", "or", "pa", "pl", "pt",
    "ro", "ru", "sk", "sv", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "zh",
})
_ZONOS3_TEXTNORM_NAMES: dict[str, str] = {
    "english": "en", "german": "de", "spanish": "es", "french": "fr", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "mandarin chinese": "zh",
    "simplified chinese": "zh", "traditional chinese": "zh", "简体中文": "zh", "中文": "zh",
    "korean": "ko", "dutch": "nl", "polish": "pl", "turkish": "tr", "ukrainian": "uk",
    "czech": "cs", "danish": "da", "finnish": "fi", "greek": "el", "norwegian": "nb",
    "bokmål": "nb", "norwegian bokmål": "nb", "no": "nb", "romanian": "ro", "slovak": "sk",
    "bulgarian": "bg", "hebrew": "he", "thai": "th", "tagalog": "tl", "filipino": "tl", "fil": "tl",
    "malay": "ms", "georgian": "ka", "tamil": "ta", "gujarati": "gu", "kannada": "kn",
    "malayalam": "ml", "punjabi": "pa", "odia": "or", "oriya": "or", "russian": "ru",
    "swedish": "sv", "hungarian": "hu", "arabic": "ar", "vietnamese": "vi", "indonesian": "id",
    "hindi": "hi", "bengali": "bn", "telugu": "te", "marathi": "mr", "urdu": "ur",
}


def normalize_zonos3_language(language: str | None) -> str:
    """Normalize a language name or BCP-47 tag into one of `zyphra_textnorm`'s 43 codes (or `""`)."""
    if language is None:
        return ""
    key = " ".join(str(language).strip().lower().replace("_", "-").split())
    if not key or key == "auto":
        return ""
    mapped = _ZONOS3_TEXTNORM_NAMES.get(key)
    if mapped:
        return mapped
    base = key.split("-", 1)[0]
    mapped_base = _ZONOS3_TEXTNORM_NAMES.get(base, base)
    return mapped_base if mapped_base in _ZONOS3_TEXTNORM_CODES else ""


def ensure_zonos3_studio_instruction(description: str) -> str:
    """Return a Voice Design description with normalized whitespace, strictly as written."""
    return " ".join(str(description or "").split()).strip()


def format_zonos3_voice_design_instructions(
    description: str,
    *,
    preview_text: str = "",
    language: str = "",
) -> str:
    """Return the caller's Voice Design `instructions` strictly as written (no synthetic prompt rewriting)."""
    del preview_text, language
    return " ".join(str(description or "").split()).strip()


def zonos3_preset_sampling(
    raw_temp: float = ZONOS3_DEFAULT_TEMPERATURE,
    *,
    cloned: bool = True,
    uses_vllm_omni: bool = False,
) -> tuple[float, float, int]:
    """Return Zyphra's official `AUDIO_DEFAULT` sampling for ZONOS3-Small."""
    del raw_temp, cloned, uses_vllm_omni
    return (ZONOS3_DEFAULT_TEMPERATURE, ZONOS3_DEFAULT_TOP_P, ZONOS3_DEFAULT_TOP_K)


def zonos3_preset_temperature(
    raw_temp: float = ZONOS3_DEFAULT_TEMPERATURE,
    *,
    cloned: bool = True,
    uses_vllm_omni: bool = False,
) -> float:
    """Return the official default temperature for ZONOS3-Small."""
    return zonos3_preset_sampling(raw_temp, cloned=cloned, uses_vllm_omni=uses_vllm_omni)[0]


def zonos3_frame_budget(text: str, expected_seconds_fn: Callable[[str], float]) -> int:
    """Generous 15-fps frame budget for ZONOS3-Small (ZAC-1 codec)."""
    seconds = float(expected_seconds_fn(text or ".")) * 2.5 + 8.0
    return int(max(180, min(4500, seconds * ZONOS3_FRAME_RATE)))


def zonos3_sampling_params(
    *,
    uses_vllm_omni: bool = False,
    temperature: float = ZONOS3_DEFAULT_TEMPERATURE,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float = ZONOS3_DEFAULT_REPETITION_PENALTY,
    cloned: bool = True,
    map_preset: bool = False,
    instructions: str = "",
    seed: int | None = None,
    language: str = "",
    reference_cfg: float = 1.0,
    instruction_cfg: float = 1.0,
    tag_cfg: float = 1.0,
    pauses: bool = False,
) -> dict[str, Any]:
    """Build normalized ZONOS3-Small sampling parameters for unified `h3-serve` or remote endpoints."""
    del uses_vllm_omni
    raw_t = float(temperature)
    if map_preset:
        resolved_t, resolved_p, resolved_k = zonos3_preset_sampling(raw_t, cloned=cloned)
    else:
        resolved_t = max(0.0, min(1.4, raw_t))
        resolved_p = max(0.05, min(1.0, float(top_p))) if top_p is not None else ZONOS3_DEFAULT_TOP_P
        resolved_k = int(top_k) if (top_k is not None and int(top_k) > 0) else ZONOS3_DEFAULT_TOP_K

    resolved_rep = max(0.1, min(5.0, float(repetition_penalty)))
    params: dict[str, Any] = {
        "temperature": resolved_t,
        "top_p": resolved_p,
        "top_k": resolved_k,
        "repetition_penalty": resolved_rep,
    }
    if float(reference_cfg) > 1.0:
        params["reference_cfg"] = float(reference_cfg)
    if float(instruction_cfg) > 1.0:
        params["instruction_cfg"] = float(instruction_cfg)
    if float(tag_cfg) > 1.0:
        params["tag_cfg"] = float(tag_cfg)

    if seed is not None and int(seed) >= 0:
        params["seed"] = int(seed)
    if str(instructions or "").strip():
        params["instructions"] = str(instructions).strip()
    norm_lang = normalize_zonos3_language(language)
    if norm_lang:
        params["language"] = norm_lang
    if pauses:
        params["pauses"] = True
    return params


def zonos3_models_root(runtime) -> Path:
    configured = os.getenv("H3_ZONOS3_MODELS", "").strip()
    if configured:
        return Path(configured)
    return runtime.comfy_dir / "models" / "zonos3_serving"


def _hf_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    zonos_cache = os.environ.get("ZONOS3_CACHE", "").strip() or os.environ.get("H3_ZONOS3_CACHE", "").strip()
    if zonos_cache:
        dirs.append(Path(zonos_cache).expanduser() / "hf_hub")
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = os.environ.get(key, "").strip()
        if raw:
            dirs.append(Path(raw).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        dirs.append(Path(hf_home).expanduser() / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    deduped: list[Path] = []
    for d in dirs:
        if d not in deduped:
            deduped.append(d)
    return deduped


def is_complete_native_dir(folder: Path, precision: str = "nvfp4") -> bool:
    """True when ``folder`` holds all required native `zonos3/` safetensors & configs for ``precision``."""
    exp = EXPERT_FILE_BY_PRECISION.get(precision)
    if not exp or not folder.is_dir():
        return False
    for name in (*SHARED_REQUIRED_FILES, exp):
        if not (folder / name).is_file():
            return False
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        wave_file = (cfg.get("model") or {}).get("wave_encoder") or "wave_encoder.safetensors"
        if wave_file and not (folder / str(wave_file)).is_file():
            return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def resolve_cached_native_dir(
    artifact: str | Path,
    precision: str = "nvfp4",
    revision: str | None = None,
    *,
    extra_roots: tuple[Path, ...] = (),
    allow_stale: bool = False,
) -> Path | None:
    """Resolve a complete local `zonos3/` native artifact directory purely from disk."""
    raw = str(artifact or "").strip()
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if is_complete_native_dir(direct, precision):
        return direct.resolve()
    if is_complete_native_dir(direct / "zonos3", precision):
        return (direct / "zonos3").resolve()
    if "/" not in raw or revision:
        return None

    slug = "models--" + raw.replace("/", "--")
    slug_low = slug.lower()
    for hub in (*extra_roots, *_hf_hub_dirs()):
        if not hub.is_dir():
            continue
        repo_dirs: list[Path] = []
        exact = hub / slug
        if exact.is_dir():
            repo_dirs.append(exact)
        else:
            try:
                for entry in hub.iterdir():
                    if entry.name.lower() == slug_low and entry.is_dir():
                        repo_dirs.append(entry)
            except OSError:
                pass
        for repo_dir in repo_dirs:
            candidates: list[Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                try:
                    sha = ref_main.read_text(encoding="utf-8").strip()
                    if sha:
                        candidates.append(repo_dir / "snapshots" / sha / "zonos3")
                except OSError:
                    pass
                if candidates and is_complete_native_dir(candidates[0], precision):
                    return candidates[0].resolve()
                if not allow_stale:
                    return None
            elif not allow_stale:
                continue
            snaps = repo_dir / "snapshots"
            if snaps.is_dir():
                try:
                    for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                        cand = child / "zonos3"
                        if cand not in candidates:
                            candidates.append(cand)
                except OSError:
                    pass
            for cand in candidates:
                if is_complete_native_dir(cand, precision):
                    return cand.resolve()
    return None


def ensure_zonos3_native_weights_local(
    runtime,
    artifact_or_path: str,
    precision: str = "nvfp4",
    *,
    hf_token: str | None = None,
    progress: Callable[[str], None] = lambda _msg: None,
    ram: bool = True,
) -> Path:
    """Ensure the official `zonos3/` artifact files (`lm_dense`, `lm_experts_<prec>`, `wave_encoder`,
    `refcomp`, `codec_decoder`, `config.json`, `tokenizer.json`) exist locally for `h3-serve`."""
    from h3_app.serve.registry import resolve_local_checkpoint_dir
    from h3_models import ram_directory, resolve_hf_token

    raw = str(artifact_or_path or ZONOS3_HF_REPO).strip() or ZONOS3_HF_REPO
    if raw.lower() == ZONOS3_HF_REPO.lower():
        raw = ZONOS3_HF_REPO
    prec = str(precision or "nvfp4").strip().lower()
    if prec not in {"nvfp4", "q8", "bf16"}:
        prec = "nvfp4"

    root = zonos3_models_root(runtime)
    cached_hub = resolve_cached_native_dir(raw, prec, extra_roots=(root,), allow_stale=True)
    if cached_hub is not None:
        return cached_hub

    found = resolve_local_checkpoint_dir(raw, kind="zonos3", extra_roots=(root,))
    if found is not None:
        z_sub = found / "zonos3" if (found / "zonos3" / "config.json").is_file() else found
        if (z_sub / f"lm_experts_{prec}.safetensors").is_file():
            return z_sub.resolve()

    token = hf_token or resolve_hf_token()
    target_dir = root / f"zonos3_native_{prec}"
    z_dir = target_dir / "zonos3"
    marker = target_dir / ZONOS3_COMPLETE_MARKER
    needed = [
        "zonos3/config.json",
        "zonos3/manifest.json",
        "zonos3/tokenizer.json",
        "zonos3/lm_dense.safetensors",
        f"zonos3/lm_experts_{prec}.safetensors",
        "zonos3/refcomp.safetensors",
        "zonos3/wave_encoder.safetensors",
        "zonos3/codec_decoder.safetensors",
    ]
    if marker.is_file() and all((target_dir / rel).is_file() for rel in needed if not rel.endswith("manifest.json")):
        return z_dir.resolve()

    root.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(root / f".zonos3_native_{prec}.lock"):
        if marker.is_file() and all((target_dir / rel).is_file() for rel in needed if not rel.endswith("manifest.json")):
            return z_dir.resolve()
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        est_bytes = int(42e9) if prec == "nvfp4" else (int(68e9) if prec == "q8" else int(126e9))
        progress(f"Downloading {raw} ({prec}) native zonos3/ weights for h3-serve…")
        with ram_directory(target_dir, est_bytes, log=progress, new=ram):
            target_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=raw,
                local_dir=str(target_dir),
                allow_patterns=needed,
                token=token or None,
            )
            marker.write_text(f"{raw}:{prec}\n", encoding="utf-8")
    return z_dir.resolve()


class Zonos3Server:
    """Managed local unified `h3-serve` or remote OpenAI-compatible ZONOS3-Small client."""

    frames_per_second: float = ZONOS3_FRAME_RATE
    uses_vllm_omni: bool = False

    def __init__(self, runtime, settings: Zonos3ServingSettings | None = None):
        self.runtime = runtime
        self.settings = settings or load_zonos3_settings()
        self.label = self.settings.backend_label
        self.max_workers = max(1, min(32, int(self.settings.max_streams or 16)))
        self._active_backend = self.settings.backend
        self._h3_serve_base_url: str | None = None
        self._remote_model_id: str | None = None
        self._local_bpe_tokenizer: tuple[Any, int] | None = None
        self._local_bpe_tokenizer_checked: bool = False
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._ref_b64_cache: dict[str, str] = {}
        self._registered_voices: dict[str, tuple[str, str]] = {}
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    @property
    def take_engine_id(self) -> str:
        if not self.settings.is_remote:
            return f"h3_serve:zonos3_{self.settings.precision}"
        return f"{self._active_backend}:zonos3_small"

    @property
    def data_dir(self) -> Path:
        base = Path(os.getenv("H3_ZONOS3_DATA") or self.runtime.comfy_dir.parent / "zonos3-serving")
        base.mkdir(parents=True, exist_ok=True)
        return base

    @property
    def media_dir(self) -> Path:
        folder = self.data_dir / "media"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def voices_dir(self) -> Path:
        folder = self.data_dir / "voices"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def cache_dir(self) -> Path:
        folder = Path(os.getenv("H3_ZONOS3_CACHE") or self.data_dir / "cache")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def effective_model_id(self) -> str:
        if self.settings.is_remote and self._remote_model_id:
            return self._remote_model_id
        if not self.settings.is_remote:
            return self.settings.native_artifact
        return self.settings.model_id

    @property
    def base_url(self) -> str:
        if self._h3_serve_base_url:
            return self._h3_serve_base_url
        return self.settings.resolved_url

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def stage_reference(self, path: str | Path) -> Path:
        """Stage a reference voice clip as a clean `[1.05 s, 30.0 s]` WAV."""
        src = Path(path)
        if not src.is_file():
            raise H3Error(f"Reference audio clip not found: {src}")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
        is_wav = src.suffix.lower() == ".wav"
        dur = self._probe_audio_duration(src) if is_wav else 0.0
        dest = self.media_dir / f"{digest}.wav"
        if dest.is_file():
            return dest
        if is_wav and 1.05 <= dur <= 30.0:
            shutil.copyfile(src, dest)
            return dest
        try:
            import numpy as np
            from h3_app.audio import pcm as audio_pcm

            samples = audio_pcm.load_audio_file(src, ZONOS3_AUDIO_RATE, stereo=False)
            if samples.size > 0:
                max_samples = int(30.0 * ZONOS3_AUDIO_RATE)
                min_samples = int(1.05 * ZONOS3_AUDIO_RATE)
                if len(samples) > max_samples:
                    samples = audio_pcm.apply_edge_fade(
                        samples[:max_samples], ZONOS3_AUDIO_RATE, 0.015, head=False, tail=True
                    )
                elif len(samples) < min_samples:
                    pad_total = min_samples - len(samples)
                    pad_head = min(int(0.10 * ZONOS3_AUDIO_RATE), pad_total // 2)
                    pad_tail = pad_total - pad_head
                    samples = np.concatenate([
                        np.zeros(pad_head, dtype=np.float32),
                        audio_pcm.apply_edge_fade(samples, ZONOS3_AUDIO_RATE, 0.008),
                        np.zeros(pad_tail, dtype=np.float32),
                    ])
                audio_pcm.write_wav(samples, ZONOS3_AUDIO_RATE, dest)
                return dest
        except Exception:
            pass
        fallback = self.media_dir / f"{digest}{src.suffix.lower() or '.wav'}"
        if not fallback.is_file():
            shutil.copyfile(src, fallback)
        return fallback

    def _encode_audio_data_uri(self, path: Path | str) -> str:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        cache_key = f"{p.resolve()}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
        with self._cache_lock:
            cached = self._ref_b64_cache.get(cache_key)
        if cached is not None:
            return cached
        raw = p.read_bytes()
        ext = p.suffix.lower()
        mime = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".opus": "audio/opus",
            ".m4a": "audio/mp4",
        }.get(ext, "audio/wav")
        uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._cache_lock:
            if len(self._ref_b64_cache) > 64:
                self._ref_b64_cache.clear()
            self._ref_b64_cache[cache_key] = uri
        return uri

    def _encode_audio_b64_and_format(self, path: Path | str) -> tuple[str, str]:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        fmt = p.suffix.lower().lstrip(".") or "wav"
        if fmt not in {"wav", "mp3", "flac", "ogg", "opus", "m4a", "aac"}:
            fmt = "wav"
        return base64.b64encode(p.read_bytes()).decode("ascii"), fmt

    def healthy(self) -> bool:
        headers = self._auth_headers()
        try:
            resp = self._session.get(f"{self.base_url}/health", headers=headers, timeout=3.0)
            if resp.status_code == 200:
                return True
            resp2 = self._session.get(f"{self.base_url}/v1/models", headers=headers, timeout=3.0)
            return resp2.status_code == 200
        except requests.RequestException:
            return False

    def _sync_remote_model_id(self) -> None:
        """Align `effective_model_id` from `/v1/models` on remote endpoints."""
        try:
            resp = self._session.get(f"{self.base_url}/v1/models", headers=self._auth_headers(), timeout=3.0)
            if resp.status_code != 200:
                return
            entries = [item for item in (resp.json().get("data") or []) if isinstance(item, dict)]
            ids = [str(item["id"]).strip() for item in entries if str(item.get("id") or "").strip()]
            if ids:
                preferred = self.settings.model_id
                self._remote_model_id = preferred if preferred in ids else ids[0]
        except (requests.RequestException, ValueError, TypeError):
            pass

    def running(self) -> bool:
        if self._h3_serve_base_url is not None:
            return self.healthy()
        return False

    def ensure_ready(
        self,
        free_gpu,
        progress: Callable[[str], None] = lambda _msg: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        del warmup
        with self._lock:
            if self.settings.is_remote:
                if not self.settings.url:
                    raise H3Error(
                        "Configure a ZONOS3-Small endpoint URL in System settings "
                        "(or switch backend to Unified h3-serve on a GPU host)."
                    )
                progress(f"Checking ZONOS3-Small endpoint ({self.base_url})")
                if not self.healthy():
                    raise H3Error(f"ZONOS3-Small endpoint is not reachable at {self.base_url}.")
                self._sync_remote_model_id()
                return

            if is_cpu_only():
                raise H3Error(CPU_ONLY_MESSAGE)

            from h3_app.serve.client import shared_h3_serve

            self._active_backend = BACKEND_ZONOS3_SERVE
            self.label = f"h3-serve ZONOS3-Small ({self.settings.precision})"
            zonos_dir = ensure_zonos3_native_weights_local(
                self.runtime,
                self.settings.native_artifact,
                self.settings.precision,
                hf_token=hf_token,
                progress=progress,
                ram=True,
            )
            est_mib = (
                41.5 * 1024.0
                if self.settings.precision == "nvfp4"
                else (66.0 * 1024.0 if self.settings.precision == "q8" else 121.0 * 1024.0)
            )
            mgr = shared_h3_serve(self.runtime)
            mgr.ensure_model_ready(
                model_id=self.effective_model_id,
                kind="zonos3",
                model_path=zonos_dir,
                estimated_footprint_mib=est_mib,
                options={
                    "experts_format": self.settings.precision,
                    "max_streams": int(self.settings.max_streams or 8),
                    "cache_dir": str(self.cache_dir),
                },
                allowed_media_dir=self.media_dir,
                free_gpu=(free_gpu if evict else None),
                progress=progress,
                require_triton=False,
            )
            self._h3_serve_base_url = mgr.base_url
            persist_caches()

    def stop(self) -> None:
        with self._lock:
            if self._h3_serve_base_url is not None:
                self._h3_serve_base_url = None
                with self._cache_lock:
                    self._registered_voices.clear()
                try:
                    from h3_app.serve.client import shared_h3_serve

                    shared_h3_serve(self.runtime).unload_model(self.effective_model_id)
                except Exception:
                    pass
                return
            with self._cache_lock:
                self._registered_voices.clear()

    def _begin_request(self) -> None:
        with self._active_lock:
            self._active_requests += 1

    def _end_request(self) -> None:
        with self._active_lock:
            self._active_requests = max(0, self._active_requests - 1)

    def register_voice(
        self,
        reference: Path | str,
        transcript: str = "",
    ) -> str | None:
        """Register a reference voice on `h3-serve` so repeated lines reuse cached CoW prefix encodings."""
        path = Path(reference)
        if not path.is_file():
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        tx_hash = hashlib.sha256(str(transcript or "").encode("utf-8")).hexdigest()[:8]
        voice_name = f"h3_{digest}_{tx_hash}"
        with self._cache_lock:
            if voice_name in self._registered_voices:
                return voice_name
        try:
            with path.open("rb") as fp:
                files = {"audio_sample": (path.name, fp, "audio/wav")}
                data = {"name": voice_name, "consent": "yes"}
                if transcript:
                    data["ref_text"] = transcript
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/voices",
                    headers=self._auth_headers(),
                    files=files,
                    data=data,
                    timeout=60.0,
                )
            if resp.status_code in (200, 201, 409):
                with self._cache_lock:
                    self._registered_voices[voice_name] = (str(path), str(transcript or ""))
                return voice_name
        except requests.RequestException:
            pass
        return None

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict[str, Any],
    ) -> dict[str, Any]:
        from h3_app.audio.zonos3_script import has_zonos3_pause_tags, prepare_zonos3_speech_text

        language = normalize_zonos3_language(sampling.get("language"))
        raw_pauses = bool(sampling.get("pauses"))
        cleaned_input = prepare_zonos3_speech_text(
            str(text),
            language_code=language,
            pauses=raw_pauses,
            apply_textnorm=False,
        ) or str(text).strip()
        effective_pauses = raw_pauses or has_zonos3_pause_tags(cleaned_input)
        instructions = str(sampling.get("instructions") or "").strip()[:4096]

        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "input": cleaned_input[:4096],
            "response_format": "wav",
            "stream": False,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(sampling.get("temperature", ZONOS3_DEFAULT_TEMPERATURE)),
            "top_p": float(sampling.get("top_p", ZONOS3_DEFAULT_TOP_P)),
            "top_k": int(sampling.get("top_k", ZONOS3_DEFAULT_TOP_K)),
            "repetition_penalty": float(sampling.get("repetition_penalty", ZONOS3_DEFAULT_REPETITION_PENALTY)),
        }
        seed = sampling.get("seed")
        if seed is not None and int(seed) >= 0:
            body["seed"] = int(seed)
        if instructions:
            body["instructions"] = instructions
        if language:
            body["language"] = language
        if effective_pauses:
            body["pauses"] = True
        max_cfg_twins = 3 if self.settings.is_remote else max(0, int(self.max_workers) - 1)
        added_twins = 0
        for cfg_key in ("reference_cfg", "instruction_cfg", "tag_cfg"):
            if added_twins >= max_cfg_twins:
                break
            val = sampling.get(cfg_key)
            if val is not None:
                fval = float(val)
                if fval > 1.0:
                    body[cfg_key] = max(1.0, min(5.0, fval))
                    added_twins += 1
        if reference is not None:
            voice_name = self.register_voice(reference, str(transcript or ""))
            if voice_name:
                body["voice"] = voice_name
            else:
                body["ref_audio"] = self._encode_audio_data_uri(reference)
                if transcript:
                    body["ref_text"] = str(transcript)
        else:
            body["voice"] = "default"
        return body

    def speech(self, payload: dict[str, Any]) -> bytes:
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            req_timeout = max(120.0, float(getattr(self.runtime, "request_timeout", 300.0)))
            resp = self._session.post(
                f"{self.base_url}/v1/audio/speech",
                headers=headers,
                json=payload,
                timeout=req_timeout,
            )
            voice_id = str(payload.get("voice") or "")
            if (
                resp.status_code in (400, 404)
                and voice_id.startswith("h3_")
                and ("not registered" in resp.text.lower() or "voice" in resp.text.lower())
            ):
                with self._cache_lock:
                    cached_ref = self._registered_voices.pop(voice_id, None)
                if cached_ref is not None:
                    ref_path_str, ref_tx = (
                        cached_ref if isinstance(cached_ref, tuple) else (str(cached_ref), "")
                    )
                    ref_path = Path(ref_path_str)
                    if ref_path.is_file():
                        retry_payload = dict(payload)
                        retry_payload.pop("voice", None)
                        re_registered = self.register_voice(ref_path, ref_tx)
                        if re_registered:
                            retry_payload["voice"] = re_registered
                        else:
                            retry_payload["ref_audio"] = self._encode_audio_data_uri(ref_path)
                            if ref_tx:
                                retry_payload["ref_text"] = ref_tx
                        resp = self._session.post(
                            f"{self.base_url}/v1/audio/speech",
                            headers=headers,
                            json=retry_payload,
                            timeout=req_timeout,
                        )
            if resp.status_code >= 400:
                detail = resp.text[:400].strip()
                raise SpeechRequestError(
                    f"ZONOS3-Small speech failed (HTTP {resp.status_code}): {detail}",
                    resp.status_code,
                    no_audio=True,
                )
            if not resp.content or len(resp.content) <= 44:
                raise SpeechRequestError("ZONOS3-Small returned empty audio.", 502, no_audio=True)
            if payload.get("response_format", "wav") == "wav" and resp.content[:4] != b"RIFF":
                raise SpeechRequestError(
                    f"ZONOS3-Small returned non-WAV audio payload ({resp.content[:80]!r}).",
                    502,
                    no_audio=True,
                )
            return resp.content
        except requests.RequestException as exc:
            raise SpeechRequestError(f"ZONOS3-Small request error: {exc}", 503, no_audio=True) from exc
        finally:
            self._end_request()

    @staticmethod
    def _split_asr_windows(samples, sr: int, window_seconds: float = ZONOS3_TRANSCRIBE_WINDOW_SECONDS) -> list[tuple[int, int]]:
        """Match official `zonos3/engine.py` `_split_windows`: <= 300 s cut at lowest-energy 0.5 s in last 30 s."""
        import numpy as np

        n = int(len(samples))
        win = max(1, int(window_seconds * sr))
        tail = min(win, max(1, int(30.0 * sr)))
        hop = max(1, int(0.5 * sr))
        out: list[tuple[int, int]] = []
        a = 0
        while n - a > win:
            lo = a + win - tail
            seg = samples[lo : a + win]
            k = len(seg) // hop
            if k >= 1:
                energy = np.mean(seg[: k * hop].reshape(k, hop) ** 2, axis=1)
                cut = lo + int(np.argmin(energy)) * hop + hop // 2
            else:
                cut = a + win
            out.append((a, cut))
            a = cut
        out.append((a, n))
        return out

    @staticmethod
    def _probe_audio_duration(path: Path) -> float:
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    if sr > 0:
                        return wf.getnframes() / float(sr)
            except Exception:
                pass
        try:
            from h3_app.audio import pcm as audio_pcm

            samples = audio_pcm.load_audio_file(path, 16000, stereo=False)
            if samples.size > 0:
                return float(len(samples)) / 16000.0
        except Exception:
            pass
        return 0.0

    def _get_local_bpe_tokenizer(self) -> tuple[Any, int] | None:
        if self._local_bpe_tokenizer_checked:
            return self._local_bpe_tokenizer
        self._local_bpe_tokenizer_checked = True
        candidates: list[Path] = []
        configured_path = Path(str(self.settings.model_id or "").strip())
        if configured_path.is_dir():
            candidates.extend([configured_path / "tokenizer.json", configured_path / "zonos3" / "tokenizer.json"])
        try:
            root = zonos3_models_root(self.runtime)
            if root.is_dir():
                for child in sorted(root.iterdir()):
                    if child.is_dir():
                        candidates.extend([child / "tokenizer.json", child / "zonos3" / "tokenizer.json"])
        except Exception:
            pass
        for tok_path in candidates:
            if tok_path.is_file():
                try:
                    from tokenizers import Tokenizer

                    tk = Tokenizer.from_file(str(tok_path))
                    if not hasattr(tk, "token_to_id") and hasattr(tk, "compile"):
                        tk = tk.compile()
                    bos_id = tk.token_to_id("<|zonos_bos|>")
                    bpe_offset = 0 if bos_id == 2 else 4
                    self._local_bpe_tokenizer = (tk, bpe_offset)
                    return self._local_bpe_tokenizer
                except Exception:
                    continue
        return None

    def _estimate_text_tokens(self, text: str) -> int:
        s = str(text or "")
        if not s:
            return 0
        tok_entry = self._get_local_bpe_tokenizer()
        if tok_entry is not None:
            tk, _offset = tok_entry
            try:
                return len(tk.encode(s, add_special_tokens=False).ids)
            except Exception:
                pass
        ascii_chars = sum(1 for ch in s if ord(ch) < 128)
        wide_chars = len(s) - ascii_chars
        return int(ascii_chars // 3 + wide_chars * 1.35 + 3)

    def _cap_asr_instructions(self, instructions: str, *, speaker_labels: bool) -> str:
        cleaned = " ".join(str(instructions or "").split()).strip()
        if not cleaned:
            return ""
        reserved = (self._estimate_text_tokens(" " + ZONOS3_SPEAKER_LABEL_INSTRUCTION) if speaker_labels else 0) + 16
        budget = max(32, ZONOS3_ASR_INSTRUCTION_TOKENS - reserved)
        if self._estimate_text_tokens(" " + cleaned) <= budget:
            return cleaned
        lo, hi = 0, len(cleaned)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = cleaned[:mid].rstrip()
            if self._estimate_text_tokens(" " + cand) <= budget:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    def _recent_context_tail(self, text: str, *, used_tokens: int = 0) -> str:
        from h3_app.audio.zonos3_script import strip_speech_tags

        plain = strip_speech_tags(str(text or ""))
        cleaned = " ".join(plain.split()).strip()
        if not cleaned:
            return ""
        wrapper_tokens = self._estimate_text_tokens(" " + ZONOS3_EARLIER_INSTRUCTION.format(context=""))
        budget = ZONOS3_ASR_INSTRUCTION_TOKENS - int(used_tokens) - wrapper_tokens - 6
        if budget < 8:
            return ""
        if len(cleaned) > budget * 4:
            cleaned = cleaned[-(budget * 4) :]
            if " " in cleaned and ord(cleaned[0]) < 128:
                cleaned = cleaned.split(" ", 1)[1]
        if self._estimate_text_tokens(cleaned) <= budget:
            return cleaned
        cuts = [
            i
            for i in range(len(cleaned))
            if not cleaned[i].isspace()
            and (i == 0 or cleaned[i - 1].isspace() or ord(cleaned[i]) >= 0x3000 or ord(cleaned[i - 1]) >= 0x3000)
        ]
        lo, hi = 0, len(cuts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._estimate_text_tokens(cleaned[cuts[mid] :]) <= budget:
                hi = mid
            else:
                lo = mid + 1
        return cleaned[cuts[lo] :].strip() if lo < len(cuts) else ""

    def transcribe(
        self,
        audio_path: Path | str,
        *,
        speaker_labels: bool = False,
        pauses: bool = False,
        instructions: str = "",
        prompt: str = "",
        temperature: float = 0.0,
        connect_timeout: float | None = None,
    ) -> str:
        """Transcribe audio via `/v1/audio/transcriptions` on unified `h3-serve` or remote endpoint."""
        from h3_app.audio.zonos3_script import trim_repetition_loop

        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        if speaker_labels and pauses:
            pauses = False
        capped_instructions = self._cap_asr_instructions(instructions, speaker_labels=speaker_labels)
        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "temperature": str(float(temperature)),
        }
        if speaker_labels:
            data["speaker_labels"] = "true"
        elif pauses:
            data["pauses"] = "true"
        if capped_instructions:
            data["instructions"] = capped_instructions
        if prompt.strip():
            base_tokens = (
                (self._estimate_text_tokens(" " + ZONOS3_SPEAKER_LABEL_INSTRUCTION) if speaker_labels else 0)
                + (self._estimate_text_tokens(" " + capped_instructions) if capped_instructions else 0)
            )
            capped_prompt = self._recent_context_tail(prompt, used_tokens=base_tokens)
            if capped_prompt:
                data["prompt"] = capped_prompt

        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=req_timeout,
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small transcription failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return trim_repetition_loop(str(payload.get("text") or "").strip())
            return trim_repetition_loop(resp.text.strip())
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small transcription error: {exc}") from exc
        finally:
            self._end_request()

    def _translate_single_window(
        self,
        path: Path,
        *,
        target: str,
        duration: float,
        temperature: float,
    ) -> str:
        del duration
        from h3_app.audio.zonos3_script import trim_repetition_loop

        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "language": target,
            "temperature": str(float(temperature)),
        }
        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/translations",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0))),
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small translation failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return trim_repetition_loop(str(payload.get("text") or "").strip())
            return trim_repetition_loop(resp.text.strip())
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small translation error: {exc}") from exc
        finally:
            self._end_request()

    def translate(
        self,
        audio_path: Path | str,
        *,
        language: str = "English",
        temperature: float = 0.0,
    ) -> str:
        """Translate speech into any of 195 languages via `/v1/audio/translations` (auto-windowing > 300 s)."""
        from h3_app.audio import pcm as audio_pcm

        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        target = str(language or "English").strip() or "English"
        duration = self._probe_audio_duration(path)
        if duration > ZONOS3_TRANSCRIBE_WINDOW_SECONDS:
            samples = audio_pcm.load_audio_file(path, ZONOS3_AUDIO_RATE, stereo=False)
            windows = self._split_asr_windows(samples, ZONOS3_AUDIO_RATE)
            if len(windows) > 1:
                pieces: list[str] = []
                with tempfile.TemporaryDirectory(prefix="zonos3-tr-win-") as tmp:
                    tmp_dir = Path(tmp)
                    for idx, (a, b) in enumerate(windows):
                        check_cancelled()
                        chunk_wav = tmp_dir / f"tr_win_{idx:03d}.wav"
                        audio_pcm.write_wav(samples[a:b], ZONOS3_AUDIO_RATE, chunk_wav)
                        win_dur = (b - a) / float(ZONOS3_AUDIO_RATE)
                        part = self._translate_single_window(
                            chunk_wav,
                            target=target,
                            duration=win_dur,
                            temperature=temperature,
                        )
                        if part:
                            pieces.append(part)
                return " ".join(pieces).strip()
        return self._translate_single_window(path, target=target, duration=duration, temperature=temperature)

    def chat_audio(
        self,
        audio_path: Path | str,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.0,
        task: str = "chat",
        pauses: bool = False,
        skip_special_tokens: bool | None = None,
        connect_timeout: float | None = None,
    ) -> str:
        """Call `POST /v1/chat/completions` with audio input for freeform audio QA/analysis or structured JSON."""
        del pauses, skip_special_tokens
        messages: list[dict[str, Any]] = []
        if system.strip() and task == "chat":
            messages.append({"role": "system", "content": system.strip()})
        b64, fmt = self._encode_audio_b64_and_format(audio_path)
        audio_part: dict[str, Any] = {"type": "input_audio", "input_audio": {"format": fmt, "data": b64}}
        user_content: list[dict[str, Any]] = [audio_part]
        if str(prompt or "").strip():
            user_content.append({"type": "text", "text": str(prompt).strip()})
        messages.append({"role": "user", "content": user_content})
        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if task and task != "chat":
            body["task"] = task

        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=req_timeout,
            )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small audio chat failed (HTTP {resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            choices = payload.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text") or "") for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small audio chat error: {exc}") from exc
        finally:
            self._end_request()

    def chat_text(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.0,
        connect_timeout: float | None = None,
    ) -> str:
        """Call text-only `POST /v1/chat/completions` on ZONOS3-Small."""
        messages: list[dict[str, Any]] = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": str(prompt or "").strip()})
        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        read_timeout = max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0)))
        req_timeout: float | tuple[float, float] = (
            (float(connect_timeout), read_timeout) if connect_timeout is not None else read_timeout
        )
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=req_timeout,
            )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small text chat failed (HTTP {resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            choices = payload.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text") or "") for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small text chat error: {exc}") from exc
        finally:
            self._end_request()


_SHARED_LOCK = threading.Lock()
_SHARED_SERVER: Zonos3Server | None = None


def shared_zonos3_server(runtime, settings: Zonos3ServingSettings | None = None) -> Zonos3Server:
    global _SHARED_SERVER
    cfg = settings or load_zonos3_settings()
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None and _SHARED_SERVER.settings == cfg:
            return _SHARED_SERVER
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
        _SHARED_SERVER = Zonos3Server(runtime, cfg)
        return _SHARED_SERVER


def stop_zonos3_server() -> None:
    global _SHARED_SERVER
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
            _SHARED_SERVER = None


def release_zonos3_for_job(job_family: str | None = None) -> None:
    """Sleep/unload local ZONOS3-Small when another GPU job family needs VRAM (no-op for remote endpoints)."""
    if job_family and job_family in COEXISTING_FAMILIES:
        return
    with _SHARED_LOCK:
        srv = _SHARED_SERVER
    if srv is None or srv.settings.is_remote:
        return
    if srv.running():
        srv.stop()


atexit.register(stop_zonos3_server)


__all__ = [
    "COEXISTING_FAMILIES",
    "EXPERT_FILE_BY_PRECISION",
    "SHARED_REQUIRED_FILES",
    "ZONOS3_AUDIO_RATE",
    "ZONOS3_DEFAULT_REPETITION_PENALTY",
    "ZONOS3_DEFAULT_TEMPERATURE",
    "ZONOS3_DEFAULT_TOP_K",
    "ZONOS3_DEFAULT_TOP_P",
    "ZONOS3_FRAME_RATE",
    "ZONOS3_STUDIO_INSTRUCTION",
    "ZONOS3_VOICE_DESIGN_STUDIO_INSTRUCTION",
    "Zonos3Server",
    "ensure_zonos3_native_weights_local",
    "ensure_zonos3_studio_instruction",
    "format_zonos3_voice_design_instructions",
    "is_complete_native_dir",
    "normalize_zonos3_language",
    "release_zonos3_for_job",
    "resolve_cached_native_dir",
    "shared_zonos3_server",
    "stop_zonos3_server",
    "zonos3_frame_budget",
    "zonos3_models_root",
    "zonos3_preset_sampling",
    "zonos3_preset_temperature",
    "zonos3_sampling_params",
]
