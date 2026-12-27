"""Pure-filesystem checkpoint resolution and model-runner factory registration (`h3_app.serve.registry`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from .codecs.modded_dac import ModdedDACCodec, load_modded_dac_codec
from .memory import ManagedModelRunner, ModelSupervisor


@dataclass
class ModelSpec:
    model_id: str
    kind: str  # "drama3" | "moss" | "s2pro" | "qwen_voice" | "qwen_aligner" | "hymt2" | "depth_pro2" | "moge3" | "stable_audio3" | "zonos3" | "fish_realtime" | "haru"
    model_path: Path
    estimated_footprint_mib: float = 4096.0
    options: dict[str, Any] = field(default_factory=dict)


def hf_hub_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("H3_SERVE_CACHE", "H3_DRAMA3_CACHE", "H3_MOSS_CACHE"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            dirs.append(Path(raw).expanduser() / "hf_hub")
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


def _has_complete_safetensors(folder: Path) -> bool:
    idx = folder / "model.safetensors.index.json"
    if idx.is_file():
        try:
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
            shards = set(wm.values())
            return bool(shards) and all((folder / s).is_file() for s in shards)
        except (OSError, ValueError, TypeError):
            return False
    if (folder / "model.safetensors").is_file():
        return True
    if (folder / "zonos3" / "manifest.json").is_file() or (folder / "manifest.json").is_file():
        return True
    return any(folder.glob("*.safetensors"))


def is_complete_checkpoint_dir(folder: Path, kind: str = "") -> bool:
    k = kind.strip().lower()
    if k in {"depth_pro2", "moge3", "kandinsky_imagesr", "wespeaker", "voice_isolator", "sr_corrnet"}:
        if folder.is_file():
            return folder.suffix.lower() in {".safetensors", ".pt", ".pth", ".bin", ".ckpt"}
        if folder.is_dir():
            return any(
                any(folder.glob(pat)) for pat in ("*.safetensors", "*.pt", "*.bin", "*.ckpt")
            )
        return False
    if not folder.is_dir():
        return False
    if k == "zonos3":
        z_dir = folder / "zonos3" if (folder / "zonos3" / "config.json").is_file() else folder
        return (z_dir / "config.json").is_file() and (z_dir / "lm_dense.safetensors").is_file()
    if k == "stable_audio3":
        return (
            ((folder / "model_config.json").is_file() or (folder / "config.json").is_file())
            and _has_complete_safetensors(folder)
        )
    if k in {"drama3", "s2pro"}:
        for req in ("config.json", "tokenizer.json", "codec.pth"):
            if not (folder / req).is_file():
                return False
        return _has_complete_safetensors(folder)
    if not (folder / "config.json").is_file():
        return False
    return _has_complete_safetensors(folder)


def resolve_local_checkpoint_dir(
    model_path_or_repo: str | Path,
    *,
    kind: str = "",
    extra_roots: tuple[Path, ...] = (),
) -> Path | None:
    """Resolve a complete local checkpoint directory without importing `huggingface_hub`."""
    raw = str(model_path_or_repo or "").strip()
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if is_complete_checkpoint_dir(direct, kind):
        return direct.resolve()
    if "/" not in raw:
        return None

    prefix = raw.replace("/", "--") + "--"
    for root in extra_roots:
        if not root.is_dir():
            continue
        try:
            matches = sorted(
                (p for p in root.iterdir() if p.name.startswith(prefix) and is_complete_checkpoint_dir(p, kind)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0].resolve()
        except OSError:
            pass

    slug = "models--" + raw.replace("/", "--")
    for hub in hf_hub_dirs():
        repo_dir = hub / slug
        if not repo_dir.is_dir():
            continue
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
            if is_complete_checkpoint_dir(cand, kind):
                return cand.resolve()
    return None


def infer_model_kind(model_id: str, model_dir: Path) -> str:
    mid = model_id.lower()
    if "depthpro2" in mid or "depth_pro_2" in mid or "depthpro2" in str(model_dir).lower():
        return "depth_pro2"
    if "moge3" in mid or "moge-3" in mid or "moge_3" in str(model_dir).lower():
        return "moge3"
    if "kandinsky" in mid and ("imagesr" in mid or "image_sr" in mid) or "kandinsky_imagesr" in str(model_dir).lower():
        return "kandinsky_imagesr"
    if "wespeaker" in mid or "wespeaker" in str(model_dir).lower():
        return "wespeaker"
    if "voice-isolator" in mid or "voice_isolator" in mid or "voice-isolator" in str(model_dir).lower():
        return "voice_isolator"
    if "sr-corrnet" in mid or "sr_corrnet" in mid or "corrnet" in str(model_dir).lower():
        return "sr_corrnet"
    if (model_dir / "zonos3" / "lm_dense.safetensors").is_file() or (model_dir / "lm_dense.safetensors").is_file() or "zonos3" in mid:
        return "zonos3"
    if (model_dir / "model_config.json").is_file() or "stable-audio" in mid:
        return "stable_audio3"
    cfg_path = model_dir / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
    mtype = str(cfg.get("model_type") or "").lower()
    thinker_type = str((cfg.get("thinker_config") or {}).get("model_type") or "").lower()
    if mtype == "nemotron3_diarization" or "nemotron-3-diarization" in mid or "nemotron_diar" in mid:
        return "nemotron_diar"
    if (
        "nemotron-3.5-transcribe" in mid
        or "nemotron_transcribe" in mid
        or (cfg.get("prompt_format") == "nemotron3p5" and "perception" in cfg)
        or (model_dir / "perception.safetensors").is_file()
    ):
        return "nemotron_transcribe"
    archs = [str(a).lower() for a in (cfg.get("architectures") or ())]
    if (
        "unlimitedsvgforcausallm" in archs
        or "unlimited-svg" in mid
        or "unlimited_svg" in mid
        or (mtype == "deepseek_vl_v2" and "svg" in str(model_dir).lower())
    ):
        return "unlimited_svg"
    if mtype == "cohere_asr_v2" or "cohere-transcribe" in mid or "cohere_transcribe" in mid:
        return "cohere_transcribe"
    if "forced_aligner" in thinker_type or "forcedaligner" in mid or "forced-aligner" in mid or "timestamp_token_id" in cfg:
        return "qwen_aligner"
    if mtype == "qwen3_asr" or thinker_type == "qwen3_asr" or "qwen3-asr" in mid or "qwen3_asr" in mid:
        return "qwen_asr"
    if mtype == "hunyuan_v1_dense" or "hy-mt" in mid or "hymt" in mid:
        return "hymt2"
    if mtype == "fish_qwen3_omni" or "s2-pro" in mid or "s2_pro" in mid:
        return "s2pro"
    if "drama-3" in mid or "drama3" in mid or ("codec.pth" in {p.name for p in model_dir.glob("codec.pth")} and mtype != "fish_qwen3_omni"):
        return "drama3"
    if "moss" in mid or "whisper_encoder" in json.dumps(cfg)[:4000]:
        return "moss"
    if "qwen3_tts" in mtype or "voicedesign" in mid or (model_dir / "speech_tokenizer").is_dir():
        return "qwen_voice"
    if "haru" in mid or "vibevoice" in mtype:
        return "haru"
    if (
        "amphionlive" in mid
        or "amphion-live" in mid
        or "amphion_live" in mid
        or (model_dir / "duplex_config.json").is_file()
        or mtype == "qwen3_5_text"
    ):
        return "amphion_live"
    if "realtime1" in mid or "fish_realtime" in mid:
        return "fish_realtime"
    raise ValueError(f"Could not infer h3-serve model kind for {model_id!r} at {model_dir}")


def default_estimated_footprint_mib(kind: str, model_dir: Path) -> float:
    k = kind.lower()
    if k == "drama3":
        # NVFP4 ~28.5 GiB vs FP8 ~38.5 GiB
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            q = ((cfg.get("quantization_config") or {}).get("quant_method") or "").lower()
            if "fp8" in q:
                return 38.5 * 1024.0
        except Exception:
            pass
        return 28.5 * 1024.0
    if k == "moss":
        return 4.5 * 1024.0
    if k == "s2pro":
        return 11.5 * 1024.0
    if k == "qwen_voice":
        return 4.8 * 1024.0
    if k == "qwen_aligner":
        return 2.2 * 1024.0
    if k == "qwen_asr":
        return 5.0 * 1024.0
    if k == "cohere_transcribe":
        return 6.0 * 1024.0
    if k == "hymt2":
        return 4.5 * 1024.0
    if k == "depth_pro2":
        return 1.6 * 1024.0
    if k == "moge3":
        return 2.2 * 1024.0
    if k == "kandinsky_imagesr":
        return 4.5 * 1024.0 if "int8" in str(model_dir).lower() else 6.0 * 1024.0
    if k == "wespeaker":
        return 0.25 * 1024.0
    if k == "voice_isolator":
        return 1.2 * 1024.0
    if k == "nemotron_diar":
        return 1.0 * 1024.0
    if k == "nemotron_transcribe":
        return 24.0 * 1024.0
    if k == "sr_corrnet":
        return 0.6 * 1024.0
    if k == "unlimited_svg":
        return 8.5 * 1024.0
    if k == "stable_audio3":
        return 8.0 * 1024.0
    if k == "zonos3":
        return 45.0 * 1024.0
    if k == "fish_realtime":
        return 70.0 * 1024.0
    if k == "amphion_live":
        low = str(model_dir).lower()
        if "9b" in low:
            return 22.0 * 1024.0
        if "4b" in low:
            return 11.0 * 1024.0
        return 5.0 * 1024.0
    if k == "haru":
        if "122b" in str(model_dir).lower():
            return 76.5 * 1024.0
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            if "moe" in str((cfg.get("lm") or {}).get("model_type") or "").lower():
                return 76.5 * 1024.0
        except Exception:
            pass
        return 10.0 * 1024.0
    return 8.0 * 1024.0


def _shared_modded_dac_for(
    supervisor: ModelSupervisor,
    codec_pth: Path,
    *,
    cache_dir: Path | None,
) -> ModdedDACCodec:
    st = codec_pth.stat()
    # Drama 3 and S2-Pro ship the exact same 1,871,099,728-byte `codec.pth`; hash head+tail+size for <0.2ms identity check.
    with codec_pth.open("rb") as fh:
        head = fh.read(65536)
        if st.st_size > 65536:
            fh.seek(max(0, st.st_size - 65536))
            tail = fh.read(65536)
        else:
            tail = b""
    sig = hashlib.sha256(head + tail + str(st.st_size).encode("ascii")).hexdigest()[:16]
    asset_key = f"modded_dac:{sig}"

    def _build() -> ModdedDACCodec:
        return load_modded_dac_codec(codec_pth, supervisor.device, cache_dir=cache_dir)

    codec: ModdedDACCodec = supervisor.get_shared_asset(asset_key, _build)
    # Ensure codec sits on `supervisor.device` in case an earlier user moved it
    first_param = next(codec.parameters(), None)
    if first_param is not None and first_param.device != supervisor.device:
        codec.to(supervisor.device)
    return codec


def effective_spec_signature(spec: ModelSpec, *, default_cache_dir: Path | None = None) -> str:
    """Return a canonical JSON fingerprint of all effective load-time options for `spec`."""
    kind = spec.kind.lower()
    opts = dict(spec.options)
    raw_cache = opts.get("cache_dir")
    cache_dir = Path(raw_cache).expanduser().resolve() if raw_cache else (default_cache_dir.resolve() if default_cache_dir else None)
    eff: dict[str, Any] = {
        "kind": kind,
        "model_path": str(spec.model_path.expanduser().resolve()),
        "cache_dir": str(cache_dir) if cache_dir is not None else "",
        "cuda_graphs": bool(opts.get("cuda_graphs", True)),
    }
    if opts.get("max_kv_pages"):
        eff["max_kv_pages"] = int(opts["max_kv_pages"])
    if kind == "drama3":
        eff["max_streams"] = int(opts.get("max_streams", 16))
        eff["max_seq_len"] = int(opts.get("max_seq_len", 4096))
        eff["prefix_cache_entries"] = max(0, int(opts.get("prefix_cache_entries", 8)))
    elif kind == "moss":
        eff["max_streams"] = int(opts.get("max_streams", 8))
        eff["max_context_tokens"] = int(opts["max_context_tokens"]) if opts.get("max_context_tokens") else None
        eff["initial_kv_pages"] = int(opts.get("initial_kv_pages", 256))
        eff["audio_cache_entries"] = int(opts.get("audio_cache_entries", 16))
    elif kind == "s2pro":
        eff["max_streams"] = int(opts.get("max_streams", 16))
        eff["max_seq_len"] = int(opts.get("max_seq_len", 8192))
        eff["initial_kv_pages"] = int(opts.get("initial_kv_pages", 192))
        eff["prefix_cache_entries"] = int(opts.get("prefix_cache_entries", 16))
    elif kind == "qwen_voice":
        eff["max_streams"] = int(opts.get("max_streams", 16))
    elif kind == "qwen_aligner":
        eff["max_batch_size"] = int(opts.get("max_batch_size", 16))
    elif kind == "qwen_asr":
        eff["max_streams"] = int(opts.get("max_streams", 16))
        eff["max_context_tokens"] = int(opts.get("max_context_tokens", 8192))
        eff["initial_kv_pages"] = int(opts.get("initial_kv_pages", 256))
    elif kind == "cohere_transcribe":
        eff["max_batch_size"] = int(opts.get("max_batch_size", 8))
    elif kind == "hymt2":
        eff["max_streams"] = int(opts.get("max_streams", 16))
        eff["max_context_tokens"] = int(opts.get("max_context_tokens", 4096))
        eff["initial_kv_pages"] = int(opts.get("initial_kv_pages", 256))
    elif kind == "depth_pro2":
        eff["preset"] = str(opts.get("preset", "depthpro2-l"))
        fp = opts.get("focal_path")
        eff["focal_path"] = str(Path(fp).expanduser().resolve()) if fp else ""
    elif kind == "moge3":
        eff["preset"] = str(opts.get("preset", "moge3-vitg"))
    elif kind == "kandinsky_imagesr":
        eff["precision"] = str(opts.get("precision", "int8")).lower()
        vp = opts.get("vae_path")
        eff["vae_path"] = str(Path(vp).expanduser().resolve()) if vp else ""
        eff["max_batch_size"] = int(opts.get("max_batch_size", 4))
    elif kind == "stable_audio3":
        t5_dir = opts.get("t5_model_path")
        eff["t5_model_path"] = str(Path(t5_dir).expanduser().resolve()) if t5_dir else ""
        eff["max_batch_size"] = int(opts.get("max_batch_size", 4))
    elif kind == "zonos3":
        eff["experts_format"] = str(opts.get("experts_format", "auto"))
        eff["max_streams"] = int(opts.get("max_streams", 8))
    elif kind == "fish_realtime":
        atd_dir = opts.get("atd_model_path")
        eff["atd_model_path"] = str(Path(atd_dir).expanduser().resolve()) if atd_dir else ""
        eff["load_atd"] = bool(opts.get("load_atd", bool(atd_dir)))
        eff["max_streams"] = int(opts.get("max_streams", 4))
        eff["max_seq_len"] = int(opts.get("max_seq_len", 16384))
        eff["s2pro_model_id"] = str(opts.get("s2pro_model_id") or "fishaudio/s2-pro")
        eff["atd_session_ttl_s"] = float(opts.get("atd_session_ttl_s", 300.0))
    elif kind == "haru":
        eff["max_sessions"] = int(opts.get("max_sessions", 8))
        eff["max_seq_len"] = int(opts.get("max_seq_len", 8192))
    else:
        eff["raw_options"] = opts
    return json.dumps(eff, sort_keys=True)


def build_runner_factory(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    *,
    default_cache_dir: Path | None = None,
    stamp: Callable[[str], None] = lambda _m: None,
) -> Callable[[], ManagedModelRunner]:
    """Create a lazy `ManagedModelRunner` loader bound to `supervisor`."""
    kind = spec.kind.lower()
    opts = dict(spec.options)
    raw_cache = opts.get("cache_dir")
    cache_dir = Path(raw_cache) if raw_cache else default_cache_dir
    capture_graphs = bool(opts.get("cuda_graphs", True))

    def _factory() -> ManagedModelRunner:
        if kind == "drama3":
            from .models.drama3 import Drama3ModelRunner

            shared_dac = _shared_modded_dac_for(supervisor, spec.model_path / "codec.pth", cache_dir=cache_dir)
            runner = Drama3ModelRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 16)),
                max_seq_len=int(opts.get("max_seq_len", 4096)),
                cache_dir=cache_dir,
                shared_codec=shared_dac,
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )
            if "prefix_cache_entries" in opts:
                runner.prefix_cache_entries = max(0, int(opts["prefix_cache_entries"]))
            return runner

        if kind == "moss":
            from .models.moss import MossModelRunner

            return MossModelRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 8)),
                max_context_tokens=int(opts["max_context_tokens"]) if opts.get("max_context_tokens") else None,
                initial_kv_pages=int(opts.get("initial_kv_pages", 256)),
                audio_cache_entries=int(opts.get("audio_cache_entries", 16)),
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )

        if kind == "s2pro":
            from .models.s2pro import S2ProModelRunner

            shared_dac = _shared_modded_dac_for(supervisor, spec.model_path / "codec.pth", cache_dir=cache_dir)
            return S2ProModelRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 16)),
                max_seq_len=int(opts.get("max_seq_len", 8192)),
                initial_kv_pages=int(opts.get("initial_kv_pages", 192)),
                prefix_cache_entries=int(opts.get("prefix_cache_entries", 16)),
                cache_dir=cache_dir,
                shared_codec=shared_dac,
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )

        if kind == "qwen_voice":
            from .models.qwen_voice import QwenVoiceDesignRunner  # type: ignore[import-not-found]

            return QwenVoiceDesignRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 16)),
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )

        if kind == "qwen_aligner":
            from .models.qwen_aligner import QwenForcedAlignerRunner

            return QwenForcedAlignerRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_batch_size=int(opts.get("max_batch_size", 16)),
                stamp=stamp,
            )

        if kind == "qwen_asr":
            from .models.qwen_asr import QwenASRModelRunner

            return QwenASRModelRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 16)),
                max_context_tokens=int(opts.get("max_context_tokens", 8192)),
                initial_kv_pages=int(opts.get("initial_kv_pages", 256)),
                start_worker=True,
                stamp=stamp,
            )

        if kind == "cohere_transcribe":
            from .models.cohere_transcribe import CohereTranscribeRunner

            return CohereTranscribeRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_batch_size=int(opts.get("max_batch_size", 8)),
                stamp=stamp,
            )

        if kind == "hymt2":
            from .models.hymt2 import HyMT2ModelRunner

            return HyMT2ModelRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 16)),
                max_context_tokens=int(opts.get("max_context_tokens", 4096)),
                initial_kv_pages=int(opts.get("initial_kv_pages", 256)),
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )

        if kind == "depth_pro2":
            from .models.geometry import DepthPro2Runner

            return DepthPro2Runner.load(
                spec.model_path,
                focal_path=opts.get("focal_path"),
                preset=str(opts.get("preset", "depthpro2-l")),
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "moge3":
            from .models.geometry import MoGe3Runner

            return MoGe3Runner.load(
                spec.model_path,
                preset=str(opts.get("preset", "moge3-vitg")),
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "kandinsky_imagesr":
            from .models.kandinsky_imagesr import KandinskyImageSRRunner

            return KandinskyImageSRRunner.load(
                spec.model_path,
                vae_path=opts.get("vae_path"),
                precision=str(opts.get("precision", "int8")),
                model_id=spec.model_id,
                device=supervisor.device,
                max_batch_size=int(opts.get("max_batch_size", 4)),
                stamp=stamp,
            )

        if kind == "wespeaker":
            from .models.wespeaker import WeSpeakerRunner

            return WeSpeakerRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "voice_isolator":
            from .models.voice_isolator import VoiceIsolatorRunner

            return VoiceIsolatorRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "nemotron_diar":
            from .models.nemotron_diar import NemotronDiarizationRunner

            return NemotronDiarizationRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "nemotron_transcribe":
            from .models.nemotron_transcribe import NemotronTranscribeRunner

            return NemotronTranscribeRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "sr_corrnet":
            from .models.sr_corrnet import SRCorrNetRunner

            return SRCorrNetRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "unlimited_svg":
            from .models.unlimited_svg import UnlimitedSVGRunner

            return UnlimitedSVGRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                stamp=stamp,
            )

        if kind == "stable_audio3":
            from .models.stable_audio3 import StableAudio3Runner  # type: ignore[import-not-found]

            t5_dir = opts.get("t5_model_path")
            return StableAudio3Runner.load(
                spec.model_path,
                t5_model_dir=Path(t5_dir) if t5_dir else None,
                model_id=spec.model_id,
                device=supervisor.device,
                max_batch_size=int(opts.get("max_batch_size", 4)),
                stamp=stamp,
            )

        if kind == "zonos3":
            from .models.zonos3 import Zonos3SmallRunner  # type: ignore[import-not-found]

            return Zonos3SmallRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                experts_format=str(opts.get("experts_format", "auto")),
                max_streams=int(opts.get("max_streams", 8)),
                cache_dir=cache_dir,
                capture_graphs=capture_graphs,
                start_worker=True,
                stamp=stamp,
            )

        if kind == "fish_realtime":
            from .models.fish_realtime import FishRealtimeRunner  # type: ignore[import-not-found]

            atd_dir = opts.get("atd_model_path")
            s2_model_id = str(opts.get("s2pro_model_id") or "fishaudio/s2-pro")
            return FishRealtimeRunner.load(
                spec.model_path,
                atd_model_dir=Path(atd_dir) if atd_dir else None,
                load_atd=bool(opts.get("load_atd", bool(atd_dir))),
                model_id=spec.model_id,
                device=supervisor.device,
                max_streams=int(opts.get("max_streams", 4)),
                max_seq_len=int(opts.get("max_seq_len", 16384)),
                atd_session_ttl_s=float(opts.get("atd_session_ttl_s", 300.0)),
                supervisor=supervisor,
                s2pro_model_id=s2_model_id,
                capture_graphs=capture_graphs,
                stamp=stamp,
            )

        if kind == "amphion_live":
            from .models.amphion_live import AmphionLiveRunner

            return AmphionLiveRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_sessions=int(opts.get("max_sessions", 4)),
                stamp=stamp,
            )

        if kind == "haru":
            from .models.haru import HaruDuplexRunner

            return HaruDuplexRunner.load(
                spec.model_path,
                model_id=spec.model_id,
                device=supervisor.device,
                max_sessions=int(opts.get("max_sessions", 8)),
                max_seq_len=int(opts.get("max_seq_len", 8192)),
                capture_graphs=capture_graphs,
                stamp=stamp,
            )

        raise ValueError(f"Unsupported model kind {kind!r} for {spec.model_id!r}")

    return _factory


def register_model_spec(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    *,
    default_cache_dir: Path | None = None,
    stamp: Callable[[str], None] = lambda _m: None,
) -> None:
    est = spec.estimated_footprint_mib or default_estimated_footprint_mib(spec.kind, spec.model_path)
    sig = effective_spec_signature(spec, default_cache_dir=default_cache_dir)
    factory = build_runner_factory(supervisor, spec, default_cache_dir=default_cache_dir, stamp=stamp)
    supervisor.register_factory(spec.model_id, factory, estimated_footprint_mib=est, spec_signature=sig)


__all__ = [
    "ModelSpec",
    "build_runner_factory",
    "default_estimated_footprint_mib",
    "effective_spec_signature",
    "hf_hub_dirs",
    "infer_model_kind",
    "is_complete_checkpoint_dir",
    "register_model_spec",
    "resolve_local_checkpoint_dir",
]
