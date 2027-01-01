"""Pure-filesystem checkpoint resolution and declarative model-kind registry (`h3_app.serve.registry`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .codecs.modded_dac import ModdedDACCodec
    from .memory import ManagedModelRunner, ModelSupervisor

_SINGLE_FILE_SUFFIXES = frozenset({".safetensors", ".pt", ".pth", ".bin", ".ckpt"})
_SINGLE_FILE_GLOBS = ("*.safetensors", "*.pt", "*.bin", "*.ckpt")


@dataclass
class ModelSpec:
    model_id: str
    kind: str
    model_path: Path
    estimated_footprint_mib: float = 4096.0
    options: dict[str, Any] = field(default_factory=dict)


RunnerLoader = Callable[
    ["ModelSupervisor", ModelSpec, Path | None, bool, Callable[[str], None]],
    "ManagedModelRunner",
]


@dataclass(frozen=True)
class ModelKindDescriptor:
    """Declarative specification for an `h3-serve` model runner kind."""

    kind: str
    aliases: tuple[str, ...] = ()
    allows_single_file: bool = False
    check_complete: Callable[[Path], bool] | None = None
    matches: Callable[[str, Path, dict[str, Any]], bool] = lambda _mid, _dir, _cfg: False
    estimate_footprint_mib: Callable[[Path], float] = lambda _dir: 8.0 * 1024.0
    signature_options: Callable[[dict[str, Any]], dict[str, Any]] = lambda opts: {"raw_options": opts}
    load_runner: RunnerLoader | None = None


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


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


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


def _has_config_and_safetensors(folder: Path) -> bool:
    return folder.is_dir() and (folder / "config.json").is_file() and _has_complete_safetensors(folder)


def _has_single_file_or_dir_weights(folder: Path) -> bool:
    if folder.is_file():
        return folder.suffix.lower() in _SINGLE_FILE_SUFFIXES
    if folder.is_dir():
        return any(any(folder.glob(pat)) for pat in _SINGLE_FILE_GLOBS)
    return False


def _has_fish_speech_bundle(folder: Path) -> bool:
    return (
        folder.is_dir()
        and all((folder / req).is_file() for req in ("config.json", "tokenizer.json", "codec.pth"))
        and _has_complete_safetensors(folder)
    )


def _has_zonos3_bundle(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    z_dir = folder / "zonos3" if (folder / "zonos3" / "config.json").is_file() else folder
    return (z_dir / "config.json").is_file() and (z_dir / "lm_dense.safetensors").is_file()


def _has_stable_audio3_bundle(folder: Path) -> bool:
    return (
        folder.is_dir()
        and ((folder / "model_config.json").is_file() or (folder / "config.json").is_file())
        and _has_complete_safetensors(folder)
    )


def _has_kandinsky3d_geo_bundle(folder: Path) -> bool:
    if not folder.is_dir() or not (folder / "model_index.json").is_file():
        return False
    return all(
        (folder / sub / "config.json").is_file() and _has_complete_safetensors(folder / sub)
        for sub in ("coarse_transformer", "coarse_vae", "transformer", "vae")
    )


def _has_kandinsky3d_tex_bundle(folder: Path) -> bool:
    if not folder.is_dir() or not (folder / "model_index.json").is_file():
        return False
    if (folder / "coarse_transformer").is_dir():
        return False
    return all(
        (folder / sub / "config.json").is_file() and _has_complete_safetensors(folder / sub)
        for sub in ("transformer", "vae")
    )


def _is_kandinsky3d_geo_dir(mdir: Path) -> bool:
    if not mdir.is_dir():
        return False
    idx = _read_json_dict(mdir / "model_index.json")
    cls_name = str(idx.get("_class_name") or "").lower()
    if "kandinsky3dgeometry" in cls_name:
        return True
    return (mdir / "coarse_transformer" / "config.json").is_file() and (mdir / "coarse_vae" / "config.json").is_file()


def _is_kandinsky3d_tex_dir(mdir: Path) -> bool:
    if not mdir.is_dir():
        return False
    idx = _read_json_dict(mdir / "model_index.json")
    cls_name = str(idx.get("_class_name") or "").lower()
    if "kandinsky3dtexture" in cls_name:
        return True
    tx_entry = idx.get("transformer")
    if isinstance(tx_entry, list) and any("kandinsky3dtexture" in str(x).lower() for x in tx_entry):
        return True
    return False


def _opt_path_str(raw: Any) -> str:
    return str(Path(raw).expanduser().resolve()) if raw else ""


def _shared_modded_dac_for(
    supervisor: ModelSupervisor,
    codec_pth: Path,
    *,
    cache_dir: Path | None,
    owner_id: str | None = None,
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
        from .codecs.modded_dac import load_modded_dac_codec

        return load_modded_dac_codec(codec_pth, supervisor.device, cache_dir=cache_dir)

    codec: ModdedDACCodec = supervisor.get_shared_asset(asset_key, _build, owner_id=owner_id)
    first_param = next(codec.parameters(), None)
    if first_param is not None and first_param.device != supervisor.device:
        codec.to(supervisor.device)
    return codec


# ---------------------------------------------------------------------------
# Per-Kind Runner Loaders & Footprint Estimators
# ---------------------------------------------------------------------------


def _estimate_drama3_mib(model_dir: Path) -> float:
    cfg = _read_json_dict(model_dir / "config.json")
    q = str((cfg.get("quantization_config") or {}).get("quant_method") or "").lower()
    return (38.5 if "fp8" in q else 28.5) * 1024.0


def _estimate_amphion_mib(model_dir: Path) -> float:
    low = str(model_dir).lower()
    if "9b" in low:
        return 22.0 * 1024.0
    if "4b" in low:
        return 11.0 * 1024.0
    return 5.0 * 1024.0


def _estimate_haru_mib(model_dir: Path) -> float:
    if "122b" in str(model_dir).lower():
        return 76.5 * 1024.0
    cfg = _read_json_dict(model_dir / "config.json")
    if "moe" in str((cfg.get("lm") or {}).get("model_type") or "").lower():
        return 76.5 * 1024.0
    return 10.0 * 1024.0


def _load_drama3(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.drama3 import Drama3ModelRunner

    opts = spec.options
    shared_dac = _shared_modded_dac_for(
        supervisor, spec.model_path / "codec.pth", cache_dir=cache_dir, owner_id=spec.model_id,
    )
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


def _load_moss(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.moss import MossModelRunner

    opts = spec.options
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


def _load_s2pro(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.s2pro import S2ProModelRunner

    opts = spec.options
    shared_dac = _shared_modded_dac_for(
        supervisor, spec.model_path / "codec.pth", cache_dir=cache_dir, owner_id=spec.model_id,
    )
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


def _load_qwen_voice(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.qwen_voice import QwenVoiceDesignRunner

    return QwenVoiceDesignRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_streams=int(spec.options.get("max_streams", 16)),
        capture_graphs=capture_graphs,
        start_worker=True,
        stamp=stamp,
    )


def _load_qwen_aligner(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.qwen_aligner import QwenForcedAlignerRunner

    return QwenForcedAlignerRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_batch_size=int(spec.options.get("max_batch_size", 16)),
        stamp=stamp,
    )


def _load_qwen_asr(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.qwen_asr import QwenASRModelRunner

    opts = spec.options
    return QwenASRModelRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_streams=int(opts.get("max_streams", 16)),
        max_context_tokens=int(opts.get("max_context_tokens", 8192)),
        initial_kv_pages=int(opts.get("initial_kv_pages", 256)),
        capture_graphs=capture_graphs,
        start_worker=True,
        stamp=stamp,
    )


def _load_cohere_transcribe(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.cohere_transcribe import CohereTranscribeRunner

    return CohereTranscribeRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        capture_graphs=capture_graphs,
        max_batch_size=int(spec.options.get("max_batch_size", 8)),
        stamp=stamp,
    )


def _load_hymt2(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.hymt2 import HyMT2ModelRunner

    opts = spec.options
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


def _load_depth_pro2(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.geometry import DepthPro2Runner

    opts = spec.options
    return DepthPro2Runner.load(
        spec.model_path,
        focal_path=opts.get("focal_path"),
        preset=str(opts.get("preset", "depthpro2-l")),
        model_id=spec.model_id,
        device=supervisor.device,
        stamp=stamp,
    )


def _load_moge3(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.geometry import MoGe3Runner

    return MoGe3Runner.load(
        spec.model_path,
        preset=str(spec.options.get("preset", "moge3-vitg")),
        model_id=spec.model_id,
        device=supervisor.device,
        stamp=stamp,
    )


def _load_kandinsky_imagesr(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.kandinsky_imagesr import KandinskyImageSRRunner

    opts = spec.options
    return KandinskyImageSRRunner.load(
        spec.model_path,
        vae_path=opts.get("vae_path"),
        precision=str(opts.get("precision", "int8")),
        model_id=spec.model_id,
        device=supervisor.device,
        max_batch_size=int(opts.get("max_batch_size", 4)),
        stamp=stamp,
    )


def _load_kandinsky3d_geo(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.kandinsky3d import Kandinsky3DGeometryRunner

    opts = spec.options
    return Kandinsky3DGeometryRunner.load(
        spec.model_path,
        dino_path=opts.get("dino_path"),
        rmbg_path=opts.get("rmbg_path"),
        placement=str(opts.get("placement", "auto")),
        dtype=str(opts.get("dtype", "float16")),
        dit_flash_backend=opts.get("dit_flash_backend"),
        vae_flash_backend=opts.get("vae_flash_backend"),
        model_id=spec.model_id,
        device=supervisor.device,
        stamp=stamp,
    )


def _load_kandinsky3d_tex(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.kandinsky3d import Kandinsky3DTextureRunner

    opts = spec.options
    return Kandinsky3DTextureRunner.load(
        spec.model_path,
        offload=str(opts.get("offload", "auto")),
        blender_path=opts.get("blender_path"),
        renderer=str(opts.get("renderer", "auto")),
        rmbg_path=opts.get("rmbg_path"),
        uv_resolution=int(opts["uv_resolution"]) if opts.get("uv_resolution") else None,
        render_resolution=int(opts["render_resolution"]) if opts.get("render_resolution") else None,
        model_id=spec.model_id,
        device=supervisor.device,
        stamp=stamp,
    )


def _load_sam31(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.sam31 import SAM31Runner

    opts = spec.options
    return SAM31Runner.load(
        spec.model_path,
        bpe_path=opts.get("bpe_path"),
        model_id=spec.model_id,
        device=supervisor.device,
        stamp=stamp,
    )


def _load_unlimited_svg(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.unlimited_svg import UnlimitedSVGRunner

    return UnlimitedSVGRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        capture_graphs=capture_graphs,
        stamp=stamp,
    )


def _load_simple_runner(module_name: str, class_name: str, *, supports_graphs: bool = False) -> RunnerLoader:
    def _loader(
        supervisor: ModelSupervisor,
        spec: ModelSpec,
        _cache_dir: Path | None,
        capture_graphs: bool,
        stamp: Callable[[str], None],
    ) -> ManagedModelRunner:
        import importlib

        mod = importlib.import_module(f".models.{module_name}", package=__package__)
        cls = getattr(mod, class_name)
        return cls.load(
            spec.model_path,
            model_id=spec.model_id,
            device=supervisor.device,
            stamp=stamp,
            **({"capture_graphs": capture_graphs} if supports_graphs else {}),
        )

    return _loader


def _load_stable_audio3(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    _capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.stable_audio3 import StableAudio3Runner

    opts = spec.options
    t5_dir = opts.get("t5_model_path")
    return StableAudio3Runner.load(
        spec.model_path,
        t5_model_dir=Path(t5_dir) if t5_dir else None,
        model_id=spec.model_id,
        device=supervisor.device,
        max_batch_size=int(opts.get("max_batch_size", 4)),
        stamp=stamp,
    )


def _load_zonos3(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.zonos3 import Zonos3SmallRunner

    opts = spec.options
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


def _load_fish_realtime(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.fish_realtime import FishRealtimeRunner

    opts = spec.options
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


def _load_amphion_live(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.amphion_live import AmphionLiveRunner

    opts = spec.options
    return AmphionLiveRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_sessions=int(opts.get("max_sessions", 4)),
        encoder_dir=opts.get("encoder_path"),
        talker_dir=opts.get("talker_path"),
        supervisor=supervisor,
        s2pro_model_id=str(opts.get("s2pro_model_id") or "fishaudio/s2-pro"),
        capture_graphs=capture_graphs,
        stamp=stamp,
    )


def _load_haru(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.haru import HaruDuplexRunner

    opts = spec.options
    return HaruDuplexRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_sessions=int(opts.get("max_sessions", 8)),
        max_seq_len=int(opts.get("max_seq_len", 8192)),
        capture_graphs=capture_graphs,
        stamp=stamp,
    )


def _has_minicpm_o_bundle(folder: Path) -> bool:
    if not _has_config_and_safetensors(folder):
        return False
    return (
        (folder / "assets" / "token2wav_causal_vocoder" / "flow.pt").is_file()
        or (folder / "assets" / "token2wav" / "flow.pt").is_file()
    )


def _estimate_minicpm_o_mib(mdir: Path | None) -> float:
    if mdir is not None:
        cfg = _read_json_dict(mdir / "config.json")
        if "nvfp4" in mdir.name.lower() or cfg.get("quantization_config") or (mdir / "hf_quant_config.json").is_file():
            return 29.5 * 1024.0
    return 76.0 * 1024.0


def _load_minicpm_o(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    _cache_dir: Path | None,
    capture_graphs: bool,
    stamp: Callable[[str], None],
) -> ManagedModelRunner:
    from .models.minicpm_o import MiniCPMOmniRunner

    opts = spec.options
    stamp("Loading MiniCPM-o 5.5 weights & zero-ONNX Token2wav")
    return MiniCPMOmniRunner.load(
        spec.model_path,
        model_id=spec.model_id,
        device=supervisor.device,
        max_sessions=int(opts.get("max_sessions", 4)),
        max_seq_len=int(opts.get("max_seq_len", 16384)),
        load_vision=bool(opts.get("load_vision", True)),
        load_tts=bool(opts.get("load_tts", True)),
        n_timesteps=int(opts.get("n_timesteps", 10)),
        capture_graphs=capture_graphs,
    )


# ---------------------------------------------------------------------------
# Declarative Model Kind Catalog (ordered by inference specificity)
# ---------------------------------------------------------------------------

MODEL_KIND_DESCRIPTORS: tuple[ModelKindDescriptor, ...] = (
    ModelKindDescriptor(
        kind="depth_pro2",
        aliases=("depthpro2", "depth-pro-2"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: "depthpro2" in mid or "depth_pro_2" in mid or "depthpro2" in str(mdir).lower(),
        estimate_footprint_mib=lambda _dir: 1.6 * 1024.0,
        signature_options=lambda opts: {
            "preset": str(opts.get("preset", "depthpro2-l")),
            "focal_path": _opt_path_str(opts.get("focal_path")),
        },
        load_runner=_load_depth_pro2,
    ),
    ModelKindDescriptor(
        kind="moge3",
        aliases=("moge3", "moge-3", "moge3-vitg"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: "moge3" in mid or "moge-3" in mid or "moge_3" in str(mdir).lower(),
        estimate_footprint_mib=lambda _dir: 2.2 * 1024.0,
        signature_options=lambda opts: {"preset": str(opts.get("preset", "moge3-vitg"))},
        load_runner=_load_moge3,
    ),
    ModelKindDescriptor(
        kind="kandinsky_imagesr",
        aliases=(
            "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
            "kandinskylab/Kandinsky-ImageSR-2.0",
            "kandinsky-imagesr-flash",
            "kandinsky-imagesr-4b",
            "kandinsky-imagesr",
        ),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: (
            ("kandinsky" in mid and ("imagesr" in mid or "image_sr" in mid))
            or "kandinsky_imagesr" in str(mdir).lower()
            or "kandinsky-imagesr" in str(mdir).lower()
        ),
        estimate_footprint_mib=lambda mdir: (
            (3.2 if "w4a8" in str(mdir).lower() else 4.5 if "int8" in str(mdir).lower() else 6.0)
            if "flash" in str(mdir).lower()
            else (3.8 if "w4a8" in str(mdir).lower() else 5.5 if "int8" in str(mdir).lower() else 9.5)
        ) * 1024.0,
        signature_options=lambda opts: {
            "precision": str(opts.get("precision", "int8")).lower(),
            "vae_path": _opt_path_str(opts.get("vae_path")),
            "max_batch_size": int(opts.get("max_batch_size", 4)),
        },
        load_runner=_load_kandinsky_imagesr,
    ),
    ModelKindDescriptor(
        kind="kandinsky3d_geo",
        aliases=(
            "ai-forever/Kandinsky3D-geo",
            "kandinsky3d-geo",
            "kandinsky3d-geometry",
        ),
        check_complete=_has_kandinsky3d_geo_bundle,
        matches=lambda mid, mdir, _cfg: (
            "kandinsky3d-geo" in mid
            or "kandinsky3d_geo" in mid
            or "kandinsky3d-geometry" in mid
            or "kandinsky3d-geo" in str(mdir).lower()
            or _is_kandinsky3d_geo_dir(mdir)
        ),
        estimate_footprint_mib=lambda _dir: 18.0 * 1024.0,
        signature_options=lambda opts: {
            "dino_path": _opt_path_str(opts.get("dino_path")),
            "rmbg_path": _opt_path_str(opts.get("rmbg_path")),
            "placement": str(opts.get("placement", "auto")).lower(),
            "dtype": str(opts.get("dtype", "float16")).lower(),
            "dit_flash_backend": str(opts.get("dit_flash_backend") or "").lower(),
            "vae_flash_backend": str(opts.get("vae_flash_backend") or "").lower(),
        },
        load_runner=_load_kandinsky3d_geo,
    ),
    ModelKindDescriptor(
        kind="kandinsky3d_tex",
        aliases=(
            "ai-forever/Kandinsky3D-tex",
            "kandinsky3d-tex",
            "kandinsky3d-texture",
        ),
        check_complete=_has_kandinsky3d_tex_bundle,
        matches=lambda mid, mdir, _cfg: (
            "kandinsky3d-tex" in mid
            or "kandinsky3d_tex" in mid
            or "kandinsky3d-texture" in mid
            or "kandinsky3d-tex" in str(mdir).lower()
            or _is_kandinsky3d_tex_dir(mdir)
        ),
        estimate_footprint_mib=lambda _dir: 24.0 * 1024.0,
        signature_options=lambda opts: {
            "offload": str(opts.get("offload", "auto")).lower(),
            "blender_path": _opt_path_str(opts.get("blender_path")),
            "renderer": str(opts.get("renderer", "auto")).lower(),
            "rmbg_path": _opt_path_str(opts.get("rmbg_path")),
            "uv_resolution": int(opts["uv_resolution"]) if opts.get("uv_resolution") else None,
            "render_resolution": int(opts["render_resolution"]) if opts.get("render_resolution") else None,
        },
        load_runner=_load_kandinsky3d_tex,
    ),
    ModelKindDescriptor(
        kind="sam31",
        aliases=("Comfy-Org/sam3.1", "sam3.1", "sam31", "sam3.1-multiplex"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: (
            "sam3.1" in mid
            or "sam31" in mid
            or "sam3.1" in str(mdir).lower()
            or "sam31" in str(mdir).lower()
        ),
        estimate_footprint_mib=lambda _dir: 1.8 * 1024.0,
        signature_options=lambda opts: {
            "bpe_path": _opt_path_str(opts.get("bpe_path")),
        },
        load_runner=_load_sam31,
    ),
    ModelKindDescriptor(
        kind="wespeaker",
        aliases=("pyannote/wespeaker-voxceleb-resnet34-LM", "wespeaker"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: "wespeaker" in mid or "wespeaker" in str(mdir).lower(),
        estimate_footprint_mib=lambda _dir: 0.25 * 1024.0,
        load_runner=_load_simple_runner("wespeaker", "WeSpeakerRunner"),
    ),
    ModelKindDescriptor(
        kind="voice_isolator",
        aliases=("inworld/voice-isolator-v1.5", "voice-isolator"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: (
            "voice-isolator" in mid or "voice_isolator" in mid or "voice-isolator" in str(mdir).lower()
        ),
        estimate_footprint_mib=lambda _dir: 1.2 * 1024.0,
        load_runner=_load_simple_runner("voice_isolator", "VoiceIsolatorRunner"),
    ),
    ModelKindDescriptor(
        kind="sr_corrnet",
        aliases=("shinuh/sr-corrnet-ss-1ch-wsj-fix-2spk", "sr-corrnet"),
        allows_single_file=True,
        check_complete=_has_single_file_or_dir_weights,
        matches=lambda mid, mdir, _cfg: "sr-corrnet" in mid or "sr_corrnet" in mid or "corrnet" in str(mdir).lower(),
        estimate_footprint_mib=lambda _dir: 0.6 * 1024.0,
        load_runner=_load_simple_runner("sr_corrnet", "SRCorrNetRunner"),
    ),
    ModelKindDescriptor(
        kind="zonos3",
        aliases=("zonos3-small", "Zyphra/ZONOS3-Small"),
        check_complete=_has_zonos3_bundle,
        matches=lambda mid, mdir, _cfg: (
            (mdir / "zonos3" / "lm_dense.safetensors").is_file()
            or (mdir / "lm_dense.safetensors").is_file()
            or "zonos3" in mid
        ),
        estimate_footprint_mib=lambda _dir: 45.0 * 1024.0,
        signature_options=lambda opts: {
            "experts_format": str(opts.get("experts_format", "auto")),
            "max_streams": int(opts.get("max_streams", 8)),
        },
        load_runner=_load_zonos3,
    ),
    ModelKindDescriptor(
        kind="stable_audio3",
        aliases=("stabilityai/stable-audio-3-medium", "stable-audio-3-medium"),
        check_complete=_has_stable_audio3_bundle,
        matches=lambda mid, mdir, _cfg: (mdir / "model_config.json").is_file() or "stable-audio" in mid,
        estimate_footprint_mib=lambda _dir: 8.0 * 1024.0,
        signature_options=lambda opts: {
            "t5_model_path": _opt_path_str(opts.get("t5_model_path")),
            "max_batch_size": int(opts.get("max_batch_size", 4)),
        },
        load_runner=_load_stable_audio3,
    ),
    ModelKindDescriptor(
        kind="nemotron_diar",
        aliases=("nvidia/Nemotron-3-Diarization", "nemotron-3-diarization", "nemotron-diar"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: (
            str(cfg.get("model_type") or "").lower() == "nemotron3_diarization"
            or "nemotron-3-diarization" in mid
            or "nemotron_diar" in mid
        ),
        estimate_footprint_mib=lambda _dir: 1.0 * 1024.0,
        load_runner=_load_simple_runner("nemotron_diar", "NemotronDiarizationRunner"),
    ),
    ModelKindDescriptor(
        kind="nemotron_transcribe",
        aliases=(
            "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
            "nemotron-3.5-transcribe",
            "nemotron-transcribe",
        ),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, mdir, cfg: (
            "nemotron-3.5-transcribe" in mid
            or "nemotron_transcribe" in mid
            or (cfg.get("prompt_format") == "nemotron3p5" and "perception" in cfg)
            or (mdir / "perception.safetensors").is_file()
        ),
        estimate_footprint_mib=lambda _dir: 24.0 * 1024.0,
        load_runner=_load_simple_runner("nemotron_transcribe", "NemotronTranscribeRunner", supports_graphs=True),
    ),
    ModelKindDescriptor(
        kind="unlimited_svg",
        aliases=("baidu/Unlimited-SVG", "unlimited-svg"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, mdir, cfg: (
            "unlimitedsvgforcausallm" in [str(a).lower() for a in (cfg.get("architectures") or ())]
            or "unlimited-svg" in mid
            or "unlimited_svg" in mid
            or (str(cfg.get("model_type") or "").lower() == "deepseek_vl_v2" and "svg" in str(mdir).lower())
        ),
        estimate_footprint_mib=lambda _dir: 8.5 * 1024.0,
        load_runner=_load_unlimited_svg,
    ),
    ModelKindDescriptor(
        kind="cohere_transcribe",
        aliases=("CohereLabs/cohere-transcribe-2.0", "cohere-transcribe-2.0", "cohere-transcribe"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: (
            str(cfg.get("model_type") or "").lower() == "cohere_asr_v2"
            or "cohere-transcribe" in mid
            or "cohere_transcribe" in mid
        ),
        estimate_footprint_mib=lambda _dir: 6.0 * 1024.0,
        signature_options=lambda opts: {"max_batch_size": int(opts.get("max_batch_size", 8))},
        load_runner=_load_cohere_transcribe,
    ),
    ModelKindDescriptor(
        kind="qwen_aligner",
        aliases=("Qwen/Qwen3-ForcedAligner-0.6B", "qwen3-forced-aligner", "qwen-aligner"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: (
            "forced_aligner" in str((cfg.get("thinker_config") or {}).get("model_type") or "").lower()
            or "forcedaligner" in mid
            or "forced-aligner" in mid
            or "timestamp_token_id" in cfg
        ),
        estimate_footprint_mib=lambda _dir: 2.2 * 1024.0,
        signature_options=lambda opts: {"max_batch_size": int(opts.get("max_batch_size", 16))},
        load_runner=_load_qwen_aligner,
    ),
    ModelKindDescriptor(
        kind="qwen_asr",
        aliases=("Qwen/Qwen3-ASR-1.7B", "qwen3-asr-1.7b", "qwen3-asr"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: (
            str(cfg.get("model_type") or "").lower() == "qwen3_asr"
            or str((cfg.get("thinker_config") or {}).get("model_type") or "").lower() == "qwen3_asr"
            or "qwen3-asr" in mid
            or "qwen3_asr" in mid
        ),
        estimate_footprint_mib=lambda _dir: 5.0 * 1024.0,
        signature_options=lambda opts: {
            "max_streams": int(opts.get("max_streams", 16)),
            "max_context_tokens": int(opts.get("max_context_tokens", 8192)),
            "initial_kv_pages": int(opts.get("initial_kv_pages", 256)),
        },
        load_runner=_load_qwen_asr,
    ),
    ModelKindDescriptor(
        kind="hymt2",
        aliases=("tencent/Hy-MT2-1.8B", "hy-mt2-1.8b", "hymt2"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: (
            str(cfg.get("model_type") or "").lower() == "hunyuan_v1_dense" or "hy-mt" in mid or "hymt" in mid
        ),
        estimate_footprint_mib=lambda _dir: 4.5 * 1024.0,
        signature_options=lambda opts: {
            "max_streams": int(opts.get("max_streams", 16)),
            "max_context_tokens": int(opts.get("max_context_tokens", 4096)),
            "initial_kv_pages": int(opts.get("initial_kv_pages", 256)),
        },
        load_runner=_load_hymt2,
    ),
    ModelKindDescriptor(
        kind="s2pro",
        aliases=("fishaudio/s2-pro",),
        check_complete=_has_fish_speech_bundle,
        matches=lambda mid, _mdir, cfg: (
            str(cfg.get("model_type") or "").lower() == "fish_qwen3_omni" or "s2-pro" in mid or "s2_pro" in mid
        ),
        estimate_footprint_mib=lambda _dir: 11.5 * 1024.0,
        signature_options=lambda opts: {
            "max_streams": int(opts.get("max_streams", 16)),
            "max_seq_len": int(opts.get("max_seq_len", 8192)),
            "initial_kv_pages": int(opts.get("initial_kv_pages", 192)),
            "prefix_cache_entries": int(opts.get("prefix_cache_entries", 16)),
        },
        load_runner=_load_s2pro,
    ),
    ModelKindDescriptor(
        kind="drama3",
        aliases=("fishaudio/drama-3", "drama-3"),
        check_complete=_has_fish_speech_bundle,
        matches=lambda mid, mdir, cfg: (
            "drama-3" in mid
            or "drama3" in mid
            or ((mdir / "codec.pth").is_file() and str(cfg.get("model_type") or "").lower() != "fish_qwen3_omni")
        ),
        estimate_footprint_mib=_estimate_drama3_mib,
        signature_options=lambda opts: {
            "max_streams": int(opts.get("max_streams", 16)),
            "max_seq_len": int(opts.get("max_seq_len", 4096)),
            "prefix_cache_entries": max(0, int(opts.get("prefix_cache_entries", 8))),
        },
        load_runner=_load_drama3,
    ),
    ModelKindDescriptor(
        kind="moss",
        aliases=("OpenMOSS-Team/MOSS-Transcribe-Diarize", "moss-transcribe"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: "moss" in mid or "whisper_encoder" in json.dumps(cfg)[:4000],
        estimate_footprint_mib=lambda _dir: 4.5 * 1024.0,
        signature_options=lambda opts: {
            "max_streams": int(opts.get("max_streams", 8)),
            "max_context_tokens": int(opts["max_context_tokens"]) if opts.get("max_context_tokens") else None,
            "initial_kv_pages": int(opts.get("initial_kv_pages", 256)),
            "audio_cache_entries": int(opts.get("audio_cache_entries", 16)),
        },
        load_runner=_load_moss,
    ),
    ModelKindDescriptor(
        kind="qwen_voice",
        aliases=("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen-voicedesign"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, mdir, cfg: (
            "qwen3_tts" in str(cfg.get("model_type") or "").lower()
            or "voicedesign" in mid
            or (mdir / "speech_tokenizer").is_dir()
        ),
        estimate_footprint_mib=lambda _dir: 4.8 * 1024.0,
        signature_options=lambda opts: {"max_streams": int(opts.get("max_streams", 16))},
        load_runner=_load_qwen_voice,
    ),
    ModelKindDescriptor(
        kind="minicpm_o",
        aliases=(
            "Xylolabs/MiniCPM-o-5_5-NVFP4",
            "prithivMLmods/MiniCPM-o-5_5-NVFP4",
            "tuevuong/MiniCPM-o-5.5-NVFP4",
            "openbmb/MiniCPM-o-5_5",
            "minicpm-o-5.5",
            "minicpm-o",
            "minicpmo",
        ),
        check_complete=_has_minicpm_o_bundle,
        matches=lambda mid, _mdir, cfg: (
            "minicpm-o" in mid
            or "minicpm_o" in mid
            or "minicpmo" in mid
            or str(cfg.get("model_type") or "").lower() == "minicpmo"
        ),
        estimate_footprint_mib=_estimate_minicpm_o_mib,
        signature_options=lambda opts: {
            "max_sessions": int(opts.get("max_sessions", 4)),
            "max_seq_len": int(opts.get("max_seq_len", 16384)),
            "load_vision": bool(opts.get("load_vision", True)),
            "load_tts": bool(opts.get("load_tts", True)),
            "n_timesteps": int(opts.get("n_timesteps", 10)),
        },
        load_runner=_load_minicpm_o,
    ),
    ModelKindDescriptor(
        kind="haru",
        aliases=(),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, cfg: "haru" in mid or "vibevoice" in str(cfg.get("model_type") or "").lower(),
        estimate_footprint_mib=_estimate_haru_mib,
        signature_options=lambda opts: {
            "max_sessions": int(opts.get("max_sessions", 8)),
            "max_seq_len": int(opts.get("max_seq_len", 8192)),
        },
        load_runner=_load_haru,
    ),
    ModelKindDescriptor(
        kind="amphion_live",
        aliases=("AmphionLive/AmphionLive-1.0-9B", "amphion-live", "amphionlive"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, mdir, cfg: (
            "amphionlive" in mid
            or "amphion-live" in mid
            or "amphion_live" in mid
            or (mdir / "duplex_config.json").is_file()
            or str(cfg.get("model_type") or "").lower() == "qwen3_5_text"
        ),
        estimate_footprint_mib=_estimate_amphion_mib,
        signature_options=lambda opts: {
            "max_sessions": int(opts.get("max_sessions", 4)),
            "encoder_path": _opt_path_str(opts.get("encoder_path")),
            "talker_path": _opt_path_str(opts.get("talker_path")),
            "s2pro_model_id": str(opts.get("s2pro_model_id") or "fishaudio/s2-pro"),
        },
        load_runner=_load_amphion_live,
    ),
    ModelKindDescriptor(
        kind="fish_realtime",
        aliases=("fishaudio/realtime1-mini-thinker", "prithivMLmods/realtime1-mini-thinker-NVFP4"),
        check_complete=_has_config_and_safetensors,
        matches=lambda mid, _mdir, _cfg: "realtime1" in mid or "fish_realtime" in mid,
        estimate_footprint_mib=lambda mdir: (
            26.5 * 1024.0
            if mdir is not None and (
                "nvfp4" in mdir.name.lower() or _read_json_dict(mdir / "config.json").get("quantization_config")
            )
            else 70.0 * 1024.0
        ),
        signature_options=lambda opts: {
            "atd_model_path": _opt_path_str(opts.get("atd_model_path")),
            "load_atd": bool(opts.get("load_atd", bool(opts.get("atd_model_path")))),
            "max_streams": int(opts.get("max_streams", 4)),
            "max_seq_len": int(opts.get("max_seq_len", 16384)),
            "s2pro_model_id": str(opts.get("s2pro_model_id") or "fishaudio/s2-pro"),
            "atd_session_ttl_s": float(opts.get("atd_session_ttl_s", 300.0)),
        },
        load_runner=_load_fish_realtime,
    ),
)

MODEL_KINDS: dict[str, ModelKindDescriptor] = {desc.kind: desc for desc in MODEL_KIND_DESCRIPTORS}
KIND_ALIASES: dict[str, tuple[str, ...]] = {desc.kind: desc.aliases for desc in MODEL_KIND_DESCRIPTORS if desc.aliases}


def kind_aliases(kind: str) -> tuple[str, ...]:
    desc = MODEL_KINDS.get(kind.strip().lower())
    return desc.aliases if desc is not None else ()


def kind_allows_single_file(kind: str) -> bool:
    desc = MODEL_KINDS.get(kind.strip().lower())
    return bool(desc is not None and desc.allows_single_file)


def is_complete_checkpoint_dir(folder: Path, kind: str = "") -> bool:
    k = kind.strip().lower()
    desc = MODEL_KINDS.get(k)
    if desc is not None and desc.check_complete is not None:
        return desc.check_complete(folder)
    return _has_config_and_safetensors(folder)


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


def resolve_checkpoint_target(
    raw_path: str | Path,
    *,
    kind: str = "",
    extra_roots: tuple[Path, ...] = (),
) -> Path | None:
    """Resolve `raw_path` via local/HF snapshot lookup or fallback to an existing local directory/single-file."""
    resolved = resolve_local_checkpoint_dir(raw_path, kind=kind, extra_roots=extra_roots)
    if resolved is not None:
        return resolved
    p = Path(str(raw_path)).expanduser()
    if p.is_dir() or (kind_allows_single_file(kind) and p.is_file()):
        return p.resolve()
    return None


def infer_model_kind(model_id: str, model_dir: Path) -> str:
    mid = model_id.lower()
    cfg = _read_json_dict(model_dir / "config.json") if model_dir.is_dir() else {}
    for desc in MODEL_KIND_DESCRIPTORS:
        if desc.matches(mid, model_dir, cfg):
            return desc.kind
    raise ValueError(f"Could not infer h3-serve model kind for {model_id!r} at {model_dir}")


def default_estimated_footprint_mib(kind: str, model_dir: Path) -> float:
    desc = MODEL_KINDS.get(kind.strip().lower())
    if desc is None:
        return 8.0 * 1024.0
    return desc.estimate_footprint_mib(model_dir)


def effective_spec_signature(spec: ModelSpec, *, default_cache_dir: Path | None = None) -> str:
    """Return a canonical JSON fingerprint of all effective load-time options for `spec`."""
    kind = spec.kind.lower()
    opts = dict(spec.options)
    raw_cache = opts.get("cache_dir")
    cache_dir = (
        Path(raw_cache).expanduser().resolve()
        if raw_cache
        else (default_cache_dir.resolve() if default_cache_dir else None)
    )
    eff: dict[str, Any] = {
        "kind": kind,
        "model_path": str(spec.model_path.expanduser().resolve()),
        "cache_dir": str(cache_dir) if cache_dir is not None else "",
        "cuda_graphs": bool(opts.get("cuda_graphs", True)),
    }
    if opts.get("max_kv_pages"):
        eff["max_kv_pages"] = int(opts["max_kv_pages"])
    desc = MODEL_KINDS.get(kind)
    if desc is not None:
        eff.update(desc.signature_options(opts))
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
    from .kernels import HAS_TRITON

    capture_graphs = bool(opts.get("cuda_graphs", True)) and HAS_TRITON
    normalized_spec = ModelSpec(
        model_id=spec.model_id,
        kind=kind,
        model_path=spec.model_path,
        estimated_footprint_mib=spec.estimated_footprint_mib,
        options=opts,
    )

    def _factory() -> ManagedModelRunner:
        desc = MODEL_KINDS.get(kind)
        if desc is None or desc.load_runner is None:
            raise ValueError(f"Unsupported model kind {kind!r} for {spec.model_id!r}")
        return desc.load_runner(supervisor, normalized_spec, cache_dir, capture_graphs, stamp)

    return _factory


def register_model_spec(
    supervisor: ModelSupervisor,
    spec: ModelSpec,
    *,
    default_cache_dir: Path | None = None,
    stamp: Callable[[str], None] = lambda _m: None,
    reconfigure: bool = False,
) -> None:
    est = spec.estimated_footprint_mib or default_estimated_footprint_mib(spec.kind, spec.model_path)
    sig = effective_spec_signature(spec, default_cache_dir=default_cache_dir)
    factory = build_runner_factory(supervisor, spec, default_cache_dir=default_cache_dir, stamp=stamp)
    supervisor.register_factory(
        spec.model_id, factory, estimated_footprint_mib=est, spec_signature=sig, reconfigure=reconfigure,
    )


__all__ = [
    "KIND_ALIASES",
    "MODEL_KINDS",
    "MODEL_KIND_DESCRIPTORS",
    "ModelKindDescriptor",
    "ModelSpec",
    "build_runner_factory",
    "default_estimated_footprint_mib",
    "effective_spec_signature",
    "hf_hub_dirs",
    "infer_model_kind",
    "is_complete_checkpoint_dir",
    "kind_aliases",
    "kind_allows_single_file",
    "register_model_spec",
    "resolve_checkpoint_target",
    "resolve_local_checkpoint_dir",
]
