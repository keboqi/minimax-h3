#!/usr/bin/env python3
"""Download and prepare default models while the app starts; run_h3.sh launches it in the background.

Groups (``--groups``, comma separated):
  h3          MiniMax H3 tab's default Video workflow
  drama3      Drama 3: SGLang-Omni environment and checkpoint and the default ASR
              (Qwen VoiceDesign and Stable Audio 3 are small; they download on first use)
  qwen_image  Qwen Image 2.1 tab's default preset
  haru        Podcast (Haru): vLLM-Omni (haru_vllm) environment and Haru checkpoint
  zonos3      ZONOS3-Small: shared vLLM-Omni (RTX PRO 6000 / Blackwell / Ampere) or
              native zonos3-serve (H100/H200 or RTX PRO 6000 NVFP4) environment and ZONOS3-Small checkpoint
  basalt      Local LLM (Basalt): Basalt binary + server venv and selected Qwen4 NVFP4 pack

Every step is optional: a failure is reported and the step that needs the model
downloads it on first use as before. Downloads share the model manifest lock with
the app, so an on-demand download waits for an overlapping background one.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

GROUPS = ("h3", "drama3", "qwen_image", "haru", "zonos3", "basalt")
DEFAULT_GROUPS = ("h3",)
OFF_VALUES = {"", "0", "none", "off", "false", "no"}


def log(message: str) -> None:
    print(f"[h3-prepare] {message}", flush=True)


def parse_groups(value: str) -> tuple[str, ...]:
    if value.strip().lower() in OFF_VALUES:
        return ()
    groups = []
    for name in value.replace(" ", ",").split(","):
        name = name.strip().lower().replace("-", "_")
        name = {
            "minimax_h3": "h3",
            "qwen": "qwen_image",
            "drama": "drama3",
            "podcast": "haru",
            "zonos3_small": "zonos3",
            "zonos": "zonos3",
            "llm": "basalt",
        }.get(name, name)
        if not name:
            continue
        if name == "all":
            return GROUPS
        if name not in GROUPS:
            raise argparse.ArgumentTypeError(
                f"unknown model group {name!r}; choose from {', '.join(GROUPS)}, all or none")
        if name not in groups:
            groups.append(name)
    return tuple(groups)


def h3_model_keys() -> tuple[str, ...]:
    """The files the MiniMax H3 tab's default Text to video run loads."""
    from h3_app.catalog import RECAVSR_OPTIONS, TURBO_SETTINGS, UI_DEFAULTS
    from h3_app.policy import h3_latent_upscaler_settings
    from h3_app.resources import resolve_decoders
    from h3_app.settings import GenerationRequest, resolve_settings
    from h3_app.workflows.recavsr import recavsr_model_keys
    from h3_models import H3_TEXT_ENCODER_CHOICES, PROFILE_LABELS, PROFILE_MODEL_KEYS

    defaults = resolve_settings(GenerationRequest.from_values(UI_DEFAULTS)).effective
    profile_key = next(key for key, label in PROFILE_LABELS.items() if label == defaults.model_profile)
    keys = [
        PROFILE_MODEL_KEYS[profile_key][0],
        H3_TEXT_ENCODER_CHOICES[defaults.sampling.text_encoder],
        "audio_vae",
    ]
    decoders = resolve_decoders(
        defaults.output.result_format, defaults.output.image_vae,
        use_trt_vae=defaults.use_trt_vae, use_int8_vae=defaults.use_int8_vae,
        use_lynnreal_vae=defaults.use_lynnreal_vae, use_sol_vae=defaults.use_sol_vae,
        use_crisp_vae=defaults.use_crisp_vae,
        video_encoder=defaults.video_encoder,
        lightvae_decoder=defaults.lightvae_decoder,
    )
    keys.extend(decoders.optional_model_keys)
    if decoders.video_decoder in {"official", "lightvae_lite", "lightvae_int8"} or defaults.finishing.face_refine:
        keys.append("video_vae")
    turbo = TURBO_SETTINGS.get(defaults.sampling.turbo_variant)
    if defaults.generation_mode == "Turbo" and turbo is not None and turbo.lora_attr:
        keys.append(turbo.lora_attr)
    if defaults.semantic_bridge and defaults.semantic_bridge_alpha:
        keys.append("semantic_bridge_v1")
    if defaults.finishing.latent_upscale:
        keys.append(h3_latent_upscaler_settings(UI_DEFAULTS["latent_upscaler_model"])[0])
    if defaults.finishing.face_refine:
        keys.append("face_yolov8m")
    if defaults.finishing.postprocess in RECAVSR_OPTIONS:
        keys.extend(recavsr_model_keys(defaults.finishing.postprocess))
    return tuple(dict.fromkeys(keys))


def qwen_image_model_keys() -> tuple[str, ...]:
    from h3_app.catalog import QWEN_IMAGE21_DEFAULTS
    from h3_app.model_service import qwen_image21_model_keys

    defaults = QWEN_IMAGE21_DEFAULTS
    return qwen_image21_model_keys(defaults["model"], defaults["text_encoder"], defaults["turbo_variant"])


def drama3_model_keys() -> tuple[str, ...]:
    from h3_app.drama3.serving.config import BACKEND_COMFYUI, load_drama3_settings
    from h3_app.workflows.drama3 import drama3_asr_model_keys, drama3_comfy_model_keys

    cfg = load_drama3_settings()
    keys = list(drama3_asr_model_keys())
    if cfg.backend == BACKEND_COMFYUI:
        keys.extend(drama3_comfy_model_keys(cfg.comfy_model))
    return tuple(dict.fromkeys(keys))


def basalt_model_keys() -> tuple[str, ...]:
    try:
        from h3_app.llm.config import load_llm_settings

        return (load_llm_settings().basalt_model,)
    except ImportError:
        from h3_models import BASALT_LLM_ALIASES, BASALT_LLM_MODELS, DEFAULT_BASALT_LLM_MODEL

        raw = str(os.environ.get("H3_BASALT_MODEL") or "").strip()
        if raw in BASALT_LLM_MODELS:
            return (raw,)
        low = raw.lower()
        for key, alias in BASALT_LLM_ALIASES.items():
            if low == alias.lower():
                return (key,)
        if "muse" in low or "glimmer" in low:
            return ("basalt_muse_glimmer_15_30b",)
        if "uncensored" in low or "delamain" in low or "benthecarman" in low:
            return ("basalt_qwen4_35b_uncensored",)
        if "official" in low or "jesdga" in low:
            return ("basalt_qwen4_35b_official",)
        return (DEFAULT_BASALT_LLM_MODEL,)


def sync_model_files(keys: tuple[str, ...], runtime) -> None:
    from h3_models import resolve_hf_token, route_to_ram, sync_models

    # With H3_RAM_MODELS_DIR set (Colab), the preloaded defaults go to RAM while it has room.
    route_to_ram(keys)
    sync_models(
        root=runtime.comfy_dir / "models",
        manifest_path=runtime.models_config.with_name("h3_model_manifest.json"),
        token=resolve_hf_token(),
        log_prefix="[h3-prepare]",
        model_keys=keys,
    )


def prepare_sglang(runtime, log_path: Path) -> None:
    from h3_app.drama3.serving import environment

    if os.name != "posix":
        raise RuntimeError("SGLang-Omni requires Linux")

    def run(command, **kwargs):
        with log_path.open("a", encoding="utf-8") as stream:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, **kwargs)

    log(f"SGLang-Omni environment: installing if needed (log: {log_path})")
    environment.prepare(environment.default_venv(runtime.script_dir), run=run, log=log)


def prepare_drama3_native_env(runtime) -> None:
    from h3_app.drama3.serving.native_server import NativeServerSettings, resolve_drama3_native_python

    if os.name != "posix":
        raise RuntimeError("Native drama3-serve requires Linux")
    settings = NativeServerSettings.from_environment(runtime)
    if settings.endpoint_url:
        log(f"Drama 3 (drama3-serve): using remote endpoint {settings.base_url if hasattr(settings, 'base_url') else settings.endpoint_url}")
        return
    py = resolve_drama3_native_python(runtime.script_dir, settings.data_dir, report=log)
    log(f"Drama 3 (drama3-serve) runtime ready: {py}")


def prepare_drama3_checkpoint(runtime) -> None:
    from h3_app.drama3.serving.config import BACKEND_DRAMA3_SERVE, load_drama3_settings
    from h3_app.drama3.serving.native_server import NativeServerSettings
    from h3_app.drama3.serving.server import ServerSettings, ensure_model
    from h3_models import resolve_hf_token

    cfg = load_drama3_settings()
    if cfg.backend == BACKEND_DRAMA3_SERVE:
        settings = NativeServerSettings.from_environment(runtime, checkpoint_override=cfg.native_checkpoint)
    else:
        settings = ServerSettings.from_environment(runtime)
    log(f"Drama 3 {settings.checkpoint} checkpoint ({settings.pin.repo}): checking")
    # With H3_RAM_MODELS_DIR set (Colab), the ~24–42 GB checkpoint goes to RAM while it has room.
    ensure_model(settings, token=resolve_hf_token(), log=log, ram=True)


def prepare_haru_vllm(runtime, log_path: Path) -> None:
    from h3_app.podcast import haru_serving

    if os.name != "posix":
        raise RuntimeError("vLLM-Omni (haru_vllm) requires Linux")
    log(f"vLLM-Omni (haru_vllm) environment: installing if needed (log: {log_path})")
    haru_serving.prepare_haru_vllm_env(runtime, log_path, report=log)


def prepare_haru_checkpoint(runtime) -> None:
    from h3_app.podcast import haru_serving
    from h3_app.podcast.schema import default_serving
    from h3_models import resolve_hf_token

    model_ref = default_serving()["model_path"]
    if Path(model_ref).is_dir():
        log(f"Haru checkpoint: already present at {model_ref}")
        return
    key = haru_serving.resolve_haru_checkpoint_key(model_ref)
    if key is None:
        raise ValueError(f"Unsupported Haru checkpoint for preload: {model_ref}")
    log(f"Haru {key} checkpoint: checking")
    # With H3_RAM_MODELS_DIR set (Colab), the Haru checkpoint goes to RAM while it has room.
    haru_serving.ensure_haru_checkpoint_local(
        key,
        runtime.comfy_dir / "models",
        token=resolve_hf_token(),
        log=log,
        ram=True,
    )


def prepare_amphionlive_env(runtime, log_path: Path) -> None:
    from h3_app.podcast import amphion_serving

    if os.name != "posix":
        raise RuntimeError("AmphionLive (amphion_live) requires Linux")
    log(f"AmphionLive environment: installing if needed (log: {log_path})")
    amphion_serving.prepare_amphionlive_env(runtime, log_path, report=log)


def prepare_amphionlive_checkpoint(runtime) -> None:
    from h3_app.podcast import amphion_serving
    from h3_app.podcast.schema import default_serving
    from h3_models import resolve_hf_token

    model_ref = default_serving()["model_path"]
    log(f"AmphionLive checkpoint ({model_ref}): checking")
    amphion_serving.ensure_amphion_assets_local(
        model_ref,
        runtime.comfy_dir / "models",
        token=resolve_hf_token(),
        log=log,
        ram=True,
    )


def prepare_fish_realtime_checkpoint(runtime) -> None:
    from h3_app.audio.serving.s2pro import S2ProSettings, ensure_s2pro_model
    from h3_app.podcast import fish_realtime_serving
    from h3_app.podcast.schema import default_serving
    from h3_models import resolve_hf_token

    token = resolve_hf_token()
    model_ref = default_serving()["model_path"]
    log(f"Fish Realtime1-Mini checkpoints ({model_ref} + ATD + S2-Pro): checking")
    fish_realtime_serving.ensure_fish_realtime_assets_local(
        model_ref,
        runtime.comfy_dir / "models",
        token=token,
        log=log,
        ram=True,
    )
    ensure_s2pro_model(S2ProSettings.from_environment(runtime), token=token, log=log, ram=True)


def prepare_zonos3_env(runtime, log_path: Path) -> None:
    from h3_app.audio.serving.config import BACKEND_VLLM_OMNI
    from h3_app.audio.serving.zonos3_client import Zonos3Server

    del log_path
    if os.name != "posix":
        raise RuntimeError("Local ZONOS3-Small serving requires Linux")
    server = Zonos3Server(runtime)
    if server.settings.is_remote:
        log(f"ZONOS3-Small: using remote endpoint {server.base_url}")
        return
    backend = server._effective_local_backend(log)
    if backend == BACKEND_VLLM_OMNI:
        log("ZONOS3-Small: preparing shared vLLM-Omni environment")
        server._ensure_vllm_venv(log)
    else:
        log("ZONOS3-Small: preparing native zonos3-serve (CuTe DSL) environment")
        server._ensure_venv(log)


def prepare_zonos3_checkpoint(runtime) -> None:
    from h3_app.audio.serving.config import BACKEND_VLLM_OMNI
    from h3_app.audio.serving.zonos3_client import Zonos3Server, ensure_zonos3_vllm_weights_local
    from h3_models import resolve_hf_token

    server = Zonos3Server(runtime)
    if server.settings.is_remote:
        log(f"ZONOS3-Small checkpoint: remote endpoint configured ({server.base_url}), skipping local download")
        return
    token = resolve_hf_token()
    backend = server._effective_local_backend(log)
    if backend == BACKEND_VLLM_OMNI:
        ensure_zonos3_vllm_weights_local(
            runtime,
            server.settings.resolved_vllm_model_id,
            hf_token=token,
            progress=log,
            ram=True,
        )
    else:
        from h3_app.audio.serving.zonos3_native import resolve_cached_native_dir

        precision = server.settings.precision
        artifact = server.settings.native_artifact
        if Path(artifact).is_dir():
            log(f"ZONOS3-Small: using local native artifact {artifact}")
            return
        cached_native = resolve_cached_native_dir(artifact, precision)
        if cached_native is not None:
            log(f"ZONOS3-Small ({artifact}, precision={precision}) checkpoint: ready at {cached_native}")
            return
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        hf_home = os.environ.get("HF_HOME", "").strip()
        extra_dl_kwargs = {}
        if hf_home.startswith("/tmp") and not (
            os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip() or os.environ.get("HF_HUB_CACHE", "").strip()
        ):
            persistent_hf = server.cache_dir / "hf_hub"
            persistent_hf.mkdir(parents=True, exist_ok=True)
            extra_dl_kwargs["cache_dir"] = str(persistent_hf)
        log(f"ZONOS3-Small ({artifact}, precision={precision}) checkpoint for zonos3-serve: checking")
        snapshot_download(
            repo_id=artifact,
            allow_patterns=[
                f"zonos3/{name}" for name in (
                    "config.json", "tokenizer.json", "manifest.json", "lm_dense.safetensors",
                    f"lm_experts_{precision}.safetensors", "refcomp.safetensors", "wave_encoder.safetensors",
                    "codec_decoder.safetensors", "codec_encoder.safetensors", "teacher.safetensors",
                )
            ],
            token=token or None,
            **extra_dl_kwargs,
        )


def prepare_basalt(runtime) -> None:
    from h3_app.llm import basalt as basalt_runtime
    from h3_app.llm.config import load_llm_settings

    settings = load_llm_settings()
    if settings.basalt_url:
        log(f"Basalt runtime: using remote endpoint {settings.basalt_url}")
        return
    basalt_runtime.prepare_basalt_runtime(runtime, binary_override=settings.basalt_bin, log=log)


def plan(groups: tuple[str, ...], runtime, log_dir: Path, *, files: bool = True,
         others: bool = True) -> list[tuple[str, object]]:
    """(label, callable) steps; the model-file steps share one parallel download.

    ``files`` and ``others`` select the model-file download and the remaining steps
    (environments and checkpoints): run_h3.sh starts the files before setup, with
    only huggingface_hub installed, and the rest once setup has built the app's env.
    """
    keys: list[str] = []
    labels: list[str] = []
    for group, label, key_source in (
        ("h3", "MiniMax H3", h3_model_keys),
        ("qwen_image", "Qwen Image 2.1", qwen_image_model_keys),
        ("drama3", "Drama 3 ASR", drama3_model_keys),
        ("basalt", "Local LLM (Basalt)", basalt_model_keys),
    ):
        if group in groups:
            keys += key_source()
            labels.append(label)
    steps: list[tuple[str, object]] = []
    if keys and files:
        unique = tuple(dict.fromkeys(keys))
        steps.append((f"{' + '.join(labels)} model files ({len(unique)})",
                      lambda: sync_model_files(unique, runtime)))
    if "drama3" in groups and others:
        from h3_app.drama3.serving.config import BACKEND_DRAMA3_SERVE, BACKEND_SGLANG, load_drama3_settings

        drama_backend = load_drama3_settings().backend
        if drama_backend == BACKEND_DRAMA3_SERVE:
            steps += [
                ("Drama 3 (drama3-serve) environment", lambda: prepare_drama3_native_env(runtime)),
                ("Drama 3 checkpoint", lambda: prepare_drama3_checkpoint(runtime)),
            ]
        elif drama_backend == BACKEND_SGLANG:
            sglang_log = log_dir / f"sglang_{time.strftime('%Y%m%d-%H%M%S')}.log"
            steps += [
                ("SGLang-Omni environment", lambda: prepare_sglang(runtime, sglang_log)),
                ("Drama 3 checkpoint", lambda: prepare_drama3_checkpoint(runtime)),
            ]
    shared_vllm_omni_queued = False
    if "haru" in groups and others:
        from h3_app.podcast.schema import default_serving

        serving = default_serving()
        if serving["backend"] == "amphion_live":
            if not serving["endpoint_url"]:
                amp_log = log_dir / f"amphionlive_{time.strftime('%Y%m%d-%H%M%S')}.log"
                steps.append(("AmphionLive environment", lambda: prepare_amphionlive_env(runtime, amp_log)))
            steps.append(("AmphionLive checkpoint & Talker", lambda: prepare_amphionlive_checkpoint(runtime)))
        elif serving["backend"] == "fish_realtime1_mini":
            if not serving["endpoint_url"]:
                sglang_log = log_dir / f"sglang_{time.strftime('%Y%m%d-%H%M%S')}.log"
                steps.append(("SGLang-Omni environment", lambda: prepare_sglang(runtime, sglang_log)))
            steps.append(("Fish Realtime1-Mini + S2-Pro checkpoints", lambda: prepare_fish_realtime_checkpoint(runtime)))
        else:
            if serving["backend"] == "haru_vllm" and not serving["endpoint_url"]:
                haru_log = log_dir / f"haru_vllm_{time.strftime('%Y%m%d-%H%M%S')}.log"
                steps.append(("vLLM-Omni (haru_vllm) environment", lambda: prepare_haru_vllm(runtime, haru_log)))
                shared_vllm_omni_queued = True
            steps.append(("Haru checkpoint", lambda: prepare_haru_checkpoint(runtime)))
    if "zonos3" in groups and others:
        from h3_app.audio.serving.config import BACKEND_VLLM_OMNI, load_zonos3_settings, recommended_local_backend

        z_cfg = load_zonos3_settings()
        if not z_cfg.is_remote:
            uses_shared_vllm = BACKEND_VLLM_OMNI in (
                z_cfg.backend, recommended_local_backend(z_cfg.precision, z_cfg.devices),
            )
            if not (uses_shared_vllm and shared_vllm_omni_queued):
                z_log = log_dir / f"zonos3_{time.strftime('%Y%m%d-%H%M%S')}.log"
                env_label = "vLLM-Omni (ZONOS3-Small) environment" if uses_shared_vllm else "ZONOS3-Small (zonos3-serve) environment"
                steps.append((env_label, lambda: prepare_zonos3_env(runtime, z_log)))
            steps.append(("ZONOS3-Small checkpoint", lambda: prepare_zonos3_checkpoint(runtime)))
    if "basalt" in groups and others:
        steps.append(("Basalt local LLM runtime", lambda: prepare_basalt(runtime)))
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", type=parse_groups, default=DEFAULT_GROUPS,
                        help="comma-separated groups: h3, drama3, qwen_image, haru, zonos3, basalt, all or none (default: h3)")
    parser.add_argument("--install-dir", type=Path, default=SCRIPT_DIR / "h3")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--files-only", action="store_true", help="only download the groups' model files")
    only.add_argument("--skip-files", action="store_true", help="everything but the model files")
    args = parser.parse_args(argv)
    if not args.groups:
        log("Model preparation off")
        return 0

    from h3_app.config import RuntimeConfig

    install_dir = args.install_dir.expanduser().resolve()
    env = dict(os.environ)
    env.setdefault("COMFY_DIR", str(install_dir / "ComfyUI"))
    env.setdefault("MODELS_CONFIG", str(install_dir / "h3_models.json"))
    runtime = RuntimeConfig.from_environment(SCRIPT_DIR, env)
    log_dir = install_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    steps = plan(args.groups, runtime, log_dir, files=not args.skip_files, others=not args.files_only)
    if not steps:
        return 0
    log(f"Preparing {', '.join(args.groups)} in the background: {'; '.join(label for label, _ in steps)}")
    started = time.monotonic()
    failed = []
    with ThreadPoolExecutor(max_workers=len(steps)) as pool:
        futures = {pool.submit(step): label for label, step in steps}
        for future in as_completed(futures):
            label = futures[future]
            try:
                future.result()
                log(f"Ready: {label}")
            except Exception as exc:
                reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
                failed.append(label)
                log(f"WARNING: {label} not prepared ({reason}); it downloads on first use instead")
    elapsed = time.monotonic() - started
    if failed:
        log(f"Finished in {elapsed:.0f}s; not prepared: {', '.join(failed)}")
        return 1
    log(f"All selected models ready after {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
