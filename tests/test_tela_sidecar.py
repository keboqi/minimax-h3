"""Unit tests for the Tela hybrid sidecar (RTX PRO 6000 MiniMax H3 backend)."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import inspect
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from h3_app import catalog, tela_sidecar
from h3_app.config import RuntimeConfig
from h3_app.generation.construct_graph import StoryboardGraph
from h3_app.generation.requests import H3Request
from h3_app.provenance import read_snapshot, write_snapshot
from h3_app.remake import EDIT, RemakeGraph, SWAP
import h3_models
import h3_requirements
from h3_ui import application as app
from tests.app_targets import owner
from tests.workflow_cases import MODELS


def _make_runtime(tmp_path: Path) -> RuntimeConfig:
    comfy = tmp_path / "h3" / "ComfyUI"
    (comfy / "models").mkdir(parents=True, exist_ok=True)
    return RuntimeConfig.from_environment(
        tmp_path,
        {
            "COMFY_DIR": str(comfy),
            "COMFY_URL": "http://127.0.0.1:8188",
            "GRADIO_OUTPUT_DIR": str(tmp_path / "gradio_out"),
            "MODELS_CONFIG": str(tmp_path / "h3" / "h3_models.json"),
        },
    )


def _default_h3_request(**overrides) -> H3Request:
    values = {
        **catalog.UI_DEFAULTS,
        "first_image": None,
        "last_image": None,
        "sol_step_off": 0.0,
        "sol_sink_tokens": 0,
        "upscale_resolution": catalog.DEFAULT_UPSCALE_RESOLUTION,
        "ltx25_model": h3_models.DEFAULT_LTX25_MODEL,
        **{f"ref_image_{i}": None for i in range(1, 10)},
        **{f"ref_video_{i}": None for i in range(1, 4)},
        **{f"ref_audio_{i}": None for i in range(1, 4)},
        **{f"fl2va_audio_{i}": None for i in range(1, 4)},
    }
    values.update(
        prompt="A cinematic close-up of a barista pouring latte art in warm morning light.",
        width=1408,
        height=768,
        duration=5,
        seed=42,
        use_crisp_vae=True,
        video_encoder="LightVAE Lite",
        postprocess="None",
        face_refine=False,
    )
    values.update(overrides)
    return H3Request.from_values(values)


def _fake_http_response(status_code: int = 200, payload: dict | None = None, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = json.dumps(payload) if payload is not None else content.decode("utf-8", errors="replace")
    resp.json.return_value = payload if payload is not None else {}
    resp.iter_content.return_value = [content] if content else []
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_official_fl2va_int8_catalog_and_tela_pins(tmp_path: Path) -> None:
    spec = h3_models.MODEL_SPECS["official_fl2va_int8"]
    assert spec.repo_id == "Comfy-Org/MiniMax-H3"
    assert spec.folder == "diffusion_models"
    assert spec.local_name == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert "official_fl2va_int8" in h3_models.LAZY_OPTIONAL_MODEL_KEYS
    assert "official_fl2va_int8" not in h3_models.PRELOAD_MODEL_KEYS

    assert h3_requirements.TELA_VERSION == "v0.6.4"
    assert h3_requirements.TELA_REF == "662091f9ee667718bb85e351c77022641d33adb6"
    assert h3_requirements.tela_release_url("linux-x86_64").endswith(
        "releases/download/v0.6.4/tela-linux-x86_64-cu134.tar.gz"
    )
    assert h3_requirements.tela_release_url("windows-x86_64").endswith(
        "releases/download/v0.6.4/tela-windows-x86_64-cu134.zip"
    )
    assert len(h3_requirements.tela_fingerprint("linux-x86_64", mode="source")) == 64

    # Verify the C++ RAII Grant patch applies cleanly and idempotently.
    http_cpp = tmp_path / "native" / "apps" / "tela" / "serve" / "http.cpp"
    http_cpp.parent.mkdir(parents=True, exist_ok=True)
    http_cpp.write_text(
        "void execute_render() {\n"
        "  if (est_ref_bytes > 0) {\n"
        "    try {\n"
        "      ref_grant = cuda::reserve_host_ram(est_ref_bytes);\n"
        "    } catch (const admission::Exhausted& ex) {\n"
        '      throw BadRequest(std::string("host RAM budget exceeded while loading request refs: ") + ex.what(), "refs");\n'
        "    }\n"
        "    ref_grant.back([&] { media = load_render_refs(eager_refs, job.frames, ref_fps); });\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    assert tela_sidecar.apply_tela_serve_ref_grant_patch(tmp_path) is True
    patched = http_cpp.read_text(encoding="utf-8")
    assert "LoadedRefs loaded = load_render_refs(eager_refs, job.frames, ref_fps);" in patched
    assert "pending.back([&] { media = std::move(loaded); });" in patched
    assert "ref_grant = std::move(pending);" in patched
    assert tela_sidecar.apply_tela_serve_ref_grant_patch(tmp_path) is False


def test_eligibility_matrix_routes_rtx_pro_6000_h3_and_falls_back_for_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.delenv("H3_TELA_BIN", raising=False)
    monkeypatch.delenv("H3_TELA_DIR", raising=False)

    # Eligible on RTX PRO 6000 (`default` profile) across T2VA, FL2VA, Ref2VA, and CUT Storyboard.
    base_env = {"H3_GPU_PROFILE": "default", "H3_TELA_ENABLED": "auto"}
    assert tela_sidecar.can_route_to_tela(_default_h3_request(), runtime, env=base_env)[0] is True
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(mode="First / last frame", first_image="a.png"),
            runtime,
            env=base_env,
        )[0]
        is True
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(mode="Reference media", ref_image_1="dog.png"),
            runtime,
            env=base_env,
        )[0]
        is True
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            storyboard=StoryboardGraph(output_prefix="storyboard/scene_01"),
            storyboard_outputs=None,
            env=base_env,
        )[0]
        is True
    )

    # Transparent ComfyUI fallbacks:
    for bad_profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
        ok, _ = tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            env={"H3_GPU_PROFILE": bad_profile, "H3_TELA_ENABLED": "auto"},
        )
        assert ok is False, bad_profile

    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            env={"H3_GPU_PROFILE": "default", "H3_TELA_ENABLED": "0"},
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(temporal_latent_upscale=True),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(latent_upscale_method=catalog.H3_REGENERATE_16),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(model_profile="10Eros v1.0"),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(text_encoder="Qwen3.5 9B INT8 ConvRot"),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(turbo_variant=catalog.LARRY_TURBO),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(mode="First / last frame", first_image="a.png", fl2va_audio_1="voice.wav"),
            runtime,
            env=base_env,
        )[0]
        is False
    )
    # Storyboard Opening / Start-fresh (`CUT`) scenes route to Tela even when `latent_output_prefix`
    # and `storyboard_outputs` are provided by `StoryboardHandlers._take()`.
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            storyboard=StoryboardGraph(output_prefix="storyboard/s1", latent_output_prefix="storyboard/s1"),
            storyboard_outputs={},
            env=base_env,
        )[0]
        is True
    )
    # Storyboard latent-only continuation without any video file falls back to ComfyUI,
    # whereas video-backed continuation (`continuation_video` or `tela_continuation_video`) routes to Tela!
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            storyboard=StoryboardGraph(
                output_prefix="storyboard/s2",
                latent_output_prefix="storyboard/s2",
                continuation_source="storyboard/s1_00001_.safetensors",
            ),
            storyboard_outputs={},
            env=base_env,
        )[0]
        is False
    )
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            storyboard=StoryboardGraph(
                output_prefix="storyboard/s2",
                latent_output_prefix="storyboard/s2",
                continuation_video="storyboard_tails/s1_tail.mp4",
                continuation_frames=39,
            ),
            storyboard_outputs={},
            env=base_env,
        )[0]
        is True
    )
    # Historical ComfyUI VAE flags and matching Stage-2 refine LoRAs auto-adapt on Tela instead of blocking.
    for legacy_overrides, expected_note in (
        ({"use_trt_vae": True, "use_crisp_vae": False}, "TensorRT VAE → Official INT8 Video VAE"),
        ({"use_lynnreal_vae": True, "use_crisp_vae": False}, "LynnReal INT8 VAE → Official INT8 Video VAE"),
        ({"lightvae_decoder": "lite", "use_crisp_vae": False}, "LightVAE decoder → Official INT8 Video VAE"),
        (
            {"latent_upscale_refine_lora": catalog.LIGHTX2V_FUSION_8STEP_FULL},
            "Quality base → Official INT8 ConvRot DiT",
        ),
    ):
        legacy_req = _default_h3_request(**legacy_overrides)
        routing_info = tela_sidecar.describe_h3_backend_routing(
            legacy_req,
            runtime,
            env=base_env,
        )
        assert routing_info["active_backend"] == "tela", legacy_overrides
        assert expected_note in routing_info["adaptations"], (legacy_overrides, routing_info)
        vae_key, _, vae_q = tela_sidecar.resolve_tela_video_vae_keys(legacy_req.output)
        assert (vae_key, vae_q) == ("video_vae_int8", "int8")
    remake = RemakeGraph(
        mode=SWAP,
        source_video="src.mp4",
        frames=121,
        pictures=("p1.png",),
        pins=(0,),
        held_frames=None,
        output_prefix="remake/out",
    )
    assert tela_sidecar.can_route_to_tela(
        _default_h3_request(latent_upscale=False), runtime, remake=remake, env=base_env
    )[0] is True
    assert tela_sidecar.can_route_to_tela(
        _default_h3_request(latent_upscale=True), runtime, remake=remake, env=base_env
    )[0] is True
    remake_held = RemakeGraph(
        mode=SWAP,
        source_video="src.mp4",
        frames=121,
        pictures=("p1.png",),
        pins=(0,),
        held_frames="held.mp4",
        output_prefix="remake/out",
    )
    assert tela_sidecar.can_route_to_tela(
        _default_h3_request(latent_upscale=False), runtime, remake=remake_held, env=base_env
    )[0] is True
    remake_long_pinned = RemakeGraph(
        mode=EDIT,
        source_video="src.mp4",
        frames=400,
        pictures=("p1.png",),
        pins=(0,),
        held_frames=None,
        output_prefix="remake/out",
    )
    assert tela_sidecar.can_route_to_tela(
        _default_h3_request(latent_upscale=False), runtime, remake=remake_long_pinned, env=base_env
    )[0] is False
    remake_long_unpinned = RemakeGraph(
        mode=EDIT,
        source_video="src.mp4",
        frames=400,
        pictures=("p1.png",),
        pins=(),
        held_frames=None,
        output_prefix="remake/out",
    )
    assert tela_sidecar.can_route_to_tela(
        _default_h3_request(latent_upscale=False), runtime, remake=remake_long_unpinned, env=base_env
    )[0] is True


def test_balanced_preset_uses_turbo_fusion_8step_and_builds_2stage_int8_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.setenv("H3_TELA_ENABLED", "1")
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    captured_plans: list[tela_sidecar.TelaRenderPlan] = []
    rendered_mp4 = runtime.output_dir / "h3" / "tela_fixture.mp4"
    rendered_mp4.parent.mkdir(parents=True, exist_ok=True)
    rendered_mp4.write_bytes(b"fake-mp4-bytes")

    def fake_render(plan, **kwargs):
        captured_plans.append(plan)
        if False:
            yield
        return rendered_mp4, "vid_pika_1", "tela_serve"

    fake_server = MagicMock()
    fake_server.render.side_effect = fake_render

    with ExitStack() as stack:
        stack.enter_context(patch.object(app, "_runtime_config", return_value=runtime))
        stack.enter_context(patch("h3_app.generation.h3.shared_tela_server", return_value=fake_server))
        stack.enter_context(patch("h3_app.tela_sidecar.has_encoder", return_value=True))
        returns = dict(
            load_model_config=MODELS,
            model_file_is_ready=True,
            ensure_h3_text_encoder=(MODELS.text_encoder, False),
            ensure_model_keys=False,
            ensure_base_video_vae=False,
            ensure_int8_video_vae=False,
            ensure_audio_vae=False,
            ensure_turbo_lora=False,
            ensure_h3_latent_upscaler_model=False,
            unload_prompt_rewriter=None,
            postprocess_video=rendered_mp4,
        )
        for name, val in returns.items():
            stack.enter_context(patch.object(owner(app, name), name, return_value=val))
        submit_mock = stack.enter_context(
            patch.object(app, "submit_prompt", side_effect=AssertionError("ComfyUI submit_prompt should not run"))
        )

        kwargs = {
            name: app.UI_DEFAULTS.get(name)
            for name, param in inspect.signature(app.generate).parameters.items()
            if param.default is inspect.Parameter.empty
        }
        kwargs.update(
            prompt="A golden eagle soaring above snowy peaks.",
            width=1408,
            height=768,
            duration=5,
            seed=777,
            use_crisp_vae=True,
            video_encoder="LightVAE Lite",
            latent_upscale=True,
            latent_upscaler_model="Quality (FP32)",
            latent_upscale_refine_steps=2,
            postprocess="None",
            progress=lambda *a, **kw: None,
        )
        with patch("h3_app.generation.h3.write_snapshot", wraps=write_snapshot) as save:
            updates = list(app.generate(**kwargs))
        save.assert_called_once()
        assert "unload_prompt_rewriter" not in fake_server.render.call_args.kwargs
        snap = read_snapshot(rendered_mp4)
        dense_updates = list(app.generate(**{**kwargs, "attention_mode": "Kitchen"}))
        assert "(Tela)" in dense_updates[-1].status

    assert not submit_mock.called
    plan, dense = captured_plans
    assert dense.server_key == plan.server_key
    assert not dense.spark_on
    assert [o for o in dense.http_video_payload()["options"] if o.startswith("spark")] == ["spark=off"]
    cli = dense.cli_render_command(fake_bin, rendered_mp4)
    assert cli[cli.index("--spark") + 1] == "off"
    assert "--spark-min-rows" not in cli
    assert read_snapshot(rendered_mp4)["settings"]["attention_mode"] == "Tela Dense FP4"

    assert plan.model_filename == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert plan.sampler == "euler"
    assert plan.steps == 8
    assert plan.cfg == 1.0
    assert (plan.stage1_width, plan.stage1_height) == (704, 384)
    assert (plan.output_width, plan.output_height) == (1408, 768)
    assert plan.frames == 124
    assert plan.loras == ("minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors:1:fold",)
    assert "shift=12/3" in plan.options
    assert not any(o.startswith("knots=") for o in plan.options)
    assert (
        "latent-upscaler=minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
        ":x2:denoise=0.8:steps=2:sampler=euler"
    ) in plan.options
    assert plan.server_key.dit_quant == "int8"
    assert plan.server_key.text_quant == "nvfp4a8"
    assert plan.server_key.vae_dec_quant == "int8"
    assert plan.server_key.video_vae == MODELS.video_vae_int8
    assert plan.server_key.attn_fp4 is True
    assert plan.spark_on
    assert "--spark" not in plan.server_key.cli_args()
    opts = plan.http_video_payload()["options"]
    assert "spark=on" in opts and "spark-min-rows=8192" in opts
    cli = plan.cli_render_command(fake_bin, rendered_mp4)
    assert cli.count("--spark") == 1 and cli[cli.index("--spark") + 1] == "on"
    assert cli[cli.index("--spark-min-rows") + 1] == "8192"
    assert (plan.server_key.video_codec, plan.server_key.video_preset) == ("h264_nvenc", "p4")
    assert "Completed" in updates[-1].status
    assert "(Tela)" in updates[-1].status

    assert snap["settings"]["attention_mode"] == "Tela Spark FP4"
    assert snap["backend"] == "tela"
    assert snap["backend_mode"] == "tela_serve"
    assert snap["sampling_profile"]["name"] == catalog.LIGHTX2V_FUSION_8STEP_FULL
    assert snap["sampling_profile"]["adapter"] == "minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors"


def test_2stage_ref2va_tela_serve_and_automatic_cli_fallback_on_ledger_gate_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    ref_img = tmp_path / "dog.png"
    ref_img.write_bytes(b"png")

    server_key = tela_sidecar.TelaServerKey(
        models_dir=str(runtime.comfy_dir / "models"),
        text_encoder="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
        video_vae_decode=None,
        audio_vae="minimax_h3_audio_vae_fp32.safetensors",
        dit_quant="int8",
        text_quant="nvfp4a8",
        vae_dec_quant="int8",
        attn_fp4=True,
        video_codec="h264_nvenc",
        video_preset="p4",
    )
    plan = tela_sidecar.TelaRenderPlan(
        server_key=server_key,
        model_filename="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        prompt="The dog in <Picture 1> barks happily.",
        stage1_width=704,
        stage1_height=384,
        output_width=1408,
        output_height=768,
        frames=124,
        seed=99,
        steps=6,
        cfg=1.0,
        sampler="lcm",
        loras=(
            "pika_h3_flex_ref2va_v1_bf16.safetensors:1:fold",
            "codecopsd_minimax_h3_ref2va.safetensors:1:ref",
        ),
        options=(
            "shift=12/3",
            "knots=1,0.972973,0.923077,0.8,0.571429,0.333333,0",
            "latent-upscaler=minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:x2:denoise=0.571429:steps=2:sampler=lcm",
            "ref-tokens=codec",
            "ref-vlm-drop=on",
        ),
        refs=(str(ref_img),),
        result_format="Video",
        is_two_stage_ref2va=True,
    )

    from h3_app.status import StageTimings

    # Case 1: Patched `tela serve` completes 2-stage Ref2VA directly over `/v1/videos`.
    srv = tela_sidecar.ManagedTelaServer(runtime, port=18192)
    monkeypatch.setattr(tela_sidecar, "prepare_tela_runtime", lambda *_a, **_kw: fake_bin)
    monkeypatch.setattr(srv, "health", lambda **_kw: {"ready": True})
    launch = MagicMock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(tela_sidecar.subprocess, "Popen", launch)
    monkeypatch.setattr(tela_sidecar, "release_comfy_vram_for_tela", lambda *_a, **_kw: None)

    srv._session = MagicMock()
    srv._session.post.return_value = _fake_http_response(202, {"id": "vid_ref_ok", "status": "queued"})
    srv._session.get.side_effect = [
        _fake_http_response(200, {"id": "vid_ref_ok", "status": "in_progress", "progress": 50}),
        _fake_http_response(200, {"id": "vid_ref_ok", "status": "completed", "progress": 100}),
        _fake_http_response(200, content=b"mp4-from-patched-serve"),
    ]
    srv._session.delete.return_value = _fake_http_response(200, {"deleted": True})

    def render(server, render_plan):
        updates = server.render(
            render_plan,
            started=0.0,
            timings=StageTimings("test", 0.0, "init"),
            progress=lambda *a, **kw: None,
        )
        try:
            while True:
                next(updates)
        except StopIteration as done:
            return done.value

    out_path, vid_id, mode = render(srv, plan)
    cmd = launch.call_args.args[0]
    assert cmd[cmd.index("--checkpoint") + 1] == plan.model_filename
    assert "--spark" not in cmd
    assert mode == "tela_serve"
    assert vid_id == "vid_ref_ok"
    assert out_path.read_bytes() == b"mp4-from-patched-serve"
    srv._session.delete.assert_called_once_with("http://127.0.0.1:18192/v1/videos/vid_ref_ok", timeout=5.0)

    # Case 2: Unpatched `tela serve` fails with `"cannot upgrade shared ledger gate"`,
    # triggering automatic VRAM release + `tela render` CLI subprocess fallback!
    srv2 = tela_sidecar.ManagedTelaServer(runtime, port=18193)
    monkeypatch.setattr(srv2, "ensure_started", lambda *_a, **_kw: fake_bin)
    free_called = []
    monkeypatch.setattr(srv2, "free_vram", lambda: (free_called.append(True) or True))
    srv2._session = MagicMock()
    srv2._session.post.return_value = _fake_http_response(202, {"id": "vid_ref_bug", "status": "queued"})
    srv2._session.get.return_value = _fake_http_response(
        200,
        {
            "id": "vid_ref_bug",
            "status": "failed",
            "error": {"code": "server_error", "message": "cannot upgrade shared ledger gate"},
        },
    )
    srv2._session.delete.return_value = _fake_http_response(200, {"deleted": True})

    captured_cli_cmd: list[str] = []

    class FakeCliPopen:
        def __init__(self, cmd, **kwargs):
            captured_cli_cmd.extend(cmd)
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"mp4-from-cli-fallback")
            self.returncode = 0
            self.pid = 43210
            kwargs["stdout"].write(b"progress\n" * 20000)

        def poll(self):
            return 0

    monkeypatch.setattr(tela_sidecar.subprocess, "Popen", FakeCliPopen)
    out_path2, vid_id2, mode2 = render(srv2, plan)
    assert mode2 == "tela_cli_fallback"
    assert vid_id2.startswith("tela_cli_")
    assert free_called == [True]
    assert out_path2.read_bytes() == b"mp4-from-cli-fallback"
    assert captured_cli_cmd[:4] == [str(fake_bin), "render", "--offline", "--preview"]
    assert "--checkpoint" in captured_cli_cmd
    assert "--ref" in captured_cli_cmd
    assert "codecopsd_minimax_h3_ref2va.safetensors:1:ref" in captured_cli_cmd

    # The same bug can be reported immediately, before the server assigns a job ID.
    srv2._session.post.return_value = _fake_http_response(500, {"error": "cannot upgrade shared ledger gate"})
    audio = tmp_path / "audio.mp3"
    convert = MagicMock(return_value=audio)
    monkeypatch.setattr(srv2, "_convert_video_to_mp3", convert)
    audio_out, _, audio_mode = render(srv2, replace(plan, result_format="Audio"))
    assert audio_out == audio
    assert audio_mode == "tela_cli_fallback"
    convert.assert_called_once()

    with pytest.raises(tela_sidecar.H3Error, match="rejected video request"):
        render(srv2, replace(plan, is_two_stage_ref2va=False))
    assert free_called == [True, True]

    srv._session.post.return_value = _fake_http_response(202, {})
    with pytest.raises(tela_sidecar.H3Error, match="without a video ID"):
        render(srv, plan)
    srv._session.post.return_value = _fake_http_response(202, {"id": "empty"})
    srv._session.get.side_effect = [
        _fake_http_response(200, {"status": "completed"}),
        _fake_http_response(200, content=b""),
    ]
    with pytest.raises(tela_sidecar.H3Error, match="empty video"):
        render(srv, plan)
    assert not list(runtime.output_dir.rglob("*.partial"))
    srv._session.delete.assert_called_with("http://127.0.0.1:18192/v1/videos/empty", timeout=5.0)
    launch.assert_called_once()
    launch.return_value.poll.return_value = 0
    srv.stop()


def test_exclusive_vram_handoff_no_coresidency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path)

    # 1. Before Tela runs, if ComfyUI holds Torch VRAM, the registered ComfyUI releaser is called.
    events: list[str] = []
    monkeypatch.setattr(tela_sidecar, "_COMFY_VRAM_RELEASER", lambda timeout: events.append("free_comfy"))
    monkeypatch.setattr(tela_sidecar, "comfy_enabled", lambda: True)
    monkeypatch.setattr(
        tela_sidecar.requests,
        "get",
        lambda url, timeout=2.0: _fake_http_response(
            200,
            {"devices": [{"type": "cuda", "torch_vram_total": 32 * 2**30}]},
        ),
    )
    tela_sidecar.release_comfy_vram_for_tela(
        runtime,
        unload_prompt_rewriter=lambda: events.append("unload_rewriter"),
    )
    assert events == ["unload_rewriter", "free_comfy"]

    # 2. Before `app.submit_prompt` submits any ComfyUI workflow, `tela_sidecar.free_tela_vram` runs first.
    handoff_order: list[str] = []
    with (
        patch.object(tela_sidecar, "free_tela_vram", side_effect=lambda: handoff_order.append("free_tela")),
        patch.object(app, "wait_for_comfy", side_effect=lambda: handoff_order.append("wait_comfy")),
        patch.object(
            app.ExecutionRunner,
            "submit",
            side_effect=lambda *a, **kw: (handoff_order.append("submit_comfy") or "prompt-1"),
        ),
    ):
        result = app.submit_prompt({"1": {"class_type": "NoOp", "inputs": {}}}, "client-1")
    assert result == "prompt-1"
    assert handoff_order == ["free_tela", "wait_comfy", "submit_comfy"]


def test_bundled_repo_archive_integrity_extraction_and_auto_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import tarfile

    repo_root = Path(__file__).resolve().parents[1]
    bundled = repo_root / h3_requirements.TELA_BUNDLED_ARCHIVE_RELPATH
    assert bundled.is_file(), f"Missing bundled Tela archive at {bundled}"
    size_bytes = bundled.stat().st_size
    assert 5 * 1024 * 1024 < size_bytes < 100 * 1024 * 1024, f"Unexpected archive size: {size_bytes}"
    actual_sha = hashlib.sha256(bundled.read_bytes()).hexdigest()
    assert actual_sha == h3_requirements.TELA_BUNDLED_ARCHIVE_SHA256

    with tarfile.open(bundled, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for required_member in (
            "tela/bin/tela",
            "tela/lib/libtela_w4a4.so",
            "tela/lib/libavcodec.so.59",
            "tela/lib/libavformat.so.59",
            "tela/lib/libavutil.so.57",
            "tela/BUILD_INFO.json",
        ):
            assert required_member in members, f"Missing {required_member} in bundled tarball"
        build_info_file = tf.extractfile("tela/BUILD_INFO.json")
        assert build_info_file is not None
        build_info = json.loads(build_info_file.read().decode("utf-8"))
        assert build_info["cuda_arch"] == "sm_120"
        assert build_info["patch_id"] == h3_requirements.TELA_PATCH_ID
        assert build_info["git_ref"] == h3_requirements.TELA_REF

    # Build a tiny synthetic tarball to test `prepare_tela_runtime` SHA-256 verification and extraction
    # across OSes without calling git/cmake or network urlopen.
    runtime = _make_runtime(tmp_path)
    mini_archive = tmp_path / "vendor" / "tela" / Path(h3_requirements.TELA_BUNDLED_ARCHIVE_RELPATH).name
    mini_archive.parent.mkdir(parents=True, exist_ok=True)
    bin_name = "tela.exe" if tela_sidecar.os.name == "nt" else "tela"
    with tarfile.open(mini_archive, "w:gz") as tf:
        payload = b"synthetic-tela-sm120-binary"
        info = tarfile.TarInfo(name=f"tela/bin/{bin_name}")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))
    mini_sha = hashlib.sha256(mini_archive.read_bytes()).hexdigest()

    monkeypatch.delenv("H3_TELA_BIN", raising=False)
    monkeypatch.delenv("H3_TELA_DIR", raising=False)
    monkeypatch.setenv("H3_TELA_BUNDLED_ARCHIVE", str(mini_archive))
    from h3_app import tela_install
    monkeypatch.setattr(tela_install, "bundled_tela_archive_is_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(tela_sidecar, "bundled_tela_archive_is_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        tela_sidecar.subprocess,
        "run",
        MagicMock(side_effect=AssertionError("git/cmake must not run when bundled archive is used")),
    )
    monkeypatch.setattr(
        tela_install,
        "urlopen",
        MagicMock(side_effect=AssertionError("urlopen must not run when bundled archive is used")),
    )

    # Tampered SHA-256 is rejected immediately.
    monkeypatch.setenv("H3_TELA_BUNDLED_SHA256", "f" * 64)
    with pytest.raises(tela_sidecar.H3Error, match="SHA-256 mismatch"):
        tela_sidecar.prepare_tela_runtime(runtime, force=True)

    # Matching SHA-256 extracts cleanly and writes the `"bundled"` readiness marker.
    monkeypatch.setenv("H3_TELA_BUNDLED_SHA256", mini_sha)
    installed_bin = tela_sidecar.prepare_tela_runtime(runtime, force=True)
    assert installed_bin.is_file()
    assert installed_bin.read_bytes() == b"synthetic-tela-sm120-binary"
    marker = installed_bin.parent.parent / h3_requirements.TELA_READY_MARKER
    assert marker.read_text(encoding="utf-8").strip() == h3_requirements.tela_fingerprint(
        "linux-x86_64", mode="bundled", archive_sha256=mini_sha
    )
    assert tela_sidecar.tela_install_is_ready(installed_bin.parent.parent) is True

    # Verify auto-routing enables from the bundled archive in production while staying isolated under pytest.
    runtime_unpacked = _make_runtime(tmp_path / "fresh_host")
    assert (
        tela_sidecar.tela_routing_enabled(
            runtime_unpacked,
            env={"H3_GPU_PROFILE": "default", "H3_TELA_ENABLED": "auto"},
        )[0]
        is False
    )
    ok_prod, reason_prod = tela_sidecar.tela_routing_enabled(
        runtime_unpacked,
        env={
            "H3_GPU_PROFILE": "default",
            "H3_TELA_ENABLED": "auto",
            "H3_TELA_ALLOW_BUNDLED_AUTO": "1",
        },
    )
    assert ok_prod is True
    assert "Bundled Tela sm_120" in reason_prod


def test_storyboard_fresh_and_continuing_scenes_run_on_tela_and_backend_mode_switches_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_app import storyboard as sb
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.storyboard.handlers import StoryboardHandlers, StoryboardServices
    from h3_ui.storyboard.page import install_storyboard_page

    monkeypatch.setattr(tela_sidecar, "_BACKEND_OVERRIDE_MEM", None)

    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.delenv("H3_TELA_ENABLED", raising=False)
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    first_png = tmp_path / "first.png"
    first_png.write_bytes(b"png")
    voice_wav = tmp_path / "voice.wav"
    voice_wav.write_bytes(b"wav")

    store = WorkspaceStore(tmp_path / "ws")
    monkeypatch.setattr(tela_sidecar.JOBS, "store", store)
    sb_service = sb.StoryboardService(store, lambda: runtime)
    defaults = sb.model.request_defaults()
    # Include historical ComfyUI VAE flag in board profile to verify smart auto-adaptation in Storyboard.
    legacy_profile = sb.model.make_profile(
        {**defaults, "use_trt_vae": True, "use_crisp_vae": False},
        defaults,
    )
    scene_voice = {
        **sb.model.new_scene("FL2VA Voice Shot", "Inside a quiet ramen shop.", seconds=5, link=sb.CUT, mode=sb.FRAMES),
        "first_image": str(first_png),
        "ref_audios": [str(voice_wav)],
    }
    board_id = sb_service.create(
        "owner-1",
        "Tela Storyboard",
        legacy_profile,
        scenes=[
            sb.model.new_scene("Opening Shot", "A neon street in the rain.", seconds=5, link=sb.CUT),
            sb.model.new_scene("Continuing Shot", "Camera pans up to the skyline.", seconds=5, link=sb.FLOW),
            scene_voice,
        ],
    )

    # 1. Verify board_payload routes BOTH Opening (CUT) and Continuing (FLOW) scenes to Tela,
    # and transparently explains why Scene 3 (FL2VA voice audio) falls back to ComfyUI.
    from h3_ui.storyboard.payload import board_payload

    board_doc = sb_service.load("owner-1", board_id)
    with (
        patch.object(tela_sidecar, "get_h3_backend_mode", wraps=tela_sidecar.get_h3_backend_mode) as mode,
        patch.object(tela_sidecar, "tela_hardware_available", wraps=tela_sidecar.tela_hardware_available) as probe,
    ):
        payload = board_payload(board_id, board_doc, runtime=runtime)
    mode.assert_called_once()
    probe.assert_called_once()
    assert payload["h3_backend"]["mode"] == "auto"
    assert payload["h3_backend"]["tela_scenes"] == 2
    assert payload["h3_backend"]["comfy_scenes"] == 1
    assert payload["h3_backend"]["fallback_reasons"] == [
        "FL2VA hybrid voice reference injection uses ComfyUI"
    ]
    assert payload["scenes"][0]["backend_routing"]["active_backend"] == "tela"
    assert "TensorRT VAE → Official INT8 Video VAE" in payload["scenes"][0]["backend_routing"]["adaptations"]
    assert payload["scenes"][1]["backend_routing"]["active_backend"] == "tela"
    assert (
        "Continues previous scene via Tela --extend (39f overlap)"
        in payload["scenes"][1]["backend_routing"]["adaptations"]
    )
    assert payload["scenes"][2]["backend_routing"]["active_backend"] == "comfyui"
    assert "FL2VA hybrid voice reference" in payload["scenes"][2]["backend_routing"]["reason"]

    # 2. Verify `StoryboardHandlers._take()` records Scene 1 (`CUT`) and Scene 2 (`FLOW`, 39f overlap)
    # on Tela with `prefix_frames=39`, `reencoded_source=True`, and `tela_continuation_video`.
    captured_graphs = []

    def fake_tela_generate_take(values, graph, outputs):
        captured_graphs.append(graph)
        out_mp4 = runtime.output_dir / f"{graph.output_prefix}_tela.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"fake-tela-storyboard-mp4")
        tail_mp4 = runtime.output_dir / f"{graph.output_prefix}_precut_tail.mp4"
        tail_mp4.write_bytes(b"fake-tela-tail-mp4")
        outputs["backend"] = "tela"
        outputs["latent"] = None
        outputs["tail"] = str(tail_mp4)
        yield tela_sidecar.GenerationUpdate(str(out_mp4), "Completed in 19.1s (Tela)")

    monkeypatch.setattr("h3_ui.storyboard.handlers.clip.video_frame_total", lambda _p: 124)
    monkeypatch.setattr(
        "h3_ui.storyboard.handlers.clip.cut_tail",
        lambda _src, dst, *, frames: (Path(dst).write_bytes(b"fake-tail") and Path(dst)),
    )

    sb_handlers = StoryboardHandlers(
        StoryboardServices(
            service=lambda: sb_service,
            generate_take=fake_tela_generate_take,
            request_defaults=sb.model.request_defaults,
            publish=lambda *_a, **_kw: None,
        )
    )
    scene_0_id = board_doc["scenes"][0]["id"]
    scene_1_id = board_doc["scenes"][1]["id"]
    msgs0 = list(sb_handlers._take("owner-1", board_id, scene_0_id, 1234))
    assert any("(Tela)" in m for m in msgs0)
    msgs1 = list(sb_handlers._take("owner-1", board_id, scene_1_id, 5678))
    assert any("(Tela)" in m for m in msgs1)

    updated_doc = sb_service.load("owner-1", board_id)
    take_0 = updated_doc["takes"][updated_doc["scenes"][0]["in_use"]]
    take_1 = updated_doc["takes"][updated_doc["scenes"][1]["in_use"]]
    assert take_0["backend"] == "tela"
    assert take_0["latent"] is None
    assert take_0["prefix_frames"] == 0
    assert take_1["backend"] == "tela"
    assert take_1["latent"] is None
    assert take_1["prefix_frames"] == 39
    assert take_1["reencoded_source"] is True
    assert captured_graphs[1].tela_continuation_video is not None
    assert Path(captured_graphs[1].tela_continuation_video).is_file()

    # Verify Tela render plan emits `--extend <video>:39:tail:soft` when 2-stage latent upscale is active,
    # and `--extend <video>:39:tail` when single-stage 39-frame continuation is active.
    ext_path, ext_overlap = tela_sidecar.resolve_storyboard_extend_video(captured_graphs[1], runtime)
    assert ext_overlap == 39
    assert ext_path.is_file()

    # 3. Test switching backend mode via `/storyboard/api/boards/{id}/h3-backend` (`auto` -> `tela` -> `comfyui`).
    api_app = FastAPI()
    install_owner_cookie(api_app, store)
    install_storyboard_page(api_app, sb_handlers, gpu=True)
    client = TestClient(api_app)
    boot_resp = client.get("/storyboard/api/boot")
    assert boot_resp.status_code == 200
    created_resp = client.post("/storyboard/api/boards", json={"name": "API Tela Board"})
    assert created_resp.status_code == 200
    owner_board_id = created_resp.json()["id"]
    scene_1_api_id = created_resp.json()["scenes"][0]["id"]
    s2_resp = client.post(f"/storyboard/api/boards/{owner_board_id}/scenes", json={"after": scene_1_api_id})
    assert s2_resp.status_code == 200
    scene_2_id = s2_resp.json()["scenes"][1]["id"]
    # Add a 3rd scene using FL2VA voice audio so strict `tela` mode has 2 Tela scenes + 1 ComfyUI-only scene.
    s3_resp = client.post(f"/storyboard/api/boards/{owner_board_id}/scenes", json={"after": scene_2_id})
    assert s3_resp.status_code == 200
    scene_3_id = s3_resp.json()["scenes"][2]["id"]
    client.patch(
        f"/storyboard/api/boards/{owner_board_id}/scenes/{scene_3_id}",
        json={"link": sb.CUT, "mode": sb.FRAMES, "prompt": "Voiceover shot"},
    )
    with voice_wav.open("rb") as fh:
        up_resp = client.post(
            f"/storyboard/api/boards/{owner_board_id}/scenes/{scene_3_id}/media/ref_audios",
            files=[("files", ("voice.wav", fh, "audio/wav"))],
        )
        assert up_resp.status_code == 200

    # Switch to strict `tela`: Scene 3 (FL2VA voice ref) becomes `blocked=True`, while Scenes 1 & 2 stay ready on Tela!
    strict_resp = client.post(f"/storyboard/api/boards/{owner_board_id}/h3-backend", json={"mode": "tela"})
    assert strict_resp.status_code == 200
    strict_data = strict_resp.json()
    assert strict_data["h3_backend"]["mode"] == "tela"
    assert strict_data["h3_backend"]["tela_scenes"] == 2
    assert strict_data["h3_backend"]["blocked_scenes"] == 1
    assert strict_data["scenes"][1]["backend_routing"]["blocked"] is False
    assert strict_data["scenes"][2]["backend_routing"]["blocked"] is True

    # Switch to `comfyui`: all 3 scenes route to ComfyUI with `blocked=False`.
    comfy_resp = client.post(f"/storyboard/api/boards/{owner_board_id}/h3-backend", json={"mode": "comfyui"})
    assert comfy_resp.status_code == 200
    comfy_data = comfy_resp.json()
    assert comfy_data["h3_backend"]["mode"] == "comfyui"
    assert comfy_data["h3_backend"]["tela_scenes"] == 0
    assert comfy_data["h3_backend"]["comfy_scenes"] == 3


def test_h3_page_exposes_transparent_backend_routing_and_live_mode_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.h3.handlers import H3Handlers, H3Services
    from h3_ui.h3.page import H3PageServices, install_h3_page

    monkeypatch.setattr(tela_sidecar, "_BACKEND_OVERRIDE_MEM", None)
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.delenv("H3_TELA_ENABLED", raising=False)
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    store = WorkspaceStore(tmp_path / "ws_h3")
    monkeypatch.setattr(tela_sidecar.JOBS, "store", store)
    handlers = H3Handlers(H3Services(runtime_config=lambda: runtime, generate=None, download_url=None))
    page_services = H3PageServices(
        root=lambda: tmp_path / "pages",
        resolve=handlers.resolve_request_settings,
        describe=handlers.describe_settings,
        enhance=lambda p, *a, **kw: (p, "ok"),
        runtime=lambda: runtime,
    )
    api_app = FastAPI()
    install_owner_cookie(api_app, store)
    install_h3_page(api_app, page_services, gpu=True)
    client = TestClient(api_app)

    boot = client.get("/h3/api/boot").json()
    assert boot["choices"]["h3_backend"] == [["Auto", "auto"], ["Tela", "tela"], ["ComfyUI", "comfyui"]]
    assert "supported" in boot["tela_capabilities"]
    assert "comfyui_only" in boot["tela_capabilities"]
    assert boot["state"]["backend_routing"]["mode"] == "auto"
    assert boot["state"]["backend_routing"]["active_backend"] == "tela"
    assert "Quality base → Official INT8 ConvRot DiT" in boot["state"]["backend_routing"]["adaptations"]

    # Selecting a ComfyUI-only base model (`10Eros v1.0`) in Auto mode transparently routes to ComfyUI.
    eros = client.post(
        "/h3/api/settings",
        json={"action": "model_profile", "changes": {"model_profile": "10Eros v1.0"}},
    ).json()["state"]
    assert eros["backend_routing"]["active_backend"] == "comfyui"
    assert "10Eros v1.0" in eros["backend_routing"]["reason"]
    assert eros["backend_routing"]["blocked"] is False

    # Switching to strict `Tela` mode marks readiness false with an actionable explanation.
    strict = client.post("/h3/api/backend", json={"mode": "tela"}).json()["state"]
    assert strict["backend_routing"]["mode"] == "tela"
    assert strict["backend_routing"]["blocked"] is True
    assert strict["readiness"]["ready"] is False
    assert "10Eros v1.0" in strict["readiness"]["message"]

    # Switching to `ComfyUI` mode clears the block.
    comfy = client.post("/h3/api/backend", json={"mode": "comfyui"}).json()["state"]
    assert comfy["backend_routing"]["mode"] == "comfyui"
    assert comfy["backend_routing"]["active_backend"] == "comfyui"
    assert comfy["backend_routing"]["blocked"] is False


def test_soundstage_video_slots_route_to_tela_and_preserve_backend_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from h3_app.soundstage.hyperframes import normalize_video_slot
    from h3_ui.soundstage.hyperframe_routes import (
        _h3_slot_request_and_context,
        soundstage_h3_routing_payload,
    )
    from h3_ui.soundstage.page_video import boot_payload

    monkeypatch.setattr(tela_sidecar, "_BACKEND_OVERRIDE_MEM", None)
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.delenv("H3_TELA_ENABLED", raising=False)
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    owner_h3_settings: dict[str, object] = {
        "preset": "Balanced",
        "use_trt_vae": True,
        "use_crisp_vae": False,
    }
    fake_export = SimpleNamespace(
        deps=SimpleNamespace(runtime_config=lambda: runtime, h3_defaults=None),
        h3_settings=lambda _owner: dict(owner_h3_settings),
    )

    req, run_ctx, _ = _h3_slot_request_and_context(
        "owner-ss",
        fake_export,
        prompt="B-roll aerial shot of harbor lights.",
        duration=5.0,
        width=1376,
        height=768,
    )
    assert req.media.mode == "Text to video"
    assert run_ctx == {"preset": "Balanced"}

    ss_routing = soundstage_h3_routing_payload("owner-ss", fake_export)
    assert ss_routing["mode"] == "auto"
    assert ss_routing["active_backend"] == "tela"
    assert ss_routing["blocked"] is False
    assert "Quality base → Official INT8 ConvRot DiT" in ss_routing["adaptations"]
    assert "TensorRT VAE → Official INT8 Video VAE" in ss_routing["adaptations"]
    assert [c["value"] for c in ss_routing["choices"]] == ["auto", "tela", "comfyui"]

    # When `/h3/` has a ComfyUI-only model (`10Eros v1.0`), Auto routes Soundstage slots to ComfyUI,
    # and strict `tela` mode marks `blocked=True`.
    owner_h3_settings["model_profile"] = "10Eros v1.0"
    ss_fallback = soundstage_h3_routing_payload("owner-ss", fake_export)
    assert ss_fallback["active_backend"] == "comfyui"
    assert "10Eros v1.0" in ss_fallback["reason"]

    tela_sidecar.set_h3_backend_mode("tela", runtime=runtime)
    ss_blocked = soundstage_h3_routing_payload("owner-ss", fake_export)
    assert ss_blocked["mode"] == "tela"
    assert ss_blocked["blocked"] is True

    # Normalized shot video slots preserve `backend="tela"` / `"comfyui"` provenance.
    norm_slot = normalize_video_slot(
        {"enabled": True, "state": "ready", "source": "generate", "backend": "tela", "media_file": "shot-1.mp4"}
    )
    assert norm_slot is not None
    assert norm_slot["backend"] == "tela"

    ss_boot = boot_payload([("GPT Image", "gpt_image")])
    assert [c["value"] for c in ss_boot["h3_backend_choices"]] == ["auto", "tela", "comfyui"]
    assert "supported" in ss_boot["tela_capabilities"]


def test_effective_execution_marks_actual_model_loras_and_overrides_in_h3_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.h3.handlers import H3Handlers, H3Services
    from h3_ui.h3.page import H3PageServices, install_h3_page

    monkeypatch.setattr(tela_sidecar, "_BACKEND_OVERRIDE_MEM", None)
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.delenv("H3_TELA_ENABLED", raising=False)
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    store = WorkspaceStore(tmp_path / "ws_h3_eff")
    monkeypatch.setattr(tela_sidecar.JOBS, "store", store)
    handlers = H3Handlers(H3Services(runtime_config=lambda: runtime, generate=None, download_url=None))
    page_services = H3PageServices(
        root=lambda: tmp_path / "pages",
        resolve=handlers.resolve_request_settings,
        describe=handlers.describe_settings,
        enhance=lambda p, *a, **kw: (p, "ok"),
        runtime=lambda: runtime,
    )
    api_app = FastAPI()
    install_owner_cookie(api_app, store)
    install_h3_page(api_app, page_services, gpu=True)
    client = TestClient(api_app)

    # 1. Default Balanced preset on Tela: exposes actual INT8 ConvRot model + Turbo Fusion 8-step LoRA + field overrides.
    boot_state = client.get("/h3/api/boot").json()["state"]
    eff = boot_state["backend_routing"]["effective"]
    assert eff["backend"] == "tela"
    assert eff["model_file"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert eff["model_overridden"] is True
    assert eff["turbo_overridden"] is False
    assert eff["steps"] == 8
    assert eff["sampler"] == "Euler"
    assert [l["file"] for l in eff["loras"]] == ["minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors"]
    assert eff["loras"][0]["overridden"] is False
    assert "model_profile" in eff["field_overrides"]
    assert "turbo_variant" not in eff["field_overrides"]
    assert "steps" not in eff["field_overrides"]
    assert "video_decoder" in eff["field_overrides"]
    assert "Official INT8 ConvRot" in boot_state["summary"]
    assert "minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors" in boot_state["summary"]

    # 2. Ref2VA with a visual reference on Balanced + Tela includes CodecOPSD Ref2VA LoRA.
    from h3_app.storyboard.model import request_defaults

    ref_vals = {
        **request_defaults(),
        "preset": "Balanced",
        "mode": "Reference media",
        "prompt": "A character from <Picture 1> walks down a street.",
        "ref_image_1": str(tmp_path / "ref.png"),
    }
    ref_req = H3Request.from_values(ref_vals)
    ref_routing = tela_sidecar.describe_h3_backend_routing(
        ref_req, runtime, requested_values=ref_vals
    )
    ref_eff = ref_routing["effective"]
    assert ref_eff["model_file"] == "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    assert [l["file"] for l in ref_eff["loras"]] == [
        "minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors",
        "codecopsd_minimax_h3_ref2va.safetensors",
    ]

    # 3. Switching backend to ComfyUI clears Tela overrides and reports the ComfyUI weights.
    comfy_state = client.post("/h3/api/backend", json={"mode": "comfyui"}).json()["state"]
    comfy_eff = comfy_state["backend_routing"]["effective"]
    assert comfy_eff["backend"] == "comfyui"
    assert comfy_eff["model_file"] == "minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors"
    assert comfy_eff["model_overridden"] is False
    assert comfy_eff["turbo_overridden"] is False
    assert comfy_eff["field_overrides"] == {}
    assert [l["file"] for l in comfy_eff["loras"]] == [
        "minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors"
    ]


def test_ideogram46_h3_image_upscalers_and_remake_tela_routing_and_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from h3_app.generation.h3_image import H3ImageRequest, generate_h3_image
    from h3_app.generation.ideogram46 import generate_ideogram46
    from h3_app.generation.requests import Ideogram46Request
    from h3_app.remake.model import EDIT, SWAP, RemakeGraph

    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_bytes(b"binary")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.setenv("H3_TELA_ENABLED", "1")
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    # 1. Ideogram 4.6 Dev routing & CLI command
    ideo_req = Ideogram46Request(
        prompt="Swiss poster",
        width=1024,
        height=1024,
        seed=42,
        steps=12,
        magic_prompt=False,
        snapback=True,
        turbo_3step=True,
    )
    assert tela_sidecar.can_route_ideogram46_to_tela(ideo_req, runtime)[0] is True
    assert tela_sidecar.can_route_ideogram46_to_tela(
        Ideogram46Request(prompt="Swiss poster", magic_prompt=True), runtime
    )[0] is False
    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(b"png")
    ideo_cmd = tela_sidecar.build_ideogram46_tela_command(
        fake_bin,
        runtime,
        prompt="Edit coat",
        model_key="ideogram46_int8",
        text_encoder_key="qwen_image21_text_int8",
        width=1024,
        height=1408,
        seed=42,
        steps=3,
        reference_paths=(ref_img,),
        snapback=True,
        lora_keys=("ideogram46_edmd_3step_lora",),
        output_path=tmp_path / "out.png",
    )
    assert "--checkpoint" in ideo_cmd and "ideogram_4.6_int8_convrot.safetensors" in ideo_cmd[ideo_cmd.index("--checkpoint") + 1]
    assert "--vae" in ideo_cmd and "flux2-vae.safetensors" in ideo_cmd[ideo_cmd.index("--vae") + 1]
    assert "--snapback" in ideo_cmd and ideo_cmd[ideo_cmd.index("--snapback") + 1] == "on"
    assert any("ideogram46_3steps_edmd_ladd_rank_64_lora_comfyui.safetensors:1:fold" in a for a in ideo_cmd)

    # 2. MiniMax-H3-Image routing & CLI command
    h3img_req = H3ImageRequest(prompt="Portrait", width=1024, height=1024, seed=7, expand_prompt=False)
    assert tela_sidecar.can_route_h3_image_to_tela(h3img_req, runtime)[0] is True
    assert tela_sidecar.can_route_h3_image_to_tela(
        H3ImageRequest(prompt="Portrait", expand_prompt=True), runtime
    )[0] is False
    h3img_cmd = tela_sidecar.build_h3_image_tela_command(
        fake_bin,
        runtime,
        prompt="Portrait",
        width=1024,
        height=1024,
        seed=7,
        reference_paths=(ref_img,),
        output_path=tmp_path / "h3img.png",
    )
    assert "minimax_h3_image_pruned_int8_convrot.safetensors" in h3img_cmd[h3img_cmd.index("--checkpoint") + 1]
    assert "minimax_h3_image_vae_fp16.safetensors" in h3img_cmd[h3img_cmd.index("--image-vae") + 1]
    assert h3img_cmd[h3img_cmd.index("--frames") + 1] == "1"

    # 3. RelayVSR (2x / 4x) & SeedVR2 (3B / 7B INT8 & FP16) routing & CLI commands
    for opt in catalog.RELAYVSR_OPTIONS:
        assert tela_sidecar.can_route_upscaler_to_tela(opt, runtime)[0] is True
    for sv_model in ("7B INT8", "7B FP16", "3B INT8", "3B FP16", "7B Sharp FP16"):
        assert tela_sidecar.can_route_upscaler_to_tela(catalog.SEEDVR2_UPSCALE, runtime, seedvr2_model=sv_model)[0] is True
    for unsupported_sv in ("7B NVFP4", "3B NVFP4", "7B MXFP8"):
        assert tela_sidecar.can_route_upscaler_to_tela(catalog.SEEDVR2_UPSCALE, runtime, seedvr2_model=unsupported_sv)[0] is False

    src_mp4 = tmp_path / "clip.mp4"
    src_mp4.write_bytes(b"mp4")
    relay_cmd = tela_sidecar.build_upscaler_tela_command(
        fake_bin, runtime, option="RelayVSR 4x", source_path=src_mp4,
        output_path=tmp_path / "clip_4x.mp4", seed=11, is_image=False,
    )
    assert "-i" in relay_cmd
    up_spec = relay_cmd[relay_cmd.index("--upscaler") + 1]
    assert "relayvsr_x4_int8_convrot.safetensors:x4:vae=" in up_spec
    assert "relayvsr_flash_vae_x4_fp32.safetensors:quant=int8:seed=11" in up_spec

    sv_cmd = tela_sidecar.build_upscaler_tela_command(
        fake_bin, runtime, option=catalog.SEEDVR2_UPSCALE, source_path=ref_img,
        output_path=tmp_path / "img_2x.png", seed=13, scale=2, seedvr2_model="7B INT8", is_image=True,
    )
    assert "--video-codec" not in sv_cmd
    sv_spec = sv_cmd[sv_cmd.index("--upscaler") + 1]
    assert ":x2:vae=" in sv_spec and ":quant=int8:seed=13" in sv_spec

    # 4. Viggle Remake Swap & Edit TelaRenderPlan
    runtime.input_dir.mkdir(parents=True, exist_ok=True)
    (runtime.input_dir / "src.mp4").write_bytes(b"mp4")
    (runtime.input_dir / "p1.png").write_bytes(b"png")
    (runtime.input_dir / "p2.png").write_bytes(b"png")
    fake_prepared = SimpleNamespace(
        selected_model="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        selected_text_encoder="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        models=MODELS,
        resolved_width=960,
        resolved_height=544,
        actual_seed=123,
        plan=SimpleNamespace(effective=SimpleNamespace(sampling=SimpleNamespace(attention_mode="SLA"))),
    )
    for mode, expected_lora in (
        (SWAP, "viggle_remake_swap_comfyui.safetensors:1:fold"),
        (EDIT, "viggle_remake_edit_comfyui.safetensors:1:fold"),
    ):
        rm = RemakeGraph(
            mode=mode, source_video="src.mp4", pictures=("p1.png", "p2.png"),
            pins=(None, 0), frames=107, output_prefix="remake/w01",
        )
        plan = tela_sidecar.build_tela_render_plan(
            _default_h3_request(latent_upscale=False),
            fake_prepared,
            runtime,
            dit_quant="int8",
            text_quant="nvfp4a8",
            video_vae_name=MODELS.video_vae_int8,
            video_vae_decode_name=None,
            vae_dec_quant="int8",
            remake=rm,
        )
        assert plan.prefer_cli is False
        assert plan.is_two_stage_ref2va is False
        assert plan.loras == (expected_lora,)
        assert "remake=on" in plan.options
        assert "keyframe-until=0.9" in plan.options
        assert "audio=forced" in plan.options
        assert "pins=none,0" in plan.options
        http_payload = plan.http_video_payload()
        assert "steps" not in http_payload
        assert "remake=on" in http_payload["options"]
        assert "pins=none,0" in http_payload["options"]
        assert http_payload["lora"] == [expected_lora]
        assert len(http_payload["refs"]) == 3
        cli = plan.cli_render_command(fake_bin, tmp_path / "remake.mp4")
        assert "--knots" in cli and "--steps" not in cli
        assert cli[cli.index("--remake") + 1] == "on"
        assert cli[cli.index("--pins") + 1] == "none,0"

    # 5. End-to-end generator routing for Ideogram 4.6 & H3-Image skips ComfyUI
    captured: list[list[str]] = []

    def fake_run_cli(build_cmd, target_path, **kwargs):
        cmd = build_cmd(fake_bin, target_path)
        captured.append(cmd)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"png-bytes")
        if False:
            yield
        return target_path

    fake_server = MagicMock()
    fake_server.run_cli_render.side_effect = fake_run_cli
    fake_services = SimpleNamespace(
        models=SimpleNamespace(unload_prompt_rewriter=lambda: None, ensure_model_keys=lambda keys: False),
        execution=SimpleNamespace(submit_prompt=MagicMock(side_effect=AssertionError("ComfyUI should not run"))),
    )
    with patch("h3_app.generation.ideogram46.shared_tela_server", return_value=fake_server):
        ideo_updates = list(generate_ideogram46(ideo_req, fake_services, runtime))
    assert "(Tela)" in ideo_updates[-1].status
    assert Path(ideo_updates[-1].output[0]).is_file()

    with patch("h3_app.generation.h3_image.shared_tela_server", return_value=fake_server):
        h3img_updates = list(generate_h3_image(h3img_req, fake_services, runtime))
    assert "(Tela)" in h3img_updates[-1].status
    assert Path(h3img_updates[-1].output[0]).is_file()
    assert len(captured) == 2

    # 6. Remake 2-stage :denoise latent upscale + held_frames (--extend) + unpinned >345f windows
    (runtime.input_dir / "held.mp4").write_bytes(b"mp4")
    remake_prepared = SimpleNamespace(
        selected_model="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        selected_text_encoder="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        models=MODELS,
        resolved_width=1920,
        resolved_height=1088,
        latent_source_width=960,
        latent_source_height=544,
        latent_upscale_model_name="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        actual_seed=456,
        context_windows={"context_length": 226, "context_overlap": 22},
        plan=SimpleNamespace(effective=SimpleNamespace(sampling=SimpleNamespace(attention_mode="SLA"))),
    )
    rm_up = RemakeGraph(
        mode=EDIT, source_video="src.mp4", pictures=("p1.png",),
        pins=(), frames=400, held_frames="held.mp4", output_prefix="remake/w02",
    )
    rm_up_plan = tela_sidecar.build_tela_render_plan(
        _default_h3_request(latent_upscale=True, latent_upscale_refine_steps=2),
        remake_prepared,
        runtime,
        dit_quant="int8",
        text_quant="nvfp4a8",
        video_vae_name=MODELS.video_vae_int8,
        video_vae_decode_name=None,
        vae_dec_quant="int8",
        remake=rm_up,
    )
    assert (rm_up_plan.stage1_width, rm_up_plan.stage1_height) == (960, 544)
    assert (rm_up_plan.output_width, rm_up_plan.output_height) == (1920, 1088)
    assert rm_up_plan.prefer_cli is False
    assert rm_up_plan.is_two_stage_ref2va is True
    assert "steps" not in rm_up_plan.http_video_payload()
    assert "keyframe-until=0" in rm_up_plan.options
    assert "window-frames=226" in rm_up_plan.options
    assert "window-overlap=22" in rm_up_plan.options
    assert any(opt.startswith("extend=") and opt.endswith(":head:no-audio:soft") for opt in rm_up_plan.options)
    assert (
        "latent-upscaler=minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
        ":x2:denoise=0.857143:steps=2:sampler=euler"
    ) in rm_up_plan.options

    # 7. 60s single clip (1,433 frames) + Storyboard continuation + CodecOPSD guard on windowed Ref2VA video
    long_req = _default_h3_request(duration=60, mode="Reference media", latent_upscale=False)
    assert tela_sidecar.can_route_to_tela(long_req, runtime)[0] is True
    long_prepared = SimpleNamespace(
        selected_model="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        selected_text_encoder="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        selected_turbo=catalog.LIGHTX2V_FUSION_8STEP_FULL,
        turbo_lora_name="minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors",
        turbo_strength=1.0,
        singularity_r32=False,
        silent_acting_lora_name=None,
        silent_acting_strength=0.0,
        effective_codecopsd=True,
        effective_steps=8,
        latent_upscale_model_name=None,
        latent_source_width=960,
        latent_source_height=544,
        resolved_width=960,
        resolved_height=544,
        generation_frames=1433,
        actual_seed=999,
        refs_i=(str(ref_img),),
        refs_v=(str(src_mp4),),
        refs_a=(),
        models=MODELS,
        context_windows={"context_length": 362, "context_overlap": 22},
        plan=SimpleNamespace(
            effective=SimpleNamespace(
                generation_mode="Turbo",
                sampling=SimpleNamespace(attention_mode="SLA"),
            )
        ),
    )
    sb_graph = StoryboardGraph(
        output_prefix="storyboard/s2",
        continuation_video="src.mp4",
        continuation_frames=39,
        tela_continuation_video=str(src_mp4),
    )
    long_plan = tela_sidecar.build_tela_render_plan(
        long_req,
        long_prepared,
        runtime,
        dit_quant="int8",
        text_quant="nvfp4a8",
        video_vae_name=MODELS.video_vae_int8,
        video_vae_decode_name=None,
        vae_dec_quant="int8",
        storyboard=sb_graph,
    )
    assert long_plan.frames == 1433
    assert "window-frames=362" in long_plan.options
    assert "window-overlap=22" in long_plan.options
    assert any(opt.startswith("extend=") and opt.endswith(":39:tail:soft") for opt in long_plan.options)
    assert not any("ref-tokens=codec" in opt for opt in long_plan.options)
    assert not any("codecopsd" in lora for lora in long_plan.loras)


def test_ideogram46_h3_image_and_upscaler_backend_routing_descriptors_and_strict_block(
    tmp_path: Path, monkeypatch
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from h3_app.generation.h3_image import H3ImageRequest, generate_h3_image
    from h3_app.generation.ideogram46 import generate_ideogram46
    from h3_app.generation.requests import Ideogram46Request

    tela_sidecar.reset_h3_backend_mode_for_tests()
    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("H3_GPU_PROFILE", "default")
    monkeypatch.setenv("H3_TELA_ENABLED", "1")
    monkeypatch.setenv("H3_TELA_BIN", str(fake_bin))

    # Auto mode: magic_prompt=True / expand_prompt=True clearly explain ComfyUI fallback
    ideo_magic = Ideogram46Request(prompt="Poster", magic_prompt=True)
    ideo_direct = Ideogram46Request(prompt="Poster", magic_prompt=False)
    r_magic = tela_sidecar.describe_ideogram46_backend_routing(ideo_magic, runtime)
    assert r_magic["active_backend"] == "comfyui"
    assert r_magic["blocked"] is False
    assert "Magic Prompt" in r_magic["reason"]

    r_direct = tela_sidecar.describe_ideogram46_backend_routing(ideo_direct, runtime)
    assert r_direct["active_backend"] == "tela"
    assert r_direct["blocked"] is False

    h3_exp = H3ImageRequest(prompt="City", expand_prompt=True)
    h3_direct = H3ImageRequest(prompt="City", expand_prompt=False)
    assert tela_sidecar.describe_h3_image_backend_routing(h3_exp, runtime)["active_backend"] == "comfyui"
    assert tela_sidecar.describe_h3_image_backend_routing(h3_direct, runtime)["active_backend"] == "tela"

    # Upscaler routing descriptor
    up_ok = tela_sidecar.describe_upscaler_backend_routing(
        catalog.SEEDVR2_UPSCALE, runtime, seedvr2_model="7B INT8"
    )
    assert up_ok["active_backend"] == "tela"
    assert up_ok["blocked"] is False
    up_comfy = tela_sidecar.describe_upscaler_backend_routing(
        catalog.SEEDVR2_UPSCALE, runtime, seedvr2_model="7B NVFP4"
    )
    assert up_comfy["active_backend"] == "comfyui"

    # Strict Tela mode: incompatible requests are blocked instead of silently falling back to ComfyUI
    tela_sidecar.set_h3_backend_mode("tela", runtime=runtime)
    r_blocked = tela_sidecar.describe_ideogram46_backend_routing(ideo_magic, runtime)
    assert r_blocked["blocked"] is True
    assert r_blocked["mode"] == "tela"

    fake_services = SimpleNamespace(
        models=SimpleNamespace(unload_prompt_rewriter=lambda: None, ensure_model_keys=lambda keys: False),
        execution=SimpleNamespace(submit_prompt=MagicMock(side_effect=AssertionError("ComfyUI should not run"))),
    )
    ideo_updates = list(generate_ideogram46(ideo_magic, fake_services, runtime))
    assert ideo_updates[-1].output is None
    assert "Magic Prompt" in ideo_updates[-1].status

    h3_updates = list(generate_h3_image(h3_exp, fake_services, runtime))
    assert h3_updates[-1].output is None
    assert "Expand Prompt" in h3_updates[-1].status


def test_exec_cli_render_streams_realtime_progress(tmp_path: Path, monkeypatch):
    import sys
    import time

    runtime = _make_runtime(tmp_path)
    fake_bin = tmp_path / "h3" / "tela" / "bin" / ("tela.exe" if tela_sidecar.os.name == "nt" else "tela")
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text("", encoding="utf-8")

    monkeypatch.setattr(tela_sidecar, "TELA_POLL_INTERVAL_S", 0.05)

    pending = tmp_path / "out.partial.mp4"
    target = tmp_path / "out.mp4"
    script = (
        "import pathlib, sys, time\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "for line in [\n"
        "    'text_encoder mode=remake_text_only',\n"
        "    'window_step phase=seq window=1/2 step=1/4 ms=10.0',\n"
        "    'window_step phase=seq window=1/2 step=4/4 ms=10.0',\n"
        "    'decode video_vae: ViT3DDecoder',\n"
        "]:\n"
        "    print(line, file=sys.stderr, flush=True)\n"
        "    time.sleep(0.12)\n"
        "p.write_bytes(b'mp4-data')\n"
    )
    server = tela_sidecar.ManagedTelaServer(runtime)
    progress_calls: list[tuple] = []

    def fake_progress(val, desc=""):
        progress_calls.append((val, desc))

    gen = server._exec_cli_render(
        fake_bin,
        [sys.executable, "-c", script, str(pending)],
        pending,
        target,
        error_label="Generating video (Tela CLI)",
        started=time.monotonic(),
        progress=fake_progress,
        detail="576×1024 · 192 frames",
        heartbeat_s=0.1,
    )
    updates = []
    try:
        while True:
            updates.append(next(gen))
    except StopIteration as stop:
        out_path = stop.value

    assert out_path == target
    assert target.read_bytes() == b"mp4-data"
    assert len(updates) >= 2
    statuses = [u.status for u in updates]
    assert any("Window 1/2" in s for s in statuses)
    assert any(val in {(1, 8), (4, 8)} for val, _ in progress_calls)



