"""Unit tests for the Tela hybrid sidecar (RTX PRO 6000 MiniMax H3 backend)."""

from __future__ import annotations

from contextlib import ExitStack
import inspect
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from h3_app import catalog, tela_sidecar
from h3_app.config import RuntimeConfig
from h3_app.generation.construct_graph import StoryboardGraph
from h3_app.generation.requests import H3Request
from h3_app.provenance import read_snapshot
from h3_app.remake import RemakeGraph, SWAP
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

    assert h3_requirements.TELA_VERSION == "v0.6.1"
    assert h3_requirements.TELA_REF == "29c3e3c409b9ad035fcbc46abf983beafbc3ade6"
    assert h3_requirements.tela_release_url("linux-x86_64").endswith(
        "releases/download/v0.6.1/tela-linux-x86_64.tar.gz"
    )
    assert h3_requirements.tela_release_url("windows-x86_64").endswith(
        "releases/download/v0.6.1/tela-windows-x86_64.zip"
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
    assert (
        tela_sidecar.can_route_to_tela(
            _default_h3_request(),
            runtime,
            storyboard=StoryboardGraph(latent_output_prefix="storyboard/latents/s1"),
            storyboard_outputs={},
            env=base_env,
        )[0]
        is False
    )
    remake = RemakeGraph(
        mode=SWAP,
        source_video="src.mp4",
        frames=121,
        pictures=("p1.png",),
        pins=(0,),
        held_frames=(),
        output_prefix="remake/out",
    )
    assert tela_sidecar.can_route_to_tela(_default_h3_request(), runtime, remake=remake, env=base_env)[0] is False


def test_balanced_preset_switches_to_pika_flex_and_builds_2stage_int8_plan(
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
        updates = list(app.generate(**kwargs))

    assert not submit_mock.called
    assert len(captured_plans) == 1
    plan = captured_plans[0]
    assert plan.model_filename == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert plan.sampler == "lcm"
    assert plan.steps == 6
    assert plan.cfg == 1.0
    assert (plan.stage1_width, plan.stage1_height) == (704, 384)
    assert (plan.output_width, plan.output_height) == (1408, 768)
    assert plan.frames == 124
    assert plan.loras == ("pika_h3_flex_fl2va_v1_bf16.safetensors:1:fold",)
    assert "shift=12/3" in plan.options
    assert "knots=1,0.972973,0.923077,0.8,0.571429,0.333333,0" in plan.options
    assert (
        "latent-upscaler=minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
        ":x2:denoise=0.571429:steps=2:sampler=lcm"
    ) in plan.options
    assert plan.server_key.dit_quant == "int8"
    assert plan.server_key.text_quant == "nvfp4a8"
    assert plan.server_key.vae_dec_quant == "int8"
    assert plan.server_key.video_vae == MODELS.video_vae_int8
    assert plan.server_key.attn_fp4 is True
    assert plan.server_key.spark_on is True
    assert plan.server_key.spark_min_rows == 8192
    assert (plan.server_key.video_codec, plan.server_key.video_preset) == ("h264_nvenc", "p4")
    assert "Completed" in updates[-1].status
    assert "(Tela)" in updates[-1].status

    snap = read_snapshot(rendered_mp4)
    assert snap["backend"] == "tela"
    assert snap["backend_mode"] == "tela_serve"
    assert snap["sampling_profile"]["name"] == catalog.PIKA_FLEX
    assert snap["sampling_profile"]["adapter"] == "pika_h3_flex_fl2va_v1_bf16.safetensors"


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
        spark_on=True,
        spark_min_rows=8192,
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
    monkeypatch.setattr(srv, "ensure_started", lambda *_a, **_kw: fake_bin)
    monkeypatch.setattr(tela_sidecar, "release_comfy_vram_for_tela", lambda *_a, **_kw: None)

    srv._session = MagicMock()
    srv._session.post.return_value = _fake_http_response(202, {"id": "vid_ref_ok", "status": "queued"})
    srv._session.get.side_effect = [
        _fake_http_response(200, {"id": "vid_ref_ok", "status": "in_progress", "progress": 50}),
        _fake_http_response(200, {"id": "vid_ref_ok", "status": "completed", "progress": 100}),
        _fake_http_response(200, content=b"mp4-from-patched-serve"),
    ]
    srv._session.delete.return_value = _fake_http_response(200, {"deleted": True})

    gen = srv.render(
        plan,
        started=0.0,
        timings=StageTimings("test", 0.0, "init"),
        progress=lambda *a, **kw: None,
    )
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        out_path, vid_id, mode = stop.value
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
            self.stdout = MagicMock()
            self.stdout.read.return_value = "render done\n"

        def poll(self):
            return 0

    monkeypatch.setattr(tela_sidecar.subprocess, "Popen", FakeCliPopen)
    gen2 = srv2.render(
        plan,
        started=0.0,
        timings=StageTimings("test-fallback", 0.0, "init"),
        progress=lambda *a, **kw: None,
    )
    try:
        while True:
            next(gen2)
    except StopIteration as stop2:
        out_path2, vid_id2, mode2 = stop2.value
    assert mode2 == "tela_cli_fallback"
    assert vid_id2.startswith("tela_cli_")
    assert free_called == [True]
    assert out_path2.read_bytes() == b"mp4-from-cli-fallback"
    assert captured_cli_cmd[:4] == [str(fake_bin), "render", "--offline", "--preview"]
    assert "--checkpoint" in captured_cli_cmd
    assert "--ref" in captured_cli_cmd
    assert "codecopsd_minimax_h3_ref2va.safetensors:1:ref" in captured_cli_cmd


def test_exclusive_vram_handoff_no_coresidency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _make_runtime(tmp_path)

    # 1. Before Tela runs, if ComfyUI holds Torch VRAM, the registered ComfyUI releaser is called.
    events: list[str] = []
    monkeypatch.setattr(tela_sidecar, "_COMFY_VRAM_RELEASER", lambda: events.append("free_comfy"))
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
    assert 5 * 1024 * 1024 < size_bytes < 50 * 1024 * 1024, f"Unexpected archive size: {size_bytes}"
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
    monkeypatch.setattr(tela_sidecar, "bundled_tela_archive_is_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        tela_sidecar.subprocess,
        "run",
        MagicMock(side_effect=AssertionError("git/cmake must not run when bundled archive is used")),
    )
    monkeypatch.setattr(
        tela_sidecar,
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
