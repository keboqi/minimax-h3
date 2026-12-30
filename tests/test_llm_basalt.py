"""Tests for the unified global LLM settings, Basalt local server runtime, and System/page integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import h3_prepare
import h3_requirements
from h3_app.config import RuntimeConfig
from h3_app.jobs import JOBS
from h3_app.llm import basalt as basalt_runtime
from h3_app.llm import client as llm_client
from h3_app.llm import config as llm_config
from h3_app.llm import openai_compatible
from h3_app.prompt_writers import common as writer_common
from h3_app.prompt_writers import h3 as h3_writer
from h3_app.prompt_writers import remake as remake_writer
from h3_app.storyboard import subtitles as sb_subtitles
from h3_app.storyboard import writer as sb_writer
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_models import (
    BASALT_LLM_ALIASES,
    BASALT_LLM_MODELS,
    BASALT_OFFICIAL_REPO,
    BASALT_UNCENSORED_REPO,
    DEFAULT_BASALT_LLM_MODEL,
    MODEL_SPECS,
)
from h3_ui import page_fields
from h3_ui.system import page as system_page


def _runtime(tmp_path: Path) -> RuntimeConfig:
    comfy = tmp_path / "ComfyUI"
    (comfy / "models").mkdir(parents=True, exist_ok=True)
    return RuntimeConfig.from_environment(
        tmp_path,
        {
            "COMFY_DIR": str(comfy),
            "GRADIO_OUTPUT_DIR": str(tmp_path / "output"),
            "MODELS_CONFIG": str(tmp_path / "h3_models.json"),
        },
    )


def _fake_response(status_code: int = 200, payload: dict | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = text or (json.dumps(payload) if payload is not None else "")
    resp.json.return_value = payload if payload is not None else {}
    return resp


def test_basalt_model_catalog_and_requirements() -> None:
    assert DEFAULT_BASALT_LLM_MODEL == "basalt_qwen4_35b_official"
    assert "basalt_qwen4_35b_official" in BASALT_LLM_MODELS
    assert "basalt_qwen4_35b_uncensored" in BASALT_LLM_MODELS
    assert "basalt_muse_glimmer_15_30b" in BASALT_LLM_MODELS
    assert BASALT_LLM_ALIASES["basalt_muse_glimmer_15_30b"] == "muse-glimmer-1.5-30b"
    assert MODEL_SPECS["basalt_muse_glimmer_15_30b"].folder == "basalt"
    assert llm_config._normalize_basalt_model("muse-glimmer-1.5-30b") == "basalt_muse_glimmer_15_30b"
    assert llm_config._normalize_basalt_model("Muse-Glimmer-1.5-30B NVFP4 · jesdga") == "basalt_muse_glimmer_15_30b"
    assert MODEL_SPECS["basalt_qwen4_35b_uncensored"].repo_id == BASALT_UNCENSORED_REPO
    assert MODEL_SPECS["basalt_qwen4_35b_uncensored"].folder == "basalt"
    assert MODEL_SPECS["basalt_qwen4_35b_official"].repo_id == BASALT_OFFICIAL_REPO
    assert MODEL_SPECS["basalt_qwen4_35b_official"].folder == "basalt"

    assert h3_requirements.basalt_platform_key("Linux", "x86_64") == "linux-x64"
    assert h3_requirements.basalt_platform_key("Linux", "aarch64") == "linux-arm64"
    assert h3_requirements.basalt_platform_key("Windows", "AMD64") == "windows-x64"
    assert h3_requirements.basalt_release_url("linux-x64").endswith(
        f"basalt-{h3_requirements.BASALT_VERSION}-linux-x64.tar.gz"
    )
    assert h3_requirements.basalt_release_url("windows-x64").endswith(
        f"basalt-{h3_requirements.BASALT_VERSION}-windows-x64.zip"
    )
    assert len(h3_requirements.basalt_fingerprint("linux-x64")) == 64
    cmds = h3_requirements.basalt_venv_install_commands("/opt/h3/basalt")
    assert cmds[0][:2] == ["uv", "venv"]
    assert "--allow-existing" in cmds[0]
    assert "pillow==13.0.0" in cmds[1]
    assert cmds[1][1:3] == ["pip", "install"]
    assert cmds[2][1] == "-c"


def test_global_llm_config_defaults_persistence_and_session_openai_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceStore(tmp_path / "state")
    monkeypatch.setattr(JOBS, "store", store)
    for key in (
        "H3_LLM_PROVIDER",
        "H3_BASALT_MODEL",
        "H3_BASALT_URL",
        "H3_BASALT_BIN",
        "H3_BASALT_PORT",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    llm_config.clear_session_openai_key("alice")

    defaults = llm_config.load_llm_settings()
    assert defaults.provider == llm_config.PROVIDER_GEMINI
    assert defaults.basalt_model == DEFAULT_BASALT_LLM_MODEL
    assert defaults.basalt_port == llm_config.DEFAULT_BASALT_PORT
    assert defaults.basalt_sleep_mode == "auto"

    monkeypatch.setenv("OPENAI_MODEL", "custom-openai-model")
    assert llm_config.default_llm_settings().openai_model == "custom-openai-model"
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    saved = llm_config.save_llm_settings(
        llm_config.LLMGlobalSettings(
            provider=llm_config.normalize_provider("Local (Basalt)"),
            basalt_model="basalt_qwen4_35b_official",
            basalt_idle_sleep_seconds=120,
            basalt_max_context=16384,
            basalt_reasoning="low",
        )
    )
    assert saved.provider == llm_config.PROVIDER_BASALT
    assert saved.basalt_model == "basalt_qwen4_35b_official"
    assert saved.basalt_idle_sleep_seconds == 120
    assert saved.basalt_max_context == 16384
    assert saved.basalt_reasoning == "low"

    reloaded = llm_config.load_llm_settings()
    assert reloaded == saved

    # Persisted default placeholder model and empty base URL fall back to env vars.
    monkeypatch.setenv("OPENAI_MODEL", "env-openai-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")
    from_env = llm_config.load_llm_settings()
    assert from_env.openai_model == "env-openai-model"
    assert from_env.openai_base_url == "https://env.example/v1"

    # Explicit non-default saved OpenAI settings still take precedence over env vars.
    custom_saved = llm_config.save_llm_settings(
        llm_config.LLMGlobalSettings(
            provider=llm_config.PROVIDER_OPENAI,
            openai_model="explicit-saved-model",
            openai_base_url="https://saved.example/v1",
        )
    )
    reloaded_custom = llm_config.load_llm_settings()
    assert reloaded_custom == custom_saved
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    # Session OpenAI key stays in memory, masked, and isolated by owner.
    llm_config.set_session_openai_key("alice", "sk-test-1234567890")
    status = llm_config.session_openai_key_status("alice")
    assert status["session_set"] is True
    assert "sk-test-1234567890" not in status["masked"]
    assert llm_config.session_openai_key("alice") == "sk-test-1234567890"
    assert llm_config.session_openai_key("bob") == ""
    llm_config.clear_session_openai_key("alice")
    assert llm_config.session_openai_key("alice") == ""


def test_basalt_v2_config_posix_and_windows(tmp_path: Path) -> None:
    cfg = basalt_runtime.BasaltServerConfig(
        model_key="basalt_qwen4_35b_uncensored",
        port=8095,
        sleep_mode="auto",
        idle_sleep_seconds=180,
        max_context=32768,
    )
    model_path = tmp_path / "Qwen4-35B-A3B-benthecarman-Uncensored-NVFP4.basalt"

    posix_doc = basalt_runtime.build_basalt_v2_config(cfg, model_path, is_posix=True)
    assert posix_doc["version"] == 2
    assert posix_doc["server"] == {"host": "127.0.0.1", "port": 8095, "lazy": True}
    assert posix_doc["engine"]["kv"] == "int8"
    assert posix_doc["engine"]["vision"] == "dynamic"
    assert posix_doc["engine"]["idle-sleep"] == 180
    assert "idle-unload" not in posix_doc["engine"]
    assert posix_doc["models"][0]["alias"] == BASALT_LLM_ALIASES["basalt_qwen4_35b_uncensored"]

    win_doc = basalt_runtime.build_basalt_v2_config(cfg, model_path, is_posix=False)
    assert win_doc["engine"]["idle-unload"] == 180
    assert "idle-sleep" not in win_doc["engine"]


def test_managed_basalt_sleep_wake_and_complete_with_503_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path)
    cfg = basalt_runtime.BasaltServerConfig(model_key=DEFAULT_BASALT_LLM_MODEL, port=8095)
    server = basalt_runtime.ManagedBasaltServer(runtime, cfg)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.pid = 4242
    server.process = fake_proc

    session = MagicMock()
    server._session = session

    # Native sleep succeeds on Linux.
    monkeypatch.setattr(basalt_runtime.os, "name", "posix")
    session.post.return_value = _fake_response(200, {"status": "asleep"})
    assert server.sleep() is True
    assert server.externally_sleeping is True
    assert session.post.call_args[0][0].endswith("/sleep")

    # Wake reclaims GPU room and posts /wake.
    freed = []
    monkeypatch.setattr(basalt_runtime.gpu_runtime, "reclaim_vram", lambda *a, **kw: freed.append(a[0]) or MagicMock())
    session.post.return_value = _fake_response(200, {"status": "awake"})
    assert server.wake(free_gpu=lambda: None) is True
    assert server.externally_sleeping is False
    assert freed == [basalt_runtime.BASALT_HEADROOM_MIB]

    # Complete sends multimodal image payload, recovers from 503 sleeping state, and strips <think>.
    img = tmp_path / "sample.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    session.get.return_value = _fake_response(200, {"status": "ok"})
    responses = [
        _fake_response(503, {"error": "server is asleep"}, text="server is asleep"),
        _fake_response(200, {"status": "awake"}),
        _fake_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal chain</think>\nFinal cinematic prompt."
                        }
                    }
                ]
            },
        ),
    ]
    session.post.side_effect = responses

    text = server.complete(
        system_prompt="You are a prompt writer.",
        user_text="Describe the frame.",
        media=[("Image 1", img)],
    )
    assert text == "Final cinematic prompt."
    # Verify final completion request included image_url data URI and reasoning_effort=off.
    final_kwargs = session.post.call_args_list[-1].kwargs
    body = final_kwargs["json"]
    assert body["model"] == cfg.alias
    assert body["reasoning_effort"] == "off"
    assert body["enable_thinking"] is False
    user_content = body["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in user_content)

    # Sleep fallback stops cleanly when /sleep returns 501 (e.g. Windows).
    session.post.side_effect = None
    session.post.return_value = _fake_response(501, {"error": "not supported"})
    monkeypatch.setattr(basalt_runtime, "_wait_local_port_closed", lambda *a, **kw: None)
    assert server.sleep() is True
    assert server.process is None


def test_gpu_claim_hook_sleeps_or_stops_basalt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(basalt_runtime, "sleep_basalt_server", lambda **kw: calls.append("sleep") or True)
    monkeypatch.setattr(basalt_runtime, "stop_basalt_server", lambda: calls.append("stop"))

    basalt_runtime._release_for_job("comfyui")
    basalt_runtime._release_for_job("unload")
    assert calls == ["sleep", "stop"]


def test_unified_llm_client_and_prompt_writers_route_to_basalt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceStore(tmp_path / "state")
    monkeypatch.setattr(JOBS, "store", store)
    llm_config.save_llm_settings(
        llm_config.LLMGlobalSettings(provider="basalt", basalt_model="basalt_qwen4_35b_uncensored")
    )

    captured: list[dict] = []
    reply_box = {"text": "Enhanced by Basalt"}

    class FakeBasalt:
        def complete(self, **kwargs):
            captured.append(kwargs)
            return reply_box["text"]

    monkeypatch.setattr(basalt_runtime, "shared_basalt_server", lambda *a, **kw: FakeBasalt())

    # 1. Unified client resolves global setting automatically.
    target = llm_client.resolve_target()
    assert target.provider == llm_config.PROVIDER_BASALT
    text, label = llm_client.complete(system_prompt="sys", user_text="hello")
    assert text == "Enhanced by Basalt"
    assert "Uncensored" in label
    assert captured[-1]["user_text"] == "hello"

    # 2. Common prompt writer resolves empty/global backend to Basalt.
    prompt_file = tmp_path / "sys.txt"
    prompt_file.write_text("Rewrite this.", encoding="utf-8")
    out, status = writer_common.write_prompt(
        prompt="a cat in rain",
        model="",
        temporary_api_key="",
        target="Image",
        system_path=prompt_file,
        media_values=(),
        context="",
        backend="global",
    )
    assert out == "Enhanced by Basalt"
    assert "Basalt" in status or "Uncensored" in status

    # 3. MiniMax H3 prompt writer supports Basalt directly and preserves audio notice cleanly.
    rt = _runtime(tmp_path)
    (tmp_path / "prompts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "prompts" / "prompt.txt").write_text("Write an H3 video prompt.", encoding="utf-8")
    (tmp_path / "prompts" / "prompt_remake.txt").write_text("Write a Remake prompt.", encoding="utf-8")
    img = tmp_path / "ref.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    h3_out, _h3_status = h3_writer.enhance_h3_prompt(
        prompt="hero walks through neon alley",
        backend="global",
        gemini_model="",
        gemini_api_key="",
        mode="Reference media",
        first_image=None,
        last_image=None,
        ref_image_1=str(img),
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_image_5=None,
        ref_image_6=None,
        ref_image_7=None,
        ref_image_8=None,
        ref_image_9=None,
        ref_video_1=None,
        ref_video_2=None,
        ref_video_3=None,
        ref_audio_1=None,
        ref_audio_2=None,
        ref_audio_3=None,
        duration=5,
        width=1280,
        height=720,
        result_format="Video",
        image_frames=1,
        local_base_model="",
        local_max_new_tokens=512,
        local_temperature=0.7,
        local_top_p=0.9,
        local_greedy=False,
        local_seed=42,
        openai_api_key="",
        runtime=rt,
    )
    assert h3_out == "Enhanced by Basalt"

    # 4. Storyboard writer & subtitle translator route through Basalt.
    reply_box["text"] = json.dumps([
        {"prompt": "Scene 1 rain outside diner", "seconds": 5},
        {"prompt": "Scene 2 detective enters", "seconds": 5},
    ])
    sb_out = sb_writer.rewrite_story(
        "A detective enters a rainy diner.",
        "cut",
        5,
        2,
        backend="global",
        gemini_prompt_model="",
        gemini_api_key="",
        openai_api_key="",
        openai_model="",
        openai_base_url=None,
        runtime=rt,
    )
    assert "Scene 1 rain outside diner" in sb_out
    assert "Scene 2 detective enters" in sb_out

    reply_box["text"] = json.dumps(["Hola mundo"])
    translated = sb_subtitles.Translation(
        language="Spanish",
        translator=sb_subtitles.TRANSLATOR_LLM,
    ).translate(["Hello world"], runtime=rt)
    assert translated == ["Hola mundo"]

    # 5. Remake writer allows video input under Basalt without raising Gemini-only error.
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    reply_box["text"] = "Remade prompt"
    remake_out, _remake_status = remake_writer.enhance_remake_prompt(
        request="turn into cyberpunk",
        source_clip=str(vid),
        pictures=[str(img)],
        mode="Edit",
        frames=49,
        width=1280,
        height=720,
        pins=[],
        model="",
        temporary_api_key="",
        backend="global",
        runtime=rt,
    )
    assert remake_out == "Remade prompt"


def test_openai_compatible_respects_session_key_and_server_key_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from h3_app.llm import gemini

    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-env-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    llm_config.clear_session_openai_key("tester")

    with gemini.owner_context("tester"):
        # Ad-hoc custom URL must NOT receive server OPENAI_API_KEY.
        with pytest.raises(openai_compatible.H3Error):
            openai_compatible.api_key("", temporary_url="https://untrusted.example/v1")
        # System-configured URL explicitly opts in via allow_server_key_for_url=True.
        assert (
            openai_compatible.api_key("", temporary_url="https://trusted.example/v1", allow_server_key_for_url=True)
            == "sk-server-env-key"
        )
        # Session key works for both.
        llm_config.set_session_openai_key("tester", "sk-session-key")
        assert openai_compatible.api_key("", temporary_url="https://trusted.example/v1") == "sk-session-key"
        llm_config.clear_session_openai_key("tester")


def test_system_page_llm_and_openai_key_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceStore(tmp_path / "state")
    monkeypatch.setattr(JOBS, "store", store)
    runtime = _runtime(tmp_path)
    monkeypatch.setattr(basalt_runtime, "stop_basalt_server", lambda *a, **kw: None)
    monkeypatch.setattr(basalt_runtime, "wake_basalt_server", lambda *a, **kw: True)
    monkeypatch.setattr(basalt_runtime, "sleep_basalt_server", lambda *a, **kw: True)
    monkeypatch.setattr(
        basalt_runtime,
        "basalt_runtime_status",
        lambda *a, **kw: {
            "state": "stopped",
            "binary_ready": False,
            "model_present": False,
            "model_key": DEFAULT_BASALT_LLM_MODEL,
            "model_label": BASALT_LLM_MODELS[DEFAULT_BASALT_LLM_MODEL],
            "base_url": "http://127.0.0.1:8095",
        },
    )

    services = system_page.SystemPageServices(
        backend_status=lambda: "Connected · RTX PRO 6000 · 80.0/96.0 GiB VRAM free",
        unload_all_models=lambda: ("unloaded", "ok"),
        store=store,
        runtime_config=lambda: runtime,
        index=lambda: SimpleNamespace(rebuild=lambda: iter(())),
        model_specs={"basalt_qwen4_35b_uncensored": MODEL_SPECS["basalt_qwen4_35b_uncensored"]},
        models_root=lambda: runtime.comfy_dir / "models",
        on_changed=lambda: None,
    )
    app = FastAPI()
    install_owner_cookie(app, store)
    system_page.install_system_page(app, pages=system_page.SystemPageState(services))
    client = TestClient(app)

    # Boot payload exposes global LLM and session OpenAI key status.
    boot = client.get("/system/api/boot").json()
    assert boot["llm"]["provider"] == "gemini"
    assert boot["llm"]["basalt_model"] == DEFAULT_BASALT_LLM_MODEL
    assert boot["openai_key"]["session_set"] is False
    # Basalt model appears under the Local LLM (Basalt) family in System Models.
    assert "Local LLM (Basalt)" in boot["models"]["families"]

    # Active LLM starts as Gemini by default.
    active = client.get("/api/llm/active").json()["llm"]
    assert active["provider"] == "gemini"

    # Switch to Local (Basalt) via System API.
    res = client.post(
        "/system/api/llm",
        json={"provider": "basalt", "basalt_model": "basalt_qwen4_35b_uncensored", "basalt_idle_sleep_seconds": 90},
    )
    assert res.status_code == 200
    data = res.json()["llm"]
    assert data["provider"] == "basalt"
    assert data["basalt_model"] == "basalt_qwen4_35b_uncensored"
    assert data["basalt_idle_sleep_seconds"] == 90

    # Active LLM endpoint reflects the switch immediately.
    active2 = client.get("/api/llm/active").json()["llm"]
    assert active2["provider"] == "basalt"
    assert "Uncensored" in active2["model_label"]

    # Basalt control endpoints respond cleanly.
    assert client.post("/system/api/llm/basalt/wake").status_code == 200
    assert client.post("/system/api/llm/basalt/sleep").status_code == 200
    assert client.post("/system/api/llm/basalt/stop").status_code == 200

    # Session OpenAI key CRUD works without leaking full secret.
    saved_key = client.post("/system/api/openai-key", json={"api_key": "sk-demo-987654321"}).json()["openai_key"]
    assert saved_key["session_set"] is True
    assert "987654321" not in saved_key["masked"]
    cleared = client.delete("/system/api/openai-key").json()["openai_key"]
    assert cleared["session_set"] is False


def test_resolve_page_writer_uses_global_settings_and_preserves_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceStore(tmp_path / "state")
    monkeypatch.setattr(JOBS, "store", store)
    llm_config.save_llm_settings(
        llm_config.LLMGlobalSettings(provider="basalt", basalt_model="basalt_qwen4_35b_uncensored")
    )

    # Default (no explicit override) resolves to global System setting (which targets Basalt).
    resolved = page_fields.resolve_page_writer(page_fields.writer_defaults())
    assert resolved["backend"] == "Local (Basalt)"
    assert llm_client.resolve_target(backend=resolved["backend"]).provider == llm_config.PROVIDER_BASALT

    # Explicit legacy POST /writer override still works for API contract callers.
    explicit = page_fields.writer_defaults()
    page_fields.change_writer(
        explicit,
        {"backend": "OpenAI-compatible", "openai_base_url": "http://localhost:8000/v1", "openai_model": "qwen"},
    )
    resolved_explicit = page_fields.resolve_page_writer(explicit)
    assert resolved_explicit["backend"] == "OpenAI-compatible"
    assert resolved_explicit["openai_base_url"] == "http://localhost:8000/v1"


def test_h3_prepare_basalt_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = WorkspaceStore(tmp_path / "state")
    monkeypatch.setattr(JOBS, "store", store)
    assert h3_prepare.parse_groups("basalt") == ("basalt",)
    assert h3_prepare.parse_groups("llm") == ("basalt",)
    assert "basalt" in h3_prepare.parse_groups("all")

    steps = h3_prepare.plan(("basalt",), _runtime(tmp_path), tmp_path / "logs")
    labels = [label for label, _ in steps]
    assert any("Local LLM (Basalt)" in label for label in labels)
    assert any("Basalt local LLM runtime" in label for label in labels)


def test_runtime_and_gpu_defaults_are_late_bound(tmp_path, monkeypatch):
    from h3_app.llm import runtime

    first, second = _runtime(tmp_path / "first"), _runtime(tmp_path / "second")
    monkeypatch.setattr(runtime, "services", runtime.RuntimeServices())
    assert llm_client._resolve_runtime().script_dir == Path(__file__).resolve().parents[1]
    current = first
    releases = []
    monkeypatch.setattr(runtime, "services", runtime.RuntimeServices(
        runtime=lambda: current, free_gpu=lambda: releases.append("studio"),
    ))
    assert llm_client._resolve_runtime() is first
    current = second
    assert llm_client._resolve_runtime() is second
    assert llm_client._resolve_runtime(first) is first

    def make_room(size, release, *, keep_worker):
        assert size == basalt_runtime.BASALT_HEADROOM_MIB and keep_worker == "basalt"
        release()
        return MagicMock()

    monkeypatch.setattr(basalt_runtime.gpu_runtime, "reclaim_vram", make_room)
    local = basalt_runtime.ManagedBasaltServer(first, basalt_runtime.BasaltServerConfig())
    local._free_gpu_for_basalt()
    local._free_gpu_for_basalt(lambda: releases.append("explicit"))
    remote = basalt_runtime.BasaltServerConfig(endpoint_url="https://example.invalid")
    basalt_runtime.ManagedBasaltServer(first, remote)._free_gpu_for_basalt()
    assert releases == ["studio", "explicit"]

    # Muse-Glimmer-1.5-30B-NVFP4 defaults to 16 GiB VRAM headroom unless overridden.
    monkeypatch.delenv("H3_BASALT_HEADROOM_MIB", raising=False)
    assert basalt_runtime.basalt_headroom_mib("basalt_muse_glimmer_15_30b") == 16384.0
    assert basalt_runtime.basalt_headroom_mib("basalt_qwen4_35b_official") == basalt_runtime.BASALT_HEADROOM_MIB
