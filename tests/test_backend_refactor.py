from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from h3_app.backend_actions import backend_action
from h3_app.jobs import JOBS
from h3_app.serve.client import H3ServeManager
from h3_app.tela_sidecar import ManagedTelaServer


def test_targeted_action_never_waits_or_evicts_peers():
    resolve = Mock()
    with JOBS.gpu:
        assert backend_action("Tela", resolve, "free")["outcome"] == "busy"
    resolve.assert_not_called()


@pytest.mark.parametrize("jobs, expected", [(1, "busy"), (0, "unavailable")])
def test_tela_free_cannot_stop_server(jobs, expected):
    import threading

    srv = Mock(_lock=threading.RLock())
    srv.health.return_value = {"jobs_in_progress": jobs, "vram_loaded": True}
    srv._session.post.side_effect = requests.Timeout()
    assert ManagedTelaServer.idle_action(srv, "free") == expected
    assert srv._session.post.call_count == 1 - jobs
    srv.stop.assert_not_called()


def test_partial_unload_preserves_busy_models():
    mgr = Mock(settings=SimpleNamespace(endpoint_url=""))
    mgr.release_details.return_value = {"unloaded": ["a"], "busy": ["b"]}
    result = backend_action("h3-serve", lambda: mgr, "unload")
    assert (result["outcome"], result["affected"], result["busy"]) == ("partial_busy", ["a"], ["b"])
    mgr.release_details.assert_called_once_with(unload=True)


def test_stop_checks_external_leases_and_ownership():
    mgr = H3ServeManager(SimpleNamespace(endpoint_url="", base_url="http://localhost:8090"))
    mgr.process = Mock()
    mgr.process.poll.return_value = None
    mgr._session = Mock()
    mgr._session.post.return_value.status_code = 409
    mgr.stop = Mock()
    assert mgr.stop_idle() == "busy"
    mgr.process = None
    assert mgr.stop_idle() == "unowned"
    mgr.stop.assert_not_called()


@pytest.mark.parametrize(
    "devices", [[], [{"type": "cpu"}], [{"type": "cuda"}], [{"type": "cuda", "torch_vram_total": -1}]]
)
def test_exclusive_handoff_requires_gpu_evidence(devices):
    from h3_app.comfy import verified_release
    from h3_app.errors import H3Error

    get, unload = Mock(), Mock()
    get.return_value.json.return_value = {"devices": devices}
    with pytest.raises(H3Error, match="Cannot verify"):
        verified_release(get, unload, Mock(), fast_path=True)
    unload.assert_not_called()


def test_handoff_fast_path_and_cancellation():
    from h3_app.comfy import verified_release
    from h3_app.jobs import JobCancelled

    get, unload = Mock(), Mock()
    get.return_value.json.return_value = {"devices": [{"type": "cuda", "torch_vram_total": 0}]}
    verified_release(get, unload, Mock(), fast_path=True)
    unload.assert_not_called()
    with pytest.raises(JobCancelled):
        verified_release(get, unload, Mock(side_effect=JobCancelled()))
    unload.assert_not_called()


def test_reclaim_final_measurement_and_self_exclusion(monkeypatch):
    from h3_app import gpu_runtime as gpu
    from h3_app.errors import H3Error

    probe = Mock(side_effect=[(100, 1000, ""), (200, 1000, ""), (300, 1000, ""), (400, 1000, "")])
    monkeypatch.setattr(gpu, "gpu_memory", probe)
    me = Mock()
    monkeypatch.setattr(gpu, "_LOCAL_WORKERS", {"me": me, "peer": Mock(side_effect=RuntimeError())})
    monkeypatch.setattr(gpu, "_VRAM_RELEASERS", {"server": Mock()})
    result = gpu.reclaim_vram(500, Mock(), keep_worker="me", device=2)
    assert result.actions == ("peer", "comfyui", "server")
    assert result.errors == ("peer: RuntimeError",)
    assert result.free_mib == 400
    probe.assert_called_with(2)
    me.assert_not_called()
    with pytest.raises(H3Error, match="400 MiB"):
        result.require_capacity()


def test_unknown_device_never_samples_gpu_zero(monkeypatch):
    from h3_app import gpu_runtime as gpu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    release = Mock()
    result = gpu.reclaim_vram(500, release)
    assert result.state == "unknown"
    release.assert_not_called()


def test_runner_catalog_parity_without_importing_cuda():
    import ast
    from pathlib import Path
    from h3_ui.system.page import _SERVE_RUNNER_CATALOG

    source = Path(__file__).resolve().parents[1] / "h3_app/serve/registry.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    kinds = [
        ast.literal_eval(arg.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ModelKindDescriptor"
        for arg in node.keywords
        if arg.arg == "kind"
    ]
    assert sorted(kinds) == sorted(item["kind"] for item in _SERVE_RUNNER_CATALOG)


def test_worker_status_does_not_start_workers(monkeypatch):
    from h3_app import gpu_runtime as gpu
    from h3_app.workers.resident import WorkerSlot

    slot = WorkerSlot()
    monkeypatch.setattr(gpu, "_WORKER_PROBES", {"lip_sync": slot.state, "vidu_s3": lambda: "busy"})
    assert gpu.worker_states() == {"dub_tools": "unobserved", "lip_sync": "stopped", "vidu_s3": "busy"}
    assert slot.worker is None


def test_remote_basalt_excluded_from_reclaim(monkeypatch):
    from h3_app.llm import basalt

    remote = Mock(config=SimpleNamespace(is_remote=True))
    monkeypatch.setattr(basalt, "_BASALT_SERVER", remote)
    basalt._release_for_job("comfyui")
    basalt._release_for_job("unload")
    remote.sleep.assert_not_called()
    remote.stop_idle.assert_not_called()


def test_managed_basalt_busy_guard(tmp_path):
    from h3_app.llm import basalt
    from h3_app.errors import H3Error

    server = basalt.ManagedBasaltServer(SimpleNamespace(data_dir=tmp_path), basalt.BasaltServerConfig())
    server._active_requests = 1
    server.stop = Mock()
    with pytest.raises(H3Error):
        server.stop_idle()
    with pytest.raises(H3Error):
        server.sleep()
    server.stop.assert_not_called()


def test_external_daemon_is_visible_and_read_only(monkeypatch):
    from h3_ui.system import page

    monkeypatch.setattr(page, "is_cpu_only", lambda: False)
    mgr = Mock(settings=SimpleNamespace(port=8090, endpoint_url=""), base_url="http://localhost:8090")
    mgr.running.return_value = False
    mgr.health_info.return_value = {"models": {"audio": {"state": "ready", "active_requests": 1}}}
    pages = page.SystemPageState(SimpleNamespace(serve_manager=lambda: mgr))
    snapshot = pages.serve_status()
    assert snapshot["ownership"] == "external" and snapshot["activity"] == 1
    assert not snapshot["actions"]
    assert pages.serve_action("stop")["outcome"] == "unowned"
    mgr.stop_idle.assert_not_called()
    mgr.ensure_daemon_running.assert_not_called()


def test_ready_worker_is_not_loaded_after_measured_shortfall(monkeypatch, tmp_path):
    from h3_app import gpu_runtime as gpu
    from h3_app.errors import H3Error

    mgr = H3ServeManager(SimpleNamespace(endpoint_url="", cuda_device=1))
    mgr.healthy = Mock(return_value=False)
    mgr.ensure_daemon_running = Mock()
    monkeypatch.setattr(gpu, "_LOCAL_WORKERS", {})
    monkeypatch.setattr(gpu, "gpu_memory", lambda device: (100, 1024, ""))
    with pytest.raises(H3Error, match="GPU 1"):
        mgr.ensure_model_ready(model_id="audio", model_path=tmp_path, kind="voice", estimated_footprint_mib=500)
    mgr.ensure_daemon_running.assert_not_called()


def test_structured_snapshot_and_no_display_parsing(monkeypatch):
    from h3_ui import application as app
    from h3_ui.system.page import SystemPageState

    monkeypatch.setattr(app, "is_cpu_only", lambda: False)
    monkeypatch.setattr(app, "is_local_studio", lambda: False)
    from h3_app.model_types import ModelConfig

    monkeypatch.setattr(app, "MODELS", SimpleNamespace(load_model_config=lambda: ModelConfig({}, "", "", "", "")))
    get = Mock()
    get.return_value.json.return_value = {
        "devices": [{"name": "cuda:0 NVIDIA Test : cudaMallocAsync", "vram_free": 3 << 30, "vram_total": 12 << 30}]
    }
    monkeypatch.setattr(app, "api_get", get)
    monkeypatch.setattr(app, "object_info", lambda: {"EasyCache": {}})
    pages = SystemPageState(
        SimpleNamespace(backend_snapshot=app.backend_snapshot, backend_status=Mock(side_effect=AssertionError()))
    )
    result = pages.backend()
    assert result["mode"] == "studio" and result["gpu"] == "NVIDIA Test"
    assert result["vram"]["used_pct"] == 75.0
    assert {"label": "EasyCache", "value": "Available"} in result["capabilities"]
    get.assert_called_once_with("/system_stats")


def test_probe_failure_rejects_tela_before_launch(monkeypatch):
    from h3_app import tela_sidecar as tela
    from h3_app.errors import H3Error

    monkeypatch.setattr(tela, "comfy_enabled", lambda: True)
    monkeypatch.setattr(tela, "_COMFY_VRAM_RELEASER", None)
    monkeypatch.setattr(tela.requests, "get", Mock(side_effect=requests.Timeout))
    post = Mock()
    monkeypatch.setattr(tela.requests, "post", post)
    with pytest.raises(H3Error, match="Cannot verify"):
        tela.release_comfy_vram_for_tela(SimpleNamespace(comfy_url="http://localhost", request_timeout=5))
    post.assert_not_called()


def test_recursive_reclaimer_is_not_called_twice(monkeypatch):
    from h3_app import gpu_runtime as gpu

    recursive = Mock(side_effect=gpu.release_idle_servers)
    monkeypatch.setattr(gpu, "_VRAM_RELEASERS", {"recursive": recursive})
    gpu.release_idle_servers()
    recursive.assert_called_once()


def test_status_origin_excludes_path_and_credentials():
    from h3_app.backend_actions import endpoint_label

    assert endpoint_label("https://user:password@example.org:443/proxy/token?key=123") == "https://example.org:443"


def test_dynamic_comfy_vae_residency_does_not_skip_release(monkeypatch):
    from h3_app import comfy

    get, unload = Mock(), Mock()
    get.return_value.json.side_effect = [
        {"devices": [{"type": "cuda", "torch_vram_total": mib << 20}]} for mib in (32, 0, 0)
    ]
    monkeypatch.setattr(comfy.time, "sleep", lambda _: None)
    comfy.verified_release(get, unload, Mock(), fast_path=True)
    unload.assert_called_once()
    assert get.call_count == 3


@pytest.mark.parametrize("action", ["free", "stop"])
def test_tela_protects_queued_jobs(action):
    import threading

    srv = Mock(_lock=threading.RLock())
    srv.health.return_value = {"jobs_in_progress": 0, "jobs_queued": 1, "vram_loaded": True}
    assert ManagedTelaServer.idle_action(srv, action) == "busy"
    srv.stop.assert_not_called()
    srv._session.post.assert_not_called()
