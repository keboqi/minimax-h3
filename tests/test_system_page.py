"""Tests for the standalone System page (/system/) and global session Gemini API key."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.capabilities import ENGINES
from h3_app.config import RuntimeConfig
from h3_app.drama3.serving import config as d3_config
from h3_app.hosted_image import NANO_BANANA, hosted_image_endpoint
from h3_app.jobs import JobCoordinator, JOBS
from h3_app.llm import decisions, gemini, gemma
from h3_app.project_transfer import normalize_server_url
from h3_app.workspace_activity import workspace_task
from h3_app.workspace_store import COOKIE, WorkspaceStore, install_owner_cookie
from h3_models import MODEL_SPECS
from h3_ui.page_fields import writer_defaults, writer_rows
from h3_ui.page_runs import Run, Runs
from h3_ui.system.page import (
    RUNTIME_CLOUD,
    RUNTIME_COMFYUI,
    RUNTIME_SELFHOST,
    RUNTIME_TELA,
    RUNTIME_UNIFIED,
    SystemPageServices,
    SystemPageState,
    install_system_page,
    model_runtime,
    model_supports_tela,
    parse_backend_status,
)

API = "/system/api"


class FakeIndex:
    def __init__(self):
        self.calls = 0

    def rebuild(self):
        self.calls += 1
        yield "Scanning historical video files…"
        yield "Historical scan complete: 3 files indexed."


class SystemPageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.runtime = RuntimeConfig.from_environment(
            self.root / "app",
            {
                "COMFY_DIR": str(self.root / "ComfyUI"),
                "GRADIO_OUTPUT_DIR": str(self.root / "gradio_outputs"),
            },
        )
        self.models_root = self.runtime.comfy_dir / "models"
        self.models_root.mkdir(parents=True, exist_ok=True)
        for folder in (self.runtime.input_dir, self.runtime.output_dir, self.runtime.outputs_dir):
            folder.mkdir(parents=True, exist_ok=True)

        self.backend_text = (
            "Connected · NVIDIA H100 80GB HBM3 · 54.2/79.2 GiB VRAM free · "
            "sparse: Sage 2 · dense: Flash 3 · memory: High VRAM · "
            "FirstBlockCache: available · EasyCache: available  \n"
            "**Spectrum accelerator**: available  \n"
            "**Singularity** · FL2VA `a.safetensors` · Ref2VA `b.safetensors`"
        )
        self.index = FakeIndex()
        self.changed = Mock()
        self.unloaded = Mock(side_effect=self._do_unload)
        self.specs = {
            "h3_image_dit": MODEL_SPECS["h3_image_dit"],
            "drama3_asr": MODEL_SPECS["drama3_asr"],
            "ltx25_distilled_int8": MODEL_SPECS["ltx25_distilled_int8"],
        }
        present_spec = self.specs["h3_image_dit"]
        present_file = self.models_root / present_spec.folder / present_spec.local_name
        present_file.parent.mkdir(parents=True, exist_ok=True)
        present_file.write_bytes(b"weights")

        self.services = SystemPageServices(
            backend_status=lambda: self.backend_text,
            unload_all_models=self.unloaded,
            store=self.store,
            runtime_config=lambda: self.runtime,
            index=lambda: self.index,
            model_specs=self.specs,
            models_root=lambda: self.models_root,
            on_changed=self.changed,
        )
        self.pages = SystemPageState(self.services)
        self.app = FastAPI()
        install_owner_cookie(self.app, self.store)
        install_system_page(self.app, pages=self.pages)
        self.client = TestClient(self.app)

        boot_resp = self.client.get(f"{API}/boot")
        self.assertEqual(boot_resp.status_code, 200, boot_resp.text)
        self.boot = boot_resp.json()
        self.owner = self.store.verify_owner(self.client.cookies[COOKIE])
        self.addCleanup(gemini.clear_session_key, self.owner)

    def _do_unload(self):
        self.backend_text = (
            "Connected · NVIDIA H100 80GB HBM3 · 76.8/79.2 GiB VRAM free · "
            "sparse: Sage 2 · dense: Flash 3 · memory: High VRAM · "
            "FirstBlockCache: available · EasyCache: available  \n"
            "**Spectrum accelerator**: available"
        )
        return ("All models unloaded and cached VRAM released.", self.backend_text)

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def refused(self, response, snippet):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn(snippet, response.json()["error"])

    def wait_run(self, kind: str):
        for _ in range(100):
            run = self.ok(self.client.get(f"{API}/run"))["runs"][kind]
            if run and not run["active"]:
                return run
            time.sleep(0.03)
        self.fail(f"System run {kind!r} did not finish.")

    # 1. Static routes ----------------------------------------------------------
    def test_static_routes_and_assets_are_served(self):
        redir = self.client.get("/system", follow_redirects=False)
        self.assertIn(redir.status_code, (302, 307))
        self.assertTrue(redir.headers["location"].endswith("/system/"))

        html = self.client.get("/system/")
        self.assertEqual(html.status_code, 200)
        self.assertIn("app.js", html.text)
        self.assertIn("projects-review", html.text)
        self.assertIn("review-kind-filters", html.text)
        self.assertIn("review-show", html.text)
        self.assertIn("remote-projects-empty", html.text)
        self.assertIn("remote-storyboard-takes-wrap", html.text)
        self.assertIn("remote-storyboard-takes", html.text)

        js = self.client.get("/system/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("javascript", js.headers["content-type"])
        self.assertIn("storyboard_takes", js.text)

        css = self.client.get("/system/app.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("css", css.headers["content-type"])

        common = self.client.get("/system/common.js")
        self.assertEqual(common.status_code, 200)
        self.assertIn("H3PageCommon", common.text)

    # 2. Backend status parsing -------------------------------------------------
    def test_parse_backend_status_handles_studio_workshop_and_attention(self):
        studio = parse_backend_status(self.backend_text, cpu_only=False)
        self.assertEqual(studio["mode"], "studio")
        self.assertEqual(studio["gpu"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(studio["vram"]["free_gib"], 54.2)
        self.assertEqual(studio["vram"]["total_gib"], 79.2)
        self.assertEqual(studio["vram"]["used_gib"], 25.0)
        self.assertTrue(studio["can_open_comfyui"])
        self.assertTrue(studio["can_unload_vram"])
        caps = {c["label"]: c["value"] for c in studio["capabilities"]}
        self.assertEqual(caps["Sparse attention"], "Sage 2")
        self.assertEqual(caps["Spectrum accelerator"], "Available")
        self.assertEqual(studio["profiles"][0]["name"], "Singularity")

        workshop = parse_backend_status("CPU Workshop · No GPU backend attached", cpu_only=True)
        self.assertEqual(workshop["mode"], "workshop")
        self.assertFalse(workshop["can_open_comfyui"])
        self.assertFalse(workshop["can_unload_vram"])

        attention = parse_backend_status("Backend unavailable: Connection refused", cpu_only=False)
        self.assertEqual(attention["mode"], "attention")
        self.assertEqual(attention["status_label"], "Backend needs attention")
        self.assertFalse(attention["can_unload_vram"])

    def test_parse_backend_status_handles_comfyui_cuda_device_format(self):
        detail = (
            "Connected · cuda:0 NVIDIA B200 : cudaMallocAsync · 170.5/180.0 GiB VRAM free · "
            "sparse: sla · dense: pytorch · memory: dynamic · FirstBlockCache: available · EasyCache: available"
        )
        studio = parse_backend_status(detail, cpu_only=False)
        self.assertEqual(studio["mode"], "studio")
        self.assertEqual(studio["gpu"], "NVIDIA B200")
        self.assertEqual(studio["headline"], "Connected · NVIDIA B200")
        self.assertEqual(studio["vram"]["free_gib"], 170.5)
        self.assertEqual(studio["vram"]["total_gib"], 180.0)
        caps = {c["label"]: c["value"] for c in studio["capabilities"]}
        self.assertEqual(caps["Sparse attention"], "sla")
        self.assertEqual(caps["Dense attention"], "pytorch")
        self.assertEqual(caps["Memory profile"], "dynamic")

    # 3. Boot & Backend telemetry ----------------------------------------------
    def test_boot_and_backend_endpoints_return_complete_state(self):
        self.assertEqual(self.boot["backend"]["mode"], "studio")
        self.assertEqual(len(self.boot["engines"]), len(ENGINES))
        self.assertEqual(self.boot["models"]["total_count"], 3)
        self.assertEqual(self.boot["models"]["present_count"], 1)
        self.assertIn("gemini_key", self.boot)
        self.assertIn("hf_token", self.boot)
        self.assertEqual(self.ok(self.client.get(f"{API}/backend"))["backend"]["gpu"], "NVIDIA H100 80GB HBM3")

    def test_section_endpoints_load_independently_of_a_runtime_failure(self):
        with patch.object(self.pages, "backend", side_effect=ValueError("GPU check failed")):
            self.refused(self.client.get(f"{API}/backend"), "GPU check failed")
            for route, key in (
                ("session", "runs"),
                ("serve", "serve"),
                ("tela", "tela"),
                ("drama3", "drama3"),
                ("zonos3", "zonos3_small"),
                ("gemini-key", "gemini_key"),
                ("hf-token", "hf_token"),
                ("projects", "projects"),
                ("models", "total_count"),
                ("engines", "engines"),
            ):
                with self.subTest(route=route):
                    self.assertIn(key, self.ok(self.client.get(f"{API}/{route}")))

    def test_zonos3_serving_form_and_settings_round_trip(self):
        page = self.client.get("/system/")
        self.assertIn('id="zonos3-serving-form"', page.text)
        settings = {"backend": "remote", "url": "http://localhost:8200", "port": 8201, "precision": "nvfp4"}
        self.ok(self.client.post(f"{API}/zonos3", json=settings))
        saved = self.ok(self.client.get(f"{API}/boot"))["zonos3_small"]
        self.assertEqual({name: saved[name] for name in settings}, settings)

    # 4. VRAM unload ------------------------------------------------------------
    def test_unload_runs_in_studio_and_is_rejected_in_cpu_workshop(self):
        self.ok(self.client.post(f"{API}/unload"))
        run = self.wait_run("unload")
        self.assertEqual(run["message"], "All models unloaded and cached VRAM released.")
        self.assertEqual(run["backend"]["vram"]["free_gib"], 76.8)
        self.unloaded.assert_called_once()

        with patch.dict(os.environ, {"H3_CPU_ONLY": "1"}):
            self.refused(self.client.post(f"{API}/unload"), "CPU Workshop")

    # 5. Drama 3 serving --------------------------------------------------------
    def test_drama3_updates_persist_and_enforce_a100_fp8_guard(self):
        with patch.object(d3_config, "JOBS", SimpleNamespace(store=self.store)), \
             patch("h3_app.drama3.serving.server.stop_all") as stop_all:
            res = self.ok(self.client.post(f"{API}/drama3", json={
                "backend": "comfyui",
                "model": "fp8",
            }))
            self.assertIsNone(res["error"])
            self.assertEqual(res["drama3"]["backend"], "drama3_serve")
            self.assertEqual(res["drama3"]["model"], "fp8")
            stop_all.assert_called_once()
            self.changed.assert_called_once()

            # A100 refuses FP8 while accepting NVFP4.
            with patch.dict(os.environ, {"H3_GPU_PROFILE": "a100"}):
                err_native = self.ok(self.client.post(f"{API}/drama3", json={
                    "backend": "drama3_serve",
                    "model": "fp8",
                }))
                self.assertIn("SM89+", err_native["error"])

                ok_native = self.ok(self.client.post(f"{API}/drama3", json={
                    "backend": "drama3_serve",
                    "model": "nvfp4",
                }))
                self.assertIsNone(ok_native["error"])
                self.assertEqual(ok_native["drama3"]["backend"], "drama3_serve")
                self.assertEqual(ok_native["drama3"]["model"], "nvfp4")

    # 6. Global Session Gemini API key -----------------------------------------
    def test_session_gemini_key_is_memory_only_owner_isolated_and_propagated(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GEMINI_FREE_API_KEY": "", "gemini_free_api_key": "", "H3_DECISION": "1"}, clear=False):
            initial = self.ok(self.client.get(f"{API}/gemini-key"))["gemini_key"]
            self.assertFalse(initial["session_set"])
            self.assertEqual(initial["active_source"], "none")
            self.assertEqual(initial["masked"], "")

            secret_key = "AIzaSyTestSessionKey1234"
            saved = self.ok(self.client.post(f"{API}/gemini-key", json={"api_key": secret_key}))
            self.assertTrue(saved["gemini_key"]["session_set"])
            self.assertEqual(saved["gemini_key"]["active_source"], "session")
            self.assertEqual(saved["gemini_key"]["masked"], "AIza…1234")
            self.assertNotIn(secret_key, str(saved))

            # Never stored in SQLite settings or environment.
            self.assertIsNone(self.store.get_setting("gemini_api_key"))
            self.assertEqual(os.environ.get("GEMINI_API_KEY", ""), "")
            sqlite_bytes = (self.root / "state" / "workspace.sqlite3").read_bytes()
            self.assertNotIn(secret_key.encode(), sqlite_bytes)

            # Owner isolation: another browser session must not see Owner A's key.
            other_client = TestClient(self.app)
            other_boot = self.ok(other_client.get(f"{API}/boot"))
            other_owner = self.store.verify_owner(other_client.cookies[COOKIE])
            self.addCleanup(gemini.clear_session_key, other_owner)
            self.assertFalse(other_boot["gemini_key"]["session_set"])

            # Context propagation inside HTTP middleware -> all 4 consumers.
            @self.app.get("/test/probe-gemini")
            def probe_endpoint():
                return {
                    "api_key": gemini.api_key(""),
                    "explicit": gemini.api_key("explicit-override"),
                    "decisions": decisions.key_or_none(""),
                    "gemma": gemma.current_key(),
                    "nano": hosted_image_endpoint(NANO_BANANA).api_key,
                }

            probed = self.ok(self.client.get("/test/probe-gemini"))
            self.assertEqual(probed["api_key"], secret_key)
            self.assertEqual(probed["explicit"], "explicit-override")
            self.assertEqual(probed["decisions"], secret_key)
            self.assertEqual(probed["gemma"], secret_key)
            self.assertEqual(probed["nano"], secret_key)

            # Other browser gets no key.
            with self.assertRaises(Exception):
                other_client.get("/test/probe-gemini")

            # Propagation across workspace_task, Runs.start, and JobCoordinator.run.
            results = {}

            def bg_check():
                results["workspace_task"] = gemini.api_key("")

            with gemini.owner_context(self.owner):
                t = threading.Thread(target=workspace_task(bg_check))
                t.start()
                t.join(timeout=5)
            self.assertEqual(results["workspace_task"], secret_key)

            runs = Runs()
            run_done = threading.Event()
            test_run = Run(self.owner, "sb", "test")
            runs.start(test_run, lambda _r: (results.setdefault("run", gemini.api_key("")), run_done.set()))
            self.assertTrue(run_done.wait(5))
            self.assertEqual(results["run"], secret_key)

            coords = JobCoordinator()
            with coords.run(self.owner, "image", values=["nano_banana"]) as _job:
                self.assertEqual(hosted_image_endpoint(NANO_BANANA).api_key, secret_key)

            # Clear key -> falls back to env or error.
            cleared = self.ok(self.client.delete(f"{API}/gemini-key"))
            self.assertFalse(cleared["gemini_key"]["session_set"])
            self.assertEqual(gemini.session_key(self.owner), "")

        # Priority order: explicit > session > GEMINI_API_KEY env.
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key", "H3_DECISION": "1"}):
            with gemini.owner_context(self.owner):
                self.assertEqual(gemini.api_key(""), "env-key")
                gemini.set_session_key(self.owner, "sess-key")
                self.assertEqual(gemini.api_key(""), "sess-key")
                self.assertEqual(decisions.key_or_none(""), "sess-key")
                self.assertEqual(gemma.current_key(), "sess-key")
                self.assertEqual(hosted_image_endpoint(NANO_BANANA).api_key, "sess-key")
                self.assertEqual(gemini.api_key("req-key"), "req-key")
                self.assertEqual(decisions.key_or_none("req-key"), "req-key")

    def test_session_hf_token_is_memory_only_owner_isolated_and_propagated(self):
        import h3_models

        self.addCleanup(h3_models.clear_session_hf_token, self.owner)
        page = self.client.get("/system/")
        self.assertIn('id="hf-token-form"', page.text)

        with patch.dict(os.environ, {"HF_TOKEN": "", "hf_token": ""}, clear=False), \
                patch("huggingface_hub.get_token", return_value=None):
            initial = self.ok(self.client.get(f"{API}/hf-token"))["hf_token"]
            self.assertFalse(initial["session_set"])
            self.assertEqual(initial["active_source"], "none")
            self.assertEqual(initial["masked"], "")

            secret_tok = "hf_TestSessionToken9876"
            saved = self.ok(self.client.post(f"{API}/hf-token", json={"token": secret_tok}))
            self.assertTrue(saved["hf_token"]["session_set"])
            self.assertEqual(saved["hf_token"]["active_source"], "session")
            self.assertEqual(saved["hf_token"]["masked"], "hf_T…9876")
            self.assertNotIn(secret_tok, str(saved))

            # Never stored in SQLite settings or environment.
            self.assertIsNone(self.store.get_setting("hf_token"))
            self.assertEqual(os.environ.get("HF_TOKEN", ""), "")
            sqlite_bytes = (self.root / "state" / "workspace.sqlite3").read_bytes()
            self.assertNotIn(secret_tok.encode(), sqlite_bytes)

            # Owner isolation: another browser session must not see Owner A's token.
            other_client = TestClient(self.app)
            other_boot = self.ok(other_client.get(f"{API}/boot"))
            other_owner = self.store.verify_owner(other_client.cookies[COOKIE])
            self.addCleanup(h3_models.clear_session_hf_token, other_owner)
            self.assertFalse(other_boot["hf_token"]["session_set"])

            @self.app.get("/test/probe-hf-token")
            def probe_hf():
                return {
                    "resolved": h3_models.resolve_hf_token(),
                    "explicit": h3_models.resolve_hf_token("hf_explicit_override"),
                }

            probed = self.ok(self.client.get("/test/probe-hf-token"))
            self.assertEqual(probed["resolved"], secret_tok)
            self.assertEqual(probed["explicit"], "hf_explicit_override")

            other_probed = self.ok(other_client.get("/test/probe-hf-token"))
            self.assertIsNone(other_probed["resolved"])

            # Propagation across workspace_task, Runs.start, and JobCoordinator.run.
            results = {}
            with gemini.owner_context(self.owner):
                t = threading.Thread(target=workspace_task(lambda: results.setdefault("task", h3_models.resolve_hf_token())))
                t.start()
                t.join(timeout=5)
            self.assertEqual(results["task"], secret_tok)

            runs = Runs()
            run_done = threading.Event()
            test_run = Run(self.owner, "hf", "test")
            runs.start(test_run, lambda _r: (results.setdefault("run", h3_models.resolve_hf_token()), run_done.set()))
            self.assertTrue(run_done.wait(5))
            self.assertEqual(results["run"], secret_tok)

            coords = JobCoordinator()
            with coords.run(self.owner, "podcast_sfx", values=["sfx"]) as _job:
                self.assertEqual(h3_models.resolve_hf_token(), secret_tok)

            cleared = self.ok(self.client.delete(f"{API}/hf-token"))
            self.assertFalse(cleared["hf_token"]["session_set"])
            self.assertEqual(h3_models.session_hf_token(self.owner), "")

        # Priority order: explicit > session > HF_TOKEN/hf_token env > CLI login.
        with patch.dict(os.environ, {"HF_TOKEN": "", "hf_token": "hf_lower_env"}, clear=False), \
                patch("huggingface_hub.get_token", return_value="hf_cli_tok"):
            with gemini.owner_context(self.owner):
                self.assertEqual(h3_models.resolve_hf_token(), "hf_lower_env")
                self.assertEqual(h3_models.session_hf_token_status(self.owner)["active_source"], "env")
                h3_models.set_session_hf_token(self.owner, "hf_session_tok")
                self.assertEqual(h3_models.resolve_hf_token(), "hf_session_tok")
                self.assertEqual(h3_models.resolve_hf_token("hf_req_tok"), "hf_req_tok")

        with patch.dict(os.environ, {"HF_TOKEN": "", "hf_token": ""}, clear=False), \
                patch("huggingface_hub.get_token", return_value="hf_cli_tok"):
            h3_models.clear_session_hf_token(self.owner)
            self.assertEqual(h3_models.session_hf_token_status(self.owner)["active_source"], "cli")
            self.assertEqual(h3_models.resolve_hf_token(), "hf_cli_tok")

    def test_separated_gemini_key_inputs_removed_from_standalone_pages(self):
        defaults = writer_defaults()
        gemini_rows = writer_rows(defaults)
        self.assertNotIn("gemini_api_key", {r["name"] for r in gemini_rows})
        openai_rows = writer_rows({**defaults, "backend": "OpenAI-compatible", "review": True})
        self.assertNotIn("gemini_api_key", {r["name"] for r in openai_rows})

        for rel in (
            "h3_ui/h3/page/app.js",
            "h3_ui/soundstage/page/script.js",
            "h3_ui/dubbing/page/source.js",
            "h3_ui/storyboard/page/index.html",
        ):
            text = (Path(__file__).resolve().parent.parent / rel).read_text(encoding="utf-8")
            self.assertNotIn("Temporary Gemini API key", text, rel)
            self.assertNotIn("Gemini API key (optional)", text, rel)
            self.assertNotIn("Gemini API key for this session", text, rel)

    # 7. Local project manage & remote project import -------------------------
    def test_local_project_rename_delete_and_remote_import(self):
        self.store.save_soundstage_project("Alpha Stage", {"text": "[Host] Hello", "title": "Alpha"})
        listed = self.ok(self.client.get(f"{API}/projects"))
        self.assertEqual(listed["counts"]["soundstage"], 1)
        pid = listed["projects"][0]["id"]

        renamed = self.ok(self.client.post(f"{API}/projects/rename", json={
            "kind": "soundstage", "id": pid, "name": "Alpha Stage Two",
        }))
        self.assertEqual(renamed["projects"][0]["name"], "Alpha Stage Two")

        with patch("h3_ui.system.page.fetch_remote_projects", return_value={
            "app": "Prism Workshop",
            "projects": [{"kind": "soundstage", "id": "remote-1", "name": "Remote Play", "summary": "Ready · 3 lines"}],
        }):
            remote = self.ok(self.client.post(f"{API}/projects/remote", json={
                "url": "https://workshop.example.com/system",
            }))
            self.assertEqual(remote["app"], "Prism Workshop")
            self.assertEqual(remote["projects"][0]["kind_label"], "Soundstage")

        with patch("h3_ui.system.page.import_remote_projects", return_value=[
            {"kind": "soundstage", "id": "remote-1", "status": "overwritten", "message": 'Overwritten Soundstage "Remote Play" (synced 1 changed file, reused 4 unchanged files).'},
            {"kind": "storyboard", "id": "remote-2", "status": "up_to_date", "message": 'Storyboard "Board" is already up to date (6 files unchanged).'},
        ]) as mock_import:
            self.ok(self.client.post(f"{API}/projects/import", json={
                "url": "https://workshop.example.com",
                "items": [
                    {"kind": "soundstage", "id": "remote-1"},
                    {"kind": "storyboard", "id": "remote-2"},
                ],
                "conflict": "overwrite",
            }))
            imp_run = self.wait_run("import")
            self.assertIn("1 overwritten, 1 up to date", imp_run["message"])
            self.assertEqual(len(imp_run["results"]), 2)
            mock_import.assert_called_once()

        deleted = self.ok(self.client.post(f"{API}/projects/delete", json={
            "kind": "soundstage", "id": renamed["projects"][0]["id"],
        }))
        self.assertEqual(deleted["counts"]["soundstage"], 0)

    def test_project_import_forwards_and_validates_storyboard_takes(self):
        def import_with_progress(*_args, progress, **_kwargs):
            progress(0.5, "Downloading Board…")
            progress(1.0, "Import complete.")
            return [{"kind": "storyboard", "id": "sb-1", "status": "imported", "message": "Imported Board."}]

        with patch("h3_ui.system.page.import_remote_projects", side_effect=import_with_progress) as mock_import:
            self.ok(self.client.post(f"{API}/projects/import", json={
                "url": "https://workshop.example.com",
                "items": [{"kind": "storyboard", "id": "sb-1"}],
                "conflict": "rename",
                "storyboard_takes": "none",
            }))
            run = self.wait_run("import")
            self.assertEqual(run["direction"], "pull")
            self.assertIsNone(run["peer_id"])
            self.assertEqual(run["progress"], 1.0)
            self.assertEqual(mock_import.call_args.kwargs["storyboard_takes"], "none")

        self.refused(
            self.client.post(f"{API}/projects/import", json={
                "url": "https://workshop.example.com",
                "items": [{"kind": "storyboard", "id": "sb-1"}],
                "conflict": "rename",
                "storyboard_takes": "bogus",
            }),
            "Unsupported storyboard takes mode",
        )

    def test_multi_project_transfer_exposes_monotonic_per_item_progress_and_ui(self):
        from h3_app.project_transfer.remote import _TransferProgressTracker

        # 1. Tracker guarantees monotonic progress and calm multi-project summaries
        snapshots: list[dict] = []
        summaries: list[tuple[float, str]] = []
        tracker = _TransferProgressTracker(
            [
                ("storyboard", "sb-1", "Film Alpha"),
                ("soundstage", "ss-1", "Stage Beta"),
                ("dubbing", "dub-1", "Dub Gamma"),
            ],
            direction="pull",
            active_cap=0.94,
            on_summary=lambda frac, desc: summaries.append((frac, desc)),
            on_snapshot=lambda snap: snapshots.append(snap),
        )
        tracker.update_item(0, phase="Downloading", progress=0.10, detail="1.0 MB / 10.0 MB", force=True)
        tracker.update_item(1, phase="Downloading", progress=0.20, detail="2.0 MB / 10.0 MB", force=True)
        # Simulate a retry reporting fewer bytes on item 0 — bytes and progress must stay monotonic.
        tracker.update_item_bytes(
            0, phase="Downloading", done_bytes=6 << 20, total_bytes=10 << 20,
            base_progress=0.05, span_progress=0.65,
        )
        tracker.update_item_bytes(
            0, phase="Downloading", done_bytes=2 << 20, total_bytes=10 << 20,
            base_progress=0.05, span_progress=0.65,
        )
        tracker.finish_item(1, {"status": "up_to_date", "message": 'Soundstage "Stage Beta" is already up to date.'})
        tracker.finish_item(0, {"status": "imported", "message": 'Imported Storyboard "Film Alpha".'})
        tracker.finish_item(2, {"status": "failed", "message": 'Failed Dubbing "Dub Gamma": timeout'})
        tracker.set_stage(1.0, "Import complete.")

        fracs = [s["progress"] for s in snapshots]
        self.assertEqual(fracs, sorted(fracs))
        self.assertEqual(fracs[-1], 1.0)
        # Multi-project summary never flickers individual project names
        for snap in snapshots[:-1]:
            self.assertNotIn("Film Alpha", snap["status"])
            self.assertNotIn("Stage Beta", snap["status"])
        final_items = snapshots[-1]["items"]
        self.assertEqual([it["state"] for it in final_items], ["done", "up_to_date", "failed"])
        self.assertEqual([it["phase"] for it in final_items], ["Imported", "Up to date", "Failed"])
        self.assertTrue(all(it["progress"] == 1.0 for it in final_items))

        # 2. System API exposes structured items for both pull and push runs
        def fake_push(_target, _selections, *, on_progress_update, **_kwargs):
            on_progress_update({
                "progress": 0.45,
                "status": "Pushing 2 projects · 0 of 2 done",
                "items": [
                    {"index": 0, "kind": "storyboard", "kind_label": "Storyboard", "id": "sb-1", "name": "Film Alpha", "state": "active", "phase": "Uploading", "detail": "5.0 MB / 10.0 MB", "progress": 0.55},
                    {"index": 1, "kind": "soundstage", "kind_label": "Soundstage", "id": "ss-1", "name": "Stage Beta", "state": "active", "phase": "Ready to upload", "detail": "2.0 MB", "progress": 0.25},
                ],
            })
            return [
                {"kind": "storyboard", "id": "sb-1", "source_name": "Film Alpha", "status": "imported", "message": 'Imported Storyboard "Film Alpha".'},
                {"kind": "soundstage", "id": "ss-1", "source_name": "Stage Beta", "status": "up_to_date", "message": 'Soundstage "Stage Beta" is already up to date.'},
            ]

        fake_peer = type("Peer", (), {"url": "http://workshop.ts:7860"})()
        with (
            patch("h3_ui.system.page.tailscale.peer_target", return_value=(fake_peer, "socks5://127.0.0.1:1055")),
            patch("h3_ui.system.page.push_remote_projects", side_effect=fake_push),
        ):
            self.ok(self.client.post(f"{API}/projects/import", json={
                "peer_id": "peer-1",
                "direction": "push",
                "items": [
                    {"kind": "storyboard", "id": "sb-1", "name": "Film Alpha"},
                    {"kind": "soundstage", "id": "ss-1", "name": "Stage Beta"},
                ],
                "conflict": "overwrite",
            }))
            push_run = self.wait_run("import")
            self.assertEqual(push_run["direction"], "push")
            self.assertEqual(push_run["progress"], 1.0)
            self.assertEqual([it["phase"] for it in push_run["items"]], ["Pushed", "Up to date"])
            self.assertEqual([it["state"] for it in push_run["items"]], ["done", "up_to_date"])

        # 2b. URL-based push forwards Modal auth headers, omits proxy, and exposes run["url"].
        with patch("h3_ui.system.page.push_remote_projects", side_effect=fake_push) as mock_url_push:
            self.ok(self.client.post(f"{API}/projects/import", json={
                "url": "https://studio.example.modal.run",
                "direction": "push",
                "items": [
                    {"kind": "storyboard", "id": "sb-1", "name": "Film Alpha"},
                    {"kind": "soundstage", "id": "ss-1", "name": "Stage Beta"},
                ],
                "conflict": "overwrite",
                "modal_key": "key-123",
                "modal_secret": "sec-456",
            }))
            url_push_run = self.wait_run("import")
            self.assertEqual(url_push_run["direction"], "push")
            self.assertIsNone(url_push_run["peer_id"])
            self.assertEqual(url_push_run["url"], "https://studio.example.modal.run")
            self.assertEqual(mock_url_push.call_args.args[0], "https://studio.example.modal.run")
            self.assertNotIn("proxy", mock_url_push.call_args.kwargs)
            self.assertEqual(
                mock_url_push.call_args.kwargs["headers"],
                {"Modal-Key": "key-123", "Modal-Secret": "sec-456"},
            )

        self.refused(
            self.client.post(f"{API}/projects/import", json={
                "direction": "push",
                "items": [{"kind": "storyboard", "id": "sb-1"}],
            }),
            "Enter a remote server URL or select a Tailscale Workshop",
        )

        # 2c. /projects/remote reports push capability accurately for new vs legacy servers.
        with patch("h3_ui.system.page.fetch_remote_projects", return_value={
            "app": "Prism Studio",
            "schema_version": 1,
            "push": True,
            "projects": [],
        }):
            new_remote = self.ok(self.client.post(f"{API}/projects/remote", json={"url": "https://new.example.com"}))
            self.assertTrue(new_remote["push"])
        with patch("h3_ui.system.page.fetch_remote_projects", return_value={
            "app": "Prism Studio",
            "schema_version": 1,
            "projects": [],
        }):
            legacy_remote = self.ok(self.client.post(f"{API}/projects/remote", json={"url": "https://old.example.com"}))
            self.assertFalse(legacy_remote["push"])

        # 3. UI assets serve the unified transfer progress card and abort controls
        html = self.client.get("/system/").text
        css = self.client.get("/system/app.css").text
        js = self.client.get("/system/app.js").text
        self.assertIn('class="transfer-card"', html)
        self.assertIn(".transfer-items", css)
        self.assertIn("ensureTransferCardDom", js)
        self.assertIn("/projects/import/cancel", js)

    def test_project_transfer_abort_single_item_and_abort_all(self):
        from h3_app.project_transfer.remote import TransferCancelToken

        # 1. Cancel a single item via /projects/import/cancel while letting the other finish.
        started = threading.Event()
        release = threading.Event()
        seen_tokens: list[TransferCancelToken] = []

        def controlled_import(_target, selections, *, cancel, **_kwargs):
            seen_tokens.append(cancel)
            started.set()
            release.wait(timeout=5.0)
            results = []
            for idx, (kind, pid, *rest) in enumerate(selections):
                name = rest[0] if rest else pid
                if cancel.is_cancelled(idx):
                    results.append({
                        "kind": kind, "source_id": pid, "source_name": name,
                        "status": "cancelled", "message": f'Aborted "{name}".',
                    })
                else:
                    results.append({
                        "kind": kind, "source_id": pid, "source_name": name,
                        "status": "imported", "message": f'Imported "{name}".',
                    })
            return results

        with patch("h3_ui.system.page.import_remote_projects", side_effect=controlled_import):
            self.ok(self.client.post(f"{API}/projects/import", json={
                "url": "https://workshop.example.com",
                "items": [
                    {"kind": "storyboard", "id": "sb-1", "name": "Film 1"},
                    {"kind": "storyboard", "id": "sb-2", "name": "Film 2"},
                ],
                "conflict": "rename",
            }))
            self.assertTrue(started.wait(timeout=3.0))
            cancelled_resp = self.ok(self.client.post(f"{API}/projects/import/cancel", json={"index": 1}))
            self.assertEqual(cancelled_resp["runs"]["import"]["items"][1]["phase"], "Aborting…")
            release.set()
            run = self.wait_run("import")
            self.assertEqual([it["state"] for it in run["items"]], ["done", "cancelled"])
            self.assertEqual([it["phase"] for it in run["items"]], ["Imported", "Cancelled"])
            self.assertTrue(seen_tokens[-1].is_cancelled(1))
            self.assertFalse(seen_tokens[-1].is_cancelled(0))

        # 2. Abort all via /projects/import/cancel.
        started.clear()
        release.clear()
        with patch("h3_ui.system.page.import_remote_projects", side_effect=controlled_import):
            self.ok(self.client.post(f"{API}/projects/import", json={
                "url": "https://workshop.example.com",
                "items": [
                    {"kind": "storyboard", "id": "sb-1", "name": "Film 1"},
                    {"kind": "storyboard", "id": "sb-2", "name": "Film 2"},
                ],
                "conflict": "rename",
            }))
            self.assertTrue(started.wait(timeout=3.0))
            abort_all_resp = self.ok(self.client.post(f"{API}/projects/import/cancel", json={"all": True}))
            self.assertEqual(abort_all_resp["runs"]["import"]["status"], "Aborting transfer…")
            release.set()
            run = self.wait_run("import")
            self.assertEqual([it["state"] for it in run["items"]], ["cancelled", "cancelled"])
            self.assertTrue(seen_tokens[-1].is_cancelled())

    def test_remote_projects_orders_by_kind_preserving_relative_order_and_counts(self):
        mixed = [
            {"kind": "remake", "id": "rem-1", "name": "Remake One"},
            {"kind": "dubbing", "id": "dub-1", "name": "Dub One"},
            {"kind": "soundstage", "id": "ss-1", "name": "Stage One"},
            {"kind": "dubbing", "id": "dub-2", "name": "Dub Two"},
            {"kind": "storyboard", "id": "sb-1", "name": "Board One"},
            {"kind": "soundstage", "id": "ss-2", "name": "Stage Two"},
            {"kind": "custom", "id": "cus-1", "name": "Custom One"},
        ]
        with patch("h3_ui.system.page.fetch_remote_projects", return_value={
            "app": "Prism Workshop",
            "projects": mixed,
        }):
            remote = self.ok(self.client.post(f"{API}/projects/remote", json={
                "url": "https://workshop.example.com",
            }))

        self.assertEqual(
            [(item["kind"], item["id"]) for item in remote["projects"]],
            [
                ("soundstage", "ss-1"),
                ("soundstage", "ss-2"),
                ("storyboard", "sb-1"),
                ("dubbing", "dub-1"),
                ("dubbing", "dub-2"),
                ("remake", "rem-1"),
                ("custom", "cus-1"),
            ],
        )
        self.assertEqual(
            remote["counts"],
            {
                "all": 7,
                "soundstage": 2,
                "storyboard": 1,
                "dubbing": 2,
                "remake": 1,
                "avatar": 0,
                "podcast": 0,
                "virtual_host": 0,
                "custom": 1,
            },
        )
        self.assertEqual(remote["projects"][-1]["kind_label"], "Custom")

    def test_clear_takes_endpoint_supports_single_and_batch_and_serves_updated_ui(self):
        html = self.client.get("/system/").text
        js = self.client.get("/system/app.js").text
        self.assertIn("local-batch-clear-btn", html)
        self.assertIn("/projects/clear-takes", js)

        with patch("h3_ui.system.page.clear_local_project_history_takes", return_value={
            "kind": "storyboard", "id": "sb-1", "name": "Board One",
            "removed_takes": 3, "kept_takes": 1, "removed_files": 4, "freed_bytes": 1024,
            "message": "Cleared 3 history take(s) in Board One (kept 1 in use).",
        }) as single_mock, patch("h3_ui.system.page.list_local_projects", return_value=[]):
            res = self.ok(self.client.post(f"{API}/projects/clear-takes", json={"kind": "storyboard", "id": "sb-1"}))
        self.assertEqual(res["outcome"]["removed_takes"], 3)
        single_mock.assert_called_once()

        with patch("h3_ui.system.page.clear_local_projects_history_takes", return_value={
            "cleared_count": 2, "failed_count": 0, "removed_takes": 5, "kept_takes": 2,
            "removed_files": 7, "freed_bytes": 2048,
            "results": [{"ok": True, "kind": "soundstage", "id": "ss-1", "message": "ok"}],
            "message": "Cleared 5 history take(s) across 2 project(s) (kept 2 in use).",
        }) as batch_mock, patch("h3_ui.system.page.list_local_projects", return_value=[]):
            batch = self.ok(self.client.post(f"{API}/projects/clear-takes", json={
                "items": [{"kind": "soundstage", "id": "ss-1"}, {"kind": "remake", "id": "rem-1"}],
            }))
        self.assertEqual(batch["outcome"]["cleared_count"], 2)
        self.assertEqual(batch_mock.call_args.args[0], [("soundstage", "ss-1"), ("remake", "rem-1")])

        self.refused(self.client.post(f"{API}/projects/clear-takes", json={"items": []}), "Select at least one project")

    # 8. Model readiness caching & refresh ------------------------------------
    def test_models_inventory_caches_and_refreshes_on_request(self):
        first = self.ok(self.client.get(f"{API}/models"))
        self.assertEqual(first["present_count"], 1)
        self.assertEqual(first["missing_count"], 2)

        spec2 = self.specs["drama3_asr"]
        added = self.models_root / spec2.folder / spec2.local_name
        added.parent.mkdir(parents=True, exist_ok=True)
        added.write_bytes(b"weights")

        cached = self.ok(self.client.get(f"{API}/models"))
        self.assertEqual(cached["present_count"], 1)

        refreshed = self.ok(self.client.get(f"{API}/models?refresh=1"))
        self.assertEqual(refreshed["present_count"], 2)
        self.assertEqual(refreshed["missing_count"], 1)
        self.assertEqual(refreshed["total_bytes"], len(b"weights") * 2)
        by_key = {item["key"]: item for item in refreshed["items"]}
        self.assertEqual(by_key["h3_image_dit"]["size_bytes"], len(b"weights"))
        self.assertEqual(by_key["ltx25_distilled_int8"]["size_bytes"], 0)

    def test_remove_models_deletes_files_updates_manifest_and_validates_keys(self):
        import json
        from h3_models import model_manifest_key

        manifest_path = self.runtime.models_config.parent / "h3_model_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        h3_spec = self.specs["h3_image_dit"]
        d3_spec = self.specs["drama3_asr"]
        d3_file = self.models_root / d3_spec.folder / d3_spec.local_name
        d3_file.parent.mkdir(parents=True, exist_ok=True)
        d3_file.write_bytes(b"drama-weights")
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "files": {
                        model_manifest_key(h3_spec): {"size": len(b"weights")},
                        model_manifest_key(d3_spec): {"size": len(b"drama-weights")},
                    },
                }
            ),
            encoding="utf-8",
        )

        # Validation errors
        self.refused(self.client.post(f"{API}/models/remove", json={"keys": []}), "Select at least one")
        self.refused(self.client.post(f"{API}/models/remove", json={"keys": ["does_not_exist"]}), "Unknown model keys")

        # Single key removal
        res = self.ok(self.client.post(f"{API}/models/remove", json={"key": "h3_image_dit"}))
        self.assertEqual(res["outcome"]["removed"], ["h3_image_dit"])
        self.assertEqual(res["outcome"]["removed_count"], 1)
        self.assertEqual(res["outcome"]["bytes_freed"], len(b"weights"))
        self.assertEqual(res["models"]["present_count"], 1)
        self.assertFalse((self.models_root / h3_spec.folder / h3_spec.local_name).exists())
        self.assertTrue(d3_file.is_file())
        self.changed.assert_called_once()

        manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertNotIn(model_manifest_key(h3_spec), manifest_after["files"])
        self.assertIn(model_manifest_key(d3_spec), manifest_after["files"])

        # Removing an already-absent key succeeds with absent_count=1 and does not fail.
        again = self.ok(self.client.post(f"{API}/models/remove", json={"keys": ["h3_image_dit"]}))
        self.assertEqual(again["outcome"]["removed_count"], 0)
        self.assertEqual(again["outcome"]["absent_count"], 1)

    def test_clear_models_clears_by_family_and_all_including_download_caches(self):
        d3_spec = self.specs["drama3_asr"]
        ltx_spec = self.specs["ltx25_distilled_int8"]
        d3_file = self.models_root / d3_spec.folder / d3_spec.local_name
        ltx_file = self.models_root / ltx_spec.folder / ltx_spec.local_name
        for target, payload in ((d3_file, b"drama3-bytes"), (ltx_file, b"ltx-bytes-1234")):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

        cache_file = self.models_root / ".hf-download-cache" / "abc" / "def" / "part.bin"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(b"partial-cache-data")

        # Unknown family is rejected.
        self.refused(self.client.post(f"{API}/models/clear", json={"family": "NoSuchFamily"}), "Unknown model family")

        # Clear a single family.
        fam_res = self.ok(self.client.post(f"{API}/models/clear", json={"family": "Drama 3"}))
        self.assertEqual(fam_res["outcome"]["removed"], ["drama3_asr"])
        self.assertFalse(d3_file.exists())
        self.assertTrue(ltx_file.is_file())
        self.assertEqual(fam_res["models"]["present_count"], 2)

        # Clear all remaining models and download caches.
        all_res = self.ok(self.client.post(f"{API}/models/clear", json={"clear_caches": True}))
        self.assertEqual(sorted(all_res["outcome"]["removed"]), ["h3_image_dit", "ltx25_distilled_int8"])
        self.assertEqual(all_res["models"]["present_count"], 0)
        self.assertEqual(all_res["models"]["total_bytes"], 0)
        self.assertFalse((self.models_root / ".hf-download-cache").exists())
        self.assertGreaterEqual(
            all_res["outcome"]["bytes_freed"],
            len(b"weights") + len(b"ltx-bytes-1234") + len(b"partial-cache-data"),
        )

        # Clearing when already empty is a safe no-op.
        empty_res = self.ok(self.client.post(f"{API}/models/clear", json={}))
        self.assertEqual(empty_res["outcome"]["removed_count"], 0)
        self.assertIn("No downloaded models", empty_res["outcome"]["message"])

    def test_unmanaged_models_inventory_includes_and_removes_snapshot_specs(self):
        import h3_workshop
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        snap_subset = {
            "s2pro_sglang_checkpoint": h3_workshop.SNAPSHOT_SPECS["s2pro_sglang_checkpoint"],
            "unlimited_svg": h3_workshop.SNAPSHOT_SPECS["unlimited_svg"],
        }
        s2_dir = snap_subset["s2pro_sglang_checkpoint"].path(self.models_root)
        s2_dir.mkdir(parents=True, exist_ok=True)
        (s2_dir / "model.safetensors").write_bytes(b"s2pro-weights")
        (s2_dir / ".h3-complete").write_text("rev", encoding="utf-8")

        services = SystemPageServices(
            backend_status=lambda: self.backend_text,
            unload_all_models=self.unloaded,
            store=self.store,
            runtime_config=lambda: self.runtime,
            index=lambda: self.index,
            model_specs=self.specs,
            snapshot_specs=snap_subset,
            models_root=lambda: self.models_root,
            on_changed=self.changed,
        )
        pages = SystemPageState(services)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_system_page(app, pages=pages)
        client = TestClient(app)

        inv = self.ok(client.get(f"{API}/models?refresh=1"))
        self.assertFalse(inv["managed"])
        by_key = {item["key"]: item for item in inv["items"]}
        self.assertIn("s2pro_sglang_checkpoint", by_key)
        self.assertIn("unlimited_svg", by_key)
        self.assertTrue(by_key["s2pro_sglang_checkpoint"]["present"])
        self.assertEqual(by_key["s2pro_sglang_checkpoint"]["family"], "Fish Audio S2-Pro")
        self.assertGreater(by_key["s2pro_sglang_checkpoint"]["size_bytes"], 0)
        self.assertFalse(by_key["unlimited_svg"]["present"])
        self.assertIn("Fish Audio S2-Pro", inv["families"])
        self.assertIn("Unlimited-SVG", inv["families"])

        # Removing a snapshot model deletes its directory and updates inventory.
        res = self.ok(client.post(f"{API}/models/remove", json={"keys": ["s2pro_sglang_checkpoint"]}))
        self.assertEqual(res["outcome"]["removed"], ["s2pro_sglang_checkpoint"])
        self.assertFalse(s2_dir.exists())
        after = {item["key"]: item for item in res["models"]["items"]}
        self.assertFalse(after["s2pro_sglang_checkpoint"]["present"])

    def test_models_ui_exposes_remove_and_clear_controls(self):
        html = self.client.get("/system/").text
        js = self.client.get("/system/app.js").text
        for token in ("models-clear-all", "models-selection-bar", "models-remove-selected", "models-confirm"):
            self.assertIn(token, html)
        for token in ("/models/remove", "/models/clear", "commitModelRemoval"):
            self.assertIn(token, js)

    # 9. Historical media scan run --------------------------------------------
    def test_scan_runs_index_rebuild(self):
        self.ok(self.client.post(f"{API}/scan"))
        run = self.wait_run("scan")
        self.assertEqual(self.index.calls, 1)
        self.assertIn("3 files indexed", run["message"])

    # 10. URL normalization ----------------------------------------------------
    def test_normalize_server_url_strips_system_suffix(self):
        self.assertEqual(
            normalize_server_url("https://studio.example.modal.run/system/"),
            "https://studio.example.modal.run",
        )

    # 11. Full composed server mounts /system/ and shares session Gemini key ----
    def test_composed_app_mounts_system_frame_and_shares_session_key_with_image(self):
        from h3_app import media_catalog
        from h3_ui import application as studio_app
        from h3_ui.layout import SYSTEM_FRAME

        self.addCleanup(setattr, media_catalog, "_CATALOG", media_catalog.get_media_catalog())
        self.addCleanup(studio_app.set_runtime_override, None)

        with patch.dict(os.environ, {"H3_CPU_ONLY": "1", "GEMINI_API_KEY": ""}):
            demo = studio_app.build_ui(runtime=self.runtime, store=self.store)
            self.addCleanup(demo.close)
            html_values = [
                block.value
                for block in demo.blocks.values()
                if type(block).__name__ == "HTML" and isinstance(getattr(block, "value", None), str)
            ]
            self.assertIn(SYSTEM_FRAME, html_values)

            app = studio_app.build_server(demo, [])
            client = TestClient(app)

            self.assertEqual(client.get("/system/").status_code, 200)
            boot = self.ok(client.get("/system/api/boot"))
            self.assertEqual(boot["backend"]["mode"], "workshop")

            image_before = self.ok(client.get("/image/api/boot"))
            self.assertFalse(image_before["state"]["api_availability"]["nano_banana"])

            secret = "AIzaSyCrossPageKey9876"
            self.ok(client.post("/system/api/gemini-key", json={"api_key": secret}))
            owner = self.store.verify_owner(client.cookies[COOKIE])
            self.addCleanup(gemini.clear_session_key, owner)

            image_after = self.ok(client.get("/image/api/boot"))
            self.assertTrue(image_after["state"]["api_availability"]["nano_banana"])

    # 12. Jobs tab & API inside System ----------------------------------------
    def test_jobs_api_lists_outputs_recovery_and_cancel(self):
        html = self.client.get("/system/").text
        for token in ('data-tab="jobs"', 'id="panel-jobs"', "jobs-tbody", "jobs-recovery-key"):
            self.assertIn(token, html)

        initial = self.ok(self.client.get(f"{API}/jobs"))
        self.assertEqual(initial["counts"]["total"], 0)
        self.assertEqual(initial["jobs"], [])

        out_file = self.root / "sample_output.txt"
        out_file.write_text("hello output", encoding="utf-8")
        job = JOBS.accept(self.owner, "h3-video", ["prompt"], key="sys-job-1")
        job.outputs.append(str(out_file))
        job.persist()

        listed = self.ok(self.client.get(f"{API}/jobs"))
        self.assertEqual(listed["counts"]["queued"], 1)
        self.assertEqual(listed["counts"]["total"], 1)
        entry = listed["jobs"][0]
        self.assertEqual(entry["id"], job.id)
        self.assertEqual(entry["family"], "h3-video")
        self.assertTrue(entry["can_cancel"])
        self.assertEqual(len(entry["outputs"]), 1)

        dl = self.client.get(entry["outputs"][0]["url"])
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.text, "hello output")

        key_resp = self.ok(self.client.get(f"{API}/jobs/recovery-key"))
        self.assertTrue(key_resp["recovery_key"])

        cancelled = self.ok(self.client.post(f"{API}/jobs/{job.id}/cancel", json={}))
        self.assertEqual(cancelled["counts"]["cancelled"], 1)
        self.assertEqual(cancelled["counts"]["queued"], 0)

    # 13. Merged Workshop Models catalog inside System ------------------------
    def test_managed_workshop_models_review_remove_and_download(self):
        import h3_workshop

        volume = Mock()
        manager = h3_workshop.ModelManager(self.root / "vol", volume)
        fixture_path = manager._path("turbo_lora")
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_bytes(b"fixture-bytes")

        services = SystemPageServices(
            backend_status=lambda: self.backend_text,
            unload_all_models=self.unloaded,
            store=self.store,
            runtime_config=lambda: self.runtime,
            index=lambda: self.index,
            model_specs=self.specs,
            models_root=lambda: manager.root,
            model_manager=manager,
            model_groups=h3_workshop.catalog_groups(),
            model_presets=h3_workshop.model_presets(),
        )
        pages = SystemPageState(services)
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_system_page(app, pages=pages)
        client = TestClient(app)

        inv = self.ok(client.get(f"{API}/models?refresh=1"))
        self.assertTrue(inv["managed"])
        self.assertEqual(inv["incomplete_count"], 1)
        self.assertIn("MiniMax H3 defaults", inv["presets"])
        by_key = {item["key"]: item for item in inv["items"]}
        self.assertEqual(by_key["turbo_lora"]["state"], "Unverified / incomplete")
        self.assertTrue(by_key["turbo_lora"]["present"])

        # Removing without a review token fails in managed mode.
        bad = client.post(f"{API}/models/remove", json={"keys": ["turbo_lora"]})
        self.assertEqual(bad.status_code, 400)

        # Review + confirm removal succeeds and deletes the file.
        review = self.ok(client.post(f"{API}/models/review", json={"keys": ["turbo_lora"]}))
        self.assertIn(fixture_path.name, review["review"])
        removed = self.ok(
            client.post(f"{API}/models/remove", json={"keys": ["turbo_lora"], "token": review["token"]})
        )
        self.assertIn("Removed 1", removed["outcome"]["message"])
        self.assertFalse(fixture_path.exists())
        self.assertEqual(removed["models"]["incomplete_count"], 0)

        # Download runs asynchronously and reports failures cleanly.
        with patch("h3_workshop.sync_models", side_effect=RuntimeError("offline")):
            self.ok(client.post(f"{API}/models/download", json={"keys": ["turbo_lora"]}))
            deadline = time.monotonic() + 5.0
            run = None
            while time.monotonic() < deadline:
                run = self.ok(client.get(f"{API}/run"))["runs"]["models"]
                if run and not run["active"]:
                    break
                time.sleep(0.05)
            self.assertIsNotNone(run)
            self.assertFalse(run["active"])
            self.assertEqual(run["failed"], ["turbo_lora"])
            self.assertIn("offline", run["message"])

    # 14. Project thumbnails (local + remote proxy + transfer route) -----------
    def _make_image_bytes(self, fmt: str = "WEBP", size=(64, 96), color=(20, 120, 200, 255)) -> bytes:
        import io
        from PIL import Image

        buf = io.BytesIO()
        img = Image.new("RGBA", size, color)
        if fmt.upper() == "JPEG":
            img = img.convert("RGB")
        img.save(buf, format=fmt)
        return buf.getvalue()

    def _make_bcpuppet_bytes(self, name: str, face_bytes: bytes | None = None) -> bytes:
        import io
        import json
        import zipfile

        model = {
            "format": "baocut-puppet",
            "version": 1,
            "name": name,
            "layers": [{"id": "base", "role": "body", "texture": "textures/face.webp"}],
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("model.json", json.dumps(model))
            if face_bytes is not None:
                zf.writestr("textures/face.webp", face_bytes)
        return buf.getvalue()

    def test_project_thumbnails_local_endpoints_and_security(self):
        import json
        from h3_app.podcast import schema as podcast_schema
        from h3_app.remake.project import Projects as RemakeProjects
        from h3_app.soundstage import visuals
        from h3_app.soundstage.results import planning_audio
        from h3_app.virtual_hosts import store as vh_store

        webp_bytes = self._make_image_bytes("WEBP", (64, 96), (220, 80, 120, 255))
        png_bytes = self._make_image_bytes("PNG", (96, 64), (40, 160, 100, 255))

        # 1. Virtual Host with sidecar .webp thumbnail
        vst = vh_store.VirtualHostStore.for_runtime(self.runtime)
        vh_webp_id = "custom-maya"
        (vst.custom_dir / f"{vh_webp_id}.bcpuppet").write_bytes(self._make_bcpuppet_bytes("Maya"))
        (vst.custom_dir / f"{vh_webp_id}.webp").write_bytes(webp_bytes)
        vst.upsert_custom_avatar_entry({"id": vh_webp_id, "name": "Maya", "style": "anime"})

        # 2. Virtual Host without sidecar, only textures/face.webp inside .bcpuppet
        vh_pkg_id = "custom-leo"
        (vst.custom_dir / f"{vh_pkg_id}.bcpuppet").write_bytes(
            self._make_bcpuppet_bytes("Leo", face_bytes=webp_bytes)
        )
        vst.upsert_custom_avatar_entry({"id": vh_pkg_id, "name": "Leo", "style": "chibi"})

        # 3. Storyboard with cast image
        sb_cast_img = self.root / "cast_hero.png"
        sb_cast_img.write_bytes(png_bytes)
        self.store.save_storyboard(
            self.owner,
            "sb-thumb",
            {
                "name": "Board With Cast",
                "profile": {},
                "cast": [{"name": "Hero", "image": str(sb_cast_img)}],
                "scenes": [],
                "takes": {},
            },
        )

        # 4. Soundstage with stills.json vs draft Soundstage without visuals
        self.store.save_soundstage_project("SS With Stills", {"text": "Hello"})
        plan_audio = planning_audio("SS With Stills", self.runtime.output_dir)
        stills_dir = visuals.stills_dir(plan_audio, self.runtime.output_dir)
        stills_dir.mkdir(parents=True, exist_ok=True)
        (stills_dir / "shot_0.png").write_bytes(png_bytes)
        (stills_dir / visuals.STILLS_RECORD).write_text(
            json.dumps({"source": plan_audio.name, "shots": [{"image": "shot_0.png"}]}),
            encoding="utf-8",
        )
        self.store.save_soundstage_project("SS Draft Empty", {"text": "Line 1"})

        # 5. Remake with window picture
        rem_projects = RemakeProjects(self.runtime.output_dir)
        rem_folder = rem_projects.folder(self.owner, "rem-thumb")
        rem_folder.mkdir(parents=True, exist_ok=True)
        rem_pic = rem_folder / "frame.png"
        rem_pic.write_bytes(png_bytes)
        (rem_folder / "project.json").write_text(
            json.dumps(
                {
                    "key": "rem-thumb",
                    "name": "Remake Thumb",
                    "owner": self.owner,
                    "windows": [{"pictures": [str(rem_pic)]}],
                }
            ),
            encoding="utf-8",
        )

        # 6. Podcast with custom Virtual Host avatar
        pst = podcast_schema.PodcastStore.for_runtime(self.runtime)
        pod = pst.create("Pod With Host")
        pod["speakers"]["host_a"]["avatar"]["avatar_id"] = vh_webp_id
        pod["speakers"]["host_a"]["avatar"]["enabled"] = True
        pst.save(pod)

        listed = self.ok(self.client.get(f"{API}/projects"))["projects"]
        by_key = {(item["kind"], item["id"]): item for item in listed}

        # Virtual Host with sidecar
        maya = by_key[("virtual_host", vh_webp_id)]
        self.assertTrue(maya.get("has_thumbnail"))
        self.assertEqual(maya.get("thumb_fit"), "portrait")
        self.assertIn("thumbnail_url", maya)
        resp = self.client.get(maya["thumbnail_url"])
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "image/webp")
        self.assertEqual(resp.content, webp_bytes)
        # Conditional 304 via ETag
        etag = resp.headers.get("etag")
        self.assertTrue(etag)
        not_mod = self.client.get(maya["thumbnail_url"], headers={"If-None-Match": etag})
        self.assertEqual(not_mod.status_code, 304)

        # Virtual Host extracted from .bcpuppet
        leo = by_key[("virtual_host", vh_pkg_id)]
        self.assertTrue(leo.get("has_thumbnail"))
        self.assertEqual(leo.get("thumb_fit"), "portrait")
        leo_resp = self.client.get(leo["thumbnail_url"])
        self.assertEqual(leo_resp.status_code, 200)
        self.assertEqual(leo_resp.headers["content-type"], "image/webp")

        # Storyboard, Soundstage (with stills), Remake, Podcast
        for key in (
            ("storyboard", "sb-thumb"),
            ("soundstage", "SS With Stills"),
            ("remake", "rem-thumb"),
            ("podcast", pod["project_id"]),
        ):
            with self.subTest(project=key):
                item = by_key[key]
                self.assertTrue(item.get("has_thumbnail"))
                r = self.client.get(item["thumbnail_url"])
                self.assertEqual(r.status_code, 200)
                self.assertIn(r.headers["content-type"], ("image/webp", "image/jpeg", "image/png"))

        # Draft Soundstage has no thumbnail
        draft = by_key[("soundstage", "SS Draft Empty")]
        self.assertFalse(draft.get("has_thumbnail"))
        self.assertNotIn("thumbnail_url", draft)

        # Security / invalid requests return 404
        for bad_url in (
            f"{API}/projects/thumbnail?kind=invalid&id=x",
            f"{API}/projects/thumbnail?kind=virtual_host&id=missing",
            f"{API}/projects/thumbnail?kind=virtual_host&id=../secret",
            f"{API}/projects/thumbnail?kind=soundstage&id=SS%20Draft%20Empty",
        ):
            with self.subTest(bad_url=bad_url):
                self.assertEqual(self.client.get(bad_url).status_code, 404)

    def test_remote_thumbnail_proxy_and_transfer_thumbnail_route(self):
        import httpx
        from h3_app.project_transfer.constants import TRANSFER_HEADER
        from h3_app.virtual_hosts import store as vh_store
        from h3_ui.project_transfer import install_project_transfer_routes

        webp_bytes = self._make_image_bytes("WEBP", (48, 72), (180, 60, 140, 255))
        vst = vh_store.VirtualHostStore.for_runtime(self.runtime)
        vh_id = "custom-proxy-host"
        (vst.custom_dir / f"{vh_id}.bcpuppet").write_bytes(self._make_bcpuppet_bytes("ProxyHost"))
        (vst.custom_dir / f"{vh_id}.webp").write_bytes(webp_bytes)
        vst.upsert_custom_avatar_entry({"id": vh_id, "name": "ProxyHost", "style": "anime"})

        # Mount transfer routes on the same app to verify /api/projects/transfer/thumbnail
        install_project_transfer_routes(
            self.app,
            store=self.store,
            runtime_config=lambda: self.runtime,
        )
        t_resp = self.client.get(f"/api/projects/transfer/thumbnail?kind=virtual_host&id={vh_id}")
        self.assertEqual(t_resp.status_code, 200)
        self.assertEqual(t_resp.headers.get(TRANSFER_HEADER), "1")
        self.assertEqual(t_resp.headers["content-type"], "image/webp")
        self.assertEqual(t_resp.content, webp_bytes)
        self.assertEqual(
            self.client.get("/api/projects/transfer/thumbnail?kind=virtual_host&id=missing").status_code,
            404,
        )

        # Remote listing returns proxied thumbnail_url without leaking URL or credentials
        with patch(
            "h3_ui.system.page.fetch_remote_projects",
            return_value={
                "app": "Remote Studio",
                "push": True,
                "projects": [
                    {
                        "kind": "virtual_host",
                        "id": vh_id,
                        "name": "ProxyHost",
                        "has_thumbnail": True,
                        "thumb_version": "abc-123",
                        "thumb_fit": "portrait",
                    }
                ],
            },
        ):
            remote = self.ok(
                self.client.post(
                    f"{API}/projects/remote",
                    json={
                        "url": "https://remote.example.com",
                        "modal_key": "secret-key",
                        "modal_secret": "secret-val",
                    },
                )
            )
        thumb_url = remote["projects"][0]["thumbnail_url"]
        self.assertTrue(thumb_url.startswith(f"{API}/projects/remote/thumbnail?"))
        self.assertNotIn("remote.example.com", thumb_url)
        self.assertNotIn("secret-key", thumb_url)
        self.assertNotIn("secret-val", thumb_url)

        # Mock outbound httpx.Client to serve remote thumbnail bytes
        real_client_cls = httpx.Client

        def fake_transport(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/projects/transfer/thumbnail")
            self.assertEqual(dict(request.url.params), {"kind": "virtual_host", "id": vh_id, "v": "abc-123"})
            self.assertEqual(request.headers.get("Modal-Key"), "secret-key")
            self.assertEqual(request.headers.get("Modal-Secret"), "secret-val")
            return httpx.Response(200, headers={"content-type": "image/webp"}, content=webp_bytes)

        with patch(
            "h3_ui.system.page.httpx.Client",
            side_effect=lambda **kw: real_client_cls(transport=httpx.MockTransport(fake_transport), **kw),
        ):
            proxied = self.client.get(thumb_url)
        self.assertEqual(proxied.status_code, 200)
        self.assertEqual(proxied.headers["content-type"], "image/webp")
        self.assertEqual(proxied.content, webp_bytes)

        # Invalid token returns 404
        self.assertEqual(
            self.client.get(f"{API}/projects/remote/thumbnail?token=bogus&kind=virtual_host&id={vh_id}").status_code,
            404,
        )
        # Different browser owner cannot reuse the token
        other_client = TestClient(self.app)
        other_client.get(f"{API}/boot")
        self.assertEqual(other_client.get(thumb_url).status_code, 404)

    def test_runtime_tier_classification_and_inventory_counts(self):
        self.assertEqual(model_runtime("drama3_asr"), RUNTIME_UNIFIED)
        self.assertEqual(model_runtime("soundstage_sam31"), RUNTIME_UNIFIED)
        self.assertEqual(model_runtime("soundstage_depthpro2_l"), RUNTIME_UNIFIED)
        self.assertEqual(model_runtime("kandinsky_imagesr_int8"), RUNTIME_UNIFIED)
        self.assertEqual(model_runtime("h3_image_dit"), RUNTIME_COMFYUI)
        self.assertEqual(model_runtime("ltx25_distilled_int8"), RUNTIME_COMFYUI)
        self.assertEqual(model_runtime("remake_swap_lora"), RUNTIME_COMFYUI)
        self.assertEqual(model_runtime("basalt_qwen4_35b_official"), RUNTIME_SELFHOST)
        self.assertEqual(model_runtime("dubbing_audio_separator", "Dubbing"), RUNTIME_SELFHOST)
        self.assertEqual(model_runtime("vidu_s3_avatar_mini", "Vidu S3"), RUNTIME_SELFHOST)

        self.assertTrue(model_supports_tela("h3_image_dit"))
        self.assertTrue(model_supports_tela("remake_swap_lora"))
        self.assertTrue(model_supports_tela("ideogram46_dit_int8"))
        self.assertTrue(model_supports_tela("relayvsr_model"))
        self.assertTrue(model_supports_tela("seedvr2_7b_int8"))
        self.assertFalse(model_supports_tela("ltx25_distilled_int8"))
        self.assertFalse(model_supports_tela("drama3_asr"))
        self.assertFalse(model_supports_tela("soundstage_sam31"))
        self.assertFalse(model_supports_tela("basalt_qwen4_35b_official"))

        models = self.boot["models"]
        self.assertEqual(models["runtime_counts"]["all"], 3)
        self.assertEqual(models["runtime_counts"][RUNTIME_UNIFIED], 1)
        self.assertEqual(models["runtime_counts"][RUNTIME_TELA], 1)
        self.assertEqual(models["runtime_counts"][RUNTIME_COMFYUI], 2)
        self.assertEqual(models["runtime_counts"][RUNTIME_SELFHOST], 0)
        by_key = {item["key"]: item for item in models["items"]}
        self.assertEqual(by_key["drama3_asr"]["runtime"], RUNTIME_UNIFIED)
        self.assertFalse(by_key["drama3_asr"]["tela_supported"])
        self.assertEqual(by_key["h3_image_dit"]["runtime"], RUNTIME_COMFYUI)
        self.assertTrue(by_key["h3_image_dit"]["tela_supported"])
        self.assertFalse(by_key["ltx25_distilled_int8"]["tela_supported"])

        engines = {eng["id"]: eng for eng in self.boot["engines"]}
        self.assertEqual(engines["drama3"]["runtime"], RUNTIME_UNIFIED)
        self.assertFalse(engines["drama3"]["tela_supported"])
        self.assertEqual(engines["podcast"]["runtime"], RUNTIME_UNIFIED)
        self.assertEqual(engines["dub"]["runtime"], RUNTIME_UNIFIED)
        self.assertEqual(engines["h3"]["runtime"], RUNTIME_COMFYUI)
        self.assertTrue(engines["h3"]["tela_supported"])
        self.assertTrue(engines["storyboard"]["tela_supported"])
        self.assertTrue(engines["remake"]["tela_supported"])
        self.assertTrue(engines["ideogram46"]["tela_supported"])
        self.assertFalse(engines["ltx"]["tela_supported"])
        self.assertEqual(engines["avatar"]["runtime"], RUNTIME_SELFHOST)
        self.assertFalse(engines["avatar"]["tela_supported"])
        self.assertEqual(engines["gpt_image"]["runtime"], RUNTIME_CLOUD)
        self.assertFalse(engines["gpt_image"]["tela_supported"])

    def test_unified_serve_status_and_lifecycle_actions(self):
        # Default standby when no daemon is running
        serve = self.ok(self.client.get(f"{API}/serve"))["serve"]
        self.assertEqual(serve["state"], "standby")
        self.assertGreaterEqual(serve["runner_count"], 20)
        self.assertFalse(serve["can_control"])

        # CPU Workshop disables local h3-serve
        with patch.dict(os.environ, {"H3_CPU_ONLY": "1"}):
            disabled = self.ok(self.client.get(f"{API}/serve"))["serve"]
            self.assertEqual(disabled["state"], "disabled")

        # Live managed h3-serve daemon with loaded and sleeping models
        class FakeServeManager:
            def __init__(self):
                self.is_running = True
                self.base_url = "http://127.0.0.1:8090"
                self.settings = SimpleNamespace(port=8090, endpoint_url="")
                self.models = {
                    "dangvansam/drama-3-nvfp4": {"state": "ready", "footprint_mib": 29184.0, "active_requests": 0},
                    "fishaudio/s2-pro": {"state": "sleeping", "footprint_mib": 11776.0, "active_requests": 0},
                }

            def running(self):
                return self.is_running

            def health_info(self, *, model_id=None, timeout=1.0):
                if not self.is_running:
                    return None
                return {
                    "status": "ok",
                    "device": "cuda:0",
                    "free_vram_mib": 40960.0,
                    "total_vram_mib": 81920.0,
                    "models": dict(self.models),
                }

            def sleep_model(self, mid):
                if mid in self.models:
                    self.models[mid]["state"] = "sleeping"
                    return True
                return False

            def sleep_all(self):
                for v in self.models.values():
                    v["state"] = "sleeping"
                return True

            def wake_model(self, mid):
                if mid in self.models:
                    self.models[mid]["state"] = "ready"
                    return True
                return False

            def unload_model(self, mid):
                return self.models.pop(mid, None) is not None

            def release_vram(self, need_free_mib=0.0, *, exclude=None, unload=False):
                if unload:
                    self.models.clear()
                return True

            def stop_idle(self):
                self.is_running = False
                self.models.clear()
                return "ok"

        fake_mgr = FakeServeManager()
        services = SystemPageServices(
            backend_status=lambda: self.backend_text,
            unload_all_models=self.unloaded,
            store=self.store,
            runtime_config=lambda: self.runtime,
            index=lambda: self.index,
            model_specs=self.specs,
            models_root=lambda: self.models_root,
            serve_manager=lambda: fake_mgr,
        )
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_system_page(app, pages=SystemPageState(services))
        client = TestClient(app)

        live = self.ok(client.get(f"{API}/serve"))["serve"]
        self.assertEqual(live["state"], "running")
        self.assertEqual(live["ready_count"], 1)
        self.assertEqual(live["sleeping_count"], 1)
        self.assertTrue(live["can_control"])

        slept = self.ok(client.post(f"{API}/serve/sleep", json={"model": "dangvansam/drama-3-nvfp4"}))["serve"]
        self.assertEqual(slept["state"], "sleeping")
        self.assertEqual(slept["ready_count"], 0)
        self.assertEqual(slept["sleeping_count"], 2)

        woke = self.ok(client.post(f"{API}/serve/wake", json={"model": "fishaudio/s2-pro"}))["serve"]
        self.assertEqual(woke["state"], "running")
        self.assertEqual(woke["ready_count"], 1)

        unloaded = self.ok(client.post(f"{API}/serve/unload", json={"model": "fishaudio/s2-pro"}))["serve"]
        self.assertEqual(len(unloaded["loaded_models"]), 1)

        stopped = self.ok(client.post(f"{API}/serve/stop"))["serve"]
        self.assertEqual(stopped["state"], "standby")
        self.assertFalse(stopped["can_control"])

    def test_tela_status_mode_switching_and_lifecycle_actions(self):
        from h3_app.tela_sidecar import reset_h3_backend_mode_for_tests

        self.addCleanup(reset_h3_backend_mode_for_tests)
        reset_h3_backend_mode_for_tests()

        # Boot payload includes tela status and capabilities
        self.assertIn("tela", self.boot)
        self.assertEqual(self.boot["tela"]["engine"], "tela")
        self.assertIn("supported", self.boot["tela"]["capabilities"])
        self.assertIn("comfyui_only", self.boot["tela"]["capabilities"])

        # CPU Workshop disables Tela
        with patch.dict(os.environ, {"H3_CPU_ONLY": "1"}):
            disabled = self.ok(self.client.get(f"{API}/tela"))["tela"]
            self.assertEqual(disabled["state"], "disabled")
            self.assertFalse(disabled["can_control"])

        # Mode switching persists and updates status
        comfy_res = self.ok(self.client.post(f"{API}/tela/mode", json={"mode": "comfyui"}))
        self.assertEqual(comfy_res["tela"]["mode"], "comfyui")
        self.assertEqual(comfy_res["tela"]["state"], "bypassed")

        tela_res = self.ok(self.client.post(f"{API}/tela/mode", json={"mode": "tela"}))
        self.assertEqual(tela_res["tela"]["mode"], "tela")

        auto_res = self.ok(self.client.post(f"{API}/tela/mode", json={"mode": "auto"}))
        self.assertEqual(auto_res["tela"]["mode"], "auto")

        self.refused(self.client.post(f"{API}/tela/mode", json={"mode": "bogus"}), "Backend must be one of")

        # Live managed Tela sidecar with VRAM loaded -> free VRAM -> stop
        class FakeTelaServer:
            def __init__(self):
                self.port = 8192
                self.base_url = "http://127.0.0.1:8192"
                self.is_running = True
                self.vram_loaded = True
                self.jobs_in_progress = 0

            def running(self):
                return self.is_running

            def health(self, *, timeout=1.0):
                if not self.is_running:
                    return None
                return {
                    "ready": True,
                    "vram_loaded": self.vram_loaded,
                    "jobs_in_progress": self.jobs_in_progress,
                }

            def idle_action(self, action):
                if self.jobs_in_progress:
                    return "busy"
                changed = self.free_vram() if action == "free" else self.stop()
                return "ok" if changed else "idle"

            def free_vram(self):
                if not self.is_running or not self.vram_loaded:
                    return False
                self.vram_loaded = False
                return True

            def stop(self):
                was = self.is_running
                self.is_running = False
                self.vram_loaded = False
                return was

        fake_tela = FakeTelaServer()
        services = SystemPageServices(
            backend_status=lambda: self.backend_text,
            unload_all_models=self.unloaded,
            store=self.store,
            runtime_config=lambda: self.runtime,
            index=lambda: self.index,
            model_specs=self.specs,
            models_root=lambda: self.models_root,
            tela_server=lambda: fake_tela,
        )
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_system_page(app, pages=SystemPageState(services))
        client = TestClient(app)

        live = self.ok(client.get(f"{API}/tela"))["tela"]
        self.assertEqual(live["state"], "running")
        self.assertTrue(live["vram_loaded"])
        self.assertTrue(live["can_control"])
        self.assertTrue(live["can_free_vram"])

        freed = self.ok(client.post(f"{API}/tela/free"))["tela"]
        self.assertEqual(freed["state"], "idle")
        self.assertFalse(freed["vram_loaded"])
        self.assertTrue(freed["can_control"])
        self.assertFalse(freed["can_free_vram"])

        stopped = self.ok(client.post(f"{API}/tela/stop"))["tela"]
        self.assertFalse(stopped["running"])
        self.assertFalse(stopped["can_control"])


if __name__ == "__main__":
    unittest.main()
