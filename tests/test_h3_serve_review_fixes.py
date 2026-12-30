"""Regression tests for the 5 `h3-serve` correctness & resource-ownership review findings.

Covers:
1. P1 — Strict model ID resolution & `allowed_kinds` enforcement (no cross-model `/health`, `/sleep`,
   `/unload`, or endpoint dispatch fallback when an explicit `model` ID is requested).
2. P1 — Cold-startup `--model-options` preservation + spec-aware `/v1/models/register` hot-reload
   when idle and `409 Conflict` when busy.
3. P1 — Explicit `PagedKVPool` capacity sizing, LRU prefix-snapshot eviction on page pressure,
   admission backpressure across concurrent requests, and `EngineOverloadedError` (`503`) on exhaustion.
4. P1 — Supervisor request leases (`acquire_lease`) and busy-safe VRAM reclamation (`/sleep`,
   `/release`, `/unload`, and `release_h3_serve_for_job`).
5. P2 — Fish ATD free-slot pool (`503` on slot saturation instead of overwriting active slots),
   explicit `close` / `reset`, idle TTL reclamation, and O(1) rolling `300`-frame PCM buffer parity.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import torch

from h3_app.serve import cli as serve_cli
from h3_app.serve import client as serve_client
from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import EngineOverloadedError, ModelSupervisor, PagedKVPool
from h3_app.serve.models.fish_realtime import FishAtdTurnDetector, FishLogMelFrontend, FishRealtimeRunner
from h3_app.serve.registry import ModelSpec, effective_spec_signature, register_model_spec
from tests.test_h3_serve_stage3 import _build_synthetic_fish_checkpoint


def _write_wordlevel_fish_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"w{i}": i for i in range(90)}
    vocab.update(
        {
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<|audio_start|>": 4,
            "<|audio_end|>": 5,
            "<|audio_pad|>": 6,
            "<think>": 7,
            "</think>": 8,
            "system": 16,
            "user": 17,
            "assistant": 18,
            "hello": 19,
        }
    )
    tk = Tokenizer(models.WordLevel(vocab, unk_token="w1"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.save(str(folder / "tokenizer.json"))


class _DummyRunner:
    """Lightweight controllable `ManagedModelRunner` for gateway contract & concurrency lease tests."""

    def __init__(
        self,
        model_id: str,
        *,
        enter_event: threading.Event | None = None,
        proceed_event: threading.Event | None = None,
    ) -> None:
        self.model_id = model_id
        self._sleeping = False
        self._active = 0
        self.stopped = False
        self._lock = threading.Lock()
        self._enter_event = enter_event
        self._proceed_event = proceed_event

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active

    def footprint_mib(self) -> float:
        return 1024.0

    def sleep(self) -> None:
        if self.active_requests > 0:
            raise RuntimeError(f"{self.model_id} is busy")
        self._sleeping = True

    def wake_up(self) -> None:
        self._sleeping = False

    def stop(self) -> None:
        self.stopped = True

    def stats(self) -> dict[str, object]:
        return {"stopped": self.stopped}

    def design_voice_http(self, *, body: dict, cancel_event: threading.Event | None = None) -> bytes:
        del body, cancel_event
        return b"RIFF_VOICE_DESIGN"

    def generate_sfx_http(self, *, body: dict, cancel_event: threading.Event | None = None) -> bytes:
        del body, cancel_event
        with self._lock:
            self._active += 1
        try:
            if self._enter_event is not None:
                self._enter_event.set()
            if self._proceed_event is not None:
                self._proceed_event.wait(timeout=5.0)
            if self.stopped or self._sleeping:
                raise RuntimeError("Runner was unloaded or slept mid-request!")
            return b"RIFF_SFX_OK"
        finally:
            with self._lock:
                self._active -= 1


class ModelSupervisorTests(unittest.TestCase):
    def test_shutdown_drain_is_owner_only_and_atomic_with_leases(self):
        import os
        from unittest.mock import patch
        from h3_app.serve.memory import ModelBusyError

        sup = ModelSupervisor(device="cpu")
        sup.register_runner("audio", _DummyRunner("audio"))
        with patch.dict(os.environ, H3_SERVE_CONTROL_TOKEN="test-only"):
            app = build_h3_serve_app(sup)
        with TestClient(app) as client:
            headers = {"X-H3-Control": "test-only"}
            self.assertEqual(client.post("/internal/drain").status_code, 403)
            with sup.lease("audio"):
                self.assertEqual(client.post("/internal/drain", headers=headers).status_code, 409)
            self.assertEqual(client.post("/internal/drain", headers=headers).status_code, 204)
            with self.assertRaises(ModelBusyError):
                sup.acquire_lease("audio")

    def test_acquire_during_reconfiguration_uses_new_factory(self) -> None:
        sup = ModelSupervisor(device="cpu")
        old = _DummyRunner("old")
        new = _DummyRunner("new")
        sup.register_factory("voice", lambda: old, spec_signature="v1")
        self.assertIs(sup.acquire("voice"), old)
        stopping = threading.Event()
        acquiring = threading.Event()

        def acquire():
            acquiring.set()
            return sup.acquire("voice")

        def stop():
            stopping.set()
            self.assertTrue(acquiring.wait(3))

        with patch.object(old, "stop", side_effect=stop), ThreadPoolExecutor(max_workers=2) as pool:
            update = pool.submit(
                sup.register_factory, "voice", lambda: new, spec_signature="v2", reconfigure=True,
            )
            self.assertTrue(stopping.wait(3))
            request = pool.submit(acquire)
            update.result(timeout=3)
            self.assertIs(request.result(timeout=3), new)
        self.assertEqual(sup.get_spec_signature("voice"), "v2")

    def test_leases_belong_to_one_load_even_when_factory_reuses_runner(self) -> None:
        sup = ModelSupervisor(device="cpu")
        runner = _DummyRunner("voice")
        sup.register_factory("voice", lambda: runner)
        stale = sup.acquire_lease("voice")
        self.assertTrue(sup.unload_model("voice", force=True))
        self.assertEqual(sup.lease_count("voice"), 0)
        self.assertEqual(sup.status_snapshot()["models"]["voice"], {"state": "unloaded"})

        with sup.lease("voice"):
            stale.release()
            other = sup.acquire_lease("voice")
            other.release()
            other.release()
            self.assertEqual(sup.lease_count("voice"), 1)
            self.assertEqual(sup.busy_models(), ["voice"])
            self.assertEqual(sup.sleep_all(), [])
        self.assertFalse(sup.is_model_busy("voice"))

    def test_eviction_skips_leased_models_and_respects_recent_wake(self) -> None:
        sup = ModelSupervisor(device="cpu")
        sup.register_runner("busy", _DummyRunner("busy"))
        with sup.lease("busy"), patch(
            "h3_app.serve.memory.query_cuda_free_total_mib",
            side_effect=[(0, 4096), (1024, 4096), (1024, 4096)],
        ), patch("h3_app.serve.memory.available_host_ram_gib", return_value=8):
            for mid in ("recent", "idle"):
                sup.register_runner(mid, _DummyRunner(mid))
            sup.wake_model("recent")
            sup.release_vram(1024)
        states = sup.status_snapshot()["models"]
        self.assertEqual(states["idle"]["state"], "sleeping")
        self.assertEqual(states["recent"]["state"], "ready")
        self.assertEqual(states["busy"]["state"], "ready")


class H3ServeReviewFixesTests(unittest.TestCase):
    def test_finding1_strict_model_resolution_and_kind_enforcement(self) -> None:
        sup = ModelSupervisor(device="cpu")
        qwen_id = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        sa_id = "stabilityai/stable-audio-3-medium"
        qwen_runner = _DummyRunner(qwen_id)
        sup.register_runner(qwen_id, qwen_runner)

        app = build_h3_serve_app(sup, model_kinds={qwen_id: "qwen_voice"})
        with TestClient(app) as client:
            # 1. `/health?model=<unregistered>` MUST return 404 (not the sole registered model!)
            r_missing = client.get("/health", params={"model": sa_id})
            self.assertEqual(r_missing.status_code, 404)
            self.assertEqual(r_missing.json()["status"], "missing")

            r_ok = client.get("/health", params={"model": qwen_id})
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["model"], qwen_id)

            # 2. `/sleep` and `/unload` for an unknown model MUST 404 and leave VoiceDesign untouched!
            self.assertEqual(client.post("/sleep", params={"model": sa_id}).status_code, 404)
            self.assertFalse(qwen_runner.is_sleeping)
            self.assertEqual(client.post(f"/v1/models/{sa_id}/unload").status_code, 404)
            self.assertIsNotNone(sup.get_loaded(qwen_id))

            # 3. Calling `/v1/audio/sfx` with an explicit `qwen_voice` model ID MUST return 400 (kind mismatch), not 500!
            r_wrong_kind = client.post("/v1/audio/sfx", json={"model": qwen_id, "prompt": "rain"})
            self.assertEqual(r_wrong_kind.status_code, 400)
            self.assertIn("qwen_voice", r_wrong_kind.json()["error"]["message"])

            # 4. Calling `/v1/audio/sfx` with unregistered Stable Audio ID returns 404!
            r_unreg_sfx = client.post("/v1/audio/sfx", json={"model": sa_id, "prompt": "rain"})
            self.assertEqual(r_unreg_sfx.status_code, 404)

            # 5. Omitting `model` on VoiceDesign endpoint still auto-selects the matching `qwen_voice` runner!
            r_auto = client.post("/v1/audio/voices/design", json={"text": "hello", "instruct": "warm"})
            self.assertEqual(r_auto.status_code, 200)
            self.assertEqual(r_auto.content, b"RIFF_VOICE_DESIGN")

            # 6. Verify `H3ServeManager.ensure_model_ready` registers the second model when the first is ready!
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = serve_client.H3ServeSettings(
                    script_dir=root,
                    data_dir=root / "data",
                )
                mgr = serve_client.H3ServeManager(cfg)
                registered_calls: list[str] = []

                def _fake_health_info(*, model_id: str | None = None, timeout: float = 2.0):
                    del timeout
                    resp = client.get("/health", params={"model": model_id} if model_id else None)
                    return resp.json() if resp.status_code == 200 else None

                def _fake_register_remote(**kwargs):
                    registered_calls.append(kwargs["model_id"])
                    sa_runner = _DummyRunner(kwargs["model_id"])
                    sup.register_runner(kwargs["model_id"], sa_runner)
                    return {"status": "ok"}

                with (
                    patch.object(mgr, "running", return_value=True),
                    patch.object(mgr, "healthy", return_value=True),
                    patch.object(mgr, "health_info", side_effect=_fake_health_info),
                    patch.object(mgr, "_register_remote", side_effect=_fake_register_remote),
                    patch("h3_app.serve.client.gpu_runtime.gpu_memory", return_value=(96000.0, 96000.0)),
                    patch("h3_app.serve.client.gpu_runtime.persist_caches"),
                ):
                    sa_dir = root / "sa3"
                    sa_dir.mkdir()
                    mgr.ensure_model_ready(
                        model_id=sa_id,
                        kind="stable_audio3",
                        model_path=sa_dir,
                        estimated_footprint_mib=2048.0,
                    )
                self.assertEqual(registered_calls, [sa_id])

    def test_finding2_cold_startup_preserves_options_and_reregistration_reloads_or_409s(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            thinker_dir = _build_synthetic_fish_checkpoint(root / "thinker", is_atd=False)
            atd_dir = _build_synthetic_fish_checkpoint(root / "atd", is_atd=True)
            _write_wordlevel_fish_tokenizer(thinker_dir)

            # 1. Verify `H3ServeManager.command` & `cli.parse_args` preserve `--model-options` JSON on cold start!
            cfg = serve_client.H3ServeSettings(
                script_dir=root,
                data_dir=root / "data",
            )
            mgr = serve_client.H3ServeManager(cfg)
            opts = {
                "atd_model_path": str(atd_dir),
                "max_seq_len": 4096,
                "s2pro_model_id": "fishaudio/s2-pro",
            }
            cmd = mgr.command(
                initial_spec=("fish_realtime", "fishaudio/realtime1-mini-thinker", thinker_dir),
                initial_options=opts,
                estimated_footprint_mib=71680.0,
            )
            self.assertIn("--model-options", cmd)
            parsed = serve_cli.parse_args(cmd[3:])
            self.assertEqual(json.loads(parsed.model_options)["atd_model_path"], str(atd_dir))
            self.assertEqual(json.loads(parsed.model_options)["max_seq_len"], 4096)
            self.assertEqual(parsed.max_streams, 0)  # does not clobber per-kind default!

            # 2. Verify `/v1/models/register` hot-reloads an idle runner when options change, and returns 409 when busy!
            sup = ModelSupervisor(device="cpu")
            mid = "fishaudio/realtime1-mini-thinker"
            spec_no_atd = ModelSpec(model_id=mid, kind="fish_realtime", model_path=thinker_dir, options={})
            register_model_spec(sup, spec_no_atd)
            runner_v1 = sup.acquire(mid)
            self.assertIsNone(runner_v1.atd_detector)  # type: ignore[attr-defined]

            app = build_h3_serve_app(sup, model_kinds={mid: "fish_realtime"})
            pcm_b64 = base64.b64encode(np.zeros(5360, dtype="<i2").tobytes()).decode("ascii")
            with TestClient(app) as client:
                # Without ATD, turn detection returns 400
                r_fail = client.post(
                    "/v1/audio/turn_detection",
                    json={"model": mid, "session_id": "s0", "pcm_base64": pcm_b64},
                )
                self.assertEqual(r_fail.status_code, 400)

                # While holding a lease (busy), incompatible re-registration returns 409 Conflict!
                with sup.lease(mid):
                    r_busy = client.post(
                        "/v1/models/register",
                        json={
                            "model_id": mid,
                            "kind": "fish_realtime",
                            "model_path": str(thinker_dir),
                            "options": opts,
                            "load": True,
                        },
                    )
                    self.assertEqual(r_busy.status_code, 409)

                # Once idle, re-registering with `atd_model_path` replaces the runner and turn detection succeeds!
                r_re = client.post(
                    "/v1/models/register",
                    json={
                        "model_id": mid,
                        "kind": "fish_realtime",
                        "model_path": str(thinker_dir),
                        "options": opts,
                        "load": True,
                    },
                )
                self.assertEqual(r_re.status_code, 200)
                runner_v2 = sup.get_loaded(mid)
                self.assertIsNot(runner_v2, runner_v1)
                self.assertIsNotNone(runner_v2.atd_detector)  # type: ignore[attr-defined]

                r_ok = client.post(
                    "/v1/audio/turn_detection",
                    json={"model": mid, "session_id": "s0", "pcm_base64": pcm_b64},
                )
                self.assertEqual(r_ok.status_code, 200)
                self.assertIn("decoded_token", r_ok.json())
            sup.stop_all()

    def test_finding3_kv_pool_capacity_prefix_eviction_and_concurrent_backpressure(self) -> None:
        # 1. Default `max_total_pages` scales with all configured slots (`16 + 1 scratch` * `64` = `1088`, not `256`!)
        pool_default = PagedKVPool(
            num_layers=2,
            num_kv_heads=2,
            head_dim=8,
            max_streams=16,
            max_context_tokens=4096,
            initial_pages=64,
            device=torch.device("cpu"),
            dtype=torch.float32,
            reserve_scratch_slot=True,
        )
        self.assertEqual(pool_default.max_total_pages, 17 * 64)

        # 2. Tight `max_pages` automatically evicts cached `PrefixKVSnapshot` pages on demand, and fails explicitly when full
        evicted_snaps: list[int] = []
        pool = PagedKVPool(
            num_layers=1,
            num_kv_heads=1,
            head_dim=8,
            max_streams=2,
            max_context_tokens=256,
            initial_pages=3,
            max_pages=3,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertTrue(pool.ensure_slot_tokens(0, 128))  # 2 pages
        snap = pool.capture_prefix(0, 128)  # pins 2 full pages
        pool.free_slot(0)  # slot freed, 2 pages still held by `snap`!
        self.assertEqual(len(pool.free_pages), 1)

        held = [snap]

        def _evict_cb() -> bool:
            if not held:
                return False
            pool.release_prefix_snapshot(held.pop(0))
            evicted_snaps.append(1)
            return True

        pool.set_evict_callback(_evict_cb)
        # Requesting 3 pages (192 tokens) triggers `_evict_cb`, frees `snap`'s 2 pages, and succeeds!
        self.assertTrue(pool.ensure_slot_tokens(1, 192))
        self.assertEqual(len(evicted_snaps), 1)
        self.assertTrue(bool((pool.block_table[1, :3] >= 0).all()))
        # Slot 0 requesting another page while all 3 pages are actively owned by Slot 1 returns `False` explicitly!
        self.assertFalse(pool.ensure_slot_tokens(0, 64))

        # 3. Concurrent `FishRealtimeRunner` requests under tight KV page cap defer cleanly instead of corrupting `-1` pages!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            thinker_dir = _build_synthetic_fish_checkpoint(root / "thinker", is_atd=False)
            _write_wordlevel_fish_tokenizer(thinker_dir)
            runner = FishRealtimeRunner.load(
                thinker_dir,
                device="cpu",
                max_streams=4,
                max_seq_len=256,
                initial_kv_pages=2,
            )
            # Restrict pool to 2 pages total so 4 concurrent requests cannot fit simultaneously, forcing admission backpressure!
            runner.backbone.kv_pool.max_total_pages = 2
            try:
                def _chat_one(idx: int) -> dict:
                    return runner.chat_completions_http(
                        body={
                            "messages": [{"role": "user", "content": f"hello w{idx}"}],
                            "max_tokens": 6,
                            "temperature": 0.0,
                        }
                    )

                with ThreadPoolExecutor(max_workers=4) as ex:
                    outs = list(ex.map(_chat_one, range(4)))
                self.assertEqual(len(outs), 4)
                for out in outs:
                    self.assertGreaterEqual(out["usage"]["completion_tokens"], 1)

                # And if `max_total_pages = 0` (impossible for even 1 request), raises `EngineOverloadedError` explicitly!
                runner.backbone.kv_pool.drop_all()
                runner.backbone.kv_pool.max_total_pages = 0
                with self.assertRaises(EngineOverloadedError):
                    _chat_one(99)
            finally:
                runner.stop()

            # 4. Also verify `Drama3ModelRunner` concurrent KV backpressure + explicit exhaustion!
            from h3_app.serve.models.drama3 import Drama3ModelRunner
            from tests.test_drama3_native import _FakeTokenizer, _build_synthetic_nvfp4_checkpoint

            d3_dir = _build_synthetic_nvfp4_checkpoint(root / "drama3")
            d3_runner = Drama3ModelRunner.load(
                d3_dir,
                device="cpu",
                max_streams=4,
                max_seq_len=256,
                initial_kv_pages=2,
                load_codec=False,
                capture_graphs=False,
                tokenizer=_FakeTokenizer(),
            )
            d3_runner.bb_kv_pool.max_total_pages = 2
            d3_runner.tw_kv_pool.max_total_pages = 2
            try:
                def _gen_d3(idx: int) -> torch.Tensor:
                    return d3_runner.generate_codes(text=f"Line {idx}", max_new_tokens=4, seed=10 + idx)

                with ThreadPoolExecutor(max_workers=4) as ex:
                    d3_outs = list(ex.map(_gen_d3, range(4)))
                self.assertEqual(len(d3_outs), 4)

                d3_runner.bb_kv_pool.drop_all()
                d3_runner.bb_kv_pool.max_total_pages = 0
                with self.assertRaises(EngineOverloadedError):
                    _gen_d3(99)
            finally:
                d3_runner.stop()

    def test_finding4_request_leases_prevent_sleep_and_unload_during_active_generation(self) -> None:
        entered = threading.Event()
        proceed = threading.Event()
        sup = ModelSupervisor(device="cpu")
        active_id = "stabilityai/stable-audio-3-medium"
        idle_id = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        active_runner = _DummyRunner(active_id, enter_event=entered, proceed_event=proceed)
        idle_runner = _DummyRunner(idle_id)
        sup.register_runner(active_id, active_runner)
        sup.register_runner(idle_id, idle_runner)

        app = build_h3_serve_app(
            sup,
            model_kinds={active_id: "stable_audio3", idle_id: "qwen_voice"},
        )
        with TestClient(app) as client:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut = ex.submit(
                    client.post,
                    "/v1/audio/sfx",
                    json={"model": active_id, "prompt": "thunder"},
                )
                self.assertTrue(entered.wait(timeout=3.0))
                self.assertTrue(sup.is_model_busy(active_id))
                self.assertGreaterEqual(sup.lease_count(active_id), 1)

                # 1. Global `/sleep` sleeps ONLY the idle runner and returns 409 reporting `active_id` as busy!
                r_sleep = client.post("/sleep")
                self.assertEqual(r_sleep.status_code, 409)
                self.assertIn(active_id, r_sleep.json()["busy"])
                self.assertTrue(idle_runner.is_sleeping)
                self.assertFalse(active_runner.is_sleeping)

                # 2. `/release {"unload": true}` unloads ONLY the idle runner and skips `active_id`!
                r_rel = client.post("/release", json={"unload": True})
                self.assertEqual(r_rel.status_code, 200)
                self.assertEqual(r_rel.json()["status"], "partial_busy")
                self.assertIn(idle_id, r_rel.json()["unloaded"])
                self.assertIn(active_id, r_rel.json()["busy"])
                self.assertFalse(active_runner.stopped)

                # 3. Direct `/v1/models/{active_id}/unload` returns 409 while leased!
                r_un = client.post(f"/v1/models/{active_id}/unload")
                self.assertEqual(r_un.status_code, 409)

                # 4. Client `release_h3_serve_for_job` issues `unload=False` (never `unload=True` on a busy server)!
                release_calls: list[tuple[float, bool]] = []
                with tempfile.TemporaryDirectory() as td:
                    mgr = serve_client.H3ServeManager(
                        serve_client.H3ServeSettings(script_dir=Path(td), data_dir=Path(td) / "d")
                    )
                    mgr._active_requests = 1
                    with (
                        patch.object(
                            mgr,
                            "release_vram",
                            side_effect=lambda need_free_mib=0.0, exclude=None, unload=False: release_calls.append(
                                (need_free_mib, unload)
                            )
                            or True,
                        ),
                        patch.object(serve_client, "_MANAGER", mgr),
                    ):
                        serve_client.release_h3_serve_for_job("comfy_video")
                self.assertEqual(release_calls, [(0.0, False)])

                # Let the in-flight generation finish -> 200 OK!
                proceed.set()
                resp_sfx = fut.result(timeout=5.0)
                self.assertEqual(resp_sfx.status_code, 200)
                self.assertEqual(resp_sfx.content, b"RIFF_SFX_OK")

            # After completion, lease count is 0 and unload succeeds!
            self.assertEqual(sup.lease_count(active_id), 0)
            self.assertEqual(client.post(f"/v1/models/{active_id}/unload").status_code, 200)
            self.assertIsNone(sup.get_loaded(active_id))

    def test_finding5_fish_atd_free_slot_pool_overload_close_ttl_and_rolling_pcm_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            thinker_dir = _build_synthetic_fish_checkpoint(root / "thinker", is_atd=False)
            atd_dir = _build_synthetic_fish_checkpoint(root / "atd", is_atd=True)
            _write_wordlevel_fish_tokenizer(thinker_dir)

            runner = FishRealtimeRunner.load(
                thinker_dir,
                atd_model_dir=atd_dir,
                load_atd=True,
                device="cpu",
                max_streams=2,  # `FishAtdTurnDetector` gets `max_sessions = max(2, 2) = 2` slots!
                atd_session_ttl_s=10.0,
                start_worker=False,
            )
            sup = ModelSupervisor(device="cpu")
            mid = "fishaudio/realtime1-mini-thinker"
            sup.register_runner(mid, runner, spec_signature="custom")
            app = build_h3_serve_app(sup, model_kinds={mid: "fish_realtime"})

            rng = np.random.default_rng(123)
            chunk_i16 = (rng.standard_normal(5360) * 4000).astype("<i2")
            pcm_b64 = base64.b64encode(chunk_i16.tobytes()).decode("ascii")

            try:
                with TestClient(app) as client:
                    # 1. Open 2 concurrent ATD sessions -> occupy slots 0 and 1 without collision
                    r_a = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_a", "pcm_base64": pcm_b64},
                    )
                    r_b = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_b", "pcm_base64": pcm_b64},
                    )
                    self.assertEqual(r_a.status_code, 200)
                    self.assertEqual(r_b.status_code, 200)
                    slot_a = runner._atd_sessions["sess_a"].slot
                    slot_b = runner._atd_sessions["sess_b"].slot
                    self.assertNotEqual(slot_a, slot_b)
                    engine_chunk_a_before = runner._atd_sessions["sess_a"]._engine_chunk

                    # 2. Opening a 3rd active session returns 503 Overload instead of overwriting `sess_a`'s slot!
                    r_c_busy = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_c", "pcm_base64": pcm_b64},
                    )
                    self.assertEqual(r_c_busy.status_code, 503)
                    self.assertEqual(runner._atd_sessions["sess_a"]._engine_chunk, engine_chunk_a_before)

                    # 3. Explicit `close=True` releases `sess_a`'s slot so `sess_c` is admitted cleanly!
                    r_close = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_a", "close": True},
                    )
                    self.assertEqual(r_close.status_code, 200)
                    self.assertTrue(r_close.json()["closed"])
                    r_c_ok = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_c", "pcm_base64": pcm_b64},
                    )
                    self.assertEqual(r_c_ok.status_code, 200)
                    self.assertEqual(runner._atd_sessions["sess_c"].slot, slot_a)

                    # 4. Idle TTL expiration reclaims stale sessions automatically!
                    runner._atd_sessions["sess_b"].last_used_monotonic = time.monotonic() - 25.0
                    r_d_ok = client.post(
                        "/v1/audio/turn_detection",
                        json={"model": mid, "session_id": "sess_d", "pcm_base64": pcm_b64},
                    )
                    self.assertEqual(r_d_ok.status_code, 200)
                    self.assertNotIn("sess_b", runner._atd_sessions)
                    self.assertEqual(runner._atd_sessions["sess_d"].slot, slot_b)

                # 5. Verify rolling `_pcm_history` stays bounded (`<= 300` mel frames + 1 chunk) AND matches full-history mel!
                assert runner.atd_detector is not None
                det: FishAtdTurnDetector = runner.atd_detector
                sess_roll = det.create_session(slot=0)
                max_expected_samples = (det.window_mel_frames + det.chunk_mel_frames) * det.mel_frontend.hop_length + det.overhang_samples

                # Also verify STFT slice equivalence directly against untrimmed full PCM across 14 chunks (> 300 mel frames)
                full_pcm = torch.zeros((det.preroll_chunks * det.chunk_samples,), dtype=torch.float32)
                for step_i in range(14):
                    n_s = (det.chunk_samples + det.overhang_samples) if step_i == 0 else det.chunk_samples
                    chunk_f = torch.from_numpy((rng.standard_normal(n_s) * 0.15).astype(np.float32))
                    if step_i == 0:
                        full_pcm = torch.cat((full_pcm, chunk_f[: det.overhang_samples], chunk_f[det.overhang_samples : det.overhang_samples + det.chunk_samples]))
                    else:
                        full_pcm = torch.cat((full_pcm, chunk_f[: det.chunk_samples]))
                    sess_roll.step_chunk_pcm(chunk_f, playing=(step_i % 3 == 0))
                    self.assertLessEqual(int(sess_roll._pcm_history.numel()), max_expected_samples)

                self.assertGreater(sess_roll._dropped_mel_frames, 0)
                full_mel = det.mel_frontend.raw_log10_mel(full_pcm)
                end_m = sess_roll._engine_chunk * det.chunk_mel_frames
                first_m = max(end_m - det.window_mel_frames, 0)
                loc_first = first_m - sess_roll._dropped_mel_frames
                loc_end = end_m - sess_roll._dropped_mel_frames
                roll_mel = det.mel_frontend.raw_log10_mel(
                    sess_roll._pcm_history[: loc_end * det.mel_frontend.hop_length + det.overhang_samples]
                )[:, loc_first:loc_end]
                torch.testing.assert_close(roll_mel, full_mel[:, first_m:end_m], atol=1e-6, rtol=1e-6)
            finally:
                sup.stop_all()


if __name__ == "__main__":
    unittest.main()
