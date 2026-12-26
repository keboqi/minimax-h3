"""The resident audio tools worker against stand-ins for qwen-tts and the pinned stable-audio-tools API."""

from __future__ import annotations

from contextlib import nullcontext
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

try:
    import soundfile
    import torch
except ImportError:  # pragma: no cover - the isolated runtime has both
    torch = None

from h3_app import audio_tools_worker as worker_module
from h3_app.audio_serving import batch_limit

RATE = 1000
PADDING_SECONDS = 6  # upstream adapts the generated length to seconds_total + 6 s
# Keywords generate_diffusion_cond_inpaint forwards through **sampler_kwargs to the
# sampler (pinned commit 3241adba). Anything else reaches the transformer and crashes.
SAMPLER_KWARGS = {"sampler_type", "sigma_min", "sigma_max", "rho", "callback", "cfg_interval",
                  "scale_phi", "cfg_norm_threshold", "lora_configs", "inversion_params"}


def generate_diffusion_cond_inpaint(
        model, steps=250, cfg_scale=6, conditioning=None, conditioning_tensors=None,
        negative_conditioning=None, negative_conditioning_tensors=None, batch_size=1,
        sample_size=2097152, seed=-1, device="cuda", init_audio=None, init_noise_level=1.0,
        inpaint_audio=None, inpaint_mask=None, inpaint_mask_start_seconds=None,
        inpaint_mask_end_seconds=None, return_latents=False, adapt_duration_to_conditioning=None,
        duration_padding_sec=6.0, use_effective_length_for_schedule=None, mask_padding_attention=None,
        apg_scale=1.0, dist_shift=None, **sampler_kwargs):
    unknown = set(sampler_kwargs) - SAMPLER_KWARGS
    if unknown:
        raise TypeError(f"TransformerBlock.forward() got an unexpected keyword argument {sorted(unknown)[0]!r}")
    assert len(conditioning) == batch_size
    seconds = max(row["seconds_total"] for row in conditioning)
    audio = torch.full((batch_size, 2, (seconds + PADDING_SECONDS) * RATE), 0.25)
    for i, row in enumerate(conditioning):
        audio[i, ..., row["seconds_total"] * RATE:] = 0.9
    return audio


class FakeModel:
    pretransform = None

    def to(self, *_args, **_kwargs):
        return self

    def eval(self):
        return self

    def requires_grad_(self, *_args):
        return self


def stable_audio_modules(create_model):
    return {
        "stable_audio_tools": types.ModuleType("stable_audio_tools"),
        "stable_audio_tools.inference": types.ModuleType("stable_audio_tools.inference"),
        "stable_audio_tools.inference.generation": types.SimpleNamespace(
            generate_diffusion_cond_inpaint=generate_diffusion_cond_inpaint),
        "stable_audio_tools.models": types.ModuleType("stable_audio_tools.models"),
        "stable_audio_tools.models.factory": types.SimpleNamespace(create_model_from_config=create_model),
        "stable_audio_tools.models.utils": types.SimpleNamespace(
            copy_state_dict=lambda model, state: None, load_ckpt_state_dict=lambda path: {}),
    }


@unittest.skipIf(torch is None, "torch and soundfile are needed")
class StableAudioWorkerTests(unittest.TestCase):
    def test_clips_are_cut_to_the_requested_duration_and_the_model_stays_loaded(self):
        loads = []
        modules = stable_audio_modules(lambda config: loads.append(config) or FakeModel())
        generation = modules["stable_audio_tools.inference.generation"]
        sampler = generation.generate_diffusion_cond_inpaint = Mock(wraps=generate_diffusion_cond_inpaint)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = worker_module.stable_audio_dir(root)
            model_dir.mkdir(parents=True)
            (model_dir / "model_config.json").write_text(json.dumps({"sample_rate": RATE, "sample_size": 60 * RATE}))
            outputs = [root / "a.wav", root / "b.wav", root / "c.wav"]
            worker = worker_module.Worker(root)
            with patch.dict(os.environ, {"H3_STABLE_AUDIO_BATCH_SIZE": "4"}), \
                    patch.dict(sys.modules, modules), \
                    patch.object(worker, "flash_attention", return_value=False), \
                    patch("torch.cuda.is_available", return_value=True), \
                    patch("torch.cuda.is_bf16_supported", return_value=True):
                worker.handle({"op": "stable_audio", "items": [
                    {"prompt": "rain", "duration": 3, "output": str(outputs[0])},
                    {"prompt": "door", "duration": 1, "output": str(outputs[1])},
                ]})
                worker.handle({"op": "stable_audio", "items": [
                    {"prompt": "wind", "duration": 2, "output": str(outputs[2])},
                ]})
            self.assertEqual([call.kwargs["batch_size"] for call in sampler.call_args_list], [2, 1])
            self.assertEqual(len(loads), 1)
            self.assertEqual(worker.loaded, ["stable_audio"])
            for path, seconds in zip(outputs, (3, 1, 2)):
                samples, rate = soundfile.read(path)
                self.assertEqual((rate, samples.shape), (RATE, (seconds * RATE, 2)))  # stereo kept
                self.assertAlmostEqual(float(np.max(np.abs(samples))), 1.0, places=3)  # normalized after the cut


    def test_sampler_settings_seeds_and_long_clip_limit(self):
        worker = worker_module.Worker(Path("."))
        worker.stable_audio = (FakeModel(), RATE, 60 * RATE)
        modules = stable_audio_modules(None)
        modules["soundfile"] = Mock()
        sampler = Mock(wraps=generate_diffusion_cond_inpaint)
        modules["stable_audio_tools.inference.generation"].generate_diffusion_cond_inpaint = sampler
        items = [dict(prompt=str(i), output=str(i), **opts) for i, opts in enumerate([
            {}, {"seed": 15}, {"steps": 2}, {}, {"cfg_scale": 2}, *[{"duration": 47}] * 3])]
        with patch.object(worker, "torch", return_value=torch), patch.dict(sys.modules, modules), \
                patch.dict(os.environ, {"H3_LOCAL_STUDIO": "1"}, clear=True), \
                patch("secrets.randbelow", return_value=42):
            reply = worker.generate_sounds({"items": items})
        self.assertEqual(reply["outputs"], [str(i) for i in range(len(items))])
        self.assertEqual([(c.kwargs["batch_size"], c.kwargs["seed"]) for c in sampler.call_args_list],
                         [(2, 42), (1, 15), (1, 42), (1, 42), (2, 42), (1, 42)])


    def test_server_batches_sixteen_effects_or_music_beds(self):
        worker = worker_module.Worker(Path("."))
        worker.stable_audio = (FakeModel(), RATE, 60 * RATE)
        modules = stable_audio_modules(None)
        modules["soundfile"] = Mock()
        sampler = Mock(wraps=generate_diffusion_cond_inpaint)
        modules["stable_audio_tools.inference.generation"].generate_diffusion_cond_inpaint = sampler
        with patch.object(worker, "torch", return_value=torch), patch.dict(sys.modules, modules), \
                patch.dict(os.environ, {"H3_GPU_PROFILE": "default"}, clear=True):
            for seconds in (5, 47):
                items = [dict(prompt="test", output=str(i), duration=seconds) for i in range(17)]
                worker.generate_sounds({"items": items})
        self.assertEqual([c.kwargs["batch_size"] for c in sampler.call_args_list], [16, 1, 16, 1])


class WorkerTests(unittest.TestCase):
    def test_batch_defaults_and_overrides(self):
        for name in ("H3_QWEN_VOICE_BATCH_SIZE", "H3_STABLE_AUDIO_BATCH_SIZE"):
            for env, expected in (({"H3_LOCAL_STUDIO": "1"}, 4), ({"H3_GPU_PROFILE": "default"}, 16),
                                  ({"H3_MODAL_GPU": "RTX-PRO-6000"}, 16), ({"COLAB_GPU": "1"}, 16)):
                with self.subTest(name=name, env=env), patch.dict(os.environ, env, clear=True):
                    self.assertEqual(batch_limit(name), expected)
                    os.environ[name] = "invalid"
                    self.assertEqual(batch_limit(name), expected)
                    os.environ[name] = "7"
                    self.assertEqual(batch_limit(name), 7)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_voice_design_loads_offline_once_with_flash_attention_and_passes_text_verbatim(self):
        model = Mock()
        model.generate_voice_design.return_value = ([np.ones(2400, dtype=np.float32) * 0.1], 24000)
        qwen = SimpleNamespace(Qwen3TTSModel=Mock())
        qwen.Qwen3TTSModel.from_pretrained.return_value = model
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
                                     bfloat16="bf16", float16="fp16", inference_mode=nullcontext)
        sound = Mock()
        hub = SimpleNamespace(snapshot_download=Mock(return_value="persistent/snapshot"))
        worker = worker_module.Worker(self.root)
        request = {"op": "voice_design", "text": "你好，出发吧。", "description": "温暖自然的女声。",
                   "language": "Chinese", "output": str(self.root / "voice.wav")}
        with patch.dict(sys.modules, {"qwen_tts": qwen, "torch": fake_torch, "soundfile": sound,
                                      "huggingface_hub": hub, "flash_attn": types.ModuleType("flash_attn")}):
            worker.handle(request)
            worker.handle({**request, "output": str(self.root / "voice2.wav")})
        qwen.Qwen3TTSModel.from_pretrained.assert_called_once_with(
            "persistent/snapshot", device_map="cuda:0", dtype="bf16", attn_implementation="flash_attention_2")
        self.assertEqual(hub.snapshot_download.call_args.kwargs,
                         {"cache_dir": str(worker_module.voice_design_cache(self.root)), "local_files_only": True})
        model.generate_voice_design.assert_called_with(text=request["text"], language="Chinese",
                                                       instruct=request["description"], max_new_tokens=4096)
        self.assertEqual(sound.write.call_args_list[0].args[0], request["output"])
        self.assertEqual(sound.write.call_args_list[0].args[2], 24000)
        self.assertEqual(worker.loaded, ["voice_design"])

    def test_voice_batch_keeps_each_failure_with_its_item(self):
        worker = worker_module.Worker(self.root)

        def design(text, **kwargs):
            texts = text if isinstance(text, list) else [text]
            if "bad" in texts:
                raise RuntimeError("empty audio")
            return [np.ones(20) for _ in texts], 24000

        items = [{"text": "ok", "output": "a.wav"}, {"text": "bad", "output": "b.wav"},
                 {"text": "ok", "output": "c.wav", "items": ["ignored"]}]
        worker.voice_design = Mock()
        worker.voice_design.generate_voice_design.side_effect = design
        for item in items:
            item.update(language="English", description="soft")
        with patch.object(worker, "torch", return_value=SimpleNamespace(inference_mode=nullcontext)), \
                patch.dict(sys.modules, {"soundfile": Mock()}), patch("traceback.print_exc"), \
                patch.dict(os.environ, {"H3_QWEN_VOICE_BATCH_SIZE": "3"}):
            reply = worker.handle({"op": "voice_design", "items": items})
            with self.assertRaisesRegex(RuntimeError, "empty audio"):
                worker.design_voice(items[1])
        first = worker.voice_design.generate_voice_design.call_args_list[0].kwargs
        self.assertEqual(first["text"], ["ok", "ok", "bad"])
        self.assertEqual(reply["outputs"], ["a.wav", None, "c.wav"])
        self.assertEqual(reply["errors"][0], "")
        self.assertIn("empty audio", reply["errors"][1])

    def test_bad_waveform_does_not_regenerate_or_reorder_other_voices(self):
        worker = worker_module.Worker(self.root)
        worker.voice_design = Mock()
        generate = worker.voice_design.generate_voice_design
        generate.return_value = ([np.array([np.nan]), np.ones(10)], 24000)
        items = [dict(text=text, language="English", description=text, output=text + ".wav")
                 for text in ("longer", "bad")]
        sound = Mock()
        with patch.object(worker, "torch", return_value=SimpleNamespace(inference_mode=nullcontext)), \
                patch.dict(sys.modules, {"soundfile": sound}), patch("traceback.print_exc"), \
                patch.dict(os.environ, {"H3_QWEN_VOICE_BATCH_SIZE": "2"}):
            reply = worker.design_voice({"items": items})
        generate.assert_called_once_with(text=["bad", "longer"], language=["English", "English"],
                                         instruct=["bad", "longer"], max_new_tokens=4096)
        self.assertEqual(reply["outputs"], ["longer.wav", None])
        self.assertIn("invalid audio", reply["errors"][1])
        sound.write.assert_called_once()
        self.assertEqual(sound.write.call_args.args[0], "longer.wav")

    def test_load_request_preloads_the_named_model_without_generating(self):
        worker = worker_module.Worker(self.root)
        with patch.object(worker, "load_stable_audio") as load_sound, \
                patch.object(worker, "load_voice_design") as load_voice:
            self.assertEqual(worker.handle({"op": "load", "model": "stable_audio"}), {})
            load_sound.assert_called_once_with()
            load_voice.assert_not_called()
        with self.assertRaises(KeyError):
            worker.handle({"op": "load", "model": "drama3"})

    def test_broken_flash_attention_falls_back_to_sdpa(self):
        worker = worker_module.Worker(self.root)
        with patch.dict(os.environ, {}, clear=False), patch.dict(sys.modules, {"flash_attn": None}), patch("builtins.print"):
            os.environ.pop("H3_GPU_PROFILE", None)
            self.assertFalse(worker.flash_attention())

    def test_datacenter_profiles_use_sdpa_and_kernel_probe_failures_fall_back(self):
        for profile in ("l4", "l40s", "h100", "h200", "b200", "b300"):
            worker = worker_module.Worker(self.root)
            with patch.dict(os.environ, {"H3_GPU_PROFILE": profile}, clear=False), patch("builtins.print"):
                self.assertFalse(worker.flash_attention(), profile)

        broken_fa = types.ModuleType("flash_attn")
        broken_fa.flash_attn_func = Mock(side_effect=RuntimeError("no kernel image is available"))
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
            bfloat16="bf16",
            float16="fp16",
            inference_mode=nullcontext,
            device=lambda name: name,
            empty=lambda shape, device, dtype: (shape, device, dtype),
        )
        worker = worker_module.Worker(self.root)
        with patch.dict(os.environ, {"H3_GPU_PROFILE": "default"}, clear=False), patch.dict(
            sys.modules, {"flash_attn": broken_fa, "torch": fake_torch}
        ), patch("builtins.print"):
            self.assertFalse(worker.flash_attention())
            broken_fa.flash_attn_func.assert_called_once()

    def test_serve_answers_each_request_and_survives_a_failure(self):
        worker = Mock()
        worker.loaded = ["stable_audio"]
        worker.handle.side_effect = [{"outputs": ["a.wav"]}, RuntimeError("CUDA out of memory")]
        replies = io.StringIO()
        lines = [json.dumps({"id": 1, "op": "stable_audio"}).encode(), b"\n",
                 json.dumps({"id": 2, "op": "voice_design"}).encode()]
        with patch.object(worker_module, "Worker", return_value=worker), patch("traceback.print_exc"):
            worker_module.serve(str(self.root), requests=lines, replies=replies)
        answers = [json.loads(line) for line in replies.getvalue().splitlines()]
        self.assertEqual(answers[0], {"id": 1, "loaded": ["stable_audio"], "ok": True, "outputs": ["a.wav"]})
        self.assertEqual((answers[1]["id"], answers[1]["ok"]), (2, False))
        self.assertIn("CUDA out of memory", answers[1]["error"])

    def test_weights_are_ready_only_when_complete(self):
        self.assertFalse(worker_module.weights_ready("voice_design", self.root))
        cache = worker_module.voice_design_cache(self.root)
        cache.mkdir(parents=True)
        (cache / worker_module.VOICE_DESIGN_MARKER).write_text("done")
        self.assertTrue(worker_module.weights_ready("voice_design", self.root))
        model_dir = worker_module.stable_audio_dir(self.root)
        for name in worker_module.STABLE_AUDIO_FILES[:-1]:
            (model_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (model_dir / name).write_text("x")
        self.assertFalse(worker_module.weights_ready("stable_audio", self.root))
        (model_dir / worker_module.STABLE_AUDIO_FILES[-1]).write_text("x")
        self.assertTrue(worker_module.weights_ready("stable_audio", self.root))

    def test_config_points_hub_references_at_the_local_snapshot(self):
        model_dir = self.root / "medium"
        (model_dir / worker_module.T5GEMMA_SUBFOLDER).mkdir(parents=True)
        (model_dir / "vae.ckpt").write_text("x")
        config = {"model": {"conditioning": {"configs": [
            {"type": "t5gemma", "config": {"model_name": worker_module.T5GEMMA_ID,
                                           "repo_id": worker_module.STABLE_AUDIO_ID,
                                           "subfolder": worker_module.T5GEMMA_SUBFOLDER}},
            {"type": "t5gemma", "config": {"model_name": worker_module.T5GEMMA_ID}},
        ]}, "pretransform": {"pretransform_ckpt_path": "weights/vae.ckpt", "ckpt_path": "missing.ckpt"}}}
        patched = worker_module.patch_stable_audio_config(config, model_dir)
        first, second = (entry["config"] for entry in patched["model"]["conditioning"]["configs"])
        self.assertEqual(first, {"model_name": worker_module.T5GEMMA_ID, "model_path": str(model_dir),
                                 "subfolder": worker_module.T5GEMMA_SUBFOLDER})
        self.assertEqual(second["model_path"], str(model_dir / worker_module.T5GEMMA_SUBFOLDER))
        self.assertEqual(patched["model"]["pretransform"], {"pretransform_ckpt_path": str(model_dir / "vae.ckpt")})

    def test_pure_filesystem_voice_design_snapshot_resolution_skips_hub_import(self):
        cache = worker_module.voice_design_cache(self.root)
        self.assertIsNone(worker_module.resolve_voice_design_snapshot(cache))

        repo = cache / "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        rev = "5ecdb67327fd37bb2e042aab12ff7391903235d3"
        snap = repo / "snapshots" / rev
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(rev, encoding="utf-8")
        (snap / "speech_tokenizer").mkdir(parents=True)
        for rel in ("config.json", "model.safetensors", "speech_tokenizer/config.json"):
            (snap / rel).write_text("{}", encoding="utf-8")
        # Incomplete until speech_tokenizer/model.safetensors exists.
        self.assertIsNone(worker_module.resolve_voice_design_snapshot(cache))
        (snap / "speech_tokenizer" / "model.safetensors").write_text("x", encoding="utf-8")
        self.assertEqual(worker_module.resolve_voice_design_snapshot(cache), snap.resolve())

        # Worker.load_voice_design uses the resolved local directory without calling huggingface_hub.snapshot_download.
        model = Mock()
        qwen = SimpleNamespace(Qwen3TTSModel=Mock())
        qwen.Qwen3TTSModel.from_pretrained.return_value = model
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
            bfloat16="bf16",
            float16="fp16",
            inference_mode=nullcontext,
        )
        hub = SimpleNamespace(snapshot_download=Mock(side_effect=AssertionError("should not call snapshot_download")))
        worker = worker_module.Worker(self.root)
        with patch.dict(
            sys.modules,
            {"qwen_tts": qwen, "torch": fake_torch, "huggingface_hub": hub, "flash_attn": None},
        ), patch("builtins.print"):
            worker.load_voice_design()
        hub.snapshot_download.assert_not_called()
        qwen.Qwen3TTSModel.from_pretrained.assert_called_once_with(
            str(snap.resolve()), device_map="cuda:0", dtype="bf16", attn_implementation="sdpa"
        )

    def test_parallel_pipelined_writes_preserve_order_and_per_item_errors(self):
        from h3_app.audio_serving import serve_batches

        items = [{"id": i, "bad_write": i == 5} for i in range(10)]
        infer_batches = []

        def infer(batch):
            infer_batches.append([row["id"] for row in batch])
            return [f"out-{row['id']}" for row in batch]

        def write(item, result):
            if item["bad_write"]:
                raise ValueError("corrupt pcm")
            return result

        with patch("traceback.print_exc"):
            reply = serve_batches(
                items,
                plan=lambda row: ("g", 4, row["id"]),
                infer=infer,
                write=write,
                keep_going=True,
                write_workers=4,
            )
        self.assertEqual(infer_batches, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertEqual(
            reply["outputs"],
            [None if i == 5 else f"out-{i}" for i in range(10)],
        )
        self.assertIn("corrupt pcm", reply["errors"][5])
        self.assertTrue(all(reply["errors"][i] == "" for i in range(10) if i != 5))

    def test_concurrent_callers_coalesce_into_shared_gpu_batches_with_isolated_errors(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time

        from h3_app import audio_tools
        from h3_app.config import RuntimeConfig
        from h3_app.jobs import CURRENT_JOB, JobCancelled

        runtime = RuntimeConfig(self.root, "http://x", self.root / "ComfyUI", self.root / "m.json", self.root / "out")
        gate = threading.Event()
        first_entered = threading.Event()
        seen_requests = []

        class CoalescingFakeWorker:
            label = "Audio Tools"
            log_path = self.root / "worker.log"
            loaded = {"voice_design"}

            def running(self):
                return True

            def stop(self):
                pass

            def request(self, payload, timeout, report=None):
                seen_requests.append(payload)
                if len(seen_requests) == 1:
                    first_entered.set()
                    gate.wait(timeout=5.0)
                if "items" in payload:
                    outs, errs = [], []
                    for item in payload["items"]:
                        if item.get("text") == "FAIL":
                            outs.append(None)
                            errs.append("RuntimeError: bad clip")
                        else:
                            outs.append(item["output"])
                            errs.append("")
                    return {"ok": True, "loaded": ["voice_design"], "outputs": outs, "errors": errs}
                return {"ok": True, "loaded": ["voice_design"], "outputs": [payload["output"]]}

        fake_worker = CoalescingFakeWorker()

        with (
            patch("h3_app.audio_tools.supports_local_gpu", return_value=True),
            patch("h3_app.audio_tools._worker_for", return_value=fake_worker),
            patch("h3_app.gpu_runtime.persist_caches"),
            patch.dict(os.environ, {"H3_QWEN_VOICE_BATCH_SIZE": "16", "H3_AUDIO_COALESCE_MS": "0"}),
        ):
            audio_tools.stop()
            with ThreadPoolExecutor(max_workers=6) as pool:
                # Thread 0 occupies the GPU while threads 1..4 arrive concurrently (single-item + multi-item + failing single-item).
                f0 = pool.submit(
                    audio_tools.run,
                    "voice_design",
                    {"text": "warmup", "description": "warm", "language": "English", "output": "w0.wav"},
                    runtime,
                    free_gpu=lambda: None,
                )
                self.assertTrue(first_entered.wait(timeout=5.0))

                f1 = pool.submit(
                    audio_tools.run,
                    "voice_design",
                    {"text": "hello", "description": "bright", "language": "English", "output": "c1.wav"},
                    runtime,
                    free_gpu=lambda: None,
                )
                f2 = pool.submit(
                    audio_tools.run,
                    "voice_design",
                    {
                        "items": [
                            {"text": "two-a", "description": "calm", "language": "English", "output": "c2a.wav"},
                            {"text": "two-b", "description": "calm", "language": "English", "output": "c2b.wav"},
                        ]
                    },
                    runtime,
                    free_gpu=lambda: None,
                )
                f3 = pool.submit(
                    audio_tools.run,
                    "voice_design",
                    {"text": "FAIL", "description": "broken", "language": "English", "output": "c3.wav"},
                    runtime,
                    free_gpu=lambda: None,
                )

                # Also verify a queued caller whose job cancels before dispatch exits cleanly without killing peers!
                cancelled_ev = threading.Event()

                class _FakeJob:
                    cancelled = cancelled_ev

                    def check(self):
                        if self.cancelled.is_set():
                            raise JobCancelled("caller cancelled")

                def _cancelled_caller():
                    tok = CURRENT_JOB.set(_FakeJob())
                    try:
                        return audio_tools.run(
                            "voice_design",
                            {"text": "bye", "description": "soft", "language": "English", "output": "c4.wav"},
                            runtime,
                            free_gpu=lambda: None,
                        )
                    finally:
                        CURRENT_JOB.reset(tok)

                f4 = pool.submit(_cancelled_caller)
                time.sleep(0.03)
                cancelled_ev.set()
                with self.assertRaises(JobCancelled):
                    f4.result(timeout=5.0)

                gate.set()
                self.assertEqual(f0.result(timeout=5.0)["outputs"], ["w0.wav"])
                self.assertEqual(f1.result(timeout=5.0)["outputs"], ["c1.wav"])
                r2 = f2.result(timeout=5.0)
                self.assertEqual(r2["outputs"], ["c2a.wav", "c2b.wav"])
                self.assertEqual(r2["errors"], ["", ""])
                with self.assertRaises(audio_tools.RequestFailed):
                    f3.result(timeout=5.0)

        # Request 1 was warmup; Request 2 coalesced f1 (1 item) + f2 (2 items) + f3 (1 item) = 4 items into ONE GPU batch!
        self.assertEqual(len(seen_requests), 2)
        self.assertEqual(len(seen_requests[1]["items"]), 4)
        self.assertTrue(seen_requests[1]["keep_going"])

    @unittest.skipIf(torch is None, "torch is needed")
    def test_direct_safetensors_loader_streams_multi_window_and_casts_dtypes_accurately(self):
        from h3_app.audio_serving import DirectSafetensorsLoader

        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("safetensors is needed")

        src = {
            "model.big": torch.linspace(-2.5, 2.5, steps=600_000, dtype=torch.float32).reshape(600, 1000),
            "pretransform.model.decoder.w": torch.arange(1024, dtype=torch.float32).reshape(32, 32) / 32.0,
            "pretransform.model.encoder.unused": torch.ones((64, 64), dtype=torch.float32),
            "tokens": torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        }
        st_path = self.root / "test_weights.safetensors"
        save_file(src, str(st_path))

        # Use a 1 MiB chunk size so model.big (2.4 MB) spans 3 coalesced read windows.
        with DirectSafetensorsLoader(device="cpu", chunk_bytes=1 << 20, readers=3, slots=4) as loader:
            loaded = loader.load_tensors(
                st_path,
                keep=lambda name: not name.startswith("pretransform.model.encoder."),
                dtype_for=lambda name, dt: (
                    torch.bfloat16 if (name.startswith("model.") and dt.is_floating_point) else dt
                ),
            )
        self.assertNotIn("pretransform.model.encoder.unused", loaded)
        self.assertEqual(loaded["model.big"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(loaded["model.big"], src["model.big"].to(torch.bfloat16)))
        self.assertEqual(loaded["pretransform.model.decoder.w"].dtype, torch.float32)
        self.assertTrue(torch.equal(loaded["pretransform.model.decoder.w"], src["pretransform.model.decoder.w"]))
        self.assertTrue(torch.equal(loaded["tokens"], src["tokens"]))

    @unittest.skipIf(torch is None, "torch is needed")
    def test_stable_audio_prompt_conditioner_deduplicates_identical_prompts_and_restores_tf32(self):
        calls = []

        class FakePromptCond:
            def forward(self, inputs, device):
                calls.append(list(inputs))
                n = len(inputs)
                emb = torch.stack([torch.full((4, 8), float(len(s))) for s in inputs], dim=0)
                mask = torch.ones((n, 4), dtype=torch.bool)
                return emb, mask

        cond = SimpleNamespace(conditioners={"prompt": FakePromptCond()})
        worker_module._wrap_stable_audio_conditioner(cond)
        prompt_cond = cond.conditioners["prompt"]

        # 4 takes of "rain" + 2 takes of "thunder storm" -> only 2 unique prompts encoded!
        emb, mask = prompt_cond.forward(["rain", "rain", "thunder storm", "rain"], "cuda:0")
        self.assertEqual(calls, [["rain", "thunder storm"]])
        self.assertEqual(tuple(emb.shape), (4, 4, 8))
        self.assertEqual([float(emb[i, 0, 0]) for i in range(4)], [4.0, 4.0, 13.0, 4.0])
        self.assertEqual(tuple(mask.shape), (4, 4))

        # Repeat call hits LRU cache with 0 new encoder forwards.
        emb2, _ = prompt_cond.forward(["rain"], "cuda:0")
        self.assertEqual(len(calls), 1)
        self.assertEqual(float(emb2[0, 0, 0]), 4.0)

    def test_configure_stable_audio_attention_disables_flash_and_flex_compile_when_off(self):
        fake_tf = SimpleNamespace(
            flash_attn_func=object(),
            flash_attn_kvpacked_func=object(),
            flash_attn_varlen_func=object(),
            flex_attention_compiled=object(),
        )
        with patch.dict(
            sys.modules,
            {
                "stable_audio_tools": types.ModuleType("stable_audio_tools"),
                "stable_audio_tools.models": types.ModuleType("stable_audio_tools.models"),
                "stable_audio_tools.models.transformer": fake_tf,
            },
        ):
            worker_module._configure_stable_audio_attention(False)
        self.assertIsNone(fake_tf.flash_attn_func)
        self.assertIsNone(fake_tf.flash_attn_kvpacked_func)
        self.assertIsNone(fake_tf.flash_attn_varlen_func)
        self.assertIsNone(fake_tf.flex_attention_compiled)

    @unittest.skipIf(torch is None, "torch is needed")
    def test_qwen_fast_subtalker_matches_upstream_greedy_generation_bit_for_bit(self):
        worker_module._install_lazy_qwen_core()
        try:
            import qwen_tts  # noqa: F401
            from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig
            from qwen_tts.core.models.modeling_qwen3_tts import (
                Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
            )
        except ImportError:
            self.skipTest("qwen_tts is only installed in audio-tools-venv")

        tcfg = Qwen3TTSTalkerConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_code_groups=16,
            vocab_size=256,
            code_predictor_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 5,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "num_code_groups": 16,
                "vocab_size": 128,
                "layer_types": ["full_attention"] * 5,
            },
        )
        torch.manual_seed(7)
        cp = Qwen3TTSTalkerCodePredictorModelForConditionalGeneration(
            config=tcfg.code_predictor_config, talker_config=tcfg
        ).eval()
        inp = torch.randn(6, 2, 128)
        with torch.inference_mode():
            expected = cp.generate(
                inputs_embeds=inp,
                max_new_tokens=15,
                do_sample=False,
                output_hidden_states=True,
                return_dict_in_generate=True,
            ).sequences
            actual = worker_module._fast_subtalker_predict(cp, inp, do_sample=False)
        self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
