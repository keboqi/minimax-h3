"""GPU deployment defaults and graph routing without CUDA or downloads."""
import contextlib
import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import h3_gpu


class GpuProfileTests(unittest.TestCase):
    def test_datacenter_drivers_require_cuda13_compatible_release(self):
        for profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            for driver in ("580.65.06", "580.126.16", "590.10.1"):
                with patch.object(subprocess, "check_output", return_value=driver):
                    h3_gpu.verify_cuda13_driver(profile)
            for driver in ("550.54.15", "580.64.00", "580.65.05"):
                with patch.object(subprocess, "check_output", return_value=driver):
                    with self.assertRaisesRegex(SystemExit, rf"{profile.upper()} needs NVIDIA driver 580"):
                        h3_gpu.verify_cuda13_driver(profile)
            with patch.object(subprocess, "check_output", return_value=""):
                with self.assertRaisesRegex(SystemExit, rf"Cannot verify {profile.upper()}"):
                    h3_gpu.verify_cuda13_driver(profile)

    def test_notebook_hardware_summary_recognizes_supported_single_gpu(self):
        from tests.test_colab_runtime import cell_source
        tree = ast.parse(cell_source('COLAB_G4 ='))
        end = next(i for i, node in enumerate(tree.body)
                   if isinstance(node, ast.FunctionDef) and node.name == 'meminfo_bytes')
        tree.body = tree.body[:end]
        for gpu, supported, a100, datacenter in (
            ('NVIDIA A100-SXM4-80GB, 81920 MiB, 580.126.16', True, True, ''),
            ('NVIDIA A100 80GB PCIe, 81159 MiB, 580.126.16', True, True, ''),
            ('NVIDIA A100-SXM4-40GB, 40960 MiB, 580.126.16', True, True, ''),
            ('NVIDIA RTX PRO 6000, 97887 MiB, 580.126.16', True, False, ''),
            ('NVIDIA L4, 23034 MiB, 580.126.16', True, False, 'L4'),
            ('NVIDIA L40S, 46068 MiB, 580.126.16', True, False, 'L40S'),
            ('NVIDIA L40, 46068 MiB, 580.126.16', False, False, ''),
            ('NVIDIA H100 80GB HBM3, 81559 MiB, 580.126.16', True, False, 'H100'),
            ('NVIDIA H200 NVL, 143771 MiB, 580.126.16', True, False, 'H200'),
            ('NVIDIA B200, 183359 MiB, 580.126.16', True, False, 'B200'),
            ('NVIDIA B300, 294912 MiB, 580.126.16', True, False, 'B300'),
            ('NVIDIA GH200, 97887 MiB, 580.126.16', False, False, ''),
            ('NVIDIA GB200, 192000 MiB, 580.126.16', False, False, ''),
            ('NVIDIA GB300, 294912 MiB, 580.126.16', False, False, ''),
            ('NVIDIA A100, unknown, 580.126.16', False, False, ''),
            ('NVIDIA A100, 81920 MiB, 580\nNVIDIA A100, 81920 MiB, 580', False, False, ''),
            ('', False, False, ''),
        ):
            namespace = {}
            with patch.object(subprocess, 'check_output', return_value=gpu), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(tree, '<hardware cell>', 'exec'), namespace)
            self.assertEqual(namespace['COLAB_STUDIO_SUPPORTED'], supported, gpu)
            self.assertEqual(namespace['COLAB_A100'], a100, gpu)
            self.assertEqual(namespace['COLAB_DATACENTER_GPU'], datacenter, gpu)

    def test_detection_handles_missing_or_multiple_gpus(self):
        for output, expected in (
            ("NVIDIA L4\n", "l4"),
            ("NVIDIA L40S\n", "l40s"),
            ("NVIDIA L40\n", "default"),
            ("NVIDIA A100-SXM4-80GB\n", "a100"),
            ("NVIDIA H100 80GB HBM3\n", "h100"),
            ("NVIDIA H100 NVL\n", "h100"),
            ("NVIDIA H200\n", "h200"),
            ("NVIDIA B200\n", "b200"),
            ("NVIDIA B300\n", "b300"),
            ("NVIDIA GH200 480GB\n", "default"),
            ("NVIDIA GB200\n", "default"),
            ("NVIDIA GB300\n", "default"),
            ("NVIDIA RTX PRO 6000 Blackwell\n", "default"),
            ("NVIDIA A100\nNVIDIA A100\n", "default"),
            ("NVIDIA H100\nNVIDIA H100\n", "default"),
        ):
            with patch.object(subprocess, "check_output", return_value=output):
                self.assertEqual(h3_gpu.detect_profile(), expected)
        with patch.object(subprocess, "check_output", side_effect=FileNotFoundError):
            self.assertEqual(h3_gpu.detect_profile(), "default")

    def test_colab_detection_rejects_small_unknown_missing_and_multiple_gpus(self):
        for gpu in ("", "NVIDIA T4, 15360", "NVIDIA L40, 46068",
                    "NVIDIA A100, unknown", "NVIDIA RTX A1000, 81920",
                    "NVIDIA GH200, 97887", "NVIDIA GB200, 192000", "NVIDIA GB300, 294912",
                    "NVIDIA L4, 23034\nNVIDIA L4, 23034",
                    "NVIDIA A100, 81920\nNVIDIA A100, 81920",
                    "NVIDIA H100 80GB HBM3, 81559\nNVIDIA H100 80GB HBM3, 81559"):
            with patch.object(subprocess, "check_output", return_value=gpu):
                with self.assertRaisesRegex(ValueError, 'Studio needs'):
                    h3_gpu.detect_profile(colab=True)
        for gpu, profile in (("NVIDIA L4, 23034", "l4"),
                             ("NVIDIA L40S, 46068", "l40s"),
                             ("NVIDIA A100-SXM4-40GB, 40960", "a100"),
                             ("NVIDIA A100-SXM4-80GB, 81920", "a100"),
                             ("NVIDIA A100 80GB PCIe, 81159", "a100"),
                             ("NVIDIA H100 80GB HBM3, 81559", "h100"),
                             ("NVIDIA H100 PCIe, 81559", "h100"),
                             ("NVIDIA H200 NVL, 143771", "h200"),
                             ("NVIDIA B200, 183359", "b200"),
                             ("NVIDIA B300, 294912", "b300"),
                             ("NVIDIA RTX PRO 6000, 97887", "default")):
            with patch.object(subprocess, "check_output", return_value=gpu):
                self.assertEqual(h3_gpu.detect_profile(colab=True), profile)

    def test_datacenter_attention_aliases_resolve_and_deactivate_sol_controls(self):
        from h3_app.settings import GenerationRequest, SamplingSettings, resolve_settings
        sol_fields = {"sol_tau", "sol_thresh_type", "sol_exact_mode", "sol_dense_steps"}
        for profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile):
                for mode, expected in (("sla", "SLA"), (" sparse-linear ", "SLA"),
                                       ("Auto", "Auto"), ("dense", "PyTorch"),
                                       ("Kitchen", "PyTorch"), ("pytorch", "PyTorch")):
                    plan = resolve_settings(GenerationRequest(sampling=SamplingSettings(attention_mode=mode)))
                    self.assertFalse(plan.issues, (profile, mode, plan.issues))
                    self.assertEqual(plan.effective.sampling.attention_mode, expected)
                    self.assertTrue(sol_fields.issubset(plan.inactive))
                for mode in ("Sol-Attn", "sage2", "Veda"):
                    plan = resolve_settings(GenerationRequest(sampling=SamplingSettings(attention_mode=mode)))
                    self.assertTrue(any(f"{profile.upper()} supports" in issue for issue in plan.issues))

    def test_defaults_and_preloads_in_fresh_process_for_each_profile(self):
        code = """
import json
from types import SimpleNamespace
from pathlib import Path
from h3_app.catalog import DEFAULT_MOSS_IMAGE_PRESET, DEFAULT_RECAVSR_OPTION, QWEN_IMAGE21_DEFAULTS, UI_DEFAULTS
from h3_app.settings import DEFAULT_PRESET, preset_settings
from h3_app.generation.requests import Flux3Request
from h3_app.audio.serving import default_breeze_settings
from h3_app.drama3.serving.config import default_drama3_settings
from h3_app.drama3.serving.server import ServerSettings
from h3_app.podcast.schema import default_model_for_backend, default_serving
from h3_prepare import h3_model_keys
from h3_models import (
    DEFAULT_BREEZE_TTS2_COMFY_MODEL, DEFAULT_LTX25_MODEL, DEFAULT_MOSS_IMAGE_MODEL,
    DEFAULT_MOSS_IMAGE_TEXT_ENCODER, DEFAULT_MUSIC3_MODEL, DEFAULT_SEEDVR2_MODEL,
    DEFAULT_YUE2_MODEL, PRELOAD_MODEL_KEYS,
)
from h3_gpu import attention_choices
runtime = SimpleNamespace(script_dir=Path.cwd(), comfy_dir=Path.cwd()/'h3'/'ComfyUI')
print(json.dumps(dict(
    default_preset=DEFAULT_PRESET,
    model_profile=UI_DEFAULTS['model_profile'],
    postprocess=UI_DEFAULTS['postprocess'],
    recavsr=DEFAULT_RECAVSR_OPTION,
    encoder=UI_DEFAULTS['text_encoder'], offload=UI_DEFAULTS['stage_model_offload'],
    preset=preset_settings('Singularity','Turbo').text_encoder,
    preset_offload=preset_settings('Fast','Turbo').stage_model_offload,
    flux=Flux3Request('test').model_choice, drama=ServerSettings.from_environment(runtime).checkpoint,
    drama_backend=default_drama3_settings().backend,
    drama_comfy_model=default_drama3_settings().comfy_model,
    drama_comfy_experts=default_drama3_settings().comfy_experts,
    drama_prefill=ServerSettings.from_environment(runtime).prefill_cuda_graph,
    haru_model=default_model_for_backend('haru_vllm'),
    amphion_model=default_model_for_backend('amphion_live'),
    haru_ctx=default_serving()['max_model_len'],
    seedvr2=DEFAULT_SEEDVR2_MODEL, ltx25=DEFAULT_LTX25_MODEL,
    music3=DEFAULT_MUSIC3_MODEL, yue2=DEFAULT_YUE2_MODEL,
    moss_preset=DEFAULT_MOSS_IMAGE_PRESET, moss_model=DEFAULT_MOSS_IMAGE_MODEL,
    moss_text=DEFAULT_MOSS_IMAGE_TEXT_ENCODER, breeze=DEFAULT_BREEZE_TTS2_COMFY_MODEL,
    breeze_backend=default_breeze_settings().backend, breeze_model=default_breeze_settings().comfy_model,
    qwen_preset=QWEN_IMAGE21_DEFAULTS['preset'], qwen_model=QWEN_IMAGE21_DEFAULTS['model'],
    preload=PRELOAD_MODEL_KEYS, prepare=h3_model_keys(), attention=attention_choices(),
)))
"""
        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            env = dict(os.environ, H3_GPU_PROFILE=profile)
            env.pop("H3_DRAMA3_BACKEND", None)
            env.pop("H3_DRAMA3_COMFY_MODEL", None)
            env.pop("H3_DRAMA3_COMFY_EXPERTS", None)
            env.pop("H3_DRAMA3_SGLANG_CHECKPOINT", None)
            env.pop("H3_DRAMA3_SGLANG_PREFILL_GRAPH", None)
            env.pop("H3_BREEZE_BACKEND", None)
            env.pop("H3_BREEZE_COMFY_MODEL", None)
            env.pop("H3_PODCAST_HARU_BACKEND", None)
            env.pop("H3_PODCAST_HARU_MODEL", None)
            env.pop("H3_PODCAST_HARU_MAX_MODEL_LEN", None)
            env.pop("H3_PODCAST_AMPHION_MODEL", None)
            result = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                                    capture_output=True, text=True)
            data = json.loads(result.stdout)
            l4 = profile == "l4"
            l40s = profile == "l40s"
            a100 = profile == "a100"
            b300 = profile == "b300"
            use_int8 = profile in {"l4", "l40s", "a100", "h100", "h200"}
            offload = profile in {"l4", "l40s", "a100", "h100"}
            encoder = "INT8 ConvRot" if use_int8 else "NVFP4 / AWQ"
            self.assertEqual(data['default_preset'], "Quality" if b300 else "Balanced")
            self.assertEqual(data['model_profile'], "Original" if b300 else "Quality")
            self.assertEqual(data['postprocess'], "None")
            self.assertEqual(data['recavsr'], "ReCaVSR 4x (BF16)" if b300 else "ReCaVSR 4x")
            self.assertEqual(data['encoder'], "BF16" if b300 else "INT8 ConvRot")
            self.assertEqual(data['preset'], encoder)
            self.assertEqual(data['offload'], offload)
            self.assertEqual(data['preset_offload'], offload)
            self.assertEqual(data['flux'], "INT8 ConvRot (lower VRAM)" if use_int8 else "NVFP4 (Blackwell)")
            self.assertEqual(data['drama'], "int4" if (l4 or l40s or a100) else "fp8")
            self.assertEqual(data['drama_backend'], "comfyui" if l4 else "sglang")
            self.assertEqual(data['drama_comfy_model'], "drama3_comfy_w4a8" if l4 else "drama3_comfy_fp8")
            self.assertEqual(data['drama_comfy_experts'], "in RAM" if l4 else "in VRAM")
            self.assertEqual(data['drama_prefill'], "disabled" if a100 else "breakable")
            self.assertEqual(data['haru_model'], "higurashi-ai/Haru-4B" if (l4 or l40s) else "higurashi-ai/Haru-122B-A10B-Preview-NVFP4")
            self.assertEqual(data['amphion_model'], "AmphionLive/AmphionLive-1.0-4B" if l4 else "AmphionLive/AmphionLive-1.0-9B")
            self.assertEqual(data['haru_ctx'], 16384 if l4 else 32768)
            self.assertEqual(data['seedvr2'], "7B NVFP4" if b300 else "7B INT8")
            self.assertEqual(data['ltx25'], "BF16" if b300 else "INT8 ConvRot")
            self.assertEqual(data['music3'], "FP16" if b300 else "INT8 ConvRot (lower VRAM)")
            self.assertEqual(data['yue2'], "BF16" if b300 else "INT8 ConvRot (lower VRAM)")
            self.assertEqual(data['moss_preset'], "Balanced" if b300 else "Fast")
            self.assertEqual(data['moss_model'], "BF16" if b300 else "INT8 ConvRot (lower VRAM)")
            self.assertEqual(data['moss_text'], "BF16" if b300 else "INT8 ConvRot (recommended)")
            self.assertEqual(data['breeze'], "breeze_tts2_bf16")
            self.assertEqual(data['breeze_backend'], "comfyui")
            self.assertEqual(data['breeze_model'], "breeze_tts2_bf16")
            self.assertEqual(data['qwen_preset'], "Normal" if b300 else "Fast")
            self.assertEqual(data['qwen_model'], "BF16" if b300 else "INT8 ConvRot (lower VRAM)")
            expected_te_key = "text_encoder_bf16" if b300 else "text_encoder_int8"
            for keys in (data['preload'], data['prepare']):
                self.assertIn(expected_te_key, keys)
                self.assertNotIn("text_encoder", keys)
            if profile != 'default':
                self.assertEqual(data['attention'], ["PyTorch", "SLA", "Auto"])

    def test_datacenter_profiles_skip_sm120_wheel_and_gate_nemotron(self):
        import setup_h3
        from h3_app.dubbing import nemotron
        for profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile), patch.object(setup_h3, "run") as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(setup_h3.ensure_sageattention(Path("unused")))
                run.assert_not_called()
                with patch.object(nemotron.os, 'name', 'posix'):
                    self.assertEqual(nemotron.supported(), profile in {'b200', 'b300'})

    def test_datacenter_auto_never_selects_sol_and_sla_uses_pytorch_dense(self):
        from h3_app import catalog, policy
        from h3_app.workflows import h3
        from h3_app.errors import H3Error
        from tests.workflow_cases import H3_DEFAULTS, AVAILABLE_NODES
        for profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile):
                selected, _, _ = policy.resolve_sol_policy(
                    "Auto", "Reference media", 1376, 768, 10, None, None)
                self.assertFalse(selected)
                graph = h3.build_fl2va_graph(**dict(H3_DEFAULTS, use_sla=True, available_nodes=AVAILABLE_NODES))
                sla = [node for node in graph.values() if node['class_type'] == catalog.SLA_ATTENTION_NODE]
                self.assertTrue(sla)
                self.assertTrue(all(node['inputs']['dense_backend'] == 'pytorch' for node in sla))
                for backend in ('use_sol', 'use_sage', 'use_veda'):
                    with self.assertRaisesRegex(H3Error, f"{profile.upper()} supports"):
                        h3.build_fl2va_graph(**dict(H3_DEFAULTS, **{backend: True}, available_nodes=AVAILABLE_NODES))

    def test_datacenter_restores_blackwell_preferences_to_compatible_choices(self):
        from types import SimpleNamespace
        from h3_ui.persistence import restore_preferences
        choices = {
            'h3.text_encoder': ['NVFP4 / AWQ', 'INT8 ConvRot', 'BF16'],
            'h3.attention_mode': ['SLA', 'PyTorch', 'Auto'],
            'flux3.model': ['NVFP4 (Blackwell)', 'INT8 ConvRot (lower VRAM)', 'Base INT8 ConvRot'],
        }
        components = {key: SimpleNamespace(value=values[-1], choices=[(v, v) for v in values])
                      for key, values in choices.items()}
        saved = {'h3.text_encoder': 'NVFP4 / AWQ', 'h3.attention_mode': 'Sol-Attn',
                 'flux3.model': 'NVFP4 (Blackwell)'}
        for profile in ("l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile):
                restored, _ = restore_preferences(saved, components)
            self.assertEqual(restored['h3.attention_mode'], 'SLA')
            self.assertEqual(restored['h3.text_encoder'], 'NVFP4 / AWQ' if profile in {'b200', 'b300'} else 'INT8 ConvRot')
            self.assertEqual(restored['flux3.model'], 'NVFP4 (Blackwell)' if profile in {'b200', 'b300'} else 'INT8 ConvRot (lower VRAM)')
        with patch.dict(os.environ, H3_GPU_PROFILE='a100'):
            for invalid in ([], {}, ['Sol-Attn']):
                restored, _ = restore_preferences({key: invalid for key in choices}, components)
                self.assertEqual(restored, {key: component.value for key, component in components.items()})

    def test_runtime_config_defaults_follow_gpu_profile(self):
        from h3_app.config import RuntimeConfig
        root = Path.cwd()
        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            cfg = RuntimeConfig.from_environment(root, {"H3_GPU_PROFILE": profile})
            if profile == "default":
                self.assertEqual(cfg.attention_backend, "sol")
                self.assertEqual(cfg.dense_attention_backend, "comfy-kitchen")
            else:
                self.assertEqual(cfg.attention_backend, "sla")
                self.assertEqual(cfg.dense_attention_backend, "pytorch")

    def test_drama3_sglang_fp8_allowed_on_hopper_and_blackwell_only(self):
        from h3_app.drama3.serving import config as drama3_config
        from h3_app.errors import H3Error
        fp8 = drama3_config.Drama3GlobalSettings(backend=drama3_config.BACKEND_SGLANG, sglang_checkpoint="fp8")
        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile):
                choices = [value for _label, value in drama3_config.sglang_model_choices()]
                if profile == "a100":
                    self.assertNotIn("fp8", choices)
                    with self.assertRaisesRegex(H3Error, "SM89\\+"):
                        drama3_config.validate_drama3_settings(fp8)
                else:
                    self.assertIn("fp8", choices)
                    self.assertEqual(drama3_config.validate_drama3_settings(fp8).sglang_checkpoint, "fp8")

    def test_h3_page_boot_and_saved_state_migration_across_profiles(self):
        from tempfile import TemporaryDirectory
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from h3_app.jobs import JOBS
        from h3_app.settings import GenerationRequest, resolve_settings
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.h3 import page as h3_page

        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            backend = "sol" if profile == "default" else "sla"
            with patch.dict(os.environ, H3_GPU_PROFILE=profile), TemporaryDirectory() as directory:
                root = Path(directory)
                store = WorkspaceStore(root / "state")
                services = h3_page.H3PageServices(
                    root=lambda r=root: r / "pages",
                    resolve=lambda values: resolve_settings(GenerationRequest.from_values(values)),
                    describe=lambda values: "",
                    enhance=lambda *a, **k: ("", ""),
                    attention_backend=backend,
                )
                app = FastAPI()
                install_owner_cookie(app, store)
                pages = h3_page.install_h3_page(app, services)
                with patch.object(JOBS, "store", store):
                    client = TestClient(app)
                    response = client.get(f"{h3_page.API}/boot")
                    self.assertEqual(response.status_code, 200, response.text)
                    boot = response.json()
                self.assertEqual(boot["choices"]["attention_mode"], h3_gpu.attention_choices(), profile)
                self.assertFalse(boot["attention_locked"], profile)
                self.assertEqual(boot["uses_pytorch_attention"], profile != "default", profile)
                # Simulate saved RTX PRO 6000 settings loaded on this GPU profile.
                owner = "owner"
                saved = {
                    "values": {
                        "attention_mode": "Sol-Attn",
                        "text_encoder": "NVFP4 / AWQ",
                    },
                    "memory": {
                        "active": "Turbo",
                        "modes": {
                            "Normal": {"attention_mode": "Kitchen", "text_encoder": "NVFP4 / AWQ"},
                            "Turbo": {"attention_mode": "Sage 2", "text_encoder": "NVFP4 / AWQ"},
                        },
                    },
                }
                pages.write_saved(owner, saved)
                loaded = pages.load(owner)
                expected_encoder = "NVFP4 / AWQ" if profile in {"default", "b200", "b300"} else "INT8 ConvRot"
                self.assertEqual(loaded["values"]["text_encoder"], expected_encoder, profile)
                self.assertEqual(
                    loaded["values"]["attention_mode"],
                    "Sol-Attn" if profile == "default" else "SLA",
                    profile,
                )
                self.assertEqual(
                    loaded["memory"]["modes"]["Normal"]["attention_mode"],
                    "Kitchen" if profile == "default" else "PyTorch",
                    profile,
                )
                self.assertEqual(
                    loaded["memory"]["modes"]["Turbo"]["attention_mode"],
                    "Sage 2" if profile == "default" else "SLA",
                    profile,
                )
                self.assertEqual(loaded["memory"]["modes"]["Turbo"]["text_encoder"], expected_encoder, profile)

    def test_image_page_migrates_flux3_nvfp4_on_non_blackwell_profiles(self):
        from tempfile import TemporaryDirectory
        from h3_models import FLUX3_MODEL_CHOICES
        from h3_ui.image.page import ImagePageServices, ImagePageState
        from h3_ui.page_fields import FieldSpec

        field = FieldSpec(
            kind="choice", label="Image model",
            default="NVFP4 (Blackwell)", choices=tuple((k, k) for k in FLUX3_MODEL_CHOICES),
        )
        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            with patch.dict(os.environ, H3_GPU_PROFILE=profile), TemporaryDirectory() as directory:
                root = Path(directory)
                state = ImagePageState(ImagePageServices(
                    root=lambda: root, fields={"flux3__model_choice": field},
                    job_fields=("flux3__model_choice",), presets={}, suggest=lambda *a, **k: ("", ""),
                    engines=("flux3",),
                ))
                for saved_model, non_blackwell in (
                    ("NVFP4 (Blackwell)", "INT8 ConvRot (lower VRAM)"),
                    ("Base NVFP4 (Blackwell)", "Base INT8 ConvRot"),
                ):
                    state.write_saved("owner", {"options": {"flux3__model_choice": saved_model}})
                    loaded = state.load("owner")
                    expected = saved_model if profile in {"default", "b200", "b300"} else non_blackwell
                    self.assertEqual(loaded["options"]["flux3__model_choice"], expected, (profile, saved_model))

    def test_bf16_text_encoder_stage_offload_only_forced_on_lower_vram_profiles(self):
        from tempfile import TemporaryDirectory
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from h3_app.jobs import JOBS
        from h3_app.settings import GenerationRequest, SamplingSettings, resolve_settings
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.h3 import page as h3_page

        for profile in ("default", "l4", "l40s", "a100", "h100", "h200", "b200", "b300"):
            requires_offload = profile not in {"h200", "b200", "b300"}
            with patch.dict(os.environ, H3_GPU_PROFILE=profile), TemporaryDirectory() as directory:
                self.assertEqual(h3_gpu.requires_bf16_stage_offload(), requires_offload, profile)
                plan = resolve_settings(GenerationRequest(
                    sampling=SamplingSettings(text_encoder="BF16", stage_model_offload=False),
                ))
                self.assertEqual(plan.effective.sampling.stage_model_offload, requires_offload, profile)
                self.assertEqual("stage_model_offload" in plan.inactive, requires_offload, profile)

                root = Path(directory)
                store = WorkspaceStore(root / "state")
                services = h3_page.H3PageServices(
                    root=lambda r=root: r / "pages",
                    resolve=lambda values: resolve_settings(GenerationRequest.from_values(values)),
                    describe=lambda values: "",
                    enhance=lambda *a, **k: ("", ""),
                    attention_backend="sol" if profile == "default" else "sla",
                )
                app = FastAPI()
                install_owner_cookie(app, store)
                h3_page.install_h3_page(app, services)
                with patch.object(JOBS, "store", store):
                    client = TestClient(app)
                    client.get(f"{h3_page.API}/boot")
                    response = client.post(
                        f"{h3_page.API}/settings",
                        json={"action": "text_encoder", "changes": {"text_encoder": "BF16", "stage_model_offload": False}},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()["state"]
                self.assertEqual(payload["values"]["stage_model_offload"], requires_offload, profile)
                self.assertEqual(bool(payload["locked"].get("stage_model_offload")), requires_offload, profile)

    def test_haru_context_window_policy_peaked_by_gpu(self):
        expected_peaks = {
            "default": 32768,
            "l4": 16384,
            "l40s": 32768,
            "a100": 32768,
            "h100": 32768,
            "h200": 131072,
            "b200": 262144,
            "b300": 262144,
        }
        for profile, expected_peak in expected_peaks.items():
            with patch.dict(os.environ, H3_GPU_PROFILE=profile):
                self.assertEqual(h3_gpu.haru_max_context_tokens(), expected_peak, profile)
                self.assertEqual(h3_gpu.clamp_haru_context_tokens(262144), expected_peak, profile)
                self.assertEqual(h3_gpu.clamp_haru_context_tokens("256k"), expected_peak, profile)
                self.assertEqual(h3_gpu.clamp_haru_context_tokens(16384), 16384, profile)
                self.assertEqual(h3_gpu.clamp_haru_context_tokens(262144, enforce_gpu_cap=False), 262144, profile)
                opts = h3_gpu.haru_context_options(include_locked=True)
                supported_tokens = [o["tokens"] for o in opts if o["supported"]]
                self.assertEqual(max(supported_tokens), expected_peak, profile)

        # Fallback VRAM detection when H3_GPU_PROFILE is default / unset.
        with patch.dict(os.environ, H3_GPU_PROFILE="default"):
            self.assertEqual(h3_gpu.haru_max_context_tokens(gpu_total_gib=96.0), 32768)
            self.assertEqual(h3_gpu.haru_max_context_tokens(gpu_total_gib=141.0), 131072)
            self.assertEqual(h3_gpu.haru_max_context_tokens(gpu_total_gib=180.0), 262144)
            self.assertEqual(h3_gpu.haru_max_context_tokens(gpu_total_gib=288.0), 262144)


if __name__ == '__main__':
    unittest.main()
