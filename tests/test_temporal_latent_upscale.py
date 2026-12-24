from __future__ import annotations

import contextlib
import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from h3_app.catalog import (
    temporal_upscaler_key,
    DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE,
    H3_LATENT_UPSCALER_NODE,
    H3_REFINEMENT_COMPILER_GUARD_NODE,
    H3_SEPARATE_AV_LATENT_NODE,
    H3_TEMPORAL_CROP_NODE,
    H3_TEMPORAL_DECODE_NODE,
    H3_TEMPORAL_MERGE_NODE,
    H3_TEMPORAL_REMAP_CONDITIONING_NODE,
    H3_TEMPORAL_SAMPLER_NODE,
    H3_TEMPORAL_SCHEDULE_NODE,
    H3_TEMPORAL_UPSCALE_MODES,
    H3_TEMPORAL_UPSCALER_NODE,
)
from h3_app.contracts import GENERATION_FIELDS, GenerationArguments
from h3_app.policy import resolve_h3_temporal_upscale_mode
from h3_app.settings import GenerationRequest, resolve_settings
from h3_app.status import node_stage
from h3_app.workflows import h3
from h3_models import (
    H3_TEMPORAL_UPSCALER_REPO,
    H3_TEMPORAL_UPSCALER_REVISION,
    MODEL_SPECS,
    PRELOAD_MODEL_KEYS,
)
from h3_ui.settings_presentation import render_settings
from tests.workflow_cases import H3_DEFAULTS

ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _load_temporal_node_module():
    """Import custom_nodes/H3TemporalUpscaler with lightweight ComfyUI stubs."""
    class _NestedTensor:
        is_nested = True

        def __init__(self, tensors):
            self.tensors = tuple(tensors)

        def unbind(self):
            return self.tensors

    class _Schema:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _InputFactory:
        @staticmethod
        def Input(*args, **kwargs):
            return (args, kwargs)

        @staticmethod
        def Output(*args, **kwargs):
            return (args, kwargs)

    class _NodeOutput(tuple):
        def __new__(cls, *items):
            return super().__new__(cls, items)

    class _ComfyNode:
        pass

    class _ComfyExtension:
        pass

    io_mod = types.ModuleType("comfy_api.latest.io")
    for attr in ("Latent", "Conditioning", "Combo", "Float", "String", "Vae", "Image", "Int", "Boolean", "Model", "Sigmas", "Sampler"):
        setattr(io_mod, attr, _InputFactory)
    io_mod.Schema = _Schema
    io_mod.ComfyNode = _ComfyNode
    io_mod.NodeOutput = _NodeOutput

    comfy_api = types.ModuleType("comfy_api")
    comfy_api_latest = types.ModuleType("comfy_api.latest")
    comfy_api_latest.ComfyExtension = _ComfyExtension
    comfy_api_latest.io = io_mod

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(ROOT / ".test-tmp")
    folder_paths.folder_names_and_paths = {}
    folder_paths.add_model_folder_path = lambda name, path: folder_paths.folder_names_and_paths.setdefault(name, ([], set()))[0].append(path)
    folder_paths.get_filename_list = lambda name: []
    folder_paths.get_full_path = lambda name, fname: None
    folder_paths.get_full_path_or_raise = lambda name, fname: fname

    comfy_mod = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.unload_all_models = lambda: None
    mm.soft_empty_cache = lambda: None
    mm.unload_model_and_clones = lambda patcher: None
    mm.get_torch_device = lambda: torch.device("cpu")
    mm.intermediate_device = lambda: torch.device("cpu")
    comfy_mod.model_management = mm
    nested_mod = types.ModuleType("comfy.nested_tensor")
    nested_mod.NestedTensor = _NestedTensor
    samplers_mod = types.ModuleType("comfy.samplers")
    samplers_mod.KSAMPLER = lambda fn, **kwargs: (fn, kwargs)
    samplers_mod.calculate_sigmas = lambda ms, sched, steps: torch.linspace(1.0, 0.0, steps + 1)

    stub_modules = {
        "folder_paths": folder_paths,
        "comfy": comfy_mod,
        "comfy.model_management": mm,
        "comfy.nested_tensor": nested_mod,
        "comfy.samplers": samplers_mod,
        "comfy_api": comfy_api,
        "comfy_api.latest": comfy_api_latest,
    }
    pkg_name = "_test_h3_temporal_pkg"
    for key in list(sys.modules):
        if key == pkg_name or key.startswith(pkg_name + "."):
            sys.modules.pop(key, None)

    with mock.patch.dict(sys.modules, stub_modules):
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            ROOT / "custom_nodes" / "H3TemporalUpscaler" / "__init__.py",
            submodule_search_locations=[str(ROOT / "custom_nodes" / "H3TemporalUpscaler")],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = module
        spec.loader.exec_module(module)
        yield module, _NestedTensor


class TemporalLatentUpscaleTests(unittest.TestCase):
    def test_v3_default_and_v2_fallback_share_motion_strategies(self):
        key = temporal_upscaler_key(DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE)
        self.assertTrue(MODEL_SPECS[key].local_name.endswith("desmear_v3_bf16.safetensors"))
        self.assertNotIn(key, PRELOAD_MODEL_KEYS)
        for mode, raw in H3_TEMPORAL_UPSCALE_MODES.items():
            if not mode.startswith("V2 · "):
                fallback = "V2 · " + mode.removesuffix(" (recommended)")
                self.assertEqual(temporal_upscaler_key(fallback), "h3_temporal_upscaler_4x_v2")
                self.assertEqual(resolve_h3_temporal_upscale_mode(fallback), raw)

    def test_model_catalog_and_packaging_register_v2_temporal_upscaler(self):
        spec = MODEL_SPECS["h3_temporal_upscaler_4x_v2"]
        self.assertEqual(spec.repo_id, H3_TEMPORAL_UPSCALER_REPO)
        self.assertEqual(spec.revision, H3_TEMPORAL_UPSCALER_REVISION)
        self.assertEqual(spec.folder, "h3_temporal_models")
        self.assertEqual(
            spec.local_name,
            "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        )
        self.assertEqual(
            spec.expected_sha256,
            "b300dc17e1a378de83a2e1a54b54e33eaf33bbf4872ede36443d78fd340475cc",
        )
        self.assertNotIn("h3_temporal_upscaler_4x_v2", PRELOAD_MODEL_KEYS)

        import setup_h3

        self.assertIn("H3TemporalUpscaler", setup_h3.BUNDLED_NODE_PACKAGES)
        modal_text = (ROOT / "modal_h3.py").read_text(encoding="utf-8")
        mounted_section = modal_text[modal_text.index('"H3TemporalUpscaler" / filename)'):].split("\n", 2)[1]
        for path in (ROOT / "custom_nodes" / "H3TemporalUpscaler").glob("*.py"):
            self.assertIn(f'"{path.name}"', mounted_section)

    def test_settings_policy_and_contracts_for_temporal_upscale(self):
        # Default is optional (off)
        base = resolve_settings(GenerationRequest())
        self.assertFalse(base.effective.finishing.temporal_latent_upscale)
        self.assertIn("temporal_latent_upscale_mode", base.inactive)
        self.assertIn("temporal_latent_upscale_steps", base.inactive)

        # Enabling temporal upscale disables sampling cache (multi-pass sampler safety)
        req = GenerationRequest.from_values({
            "temporal_latent_upscale": True,
            "temporal_latent_upscale_mode": "Full clip 4x",
            "temporal_latent_upscale_steps": 3,
            "latent_upscale": False,
            "cache_mode": "Spectrum",
            "duration": 5,
        })
        plan = resolve_settings(req)
        self.assertEqual(plan.issues, ())
        self.assertTrue(plan.effective.finishing.temporal_latent_upscale)
        self.assertEqual(plan.effective.cache_mode, "Off")
        self.assertIn("Temporal de-smear", render_settings(plan))

        # Long videos (>15 s) disable temporal upscale automatically
        long_req = GenerationRequest.from_values({
            "temporal_latent_upscale": True,
            "duration": 20,
        })
        long_plan = resolve_settings(long_req)
        self.assertFalse(long_plan.effective.finishing.temporal_latent_upscale)
        self.assertIn("temporal_latent_upscale", long_plan.inactive)
        self.assertTrue(any(a.field == "temporal_latent_upscale" for a in long_plan.adjustments))

        # Non-video formats disable temporal upscale
        for fmt in ("Image", "Audio"):
            non_video = resolve_settings(
                GenerationRequest.from_values({"temporal_latent_upscale": True, "result_format": fmt})
            )
            self.assertFalse(non_video.effective.finishing.temporal_latent_upscale)

        # Validation catches bad mode or steps
        bad = resolve_settings(
            GenerationRequest.from_values({
                "temporal_latent_upscale": True,
                "temporal_latent_upscale_mode": "invalid_mode",
                "temporal_latent_upscale_steps": 5,
            })
        )
        self.assertEqual(len(bad.issues), 2)

        # Policy resolver maps friendly labels and raw mode strings
        for label, raw in H3_TEMPORAL_UPSCALE_MODES.items():
            self.assertEqual(resolve_h3_temporal_upscale_mode(label), raw)
            self.assertEqual(resolve_h3_temporal_upscale_mode(raw), raw)

        # Backward compatibility for positional API arguments without the 3 trailing fields
        legacy_len = GENERATION_FIELDS.index("temporal_latent_upscale")
        parsed = GenerationArguments.from_positional([None] * legacy_len)
        self.assertFalse(parsed.values["temporal_latent_upscale"])
        self.assertEqual(parsed.values["temporal_latent_upscale_mode"], DEFAULT_TEMPORAL_LATENT_UPSCALE_MODE)
        self.assertEqual(parsed.values["temporal_latent_upscale_steps"], 2)

    def test_temporal_upscale_runs_before_spatial_latent_upscaler(self):
        options = dict(H3_DEFAULTS)
        options.update(
            prompt="fast sword slash",
            first_image="first.png",
            last_image="last.png",
            turbo_lora_name="turbo.safetensors",
            latent_upscale_model_name="minimax_h3_latent_upscaler_3d_bf16.safetensors",
            latent_upscale_precision="bf16",
            latent_upscale_refine_steps=2,
            temporal_upscale_model_name=MODEL_SPECS["h3_temporal_upscaler_4x_v2"].local_name,
            temporal_upscale_mode="auto_adaptive_4x (1x/2x/3x/4x)",
            temporal_upscale_steps=2,
            stage_model_offload=False,
        )
        options["available_nodes"] = set(options["available_nodes"]) | h3.required_nodes_for(
            "Text to video",
            False,
            "Off",
            use_turbo=True,
            latent_upscale=True,
            temporal_latent_upscale=True,
        )
        graph = h3.build_fl2va_graph(**options)
        by_type = {}
        for nid, node in graph.items():
            by_type.setdefault(node["class_type"], []).append((nid, node))

        # 3 samplers: Pass 1 (base half-res), Pass 2 (temporal de-smear), Pass 3 (spatial 2x refine)
        self.assertEqual(len(by_type["SamplerCustomAdvanced"]), 3)
        pass1_id, _ = by_type["SamplerCustomAdvanced"][0]
        pass2_id, pass2 = by_type["SamplerCustomAdvanced"][1]
        pass3_id, pass3 = by_type["SamplerCustomAdvanced"][2]

        # Pass 2 temporal upscaler consumes Pass 1 output at spatial_scale=1.0
        temp_id, temp_node = by_type[H3_TEMPORAL_UPSCALER_NODE][0]
        self.assertEqual(temp_node["inputs"]["samples"], [pass1_id, 0])
        self.assertEqual(temp_node["inputs"]["spatial_scale"], 1.0)
        self.assertEqual(
            temp_node["inputs"]["checkpoint"],
            MODEL_SPECS["h3_temporal_upscaler_4x_v2"].local_name,
        )

        # Pass 2 schedule uses distilled_2step + auto-skip and DMAD Re-Noise sampler in Turbo mode
        sched_id, sched_node = by_type[H3_TEMPORAL_SCHEDULE_NODE][0]
        self.assertEqual(sched_node["inputs"]["scheduler"], "distilled_2step")
        self.assertTrue(sched_node["inputs"]["skip_if_unmasked"])
        self.assertEqual(pass2["inputs"]["sigmas"], [sched_id, 0])
        self.assertEqual(len(by_type[H3_TEMPORAL_SAMPLER_NODE]), 1)

        # Spatial upscaler (H3SeparateAVLatent -> MiniMaxH3LatentUpscaleWithModel) runs AFTER MergeMotionWindow
        merge_id, merge_node = by_type[H3_TEMPORAL_MERGE_NODE][0]
        self.assertEqual(merge_node["inputs"]["sampled_crop"], [pass2_id, 0])
        sep_id, sep_node = by_type[H3_SEPARATE_AV_LATENT_NODE][0]
        self.assertEqual(sep_node["inputs"]["latent"], [merge_id, 0])
        self.assertEqual(len(by_type[H3_LATENT_UPSCALER_NODE]), 1)

        # Pass 3 guider receives remapped full-res conditioning aligned to hold_map
        remap_id, remap_node = by_type[H3_TEMPORAL_REMAP_CONDITIONING_NODE][0]
        self.assertEqual(remap_node["inputs"]["hold_map"], [temp_id, 2])
        pass3_guider_id = pass3["inputs"]["guider"][0]
        self.assertEqual(graph[pass3_guider_id]["inputs"]["conditioning"], [remap_id, 0])

        # Final decode uses MiniMaxH3TemporalVAEDecode on Pass 3 output + hold_map, and Pass 1 audio verbatim
        self.assertNotIn("VAEDecode", by_type)
        dec_id, dec_node = by_type[H3_TEMPORAL_DECODE_NODE][0]
        self.assertEqual(dec_node["inputs"]["samples"], [pass3_id, 0])
        self.assertEqual(dec_node["inputs"]["hold_map"], [temp_id, 2])
        audio_dec = by_type["VAEDecodeAudio"][0][1]
        self.assertEqual(audio_dec["inputs"]["samples"], [pass1_id, 0])

    def test_temporal_upscale_standalone_and_normal_mode(self):
        options = dict(H3_DEFAULTS)
        options.update(
            prompt="camera whip pan",
            first_image=None,
            last_image=None,
            turbo_lora_name=None,
            turbo_variant="",
            steps=16,
            scheduler="beta",
            latent_upscale_model_name=None,
            temporal_upscale_model_name=MODEL_SPECS["h3_temporal_upscaler_4x_v2"].local_name,
            temporal_upscale_mode="full_4x",
            temporal_upscale_steps=2,
            stage_model_offload=False,
        )
        required = h3.required_nodes_for(
            "Text to video",
            False,
            "Off",
            use_turbo=False,
            latent_upscale=False,
            temporal_latent_upscale=True,
        )
        self.assertNotIn(H3_TEMPORAL_SAMPLER_NODE, required)
        self.assertNotIn(H3_TEMPORAL_REMAP_CONDITIONING_NODE, required)
        self.assertIn(H3_REFINEMENT_COMPILER_GUARD_NODE, required)
        options["available_nodes"] = set(options["available_nodes"]) | required

        graph = h3.build_fl2va_graph(**options)
        by_type = {}
        for nid, node in graph.items():
            by_type.setdefault(node["class_type"], []).append((nid, node))

        # 2 samplers: Pass 1 (full-res) + Pass 2 (temporal de-smear)
        self.assertEqual(len(by_type["SamplerCustomAdvanced"]), 2)
        self.assertNotIn(H3_LATENT_UPSCALER_NODE, by_type)
        self.assertNotIn(H3_TEMPORAL_SAMPLER_NODE, by_type)
        self.assertNotIn(H3_TEMPORAL_REMAP_CONDITIONING_NODE, by_type)
        # Normal mode uses base scheduler tail + base sampler
        sched_node = by_type[H3_TEMPORAL_SCHEDULE_NODE][0][1]
        self.assertEqual(sched_node["inputs"]["scheduler"], "beta")
        self.assertEqual(sched_node["inputs"]["total_steps"], 16)
        self.assertAlmostEqual(sched_node["inputs"]["inject"], 0.42)

        # Progress labels are human-readable
        self.assertEqual(
            node_stage(H3_TEMPORAL_UPSCALER_NODE),
            "Detecting fast motion and temporal upscaling",
        )
        self.assertEqual(node_stage(H3_TEMPORAL_DECODE_NODE), "Decoding output")

    def test_bundled_custom_nodes_remap_merge_and_decode_guards(self):
        with _load_temporal_node_module() as (mod, NestedTensor):
            # 1. H3TemporalRemapConditioning remaps last_frame onto dilated starts[world_len - 1]
            holds = [1] * 17 + [4] * 17 + [1] * 5  # 39 source frames -> 17 + 68 + 5 = 90 dilated frames
            hold_map = json.dumps({"holds": holds, "world_len": len(holds)})
            kf_first = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 8, 8)}
            kf_last = {"resolved_frame_index": 38, "latent": torch.ones(1, 24, 1, 8, 8)}
            cond = [[torch.zeros(1, 4), {"minimax_keyframes": [kf_first, kf_last]}]]

            (remapped,) = mod.H3TemporalRemapConditioning.execute(cond, hold_map=hold_map)
            out_kfs = remapped[0][1]["minimax_keyframes"]
            self.assertEqual(out_kfs[0]["resolved_frame_index"], 0)
            self.assertEqual(out_kfs[1]["resolved_frame_index"], 17 + 68 + 4)  # starts[38] == 89
            self.assertIs(out_kfs[1]["latent"], kf_last["latent"])

            # Calm hold_map returns conditioning untouched
            calm_map = json.dumps({"holds": [1] * 39, "world_len": 39})
            (unchanged,) = mod.H3TemporalRemapConditioning.execute(cond, hold_map=calm_map)
            self.assertIs(unchanged, cond)

            # 2. MiniMaxH3MergeMotionWindow strips stale noise_mask even when uncropped
            sample = {
                "samples": NestedTensor((torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 10))),
                "noise_mask": NestedTensor((torch.zeros(1, 1, 7, 4, 4), torch.zeros(1, 32, 2, 10))),
            }
            (merged,) = mod.MiniMaxH3MergeMotionWindow.execute(
                sample, sample, json.dumps({"cropped": False, "reason": "unmasked"})
            )
            self.assertNotIn("noise_mask", merged)
            self.assertIn("noise_mask", sample)  # original dict not mutated

            # 3. MiniMaxH3UpscaleSchedule returns 0-step empty tensor on all-zero noise_mask
            (empty_sigmas,) = mod.MiniMaxH3UpscaleSchedule.execute(
                model=None, samples=sample, scheduler="distilled_2step", skip_if_unmasked=True
            )
            self.assertEqual(empty_sigmas.numel(), 0)

            # 4. MiniMaxH3TemporalVAEDecode handles VAEs without .patcher (e.g. TensorRT VAE)
            class _PatcherlessVAE:
                def decode(self, video):
                    # 17 + 68 + 5 = 90 frames, tagged by frame index in channel 0
                    frames = torch.arange(90, dtype=torch.float32).view(90, 1, 1, 1).expand(90, 2, 2, 3)
                    return frames

            dilated_latent = {"samples": torch.zeros(1, 24, 27, 4, 4)}
            (decoded,) = mod.MiniMaxH3TemporalVAEDecode.execute(
                dilated_latent, _PatcherlessVAE(), hold_map=hold_map, unload_models_first=False
            )
            self.assertEqual(decoded.shape, (39, 2, 2, 3))
            self.assertEqual(int(decoded[0, 0, 0, 0].item()), 0)
            self.assertEqual(int(decoded[17, 0, 0, 0].item()), 17)
            self.assertEqual(int(decoded[18, 0, 0, 0].item()), 21)
            self.assertEqual(int(decoded[38, 0, 0, 0].item()), 89)

            # 5. Upstream hard-cut filter, taomate_2step schedule, and TaoMate detector
            hard_cut = torch.full((1, 16, 16), 1.2, dtype=torch.float32)
            _sust, _burst, is_cut = mod._step_motion_scores(hard_cut)
            self.assertTrue(is_cut)
            (tm_sigmas,) = mod.MiniMaxH3UpscaleSchedule.execute(
                model=None, samples=None, scheduler="taomate_2step", skip_if_unmasked=False
            )
            self.assertTrue(torch.allclose(tm_sigmas, torch.tensor([0.50, 0.3243, 0.0])))
            ckpt_text = (ROOT / "custom_nodes" / "H3TemporalUpscaler" / "temporal_checkpoint.py").read_text(encoding="utf-8")
            self.assertIn("class TaoMateSpatialLatentUpscaler", ckpt_text)
            self.assertIn('is_taomate = "spatial_residual.depthwise.weight" in sd', ckpt_text)


if __name__ == "__main__":
    unittest.main()
