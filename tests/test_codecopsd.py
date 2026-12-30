"""CodecOPSD Ref2VA reference-token pruning: defaults, policy, graph wiring, lazy provisioning."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h3_app.catalog as catalog
import h3_app.generation.construct_graph as construct_graph_mod
import h3_app.generation.h3 as h3_generation
import h3_app.generation.requests as generation_requests
import h3_app.generation.services as generation_services
import h3_app.workflows.h3 as h3_workflow
from h3_app.config import RuntimeConfig
from h3_app.contracts import GENERATION_FIELDS, GenerationArguments
from h3_app.errors import H3Error
from h3_app.model_types import ModelConfig
from h3_app.policy import resolve_sol_policy
from h3_app.settings import GenerationRequest, SamplingSettings, resolve_settings
from h3_app.status import node_stage
import h3_models
import h3_requirements
import h3_sources
from h3_ui import application as app
from h3_ui.h3 import page as h3_page
from h3_ui.settings_presentation import render_settings
from tests.workflow_cases import MODELS


def _ref2va_graph_args(**overrides):
    signature = inspect.signature(h3_workflow.build_ref2va_graph)
    args = {
        name: catalog.UI_DEFAULTS.get(name, 0)
        for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    args.update(
        prompt="The golden retriever from <Picture 1> runs like <Video 1>.",
        reference_images=["dog.png"],
        reference_videos=["run.mp4"],
        reference_audios=["bark.wav"],
        ref_image_size="match",
        width=864,
        height=480,
        duration=5,
        steps=6,
        seed=42,
        scheduler="simple",
        turbo_lora_name="pika_h3_flex_ref2va_v1_bf16.safetensors",
        turbo_variant=catalog.PIKA_FLEX,
        turbo_strength=1.0,
        use_sol=False,
        use_sla=True,
        cache_mode="Off",
        model_name="minimax_h3_ref2va_pruned_nvfp4_convrot_int8.safetensors",
        models=MODELS,
        available_nodes={
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "LoadImage",
            "LoadVideo",
            "GetVideoComponents",
            "LoadAudio",
            "RandomNoise",
            "BasicGuider",
            "BasicScheduler",
            "ManualSigmas",
            "SplitSigmas",
            "SamplerCustomAdvanced",
            "VAEDecode",
            "VAEDecodeAudio",
            "CreateVideo",
            catalog.CORE_LORA_LOADER_NODE,
            catalog.CORE_SAMPLER_NODE,
            catalog.H3_SIGMA_SHIFT_NODE,
            catalog.SLA_ATTENTION_NODE,
            catalog.VEDA_ATTENTION_NODE,
            catalog.SAGE_ATTENTION_NODE,
            catalog.CHUNK_FEED_FORWARD_NODE,
            catalog.H3_CONDITIONING_CACHE_NODE,
            catalog.H3_NVENC_SAVE_NODE,
            catalog.H3_LATENT_UPSCALER_NODE,
            catalog.H3_LATENT_UPSCALER_LOADER_NODE,
            catalog.H3_REFINEMENT_COMPILER_GUARD_NODE,
            catalog.H3_SEPARATE_AV_LATENT_NODE,
            catalog.H3_COMBINE_AV_LATENT_NODE,
            catalog.H3_CODECOPSD_ENCODE_NODE,
            catalog.H3_CODECOPSD_LORA_NODE,
            catalog.LIGHTX2V_BYPASS_LORA_NODE,
            catalog.FUSED_MODULATION_NODE,
        },
        codecopsd=True,
        codecopsd_pruning="default",
        codecopsd_drop_rate=66,
        codecopsd_vlm_drop=True,
    )
    args.update(overrides)
    return args


class CodecOpsdDefaultsAndPolicyTests(unittest.TestCase):
    def test_defaults_are_on_for_ref2va_and_pinned_in_catalog(self):
        self.assertTrue(catalog.UI_DEFAULTS["codecopsd"])
        self.assertEqual(catalog.UI_DEFAULTS["codecopsd_pruning"], "default")
        self.assertEqual(catalog.UI_DEFAULTS["codecopsd_drop_rate"], 66)
        self.assertTrue(catalog.UI_DEFAULTS["codecopsd_vlm_drop"])
        self.assertTrue(GenerationRequest().codecopsd)
        self.assertTrue(h3_page.setting_defaults()["codecopsd"])

        spec = h3_models.MODEL_SPECS["codecopsd_ref2va_lora"]
        self.assertEqual(spec.repo_id, "HikariDawn/CodecOPSD-H3-Ref2VA")
        self.assertEqual(spec.local_name, "codecopsd_minimax_h3_ref2va_v1.5.safetensors")
        self.assertIsNotNone(spec.revision)
        self.assertIsNotNone(spec.expected_sha256)
        self.assertIn("codecopsd_ref2va_lora", h3_models.LAZY_OPTIONAL_MODEL_KEYS)
        self.assertNotIn("codecopsd_ref2va_lora", h3_models.PRELOAD_MODEL_KEYS)
        v1_spec = h3_models.MODEL_SPECS["codecopsd_ref2va_v1_lora"]
        self.assertEqual(v1_spec.local_name, "codecopsd_minimax_h3_ref2va.safetensors")
        self.assertIn("codecopsd_ref2va_v1_lora", h3_models.LAZY_OPTIONAL_MODEL_KEYS)
        self.assertEqual(h3_sources.CODECOPSD_REPO, "https://github.com/Kiteretsu77/CodecOPSD.git")
        self.assertTrue(h3_sources.CODECOPSD_REF)
        self.assertIn("imageio-ffmpeg==0.7.0", h3_requirements.INSTALL_CONSTRAINTS)

    def test_positional_arguments_preserve_backward_compatibility(self):
        prefix = [None] * GENERATION_FIELDS.index("codecopsd")
        parsed = GenerationArguments.from_positional(prefix)
        self.assertTrue(parsed.values["codecopsd"])
        self.assertEqual(parsed.values["codecopsd_pruning"], "default")
        self.assertEqual(parsed.values["codecopsd_drop_rate"], 66)
        self.assertTrue(parsed.values["codecopsd_vlm_drop"])

    def test_inactive_outside_ref2va_without_spurious_adjustments(self):
        t2v = resolve_settings(GenerationRequest(mode="Text to video"))
        self.assertFalse(t2v.effective.codecopsd)
        self.assertTrue(t2v.requested.codecopsd)
        self.assertIn("codecopsd", t2v.inactive)
        self.assertFalse(any(a.field == "codecopsd" for a in t2v.adjustments))

        fl2va = resolve_settings(GenerationRequest(mode="First / last frame"))
        self.assertFalse(fl2va.effective.codecopsd)
        self.assertIn("codecopsd", fl2va.inactive)

    def test_active_by_default_in_ref2va_and_resolves_conflicts(self):
        plan = resolve_settings(
            GenerationRequest(
                mode="Reference media",
                cache_mode="FirstBlockCache",
                sampling=SamplingSettings(attention_mode="Sol-Attn"),
            )
        )
        self.assertTrue(plan.effective.codecopsd)
        self.assertEqual(plan.effective.sampling.attention_mode, "SLA")
        self.assertEqual(plan.effective.cache_mode, "Off")
        self.assertTrue(any(a.field == "attention_mode" for a in plan.adjustments))
        self.assertTrue(any(a.field == "cache_mode" for a in plan.adjustments))
        self.assertIn("codecopsd_drop_rate", plan.inactive)

        rendered = render_settings(plan)
        self.assertIn("CodecOPSD", rendered)
        self.assertIn("On · default · VLM drop on (BF16)", rendered)

    def test_audio_only_keeps_the_selected_attention_and_cache(self):
        values = {
            "mode": "Reference media", "ref_audio_1": "voice.wav",
            "attention_mode": "Sol-Attn", "cache_mode": "FirstBlockCache", "latent_upscale": False,
        }
        plan = app.H3.resolve_request_settings(values)
        self.assertFalse(plan.effective.codecopsd)
        self.assertEqual(plan.effective.sampling.attention_mode, "Sol-Attn")
        self.assertEqual(plan.effective.cache_mode, "FirstBlockCache")
        for slot in ("ref_image_9", "ref_video_3"):
            plan = app.H3.resolve_request_settings({**values, slot: "reference"})
            self.assertTrue(plan.effective.codecopsd)
            self.assertEqual(plan.effective.sampling.attention_mode, "SLA")
            self.assertEqual(plan.effective.cache_mode, "Off")

    def test_qwen35_9b_disables_codecopsd_with_adjustment(self):
        plan = resolve_settings(
            GenerationRequest(
                mode="Reference media",
                sampling=SamplingSettings(text_encoder="Qwen3.5 9B INT8 ConvRot"),
            )
        )
        self.assertFalse(plan.effective.codecopsd)
        self.assertIn("codecopsd", plan.inactive)
        self.assertTrue(any(a.field == "codecopsd" for a in plan.adjustments))

    def test_invalid_pruning_mode_and_drop_rate_are_rejected(self):
        bad_mode = resolve_settings(
            GenerationRequest(mode="Reference media", codecopsd_pruning="bogus")
        )
        self.assertTrue(any("CodecOPSD pruning mode" in issue for issue in bad_mode.issues))

        for bad_rate in (0, 4, 96, float("nan"), True, "50"):
            with self.subTest(bad_rate=bad_rate):
                plan = resolve_settings(
                    GenerationRequest(
                        mode="Reference media",
                        codecopsd_pruning="priority",
                        codecopsd_drop_rate=bad_rate,
                    )
                )
                self.assertTrue(any("CodecOPSD drop rate" in issue for issue in plan.issues))


class CodecOpsdGraphTests(unittest.TestCase):
    def test_ref2va_uses_codecopsd_encode_and_lora_after_attention(self):
        graph = h3_workflow.build_ref2va_graph(**_ref2va_graph_args())
        by_type = {}
        for nid, node in graph.items():
            by_type.setdefault(node["class_type"], []).append((nid, node))

        self.assertIn(catalog.H3_CODECOPSD_ENCODE_NODE, by_type)
        self.assertNotIn("MiniMaxH3ReferenceToVideo", by_type)
        self.assertEqual(len(by_type[catalog.H3_CODECOPSD_LORA_NODE]), 1)

        enc_id, enc = by_type[catalog.H3_CODECOPSD_ENCODE_NODE][0]
        self.assertEqual(enc["inputs"]["codec_pruning"], "default")
        self.assertEqual(enc["inputs"]["drop_rate"], 66)
        self.assertTrue(enc["inputs"]["vlm_drop"])
        self.assertEqual(enc["inputs"]["picture_size"], "Adjusted (CodecOPSD)")
        self.assertEqual(enc["inputs"]["video_size"], "Adjusted (CodecOPSD)")
        self.assertEqual(enc["inputs"]["vlm_precision"], "bf16")
        # Video input connects directly to LoadVideo for bit-exact training-matched decode.
        video_source_id = enc["inputs"]["ref_videos.ref_video_0"][0]
        self.assertEqual(graph[video_source_id]["class_type"], "LoadVideo")
        audio_source_id = enc["inputs"]["ref_video_audios.ref_video_audio_0"][0]
        self.assertEqual(graph[audio_source_id]["class_type"], "GetVideoComponents")
        self.assertEqual(enc["inputs"]["ref_video_audios.ref_video_audio_0"][1], 1)

        lora_id, lora = by_type[catalog.H3_CODECOPSD_LORA_NODE][0]
        self.assertEqual(
            lora["inputs"]["lora_name"],
            h3_models.MODEL_SPECS["codecopsd_ref2va_lora"].local_name,
        )
        self.assertFalse(lora["inputs"]["sage_attention"])
        # CodecOPSDLoRA must sit downstream of SLA so DropWrapper supplies the pruned layout.
        chain = []
        cursor = lora["inputs"]["model"][0]
        while cursor in graph:
            chain.append(graph[cursor]["class_type"])
            upstream = graph[cursor]["inputs"].get("model")
            cursor = upstream[0] if isinstance(upstream, list) else None
        self.assertIn(catalog.SLA_ATTENTION_NODE, chain)
        self.assertIn(catalog.CORE_LORA_LOADER_NODE, chain)

        self.assertEqual(
            node_stage(catalog.H3_CODECOPSD_ENCODE_NODE),
            "Encoding prompt and pruning reference tokens",
        )
        self.assertEqual(
            node_stage(catalog.H3_CODECOPSD_LORA_NODE),
            "Configuring generation model",
        )

    def test_audio_only_ref2va_skips_codecopsd(self):
        graph = h3_workflow.build_ref2va_graph(
            **_ref2va_graph_args(reference_images=[], reference_videos=[], reference_audios=["voice.wav"])
        )
        classes = {node["class_type"] for node in graph.values()}
        self.assertIn("MiniMaxH3ReferenceToVideo", classes)
        self.assertNotIn(catalog.H3_CODECOPSD_ENCODE_NODE, classes)
        self.assertNotIn(catalog.H3_CODECOPSD_LORA_NODE, classes)

    def test_two_stage_latent_upscale_preserves_codecopsd_on_both_stages(self):
        graph = h3_workflow.build_ref2va_graph(
            **_ref2va_graph_args(
                width=1280,
                height=768,
                latent_upscale_model_name="upscaler.safetensors",
                refinement_lora_name="minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors",
                refinement_variant=catalog.LIGHTX2V_FUSION_8STEP_FULL,
                latent_upscale_refine_steps=2,
            )
        )
        encodes = [n for n in graph.values() if n["class_type"] == catalog.H3_CODECOPSD_ENCODE_NODE]
        loras = [n for n in graph.values() if n["class_type"] == catalog.H3_CODECOPSD_LORA_NODE]
        self.assertEqual(len(encodes), 2)
        self.assertEqual({(n["inputs"]["width"], n["inputs"]["height"]) for n in encodes}, {(640, 384), (1280, 768)})
        # Base stage and swapped refinement LoRA stage both wrap with CodecOPSDLoRA.
        self.assertGreaterEqual(len(loras), 2)
        # Only the base pass needs a dense first step. Both refinement steps stay sparse.
        # Follow the active models since swapping LoRAs leaves unused nodes in the graph.
        schedules = {}
        for node in graph.values():
            if node["class_type"] != "BasicGuider":
                continue
            model = graph[node["inputs"]["model"][0]]
            refinement = model["class_type"] == catalog.H3_REFINEMENT_COMPILER_GUARD_NODE
            while model["class_type"] != catalog.SLA_ATTENTION_NODE:
                model = graph[model["inputs"]["model"][0]]
            inputs = model["inputs"]
            schedules["refine" if refinement else "base"] = (inputs["dense_steps"], inputs["dense_last_steps"])
        self.assertEqual(schedules, {"base": ("0", 0), "refine": ("", 0)})

    def test_codecopsd_settings_invalidate_conditioning_cache_key(self):
        def cache_key(graph):
            return next(
                n["inputs"]["cache_key"]
                for n in graph.values()
                if n["class_type"] == catalog.H3_CONDITIONING_CACHE_NODE
            )

        g_default = h3_workflow.build_ref2va_graph(**_ref2va_graph_args(codecopsd_pruning="default"))
        g_priority = h3_workflow.build_ref2va_graph(
            **_ref2va_graph_args(codecopsd_pruning="priority", codecopsd_drop_rate=80)
        )
        g_off = h3_workflow.build_ref2va_graph(**_ref2va_graph_args(codecopsd=False))
        self.assertNotEqual(cache_key(g_default), cache_key(g_priority))
        self.assertNotEqual(cache_key(g_default), cache_key(g_off))

    def test_fl2va_rejects_codecopsd_options(self):
        with self.assertRaises(TypeError):
            h3_workflow.build_fl2va_graph(
                prompt="x", first_image=None, last_image=None, codecopsd=True
            )

    def test_incompatible_sol_and_cache_rejected_in_model_stack(self):
        with self.assertRaisesRegex(H3Error, "Sol-Attn"):
            h3_workflow.build_ref2va_graph(**_ref2va_graph_args(use_sol=True, use_sla=False))
        with self.assertRaisesRegex(H3Error, "cache acceleration"):
            h3_workflow.build_ref2va_graph(**_ref2va_graph_args(cache_mode="FirstBlockCache"))


class CodecOpsdPreparationAndProvisioningTests(unittest.TestCase):
    def test_ensure_h3_codecopsd_downloads_on_demand(self):
        with (
            patch.object(app.model_service, "stale_model_keys", return_value=[]),
            patch.object(app.model_service, "sync_models") as sync,
            patch.object(app.model_service, "model_file_is_ready", return_value=True),
        ):
            app.MODELS.ensure_h3_codecopsd()
            sync.assert_not_called()
        with (
            patch.object(app.model_service, "stale_model_keys", return_value=["codecopsd_ref2va_lora"]),
            patch.object(app.model_service, "sync_models") as sync,
            patch.object(app.model_service, "model_file_is_ready", return_value=True),
        ):
            app.MODELS.ensure_h3_codecopsd()
            sync.assert_called_once()
            self.assertEqual(sync.call_args.kwargs["model_keys"], ("codecopsd_ref2va_lora",))

    def test_generate_auto_disables_sol_and_records_provenance(self):
        values = {
            **catalog.UI_DEFAULTS,
            "mode": "Reference media",
            "prompt": "A dog runs like <Video 1>.",
            "first_image": None,
            "last_image": None,
            **{f"ref_image_{i}": None for i in range(1, 10)},
            **{f"ref_video_{i}": None for i in range(1, 4)},
            **{f"ref_audio_{i}": None for i in range(1, 4)},
            **{f"fl2va_audio_{i}": None for i in range(1, 4)},
            "ref_image_1": "dog.png",
            "ref_video_1": "run.mp4",
            "ref_image_size": "match",
            "attention_mode": "Auto",
            "text_encoder": "BF16",
            "stage_model_offload": True,
            "latent_upscale": False,
            "cache_mode": "Spectrum",
            "sol_step_off": 0.0,
            "sol_sink_tokens": 0,
            "upscale_resolution": catalog.DEFAULT_UPSCALE_RESOLUTION,
            "ltx25_model": h3_models.DEFAULT_LTX25_MODEL,
            "codecopsd": True,
            "codecopsd_pruning": "priority",
            "codecopsd_drop_rate": 75,
            "codecopsd_vlm_drop": True,
        }
        request = generation_requests.H3Request.from_values(values)
        available = _ref2va_graph_args()["available_nodes"] | {
            catalog.H3_STAGE_OFFLOAD_NODE,
            catalog.H3_STAGE_OFFLOAD_POLICY_NODE,
        }
        captured_ref_kwargs = {}

        def fake_build_ref2va(**kwargs):
            captured_ref_kwargs.update(kwargs)
            return {}

        ensure_codecopsd = Mock()
        models = MODELS
        services = generation_services.GenerationServices(
            workflows=generation_services.WorkflowsServices(
                build_fl2va_graph=Mock(return_value={}),
                build_ltx25_graph=Mock(return_value={}),
                build_ref2va_graph=fake_build_ref2va,
                build_remake_graph=Mock(return_value={}),
                build_upscale_graph=Mock(return_value=({}, 0)),
                build_face_refine_graph=Mock(return_value={}),
            ),
            media=generation_services.MediaServices(
                postprocess_video=Mock(),
                probe_video_metadata=Mock(),
                resolve_audio_output=Mock(),
                resolve_image_outputs=Mock(),
                resolve_output=Mock(return_value=Path("out.mp4")),
                stage_file=Mock(),
            ),
            models=generation_services.ModelsServices(
                ensure_ace_music_flash_models=Mock(return_value=False),
                missing_ace_music_flash_model_names=Mock(return_value=[]),
                ensure_audio_vae=Mock(return_value=False),
                ensure_base_video_vae=Mock(return_value=False),
                ensure_h3_latent_upscaler_model=Mock(return_value=False),
                ensure_h3_semantic_bridge=Mock(),
                ensure_h3_codecopsd=ensure_codecopsd,
                ensure_h3_veda_predictor=Mock(),
                ensure_h3_text_encoder=Mock(return_value=("bf16_enc.safetensors", True)),
                ensure_int8_video_vae=Mock(return_value=False),
                ensure_lightvae=Mock(return_value=False),
                ensure_ltx25_models=Mock(return_value=False),
                ensure_ltx25_ingredients_model=Mock(return_value=False),
                ensure_ltx25_upscale_models=Mock(return_value=False),
                ensure_music3_models=Mock(return_value=False),
                ensure_qwen_image21_models=Mock(return_value=False),
                ensure_yue2_models=Mock(return_value=False),
                ensure_profile_model=Mock(return_value=False),
                ensure_seedvr2_upscale_models=Mock(return_value=False),
                ensure_single_frame_image_vae=Mock(return_value=False),
                ensure_trt_video_vae_engine=Mock(return_value=False),
                ensure_turbo_lora=Mock(return_value=False),
                load_model_config=Mock(return_value=models),
                missing_ltx25_model_names=Mock(return_value=[]),
                missing_music3_model_names=Mock(return_value=[]),
                missing_qwen_image21_model_names=Mock(return_value=[]),
                missing_yue2_model_names=Mock(return_value=[]),
                trt_vae_decoder_paths=Mock(return_value=()),
                unload_comfy_models=Mock(),
                h3_text_encoder_settings=Mock(return_value=("text_encoder_bf16", "bf16_enc.safetensors", True)),
                model_file_is_ready=Mock(return_value=True),
                unload_prompt_rewriter=Mock(),
                ensure_model_keys=Mock(return_value=False),
                ensure_h3_regenerate_models=Mock(return_value=False),
            ),
            execution=generation_services.ExecutionServices(
                object_info=Mock(return_value={name: {} for name in available}),
                poll_comfy_progress=Mock(return_value={}),
                stream_comfy_progress=Mock(return_value={}),
                submit_prompt=Mock(return_value="prompt-123"),
                wait_for_history=Mock(return_value={}),
            ),
            policy=generation_services.PolicyServices(
                resolve_request_settings=lambda vals: resolve_settings(GenerationRequest.from_values(vals)),
                resolve_sol_policy=resolve_sol_policy,
            ),
        )
        runtime = SimpleNamespace(
            comfy_dir=Path("."),
            output_dir=Path("."),
            outputs_dir=Path("."),
            manifest_path=Path("manifest.json"),
            memory_profile="dynamic-vram",
            dense_attention_backend="kitchen",
        )
        captured_snapshot = {}

        def fake_write_snapshot(path, snapshot):
            captured_snapshot.update(snapshot)

        def fake_finish(*args, **kwargs):
            return Path("out.mp4")
            yield

        with (
            patch.object(h3_generation, "write_snapshot", side_effect=fake_write_snapshot),
            patch.object(h3_generation, "finish_video", side_effect=fake_finish),
            patch.object(h3_generation, "is_cpu_only", return_value=False),
        ):
            list(h3_generation.generate(request, services, runtime, run_context={}))

        ensure_codecopsd.assert_called_once_with()
        self.assertTrue(captured_ref_kwargs["codecopsd"])
        self.assertEqual(captured_ref_kwargs["codecopsd_pruning"], "priority")
        self.assertEqual(captured_ref_kwargs["codecopsd_drop_rate"], 75)
        self.assertTrue(captured_ref_kwargs["codecopsd_vlm_drop"])
        self.assertFalse(captured_ref_kwargs["use_sol"])
        self.assertEqual(captured_ref_kwargs["cache_mode"], "Off")
        self.assertFalse(captured_ref_kwargs["smart_stage_offload"])

        snap = captured_snapshot["settings"]
        self.assertTrue(snap["codecopsd"])
        self.assertEqual(snap["codecopsd_pruning"], "priority")
        self.assertEqual(snap["codecopsd_drop_rate"], 75)
        self.assertTrue(snap["codecopsd_vlm_drop"])
        self.assertEqual(snap["codecopsd_lora"], h3_models.MODEL_SPECS["codecopsd_ref2va_lora"].local_name)
        self.assertEqual(snap["codecopsd_sha256"], h3_models.MODEL_SPECS["codecopsd_ref2va_lora"].expected_sha256)


if __name__ == "__main__":
    unittest.main()
