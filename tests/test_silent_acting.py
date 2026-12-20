"""SOLRICKS Silent Acting motion LoRA: catalog, settings, T2VA/I2VA/Ref2VA graphs, H3 page, Storyboard scenes."""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h3_app.catalog as catalog
import h3_app.model_service as model_service
import h3_app.storyboard as sb
import h3_app.workflows.h3 as h3_workflow
from h3_app.config import RuntimeConfig
from h3_app.contracts import GENERATION_FIELDS, GenerationArguments
from h3_app.errors import H3Error
from h3_app.settings import GenerationRequest, OutputSettings, resolve_settings
from h3_app.storyboard.service import StoryboardService
from h3_app.workspace_store import WorkspaceStore
import h3_models
from h3_ui.h3 import page as h3_page
from h3_ui.settings_presentation import render_settings
from h3_ui.storyboard import api as sb_api, payload as sb_payload
from tests.workflow_cases import MODELS


_COMMON_NODES = {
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
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3ReferenceToVideo",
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
    catalog.LIGHTX2V_BYPASS_LORA_NODE,
    catalog.FUSED_MODULATION_NODE,
}


def _graph_args(builder, **overrides):
    signature = inspect.signature(builder)
    args = {
        name: catalog.UI_DEFAULTS.get(name, 0)
        for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    args.update(
        width=864,
        height=480,
        duration=5,
        steps=4,
        seed=42,
        scheduler="simple",
        turbo_lora_name="minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        turbo_variant=catalog.LIGHTX2V_4STEP_TURBO,
        turbo_strength=1.0,
        use_sol=False,
        use_sla=True,
        cache_mode="Off",
        model_name="minimax_h3_fl2va_pruned_nvfp4_convrot_int8.safetensors",
        models=MODELS,
        available_nodes=set(_COMMON_NODES),
    )
    args.update(overrides)
    return args


def _lora_nodes(graph: dict) -> list[dict]:
    return [
        node
        for node in graph.values()
        if node.get("class_type") == catalog.CORE_LORA_LOADER_NODE
        and node.get("inputs", {}).get("lora_name")
        == h3_models.MODEL_SPECS["silent_acting_lora"].local_name
    ]


class SilentActingCatalogAndPolicyTests(unittest.TestCase):
    def test_catalog_spec_and_defaults(self):
        spec = h3_models.MODEL_SPECS["silent_acting_lora"]
        self.assertEqual(spec.repo_id, "garyswansrs/index_tts_2_vllm")
        self.assertEqual(spec.folder, "loras")
        self.assertEqual(spec.local_name, "Silent_Acting_H3_v1.safetensors")
        self.assertEqual(spec.revision, "246184f126c55c65d86a29fec0e17dcb8a32fbed")
        self.assertEqual(
            spec.expected_sha256,
            "5a346758af26a08e2146abbc78e69ae37b35f8ef633dccd7b2bdc2768e4fc85c",
        )
        self.assertIn("silent_acting_lora", h3_models.LAZY_OPTIONAL_MODEL_KEYS)
        self.assertNotIn("silent_acting_lora", h3_models.PRELOAD_MODEL_KEYS)

        self.assertFalse(catalog.UI_DEFAULTS["silent_acting"])
        self.assertEqual(catalog.UI_DEFAULTS["silent_acting_strength"], 0.5)
        self.assertFalse(GenerationRequest().silent_acting)
        self.assertEqual(GenerationRequest().silent_acting_strength, 0.5)
        self.assertFalse(h3_page.setting_defaults()["silent_acting"])
        self.assertEqual(h3_page.setting_defaults()["silent_acting_strength"], 0.5)

    def test_resolve_settings_supports_all_video_modes_and_disables_for_image(self):
        for mode in ("Text to video", "First / last frame", "Reference media"):
            plan = resolve_settings(
                GenerationRequest(mode=mode, silent_acting=True, silent_acting_strength=1.4)
            )
            self.assertEqual(plan.issues, ())
            self.assertTrue(plan.effective.silent_acting)
            self.assertEqual(plan.effective.silent_acting_strength, 1.4)
            self.assertNotIn("silent_acting", plan.inactive)
            self.assertNotIn("silent_acting_strength", plan.inactive)

        img_plan = resolve_settings(
            GenerationRequest(
                mode="Text to video",
                output=OutputSettings(result_format="Image"),
                silent_acting=True,
                silent_acting_strength=1.4,
            )
        )
        self.assertFalse(img_plan.effective.silent_acting)
        self.assertIn("silent_acting", img_plan.inactive)
        self.assertIn("silent_acting_strength", img_plan.inactive)

        bad_plan = resolve_settings(
            GenerationRequest(silent_acting=True, silent_acting_strength=3.5)
        )
        self.assertTrue(any("Silent Acting strength" in msg for msg in bad_plan.issues))

    def test_positional_generation_arguments_backward_compat(self):
        idx = GENERATION_FIELDS.index("silent_acting")
        old_args = tuple(catalog.UI_DEFAULTS.get(name) for name in GENERATION_FIELDS[:idx])
        parsed = GenerationArguments.from_positional(old_args)
        self.assertFalse(parsed.values["silent_acting"])
        self.assertEqual(parsed.values["silent_acting_strength"], 0.5)

    def test_ensure_h3_silent_acting_delegates_to_ensure_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = RuntimeConfig(
                script_dir=root,
                comfy_dir=root,
                comfy_url="http://127.0.0.1:8188",
                models_config=root / "models.json",
                outputs_dir=root / "outputs",
            )
            with patch.object(model_service, "ensure_models") as mock_ensure:
                model_service.ensure_h3_silent_acting(runtime=runtime)
            mock_ensure.assert_called_once()
            self.assertEqual(mock_ensure.call_args.args[0], ("silent_acting_lora",))

    def test_render_settings_shows_silent_acting_status(self):
        plan = resolve_settings(GenerationRequest(silent_acting=True, silent_acting_strength=1.4))
        html = render_settings(plan)
        self.assertIn("Silent Acting", html)
        self.assertIn("1.4", html)


class SilentActingWorkflowGraphTests(unittest.TestCase):
    def test_t2va_i2va_and_ref2va_graphs_apply_silent_acting_lora(self):
        lora_file = h3_models.MODEL_SPECS["silent_acting_lora"].local_name

        # T2VA
        t2va = h3_workflow.build_fl2va_graph(
            **_graph_args(
                h3_workflow.build_fl2va_graph,
                prompt="A quiet listening close-up.",
                first_image=None,
                last_image=None,
                silent_acting_lora_name=lora_file,
                silent_acting_strength=1.4,
            )
        )
        t2va_loras = _lora_nodes(t2va)
        self.assertEqual(len(t2va_loras), 1)
        self.assertEqual(t2va_loras[0]["inputs"]["strength_model"], 1.4)

        # I2VA
        i2va = h3_workflow.build_fl2va_graph(
            **_graph_args(
                h3_workflow.build_fl2va_graph,
                prompt="Subtle blink and gentle smile.",
                first_image="portrait.png",
                last_image=None,
                silent_acting_lora_name=lora_file,
                silent_acting_strength=1.25,
            )
        )
        i2va_loras = _lora_nodes(i2va)
        self.assertEqual(len(i2va_loras), 1)
        self.assertEqual(i2va_loras[0]["inputs"]["strength_model"], 1.25)

        # Ref2VA
        ref2va = h3_workflow.build_ref2va_graph(
            **_graph_args(
                h3_workflow.build_ref2va_graph,
                prompt="<Picture 1> listens quietly.",
                reference_images=["portrait.png"],
                reference_videos=[],
                reference_audios=[],
                ref_image_size="match",
                model_name="minimax_h3_ref2va_pruned_nvfp4_convrot_int8.safetensors",
                turbo_lora_name="minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                silent_acting_lora_name=lora_file,
                silent_acting_strength=1.4,
            )
        )
        ref2va_loras = _lora_nodes(ref2va)
        self.assertEqual(len(ref2va_loras), 1)
        self.assertEqual(ref2va_loras[0]["inputs"]["strength_model"], 1.4)

    def test_refinement_lora_swap_preserves_silent_acting(self):
        lora_file = h3_models.MODEL_SPECS["silent_acting_lora"].local_name
        graph = h3_workflow.build_fl2va_graph(
            **_graph_args(
                h3_workflow.build_fl2va_graph,
                prompt="A quiet close-up.",
                first_image="portrait.png",
                last_image=None,
                latent_upscale_model_name="minimax_h3_latent_upscaler_bf16.safetensors",
                latent_upscale_refine_steps=2,
                refinement_lora_name="minimax_h3_dmad_4step_lora.safetensors",
                refinement_variant=catalog.DMAD_4STEP_LORA,
                silent_acting_lora_name=lora_file,
                silent_acting_strength=1.4,
            )
        )
        # Stage 1 + Stage 2 refinement branch both keep Silent Acting attached.
        self.assertEqual(len(_lora_nodes(graph)), 2)

    def test_required_nodes_includes_lora_loader_when_enabled(self):
        nodes = h3_workflow.required_nodes_for(
            "Text to video",
            use_sol=False,
            cache_mode="Off",
            use_turbo=False,
            use_silent_acting=True,
        )
        self.assertIn(catalog.CORE_LORA_LOADER_NODE, nodes)


class SilentActingMainFormAndStoryboardTests(unittest.TestCase):
    def test_main_h3_form_exposes_silent_acting_outside_fine_tune(self):
        html = (Path(h3_page.__file__).with_name("page") / "index.html").read_text(encoding="utf-8")
        fine_start = html.index('id="fine"')
        compose_start = html.index('aria-label="Compose"')
        sa_pos = html.index('id="silent-acting"')
        self.assertGreater(sa_pos, compose_start)
        self.assertGreater(sa_pos, fine_start)

    def test_storyboard_scene_level_toggle_across_modes(self):
        self.assertIn("silent_acting", sb.model.SCENE_FIELDS)
        self.assertIn("silent_acting_strength", sb.model.SCENE_FIELDS)
        self.assertNotIn("silent_acting", sb.model.PROFILE_FIELDS)
        self.assertNotIn("silent_acting_strength", sb.model.PROFILE_FIELDS)

        defaults = sb.model.request_defaults()
        profile = sb.model.make_profile(defaults, defaults)
        s1 = sb.model.new_scene("Quiet T2V", "Listening silently.", mode=sb.TEXT, silent_acting=True, silent_acting_strength=1.4)
        s2 = sb.model.new_scene("Talking I2V", "Speaking aloud.", mode=sb.FRAMES, silent_acting=False)
        s3 = sb.model.new_scene("Quiet Ref2V", "<Picture 1> nods quietly.", mode=sb.REFERENCES, silent_acting=True, silent_acting_strength=1.2)
        board = sb.model.new_storyboard("Acting test", profile, scenes=[s1, s2, s3])

        # Request values honor each scene independently across T2VA / I2VA / Ref2VA.
        r1 = sb.model.scene_request_values(board, 0, defaults, seed=1)
        r2 = sb.model.scene_request_values(board, 1, defaults, seed=2)
        r3 = sb.model.scene_request_values(board, 2, defaults, seed=3)
        self.assertTrue(r1["silent_acting"])
        self.assertEqual(r1["silent_acting_strength"], 1.4)
        self.assertFalse(r2["silent_acting"])
        self.assertTrue(r3["silent_acting"])
        self.assertEqual(r3["silent_acting_strength"], 1.2)

        # scene_inputs omits silent_acting when False (backward compat) and tracks it when True.
        i1 = sb.model.scene_inputs(board, 0)
        i2 = sb.model.scene_inputs(board, 1)
        self.assertTrue(i1["silent_acting"])
        self.assertEqual(i1["silent_acting_strength"], 1.4)
        self.assertNotIn("silent_acting", i2)

        # Payload exposes per-scene fields and summary tag.
        data = sb_payload.board_payload("b1", board)
        self.assertTrue(data["scenes"][0]["silent_acting"])
        self.assertEqual(data["scenes"][0]["silent_acting_strength"], 1.4)
        self.assertIn("silent acting", data["scenes"][0]["summary"])
        self.assertFalse(data["scenes"][1]["silent_acting"])
        self.assertNotIn("silent acting", data["scenes"][1]["summary"])

    def test_storyboard_service_update_and_api_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = RuntimeConfig(
                script_dir=root,
                comfy_dir=root,
                comfy_url="http://127.0.0.1:8188",
                models_config=root / "models.json",
                outputs_dir=root / "outputs",
            )
            service = StoryboardService(WorkspaceStore(root / "boards"), runtime=runtime)
            defaults = sb.model.request_defaults()
            profile = sb.model.make_profile(defaults, defaults)
            board_id = service.create("owner", "Board", profile)
            board = service.load("owner", board_id)
            scene_id = board["scenes"][0]["id"]
            updated = service.update_scene(
                "owner", board_id, scene_id, silent_acting=True, silent_acting_strength=1.35
            )
            self.assertTrue(updated["scenes"][0]["silent_acting"])
            self.assertEqual(updated["scenes"][0]["silent_acting_strength"], 1.35)

            # API plan parser supports scene-level silent_acting.
            planned = sb_api._generated_plan(
                {
                    "prompt": "Quiet reaction shot",
                    "seconds": 5,
                    "mode": sb.REFERENCES,
                    "silent_acting": True,
                    "silent_acting_strength": 1.5,
                },
                1,
                set(),
            )
            self.assertTrue(planned["silent_acting"])
            self.assertEqual(planned["silent_acting_strength"], 1.5)


if __name__ == "__main__":
    unittest.main()
