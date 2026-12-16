"""Tests for ComfyUI-MiniMaxH3-Accelerator integration (Option A, default)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from h3_app import catalog, contracts, policy, status
from h3_app.errors import H3Error
from h3_app.settings import (
    FinishingSettings,
    GenerationRequest,
    OutputSettings,
    ResolutionContext,
    preset_settings,
    resolve_settings,
)
from h3_app.workflows import h3 as h3_workflows
from h3_ui.system.page import parse_backend_status
import h3_sources
from tests.workflow_cases import AVAILABLE_NODES, H3_DEFAULTS, MODELS


def _nodes_by_type(graph: dict, class_type: str) -> list[tuple[str, dict]]:
    return [
        (node_id, node)
        for node_id, node in graph.items()
        if node["class_type"] == class_type
    ]


class H3AcceleratorPolicyAndSettingsTests(unittest.TestCase):
    def test_accelerator_is_default_with_balanced_preset_and_2_refine_steps(self):
        self.assertEqual(catalog.DEFAULT_ACCELERATOR, "Accelerator")
        self.assertEqual(catalog.DEFAULT_H3_ACCELERATOR_PRESET, "Balanced")
        self.assertEqual(catalog.UI_DEFAULTS["cache_mode"], "Accelerator")
        self.assertEqual(catalog.UI_DEFAULTS["accelerator_preset"], "Balanced")
        self.assertEqual(catalog.UI_DEFAULTS["latent_upscale_refine_steps"], 2)

        req = GenerationRequest()
        self.assertEqual(req.cache_mode, "Accelerator")
        self.assertEqual(req.accelerator_preset, "Balanced")
        self.assertEqual(req.sampling.latent_upscale_refine_steps, 2)

    def test_turbo_policy_allows_accelerator_without_warning(self):
        mode, note = policy.resolve_cache_policy("Accelerator", use_turbo=True)
        self.assertEqual(mode, "Accelerator")
        self.assertIsNone(note)

    def test_accelerator_stays_enabled_for_latent_upscale_long_videos_and_temporal(self):
        req = GenerationRequest(
            preset="Balanced",
            generation_mode="Turbo",
            cache_mode="Accelerator",
            accelerator_preset="Balanced",
            sampling=preset_settings("Balanced", "Turbo"),
            output=OutputSettings(width=1376, height=768, duration=20),
            finishing=FinishingSettings(latent_upscale=True, temporal_latent_upscale=False),
        )
        plan = resolve_settings(req)
        self.assertEqual(plan.effective.cache_mode, "Accelerator")
        self.assertEqual(plan.effective.accelerator_preset, "Balanced")
        self.assertNotIn("accelerator_preset", plan.inactive)
        self.assertEqual(plan.issues, ())

        # Single-window with temporal latent upscale also keeps Accelerator on Stage 1.
        req_temporal = replace(
            req,
            output=OutputSettings(width=1376, height=768, duration=5),
            finishing=FinishingSettings(latent_upscale=True, temporal_latent_upscale=True),
        )
        plan_temporal = resolve_settings(req_temporal)
        self.assertEqual(plan_temporal.effective.cache_mode, "Accelerator")
        self.assertEqual(plan_temporal.issues, ())

    def test_accelerator_disabled_when_codecopsd_active_but_allowed_when_off(self):
        ctx = ResolutionContext(has_visual_references=True)
        req_on = GenerationRequest(
            mode="Reference media",
            cache_mode="Accelerator",
            codecopsd=True,
        )
        plan_on = resolve_settings(req_on, ctx)
        self.assertEqual(plan_on.effective.cache_mode, "Off")
        self.assertIn("accelerator_preset", plan_on.inactive)

        req_off = replace(req_on, codecopsd=False)
        plan_off = resolve_settings(req_off, ctx)
        self.assertEqual(plan_off.effective.cache_mode, "Accelerator")
        self.assertNotIn("accelerator_preset", plan_off.inactive)

    def test_invalid_accelerator_preset_reports_issue(self):
        req = GenerationRequest(
            cache_mode="Accelerator",
            accelerator_preset="WarpSpeed",
        )
        plan = resolve_settings(req)
        self.assertTrue(any("Accelerator preset" in issue for issue in plan.issues))

    def test_legacy_caches_still_disabled_for_latent_upscale_and_long_videos(self):
        for legacy in ("Spectrum", "FirstBlockCache", "EasyCache"):
            req = GenerationRequest(
                cache_mode=legacy,
                finishing=FinishingSettings(latent_upscale=True),
            )
            plan = resolve_settings(req)
            self.assertEqual(plan.effective.cache_mode, "Off")
            self.assertIn("accelerator_preset", plan.inactive)


class H3AcceleratorWorkflowGraphTests(unittest.TestCase):
    def _build_fl2va(self, **overrides):
        params = {
            **H3_DEFAULTS,
            "steps": 8,
            "turbo_lora_name": MODELS.turbo_fusion_8step_full_lora,
            "turbo_variant": catalog.LIGHTX2V_FUSION_8STEP_FULL,
            "use_sla": True,
            "sla_preset": "Balanced",
            "cache_mode": "Accelerator",
            "accelerator_preset": "Balanced",
            **overrides,
        }
        return h3_workflows.build_fl2va_graph(**params)

    def test_single_pass_wires_accelerator_into_guider_and_scheduler(self):
        graph = self._build_fl2va(
            latent_upscale_model_name=None,
            accelerator_preset="Max Speed",
        )
        accels = _nodes_by_type(graph, catalog.H3_ACCELERATOR_NODE)
        self.assertEqual(len(accels), 1)
        accel_id, accel_node = accels[0]
        self.assertEqual(accel_node["inputs"]["preset"], "Max Speed")

        # Must sit after MiniMaxH3SigmaShift (which sits after SLA & LoRA).
        upstream_id = accel_node["inputs"]["model"][0]
        self.assertEqual(graph[upstream_id]["class_type"], catalog.H3_SIGMA_SHIFT_NODE)

        guiders = _nodes_by_type(graph, "BasicGuider")
        schedulers = _nodes_by_type(graph, "BasicScheduler")
        self.assertEqual(len(guiders), 1)
        self.assertEqual(len(schedulers), 1)
        self.assertEqual(guiders[0][1]["inputs"]["model"], [accel_id, 0])
        self.assertEqual(schedulers[0][1]["inputs"]["model"], [accel_id, 0])

    def test_option_a_latent_upscale_2_refine_steps_accelerates_stage1_only(self):
        graph = self._build_fl2va(
            width=1280,
            height=768,
            latent_upscale_model_name="upscaler.safetensors",
            latent_upscale_refine_steps=2,
        )
        accels = _nodes_by_type(graph, catalog.H3_ACCELERATOR_NODE)
        self.assertEqual(len(accels), 1)
        accel_id, accel_node = accels[0]
        self.assertEqual(accel_node["inputs"]["preset"], "Balanced")

        # Stage 1 guider and scheduler use MiniMaxH3Accelerator; Stage 2 guider uses refinement guard.
        guiders = _nodes_by_type(graph, "BasicGuider")
        self.assertEqual(len(guiders), 2)
        guider_model_types = {
            graph[node["inputs"]["model"][0]]["class_type"] for _, node in guiders
        }
        self.assertEqual(
            guider_model_types,
            {catalog.H3_ACCELERATOR_NODE, catalog.H3_REFINEMENT_COMPILER_GUARD_NODE},
        )
        schedulers = _nodes_by_type(graph, "BasicScheduler")
        self.assertEqual(schedulers[0][1]["inputs"]["model"], [accel_id, 0])

    def test_option_a_latent_upscale_3_refine_steps_accelerates_stage1_and_stage2(self):
        graph = self._build_fl2va(
            width=1280,
            height=768,
            latent_upscale_model_name="upscaler.safetensors",
            latent_upscale_refine_steps=3,
            accelerator_preset="Reference Cache Only",
        )
        accels = _nodes_by_type(graph, catalog.H3_ACCELERATOR_NODE)
        self.assertEqual(len(accels), 2)
        for _, node in accels:
            self.assertEqual(node["inputs"]["preset"], "Reference Cache Only")

        # Both Stage 1 and Stage 2 guiders receive MiniMaxH3Accelerator outputs,
        # and Stage 2's Accelerator sits after H3RefinementCompilerGuard.
        guiders = _nodes_by_type(graph, "BasicGuider")
        self.assertEqual(len(guiders), 2)
        for _, guider in guiders:
            model_id = guider["inputs"]["model"][0]
            self.assertEqual(graph[model_id]["class_type"], catalog.H3_ACCELERATOR_NODE)
        upstream_types = {
            graph[node["inputs"]["model"][0]]["class_type"] for _, node in accels
        }
        self.assertIn(catalog.H3_REFINEMENT_COMPILER_GUARD_NODE, upstream_types)

    def test_long_video_context_windows_places_accelerator_after_context_windows(self):
        graph = self._build_fl2va(
            duration=20,
            width=1280,
            height=768,
            latent_upscale_model_name="upscaler.safetensors",
            latent_upscale_refine_steps=2,
        )
        cw_nodes = _nodes_by_type(graph, catalog.H3_CONTEXT_WINDOWS_NODE)
        self.assertEqual(len(cw_nodes), 2)
        accels = _nodes_by_type(graph, catalog.H3_ACCELERATOR_NODE)
        self.assertEqual(len(accels), 1)
        accel_id, accel_node = accels[0]
        self.assertEqual(
            graph[accel_node["inputs"]["model"][0]]["class_type"],
            catalog.H3_CONTEXT_WINDOWS_NODE,
        )
        schedulers = _nodes_by_type(graph, "BasicScheduler")
        self.assertEqual(schedulers[0][1]["inputs"]["model"], [accel_id, 0])

    def test_missing_accelerator_node_or_codecopsd_raises(self):
        with self.assertRaises(H3Error):
            self._build_fl2va(
                available_nodes=AVAILABLE_NODES - {catalog.H3_ACCELERATOR_NODE}
            )
        ref_defaults = {
            k: v
            for k, v in H3_DEFAULTS.items()
            if k not in {
                "first_image",
                "last_image",
                "voice_reference_audios",
                "semantic_bridge",
                "semantic_bridge_alpha",
            }
        }
        with self.assertRaises(H3Error):
            h3_workflows.build_ref2va_graph(
                **{
                    **ref_defaults,
                    "steps": 8,
                    "cache_mode": "Accelerator",
                    "codecopsd": True,
                },
                reference_images=["a.png"],
                reference_videos=[],
                reference_audios=[],
                ref_image_size="match",
            )

    def test_required_nodes_and_status_and_contracts(self):
        required = h3_workflows.required_nodes_for(
            "Text to video", use_sol=False, cache_mode="Accelerator", use_sla=True,
        )
        self.assertIn(catalog.H3_ACCELERATOR_NODE, required)
        self.assertEqual(
            status.node_stage(catalog.H3_ACCELERATOR_NODE, set()),
            "Configuring generation model",
        )

        # Backwards-compatible positional contract without trailing accelerator_preset.
        legacy_positional = [None] * contracts.GENERATION_FIELDS.index("accelerator_preset")
        parsed = contracts.GenerationArguments.from_positional(legacy_positional)
        self.assertEqual(
            parsed.values["accelerator_preset"],
            catalog.DEFAULT_H3_ACCELERATOR_PRESET,
        )

    def test_provisioning_pins_and_system_status_parsing(self):
        self.assertEqual(
            h3_sources.H3_ACCELERATOR_REPO,
            "https://github.com/skolastick/ComfyUI-MiniMaxH3-Accelerator.git",
        )
        self.assertEqual(len(h3_sources.H3_ACCELERATOR_REF), 40)
        root = Path(__file__).resolve().parents[1]
        self.assertIn("H3_ACCELERATOR_REPO", (root / "setup_h3.py").read_text(encoding="utf-8"))
        self.assertIn("H3_ACCELERATOR_REPO", (root / "modal_h3.py").read_text(encoding="utf-8"))

        parsed = parse_backend_status(
            "Connected · NVIDIA B200 · 100.0/180.0 GiB VRAM free · "
            "sparse: sla · dense: comfy-kitchen · memory: dynamic · "
            "FirstBlockCache: available · EasyCache: available  \n"
            "**H3 Accelerator**: available  \n"
            "**Spectrum accelerator**: available",
            cpu_only=False,
        )
        caps = {row["label"]: row["value"] for row in parsed["capabilities"]}
        self.assertEqual(caps["H3 Accelerator"], "Available")
        self.assertEqual(caps["Spectrum accelerator"], "Available")

    def test_sol_fused_modulation_attention_patch_is_wired_and_works(self):
        import tempfile
        import h3_node_patches

        root = Path(__file__).resolve().parents[1]
        self.assertIn(
            "patch_sol_fused_modulation_node",
            (root / "setup_h3.py").read_text(encoding="utf-8"),
        )
        self.assertIn(
            "patch_sol_fused_modulation_node",
            (root / "modal_h3.py").read_text(encoding="utf-8"),
        )

        fixture = (
            "class _FusionUnsupported(Exception):\n    pass\n\n"
            "def _make_fused_h3_block_forward(block, fallback_forward, index_cache, fusion_log, fused_modulate, fused_gate_add):\n"
            + h3_node_patches._SOL_FUSED_SIGNATURE_ORIGINAL
            + "\n        try:\n"
            "            if x is None:\n"
            "                raise _FusionUnsupported('none')\n"
            "            row_index = None\n"
            "            gate_msa = None\n"
            "            h = x\n"
            + h3_node_patches._SOL_FUSED_BODY_ORIGINAL
            + "\n        return x\n"
            "    return forward\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "minimax.py"
            target.write_text(fixture, encoding="utf-8")
            self.assertTrue(h3_node_patches.patch_sol_fused_modulation_node(Path(directory)))
            self.assertFalse(h3_node_patches.patch_sol_fused_modulation_node(Path(directory)))
            ns = {}
            exec(target.read_text(encoding="utf-8"), ns)

            calls = []

            class DummyBlock:
                def attn(self, h, rope_freqs=None, transformer_options={}):
                    calls.append(("default_attn", h))
                    return h

            class DummyLog:
                def miss(self, _reason):
                    pass

            def fallback(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
                calls.append(("fallback", attention))
                return "fallback_result"

            fwd = ns["_make_fused_h3_block_forward"](
                DummyBlock(),
                fallback,
                None,
                DummyLog(),
                lambda h, *_: h,
                lambda x, _g, out, _idx: out,
            )
            def custom_attn(h, rope_freqs=None, transformer_options={}):
                calls.append(("custom_attn", h))
                return "custom_out"
            self.assertEqual(fwd("live", None, None, None, attention=None), "live")
            self.assertEqual(fwd("live", None, None, None, attention=custom_attn), "custom_out")
            self.assertEqual(fwd(None, None, None, None, attention=custom_attn), "fallback_result")
            self.assertEqual(
                calls,
                [
                    ("default_attn", "live"),
                    ("custom_attn", "live"),
                    ("fallback", custom_attn),
                ],
            )


if __name__ == "__main__":
    unittest.main()
