"""Policy and ownership regressions; no Gradio, SDK, network or GPU required."""

import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from h3_app.settings import (
    FinishingSettings,
    GenerationRequest,
    OutputSettings,
    ResolutionContext,
    SamplingSettings,
    LIGHTX2V_FUSION_4STEP_FULL,
    LIGHTX2V_FUSION_8STEP_FULL,
    preset_settings,
    resolve_settings,
    transition_modes,
    valid_preference,
)
from h3_app.jobs import JobCoordinator, CURRENT_JOB, Job, scoped_graph
from h3_app.media import recent_output_candidates, history_output_candidates
from h3_app.provenance import write_snapshot, read_snapshot
from h3_app.contracts import GENERATION_FIELDS, GenerationArguments


class SettingsTests(unittest.TestCase):
    def test_regenerate_resolves_fixed_steps_before_validation(self):
        from h3_app.catalog import H3_REGENERATE_MODELS

        for method in H3_REGENERATE_MODELS:
            with self.subTest(method=method):
                request = GenerationRequest.from_values({
                    "steps": 4,
                    "latent_upscale": True,
                    "latent_upscale_method": method,
                    "latent_upscale_refine_steps": 6,
                })
                plan = resolve_settings(request)
                self.assertFalse(plan.issues)
                self.assertEqual(plan.effective.sampling.latent_upscale_refine_steps, 3)
                self.assertEqual(plan.requested.sampling.latent_upscale_refine_steps, 6)
                self.assertTrue({"latent_upscale_refine_steps", "latent_upscale_refine_lora"} <= plan.inactive)
                self.assertNotIn("latent_upscale_refine_steps", plan.differences())
                # Switching back restores validation of the user's retained value.
                standard = replace(request, finishing=replace(
                    request.finishing, latent_upscale_method="Full-frame refinement"))
                self.assertIn(
                    "Refinement steps must be positive and smaller than base sampling steps.",
                    resolve_settings(standard).issues,
                )
                disabled = replace(request, finishing=replace(request.finishing, latent_upscale=False))
                self.assertEqual(resolve_settings(disabled).effective.sampling.latent_upscale_refine_steps, 6)

    def test_balanced_default_and_preset_base_models(self):
        self.assertEqual(GenerationRequest().preset, "Balanced")
        self.assertEqual(GenerationRequest().model_profile, "Quality")
        self.assertTrue(GenerationRequest().semantic_bridge)
        for mode in ("Normal", "Turbo"):
            expected = replace(preset_settings("Fast", mode), turbo_variant=LIGHTX2V_FUSION_4STEP_FULL,
                               steps=4 if mode == "Turbo" else 15)
            self.assertEqual(preset_settings("Singularity", mode), expected)
            for preset, expected_profile in (
                ("Balanced", "Quality"),
                ("Quality", "Original"),
                ("Fast", "Speed"),
                ("Singularity", "Singularity"),
                ("10Eros", "10Eros v1.0"),
            ):
                for action in ("preset", "restore"):
                    _, values = transition_modes(None, {"preset": preset, "generation_mode": mode, "model_profile": "Speed", "prompt": "keep", "width": 864}, action)
                    self.assertEqual(values["model_profile"], expected_profile)
                    self.assertEqual(values["steps"], preset_settings(preset, mode).steps)
                    self.assertEqual(values["prompt"], "keep")
                    self.assertEqual(values["width"], 864)


    def test_video_vae_preset_defaults_and_decoder_switches(self):
        for mode in ("Normal", "Turbo"):
            for preset in ("Singularity", "Fast", "Balanced", "Quality"):
                values = {
                    **asdict(preset_settings(preset, mode)),
                    "preset": preset,
                    "generation_mode": mode,
                    "use_int8_vae": False,
                    "use_trt_vae": True,
                }
                _, applied = transition_modes(None, values, "preset")
                self.assertFalse(applied["use_int8_vae"])
                self.assertEqual(applied["use_crisp_vae"], preset == "Balanced")
                self.assertFalse(applied["use_lynnreal_vae"])
                self.assertEqual(applied["video_encoder"], "LightVAE Lite" if preset in {"Balanced", "Singularity", "Fast"} else "Original")
                self.assertEqual(applied["lightvae_decoder"], "none")
                self.assertEqual(applied["use_sol_vae"], preset in {"Singularity", "Fast"})
                self.assertFalse(applied["use_trt_vae"])

        values = {
            **asdict(preset_settings("Fast", "Turbo")),
            "preset": "Fast",
            "generation_mode": "Turbo",
            "use_int8_vae": True,
            "use_trt_vae": False,
        }
        memory, values = transition_modes(None, values, "edit")
        values["use_trt_vae"] = True
        memory, values = transition_modes(memory, values, "use_trt_vae")
        self.assertTrue(values["use_trt_vae"])
        self.assertFalse(values["use_int8_vae"])
        values["use_int8_vae"] = True
        memory, values = transition_modes(memory, values, "use_int8_vae")
        self.assertTrue(values["use_int8_vae"])
        self.assertFalse(values["use_trt_vae"])
        values["use_int8_vae"] = False
        memory, values = transition_modes(memory, values, "use_int8_vae")
        self.assertFalse(values["use_int8_vae"])
        memory, values = transition_modes(memory, values, "restore")
        self.assertFalse(values["use_int8_vae"])
        self.assertFalse(values["use_lynnreal_vae"])
        self.assertEqual(values["video_encoder"], "LightVAE Lite")
        self.assertEqual(values["lightvae_decoder"], "none")
        self.assertTrue(values["use_sol_vae"])
        self.assertFalse(values["use_trt_vae"])

    def test_presets_preserve_trained_counts(self):
        self.assertEqual(
            [
                preset_settings(n, "Turbo").steps
                for n in ("Singularity", "Fast", "Balanced", "Quality")
            ],
            [4, 4, 8, 8],
        )
        self.assertEqual(
            [
                preset_settings(n, "Normal").steps
                for n in ("Fast", "Balanced", "Quality")
            ],
            [15, 18, 20],
        )
        for name in ("Singularity", "Fast"):
            self.assertEqual(preset_settings(name, "Turbo").turbo_variant, LIGHTX2V_FUSION_4STEP_FULL)
            self.assertEqual(preset_settings(name, "Turbo").steps, 4)
        for name in ("Balanced", "Quality"):
            self.assertEqual(preset_settings(name, "Turbo").turbo_variant, LIGHTX2V_FUSION_8STEP_FULL)
            self.assertEqual(preset_settings(name, "Turbo").steps, 8)
        self.assertEqual(preset_settings("Quality", "Normal").text_encoder, "BF16")
        self.assertFalse(preset_settings("Quality", "Normal").stage_model_offload)

    def test_manual_and_required_changes_are_distinct(self):
        r = GenerationRequest(
            preset="Fast",
            cache_mode="Spectrum",
            sampling=replace(
                preset_settings("Fast", "Turbo"), steps=8, text_encoder="BF16"
            )
        )
        p = resolve_settings(r)
        self.assertEqual(set(p.differences()), {"steps", "text_encoder"})
        self.assertTrue(p.effective.sampling.stage_model_offload)
        self.assertEqual(p.effective.cache_mode, "Off")
        self.assertFalse(p.requested.sampling.stage_model_offload)
        self.assertEqual(p.requested.cache_mode, "Spectrum")
        self.assertEqual(
            {a.field for a in p.adjustments},
            {"dimensions", "cache_mode", "stage_model_offload"},
        )

    def test_inactive_overrides_are_not_modifications(self):
        r = GenerationRequest(
            sampling=replace(preset_settings("Balanced", "Turbo"), sol_tau=0.7, sol_exact_mode="exact_kv_and_rows")
        )
        self.assertEqual(resolve_settings(r).differences(), {})
        r = replace(r, sampling=replace(r.sampling, attention_mode="Sol-Attn"))
        self.assertIn("sol_tau", resolve_settings(r).differences())

    def test_format_preserves_requested_finishing(self):
        r = GenerationRequest(
            output=OutputSettings(result_format="Audio"),
            finishing=FinishingSettings(True, "Upscale"),
        )
        p = resolve_settings(r)
        self.assertFalse(p.effective.finishing.latent_upscale)
        self.assertEqual(p.effective.finishing.postprocess, "None")
        self.assertEqual(
            (p.effective.output.width, p.effective.output.height), (32, 32)
        )
        self.assertEqual(p.requested.finishing, r.finishing)

    def test_start_image_sets_the_image_size(self):
        r = GenerationRequest(
            mode="First / last frame",
            output=OutputSettings(
                result_format="Image", image_vae="500K", image_frames=12
            ),
        )
        p = resolve_settings(r, ResolutionContext((1024, 768)))
        self.assertEqual(
            (p.effective.output.width, p.effective.output.height), (1024, 768)
        )

    def test_mode_memory_and_reset_scope(self):
        v = {
            **asdict(preset_settings("Fast", "Turbo")),
            "preset": "Fast",
            "generation_mode": "Turbo",
            "cache_mode": "Off",
            "width": 1024,
        }
        mem, v = transition_modes(None, v, "edit")
        v["steps"] = 9
        mem, v = transition_modes(mem, v, "steps")
        v["generation_mode"] = "Normal"
        mem, v = transition_modes(mem, v, "generation_mode")
        self.assertEqual(v["steps"], 15)
        v["steps"] = 22
        mem, v = transition_modes(mem, v, "steps")
        v["generation_mode"] = "Turbo"
        mem, v = transition_modes(mem, v, "generation_mode")
        self.assertEqual(v["steps"], 9)
        mem, v = transition_modes(mem, v, "restore")
        self.assertEqual(v["steps"], 4)
        self.assertEqual(v["width"], 1024)
        self.assertEqual(v["cache_mode"], "Off")

    def test_invalid_saved_types(self):
        for value in ("false", 1, None):
            self.assertFalse(valid_preference(value, False))
        self.assertEqual(valid_preference(float("nan"), 4), 4)
        self.assertEqual(valid_preference(200, 4, minimum=4, maximum=30), 4)
        self.assertEqual(
            valid_preference("removed", "Fast", choices=["Fast", "Quality"]), "Fast"
        )

    def test_named_api_contract(self):
        values = list(range(len(GENERATION_FIELDS)))
        a = GenerationArguments.from_positional(values)
        self.assertEqual(len(a.references["image"]), 9)
        self.assertEqual(a.with_seed(42).values["seed"], 42)
        self.assertNotEqual(a.values["seed"], 42)
        with self.assertRaises(ValueError):
            GenerationArguments.from_positional([1, 2])


class JobTests(unittest.TestCase):
    def test_cancel_does_not_interrupt_other_session_or_tab(self):
        coordinator = JobCoordinator()
        get = Mock(
            return_value=Mock(
                json=lambda: {"queue_running": [[0, "other"]], "queue_pending": []}
            )
        )
        post = Mock()
        with coordinator.run("alice", "h3") as job:
            job.prompt_id = "mine"
            coordinator.cancel("bob", "h3", get, post)
            self.assertFalse(job.cancelled.is_set())
            coordinator.cancel("alice", "ltx", get, post)
            self.assertFalse(job.cancelled.is_set())
            coordinator.cancel("alice", "h3", get, post)
            self.assertTrue(job.cancelled.is_set())
        post.assert_not_called()
        self.assertEqual(coordinator.active, {})

    def test_only_owned_pending_job_is_removed(self):
        coordinator = JobCoordinator()
        get = Mock(
            return_value=Mock(
                json=lambda: {
                    "queue_running": [[0, "other"]],
                    "queue_pending": [[1, "mine"], [2, "theirs"]],
                }
            )
        )
        post = Mock()
        with coordinator.run("alice", "h3") as job:
            job.prompt_id = "mine"
            coordinator.cancel("alice", "h3", get, post)
        post.assert_called_once_with("/queue", json={"delete": ["mine"]})

    def test_submission_prefix_preserves_family_folder(self):
        graph = {"1": {"inputs": {"filename_prefix": "h3/image_staging/output"}}}
        scoped_graph(graph, "token")
        self.assertEqual(
            graph["1"]["inputs"]["filename_prefix"], "h3/image_staging/output_token"
        )

    def test_fallback_never_selects_another_job(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            ours = root / "h3_ours_001.mp4"
            ours.touch()
            (root / "h3_theirs_001.mp4").touch()
            self.assertEqual(recent_output_candidates(root, frozenset({".mp4"}), 0), [])
            token = CURRENT_JOB.set(Job("a", "h3", output_token="ours"))
            try:
                self.assertEqual(
                    recent_output_candidates(root, frozenset({".mp4"}), 0, output_token="ours"),
                    [ours.resolve()],
                )
            finally:
                CURRENT_JOB.reset(token)

    def test_history_paths_are_contained(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            history = {"outputs": {"1": {"filename": "outside.mp4", "subfolder": ".."}}}
            self.assertEqual(
                history_output_candidates(root, history, frozenset({".mp4"})), []
            )

    def test_result_snapshot_is_independent_of_next_request(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "clip.mp4"
            settings = {"seed": 42, "steps": 8}
            write_snapshot(path, {"settings": settings})
            settings["seed"] = 7
            self.assertEqual(read_snapshot(path)["settings"]["seed"], 42)
            self.assertIsNone(read_snapshot(Path(d) / "old.mp4"))

    def test_unknown_saved_config_and_preferences_fall_back_to_supported_defaults(self):
        import json
        from types import SimpleNamespace
        import h3_models
        from h3_app.catalog import DEFAULT_TURBO, MODEL_PROFILE_CHOICES, REFINEMENT_LORA_CHOICES, TURBO_SETTINGS
        from h3_app.errors import H3Error
        from h3_app.generation.preparation import _validate_sampling_steps
        from h3_app.model_service import load_model_config
        from h3_app.policy import normalize_turbo_variant
        from h3_ui.persistence import restore_preferences

        config = h3_models._build_config("manifest.json")
        config["default_profile"] = "unknown_removed_profile"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            models = load_model_config(runtime=SimpleNamespace(models_config=path))
        self.assertEqual(models.default_profile, "singularity")

        components = {
            "h3.model_profile": SimpleNamespace(value="Singularity", choices=MODEL_PROFILE_CHOICES),
            "h3.turbo_variant": SimpleNamespace(value=DEFAULT_TURBO, choices=list(TURBO_SETTINGS)),
            "h3.latent_upscale_refine_lora": SimpleNamespace(value="Same as generation", choices=REFINEMENT_LORA_CHOICES),
            "h3.steps": SimpleNamespace(value=4, minimum=4, maximum=30),
        }
        saved = {
            "values": {
                "h3.model_profile": "Unknown Profile",
                "h3.turbo_variant": "Unknown / 2-step",
                "h3.latent_upscale_refine_lora": "Unknown / 2-step",
                "h3.steps": 2,
            },
            "mode_memory": {"modes": {"Turbo": {"turbo_variant": "Unknown / 2-step", "steps": 2}}},
        }
        restored, memory = restore_preferences(saved, components)
        self.assertEqual(restored["h3.model_profile"], "Singularity")
        self.assertEqual(restored["h3.turbo_variant"], DEFAULT_TURBO)
        self.assertEqual(restored["h3.latent_upscale_refine_lora"], "Same as generation")
        self.assertEqual(restored["h3.steps"], 4)
        self.assertEqual(memory["modes"]["Turbo"]["turbo_variant"], DEFAULT_TURBO)
        self.assertEqual(memory["modes"]["Turbo"]["steps"], 4)
        self.assertEqual(normalize_turbo_variant("Unknown / 2-step"), DEFAULT_TURBO)
        with self.assertRaisesRegex(H3Error, "at least 4 steps"):
            _validate_sampling_steps("speed", True, "Unknown / 2-step", 2)
        for profile in h3_models.PROFILE_MODEL_KEYS:
            with self.subTest(profile=profile), self.assertRaisesRegex(H3Error, "at least 10 steps"):
                _validate_sampling_steps(profile, False, DEFAULT_TURBO, 8)


if __name__ == "__main__":
    unittest.main()
