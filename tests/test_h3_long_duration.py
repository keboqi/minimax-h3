"""Long-duration (>15 s) H3 sequential context-window policy, graph, prep, and UI contracts."""

import unittest

from h3_app.catalog import (
    H3_COMBINE_AV_LATENT_NODE,
    H3_CONTINUATION_PREFIX_NODE,
    H3_CONTEXT_WINDOW_CARRY_FRAMES,
    H3_CONTEXT_WINDOW_COMPACT_FRAMES,
    H3_CONTEXT_WINDOW_FUSE_METHOD,
    H3_CONTEXT_WINDOW_LONG_FRAMES,
    H3_CONTEXT_WINDOW_OVERLAP_FRAMES,
    H3_CONTEXT_WINDOWS_NODE,
    H3_MAX_DURATION_SECONDS,
    H3_MIN_DURATION_SECONDS,
    H3_SINGLE_WINDOW_MAX_SECONDS,
    PIKA_FLEX,
)
from h3_app.errors import H3Error
from h3_app.generation.preparation import _check_context_windows_schema
from h3_app.policy import (
    frame_length,
    h3_context_window_count,
    h3_context_window_length,
    h3_context_window_plan,
    h3_context_window_sequential_steps,
    h3_uses_context_windows,
)
from h3_app.settings import (
    FinishingSettings,
    GenerationRequest,
    OutputSettings,
    ResolutionContext,
    SamplingSettings,
    resolve_settings,
)
from h3_app.storyboard import model as sb
from h3_app.workflows import h3
from h3_ui.settings_presentation import render_settings
from tests.workflow_cases import H3_DEFAULTS


def nodes(graph, kind):
    return [(node_id, node["inputs"]) for node_id, node in graph.items() if node["class_type"] == kind]


def ref2va_defaults(**overrides):
    base = {
        key: value
        for key, value in H3_DEFAULTS.items()
        if key not in {
            "first_image",
            "last_image",
            "semantic_bridge",
            "semantic_bridge_alpha",
            "voice_reference_audios",
        }
    }
    base.update(
        reference_images=[],
        reference_videos=[],
        reference_audios=[],
        ref_image_size="match",
    )
    base.update(overrides)
    return base


class LongDurationPolicyTests(unittest.TestCase):
    def test_threshold_only_activates_above_15_seconds_for_non_image(self):
        self.assertFalse(h3_uses_context_windows("Video", 2))
        self.assertFalse(h3_uses_context_windows("Video", 15))
        self.assertFalse(h3_uses_context_windows("Video", 15.0))
        self.assertTrue(h3_uses_context_windows("Video", 15.5))
        self.assertTrue(h3_uses_context_windows("Video", 30))
        self.assertTrue(h3_uses_context_windows("Video", 60))
        self.assertTrue(h3_uses_context_windows("Audio", 30))
        self.assertFalse(h3_uses_context_windows("Image", 60))

    def test_window_length_scales_by_canvas_pixel_budget_on_17n_plus_5_grid(self):
        for width, height, expected in (
            (832, 480, H3_CONTEXT_WINDOW_LONG_FRAMES),
            (1280, 736, H3_CONTEXT_WINDOW_LONG_FRAMES),
            (1344, 768, H3_CONTEXT_WINDOW_LONG_FRAMES),
            (1920, 1088, H3_CONTEXT_WINDOW_COMPACT_FRAMES),
            (2560, 1440, H3_CONTEXT_WINDOW_COMPACT_FRAMES),
        ):
            length = h3_context_window_length(width, height)
            self.assertEqual(length, expected)
            self.assertEqual((length - 5) % 17, 0)

    def test_sequential_steps_leave_joint_finish_across_schedules(self):
        expected = {
            1: 0,
            2: 1,
            4: 3,
            5: 3,
            6: 4,
            8: 6,
            10: 7,
            20: 13,
            30: 20,
        }
        for steps, seq in expected.items():
            self.assertEqual(h3_context_window_sequential_steps(steps), seq, f"steps={steps}")

    def test_window_count_matches_comfy_static_standard(self):
        # 30s -> 719 frames -> 212 latents; 243f -> 72 latents, 39f -> 12 latents, stride 60 -> 4 windows
        self.assertEqual(h3_context_window_count(frame_length(30), 243, 39), 4)
        self.assertEqual(h3_context_window_count(frame_length(60), 243, 39), 7)
        self.assertEqual(h3_context_window_count(243, 243, 39), 1)

    def test_plan_splits_stage1_and_stage2_for_latent_upscale_and_pika(self):
        self.assertIsNone(h3_context_window_plan("Video", 1280, 736, 15, 8))
        plan = h3_context_window_plan(
            "Video", 1920, 1088, 30, 8, latent_upscale=True, turbo_variant=PIKA_FLEX,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        # Stage 1 runs at half res (960x544 <= 1.1M px -> 243f), Stage 2 at 1920x1088 -> 124f.
        self.assertEqual(plan["context_length"], H3_CONTEXT_WINDOW_LONG_FRAMES)
        self.assertEqual(plan["stage2_context_length"], H3_CONTEXT_WINDOW_COMPACT_FRAMES)
        # Pika Flex is always 6 steps -> 4 sequential + 2 joint.
        self.assertEqual((plan["sequential_steps"], plan["joint_steps"]), (4, 2))
        self.assertEqual(plan["context_overlap"], H3_CONTEXT_WINDOW_OVERLAP_FRAMES)
        self.assertEqual(plan["carry_frames"], H3_CONTEXT_WINDOW_CARRY_FRAMES)
        self.assertEqual(plan["fuse_method"], H3_CONTEXT_WINDOW_FUSE_METHOD)
        self.assertGreater(plan["stage1_windows"], 1)
        self.assertGreater(plan["stage2_windows"], plan["stage1_windows"])


class LongDurationSettingsTests(unittest.TestCase):
    def _request(self, *, duration: float, cache_mode: str = "Spectrum", latent_upscale: bool = False):
        return GenerationRequest(
            mode="Text to video",
            preset="Balanced",
            model_profile="Quality",
            generation_mode="Turbo",
            cache_mode=cache_mode,
            sampling=SamplingSettings(steps=8),
            output=OutputSettings(width=1280, height=736, duration=duration),
            finishing=FinishingSettings(latent_upscale=latent_upscale),
        )

    def test_settings_accept_up_to_60s_and_disable_step_caches_above_15s(self):
        ok_short = resolve_settings(self._request(duration=15, cache_mode="Spectrum"), ResolutionContext())
        self.assertEqual(ok_short.issues, ())
        self.assertEqual(ok_short.effective.cache_mode, "Spectrum")

        ok_long = resolve_settings(self._request(duration=30, cache_mode="Spectrum"), ResolutionContext())
        self.assertEqual(ok_long.issues, ())
        self.assertEqual(ok_long.effective.output.duration, 30)
        self.assertEqual(ok_long.effective.cache_mode, "Off")
        self.assertTrue(any(a.field == "cache_mode" and "context windows" in a.reason for a in ok_long.adjustments))

        ok_max = resolve_settings(self._request(duration=H3_MAX_DURATION_SECONDS), ResolutionContext())
        self.assertEqual(ok_max.issues, ())

        too_long = resolve_settings(self._request(duration=H3_MAX_DURATION_SECONDS + 1), ResolutionContext())
        self.assertTrue(
            any(f"{H3_MIN_DURATION_SECONDS} and {H3_MAX_DURATION_SECONDS}" in issue for issue in too_long.issues)
        )

    def test_next_run_presentation_lists_context_windows_only_over_15s(self):
        short_html = render_settings(resolve_settings(self._request(duration=15), ResolutionContext()))
        self.assertNotIn("Context windows", short_html)

        long_html = render_settings(resolve_settings(self._request(duration=30), ResolutionContext()))
        self.assertIn("Context windows", long_html)
        self.assertIn("sequential + 2 joint steps", long_html)


class LongDurationWorkflowGraphTests(unittest.TestCase):
    def test_short_clips_emit_no_context_window_nodes(self):
        graph = h3.build_fl2va_graph(**{**H3_DEFAULTS, "duration": H3_SINGLE_WINDOW_MAX_SECONDS})
        self.assertEqual(nodes(graph, H3_CONTEXT_WINDOWS_NODE), [])

    def test_single_stage_long_fl2va_wires_sequential_context_windows_and_disables_cache(self):
        graph = h3.build_fl2va_graph(**{
            **H3_DEFAULTS,
            "width": 1280,
            "height": 736,
            "duration": 30,
            "steps": 8,
            "cache_mode": "Spectrum",
        })
        self.assertEqual(nodes(graph, "SpectrumApplyMiniMaxH3"), [])
        (cw_id, cw), = nodes(graph, H3_CONTEXT_WINDOWS_NODE)
        self.assertEqual(cw["context_length"], H3_CONTEXT_WINDOW_LONG_FRAMES)
        self.assertEqual(cw["context_overlap"], H3_CONTEXT_WINDOW_OVERLAP_FRAMES)
        self.assertEqual(cw["fuse_method"], H3_CONTEXT_WINDOW_FUSE_METHOD)
        self.assertFalse(cw["freenoise"])
        self.assertFalse(cw["split_conds_to_windows"])
        self.assertEqual(cw["sequential_steps"], 6)
        self.assertEqual(cw["carry_frames"], H3_CONTEXT_WINDOW_CARRY_FRAMES)
        (_, guider), = nodes(graph, "BasicGuider")
        self.assertEqual(guider["model"], [cw_id, 0])

    def test_latent_upscale_long_video_uses_sequential_stage1_and_joint_only_stage2(self):
        graph = h3.build_ref2va_graph(**ref2va_defaults(
            width=1920,
            height=1088,
            duration=30,
            steps=8,
            latent_upscale_model_name="upscale.pth",
        ))
        cws = dict(nodes(graph, H3_CONTEXT_WINDOWS_NODE))
        self.assertEqual(len(cws), 2)
        stage1_cw = next(inputs for inputs in cws.values() if inputs["sequential_steps"] > 0)
        stage2_cw = next(inputs for inputs in cws.values() if inputs["sequential_steps"] == 0)
        self.assertEqual(stage1_cw["context_length"], H3_CONTEXT_WINDOW_LONG_FRAMES)
        self.assertEqual(stage1_cw["sequential_steps"], 6)
        self.assertEqual(stage2_cw["context_length"], H3_CONTEXT_WINDOW_COMPACT_FRAMES)
        self.assertEqual(stage2_cw["sequential_steps"], 0)
        self.assertFalse(stage1_cw["freenoise"])
        self.assertFalse(stage2_cw["freenoise"])
        guiders = [inputs for _, inputs in nodes(graph, "BasicGuider")]
        self.assertEqual({g["model"][0] for g in guiders}, set(cws))

    def test_storyboard_flow_long_scene_combines_continuation_prefix_and_context_windows(self):
        graph = h3.build_ref2va_graph(**ref2va_defaults(
            width=1920,
            height=1088,
            duration=25,
            steps=8,
            latent_upscale_model_name="upscale.pth",
            output_prefix="h3/.storyboard/sb/scene_take",
            latent_output_prefix="h3/.storyboard/sb/scene_take",
            continuation_frames=39,
            continuation_source="h3/.storyboard/sb/prev.safetensors",
            continuation_stage_source="h3/.storyboard/sb/prev_stage1.safetensors",
        ))
        prefixes = dict(nodes(graph, H3_CONTINUATION_PREFIX_NODE))
        self.assertEqual(len(prefixes), 2)
        cws = dict(nodes(graph, H3_CONTEXT_WINDOWS_NODE))
        self.assertEqual(len(cws), 2)
        samplers = [inputs for _, inputs in nodes(graph, "SamplerCustomAdvanced")]
        self.assertEqual(len(samplers), 2)
        self.assertTrue(all(s["latent_image"][0] in prefixes for s in samplers))
        self.assertTrue(
            any(graph[p["latent"][0]]["class_type"] == H3_COMBINE_AV_LATENT_NODE for p in prefixes.values())
        )

    def test_required_nodes_and_schema_guard(self):
        self.assertNotIn(
            H3_CONTEXT_WINDOWS_NODE,
            h3.required_nodes_for("Text to video", False, "Off", use_context_windows=False),
        )
        self.assertIn(
            H3_CONTEXT_WINDOWS_NODE,
            h3.required_nodes_for("Text to video", False, "Off", use_context_windows=True),
        )
        # Current PR #18248 layout (optional sequential_steps + carry_frames) passes.
        _check_context_windows_schema({
            H3_CONTEXT_WINDOWS_NODE: {
                "input": {
                    "required": {"model": ["MODEL"], "context_length": ["INT"]},
                    "optional": {"sequential_steps": ["INT"], "carry_frames": ["INT"]},
                }
            }
        })
        # Pre-PR #17993 layout fails cleanly.
        with self.assertRaisesRegex(H3Error, "Comfy-Org/ComfyUI#17993"):
            _check_context_windows_schema({
                H3_CONTEXT_WINDOWS_NODE: {
                    "input": {
                        "required": {"model": ["MODEL"], "context_length": ["INT"]},
                    }
                }
            })

    def test_storyboard_scene_seconds_allows_up_to_60(self):
        self.assertEqual(sb.SCENE_SECONDS[0], 5)
        self.assertEqual(sb.SCENE_SECONDS[-1], H3_MAX_DURATION_SECONDS)
        scene = sb.new_scene(prompt="Long unbroken tracking shot.", seconds=35)
        sb.validate_scene(scene)
        with self.assertRaisesRegex(ValueError, "5 to 60 whole seconds"):
            sb.validate_scene({**scene, "seconds": 61})

    def test_h3_page_boot_and_settings_accept_long_duration(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.h3.handlers import H3Handlers, H3Services
        from h3_ui.h3.page import H3PageServices, install_h3_page

        with TemporaryDirectory() as directory:
            root = Path(directory)
            previous_store = JOBS.store
            JOBS.store = WorkspaceStore(root / "state")
            try:
                runtime = SimpleNamespace(memory_profile="unknown", output_dir=root / "out", outputs_dir=root / "out")
                handlers = H3Handlers(H3Services(runtime_config=lambda: runtime, generate=lambda **_: iter(()), download_url=None))
                app = FastAPI()
                install_owner_cookie(app, JOBS.store)
                install_h3_page(app, H3PageServices(
                    root=lambda: root / "pages",
                    resolve=handlers.resolve_request_settings,
                    describe=handlers.describe_settings,
                    enhance=lambda *a, **k: ("", ""),
                ))
                client = TestClient(app)
                boot = client.get("/h3/api/boot").json()
                self.assertEqual(boot["limits"]["duration"], [H3_MIN_DURATION_SECONDS, H3_MAX_DURATION_SECONDS])
                self.assertEqual(boot["limits"]["single_window_max"], H3_SINGLE_WINDOW_MAX_SECONDS)

                resp = client.post("/h3/api/settings", json={"action": "duration", "changes": {"duration": 30}})
                self.assertEqual(resp.status_code, 200, resp.text)
                state = resp.json()["state"]
                self.assertEqual(state["values"]["duration"], 30)
                self.assertEqual(state["issues"], [])
                self.assertIn("Context windows", state["summary"])
            finally:
                JOBS.store = previous_store


class RemakeLongWindowTests(unittest.TestCase):
    def _remake_graph(self, *, frames: int, latent_upscale_model_name=None, held_frames=None, cache_mode="Off"):
        settings = {
            key: value
            for key, value in H3_DEFAULTS.items()
            if key not in {
                "prompt", "first_image", "last_image", "semantic_bridge", "semantic_bridge_alpha",
                "voice_reference_audios", "latent_upscale_model_name", "cache_mode", "width", "height", "duration",
            }
        }
        return h3.build_remake_graph(
            prompt="subject_definitions:\nA\nsummary:\nB\nretention_analysis:\nC\ndetailed_description:\nD\noverall_soundscape:\nE\nnon_diegetic_music:\nF",
            source_video="source.mp4",
            pictures=["edit.png"],
            pins=(0,),
            frames=frames,
            held_frames=held_frames,
            lora_name="remake_swap.safetensors",
            sigmas="1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0",
            keyframe_until=0.9,
            width=1920 if latent_upscale_model_name else 832,
            height=1088 if latent_upscale_model_name else 480,
            duration=frames / 24.0,
            latent_upscale_model_name=latent_upscale_model_name,
            cache_mode=cache_mode,
            **settings,
        )

    def test_remake_context_window_plan_activates_only_above_345_frames(self):
        from h3_app.remake import (
            MAX_FRAMES, REMAKE_CONTEXT_WINDOW_FRAMES, REMAKE_CONTEXT_WINDOW_STAGE2_FRAMES,
            SINGLE_WINDOW_MAX_FRAMES, frames_for_seconds, remake_context_window_plan,
        )
        from h3_app.remake.windows import LONG_WINDOW_CHOICES, WINDOW_CHOICES, plan_windows

        self.assertIsNone(remake_context_window_plan(SINGLE_WINDOW_MAX_FRAMES))
        self.assertEqual(frames_for_seconds(60), MAX_FRAMES)
        self.assertLessEqual(MAX_FRAMES / 24.0, H3_MAX_DURATION_SECONDS)
        for length in LONG_WINDOW_CHOICES:
            self.assertIn(length, WINDOW_CHOICES)
            self.assertEqual((length - 5) % 17, 0)

        plan = remake_context_window_plan(719, latent_upscale=True)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan["context_length"], REMAKE_CONTEXT_WINDOW_FRAMES)
        self.assertEqual(plan["stage2_context_length"], REMAKE_CONTEXT_WINDOW_STAGE2_FRAMES)
        self.assertEqual((plan["sequential_steps"], plan["joint_steps"]), (4, 2))
        self.assertGreater(plan["stage1_windows"], 1)
        self.assertGreater(plan["stage2_windows"], plan["stage1_windows"])

        # A 30 s unbroken shot with max_frames=719 stays a single Remake window; longer selections still split on cuts.
        single = plan_windows(719, [], max_frames=719)
        self.assertEqual(len(single), 1)
        split = plan_windows(900, [500], max_frames=719)
        self.assertEqual(len(split), 2)
        self.assertFalse(split[1]["continues"])

    def test_remake_short_window_has_no_context_windows_or_timestamp_override(self):
        graph = self._remake_graph(frames=226)
        self.assertEqual(nodes(graph, H3_CONTEXT_WINDOWS_NODE), [])
        (_, cond), = nodes(graph, "RemakeConditioning")
        self.assertNotIn("timestamp_frames", cond)

    def test_remake_long_window_wires_sequential_context_windows_and_timestamp_frames(self):
        from h3_app.remake import REMAKE_CONTEXT_WINDOW_FRAMES, REMAKE_CONTEXT_WINDOW_STAGE2_FRAMES

        single = self._remake_graph(frames=719, cache_mode="Spectrum")
        self.assertEqual(nodes(single, "SpectrumApplyMiniMaxH3"), [])
        (_, cond), = nodes(single, "RemakeConditioning")
        self.assertEqual(cond["frames"], 719)
        self.assertEqual(cond["timestamp_frames"], REMAKE_CONTEXT_WINDOW_FRAMES)
        (cw_id, cw), = nodes(single, H3_CONTEXT_WINDOWS_NODE)
        self.assertEqual(cw["context_length"], REMAKE_CONTEXT_WINDOW_FRAMES)
        self.assertEqual(cw["sequential_steps"], 4)
        self.assertEqual(cw["carry_frames"], H3_CONTEXT_WINDOW_CARRY_FRAMES)
        self.assertFalse(cw["freenoise"])
        (_, guider), = nodes(single, "BasicGuider")
        self.assertEqual(guider["model"], [cw_id, 0])

        upscaled = self._remake_graph(frames=719, latent_upscale_model_name="upscale.pth", held_frames="prev.mp4")
        cws = dict(nodes(upscaled, H3_CONTEXT_WINDOWS_NODE))
        self.assertEqual(len(cws), 2)
        stage1 = next(inputs for inputs in cws.values() if inputs["sequential_steps"] > 0)
        stage2 = next(inputs for inputs in cws.values() if inputs["sequential_steps"] == 0)
        self.assertEqual(stage1["context_length"], REMAKE_CONTEXT_WINDOW_FRAMES)
        self.assertEqual(stage1["sequential_steps"], 4)
        self.assertEqual(stage2["context_length"], REMAKE_CONTEXT_WINDOW_STAGE2_FRAMES)
        self.assertEqual(stage2["sequential_steps"], 0)
        (cond_id, cond), = nodes(upscaled, "RemakeConditioning")
        self.assertEqual(cond["refinement_timestamp_frames"], stage2["context_length"])
        for _, guider in nodes(upscaled, "BasicGuider"):
            sequential = cws[guider["model"][0]]["sequential_steps"]
            self.assertEqual(guider["conditioning"], [cond_id, 0 if sequential else 2])
        self.assertEqual(len(nodes(upscaled, "RemakeHoldFrames")), 2)

    def test_remake_ui_text_and_next_run_report_long_windows(self):
        from h3_ui.engines.remake import next_run_details, selection_text

        self.assertIn("sequential context windows", selection_text(0, 30, max_window=719))
        self.assertNotIn("sequential context windows", selection_text(0, 10, max_window=226))
        details = next_run_details(
            {"model_profile": "Original"}, "Swap", None, 0, 30, 480, 1, True, max_window=719,
        )
        self.assertIn("sequential context windows", details["context"])
        self.assertTrue(any("4 sequential + 2 joint" in note for note in details["notes"]))


if __name__ == "__main__":
    unittest.main()
