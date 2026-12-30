"""Unit tests for Vision LLM SAM 3.1 region grounding and optional Gemini Decision mask verification."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from h3_app.soundstage import region_grounding
from h3_app.errors import H3Error
from h3_ui.soundstage import effect_regions


class RegionGroundingTests(unittest.TestCase):
    def test_local_sam_uses_soundstage_geometry_capability(self):
        import os
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"H3_SERVE_URL": "", "H3_SERVE_SAM31": "1"}):
            runtime = SimpleNamespace(comfy_dir=Path(tmp), script_dir=Path(tmp))
            spec = effect_regions.MODEL_SPECS[effect_regions.MODEL]
            checkpoint = Path(tmp) / "models" / spec.folder / spec.local_name
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            with patch("h3_gpu.supports_local_gpu", return_value=True) as supports:
                self.assertEqual(effect_regions._h3_serve_sam31_available(runtime), checkpoint)
                supports.assert_called_once_with("soundstage_geometry")

    def test_gemini_grounding_inlines_original_still_only_when_small(self):
        import base64
        from h3_app.prompt_writers import common

        with TemporaryDirectory() as tmp, patch.object(common.gemini, "Session") as session_cls:
            still = Path(tmp) / "scene.jpg"
            Image.new("RGB", (80, 48)).save(still)
            session = session_cls.return_value.__enter__.return_value
            session.generate.return_value = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
            opts = dict(
                prompt="detect", model=common.GEMINI_PROMPT_MODELS[0], temporary_api_key="fake",
                target="Sound Stage region grounding", system_path=Path(tmp), system_prompt_override="detect",
                media_values=[("scene", still)], context="", inline_still=True,
            )
            common.write_prompt(**opts)
            part = session.generate.call_args.args[1][-1]["inlineData"]
            self.assertEqual(part["mimeType"], "image/jpeg")
            self.assertEqual(base64.b64decode(part["data"]), still.read_bytes())
            session.file_part.assert_not_called()
            with still.open("ab") as f:
                f.truncate(4 * 1024 * 1024 + 1)
            common.write_prompt(**opts)
            session.file_part.assert_called_once_with(still)

    def test_parse_vlm_grounding_reply_handles_box2d_normalized_box_and_fallback_points(self):
        reply = json.dumps({
            "regions": [
                {
                    "label": "desk lantern",
                    "prompt": "brass desk lamp",
                    "role": "light_source",
                    "box_2d": [500, 600, 800, 900],
                    "include": [[0.72, 0.60], [0.78, 0.74]],
                    "exclude": [[0.75, 0.85]],
                },
                {
                    # Omitted include points -> derived automatically from normalized box.
                    "label": "arched window",
                    "prompt": "arched glass window",
                    "box": [0.1, 0.05, 0.4, 0.45],
                },
                {
                    # Invalid/empty entry -> skipped cleanly.
                    "label": "",
                    "prompt": "",
                },
            ]
        })
        proposals = region_grounding.parse_vlm_grounding_reply(reply)
        self.assertEqual(len(proposals), 2)

        first = proposals[0]
        self.assertEqual(first["label"], "desk lantern")
        self.assertEqual(first["prompt"], "brass desk lamp")
        self.assertEqual(first["role"], "light_source")
        self.assertEqual(first["box"], [0.6, 0.5, 0.9, 0.8])
        self.assertEqual(first["include"], [[0.72, 0.6], [0.78, 0.74]])
        self.assertEqual(first["exclude"], [[0.75, 0.85]])
        self.assertEqual(first["source"], "vlm")

        second = proposals[1]
        self.assertEqual(second["role"], "opening")
        self.assertEqual(second["box"], [0.1, 0.05, 0.4, 0.45])
        self.assertEqual(len(second["include"]), 2)

        # Qwen-style bbox_2d in raw pixel coordinates (> 1000) scales using image_size.
        qwen_reply = json.dumps({
            "regions": [{
                "label": "big window",
                "prompt": "window",
                "role": "opening",
                "bbox_2d": [640, 0, 1280, 360],
                "include": [[960, 180], [1120, 180]],
            }]
        })
        qwen_props = region_grounding.parse_vlm_grounding_reply(qwen_reply, image_size=(1280, 720))
        self.assertEqual(qwen_props[0]["box"], [0.5, 0.0, 1.0, 0.5])
        self.assertEqual(qwen_props[0]["include"], [[0.75, 0.25], [0.875, 0.25]])

    def test_ground_regions_vlm_invokes_writer_with_shot_image_and_context(self):
        with TemporaryDirectory() as tmp:
            still = Path(tmp) / "shot.png"
            Image.new("RGB", (64, 48), (40, 50, 70)).save(still)
            fake_reply = json.dumps({
                "regions": [
                    {
                        "label": "detective",
                        "prompt": "man in dark coat",
                        "role": "character",
                        "box_2d": [100, 150, 950, 450],
                        "include": [[0.30, 0.35], [0.30, 0.70]],
                    }
                ]
            })
            with patch.object(region_grounding, "write_prompt", autospec=True, return_value=(fake_reply, "Enhanced")) as mock_write:
                proposals = region_grounding.ground_regions_vlm(
                    still,
                    row={"prompt": "Detective stands in rain.", "beat": "Arrival", "subjects": ["chen"], "effects": ["rain"]},
                    subjects={"chen": {"kind": "characters", "anchor": "man in dark trenchcoat"}},
                )
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["label"], "detective")
            self.assertEqual(proposals[0]["prompt"], "man in dark coat")
            kwargs = mock_write.call_args.kwargs
            self.assertTrue(kwargs["json_output"])
            self.assertTrue(kwargs["inline_still"])
            self.assertEqual(kwargs["media_values"], [("<Shot Image>", still)])
            req = json.loads(kwargs["request_text"])
            self.assertEqual(req["shot_prompt"], "Detective stands in rain.")
            self.assertEqual(req["subjects"][0]["key"], "chen")
            self.assertEqual(req["planned_effects"], ["rain"])

    def test_repeated_people_share_detection_but_keep_independent_geometry(self):
        graph = effect_regions.Graph()
        proposals = region_grounding.parse_vlm_grounding_reply({"regions": [
            {"prompt": "person", "role": "character", "box": [0, 0, 0.4, 1], "merge": True},
            {"prompt": "person", "role": "character", "box": [0.6, 0, 1, 1]},
        ]})
        for proposal in proposals:
            self.assertFalse(proposal["merge"])
        plan = effect_regions._add_hybrid_proposal_nodes(graph, "source", "model", "prefix", proposals, 100, 100)
        self.assertEqual(plan[0][1], plan[1][1])
        self.assertNotEqual(plan[0][2], plan[1][2])
        detectors = [n["inputs"] for n in graph.nodes.values() if n["class_type"] == "SAM3_Detect"]
        self.assertEqual(len(detectors), 3)
        self.assertEqual([d["bboxes"]["x"] for d in detectors if "bboxes" in d], [0, 60])

    def test_window_union_obeys_merge_flag_and_exclusions(self):
        panes = []
        for x in (10, 50):
            pane = Image.new("L", (100, 100))
            ImageDraw.Draw(pane).rectangle((x, 20, x + 29, 79), fill=255)
            panes.append(pane)
        req = dict(prompt="window", role="opening", box=[0.1, 0.2, 0.8, 0.8],
                   include=[[0.2, 0.5]], merge=False)

        def select():
            return effect_regions._select_best_new_mask(panes, [], req, 100, 100)[0]

        self.assertEqual(select().getbbox(), (10, 20, 40, 80))
        req.update(merge=True, include=[[0.2, 0.5], [0.6, 0.5]])
        self.assertEqual(select().getbbox(), (10, 20, 80, 80))
        req.update(include=[[0.2, 0.5]], exclude=[[0.6, 0.5]])
        self.assertEqual(select().getbbox(), (10, 20, 40, 80))

    def test_segment_grounded_and_optional_decision_mask_verification(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            still = root / "shot.jpg"
            Image.new("RGB", (80, 48), (30, 40, 60)).save(still)

            submitted = []

            def submit(graph, client):
                submitted.append(graph)
                outputs = {}
                out_folder = root / "h3" / "soundstage_masks" / client
                out_folder.mkdir(parents=True, exist_ok=True)
                for node, spec in graph.items():
                    if spec["class_type"] != effect_regions.MASK_OUTPUT_NODE:
                        continue
                    sam = graph[spec["inputs"]["masks"][0]]
                    outputs[node] = {"images": []}
                    if "conditioning" in sam["inputs"]:
                        text = graph[sam["inputs"]["conditioning"][0]]["inputs"]["text"]
                        if text == "brass lamp":
                            p = out_folder / "lamp.png"
                            m = Image.new("L", (80, 48), 0)
                            ImageDraw.Draw(m).rectangle((54, 24, 72, 42), fill=255)
                            m.save(p)
                            outputs[node]["images"].append({"filename": p.name})
                        elif text == "bad prop":
                            p = out_folder / "bad.png"
                            m = Image.new("L", (80, 48), 0)
                            ImageDraw.Draw(m).rectangle((4, 4, 20, 20), fill=255)
                            m.save(p)
                            outputs[node]["images"].append({"filename": p.name})
                return {"outputs": outputs}

            services = SimpleNamespace(
                media=SimpleNamespace(stage_file=Mock(return_value="shot.jpg")),
                execution=SimpleNamespace(
                    submit_prompt=submit,
                    poll_comfy_progress=Mock(return_value=[]),
                    wait_for_history=lambda prompt: prompt,
                ),
            )
            runtime = SimpleNamespace(output_dir=root)
            proposals = [
                {
                    "id": "vlm_1",
                    "label": "desk lantern",
                    "prompt": "brass lamp",
                    "role": "light_source",
                    "box": [0.65, 0.48, 0.92, 0.90],
                    "include": [[0.78, 0.65], [0.80, 0.78]],
                    "exclude": [],
                    "merge": False,
                    "source": "vlm",
                },
                {
                    "id": "vlm_2",
                    "label": "bad prop",
                    "prompt": "bad prop",
                    "role": "object",
                    "box": [0.05, 0.05, 0.28, 0.45],
                    "include": [[0.14, 0.22], [0.18, 0.30]],
                    "exclude": [],
                    "merge": False,
                    "source": "vlm",
                },
            ]

            with patch(
                "h3_app.soundstage.geometry.segment_audit.audit_region_masks_decision",
                return_value={"region_1": {"score": 92}, "region_2": {"score": 18}},
            ) as mock_verify:
                regions = effect_regions.segment_grounded(
                    still,
                    proposals,
                    services,
                    runtime,
                    cache_labels=["person", "lamp"],
                    verify_masks=True,
                    api_key="fake-key",
                )

            self.assertEqual(len(submitted), 1)
            mock_verify.assert_called_once()
            # Preserve low-scoring masks for manual review.
            self.assertEqual(len(regions), 2)
            self.assertEqual(regions[1]["verify_score"], 0.18)
            self.assertTrue(regions[1]["flagged"])
            self.assertEqual(regions[0]["label"], "desk lantern")
            self.assertEqual(regions[0]["role"], "light_source")
            self.assertEqual(regions[0]["verify_score"], 0.92)
            self.assertEqual(effect_regions.read_regions(root, still.name, ["person", "lamp"]), regions)

            # Grounding reports distinguish flagged matches from rejected items.
            report = effect_regions.read_grounding_report(root, still.name)
            self.assertIsNotNone(report)
            self.assertEqual(report["proposed_count"], 2)
            self.assertEqual(report["matched_count"], 2)
            self.assertEqual(report["matched"], ["desk lantern", "bad prop"])
            self.assertEqual(report["flagged_verify"], ["bad prop"])
            self.assertEqual(report["rejected_verify"], [])
            self.assertEqual(report["missed"], [])

    def test_unified_prefetch_continues_past_first_window(self):
        from threading import Event
        next_started = Event()
        paths = [Path(f"shot_{i}.jpg") for i in range(7)]

        def ground(path, labels, *args, **kwargs):
            if path == paths[-1]:
                next_started.set()
            elif path == paths[0]:
                self.assertTrue(next_started.wait(3))
            return SimpleNamespace(path=path, proposals=[{}])

        with (
            patch.object(effect_regions, "_h3_serve_sam31_available", return_value=Path("sam")),
            patch.object(effect_regions, "_ground_still", side_effect=ground),
            patch.object(effect_regions, "_segment_batch", side_effect=lambda jobs, *a, **kw: [j.path for j in jobs]),
        ):
            results = list(effect_regions.segment_stills(
                [(p, ("lamp",), {}, {}) for p in paths], None, None,
                writer=["model", "", "Gemini"], api_key="", verify_masks=False, refine_roles=False,
            ))
        self.assertEqual(results, paths)

    def test_pipeline_overlaps_next_grounding_and_keeps_mask_outputs_per_shot(self):
        from threading import Event, get_ident

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"shot_{i}.jpg" for i in range(3)]
            for path in paths:
                Image.new("RGB", (80, 48)).save(path)
            main_thread = get_ident()
            third_started = Event()
            submitted = []

            def ground(path, **kwargs):
                self.assertNotEqual(get_ident(), main_thread)
                if path == paths[-1]:
                    third_started.set()
                return [{"label": path.stem, "prompt": "lamp", "role": "light_source", "source": "vlm"}]

            def submit(graph, client):
                self.assertEqual(get_ident(), main_thread)
                self.assertTrue(third_started.wait(3))
                submitted.append(graph)
                self.assertEqual(sum(n["class_type"] == "CheckpointLoaderSimple" for n in graph.values()), 1)
                folder = root / "h3" / "soundstage_masks" / client
                folder.mkdir(parents=True)
                outputs = {}
                for node, spec in graph.items():
                    if spec["class_type"] != effect_regions.MASK_OUTPUT_NODE:
                        continue
                    prefix = Path(spec["inputs"]["filename_prefix"])
                    self.assertEqual(root / prefix.parent, folder)
                    filename = prefix.name + ".png"
                    self.assertFalse((folder / filename).exists())
                    mask = Image.new("L", (80, 48))
                    x = 40 if filename.startswith("shot_1_") else 5
                    ImageDraw.Draw(mask).rectangle((x, 10, x + 16, 31), fill=255)
                    mask.save(folder / filename)
                    outputs[node] = {"images": [{"filename": filename}]}
                return {"outputs": outputs}

            services = SimpleNamespace(
                media=SimpleNamespace(stage_file=lambda path, *args, **kwargs: path),
                execution=SimpleNamespace(submit_prompt=submit, poll_comfy_progress=Mock(return_value=[]),
                                          wait_for_history=lambda prompt: prompt))
            with patch.object(region_grounding, "ground_regions_vlm", side_effect=ground):
                results = list(effect_regions.segment_stills(
                    [(path, ("lamp",), {}, {}) for path in paths], services, SimpleNamespace(output_dir=root),
                    writer=None, api_key="", verify_masks=False, refine_roles=False))
            self.assertEqual(len(submitted), 2)
            for path, regions in zip(paths, results):
                self.assertEqual(regions[0]["label"], path.stem)
                self.assertEqual(effect_regions.read_regions(root, path.name, ["lamp"]), regions)
            self.assertLess(results[0][0]["box"][0], results[1][0]["box"][0])

    def test_combined_graph_failure_retries_sam_without_repeating_grounding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "first.jpg", root / "second.jpg"]
            for path in paths:
                Image.new("RGB", (40, 24)).save(path)
            submit = Mock(side_effect=[H3Error("batch too large"), {"outputs": {}}, H3Error("bad still")])
            services = SimpleNamespace(
                media=SimpleNamespace(stage_file=lambda path, *args, **kwargs: path),
                execution=SimpleNamespace(submit_prompt=submit, poll_comfy_progress=Mock(return_value=[]),
                                          wait_for_history=lambda prompt: prompt))
            with patch.object(region_grounding, "ground_regions_vlm",
                              return_value=[{"label": "lamp", "prompt": "lamp"}]) as ground:
                first, second = effect_regions.segment_stills(
                    [(path, ("lamp",), {}, {}) for path in paths], services, SimpleNamespace(output_dir=root),
                    writer=None, api_key="", verify_masks=False, refine_roles=False)
            self.assertEqual(ground.call_count, 2)
            self.assertEqual(submit.call_count, 3)
            self.assertEqual(first, [])
            self.assertIsInstance(second, H3Error)
            self.assertEqual(str(second), "bad still")

    def test_segment_vlm_falls_back_to_concepts_when_grounding_unavailable(self):
        with TemporaryDirectory() as tmp:
            still = Path(tmp) / "shot.jpg"
            Image.new("RGB", (32, 32)).save(still)
            with (
                patch.object(region_grounding, "ground_regions_vlm", side_effect=H3Error("no key")),
                patch.object(effect_regions, "segment", return_value=[{"id": "region_1", "label": "person"}]) as mock_seg,
            ):
                res = effect_regions.segment_vlm(
                    still,
                    labels=["person"],
                    services=Mock(),
                    runtime=Mock(),
                    fallback_to_concepts=True,
                )
            self.assertEqual(res, [{"id": "region_1", "label": "person"}])
            mock_seg.assert_called_once()

    def test_ground_regions_vlm_retries_429_with_wait_and_status_messaging(self):
        with TemporaryDirectory() as tmp:
            still = Path(tmp) / "shot.png"
            Image.new("RGB", (64, 48), (40, 50, 70)).save(still)
            ok_reply = json.dumps({
                "regions": [
                    {
                        "label": "lamp",
                        "prompt": "lamp",
                        "role": "light_source",
                        "box_2d": [200, 200, 500, 500],
                        "include": [[0.35, 0.35], [0.38, 0.40]],
                    }
                ]
            })
            responses = [
                ("", "Prompt enhancement failed: HTTP 429 RESOURCE_EXHAUSTED, please retry in 12.5s"),
                (ok_reply, "Enhanced"),
            ]
            statuses = []
            waits = []
            with (
                patch.object(region_grounding, "write_prompt", side_effect=responses) as mock_write,
                patch.object(region_grounding, "_sleep_cancellable", side_effect=lambda s: waits.append(s)),
            ):
                proposals = region_grounding.ground_regions_vlm(
                    still,
                    on_status=statuses.append,
                )
            self.assertEqual(mock_write.call_count, 2)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["label"], "lamp")
            self.assertEqual(waits, [13.5])
            self.assertEqual(len(statuses), 1)
            self.assertIn("429", statuses[0])
            self.assertIn("14s", statuses[0])

    def test_effect_enhancement_generate_reply_retries_429_with_status(self):
        from h3_app.soundstage import effect_enhancement

        ok_reply = json.dumps({"revision": "rev-1", "shots": []})
        responses = [
            ("", "Prompt enhancement failed: HTTP 429 rate limit exceeded, retry after 9s"),
            (ok_reply, "OK"),
        ]
        statuses = []
        waits = []
        writer = ("gemini-2.5-flash", "k", "Gemini", "", "", None)
        runtime = SimpleNamespace(script_dir=Path.cwd())
        with (
            patch.object(effect_enhancement, "write_prompt", side_effect=responses) as mock_write,
            patch.object(region_grounding, "_sleep_cancellable", side_effect=lambda s, **kw: waits.append(s)),
        ):
            reply = effect_enhancement.generate_reply([], "rev-1", writer, runtime, on_status=statuses.append)
        self.assertEqual(reply, ok_reply)
        self.assertEqual(mock_write.call_count, 2)
        self.assertEqual(waits, [10.0])
        self.assertEqual(len(statuses), 1)
        self.assertIn("429", statuses[0])

    def test_grounded_sam_uses_native_bboxes_glass_pane_alias_cross_excludes_and_foreground_subtraction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            still = root / "shot.jpg"
            Image.new("RGB", (100, 60), (30, 40, 60)).save(still)

            captured_graphs = []

            def submit(graph, client):
                captured_graphs.append(graph)
                outputs = {}
                out_folder = root / "h3" / "soundstage_masks" / client
                out_folder.mkdir(parents=True, exist_ok=True)
                for node, spec in graph.items():
                    if spec["class_type"] != effect_regions.MASK_OUTPUT_NODE:
                        continue
                    sam = graph[spec["inputs"]["masks"][0]]
                    outputs[node] = {"images": []}
                    if "conditioning" in sam["inputs"]:
                        text = graph[sam["inputs"]["conditioning"][0]]["inputs"]["text"]
                        if text == "girl":
                            p = out_folder / "girl.png"
                            m = Image.new("L", (100, 60), 0)
                            ImageDraw.Draw(m).rectangle((25, 10, 49, 59), fill=255)
                            m.save(p)
                            outputs[node]["images"].append({"filename": p.name})
                        elif text == "glass pane":
                            # Two window panes caught by the companion "glass pane" branch (left pane + right pane behind girl).
                            for idx, rect in enumerate(((0, 0, 22, 40), (24, 0, 44, 40))):
                                p = out_folder / f"pane_{idx}.png"
                                m = Image.new("L", (100, 60), 0)
                                ImageDraw.Draw(m).rectangle(rect, fill=255)
                                m.save(p)
                                outputs[node]["images"].append({"filename": p.name})
                return {"outputs": outputs}

            services = SimpleNamespace(
                media=SimpleNamespace(stage_file=Mock(return_value="shot.jpg")),
                execution=SimpleNamespace(
                    object_info=lambda: {"SAM3_Detect": {"input": {"optional": {"bboxes": ("BOUNDING_BOX",)}}}},
                    submit_prompt=submit,
                    poll_comfy_progress=Mock(return_value=[]),
                    wait_for_history=lambda prompt: prompt,
                ),
            )
            proposals = [
                {
                    "id": "vlm_1",
                    "label": "Lin Xiaoman",
                    "prompt": "girl",
                    "role": "character",
                    "box": [0.25, 0.16, 0.50, 1.0],
                    "include": [[0.35, 0.35], [0.35, 0.70]],
                    "exclude": [],
                    "merge": False,
                    "source": "vlm",
                },
                {
                    "id": "vlm_2",
                    "label": "corridor windows",
                    "prompt": "window",
                    "role": "opening",
                    "box": [0.0, 0.0, 0.45, 0.68],
                    "include": [[0.10, 0.30], [0.32, 0.30]],
                    "exclude": [],
                    "merge": True,
                    "source": "vlm",
                },
            ]

            regions = effect_regions.segment_grounded(
                still, proposals, services, SimpleNamespace(output_dir=root)
            )
            self.assertEqual(len(regions), 2)
            graph = captured_graphs[0]
            # Verify companion "glass pane" CLIP node was added for "window".
            clip_texts = [
                spec["inputs"]["text"]
                for spec in graph.values()
                if spec["class_type"] == "CLIPTextEncode"
            ]
            self.assertIn("window", clip_texts)
            self.assertIn("glass pane", clip_texts)

            # Verify native ComfyUI `bboxes` and auto-injected cross-object `negative_coords` on window's geom node.
            geom_nodes = [
                spec["inputs"]
                for spec in graph.values()
                if spec["class_type"] == "SAM3_Detect" and "bboxes" in spec["inputs"]
            ]
            self.assertEqual(len(geom_nodes), 2)
            win_geom = next(n for n in geom_nodes if n["bboxes"]["x"] == 0)
            self.assertEqual(win_geom["bboxes"], {"x": 0, "y": 0, "width": 45, "height": 41})
            win_negs = json.loads(win_geom["negative_coords"])
            # Girl's include point [0.35, 0.35] -> pixel (35, 21) was auto-injected into window's negative_coords!
            self.assertIn({"x": 35, "y": 21}, win_negs)

            # Verify foreground character mask was carved out of the overlapping corridor window mask.
            win_reg = next(r for r in regions if r["label"] == "corridor windows")
            with Image.open(root / effect_regions.MASK_FOLDER / win_reg["mask"]) as win_rgba:
                alpha = win_rgba.getchannel("A")
                # Inside left pane (10, 20) -> kept (255).
                self.assertEqual(alpha.getpixel((10, 20)), 255)
                # Inside overlapping girl silhouette (35, 25) -> carved out (0)!
                self.assertEqual(alpha.getpixel((35, 25)), 0)


if __name__ == "__main__":
    unittest.main()
