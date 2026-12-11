"""Unit tests for Option 1 (Gemini Decision grid) and Option 2 (Vision LLM) SAM 3.1 region grounding."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from h3_app.drama3 import region_grounding
from h3_app.errors import H3Error
from h3_ui.drama3 import effect_regions


class RegionGroundingTests(unittest.TestCase):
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
                    row={"prompt": "Detective stands in rain.", "beat": "Arrival", "subjects": ["chen"]},
                    subjects={"chen": {"kind": "characters", "anchor": "man in dark trenchcoat"}},
                )
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0]["label"], "detective")
            self.assertEqual(proposals[0]["prompt"], "man in dark coat")
            kwargs = mock_write.call_args.kwargs
            self.assertTrue(kwargs["json_output"])
            self.assertEqual(kwargs["media_values"], [("<Shot Image>", still)])
            req = json.loads(kwargs["request_text"])
            self.assertEqual(req["shot_prompt"], "Detective stands in rain.")
            self.assertEqual(req["subjects"][0]["key"], "chen")

    def test_ground_regions_decision_presence_and_grid_heatmap(self):
        with TemporaryDirectory() as tmp:
            still = Path(tmp) / "shot.jpg"
            Image.new("RGB", (96, 64), (20, 30, 45)).save(still)

            # Verify grid overlay helper renders a valid RGB JPEG.
            grid_out = Path(tmp) / "grid_test.jpg"
            region_grounding.render_grid_overlay(still, grid_out, cols=4, rows=3)
            with Image.open(grid_out) as gimg:
                self.assertEqual(gimg.size, (96, 64))
                self.assertEqual(gimg.mode, "RGB")

            call_count = 0

            def fake_decide(questions, blocks, *, key, timeout=45):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    # Presence check: only "person" and "lamp" are visible.
                    out = {}
                    for qk, q in questions.items():
                        instr = q["instructions"]
                        if "'person'" in instr:
                            out[qk] = {"type": "noul", "noul": 0.94}
                        elif "'lamp'" in instr:
                            out[qk] = {"type": "noul", "noul": 0.85}
                        else:
                            out[qk] = {"type": "noul", "noul": 0.08}
                    return out
                # Grid check (4x3: A1..D3):
                # person (c_idx=0) in A1, B1, C1 (left column col=0); lamp (c_idx=1) in B4 (col=3, row=1).
                out = {}
                for qk in questions:
                    if qk in ("g_0_A1", "g_0_B1", "g_0_C1"):
                        out[qk] = {"type": "noul", "noul": 0.90}
                    elif qk == "g_1_B4":
                        out[qk] = {"type": "noul", "noul": 0.88}
                    else:
                        out[qk] = {"type": "noul", "noul": 0.05}
                return out

            with (
                patch.object(region_grounding.decisions, "resolve_decision_key", return_value="fake-key"),
                patch.object(region_grounding.decisions, "prepare_input_blocks", return_value=[]),
                patch.object(region_grounding.decisions, "decide", side_effect=fake_decide),
            ):
                proposals = region_grounding.ground_regions_decision(
                    still,
                    row={"prompt": "A person near a lamp."},
                    grid_cols=4,
                    grid_rows=3,
                )

            self.assertEqual(call_count, 2)
            self.assertEqual([p["label"] for p in proposals], ["person", "lamp"])
            person, lamp = proposals
            self.assertEqual(person["source"], "decision")
            self.assertEqual(person["role"], "character")
            self.assertEqual(person["box"], [0.0, 0.0, 0.25, 1.0])
            self.assertEqual(len(person["include"]), 3)
            self.assertTrue(len(person["exclude"]) >= 1)

            self.assertEqual(lamp["role"], "light_source")
            self.assertEqual(lamp["box"], [0.75, 0.3333, 1.0, 0.6667])
            self.assertEqual(len(lamp["include"]), 2)
            self.assertTrue(lamp["merge"])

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

            with patch.object(
                region_grounding,
                "verify_region_masks",
                return_value={"region_1": 0.92, "region_2": 0.18},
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
            # region_2 failed verification (0.18 < 0.50) and was filtered out.
            self.assertEqual(len(regions), 1)
            self.assertEqual(regions[0]["label"], "desk lantern")
            self.assertEqual(regions[0]["role"], "light_source")
            self.assertEqual(regions[0]["verify_score"], 0.92)
            self.assertEqual(effect_regions.read_regions(root, still.name, ["person", "lamp"]), regions)

    def test_segment_with_mode_falls_back_to_concepts_when_grounding_unavailable(self):
        with TemporaryDirectory() as tmp:
            still = Path(tmp) / "shot.jpg"
            Image.new("RGB", (32, 32)).save(still)
            with (
                patch.object(region_grounding, "ground_regions_vlm", side_effect=H3Error("no key")),
                patch.object(effect_regions, "segment", return_value=[{"id": "region_1", "label": "person"}]) as mock_seg,
            ):
                res = effect_regions.segment_with_mode(
                    still,
                    mode="vlm",
                    labels=["person"],
                    services=Mock(),
                    runtime=Mock(),
                    fallback_to_concepts=True,
                )
            self.assertEqual(res, [{"id": "region_1", "label": "person"}])
            mock_seg.assert_called_once()


if __name__ == "__main__":
    unittest.main()
