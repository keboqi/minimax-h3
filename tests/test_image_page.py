"""The Image page's JSON API: the shared draft, each model's options, images to edit and runs."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from h3_app import catalog
from h3_app.jobs import JOBS
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui import application as gradio_app
from h3_ui.image.page import EDIT_MODE, GENERATE_MODE, GROUP_OF, COMPOSE, install_image_page, private_image_root
from h3_ui.job_bindings import owned_generation

API = "/image/api"


class ImagePageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The page takes its options, their defaults and their choices from the built views.
        cls.demo = gradio_app.build_ui()
        cls.pages = next(install.keywords["pages"] for install in cls.demo.h3_routes
                         if getattr(install, "func", None) is install_image_page)
        cls.services = cls.pages.services

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = JOBS.store = WorkspaceStore(self.root / "state")
        self.generated, self.suggested = [], []
        names = ("engine", "mode", "prompt", "reference_images", *self.services.job_fields)
        previous = JOBS.callbacks.get("image")
        JOBS.callbacks["image"] = owned_generation(self.generate, "image", input_names=names)
        self.addCleanup(lambda: JOBS.callbacks.update(image=previous) if previous else JOBS.callbacks.pop("image", None))
        self.h3 = {"model_profile": "Quality"}
        self.export = SimpleNamespace(settings={})
        from dataclasses import replace
        from h3_ui.image.page import ImagePageState

        pages = ImagePageState(replace(
            self.services, root=lambda: self.root / "pages", suggest=self.suggest, h3_values=lambda owner: self.h3,
            interrupt=lambda request, family, job_id: "Stopping.", library=lambda: None, followers=(self.export,)))
        app = FastAPI()
        install_owner_cookie(app, self.store)
        install_image_page(app, pages)
        self.client = TestClient(app)
        self.boot = self.ok(self.client.get(f"{API}/boot"))
        self.initial_state = self.boot["state"]
        self.boot["state"] = self.change("engine", engine="qwen")

    def generate(self, engine, mode, prompt, references, *values):
        self.generated.append({"engine": engine, "mode": mode, "prompt": prompt, "references": references,
                               **dict(zip(self.services.job_fields, values, strict=True))})
        target = self.root / "out" / f"image-{len(self.generated)}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), "blue").save(target)
        yield {"__type__": "update"}, "Sampling"
        yield [str(target)], "Done"

    def suggest(self, engine, mode, prompt, references, options):
        self.suggested.append((engine, mode, prompt, references, options))
        return prompt + " In golden light.", "Enhanced."

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def post(self, route, **body):
        return self.ok(self.client.post(f"{API}{route}", json=body))

    def change(self, action="edit", name=None, **changes):
        return self.post("/settings", action=action, changes=changes, name=name)["state"]

    def upload(self, *names, size=(640, 480)):
        files = []
        for name in names:
            path = self.root / name
            Image.new("RGB", size, "red").save(path)
            files.append(("files", (name, path.read_bytes(), "image/png")))
        return self.ok(self.client.post(f"{API}/references/upload", files=files))["state"]

    def finished(self, kind):
        for _ in range(200):
            answer = self.ok(self.client.get(f"{API}/run?state=true"))
            if not answer["runs"][kind]["active"]:
                return answer
            time.sleep(0.05)
        self.fail("The run never finished.")

    def field(self, state, name):
        return next(row for row in state["fields"] if row["name"] == name)

    def test_official_h3_defaults_and_backend_reference_limits(self):
        self.assertEqual(self.initial_state["engine"], "h3")
        self.assertEqual(self.initial_state["options"]["image__backend"], "MiniMax H3 Image (Official)")
        self.assertEqual((self.initial_state["width"], self.initial_state["height"]), (4096, 4096))
        self.change("engine", engine="h3")
        self.post("/prompt", prompt="combine")
        state = self.upload(*(f"ref{i}.png" for i in range(16)))
        self.assertTrue(state["readiness"]["ready"])
        self.assertIn("16 images", state["guidance"])
        state = self.change(image__backend="Pruna P-H3-Image")
        self.assertIn("8 references", state["readiness"]["message"])
        self.assertNotIn("image__expand_prompt", {row["name"] for row in state["fields"]})
        state = self.change(image__backend="MiniMax H3 Image (Official)")
        self.assertTrue(state["readiness"]["ready"])

    def test_every_model_exposes_and_saves_variations(self):
        for engine in ("h3", "qwen", "flux3", "moss_image", "fibo2", "ideogram46"):
            with self.subTest(engine=engine):
                state = self.change("engine", engine=engine)
                batch = state["batch"]
                self.assertEqual((batch["minimum"], batch["maximum"]), (1, 4))
                state = self.change(**{batch["name"]: 4})
                self.assertEqual(state["batch"]["value"], 4)
                self.assertEqual(self.ok(self.client.get(f"{API}/boot"))["state"]["batch"]["value"], 4)
                self.assertEqual(self.post("/settings", action="engine", changes={"engine": engine})["state"]["batch"]["value"], 4)

    def test_empty_clears_shared_inputs_and_layouts_and_persists(self):
        self.post("/prompt", prompt="Edit this bird")
        self.upload("bird.png")
        self.change(flux3__layout="layout", moss_image__layout="layout", qwen__batch_count=3)
        state = self.post("/empty")["state"]
        self.assertEqual((state["prompt"], state["references"], state["mode"]), ("", [], GENERATE_MODE))
        self.assertEqual(state["options"]["flux3__layout"], "")
        self.assertEqual(state["options"]["moss_image__layout"], "")
        self.assertEqual(state["batch"]["value"], 3)
        restored = self.ok(self.client.get(f"{API}/boot"))["state"]
        self.assertEqual((restored["prompt"], restored["references"]), ("", []))
        self.assertFalse(restored["readiness"]["ready"])

    def test_h3_prompt_assistance_passes_image_settings_and_acceptance_skips_local_expansion(self):
        self.change("engine", engine="h3")
        self.change(image__width=4736, image__height=3552)
        self.post("/prompt", prompt="three bowls")
        self.post("/enhance")
        result = self.finished("enhance")
        self.assertEqual(self.suggested[0][:4], ("h3", GENERATE_MODE, "three bowls", []))
        options = self.suggested[0][4]
        self.assertEqual((options["h3_width"], options["h3_height"]), (4736, 3552))
        suggestion = result["runs"]["enhance"]["suggestion"]
        state = self.post("/prompt", prompt=suggestion, accepted=True)["state"]
        self.assertFalse(state["options"]["image__expand_prompt"])

    def test_every_job_option_has_a_place_on_the_page(self):
        own = [name for name in self.services.job_fields if not name.startswith("h3__")]
        # Retained jobs still have a positional slot for the removed GPT Image seed.
        self.assertEqual(set(own) - set(self.services.fields), {"gpt_image__seed"})
        for name in own:
            self.assertIn(name.partition("__")[2], {*GROUP_OF, *COMPOSE}, name)
        self.assertEqual([engine["id"] for engine in self.boot["engines"]],
                         ["h3", "qwen", "flux3", "moss_image", "fibo2", "ming_image", "nemotron_image", "ideogram46",
                          "gpt_image", "nano_banana", "mai_image"])
        self.assertEqual({engine: [tier["label"] for tier in tiers] for engine, tiers in self.boot["sizes"].items()},
                         {"qwen": ["1K", "2K"], "h3": ["4M", "8M", "16M"], "flux3": ["1K", "2K"],
                          "moss_image": ["1M", "2M"], "fibo2": ["1M", "2M"],
                          "ming_image": ["1K", "2K"], "nemotron_image": ["1K"], "ideogram46": ["1M", "2M", "4M"],
                          "gpt_image": ["2M"], "nano_banana": [], "mai_image": []})

    def test_hosted_image_models_price_hints_and_batch_limits(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-test",
                                    "GPT_IMAGE_API_URL": "https://gateway.example/v1",
                                    "GPT_IMAGE_API_KEY": "mai-test"}):
            state = self.change("engine", engine="nano_banana")
            self.assertTrue(state["available"])
            self.assertEqual(state["hosted_model"]["value"], "gemini-nano-banana-3")
            self.assertEqual(state["batch"]["maximum"], 10)
            native_choices = dict((value, label) for label, value in state["hosted_resolution"]["choices"])
            self.assertIn("$0.113", native_choices["4K"])
            self.assertIn("$0.3402", native_choices["8K"])
            state = self.change(nano_banana__resolution="4K", nano_banana__aspect_ratio="9:16")
            self.assertEqual((state["width"], state["height"]), (3060, 5440))
            state = self.change(nano_banana__resolution="8K")
            self.assertEqual((state["width"], state["height"]), (6120, 10880))
            state = self.change(nano_banana__model_choice="gemini-nano-banana-2.1")
            self.assertEqual(state["hosted_resolution"]["value"], "4K")
            self.assertEqual((state["width"], state["height"]), (3072, 5504))
            self.assertIsNone(state["hosted_task"])
            state = self.change(nano_banana__model_choice="gemini-3.1-flash-lite-image",
                                nano_banana__batch_count=10)
            choices = dict((value, label) for label, value in state["hosted_resolution"]["choices"])
            self.assertEqual(choices, {"1K": "1K · ~$0.0336/image"})
            self.assertEqual((state["width"], state["height"]), (768, 1376))
            self.assertEqual(self.boot_state()["hosted_aspect_ratio"]["value"], "9:16")
            state = self.change("engine", engine="mai_image")
            self.assertTrue(state["available"])
            self.assertEqual(state["hosted_model"]["value"], "MAI-Image-2.7-Flash")
            self.assertEqual(state["batch"]["maximum"], 6)
            choices = dict((value, label) for label, value in state["hosted_resolution"]["choices"])
            self.assertEqual(set(choices), {"1K", "2K"})
            state = self.change(mai_image__model_choice="MAI-Image-2.7", mai_image__resolution="2K",
                                mai_image__aspect_ratio="16:9")
            choices = dict((value, label) for label, value in state["hosted_resolution"]["choices"])
            self.assertIn("$0.035", choices["1K"])
            self.assertIn("$0.14/image", choices["2K"])
            self.assertEqual(state["hosted_resolution"]["value"], "2K")
            self.assertEqual((state["width"], state["height"]), (2720, 1536))
            response = self.client.post(f"{API}/settings", json={"changes": {"mai_image__resolution": "4K"}})
            self.assertEqual(response.status_code, 400)
            response = self.client.post(f"{API}/settings", json={"changes": {"mai_image__aspect_ratio": "8:1"}})
            self.assertEqual(response.status_code, 400)
            response = self.client.post(f"{API}/settings", json={"changes": {"mai_image__batch_count": 7}})
            self.assertEqual(response.status_code, 400)

    def test_match_first_image_uses_current_reference_order_and_model_presets(self):
        self.change("engine", engine="nano_banana")
        self.change(nano_banana__resolution="2K", nano_banana__match_first_aspect=True)
        self.upload("panorama.png", size=(400, 100))
        state = self.upload("portrait.png", size=(90, 160))
        self.assertEqual(state["matched_aspect_ratio"], "4:1")
        self.assertEqual((state["width"], state["height"]), (4096, 1024))
        state = self.post("/references/move", **{"from": 1, "to": 0})["state"]
        self.assertEqual(state["matched_aspect_ratio"], "9:16")
        self.assertEqual((state["width"], state["height"]), (1530, 2720))
        self.change("engine", engine="mai_image")
        self.change(mai_image__resolution="2K", mai_image__match_first_aspect=True)
        state = self.post("/references/move", **{"from": 1, "to": 0})["state"]
        self.assertEqual(state["matched_aspect_ratio"], "16:9")
        self.assertEqual((state["width"], state["height"]), (2720, 1536))
        state = self.change("mode", mode=GENERATE_MODE)
        self.assertIsNone(state["match_first_aspect"])
        self.assertIsNone(state["matched_aspect_ratio"])
        self.assertEqual((state["width"], state["height"]), (2048, 2048))

    def test_nano_banana_3_features_and_constraints(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-test"}):
            state = self.change("engine", engine="nano_banana")
            self.assertEqual(state["hosted_model"]["value"], "gemini-nano-banana-3")
            self.assertEqual(state["hosted_task"]["value"], "standard")
            self.assertEqual(state["hosted_background"]["value"], "auto")
            self.assertEqual(state["hosted_thinking"]["value"], "medium")
            self.assertEqual(state["hosted_grounding"]["value"], "off")

            # Direct upscale bumps 1K -> 2K, hides 1K, disables aspect/background/thinking/grounding, allows empty prompt.
            state = self.change(nano_banana__task="upscale")
            self.assertEqual(state["hosted_resolution"]["value"], "2K")
            self.assertEqual([value for _, value in state["hosted_resolution"]["choices"]], ["2K", "4K", "8K"])
            self.assertTrue(state["prompt_optional"])
            self.assertTrue(state["aspect_disabled"])
            self.assertTrue(state["hosted_background"]["disabled"])
            self.assertTrue(state["hosted_thinking"]["disabled"])
            self.assertTrue(state["hosted_grounding"]["disabled"])
            self.assertFalse(state["readiness"]["ready"])
            self.assertIn("Direct upscale", state["readiness"]["message"])
            self.assertEqual(self.client.post(f"{API}/settings", json={"changes": {"nano_banana__resolution": "1K"}}).status_code, 400)

            state = self.upload("photo.png", size=(64, 64))
            self.assertTrue(state["readiness"]["ready"])
            self.post("/generate")
            self.finished("generate")
            self.assertEqual(self.generated[-1]["nano_banana__task"], "upscale")

            # Hard mask edit requires at least 2 references and a prompt.
            state = self.change(nano_banana__task="hard_mask")
            self.assertFalse(state["prompt_optional"])
            self.assertFalse(state["aspect_disabled"])
            self.assertFalse(state["readiness"]["ready"])
            self.post("/prompt", prompt="Replace object")
            self.assertIn("Image 2", self.boot_state()["readiness"]["message"])
            state = self.upload("mask.png", size=(64, 64))
            self.assertTrue(state["readiness"]["ready"])

            # Layered SVG disables search grounding and keeps background/thinking enabled.
            state = self.change(nano_banana__task="svg_layering", nano_banana__background="transparent",
                                nano_banana__thinking_level="high", nano_banana__grounding="web_image")
            self.assertTrue(state["hosted_grounding"]["disabled"])
            self.assertFalse(state["hosted_background"]["disabled"])
            self.assertFalse(state["hosted_thinking"]["disabled"])

            # Restore resets Nano Banana 3 options back to defaults.
            restored = self.change("restore")
            self.assertEqual(restored["hosted_task"]["value"], "standard")
            self.assertEqual(restored["hosted_background"]["value"], "auto")
            self.assertEqual(restored["hosted_thinking"]["value"], "medium")
            self.assertEqual(restored["hosted_grounding"]["value"], "off")

            # SVG files are served sandboxed and rejected as raster edit inputs.
            svg_file = self.root / "layered.svg"
            svg_file.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
            owner = next(iter(self.pages_owner()))
            pages = self.page_state()
            saved = pages.load(owner)
            saved["results"] = [str(svg_file)]
            pages.save(owner, saved)
            boot = self.boot_state()
            self.assertTrue(boot["results"]["images"][0]["svg"])
            fetched = self.client.get(boot["results"]["images"][0]["url"])
            self.assertEqual(fetched.status_code, 200)
            self.assertEqual(fetched.headers.get("content-security-policy"), "sandbox")
            self.assertEqual(self.client.post(f"{API}/references/use-result", json={"path": str(svg_file)}).status_code, 400)

    def test_a_qwen_preset_sets_its_sampling_and_a_change_is_counted(self):
        state = self.change(qwen__preset="Quality")
        self.assertEqual(state["options"]["qwen__steps"], 40)
        self.assertEqual(state["options"]["qwen__turbo_variant"], "Off")
        self.assertEqual(state["options"]["qwen__accelerator"], "Spectrum (Quality)")
        self.assertEqual(state["changed"], {})
        state = self.change(qwen__steps=12)
        self.assertEqual(state["changed"], {"0": 1})
        self.assertEqual(self.field(state, "qwen__steps")["preset"], 40)
        self.assertEqual(self.change("restore")["changed"], {})
        fast = self.change(qwen__preset="Fast")["options"]
        self.assertEqual((fast["qwen__steps"], fast["qwen__cfg"], fast["qwen__accelerator"]), (8, 1.0, "Off"))

    def test_options_show_only_where_they_apply(self):
        state = self.boot["state"]
        names = lambda found: {row["name"] for row in found["fields"]}
        self.assertNotIn("qwen__negative_prompt", names(state))
        self.assertNotIn("qwen__lightning_strength", names(state))
        self.assertTrue(self.field(state, "qwen__cache_device")["disabled"])
        self.assertIn("qwen__negative_prompt", names(self.change(qwen__cfg=3)))
        self.upload("a.png")
        self.assertFalse(self.field(self.boot_state(), "qwen__cache_device")["disabled"])
        state = self.change("engine", engine="fibo2")
        self.assertFalse(self.field(state, "fibo2__steps")["disabled"])
        state = self.change(fibo2__model_choice="Edit Turbo")
        self.assertEqual((state["options"]["fibo2__steps"], state["options"]["fibo2__cfg"]), (4, 1))
        self.assertTrue(self.field(state, "fibo2__steps")["disabled"])
        state = self.change("engine", engine="h3")
        self.assertTrue({"image__width", "image__height", "image__seed",
                         "image__backend", "image__expand_prompt"} <= names(state))
        self.assertTrue(state["can_enhance"])

    def boot_state(self):
        return self.ok(self.client.get(f"{API}/boot"))["state"]

    def test_h3_quick_sizes_accept_every_preset_across_three_tiers(self):
        self.change("engine", engine="h3")
        for tier in self.boot["sizes"]["h3"]:
            for size in tier["sizes"]:
                with self.subTest(tier=tier["label"], name=size["name"]):
                    state = self.change("resolution", name=size["name"])
                    self.assertEqual((state["width"], state["height"]), (size["width"], size["height"]))
                    self.assertEqual(state["options"]["image__edit_size"], catalog.QWEN_EDIT_SIZE_MANUAL)

    def test_a_named_size_sets_the_dimensions_and_overrides_the_edit_size(self):
        name = self.boot["sizes"]["qwen"][1]["sizes"][0]["name"]
        state = self.change("resolution", name=name)
        size = self.boot["sizes"]["qwen"][1]["sizes"][0]
        self.assertEqual((state["width"], state["height"]), (size["width"], size["height"]))
        self.assertEqual(state["options"]["qwen__output_resolution_2k"], name)
        self.assertIsNone(state["options"]["qwen__output_resolution_1k"])
        self.assertEqual(state["options"]["qwen__edit_size"], catalog.QWEN_EDIT_SIZE_MANUAL)
        state = self.change(qwen__edit_size=catalog.QWEN_EDIT_SIZE_MATCH)
        self.assertIsNone(state["options"]["qwen__output_resolution_2k"])
        self.change("resolution", name=name)
        self.assertIsNone(self.change(qwen__width=1024)["options"]["qwen__output_resolution_2k"])
        response = self.client.post(f"{API}/settings", json={"action": "resolution", "name": "9K · 1:1 · 9×9"})
        self.assertEqual(response.status_code, 400)

    def test_values_are_checked_against_the_option(self):
        for changes in ({"qwen__steps": 500}, {"qwen__sampler_name": "nope"}, {"qwen__batch_edit_inputs": "yes"},
                        {"unknown": 1}, {"qwen__width": 1025}, {"qwen__height": 1023.9}):
            response = self.client.post(f"{API}/settings", json={"changes": changes})
            self.assertEqual(response.status_code, 400, changes)
        self.assertEqual(self.change(qwen__steps="12")["options"]["qwen__steps"], 12)
        self.assertEqual(self.change(qwen__width=1056)["options"]["qwen__width"], 1056)

    def test_prompt_and_layout_save_together_before_generation(self):
        self.change("engine", engine="flux3")
        self.post("/prompt", prompt="New prompt", layout={"name": "flux3__layout", "value": "New boxes"})
        self.post("/generate")
        self.finished("generate")
        self.assertEqual((self.generated[0]["prompt"], self.generated[0]["flux3__layout"]), ("New prompt", "New boxes"))
        stale = {"prompt": "Wrong draft", "layout": {"name": "moss_image__layout", "value": ""}}
        self.assertEqual(self.client.post(f"{API}/prompt", json=stale).status_code, 400)
        self.assertEqual(self.boot_state()["prompt"], "New prompt")

    def test_rejected_upload_batch_preserves_draft_and_files(self):
        state = self.upload("keep.png")
        folder = Path(state["references"][0]["path"]).parent
        before = set(folder.iterdir())
        def post(names):
            files = [("files", (name, b"data", "application/octet-stream")) for name in names]
            return self.client.post(f"{API}/references/upload", files=files)

        for names in (["valid.png", "invalid.txt"], ["overflow.png"] * 24):
            self.assertEqual(post(names).status_code, 400)
            self.assertEqual(set(folder.iterdir()), before)
        with patch.object(self.page_state(), "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                post(["new.png"])
        self.assertEqual(set(folder.iterdir()), before)
        self.assertEqual(self.boot_state()["references"], state["references"])

    def test_failed_draft_replace_keeps_committed_settings_and_removes_copies(self):
        pages = self.page_state()
        owner, = self.pages_owner()
        state = pages.load(owner)
        state["writer"]["openai_api_key"] = "old-key"
        pages.save(owner, state)
        state["writer"]["openai_api_key"] = "new-key"
        source = self.root / "source.png"
        source.write_bytes(b"image")
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                pages.save(owner, state)
            with self.assertRaises(OSError):
                pages.receive(owner, "qwen", str(source))
        self.assertEqual(pages.load(owner)["writer"]["openai_api_key"], "old-key")
        self.assertEqual(list(pages.owner_root(owner).glob("*.tmp")), [])
        self.assertEqual(list(pages.uploads(owner).iterdir()), [])
        self.assertEqual(pages.load(owner)["references"], [])

    def test_existing_draft_moves_outside_both_public_output_roots(self):
        from dataclasses import replace
        from h3_ui.image.page import ImagePageState

        for output in (self.root / "public" / "nested", self.root / "separate"):
            runtime = SimpleNamespace(outputs_dir=output, output_dir=self.root / "public")
            old = output / ".image-page"
            pages = ImagePageState(replace(self.services, root=lambda: old, followers=()))
            reference = pages.uploads("owner") / "reference.png"
            reference.write_bytes(b"reference")
            state = pages.load("owner")
            state.update(prompt="Private draft", references=[str(reference)])
            pages.save("owner", state)
            workspace = output / "workspace" if output.name == "nested" else self.root / "workspace"
            new = private_image_root(runtime, workspace)
            self.assertFalse(old.exists())
            self.assertFalse(any(new.is_relative_to(root) for root in (output, runtime.output_dir)))
            self.assertEqual(private_image_root(runtime, workspace), new)
            moved = ImagePageState(replace(pages.services, root=lambda: new)).load("owner")
            self.assertEqual(moved["prompt"], "Private draft")
            self.assertEqual(Path(moved["references"][0]).read_bytes(), b"reference")

    def test_adding_an_image_means_editing_and_the_order_can_change(self):
        self.assertEqual(self.boot["state"]["mode"], GENERATE_MODE)
        state = self.upload("a.png", "b.png", "c.png")
        self.assertEqual(state["mode"], EDIT_MODE)
        self.assertEqual([item["tag"] for item in state["references"]], ["<image1>", "<image2>", "<image3>"])
        self.assertTrue(state["references"][0]["detail"].startswith("a.png"))
        state = self.post("/references/move", **{"from": 2, "to": 0})["state"]
        self.assertTrue(state["references"][0]["detail"].startswith("c.png"))
        state = self.post("/references/remove", index=1)["state"]
        self.assertEqual(len(state["references"]), 2)
        self.assertEqual(self.client.post(f"{API}/references/move", json={"from": 0, "to": 5}).status_code, 400)
        self.assertEqual(self.client.get(state["references"][0]["url"]).status_code, 200)
        self.assertEqual(self.client.get(f"{API}/file", params={"path": str(self.root / "a.png")}).status_code, 404)
        # Each model names the images its own way, and separate edits have no shared name.
        self.assertEqual(self.change(qwen__batch_edit_inputs=True)["references"][0]["tag"], None)
        self.assertEqual(self.change("engine", engine="h3")["references"][1]["tag"], "<Picture 2>")
        self.assertEqual(self.change("engine", engine="flux3")["references"][0]["tag"], "<ref_image_0>")
        self.assertEqual(self.post("/references/clear")["state"]["references"], [])

    def test_moss_generates_only_and_keeps_the_draft_for_other_models(self):
        self.upload("a.png")
        self.post("/prompt", prompt="A fox")
        state = self.change("engine", engine="moss_image")
        self.assertEqual((state["mode"], state["editing"], state["generate_only"]), (GENERATE_MODE, False, True))
        self.assertTrue(state["readiness"]["ready"])
        self.assertIsNone(state["edit_size"])
        self.assertEqual(state["preset"]["value"], catalog.DEFAULT_MOSS_IMAGE_PRESET)
        state = self.change(moss_image__preset="Quality")
        self.assertEqual((state["options"]["moss_image__steps"], state["options"]["moss_image__cfg"]), (50, 3.0))
        self.assertTrue(self.change("engine", engine="qwen")["editing"])

    def test_readiness_follows_the_draft(self):
        self.assertFalse(self.boot["state"]["readiness"]["ready"])
        self.assertTrue(self.post("/prompt", prompt="A fox")["state"]["readiness"]["ready"])
        state = self.change("mode", mode=EDIT_MODE)
        self.assertIn("at least one image", state["readiness"]["message"])
        self.assertEqual(self.client.post(f"{API}/generate").status_code, 400)
        state = self.change("engine", engine="fibo2")
        self.upload(*[f"{index}.png" for index in range(5)])
        self.assertIn("4 references", self.boot_state()["readiness"]["message"])

    def test_generation_takes_the_job_path_with_the_models_options(self):
        self.post("/prompt", prompt="A fox")
        self.change(qwen__steps=11, qwen__batch_count=2)
        self.post("/generate")
        answer = self.finished("generate")
        self.assertIsNone(answer["runs"]["generate"]["error"])
        self.assertIn("Qwen Image 2.1", answer["runs"]["generate"]["status"])
        sent = self.generated[0]
        self.assertEqual((sent["engine"], sent["mode"], sent["prompt"], sent["references"]),
                         ("qwen", GENERATE_MODE, "A fox", []))
        self.assertEqual((sent["qwen__steps"], sent["qwen__batch_count"]), (11, 2))
        # P-H3-Image runs on what the MiniMax H3 page saved.
        self.assertEqual(sent["h3__model_profile"], "Quality")
        images = answer["state"]["results"]["images"]
        self.assertEqual(len(images), 1)
        self.assertEqual(self.client.get(images[0]["url"]).status_code, 200)
        state = self.post("/references/use-result", path=images[0]["path"])["state"]
        self.assertEqual((state["mode"], len(state["references"])), (EDIT_MODE, 1))
        self.post("/generate")
        self.finished("generate")
        self.assertEqual(self.generated[1]["mode"], EDIT_MODE)
        self.assertEqual(len(self.generated[1]["references"]), 1)

    def test_inactive_images_are_not_sent_when_generating(self):
        self.upload("a.png")
        self.post("/prompt", prompt="A fox")
        self.change("mode", mode=GENERATE_MODE)
        self.post("/generate")
        self.finished("generate")
        self.assertEqual(self.generated[0]["references"], [])

    def test_hosted_image_finishes_while_local_image_holds_gpu(self):
        from threading import Event

        started, release = Event(), Event()

        def render(engine, *args):
            if engine == "qwen":
                started.set()
                if not release.wait(8):
                    raise RuntimeError("Hosted generation was blocked behind the GPU")
            yield from self.generate(engine, *args)

        names = ("engine", "mode", "prompt", "reference_images", *self.services.job_fields)
        JOBS.callbacks["image"] = owned_generation(render, "image", input_names=names)
        self.post("/prompt", prompt="Two foxes")
        local_id = self.post("/generate")["runs"]["generate"]["id"]
        try:
            self.assertTrue(started.wait(3))
            self.assertEqual(self.client.post(f"{API}/generate").status_code, 400)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-test"}):
                self.change("engine", engine="nano_banana")
                answer = self.post("/generate")
                self.assertEqual(answer["runs"]["background"]["id"], local_id)
                self.assertEqual(self.client.post(f"{API}/interrupt?run_id={local_id}").status_code, 400)
                hosted = self.finished("generate")
                self.assertIsNone(hosted["runs"]["generate"]["error"])
                self.assertTrue(hosted["runs"]["background"]["active"])
                self.assertEqual([job["engine"] for job in self.generated], ["nano_banana"])
                hosted_path = hosted["state"]["results"]["images"][0]["path"]
        finally:
            release.set()
            self.change("engine", engine="qwen")
            local = self.finished("generate")
        self.assertIsNone(local["runs"]["generate"]["error"])
        self.assertNotEqual(local["state"]["results"]["images"][0]["path"], hosted_path)
        restored = self.change("engine", engine="nano_banana")
        self.assertEqual(restored["results"]["images"][0]["path"], hosted_path)

    def test_completed_images_survive_an_interrupted_or_failed_batch(self):
        from h3_app.jobs import JobCancelled

        for failure in (JobCancelled(), RuntimeError("Later variation failed")):
            with self.subTest(failure=type(failure).__name__):
                def partial(*args):
                    yield from self.generate(*args)
                    # The user can keep editing while a later variation runs.
                    self.post("/prompt", prompt="The next draft")
                    raise failure

                names = ("engine", "mode", "prompt", "reference_images", *self.services.job_fields)
                JOBS.callbacks["image"] = owned_generation(partial, "image", input_names=names)
                self.post("/prompt", prompt="A fox")
                self.post("/generate")
                answer = self.finished("generate")
                run = answer["runs"]["generate"]
                if isinstance(failure, JobCancelled):
                    self.assertEqual(run["status"], "Interrupted.")
                else:
                    self.assertIn("Later variation failed", run["error"])
                results = answer["state"]["results"]["images"]
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["path"], answer["progress"][0]["path"])
                restored = self.boot_state()
                self.assertEqual(restored["results"]["images"], results)
                self.assertEqual(restored["prompt"], "The next draft")
                self.assertEqual(self.client.get(results[0]["url"]).status_code, 200)

    def test_a_suggestion_is_reviewed_and_accepting_it_settles_the_models_helpers(self):
        self.change("engine", engine="flux3")
        self.post("/prompt", prompt="A fox")
        self.post("/writer", changes={"backend": "OpenAI-compatible", "openai_api_key": "secret"})
        self.post("/enhance")
        run = self.finished("enhance")["runs"]["enhance"]
        self.assertEqual((run["suggestion"], run["original"]), ("A fox In golden light.", "A fox"))
        engine, mode, prompt, references, options = self.suggested[0]
        self.assertEqual((engine, mode, prompt, options["writer_backend"], options["writer_openai_key"]),
                         ("flux3", GENERATE_MODE, "A fox", "OpenAI-compatible", "secret"))
        self.assertTrue(self.boot_state()["options"]["flux3__expand_prompt"])
        state = self.post("/prompt", prompt=run["suggestion"], accepted=True)["state"]
        self.assertFalse(state["options"]["flux3__expand_prompt"])
        saved = (self.root / "pages").rglob("settings.json")
        self.assertNotIn("secret", next(saved).read_text(encoding="utf-8"))

    def test_another_page_hands_over_a_picture_and_the_export_follows_the_options(self):
        owner = next(iter(self.pages_owner()))
        source = self.root / "frame.png"
        Image.new("RGB", (32, 32), "green").save(source)
        self.page_state().receive(owner, "h3", str(source))
        state = self.boot_state()
        self.assertEqual((state["engine"], state["mode"], len(state["references"])), ("h3", EDIT_MODE, 1))
        self.change(qwen__steps=13)
        followed = self.export.settings.get(owner)
        self.assertEqual(set(followed), set(self.services.job_fields))
        self.assertEqual((followed["qwen__steps"], followed["h3__model_profile"]), (13, "Quality"))

    def test_gpt_image_availability_models_concurrency_and_sizes(self):
        from h3_app.gpt_image import GPT_IMAGE_ENV_NAMES

        blank_env = {name: "" for name in GPT_IMAGE_ENV_NAMES}
        with patch.dict(os.environ, blank_env):
            boot = self.ok(self.client.get(f"{API}/boot"))
            gpt_entry = next(item for item in boot["engines"] if item["id"] == "gpt_image")
            self.assertFalse(gpt_entry["available"])
            state = self.change("engine", engine="gpt_image")
            self.assertFalse(state["available"])
            self.assertFalse(state["readiness"]["ready"])
            self.assertIn("not available", state["readiness"]["message"])
            self.post("/prompt", prompt="A lighthouse")
            self.assertEqual(self.client.post(f"{API}/generate").status_code, 400)

        primary_env = {
            "GPT_IMAGE_API_URL": "https://primary.example.test/v1",
            "GPT_IMAGE_API_KEY": "primary-key",
            "GPT_IMAGE_API_FAILBACK_URL": "",
            "GPT_IMAGE_API_FAILBACK_KEY": "",
        }
        with patch.dict(os.environ, primary_env):
            boot = self.ok(self.client.get(f"{API}/boot"))
            gpt_entry = next(item for item in boot["engines"] if item["id"] == "gpt_image")
            self.assertTrue(gpt_entry["available"])
            state = self.change("engine", engine="gpt_image")
            self.assertTrue(state["available"])
            self.assertFalse(state["failback_available"])
            self.assertEqual(state["options"]["gpt_image__models"], ["gpt-image-2.5-sunburst", "gpt-image-2.5-flare"])
            self.assertEqual(state["options"]["gpt_image__quality"], "low")
            self.assertIn("$0.00444/image", state["gpt_price_hint"])
            quality = self.field(state, "gpt_image__quality")
            self.assertFalse(quality["disabled"])
            self.assertEqual(quality["choices"], [["low", "low"], ["medium", "medium"]])
            self.assertIn("$0.00444/image", quality["hint"])
            self.assertIn("$0.01032/image", quality["hint"])
            self.upload("portrait.png", size=(90, 160))
            matched_state = self.change(gpt_image__match_first_aspect=True)
            self.assertTrue(self.field(matched_state, "gpt_image__width")["disabled"])
            self.assertEqual(self.field(matched_state, "gpt_image__width")["note"], "matched to first image")
            self.assertTrue(self.field(matched_state, "gpt_image__height")["disabled"])
            self.change("mode", mode=GENERATE_MODE)
            self.change(gpt_image__match_first_aspect=False)
            self.post("/references/clear")
            self.assertNotIn("gpt_image__seed", state["options"])
            self.assertNotIn("gpt_image__seed", {row["name"] for row in state["fields"]})
            self.assertIsNone(state["seed"])
            self.assertEqual((state["width"], state["height"]), (1920, 1088))
            self.assertEqual((state["batch"]["minimum"], state["batch"]["maximum"]), (1, 4))

            state = self.change(gpt_image__models=["gpt-image-2.5-sunburst", "gpt-image-2.5-flare"])
            self.assertEqual(state["batch"]["maximum"], 4)
            self.assertEqual(state["changed"], {})
            state = self.change(gpt_image__batch_count=4)
            self.assertEqual(state["batch"]["value"], 4)
            self.assertEqual(self.client.post(f"{API}/settings", json={"changes": {"gpt_image__batch_count": 5}}).status_code, 400)

            state = self.change(gpt_image__models=["gpt-image-2.5-flare"])
            self.assertEqual((state["batch"]["maximum"], state["batch"]["value"]), (2, 2))

            self.change(gpt_image__quality="medium")
            self.assertEqual(self.boot_state()["options"]["gpt_image__quality"], "medium")
            self.assertIn("$0.01032/image", self.boot_state()["gpt_price_hint"])
            state = self.change(gpt_image__models=["gpt-image-2", "gpt-image-2.5-flare"])
            self.assertEqual(state["options"]["gpt_image__quality"], "low")
            self.assertIn("$0.00444/image", state["gpt_price_hint"])
            quality = self.field(state, "gpt_image__quality")
            self.assertTrue(quality["disabled"])
            self.assertEqual(quality["choices"], [["low", "low"]])
            response = self.client.post(f"{API}/settings", json={"changes": {"gpt_image__quality": "medium"}})
            self.assertEqual(response.status_code, 400)
            self.change(gpt_image__quality="medium", gpt_image__models=["gpt-image-2.5-sunburst"])
            self.assertEqual(self.boot_state()["options"]["gpt_image__quality"], "medium")
            self.assertEqual(self.client.post(f"{API}/settings", json={"changes": {"gpt_image__quality": "high"}}).status_code, 400)
            self.assertEqual(self.client.post(f"{API}/settings", json={"changes": {"gpt_image__width": 1024}}).status_code, 400)
            state = self.change(gpt_image__width=1088)
            self.assertEqual((state["width"], state["height"]), (1088, 1920))

        both_env = {
            **primary_env,
            "GPT_IMAGE_API_FAILBACK_URL": "https://failback.example.test/v1",
            "GPT_IMAGE_API_FAILBACK_KEY": "failback-key",
        }
        with patch.dict(os.environ, both_env):
            state = self.change(
                gpt_image__models=["gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.5-flare"],
                gpt_image__endpoints=["primary", "failback"],
            )
            self.assertTrue(state["failback_available"])
            self.assertEqual(state["changed"], {})
            self.assertEqual(state["batch"]["maximum"], 12)
            state = self.change(gpt_image__batch_count=12)
            self.assertEqual(state["batch"]["value"], 12)
            restored = self.change("restore")
            self.assertEqual(restored["options"]["gpt_image__models"], ["gpt-image-2.5-sunburst", "gpt-image-2.5-flare"])
            self.assertEqual(restored["options"]["gpt_image__endpoints"], ["primary", "failback"])
            self.assertEqual((restored["batch"]["maximum"], restored["batch"]["value"]), (8, 8))
            state = self.change(
                gpt_image__models=["gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.5-flare"],
                gpt_image__endpoints=["primary", "failback"],
            )
            state = self.change(gpt_image__batch_count=12)
            state = self.change(gpt_image__endpoints=["failback"])
            self.assertEqual((state["batch"]["maximum"], state["batch"]["value"]), (6, 6))
            self.assertEqual(self.boot_state()["gpt_endpoints"]["value"], ["failback"])
            response = self.client.post(f"{API}/settings", json={"changes": {"gpt_image__endpoints": []}})
            self.assertEqual(response.status_code, 400)
            self.post("/prompt", prompt="A mountain cabin")
            self.post("/generate")
            self.finished("generate")
            sent = self.generated[-1]
            self.assertEqual(sent["engine"], "gpt_image")
            self.assertEqual(sent["gpt_image__batch_count"], 6)
            self.assertEqual(sent["gpt_image__endpoints"], ["failback"])

        with patch.dict(os.environ, {**both_env, "GPT_IMAGE_API_URL": "", "GPT_IMAGE_API_KEY": ""}):
            state = self.boot_state()
            self.assertTrue(state["available"])
            self.assertFalse(state["primary_available"])
            self.assertTrue(state["readiness"]["ready"])
            state = self.change("restore")
            self.assertEqual(state["gpt_endpoints"]["value"], ["failback"])
            state = self.change(gpt_image__endpoints=["primary"])
            self.assertFalse(state["readiness"]["ready"])

    def test_gpt_image_migrates_saved_failback_toggle(self):
        with patch.object(self.page_state(), "read_saved",
                          return_value={"options": {"gpt_image__use_failback": True}, "engine": "gpt_image"}):
            state = self.page_state().load("owner")
        self.assertEqual(state["options"]["gpt_image__endpoints"], ["primary", "failback"])

    def test_ideogram46_api_metadata_controls_and_restore(self):
        meta = next(engine for engine in self.boot["engines"] if engine["id"] == "ideogram46")
        self.assertEqual(meta["label"], "Ideogram 4.6 Dev")
        self.assertEqual((meta["category"], meta["can_edit"], meta["max_references"], meta["gated"]),
                         ("local", True, 10, True))
        self.assertTrue(meta["tagline"] and meta["highlights"])

        state = self.change("engine", engine="ideogram46")
        self.assertFalse(state["can_enhance"])
        self.assertEqual(state["magic_prompt"]["name"], "ideogram46__magic_prompt")
        self.assertTrue(state["magic_prompt"]["value"])
        self.assertIsNone(state["snapback"])
        self.assertIsNone(state["edit_size"])

        state = self.upload("one.png", "two.png")
        state = self.change("mode", mode=EDIT_MODE)
        self.assertEqual(state["snapback"]["name"], "ideogram46__snapback")
        self.assertTrue(state["snapback"]["value"])
        self.assertEqual(state["edit_size"]["name"], "ideogram46__edit_size")
        self.assertEqual([ref["tag"] for ref in state["references"]], ["image 1", "image 2"])

        state = self.change(ideogram46__magic_prompt=False, ideogram46__snapback=False)
        self.assertFalse(state["magic_prompt"]["value"])
        self.assertFalse(state["snapback"]["value"])
        restored = self.change("restore")
        self.assertTrue(restored["magic_prompt"]["value"])
        self.assertTrue(restored["snapback"]["value"])

    def test_image_page_exposes_execution_backend_for_ideogram46_and_h3(self):
        from h3_app import tela_sidecar

        self.addCleanup(tela_sidecar.reset_h3_backend_mode_for_tests)
        tela_sidecar.reset_h3_backend_mode_for_tests()
        self.assertEqual([c[1] for c in self.boot["h3_backend"]], ["auto", "tela", "comfyui"])

        # Non-Tela engine (qwen) does not show Tela execution backend routing
        self.assertIsNone(self.boot["state"]["backend_routing"])

        fake_bin = self.root / "tela"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        with patch.dict(os.environ, {"H3_GPU_PROFILE": "default", "H3_TELA_ENABLED": "1", "H3_TELA_BIN": str(fake_bin)}):
            # Ideogram 4.6 defaults to Magic Prompt On -> ComfyUI in Auto mode with clear reason
            state = self.change("engine", engine="ideogram46")
            routing = state["backend_routing"]
            self.assertEqual(routing["mode"], "auto")
            self.assertEqual(routing["active_backend"], "comfyui")
            self.assertFalse(routing["blocked"])
            self.assertIn("Magic Prompt", routing["reason"])

            # Turning Magic Prompt Off routes Ideogram 4.6 to Tela
            state = self.change(ideogram46__magic_prompt=False)
            self.assertEqual(state["backend_routing"]["active_backend"], "tela")
            self.assertFalse(state["backend_routing"]["blocked"])

            # Strict Tela mode with Magic Prompt On blocks readiness
            self.ok(self.client.post(f"{API}/prompt", json={"prompt": "Swiss poster"}))
            state = self.change(ideogram46__magic_prompt=True)
            switched = self.ok(self.client.post(f"{API}/backend", json={"mode": "tela"}))["state"]
            self.assertTrue(switched["backend_routing"]["blocked"])
            self.assertFalse(switched["readiness"]["ready"])
            self.assertIn("Magic Prompt", switched["readiness"]["message"])

            # Switching back to Auto and checking MiniMax H3 Image Official
            self.ok(self.client.post(f"{API}/backend", json={"mode": "auto"}))
            h3_state = self.change("engine", engine="h3")
            self.assertIsNotNone(h3_state["expand_prompt"])
            self.assertEqual(h3_state["backend_routing"]["active_backend"], "comfyui")
            h3_direct = self.change(image__expand_prompt=False)
            self.assertEqual(h3_direct["backend_routing"]["active_backend"], "tela")

    def page_state(self):
        return self.export.settings.load.__self__

    def pages_owner(self):
        return [path.name for path in (self.root / "pages").iterdir()]


if __name__ == "__main__":
    unittest.main()
