"""Unlimited-SVG worker, SVG gallery support, Media controller, and Media page integration tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree

from PIL import Image

from h3_app import gallery_store, unlimited_svg, unlimited_svg_worker
from h3_app.catalog import UNLIMITED_SVG
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_ui.media.page import IMAGE_METHODS, method_fields
from h3_ui.media_controller import MediaController
from tests.test_sr_integrations import make_services


SAMPLE_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"><rect width="2048" height="2048" fill="#fff"/></svg>'


def _make_runtime(root: Path) -> RuntimeConfig:
    return RuntimeConfig(
        script_dir=root,
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=root / "comfy",
        models_config=root / "models.json",
        input_root=root / "input",
        output_root=root / "output",
        outputs_dir=root / "outputs",
        thumbnail_root=root / "thumbs",
    )


class UnlimitedSvgWorkerTests(unittest.TestCase):
    def test_extract_and_validate_svg_parses_dimensions_and_rejects_incomplete(self):
        svg, w, h = unlimited_svg_worker.extract_and_validate_svg(
            f"prefix text\n{SAMPLE_SVG}\ntrailing"
        )
        self.assertEqual(svg, SAMPLE_SVG)
        self.assertEqual((w, h), (2048, 2048))

        svg2, w2, h2 = unlimited_svg_worker.extract_and_validate_svg(
            '<svg xmlns="http://www.w3.org/2000/svg" width="640px" height="480"><circle cx="50" cy="50" r="20"/></svg>'
        )
        self.assertIn("<circle", svg2)
        self.assertEqual((w2, h2), (640, 480))

        with self.assertRaises(RuntimeError):
            unlimited_svg_worker.extract_and_validate_svg("<svg><rect/></broken")
        with self.assertRaises(ElementTree.ParseError):
            unlimited_svg_worker.extract_and_validate_svg("<svg><unclosed></svg>")

    def test_flatten_alpha_composites_transparency_onto_white(self):
        rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        flat = unlimited_svg_worker.flatten_alpha(rgba)
        self.assertEqual(flat.mode, "RGB")
        self.assertEqual(flat.getpixel((0, 0)), (255, 255, 255))

    def test_weights_ready_requires_all_pinned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            self.assertFalse(unlimited_svg_worker.weights_ready(models))
            root = unlimited_svg_worker.bundle_dir(models)
            root.mkdir(parents=True)
            for name in unlimited_svg_worker.UNLIMITED_SVG_FILES:
                (root / name).write_bytes(b"ok")
            self.assertTrue(unlimited_svg_worker.weights_ready(models))

    def test_validate_temperature(self):
        self.assertEqual(unlimited_svg.validate_unlimited_svg_temperature(None), 0.0)
        self.assertEqual(unlimited_svg.validate_unlimited_svg_temperature(""), 0.0)
        self.assertEqual(unlimited_svg.validate_unlimited_svg_temperature(0), 0.0)
        self.assertEqual(unlimited_svg.validate_unlimited_svg_temperature("0.6"), 0.6)
        self.assertEqual(unlimited_svg.validate_unlimited_svg_temperature(1.0), 1.0)
        for bad in (-0.1, 1.1, "abc", float("nan"), float("inf")):
            with self.assertRaises(H3Error):
                unlimited_svg.validate_unlimited_svg_temperature(bad)

    def test_gallery_claim_keeps_worker_for_consecutive_svg_conversions(self):
        import json
        from h3_app.jobs import Job, JobCoordinator

        jobs = JobCoordinator()
        jobs.add_gpu_claim_hook(unlimited_svg.release_for_job)
        inputs = ["Image", "input.png", UNLIMITED_SVG]
        with patch.object(unlimited_svg, "stop") as stop:
            with jobs.run("owner", "gallery", values=inputs):
                pass
            accepted = Job("owner", "gallery", snapshot_json=json.dumps(inputs))
            with jobs.run("owner", "gallery", accepted=accepted):
                pass
            stop.assert_not_called()
            with jobs.run("owner", "gallery", values=["Image", "input.png", "Upscale"]):
                pass
            stop.assert_called_once()

    def test_release_for_job_stops_worker_for_other_families(self):
        with patch.object(unlimited_svg, "stop") as stop:
            unlimited_svg.release_for_job("unlimited_svg")
            stop.assert_not_called()
            unlimited_svg.release_for_job("comfy")
            stop.assert_called_once()


class SvgGalleryStoreTests(unittest.TestCase):
    def test_svg_is_managed_thumbnailed_measured_and_attributed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            svg_path = runtime.output_dir / "h3" / "input_upscale" / "unlimited_svg_abc_gallery.svg"
            svg_path.parent.mkdir(parents=True, exist_ok=True)
            svg_path.write_text(SAMPLE_SVG, encoding="utf-8")

            managed = gallery_store.managed_image_path(svg_path, runtime=runtime)
            self.assertEqual(managed, svg_path.resolve())
            self.assertIn(svg_path.resolve(), gallery_store.gallery_image_paths(runtime=runtime))

            thumb = gallery_store.gallery_image_thumbnail(svg_path, runtime=runtime)
            self.assertIsNotNone(thumb)
            self.assertEqual(thumb.suffix, ".svg")
            self.assertEqual(thumb.read_text(encoding="utf-8"), SAMPLE_SVG)

            self.assertEqual(gallery_store.gallery_image_resolution(svg_path), (2048, 2048))
            self.assertEqual(
                gallery_store.generated_image_family(svg_path, runtime=runtime),
                UNLIMITED_SVG,
            )


class UnlimitedSvgMediaControllerTests(unittest.TestCase):
    def test_media_page_exposes_unlimited_svg_fields(self):
        self.assertIn(UNLIMITED_SVG, IMAGE_METHODS)
        fields = method_fields(UNLIMITED_SVG)
        self.assertTrue(fields["svg"])
        self.assertTrue(fields["temperature"])
        self.assertTrue(fields["seed"])
        self.assertFalse(fields["resolution"])
        self.assertFalse(fields["creativity"])
        self.assertFalse(fields["layers"])

    def test_postprocess_selected_gallery_image_converts_to_svg_and_rejects_svg_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            source = runtime.output_dir / "h3" / "sample.png"
            source.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (512, 384), (30, 60, 90)).save(source)

            def fake_run(*, input_path, output_path, temperature, seed, force_offload):
                Path(output_path).write_text(SAMPLE_SVG, encoding="utf-8")
                return {"output": str(output_path), "width": 2048, "height": 2048, "bytes": len(SAMPLE_SVG)}

            services = make_services(
                _runtime_config=lambda: runtime,
                run_unlimited_svg=Mock(side_effect=fake_run),
            )
            controller = MediaController(services)
            controller.gallery_media_progress_result = lambda msg: ("progress", msg)
            controller.gallery_media_processed_result = lambda mode, path, family, elapsed, req: (
                "done", mode, Path(path), family,
            )

            updates = list(
                controller.postprocess_selected_gallery_media(
                    "Image",
                    str(source),
                    UNLIMITED_SVG,
                    42,
                    "seedvr2",
                    "ltx",
                    "0.6",
                    True,
                    "1080p",
                    SimpleNamespace(),
                    progress=lambda *a, **kw: None,
                )
            )
            self.assertEqual(updates[-1][0], "done")
            result_path = updates[-1][2]
            self.assertEqual(result_path.suffix, ".svg")
            self.assertTrue(result_path.is_file())
            services.run_unlimited_svg.assert_called_once()
            kwargs = services.run_unlimited_svg.call_args.kwargs
            self.assertEqual(kwargs["temperature"], 0.6)
            self.assertEqual(kwargs["seed"], 42)
            self.assertTrue(kwargs["force_offload"])
            services.write_snapshot.assert_called_once()
            snapshot = services.write_snapshot.call_args.args[1]
            self.assertEqual(snapshot["family"], UNLIMITED_SVG)
            self.assertEqual(snapshot["settings"]["model"], "baidu/Unlimited-SVG")
            self.assertEqual(snapshot["settings"]["temperature"], 0.6)

            # Selecting the generated SVG as input to image processing fails with a clear message.
            svg_updates = list(
                controller.postprocess_selected_gallery_image(
                    str(result_path),
                    UNLIMITED_SVG,
                    -1,
                    "seedvr2",
                    False,
                    "1080p",
                    SimpleNamespace(),
                    progress=lambda *a, **kw: None,
                )
            )
            self.assertIn("raster image", str(svg_updates[-1]))


if __name__ == "__main__":
    unittest.main()
