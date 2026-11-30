"""Integration regressions for extracted configuration, media, and generation."""

import h3_app.gallery_store
import h3_app.model_types
from tests.app_targets import owner
import h3_app.catalog as _catalog
import h3_app.workflows.ltx as _ltx_workflow
import h3_app.workflows.music as _music_workflow
import h3_models as _models
import ast
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import inspect
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import time
import unittest
from unittest.mock import patch

from h3_ui import application as app
import h3_models
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.gallery_store import (
    AssetInventory,
    gallery_audio_paths,
    gallery_audio_thumbnail,
    gallery_image_paths,
    gallery_image_thumbnail,
    gallery_video_paths,
    generated_audio_family,
    generated_image_family,
    managed_audio_path,
    managed_image_path,
)
from h3_app.jobs import JobCancelled
from h3_app.media_tools import postprocess_video
from h3_app.provenance import copy_media, read_snapshot, write_snapshot


class ConfigurationTests(unittest.TestCase):
    def test_environment_is_captured_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            env = {
                "COMFY_DIR": str(root / "backend"),
                "COMFY_URL": "http://fixture:8188/",
                "GRADIO_OUTPUT_DIR": str(root / "results"),
                "GENERATION_TIMEOUT": "42",
            }
            config = RuntimeConfig.from_environment(root, env)
            env["GENERATION_TIMEOUT"] = "99"
            self.assertEqual(config.generation_timeout, 42)
            self.assertEqual(config.comfy_url, "http://fixture:8188")
            self.assertEqual(config.input_dir, root / "backend/input")
            with self.assertRaises(FrozenInstanceError):
                config.poll_seconds = 2

    def test_local_and_modal_import_the_same_source_catalog(self):
        root = Path(__file__).resolve().parents[1]
        catalog = ast.parse((root / "h3_sources.py").read_text(encoding="utf-8"))
        names = {
            target.id
            for node in catalog.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertTrue(names)
        for filename in ("setup_h3.py", "modal_h3.py"):
            tree = ast.parse((root / filename).read_text(encoding="utf-8"))
            imports = {
                alias.name
                for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module == "h3_sources"
                for alias in node.names
            }
            self.assertLessEqual(names, imports)
        modal = (root / "modal_h3.py").read_text(encoding="utf-8")
        self.assertIn("(LOCAL_SHARED_SOURCES, SHARED_SOURCES)", modal)
        self.assertIn('LOCAL / "h3_app"', modal)
        self.assertIn("LOCAL_UI_PACKAGE,", modal)
        self.assertIn('LOCAL_PROMPTS = LOCAL / "prompts"', modal)
        self.assertIn("for name in PROMPT_FILES", modal)
        listed = next(
            ast.literal_eval(node.value)
            for node in ast.parse(modal).body
            if isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) == "PROMPT_FILES" for target in node.targets)
        )
        self.assertEqual(sorted(listed), sorted(path.name for path in (root / "prompts").glob("*.txt")))

    def test_launchers_keep_cuda_allocator_and_compiler_enabled(self):
        root = Path(__file__).resolve().parents[1]
        local = (root / "run_h3.sh").read_text(encoding="utf-8")
        modal = (root / "modal_h3.py").read_text(encoding="utf-8")
        self.assertNotIn("--disable-cuda-malloc", local)
        self.assertNotIn("--disable-comfy-compiler", local)
        self.assertNotIn('"--disable-cuda-malloc",', modal)
        self.assertNotIn('"--disable-comfy-compiler",', modal)


class ManifestTests(unittest.TestCase):
    def test_sync_transactions_preserve_disjoint_updates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"

            def plan(**kwargs):
                # Without transaction locking both callers read the empty manifest
                # before either writes its distinct model entry.
                time.sleep(0.05)
                key, spec = kwargs["key"], kwargs["spec"]
                dest = root / key
                dest.write_bytes(b"fixture")
                return dict(
                    key=key,
                    spec=spec,
                    dest=dest,
                    manifest_key=h3_models.model_manifest_key(spec),
                    remote_ok=True,
                    needs_download=False,
                    revision="fixture",
                    blob_id=None,
                    sha256=None,
                    size=7,
                    identity=key,
                )

            with (
                patch.object(h3_models, "_fetch_repositories", return_value={}),
                patch.object(h3_models, "_plan_model", side_effect=plan),
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [
                        pool.submit(
                            h3_models.sync_models,
                            root=root,
                            manifest_path=manifest,
                            model_keys=[key],
                        )
                        for key in ("text_encoder", "audio_vae")
                    ]
                    for future in futures:
                        future.result(timeout=5)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(data["files"]), 2)
            self.assertFalse(list(root.glob("*.partial")))

    def test_manifest_lock_coordinates_separate_processes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            script = (
                "import sys,time;from pathlib import Path;"
                "from h3_models import model_manifest_lock,read_json,write_json_atomic;"
                "p=Path(sys.argv[1]);"
                "\nfor i in range(3):"
                "\n with model_manifest_lock(p):"
                "\n  data=read_json(p,{});time.sleep(.03);"
                "data[sys.argv[2]+str(i)]=i;write_json_atomic(p,data)"
            )
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(path), label],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                for label in ("a", "b")
            ]
            try:
                for process in processes:
                    _, error = process.communicate(timeout=15)
                    self.assertEqual(process.returncode, 0, error.decode())
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))), 6)


class MediaPublicationTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise the legacy filesystem adapters in isolation.
        self.catalog_patch = patch.object(app, "_catalog_inventory", return_value=None)
        self.catalog_patch.start()
        self.addCleanup(self.catalog_patch.stop)

    def test_audio_gallery_discovers_and_classifies_generated_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                output_root=root / "comfy-output",
                outputs_dir=root / "gradio-output",
                thumbnail_root=root / "gradio-output" / ".gallery-thumbnails",
            )
            files = {
                config.output_dir / "audio" / "h3_fl2va_1.mp3": "MiniMax H3",
                config.output_dir / "audio" / "minimax_music3_2.mp3": "MiniMax Music 3",
                config.output_dir / "audio" / "yue2_3.mp3": "YuE2",
                config.outputs_dir / "imports" / "reference.wav": "Imported",
            }
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")

            self.assertEqual(set(gallery_audio_paths(runtime=config)), set(files))
            for path, family in files.items():
                self.assertEqual(managed_audio_path(path, runtime=config), path)
                self.assertEqual(generated_audio_family(path, runtime=config), family)
                thumbnail = gallery_audio_thumbnail(path, runtime=config)
                self.assertIsNotNone(thumbnail)
                self.assertTrue(thumbnail.is_file())

    def test_image_gallery_discovers_managed_images_but_not_video_thumbnails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                output_root=root / "comfy-output",
                outputs_dir=root / "gradio-output",
                thumbnail_root=root / "gradio-output" / ".gallery-thumbnails",
            )
            generated = config.output_dir / "h3" / "image_staging" / "result.png"
            imported = config.outputs_dir / "imports" / "reference.webp"
            thumbnail = config.gallery_thumbnails_dir / "poster.jpg"
            for path in (generated, imported, thumbnail):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")

            self.assertEqual(
                set(gallery_image_paths(runtime=config)), {generated, imported}
            )
            self.assertEqual(managed_image_path(generated, runtime=config), generated)
            self.assertEqual(
                generated_image_family(generated, runtime=config), "MiniMax H3"
            )
            with self.assertRaises(H3Error):
                managed_image_path(thumbnail, runtime=config)

    def test_gallery_uses_small_image_thumbnail_and_keeps_full_source_for_selection(
        self,
    ):
        from PIL import Image

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                output_root=root / "comfy-output",
                outputs_dir=root / "gradio-output",
                thumbnail_root=root / "gradio-output" / ".gallery-thumbnails",
            )
            source = config.output_dir / "h3" / "large.png"
            source.parent.mkdir(parents=True)
            Image.new("RGB", (2400, 1600), (120, 40, 10)).save(source)

            thumbnail = gallery_image_thumbnail(source, runtime=config)
            self.assertIsNotNone(thumbnail)
            self.assertNotEqual(thumbnail, source)
            self.assertEqual(thumbnail.suffix, ".jpg")
            with Image.open(thumbnail) as preview:
                self.assertLessEqual(max(preview.size), 480)
            cached_mtime = thumbnail.stat().st_mtime_ns
            self.assertEqual(gallery_image_thumbnail(source, runtime=config), thumbnail)
            self.assertEqual(thumbnail.stat().st_mtime_ns, cached_mtime)

            with (
                patch.object(app.MEDIA, "gallery_image_paths", return_value=[source]),
                patch.object(app, "_runtime_config", return_value=config),
            ):
                items, paths, _detail = app.MEDIA.refresh_media_gallery("Image")
            self.assertEqual(items[0][0], str(thumbnail))
            self.assertEqual(paths, [str(source)])

    def test_gallery_video_without_poster_does_not_load_video_in_grid(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                output_root=root / "comfy-output",
                outputs_dir=root / "gradio-output",
                thumbnail_root=root / "gradio-output" / ".gallery-thumbnails",
            )
            source = config.output_dir / "video.mp4"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fixture")
            with (
                patch.object(app.MEDIA, "gallery_video_paths", return_value=[source]),
                patch.object(app.MEDIA, "gallery_thumbnail", return_value=None),
                patch.object(app.MEDIA, "gallery_resolution_text", return_value="unavailable"
                ),
                patch.object(app, "_runtime_config", return_value=config),
            ):
                items, paths, _detail = app.MEDIA.refresh_media_gallery("Video")
            self.assertEqual(paths, [str(source)])
            self.assertNotEqual(items[0][0], str(source))
            self.assertEqual(Path(items[0][0]).suffix, ".png")

    def test_large_gallery_only_prepares_visible_cards_and_defers_resolution(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                RuntimeConfig.from_environment(root, {}),
                output_root=root / "comfy-output",
                outputs_dir=root / "gradio-output",
            )
            config.output_dir.mkdir(parents=True)
            videos = [config.output_dir / f"video-{index}.mp4" for index in range(120)]
            images = [config.output_dir / f"image-{index}.png" for index in range(120)]
            for source in videos + images:
                source.write_bytes(b"fixture")

            with (
                patch.object(app.MEDIA, "gallery_video_paths", return_value=videos),
                patch.object(app.MEDIA, "gallery_thumbnail", return_value=root / "poster.jpg"
                ) as poster,
                patch.object(app.MEDIA, "gallery_resolution_text") as video_resolution,
                patch.object(app, "_runtime_config", return_value=config),
            ):
                items, paths, status = app.MEDIA.refresh_media_gallery("Video")
                self.assertEqual((len(items), len(paths)), (48, 48))
                self.assertIn("48 of 120", status)
                self.assertEqual(poster.call_count, 48)
                video_resolution.assert_not_called()

            with (
                patch.object(app.MEDIA, "gallery_image_paths", return_value=images),
                patch.object(
                    h3_app.gallery_store,
                    "gallery_image_thumbnail",
                    return_value=root / "poster.jpg",
                ) as poster,
                patch.object(app.MEDIA, "gallery_image_resolution_text") as image_resolution,
                patch.object(app, "_runtime_config", return_value=config),
            ):
                items, paths, status = app.MEDIA.refresh_media_gallery("Image", 96)
                self.assertEqual((len(items), len(paths)), (96, 96))
                self.assertIn("96 of 120", status)
                self.assertEqual(poster.call_count, 96)
                image_resolution.assert_not_called()

    def test_video_posters_run_with_bounded_parallelism_and_keep_order_and_context(
        self,
    ):
        marker = ContextVar("poster_test_context", default=None)
        token = marker.set("owned-finishing-job")
        barrier = Barrier(4)
        try:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                videos = [root / f"video-{index}.mp4" for index in range(8)]
                for video in videos:
                    video.write_bytes(b"fixture")

                def poster(video):
                    self.assertEqual(marker.get(), "owned-finishing-job")
                    barrier.wait(timeout=10)
                    return video.with_suffix(".jpg")

                with (
                    patch.object(app.MEDIA, "gallery_video_paths", return_value=videos),
                    patch.object(app.MEDIA, "gallery_thumbnail", side_effect=poster),
                ):
                    items, paths, _ = app.MEDIA.refresh_media_gallery("Video")
                self.assertEqual(paths, [str(video) for video in videos])
                self.assertEqual(
                    [item[0] for item in items],
                    [str(video.with_suffix(".jpg")) for video in videos],
                )
        finally:
            marker.reset(token)

    def test_indexed_page_reuses_managed_inventory_and_plain_filters_still_validate(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.png"
            image.write_bytes(b"fixture")
            with (
                patch.object(app.MEDIA, "gallery_image_paths", side_effect=AssertionError("rescan")
                ),
                patch.object(
                    h3_app.gallery_store,
                    "gallery_image_thumbnail",
                    return_value=root / "poster.jpg",
                ),
            ):
                page = app.MEDIA.refresh_media_page(
                    "Image", paths=AssetInventory("Image", (image,))
                )
                self.assertEqual(page.paths, (str(image),))
            with patch.object(app.MEDIA, "gallery_image_paths", return_value=[]):
                page = app.MEDIA.refresh_media_page("Image", paths={root / "outside.png"})
                self.assertEqual(page.paths, ())
            with self.assertRaises(ValueError):
                app.MEDIA.refresh_media_page("Video", paths=AssetInventory("Image", (image,)))

    def test_processed_and_copied_media_retain_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"complete source")
            write_snapshot(source, {"settings": {"seed": 12}})
            config = replace(
                RuntimeConfig.from_environment(root, {}), outputs_dir=root / "results"
            )

            def process(command, **kwargs):
                if command[0] == "ffprobe":
                    return subprocess.CompletedProcess(command, 0, "{}", "")
                pending = Path(command[-1])
                self.assertEqual(pending.suffix, ".partial")
                pending.write_bytes(b"processed")
                self.assertEqual(gallery_video_paths(runtime=config), [])
                return subprocess.CompletedProcess(command, 0, "", "")

            with (
                patch("h3_app.media_tools.has_encoder", return_value=False),
                patch("h3_app.media_tools.run_media_process", side_effect=process),
            ):
                result = postprocess_video(
                    source, "48 fps interpolation", runtime=config
                )
            self.assertEqual(result.read_bytes(), b"processed")
            self.assertEqual(read_snapshot(result)["settings"]["seed"], 12)
            copied = root / "copied.mp4"
            copy_media(result, copied)
            self.assertEqual(read_snapshot(copied)["output"], copied.name)
            self.assertEqual(read_snapshot(copied)["settings"]["seed"], 12)

    def test_input_upscale_resolves_slot_token_with_separate_submission_scope(self):
        from h3_app.outputs import OutputContext, resolve_seedvr2_input_upscale_outputs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(RuntimeConfig.from_environment(root, {}), output_root=root)
            outputs = root / "h3/input_upscale"
            outputs.mkdir(parents=True)
            image = outputs / "request_first_submission_00001.png"
            image.write_bytes(b"fixture")
            unrelated = outputs / "request_first_other_00002.png"
            unrelated.write_bytes(b"another job")
            context = OutputContext(config, "submission")
            history = {
                "outputs": {
                    "save": {
                        "images": [
                            {
                                "filename": image.name,
                                "subfolder": "h3/input_upscale",
                                "type": "output",
                            }
                        ]
                    }
                }
            }
            for saved in (history, {}):
                resolved = resolve_seedvr2_input_upscale_outputs(
                    saved, time.time(), "request", ["first"], context=context
                )
                self.assertEqual(resolved, {"first": image})

    def test_interrupted_process_does_not_publish_partial_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"complete source")
            config = replace(
                RuntimeConfig.from_environment(root, {}), outputs_dir=root / "results"
            )

            def interrupted(command, **kwargs):
                if command[0] == "ffprobe":
                    return subprocess.CompletedProcess(command, 0, "{}", "")
                Path(command[-1]).write_bytes(b"partial")
                raise JobCancelled("Interrupted")

            with (
                patch("h3_app.media_tools.has_encoder", return_value=False),
                patch("h3_app.media_tools.run_media_process", side_effect=interrupted),
            ):
                with self.assertRaises(JobCancelled):
                    postprocess_video(source, "48 fps interpolation", runtime=config)
            self.assertEqual(source.read_bytes(), b"complete source")
            self.assertEqual(list(config.outputs_dir.iterdir()), [])


class GenerationIntegrationTests(unittest.TestCase):
    def test_h3_formats_and_cancelled_finishing_preserve_completed_source(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "fixture.mp4"
            source.write_bytes(b"complete")
            models = app.ModelConfig(
                {
                    "speed": h3_app.model_types.ModelProfile(
                        "Speed", "fl2va.safetensors", "ref2va.safetensors"
                    )
                },
                "speed",
                "text.safetensors",
                "video.safetensors",
                "audio.safetensors",
                image_vae_500k="image.safetensors",
                turbo_lora="turbo.safetensors",
            )
            for fmt, cancel in (
                ("Video", False),
                ("Audio", False),
                ("Video", True),
            ):
                with self.subTest(fmt=fmt, cancel=cancel), ExitStack() as stack:
                    returns = dict(
                        load_model_config=models,
                        model_file_is_ready=True,
                        ensure_h3_text_encoder=("text.safetensors", False),
                        ensure_profile_model=False,
                        ensure_single_frame_image_vae=False,
                        object_info={},
                        build_fl2va_graph={},
                        submit_prompt="fixture-job",
                        poll_comfy_progress=[],
                        wait_for_history={"outputs": {}},
                        resolve_output=source,
                        resolve_image_outputs=[source],
                        resolve_audio_output=source,
                        postprocess_video=source,
                        unload_prompt_rewriter=None,
                    )
                    for name, value in returns.items():
                        stack.enter_context(patch.object(owner(app, name), name, return_value=value))
                    stack.enter_context(
                        patch(
                            "h3_app.generation.preparation.required_nodes_for",
                            return_value=set(),
                        )
                    )
                    if cancel:
                        stack.enter_context(
                            patch.object(
                                app,
                                "postprocess_video",
                                side_effect=JobCancelled("Generation interrupted."),
                            )
                        )
                    kwargs = {
                        name: app.UI_DEFAULTS.get(name)
                        for name, param in inspect.signature(
                            app.generate
                        ).parameters.items()
                        if param.default is inspect.Parameter.empty
                    }
                    kwargs.update(
                        prompt="Private prompt",
                        generation_mode="Normal",
                        steps=15,
                        sol_step_off=0.0,
                        sol_sink_tokens=0,
                        attention_mode="Kitchen",
                        latent_upscale=False,
                        cache_mode="Off",
                        seed=123,
                        result_format=fmt,
                        image_vae=_catalog.SINGLE_FRAME_IMAGE_VAE,
                        image_frames=1,
                        use_trt_vae=False,
                        use_int8_vae=False,
                        semantic_bridge=False,
                        postprocess="None",
                        progress=lambda *args, **kwargs: None,
                    )
                    updates = list(app.generate(**kwargs))
                    self.assertIn(
                        "Error:" if cancel else "Completed", updates[-1].status
                    )
                    if cancel:
                        self.assertEqual(updates[-1].output, str(source))
                        self.assertIn("still available", updates[-1].status)
                    self.assertTrue(source.is_file())

    def test_ltx_and_music_sidecars_exclude_private_inputs(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            result = Path(directory) / "result.mp4"
            result.write_bytes(b"fixture")
            for name in (
                "unload_prompt_rewriter",
                "ensure_ltx25_models",
                "ensure_music3_models",
            ):
                stack.enter_context(patch.object(owner(app, name), name))
            for name in (
                "missing_ltx25_model_names",
                "missing_music3_model_names",
                "poll_comfy_progress",
            ):
                stack.enter_context(patch.object(owner(app, name), name, return_value=[]))
            stack.enter_context(
                patch.object(
                    app,
                    "object_info",
                    return_value={
                        key: {}
                        for key in _ltx_workflow.required_ltx25_nodes(image_to_video=True)
                        | _music_workflow.required_music3_nodes(tiled_decode=True)
                    },
                )
            )
            stack.enter_context(patch.object(app, "build_ltx25_graph", return_value={}))
            stack.enter_context(
                patch.object(app, "submit_prompt", return_value="fixture")
            )
            stack.enter_context(patch.object(app, "wait_for_history", return_value={}))
            for name in ("resolve_output", "resolve_audio_output"):
                stack.enter_context(patch.object(owner(app, name), name, return_value=result))
            from h3_ui.engines.ltx import LtxHandlers
            from h3_ui.engines.music import MusicHandlers

            ltx = list(
                LtxHandlers(app._engine_deps()).generate_ltx25(
                    "Text to video",
                    app.DEFAULT_LTX25_MODEL,
                    "Private prompt",
                    "Private negative",
                    None,
                    5,
                    24,
                    864,
                    480,
                    123,
                    1,
                    "euler",
                    1,
                    progress=lambda *args, **kwargs: None,
                )
            )
            self.assertIn("completed", ltx[-1].status)
            self.assertNotIn("Private", json.dumps(read_snapshot(result)))
            # Use actual defaults to exercise Music graph construction with no backend.
            args = dict(app.MUSIC3_DEFAULTS)
            required = {
                key: args.get(key)
                for key in inspect.signature(MusicHandlers.generate_music3).parameters
                if key != "self"
                if key != "progress"
            }
            required.update(
                model_choice=_models.DEFAULT_MUSIC3_MODEL,
                caption="Private caption",
                lyrics="Private lyrics",
                max_duration=120,
                seed=123,
                progress=lambda *args, **kwargs: None,
            )
            music = list(MusicHandlers(app._engine_deps()).generate_music3(**required))
            self.assertIn("completed", music[-1].status)
            self.assertNotIn("Private", json.dumps(read_snapshot(result)))


if __name__ == "__main__":
    unittest.main()
