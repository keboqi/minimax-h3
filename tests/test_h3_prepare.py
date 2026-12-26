"""Background default-model preparation launched by run_h3.sh."""
import argparse
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3_prepare
from h3_models import MODEL_SPECS

ROOT = Path(__file__).resolve().parents[1]


def bash_path():
    git = shutil.which("git")
    if os.name == "nt" and git:
        return Path(git).resolve().parent.parent / "bin" / "bash.exe"
    return Path(shutil.which("bash") or "")


class GroupTests(unittest.TestCase):
    def test_groups_accept_aliases_all_and_none(self):
        self.assertEqual(h3_prepare.parse_groups("minimax_h3, qwen,h3,podcast,zonos3-small"), ("h3", "qwen_image", "haru", "zonos3"))
        self.assertEqual(h3_prepare.parse_groups("all"), h3_prepare.GROUPS)
        self.assertIn("haru", h3_prepare.GROUPS)
        self.assertIn("zonos3", h3_prepare.GROUPS)
        for off in ("none", "off", "", "0"):
            self.assertEqual(h3_prepare.parse_groups(off), ())
        with self.assertRaises(argparse.ArgumentTypeError):
            h3_prepare.parse_groups("h3,ltx")

    def test_default_keys_are_known_model_files(self):
        h3 = h3_prepare.h3_model_keys()
        qwen = h3_prepare.qwen_image_model_keys()
        for keys in (h3, qwen, h3_prepare.drama3_model_keys()):
            self.assertTrue(keys)
            self.assertTrue(set(keys) <= set(MODEL_SPECS), keys)
        self.assertTrue(all(key.startswith("qwen_image21_") for key in qwen))

    def test_default_background_download_matches_the_balanced_video_workflow(self):
        with TemporaryDirectory() as directory, patch.object(h3_prepare, "sync_model_files") as sync:
            [(_, prepare)] = h3_prepare.plan(h3_prepare.DEFAULT_GROUPS, None, Path(directory), others=False)
            prepare()
        sync.assert_called_once_with((
            "quality_fl2va", "text_encoder", "audio_vae", "video_vae_crisp_int8",
            "lightvae_encoder", "turbo_fusion_8step_full_lora", "semantic_bridge_v1",
            "h3_latent_upscaler_3d_fp32",
        ), None)

    def test_plan_shares_one_download_and_adds_drama3_steps(self):
        with TemporaryDirectory() as directory:
            labels = [label for label, _ in h3_prepare.plan(("h3",), None, Path(directory))]
            self.assertEqual(len(labels), 1)
            self.assertTrue(labels[0].startswith("MiniMax H3 model files"))
            labels = [label for label, _ in h3_prepare.plan(("qwen_image", "drama3"), None, Path(directory))]
            with patch.dict("os.environ", {"H3_DRAMA3_BACKEND": "sglang"}):
                sglang_labels = [label for label, _ in h3_prepare.plan(("qwen_image", "drama3"), None, Path(directory))]
        self.assertTrue(labels[0].startswith("Qwen Image 2.1 + Drama 3 ASR model files"))
        self.assertEqual(labels[1:], ["Drama 3 (drama3-serve) environment", "Drama 3 checkpoint"])
        self.assertEqual(sglang_labels[1:], ["SGLang-Omni environment", "Drama 3 checkpoint"])

    def test_files_and_other_steps_can_run_apart(self):
        with TemporaryDirectory() as directory:
            files = [label for label, _ in h3_prepare.plan(("h3", "drama3", "haru"), None, Path(directory), others=False)]
            rest = [label for label, _ in h3_prepare.plan(("h3", "drama3", "haru"), None, Path(directory), files=False)]
            self.assertEqual(h3_prepare.plan(("h3",), None, Path(directory), files=False), [])
            self.assertEqual(h3_prepare.plan(("haru",), None, Path(directory), others=False), [])
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith(")") and "model files" in files[0])
        self.assertEqual(rest, [
            "Drama 3 (drama3-serve) environment",
            "Drama 3 checkpoint",
            "vLLM-Omni (haru_vllm) environment",
            "Haru checkpoint",
        ])

    def test_zonos3_plan_deduplicates_shared_vllm_omni_with_haru(self):
        with TemporaryDirectory() as directory, patch(
            "h3_app.audio.serving.config.recommended_local_backend", return_value="vllm_omni"
        ):
            only_z = [label for label, _ in h3_prepare.plan(("zonos3",), None, Path(directory), files=False)]
            both = [label for label, _ in h3_prepare.plan(("haru", "zonos3"), None, Path(directory), files=False)]
        self.assertEqual(only_z, ["vLLM-Omni (ZONOS3-Small) environment", "ZONOS3-Small checkpoint"])
        self.assertEqual(both, [
            "vLLM-Omni (haru_vllm) environment",
            "Haru checkpoint",
            "ZONOS3-Small checkpoint",
        ])

    def test_prepare_haru_checkpoint_routes_selected_model_to_ram(self):
        from types import SimpleNamespace
        from h3_app.podcast import haru_serving

        with TemporaryDirectory() as directory:
            runtime = SimpleNamespace(comfy_dir=Path(directory) / "ComfyUI")
            with patch.dict("os.environ", {"H3_PODCAST_HARU_MODEL": "4b"}), \
                    patch.object(haru_serving, "ensure_haru_checkpoint_local") as ensure:
                h3_prepare.prepare_haru_checkpoint(runtime)
        ensure.assert_called_once()
        self.assertEqual(ensure.call_args.args, ("4b", runtime.comfy_dir / "models"))
        self.assertTrue(ensure.call_args.kwargs["ram"])

    def test_comfyui_drama3_prepares_quantized_model_without_sglang(self):
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ",
            {"H3_DRAMA3_BACKEND": "comfyui", "H3_DRAMA3_COMFY_MODEL": "drama3_comfy_w4a8"},
        ):
            keys = h3_prepare.drama3_model_keys()
            self.assertIn("drama3_comfy_w4a8", keys)
            self.assertIn("drama3_comfy_codec", keys)
            labels = [label for label, _ in h3_prepare.plan(("drama3",), None, Path(directory))]
        self.assertEqual(len(labels), 1)
        self.assertIn("Drama 3 ASR", labels[0])

    def test_catalog_only_sync_never_waits_for_a_background_download(self):
        import h3_models

        with TemporaryDirectory() as directory, patch.object(h3_models, "model_manifest_lock") as lock:
            config = h3_models.sync_models(root=Path(directory), manifest_path=Path(directory) / "manifest.json",
                                           model_keys=())
        lock.assert_not_called()
        self.assertEqual(config["manifest"], "manifest.json")


class MainTests(unittest.TestCase):
    def run_main(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = h3_prepare.main(list(args))
        return status, output.getvalue()

    def test_none_skips_everything(self):
        with patch.object(h3_prepare, "plan") as plan:
            status, output = self.run_main("--groups", "none")
        self.assertEqual(status, 0)
        plan.assert_not_called()
        self.assertIn("off", output)

    def test_failed_step_warns_without_stopping_the_others(self):
        ran = []

        def broken():
            raise RuntimeError("Hub unreachable\ndetails")

        steps = [("broken", broken), ("fine", lambda: ran.append("fine"))]
        with TemporaryDirectory() as directory, patch.object(h3_prepare, "plan", return_value=steps):
            status, output = self.run_main("--groups", "h3", "--install-dir", directory)
        self.assertEqual(status, 1)
        self.assertEqual(ran, ["fine"])
        self.assertIn("WARNING: broken not prepared (Hub unreachable)", output)
        self.assertIn("Ready: fine", output)


class StartupStatsTests(unittest.TestCase):
    def test_startup_stats_is_a_no_op_without_linux_proc(self):
        import h3_startup_stats

        with patch.object(h3_startup_stats.Path, "is_file", return_value=False):
            self.assertEqual(h3_startup_stats.main(["--max-seconds", "0"]), 0)


class LauncherOptionTests(unittest.TestCase):
    def setUp(self):
        self.bash = bash_path()
        if not self.bash.is_file():
            self.skipTest("Bash unavailable")

    def run_launcher(self, *args, env=None):
        return subprocess.run(
            [str(self.bash), (ROOT / "run_h3.sh").as_posix(), *args],
            env=dict(os.environ, **(env or {})), capture_output=True, text=True, timeout=30,
        )

    def test_help_lists_groups(self):
        result = self.run_launcher("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--prepare GROUPS", result.stdout)
        self.assertIn("qwen_image", result.stdout)
        self.assertIn("haru", result.stdout)

    def test_basalt_model_keys_falls_back_when_llm_config_unavailable(self):
        with patch.dict(sys.modules, {"h3_app.llm.config": None}), \
                patch.dict("os.environ", {"H3_BASALT_MODEL": "uncensored"}):
            self.assertEqual(h3_prepare.basalt_model_keys(), ("basalt_qwen4_35b_uncensored",))
        with patch.dict(sys.modules, {"h3_app.llm.config": None}), \
                patch.dict("os.environ", {"H3_BASALT_MODEL": "muse-glimmer-1.5-30b"}):
            self.assertEqual(h3_prepare.basalt_model_keys(), ("basalt_muse_glimmer_15_30b",))
        with patch.dict(sys.modules, {"h3_app.llm.config": None}), \
                patch.dict("os.environ", {"H3_BASALT_MODEL": ""}):
            self.assertEqual(h3_prepare.basalt_model_keys(), ("basalt_qwen4_35b_official",))

    def test_hub_download_429_falls_back_to_resumable_http_with_console_progress(self):
        import h3_models

        payload = b"0123456789abcdef" * 4
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "models" / "basalt" / "Qwen4-35B-A3B-NVFP4.basalt"
            cache_dir = root / "cache"
            plan = {
                "key": "basalt_qwen4_35b_official",
                "spec": h3_models.MODEL_SPECS["basalt_qwen4_35b_official"],
                "dest": dest,
                "revision": "rev123",
                "size": len(payload),
            }
            calls = []

            class _FakeResp:
                def __init__(self, data: bytes, status: int):
                    self._stream = io.BytesIO(data)
                    self.status = status
                    self.headers = {"Content-Length": str(len(data))}

                def read(self, n=-1):
                    return self._stream.read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            def fake_urlopen(req, timeout=60):
                rng = req.headers.get("Range")
                calls.append(rng)
                if len(calls) == 1:
                    # Simulate a mid-stream connection cut after the first half.
                    return _FakeResp(payload[:20], 200)
                self.assertEqual(rng, "bytes=20-")
                return _FakeResp(payload[20:], 206)

            out = io.StringIO()
            with (
                patch.dict(os.environ, {"H3_HF_RETRY_SLEEP_SCALE": "0"}, clear=False),
                patch("huggingface_hub.hf_hub_download", side_effect=RuntimeError("429 Too Many Requests")),
                patch.object(h3_models, "_resolve_direct_download_url", return_value=("https://cdn.example/file", len(payload))),
                patch.object(h3_models, "urlopen", side_effect=fake_urlopen),
                contextlib.redirect_stdout(out),
            ):
                result = h3_models._hub_download_file(plan, token=None, log_prefix="[basalt]", cache_dir=cache_dir)
            self.assertEqual(result.read_bytes(), payload)
            self.assertEqual(calls, [None, "bytes=20-"])
            logged = out.getvalue()
            self.assertIn("429", logged)
            self.assertIn("direct HTTP", logged)
            self.assertIn("100.0%", logged)

    def test_redirected_hub_progress_counts_resumed_and_new_bytes(self):
        import h3_models

        progress = h3_models._make_console_tqdm_class("[test]", "model", interval_s=0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), progress(total=100, initial=25, unit="B", disable=True) as bar:
            bar.update(25)
            bar.update(50)
        self.assertIn("50.0%", out.getvalue())
        self.assertIn("100.0%", out.getvalue())

    def test_launcher_accepts_haru_and_podcast_prepare_groups(self):
        source = (ROOT / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn("haru|podcast", source)
        self.assertIn("zonos3|zonos3_small", source)
        self.assertIn("(drama3|drama|haru|podcast|zonos3|zonos3_small|zonos3-small|zonos|basalt|llm|all)", source)
        result = self.run_launcher("--prepare", "haru,podcast,zonos3,basalt", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_group_or_option_stops_before_setup(self):
        for args, env in ((("--prepare", "h3,ltx"), None), ((), {"H3_PREPARE_MODELS": "nope"}), (("--bogus",), None)):
            result = self.run_launcher(*args, env=env)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("[h3-run error]", result.stderr)
            self.assertNotIn("Runtime Python", result.stdout)

    def test_launcher_starts_preparation_before_the_servers(self):
        source = (ROOT / "run_h3.sh").read_text(encoding="utf-8")
        self.assertIn('PREPARE_MODELS="${H3_PREPARE_MODELS-none}"', source)
        self.assertNotIn('PREPARE_MODELS="${H3_PREPARE_MODELS-h3}"', source)
        self.assertLess(source.index('h3_prepare.py'), source.index('starting ComfyUI at'))
        # Model files start before setup; Gradio starts beside ComfyUI, not after it.
        self.assertLess(source.index('PREPARE_FILES_EARLY=1'), source.index('running automatic setup'))
        self.assertLess(source.index('log "Starting Gradio'), source.index('log "Waiting for ComfyUI"'))
        # The resource sampler watches the early download and can be turned off.
        self.assertLess(source.index('PREPARE_FILES_EARLY=1'), source.index('h3_startup_stats.py'))
        self.assertIn('H3_STARTUP_STATS:-1', source)
        # The servers decide when the launcher exits; preparation never does.
        self.assertIn('wait -n "$COMFY_PID" "$GRADIO_PID"', source)

    def test_cjk_fonts_install_in_background_and_foreground_setup_skips_them(self):
        source = (ROOT / "run_h3.sh").read_text(encoding="utf-8")
        bg_cmd = '"$PYTHON_BIN" -u "$SCRIPT_DIR/setup_h3.py" --cjk-font-only &'
        self.assertIn(bg_cmd, source)
        self.assertLess(source.index('[[ "$APP" == "workshop" ]] && run_workshop'), source.index(bg_cmd))
        self.assertLess(source.index(bg_cmd), source.index('running automatic setup'))

        lines = source.splitlines()
        setup_lines = [
            index for index, line in enumerate(lines)
            if '"$PYTHON_BIN"' in line and 'setup_h3.py"' in line and "--cjk-font-only" not in line
        ]
        self.assertEqual(len(setup_lines), 4)
        for index in setup_lines:
            # Handle multi-line setup_h3.py invocation (`--skip-env` form).
            block = "\n".join(lines[index:index + 4])
            self.assertIn("--skip-cjk-font", block)


if __name__ == "__main__":
    unittest.main()
