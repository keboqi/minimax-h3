"""Offline checks for the modal-studio skill CLI."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch


ms = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / ".agents/skills/modal-studio/scripts/modal_studio.py")
)


class UrlAndHeaderTests(unittest.TestCase):
    def test_fixed_format_urls_from_modal_profile(self):
        info = ms["format_modal_urls"]({"MODAL_PROFILE": "ExampleProfile"})
        self.assertEqual(info["profile"], "ExampleProfile")
        self.assertEqual(info["studioApp"], "minimax-h3")
        self.assertEqual(info["studioUrl"], "https://exampleprofile--h3.modal.run")
        self.assertEqual(info["workshopApp"], "minimax-h3-workshop")
        self.assertEqual(info["workshopUrl"], "https://exampleprofile--workshop-cpu.modal.run")

    def test_custom_labels_and_missing_profile(self):
        info = ms["format_modal_urls"]({
            "MODAL_PROFILE": "team-a",
            "H3_MODAL_STUDIO_LABEL": "studio-gpu",
            "H3_MODAL_WORKSHOP_LABEL": "ws-cpu",
        })
        self.assertEqual(info["studioUrl"], "https://team-a--studio-gpu.modal.run")
        self.assertEqual(info["workshopUrl"], "https://team-a--ws-cpu.modal.run")
        with self.assertRaises(SystemExit):
            ms["format_modal_urls"]({})

    def test_auth_headers_from_env(self):
        headers = ms["_auth_headers"]({
            "H3_WORKSHOP_API_KEY": "k1",
            "MODAL_KEY": "mk",
            "MODAL_SECRET": "ms",
        })
        self.assertEqual(headers, {"X-API-Key": "k1", "Modal-Key": "mk", "Modal-Secret": "ms"})
        self.assertEqual(ms["_auth_headers"]({}), {})


class WakeAndGenerationTests(unittest.TestCase):
    def setUp(self):
        mock_session = patch("requests.Session")
        session = mock_session.start()
        self.addCleanup(mock_session.stop)
        self.client = session.return_value.__enter__.return_value
        self.client.post.return_value.json.return_value = {"run": {"id": "new", "active": True}}

    def invoke(self, kind, *options):
        with patch.dict(ms["cmd_generate"].__globals__, {
            "load_env": lambda _: {"MODAL_PROFILE": "demo"},
        }), patch("sys.argv", [
            "ms", "generate", "--project", "Test", "--kind", kind,
            "--poll-interval", "0", *options,
        ]):
            ms["main"]()

    def test_wait_for_studio_ready_retries_transient_cold_start(self):
        boot_503 = Mock(status_code=503)
        boot_200 = Mock(status_code=200, json=lambda: {"boards": []})
        self.client.get.side_effect = [boot_503, boot_200]
        res = ms["wait_for_studio_ready"](
            self.client, "https://demo--h3.modal.run", headers={}, timeout=10, poll_interval=0
        )
        self.assertEqual(res["boot"], {"boards": []})
        self.assertEqual(self.client.get.call_count, 2)

    def test_stale_missing_interrupted_and_failed_jobs_stop_before_subtitles(self):
        for run in (
            None,
            {"id": "old", "active": False, "status": "Scene 1 generated."},
            {"id": "new", "active": False, "status": "Stopped after the current scene."},
            {"id": "new", "active": False, "error": "failure"},
        ):
            self.client.reset_mock()
            self.client.get.side_effect = [
                Mock(status_code=200, json=lambda: {"boards": [{"name": "Test", "id": "b"}]}),
                Mock(status_code=200, json=lambda: {"run": run}),
            ]
            with self.assertRaises(SystemExit):
                self.invoke("storyboard", "--subtitles")
            self.assertEqual(self.client.post.call_count, 1)

    def test_scoped_subtitles_and_default_modal_url(self):
        self.client.get.side_effect = [
            Mock(status_code=200, json=lambda: {"boards": [{"name": "Test", "id": "b"}]}),
            Mock(status_code=200, json=lambda: {"run": {"id": "new", "active": True}}),
            Mock(status_code=200, json=lambda: {"run": {"id": "new", "active": False, "status": "Scene 1 generated."}}),
            Mock(status_code=200, json=lambda: {"run": {"id": "sub", "active": False, "status": "Subtitle analysis finished for the storyboard."}}),
        ]
        self.client.post.return_value.json.side_effect = [{"run": {"id": key}} for key in ("new", "sub")]
        self.invoke("storyboard", "--scene-id", "s", "--subtitles")
        self.assertEqual(
            self.client.post.call_args_list[0].args[0],
            "https://demo--h3.modal.run/storyboard/api/boards/b/generate",
        )
        self.assertEqual(self.client.post.call_args.kwargs["json"], {"force": False, "scene_id": "s"})

    def test_explicit_soundstage_steps(self):
        self.client.get.side_effect = [
            Mock(status_code=200, json=lambda: {"boards": []}),
            Mock(status_code=200, json=lambda: {"run": {"id": "new", "status": "Done.", "active": False}}),
            Mock(status_code=200, json=lambda: {"boards": []}),
            Mock(status_code=200, json=lambda: {"run": {"id": "new", "status": "Done.", "active": False}}),
        ]
        self.invoke("soundstage", "--stages", "speech", "vfx_layers")
        self.assertEqual(
            self.client.post.call_args.kwargs["json"],
            {"stages": ["speech", "vfx_layers"], "illustrate": False, "vfx_layers": True},
        )
        self.invoke("soundstage", "--soundstage-action", "speak")
        self.assertEqual(self.client.post.call_args.kwargs["json"], {"action": "generate"})


class ContainerStopTests(unittest.TestCase):
    def test_stop_targets_only_studio_app_and_confirms_exit(self):
        calls = []

        def fake_cli(args, env, profile):
            calls.append((profile, args))
            if args[:2] == ["container", "list"]:
                if len(calls) == 1:
                    return (
                        '[{"container_id": "ta-studio", "app_name": "minimax-h3"},'
                        ' {"container_id": "ta-ws", "app_name": "minimax-h3-workshop"}]'
                    )
                return '[{"container_id": "ta-ws", "app_name": "minimax-h3-workshop"}]'
            return ""

        with patch.dict(ms["cmd_stop"].__globals__, {
            "load_env": lambda _: {"MODAL_PROFILE": "demo"},
            "_run_modal_cli": fake_cli,
        }), patch("sys.argv", ["ms", "stop"]):
            ms["main"]()

        self.assertEqual(calls[0], ("demo", ["container", "list", "--json"]))
        self.assertEqual(calls[1], ("demo", ["container", "stop", "ta-studio", "--yes"]))
        self.assertEqual(calls[2], ("demo", ["container", "list", "--json"]))


if __name__ == "__main__":
    unittest.main()
