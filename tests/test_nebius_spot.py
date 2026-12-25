"""Offline checks for the temporary GPU selection policy."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch


vm = runpy.run_path(str(Path(__file__).resolve().parents[1] / ".agents/skills/nebius-vm/scripts/nebius_vm.py"))


def offer(name, price, region="eu"):
    return {"computeInstance": {"platform": name}, "region": region, "price": {"value": str(price)}}


class SpotTests(unittest.TestCase):
    def test_cheapest_per_family_and_inclusive_limits(self):
        rows = [offer("gpu-rtx6000", .8), offer("RTX PRO 6000", .6, "us"),
                offer("gpu-gh200", .1), offer("gpu-gb200", .2), offer("gpu-gb300", .3)]
        for gpu, cap in (("h100", 1), ("h200", 1), ("b200", 1.5), ("b300", 1.5)):
            self.assertNotIn(gpu, vm["spot_choices"](rows + [offer(gpu, cap + .001)]))
            rows.append(offer("gpu-" + gpu, cap))
            self.assertEqual(vm["spot_choices"](rows)[gpu]["price"], cap)
        self.assertEqual(vm["spot_choices"](rows)["rtx6000"], {"price": .6, "region": "us"})

    def test_default_pauses_before_creation_and_rechecks_accepted_price(self):
        def invoke(args, rows, message):
            with patch.dict(vm["cmd_create"].__globals__, {
                "load_env": lambda _: {"NEBIUS_SSH_PUBLIC_KEY_FILE": __file__},
                "get_auth_headers": lambda _: {},
                "list_region_projects": lambda _: {"eu": "project"},
                "fetch_spot_prices": lambda _: rows,
            }), patch("sys.argv", ["vm", "create", *args]), patch("requests.post") as post:
                with self.assertRaisesRegex(SystemExit, message):
                    vm["main"]()
                post.assert_not_called()

        invoke([], [offer("rtx6000", .5), offer("h100", 1)], "Choose a GPU")
        invoke(["--gpu", "b200", "--max-spot-price", "1.2"], [offer("b200", 1.3)], "No matching")
        invoke([], [offer("h200", 1.01)], "No matching")


class GenerationTests(unittest.TestCase):
    def setUp(self):
        mock_session = patch("requests.Session")
        session = mock_session.start()
        self.addCleanup(mock_session.stop)
        self.client = session.return_value.__enter__.return_value
        self.client.post.return_value.json.return_value = {"run": {"id": "new", "active": True}}

    def invoke(self, kind, *options):
        with patch("sys.argv", ["vm", "generate", "--url", "https://test.invalid", "--project", "Test",
                                "--kind", kind, "--poll-interval", "0", *options]):
            vm["main"]()

    def test_stale_missing_interrupted_and_failed_jobs_stop_before_subtitles(self):
        for run in (None, {"id": "old", "active": False, "status": "Scene 1 generated."},
                    {"id": "new", "active": False, "status": "Stopped after the current scene."},
                    {"id": "new", "active": False, "error": "failure"}):
            self.client.reset_mock()
            self.client.get.side_effect = [Mock(json=lambda: {"boards": [{"name": "Test", "id": "b"}]}),
                                           Mock(json=lambda: {"run": run})]
            with self.assertRaises(SystemExit):
                self.invoke("storyboard", "--subtitles")
            self.assertEqual(self.client.post.call_count, 1)

    def test_scoped_subtitles_and_matching_run(self):
        self.client.get.return_value.json.side_effect = [
            {"boards": [{"name": "Test", "id": "b"}]},
            {"run": {"id": "new", "active": True}},
            {"run": {"id": "new", "active": False, "status": "Scene 1 generated."}},
            {"run": {"id": "sub", "active": False, "status": "Subtitle analysis finished for the storyboard."}}]
        self.client.post.return_value.json.side_effect = [{"run": {"id": key}} for key in ("new", "sub")]
        self.invoke("storyboard", "--scene-id", "s", "--subtitles")
        self.assertEqual(self.client.post.call_args.kwargs["json"], {"force": False, "scene_id": "s"})

    def test_explicit_soundstage_steps(self):
        self.client.get.return_value.json.return_value = {"run": {"id": "new", "status": "Done.", "active": False}}
        self.invoke("soundstage", "--stages", "speech", "vfx_layers")
        self.assertEqual(self.client.post.call_args.kwargs["json"],
                         {"stages": ["speech", "vfx_layers"], "illustrate": False, "vfx_layers": True})
        self.invoke("soundstage", "--soundstage-action", "speak")
        self.assertEqual(self.client.post.call_args.kwargs["json"], {"action": "generate"})
