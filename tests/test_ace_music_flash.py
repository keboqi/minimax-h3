"""Unit and API tests for ACE Music V1 Flash workflow, generation, and Song/Audio integration."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.capabilities import engines_for_task
from h3_app.catalog import ACE_MUSIC_FLASH_DEFAULTS
from h3_app.config import RuntimeConfig
from h3_app.generation.ace_music_flash import generate_ace_music_flash
from h3_app.generation.requests import AceMusicFlashRequest
from h3_app.generation.services import (
    ExecutionServices,
    GenerationServices,
    MediaServices,
    ModelsServices,
    PolicyServices,
    WorkflowsServices,
)
from h3_app.jobs import JOBS
from h3_app.provenance import read_score
from h3_app.status import node_stage
from h3_app.workflows.ace_music_flash import (
    build_ace_music_flash_graph,
    planned_score,
    required_ace_music_flash_nodes,
)
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_models import (
    ACE_MUSIC_FLASH_MODEL_KEYS,
    DEFAULT_ACE_MUSIC_FLASH_MODEL,
    MODEL_SPECS,
    PRELOAD_MODEL_KEYS,
)
from h3_ui.engine_readiness import song_issue
from h3_ui.job_bindings import owned_generation
from h3_ui.page_fields import FieldSpec
from h3_ui.song.page import (
    JOB_ORDER,
    SongPageServices,
    SongPageState,
    ace_music_flash_fields,
    install_song_page,
)


def _sample_request(**overrides) -> AceMusicFlashRequest:
    base = dict(
        model_choice=DEFAULT_ACE_MUSIC_FLASH_MODEL,
        caption="Bright Japanese anime opening theme, 172 BPM, clear female vocal, twin guitars",
        lyrics="[Verse]\nRunning through the neon rain",
        abc="",
        mode="abc",
        max_duration=60.0,
        seed=42,
        steps=15,
        cfg=1.0,
        loop_depth=2,
        temperature=1.0,
        top_p=0.95,
        top_k=100,
        repetition_penalty=1.2,
        penalty_window=50,
        max_abc_tokens=8192,
        abc_temperature=0.7,
        abc_top_p=0.9,
        abc_top_k=30,
        abc_repetition_penalty=1.005,
        abc_penalty_window=100,
        tiled_decode=True,
    )
    base.update(overrides)
    return AceMusicFlashRequest(**base)


class AceMusicFlashWorkflowTests(unittest.TestCase):
    def test_catalog_entry_is_lazy_and_matches_comfy_org_checkpoint(self):
        spec = MODEL_SPECS["ace_music_flash_int8"]
        self.assertEqual(spec.repo_id, "Comfy-Org/ACE-Music-V1-Flash")
        self.assertEqual(spec.folder, "checkpoints")
        self.assertEqual(spec.local_name, "ace_music_v1_flash_int8_convrot.safetensors")
        self.assertTrue(set(ACE_MUSIC_FLASH_MODEL_KEYS).isdisjoint(PRELOAD_MODEL_KEYS))
        self.assertIn("ace_music_flash", {e.id for e in engines_for_task("Audio / Music")})

    def test_graph_with_auto_abc_wires_plan_and_preview_any(self):
        graph = build_ace_music_flash_graph(
            model_choice=DEFAULT_ACE_MUSIC_FLASH_MODEL,
            caption="Warm jazz piano, brushed drums",
            lyrics="",
            abc="",
            mode="abc",
            max_duration=45,
            seed=7,
            steps=15,
            cfg=1.0,
            loop_depth=3,
            temperature=1.0,
            top_p=0.95,
            top_k=100,
            repetition_penalty=1.2,
            penalty_window=50,
            max_abc_tokens=8192,
            abc_temperature=0.7,
            abc_top_p=0.9,
            abc_top_k=30,
            abc_repetition_penalty=1.005,
            abc_penalty_window=100,
            tiled_decode=True,
        )
        classes = {node["class_type"] for node in graph.values()}
        self.assertTrue(required_ace_music_flash_nodes(tiled_decode=True, generate_abc=True) <= classes)

        abc_id, abc_node = next((nid, n) for nid, n in graph.items() if n["class_type"] == "AceMusicFlashGenerateABC")
        enc_node = next(n for n in graph.values() if n["class_type"] == "TextEncodeAceMusicFlash")
        sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")

        self.assertEqual(abc_node["inputs"]["loop_depth"], 3)
        self.assertEqual(enc_node["inputs"]["plan_mode"], "use supplied plan")
        self.assertEqual(enc_node["inputs"]["plan_mode.plan"], [abc_id, 1])
        self.assertEqual(enc_node["inputs"]["abc"], [abc_id, 0])
        self.assertEqual(enc_node["inputs"]["loop_depth"], 3)
        self.assertEqual(sampler["inputs"]["sampler_name"], "ab3")
        self.assertEqual(sampler["inputs"]["scheduler"], "simple")
        self.assertEqual(sampler["inputs"]["steps"], 15)

        preview_id = next(nid for nid, n in graph.items() if n["class_type"] == "PreviewAny")
        self.assertEqual(
            planned_score(graph, {"outputs": {preview_id: {"text": ["X:1\nK:C\nCDEF|"]}}}),
            "X:1\nK:C\nCDEF|",
        )

    def test_graph_without_abc_or_with_supplied_abc_skips_abc_node(self):
        off_graph = build_ace_music_flash_graph(
            model_choice=DEFAULT_ACE_MUSIC_FLASH_MODEL,
            caption="Ambient synth pad",
            lyrics="",
            abc="X:1\nK:C\nCDEF|",
            mode="off",
            max_duration=30,
            seed=1,
            steps=15,
            cfg=1.0,
            loop_depth=2,
            temperature=1.0,
            top_p=0.95,
            top_k=100,
            repetition_penalty=1.2,
            penalty_window=50,
            max_abc_tokens=8192,
            abc_temperature=0.7,
            abc_top_p=0.9,
            abc_top_k=30,
            abc_repetition_penalty=1.005,
            abc_penalty_window=100,
            tiled_decode=False,
        )
        classes = {node["class_type"] for node in off_graph.values()}
        self.assertNotIn("AceMusicFlashGenerateABC", classes)
        self.assertIn("VAEDecodeAudio", classes)
        enc = next(n for n in off_graph.values() if n["class_type"] == "TextEncodeAceMusicFlash")
        self.assertFalse(enc["inputs"]["use_abc"])
        self.assertEqual(enc["inputs"]["abc"], "")

        supplied_graph = build_ace_music_flash_graph(
            model_choice=DEFAULT_ACE_MUSIC_FLASH_MODEL,
            caption="Ambient synth pad",
            lyrics="",
            abc="X:1\nK:C\nCDEF|",
            mode="abc",
            max_duration=30,
            seed=1,
            steps=15,
            cfg=1.0,
            loop_depth=2,
            temperature=1.0,
            top_p=0.95,
            top_k=100,
            repetition_penalty=1.2,
            penalty_window=50,
            max_abc_tokens=8192,
            abc_temperature=0.7,
            abc_top_p=0.9,
            abc_top_k=30,
            abc_repetition_penalty=1.005,
            abc_penalty_window=100,
            tiled_decode=True,
        )
        self.assertNotIn("AceMusicFlashGenerateABC", {n["class_type"] for n in supplied_graph.values()})
        enc2 = next(n for n in supplied_graph.values() if n["class_type"] == "TextEncodeAceMusicFlash")
        self.assertTrue(enc2["inputs"]["use_abc"])
        self.assertEqual(enc2["inputs"]["abc"], "X:1\nK:C\nCDEF|")

    def test_status_labels_and_readiness(self):
        classes = {"TextEncodeAceMusicFlash", "KSampler"}
        self.assertEqual(node_stage("AceMusicFlashGenerateABC", classes), "Composing ACE Music V1 Flash score")
        self.assertEqual(node_stage("TextEncodeAceMusicFlash", classes), "Generating ACE Music V1 Flash tokens")
        self.assertEqual(node_stage("KSampler", classes), "Generating ACE Music V1 Flash audio")
        # Empty lyrics is valid (instrumental) as long as caption is present.
        self.assertEqual(song_issue("ace_music_flash", "Warm lo-fi piano", ""), "")
        self.assertIn("Describe your song", song_issue("ace_music_flash", "", ""))


class AceMusicFlashGenerationTests(unittest.TestCase):
    def _make_services(self, out_path: Path, *, available_nodes: set[str]):
        submitted: list[dict] = []

        def submit_prompt(graph, _client_id):
            submitted.append(graph)
            return "prompt-ace-1"

        def wait_for_history(_prompt_id):
            preview_id = next(
                (nid for nid, n in submitted[-1].items() if n["class_type"] == "PreviewAny"),
                None,
            )
            return {"outputs": {preview_id: {"text": ["X:1\nM:4/4\nK:Am\nA2B2c2d2|"]}}} if preview_id else {}

        models = Mock()
        models.missing_ace_music_flash_model_names.return_value = []
        models.ensure_ace_music_flash_models.return_value = True
        models.unload_prompt_rewriter.return_value = None

        execution = Mock()
        execution.object_info.return_value = {name: {} for name in available_nodes}
        execution.submit_prompt.side_effect = submit_prompt
        execution.poll_comfy_progress.return_value = iter([("Generating ACE Music V1 Flash audio", 6, 8, 15, 15)])
        execution.wait_for_history.side_effect = wait_for_history

        media = Mock()
        media.resolve_audio_output.return_value = out_path

        policy = Mock()
        workflows = Mock()
        return GenerationServices(workflows=workflows, models=models, execution=execution, media=media, policy=policy), submitted

    def test_generate_saves_audio_and_planned_score(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / "ace_music_flash_00001.mp3"
            out_path.write_bytes(b"ID3test")
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "out"),
            })
            nodes = required_ace_music_flash_nodes(tiled_decode=True, generate_abc=True)
            services, submitted = self._make_services(out_path, available_nodes=nodes)
            updates = list(generate_ace_music_flash(_sample_request(), services, runtime))
            self.assertEqual(updates[-1].output, str(out_path))
            self.assertIn("ACE Music V1 Flash completed", updates[-1].status)
            self.assertEqual(len(submitted), 1)
            self.assertEqual(read_score(out_path), "X:1\nM:4/4\nK:Am\nA2B2c2d2|")

    def test_generate_reports_missing_nodes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / "unused.mp3"
            runtime = RuntimeConfig.from_environment(Path(__file__).resolve().parents[1], {
                "COMFY_DIR": str(root / "comfy"),
                "GRADIO_OUTPUT_DIR": str(root / "out"),
            })
            services, _ = self._make_services(out_path, available_nodes={"CheckpointLoaderSimple"})
            updates = list(generate_ace_music_flash(_sample_request(), services, runtime))
            self.assertIsNone(updates[-1].output)
            self.assertIn("TextEncodeAceMusicFlash", updates[-1].status)


class AceMusicFlashSongApiTests(unittest.TestCase):
    def test_song_api_supports_ace_music_flash_draft_settings_generate_and_score_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_store = JOBS.store
            JOBS.store = WorkspaceStore(root / "state")
            self.addCleanup(setattr, JOBS, "store", prev_store)

            generated: list[dict] = []

            def fake_generate(*values):
                generated.append(dict(zip(JOB_ORDER["ace_music_flash"], values, strict=True)))
                target = root / "out" / f"ace_music_flash_{len(generated)}.mp3"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ID3test")
                yield {"__type__": "update"}, "Generating ACE Music V1 Flash audio"
                yield str(target), "Done"

            prev_cb = JOBS.callbacks.get("ace_music_flash")
            JOBS.callbacks["ace_music_flash"] = owned_generation(
                fake_generate, "ace_music_flash", input_names=JOB_ORDER["ace_music_flash"],
            )
            self.addCleanup(
                lambda: JOBS.callbacks.update({"ace_music_flash": prev_cb})
                if prev_cb is not None
                else JOBS.callbacks.pop("ace_music_flash", None)
            )

            # Minimal fields for music/yue2 plus full native fields for ace_music_flash.
            fields: dict[str, FieldSpec] = dict(ace_music_flash_fields())
            for eng in ("music", "yue2"):
                fields[f"{eng}__seed"] = FieldSpec("int", "Seed", -1)
                fields[f"{eng}__duration"] = FieldSpec("int", "Duration", 120, minimum=1, maximum=300)
                fields[f"{eng}__vocals"] = FieldSpec("choice", "Vocals", "Auto", (("Auto", "Auto"),))
                fields[f"{eng}__language"] = FieldSpec("choice", "Language", "Auto", (("Auto", "Auto"),))
                fields[f"{eng}__use"] = FieldSpec("choice", "Use", "Auto", (("Auto", "Auto"),))
                fields[f"{eng}__lyrics_policy"] = FieldSpec("choice", "Policy", "Keep my lyrics", (("Keep my lyrics", "Keep my lyrics"),))
                if eng == "yue2":
                    fields[f"{eng}__mode"] = FieldSpec("choice", "Mode", "full", (("Full", "full"), ("Off", "off")))

            state = SongPageState(
                SongPageServices(
                    root=lambda: root / "pages",
                    fields=fields,
                    enhance={
                        "music": lambda *a: ("c", "l", "ok"),
                        "yue2": lambda *a: ("s", "l", "ok"),
                        "ace_music_flash": lambda *a: ("Warm anime rock", "[Chorus]\nFly high", "Draft ready."),
                    },
                    take_facts={
                        "music": lambda _p: {"seed": 1, "seconds": 30},
                        "yue2": lambda _p: {"seed": 2, "seconds": 30},
                        "ace_music_flash": lambda _p: {"seed": 42, "seconds": 61, "score": "X:1\nK:G\nGABc|"},
                    },
                )
            )
            app = FastAPI()
            install_owner_cookie(app, JOBS.store)
            install_song_page(app, state)
            client = TestClient(app)

            boot = client.get("/song/api/boot").json()
            self.assertEqual([e["id"] for e in boot["engines"]], ["music", "yue2", "ace_music_flash"])
            self.assertEqual(len(boot["starters"]["ace_music_flash"]), 3)
            self.assertEqual(boot["durations"]["ace_music_flash"][-1], [300, "5 min"])

            switched = client.post(
                "/song/api/settings", json={"action": "engine", "changes": {"engine": "ace_music_flash"}}
            ).json()["state"]
            self.assertEqual(switched["engine"], "ace_music_flash")
            self.assertEqual(switched["brief"]["duration"]["maximum"], 600)
            self.assertEqual(switched["brief"]["mode"]["value"], ACE_MUSIC_FLASH_DEFAULTS["mode"])

            bad = client.post("/song/api/settings", json={"changes": {"ace_music_flash__duration": 601}})
            self.assertEqual(bad.status_code, 400)

            edited = client.post(
                "/song/api/draft",
                json={"engine": "ace_music_flash", "changes": {"description": "Warm synthwave instrumental"}},
            ).json()["state"]
            self.assertTrue(edited["readiness"]["ready"])

            client.post("/song/api/generate")
            for _ in range(100):
                polled = client.get("/song/api/run?state=true").json()
                if not polled["runs"]["generate"]["active"]:
                    break
                time.sleep(0.02)
            self.assertEqual(len(generated), 1)
            self.assertEqual(generated[0]["caption"], "Warm synthwave instrumental")
            self.assertEqual(generated[0]["loop_depth"], 2)
            self.assertEqual(polled["state"]["takes"]["last_score"], "X:1\nK:G\nGABc|")

            reused = client.post("/song/api/takes/reuse-score", json={"index": "latest"}).json()["state"]
            self.assertEqual(reused["draft"]["abc"], "X:1\nK:G\nGABc|")
            self.assertEqual(reused["brief"]["mode"]["value"], "abc")


if __name__ == "__main__":
    unittest.main()
