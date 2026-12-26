"""Tests for Track 4 Podcast background music, 4-model generation, user uploads, and shared Soundstage/Podcast music library."""

from __future__ import annotations

from dataclasses import replace
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio import background_music as bgm_store
from h3_app.audio import library as audio_library
from h3_app.audio import music as audio_music
from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import JOBS
from h3_app.podcast import post as podcast_post
from h3_app.podcast import schema as podcast_schema
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.soundstage.page import install_soundstage_page
from h3_ui.podcast import PodcastPageServices, install_podcast_page


def _make_runtime(root: Path) -> RuntimeConfig:
    return replace(
        RuntimeConfig.from_environment(root, {}),
        output_root=root / "comfy-output",
        outputs_dir=root / "outputs",
        thumbnail_root=root / "outputs" / ".gallery-thumbnails",
    )


def _tone_wav_bytes(seconds: float = 2.0, freq: float = 220.0, rate: int = 24000, amplitude: float = 0.25) -> bytes:
    t = np.linspace(0.0, seconds, int(round(seconds * rate)), endpoint=False, dtype=np.float32)
    wave = (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return pcm.encode_wav(wave, rate)


def _write_tone_wav(path: Path, seconds: float = 2.0, freq: float = 220.0, rate: int = 24000, amplitude: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_tone_wav_bytes(seconds=seconds, freq=freq, rate=rate, amplitude=amplitude))
    return path


class BackgroundMusicLibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = _make_runtime(self.root)
        self.env_patch = patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "workspace")})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_save_list_update_and_delete_background_music(self):
        clip = _write_tone_wav(self.root / "bed.wav", seconds=1.5)
        saved = audio_library.save_background_music(
            "Late Night Lo-Fi",
            clip,
            self.runtime,
            description="Warm Rhodes and soft bass",
            model="music",
            duration=35,
            source="generated",
        )
        self.assertEqual(saved.name, "Late Night Lo-Fi")
        self.assertEqual(saved.model, "music")
        self.assertEqual(saved.duration, 35.0)
        self.assertTrue(saved.audio.is_file())

        listed = audio_library.list_background_music(self.runtime)
        self.assertEqual([p.name for p in listed], ["Late Night Lo-Fi"])

        updated = audio_library.update_background_music(
            "Late Night Lo-Fi",
            "Midnight Rhodes Loop",
            "Updated mellow groove",
            self.runtime,
        )
        self.assertEqual(updated.name, "Midnight Rhodes Loop")
        self.assertEqual(updated.description, "Updated mellow groove")
        self.assertIsNone(audio_library.find_background_music("Late Night Lo-Fi", self.runtime))
        self.assertIsNotNone(audio_library.find_background_music("Midnight Rhodes Loop", self.runtime))

        # Collision with another existing preset is rejected.
        audio_library.save_background_music("Second Theme", clip, self.runtime, model="yue2")
        with self.assertRaises(H3Error):
            audio_library.update_background_music("Midnight Rhodes Loop", "Second Theme", "", self.runtime)

        audio_library.delete_background_music("Midnight Rhodes Loop", self.runtime)
        self.assertEqual([p.name for p in audio_library.list_background_music(self.runtime)], ["Second Theme"])

    def test_model_helpers_and_instrumental_cleaners(self):
        self.assertEqual(audio_music.normalize_music_model("MiniMax Music 3"), "music")
        self.assertEqual(audio_music.normalize_music_model("YuE2"), "yue2")
        self.assertEqual(audio_music.normalize_music_model("ACE Music V1 Flash"), "ace_music_flash")
        self.assertEqual(audio_music.normalize_music_model("ace-music-flash"), "ace_music_flash")
        self.assertEqual(audio_music.normalize_music_model("Stable Audio 3 Medium"), "stable_audio")
        self.assertEqual(audio_music.clamp_music_duration("stable_audio", 120), 47)
        self.assertEqual(audio_music.clamp_music_duration("music", 120), 120)
        self.assertEqual(audio_music.clamp_music_duration("ace_music_flash", 480), 480)
        self.assertEqual(audio_music.clamp_music_duration("ace_music_flash", 900), 600)

        yue_style = audio_music.clean_yue2_instrumental_style("ambient, female vocal, warm piano, choir, 86 bpm")
        self.assertIn("instrumental", yue_style.lower())
        self.assertIn("no vocals", yue_style.lower())
        self.assertNotIn("female vocal", yue_style.lower())
        self.assertNotIn("choir", yue_style.lower())
        self.assertIn("warm piano", yue_style.lower())

        sa_prompt = audio_music.clean_stable_audio_instrumental_prompt("Gentle electric piano and brushed drums")
        self.assertIn("no vocals", sa_prompt.lower())

        vals_m3 = audio_music.music3_job_values("Test caption", duration=40)
        self.assertEqual(vals_m3[1], "Test caption")
        self.assertEqual(vals_m3[3], 40)

        vals_yue = audio_music.yue2_job_values("instrumental, no vocals, ambient", duration=45)
        self.assertEqual(vals_yue[1], "instrumental, no vocals, ambient")
        self.assertEqual(vals_yue[5], 45)

        vals_ace = audio_music.ace_music_flash_job_values("Warm felt piano underscore", duration=50)
        self.assertEqual(vals_ace[1], "Warm felt piano underscore")
        self.assertEqual(vals_ace[5], 50)
        self.assertEqual(len(vals_ace), 22)


class PodcastTrack4AndCrossStudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = _make_runtime(self.root)
        self.env_patch = patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(self.root / "workspace")})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        self.store = WorkspaceStore(self.root / "workspace")
        JOBS.store = self.store
        self.music_out = _write_tone_wav(self.root / "gen_music3.wav", seconds=2.0, freq=220.0)
        self.yue2_out = _write_tone_wav(self.root / "gen_yue2.wav", seconds=2.0, freq=330.0)
        self.ace_out = _write_tone_wav(self.root / "gen_ace.wav", seconds=2.0, freq=385.0)
        self.sa_out = _write_tone_wav(self.root / "gen_sa.wav", seconds=2.0, freq=440.0)
        self.calls: list[tuple[str, object]] = []

        def fake_write_music3(prompt, *args, **kwargs):
            self.calls.append(("write_music3", prompt))
            return "Warm lo-fi Rhodes underscore, 88 BPM.", audio_music.INSTRUMENTAL_LYRICS, "Enhanced"

        def fake_gen_music3(*values):
            self.calls.append(("gen_music3", values))
            yield GenerationUpdate(str(self.music_out), "Music 3 done.")

        def fake_write_yue2(style, *args, **kwargs):
            self.calls.append(("write_yue2", style))
            return "ambient, electric piano, female vocal, 86 bpm", "[Intro]\n\n[Instrumental]\n\n[Outro]", "Enhanced"

        def fake_gen_yue2(*values):
            self.calls.append(("gen_yue2", values))
            yield GenerationUpdate(str(self.yue2_out), "YuE2 done.")

        def fake_write_ace(prompt, *args, **kwargs):
            self.calls.append(("write_ace_music_flash", prompt))
            return "Subtle ambient marimba and soft pad loop, 92 BPM.", audio_music.INSTRUMENTAL_LYRICS, "Enhanced"

        def fake_gen_ace(*values):
            self.calls.append(("gen_ace_music_flash", values))
            yield GenerationUpdate(str(self.ace_out), "ACE Music V1 Flash done.")

        self.music_handlers = SimpleNamespace(
            enhance_music3_prompt=fake_write_music3,
            generate_music3=fake_gen_music3,
        )
        self.yue2_handlers = SimpleNamespace(
            enhance_yue2_prompt=fake_write_yue2,
            generate_yue2=fake_gen_yue2,
        )
        self.ace_handlers = SimpleNamespace(
            enhance_ace_music_flash_prompt=fake_write_ace,
            generate_ace_music_flash=fake_gen_ace,
        )

        # Mount BOTH Podcast and Soundstage on the same FastAPI app to verify cross-studio library sharing.
        self.app = FastAPI()
        install_owner_cookie(self.app, self.store)

        self.podcast_services = PodcastPageServices(
            runtime=lambda: self.runtime,
            free_gpu=lambda: None,
            music_handlers=self.music_handlers,
            yue2_handlers=self.yue2_handlers,
            ace_music_flash_handlers=self.ace_handlers,
        )
        install_podcast_page(self.app, services=self.podcast_services)

        self.ss_output = self.root / "soundstage-out"
        self.ss_takes = self.root / "soundstage-takes"
        self.ss_actions = SimpleNamespace(
            generate_soundstage=lambda *a: iter(()),
            remix_soundstage=lambda *a: iter(()),
            regenerate_soundstage_line=lambda *a: iter(()),
        )
        install_soundstage_page(
            self.app,
            self.ss_actions,
            store=self.store,
            output_dir=self.ss_output,
            takes_dir=lambda: self.ss_takes,
            runtime_config=lambda: self.runtime,
            gpu=True,
            music=self.music_handlers,
            yue2=self.yue2_handlers,
            ace_music_flash=self.ace_handlers,
            free_gpu=lambda: None,
        )
        self.client = TestClient(self.app)

    def _ok(self, resp):
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _wait_podcast_run(self, run_id: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            data = self._ok(self.client.get(f"/podcast/api/runs/{run_id}"))
            run = data["run"]
            if not run["active"]:
                self.assertIsNone(run.get("error"), run.get("error"))
                return run
            time.sleep(0.03)
        self.fail("Podcast run did not finish in time.")

    def _wait_soundstage_run(self, name: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            run = self._ok(self.client.get("/soundstage/api/run", params={"name": name}))["run"]
            if run and not run["active"]:
                self.assertIsNone(run.get("error"), run.get("error"))
                return run
            time.sleep(0.03)
        self.fail("Soundstage run did not finish in time.")

    def _create_rendered_podcast(self) -> tuple[str, Path]:
        created = self._ok(self.client.post("/podcast/api/projects", json={"example": True}))
        pid = created["project"]["project_id"]
        st = podcast_schema.PodcastStore.for_runtime(self.runtime)
        pdir = st.project_dir(pid)
        proj = st.load(pid)
        # Keep just 1 chapter (4.0 s) with speech active in 0.4–1.6 s and silent in 1.6–4.0 s.
        sc = proj["scenes"][0]
        n = 4 * 24000
        t = np.linspace(0.0, 4.0, n, endpoint=False, dtype=np.float32)
        env_a = np.zeros(n, dtype=np.float32)
        env_a[int(0.4 * 24000):int(1.6 * 24000)] = 1.0
        sa = (0.3 * np.sin(2.0 * np.pi * 180.0 * t) * env_a).astype(np.float32)
        sb = (0.25 * np.sin(2.0 * np.pi * 260.0 * t) * env_a).astype(np.float32)
        pcm.write_wav(sa, 24000, pdir / sc["stems"]["host_a_wav"])
        pcm.write_wav(sb, 24000, pdir / sc["stems"]["host_b_wav"])
        sc["duration_samples"] = n
        proj["scenes"] = [sc]
        st.save(proj)
        return pid, pdir

    def test_podcast_generate_all_three_models_and_4bus_mix_export(self):
        pid, pdir = self._create_rendered_podcast()
        initial = self._ok(self.client.get(f"/podcast/api/project?id={pid}"))
        self.assertFalse(initial["project"]["music_bus"]["ducking"])
        self.assertEqual(initial["project"]["music_bus"]["gain_db"], -6.0)
        boot = self._ok(self.client.get("/podcast/api/boot"))
        model_ids = [m["id"] for m in boot["music_models"]]
        self.assertEqual(model_ids, ["music", "yue2", "ace_music_flash", "stable_audio"])
        self.assertTrue(all(m["available"] for m in boot["music_models"]))

        with (
            patch("h3_ui.podcast.music_routes.is_cpu_only", return_value=False),
            patch("h3_app.podcast.haru_serving.evict_haru_server", return_value=False),
            patch("h3_app.audio.music.write_stable_audio_music_prompt", return_value=("Warm ambient Rhodes pad, no vocals.", "ok")),
            patch("h3_app.stable_audio.generate_sound_reference", return_value=self.sa_out) as sa_mock,
        ):
            # 1) MiniMax Music 3
            res1 = self._ok(self.client.post(
                f"/podcast/api/project/music/generate?id={pid}",
                json={"model": "music", "duration_s": 30, "save_to_library": True, "save_name": "Ep14 Music3 Bed"},
            ))
            self._wait_podcast_run(res1["run"]["id"])
            proj1 = self._ok(self.client.get(f"/podcast/api/project?id={pid}"))
            self.assertTrue(proj1["music_ready"])
            self.assertTrue(proj1["project"]["music_bus"]["enabled"])
            self.assertEqual(proj1["project"]["music_bus"]["model"], "music")
            self.assertEqual(proj1["project"]["music_bus"]["preset_name"], "Ep14 Music3 Bed")

            # 2) YuE2
            res2 = self._ok(self.client.post(
                f"/podcast/api/project/music/generate?id={pid}",
                json={"model": "yue2", "duration_s": 25, "save_to_library": True, "save_name": "Ep14 YuE2 Bed"},
            ))
            self._wait_podcast_run(res2["run"]["id"])
            proj2 = self._ok(self.client.get(f"/podcast/api/project?id={pid}"))
            self.assertEqual(proj2["project"]["music_bus"]["model"], "yue2")
            self.assertIn("instrumental", proj2["project"]["music_bus"]["prompt"].lower())
            self.assertNotIn("female vocal", proj2["project"]["music_bus"]["prompt"].lower())

            # 3) ACE Music V1 Flash
            res_ace = self._ok(self.client.post(
                f"/podcast/api/project/music/generate?id={pid}",
                json={"model": "ace_music_flash", "duration_s": 45, "save_to_library": True, "save_name": "Ep14 ACE Bed"},
            ))
            self._wait_podcast_run(res_ace["run"]["id"])
            proj_ace = self._ok(self.client.get(f"/podcast/api/project?id={pid}"))
            self.assertEqual(proj_ace["project"]["music_bus"]["model"], "ace_music_flash")
            self.assertEqual(proj_ace["project"]["music_bus"]["preset_name"], "Ep14 ACE Bed")
            self.assertIn("purely instrumental", proj_ace["project"]["music_bus"]["prompt"].lower())

            # 4) Stable Audio 3 Medium
            res3 = self._ok(self.client.post(
                f"/podcast/api/project/music/generate?id={pid}",
                json={"model": "stable_audio", "duration_s": 40, "save_to_library": True, "save_name": "Ep14 SA3 Bed"},
            ))
            self._wait_podcast_run(res3["run"]["id"])
            sa_mock.assert_called_once()
            proj3 = self._ok(self.client.get(f"/podcast/api/project?id={pid}"))
            self.assertEqual(proj3["project"]["music_bus"]["model"], "stable_audio")

        # Build 4-bus mix & verify sample-locked Track 4 + ducking + zip export + audio routes.
        mixed = self._ok(self.client.post(
            f"/podcast/api/project/mix?id={pid}",
            json={
                "export_sample_rate": 32000,
                "music_bus": {"enabled": True, "ducking": True, "gain_db": 0.0, "pan": 0.0},
            },
        ))
        self.assertTrue(mixed["exports"]["track_4_music"])
        self.assertIn("4-bus", mixed["status"])

        t1 = pcm.load_audio_file(pdir / "export" / "track_1_host_a.wav", 32000, stereo=False)
        t4 = pcm.load_audio_file(pdir / "export" / "track_4_music.wav", 32000, stereo=True)
        self.assertEqual(len(t1), len(t4))
        # Verify ducking attenuated Track 4 during speech (0.7–1.4 s) vs quiet section (2.2–2.7 s before fade-out).
        rms_speech = float(np.sqrt(np.mean(t4[int(0.7 * 32000):int(1.4 * 32000)] ** 2)))
        rms_quiet = float(np.sqrt(np.mean(t4[int(2.2 * 32000):int(2.7 * 32000)] ** 2)))
        self.assertGreater(rms_quiet, rms_speech * 1.25)

        # Verify audio streaming endpoints for Track 4 and raw source.
        r_t4 = self.client.get(f"/podcast/api/project/audio/track_4_music?id={pid}&format=wav")
        self.assertEqual(r_t4.status_code, 200)
        r_src = self.client.get(f"/podcast/api/project/audio/music_source?id={pid}&format=wav")
        self.assertEqual(r_src.status_code, 200)

        # Verify export bundle zip contains track_4_music.wav and music/*.
        z_resp = self.client.get(f"/podcast/api/project/export.zip?id={pid}")
        self.assertEqual(z_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
            names = set(zf.namelist())
        self.assertIn("track_4_music.wav", names)
        self.assertTrue(any(n.startswith("music/") for n in names))

        # Verify all 4 generated presets are in the shared library.
        lib = self._ok(self.client.get("/podcast/api/music-library"))["music_library"]
        self.assertEqual({item["name"] for item in lib}, {"Ep14 Music3 Bed", "Ep14 YuE2 Bed", "Ep14 ACE Bed", "Ep14 SA3 Bed"})

        # Removing Track 4 clears track_4_music.wav and disables music_bus.
        removed = self._ok(self.client.delete(f"/podcast/api/project/music?id={pid}"))
        self.assertFalse(removed["music_ready"])
        self.assertFalse(removed["project"]["music_bus"]["enabled"])
        self.assertFalse(removed["exports"]["track_4_music"])

    def test_upload_and_cross_studio_sharing_between_podcast_and_soundstage(self):
        pid, _pdir = self._create_rendered_podcast()
        self.store.create_soundstage_project("Night Market", {
            "title": "Night Market",
            "text": "Mia: Rain on the neon awnings tonight.",
        })

        # 1) Upload a custom music track in Podcast & save to shared library.
        wav_bytes = _tone_wav_bytes(seconds=1.5, freq=310.0)
        up = self._ok(self.client.post(
            "/podcast/api/project/music/upload",
            data={"id": pid, "name": "Studio Theme", "description": "Uploaded cozy synth", "save_to_library": "true"},
            files={"file": ("theme.wav", wav_bytes, "audio/wav")},
        ))
        self.assertTrue(up["music_ready"])
        self.assertEqual(up["project"]["music_bus"]["model"], "upload")
        self.assertEqual(up["project"]["music_bus"]["preset_name"], "Studio Theme")

        # 2) Verify Soundstage sees "Studio Theme" in its Library manage API and can stream + apply it!
        ss_lib = self._ok(self.client.get("/soundstage/api/library/manage"))
        self.assertIn("Studio Theme", [m["name"] for m in ss_lib["music"]])
        ss_clip = self.client.get("/soundstage/api/library/clip", params={"kind": "music", "key": "Studio Theme"})
        self.assertEqual(ss_clip.status_code, 200)
        self.assertGreater(len(ss_clip.content), 44)

        applied_ss = self._ok(self.client.post(
            "/soundstage/api/project/music/apply",
            params={"name": "Night Market"},
            json={"preset_name": "Studio Theme"},
        ))
        self.assertTrue(applied_ss["background_music"])
        self.assertTrue(applied_ss["music_settings"]["music_enabled"])
        self.assertEqual(applied_ss["music_preset"], "Studio Theme")

        # 3) Upload a different track in Soundstage & save to shared library, then apply in Podcast!
        wav_bytes_2 = _tone_wav_bytes(seconds=1.5, freq=520.0)
        ss_up = self._ok(self.client.post(
            "/soundstage/api/project/music/upload",
            params={"name": "Night Market"},
            data={"music_name": "Neon Rain Bed", "description": "Soundstage upload", "save_to_library": "true"},
            files={"file": ("neon.wav", wav_bytes_2, "audio/wav")},
        ))
        self.assertTrue(ss_up["background_music"])
        self.assertEqual(ss_up["music_preset"], "Neon Rain Bed")

        # Rename it in Soundstage library & verify Podcast sees the renamed preset and applies it!
        self._ok(self.client.post(
            "/soundstage/api/library/music/update",
            json={"old_name": "Neon Rain Bed", "name": "Neon Rain v2", "description": "Refined loop", "project": "Night Market"},
        ))
        pod_lib = self._ok(self.client.get("/podcast/api/music-library"))["music_library"]
        self.assertIn("Neon Rain v2", [m["name"] for m in pod_lib])

        pod_applied = self._ok(self.client.post(
            f"/podcast/api/project/music/apply?id={pid}",
            json={"preset_name": "Neon Rain v2"},
        ))
        self.assertEqual(pod_applied["project"]["music_bus"]["preset_name"], "Neon Rain v2")
        self.assertTrue(pod_applied["project"]["music_bus"]["enabled"])

        # Delete it from Podcast library and verify it disappears from Soundstage library too.
        self._ok(self.client.post("/podcast/api/music-library/delete", json={"name": "Neon Rain v2"}))
        ss_lib_after = self._ok(self.client.get("/soundstage/api/library/manage"))
        self.assertNotIn("Neon Rain v2", [m["name"] for m in ss_lib_after["music"]])

    def test_soundstage_music_audition(self):
        self.store.create_soundstage_project("Takes", {"text": "A quiet harbor.", "sound_takes": 2})
        with (
            patch("h3_app.audio.music.write_stable_audio_music_prompt", return_value=("Soft cello", "ok")),
            patch("h3_app.stable_audio.generate_sound_reference", side_effect=[self.sa_out, self.ace_out]),
            patch("h3_app.audio.decision_qc.pick_best_sfx_take",
                  side_effect=lambda paths, **kw: (paths[1], {"winner": {"score": 89}, "all": [
                      {"variation": 2, "score": 89}, {"variation": 1, "score": 55}]})) as pick,
        ):
            self._ok(self.client.post("/soundstage/api/project/music", params={"name": "Takes"},
                                      json={"model": "stable_audio"}))
            run = self._wait_soundstage_run("Takes")
            self.assertIn("take 2 of 2", run["status"])
            self.assertTrue(pick.call_args.kwargs["music"])
            params = {"name": "Takes"}
            project = self._ok(self.client.get("/soundstage/api/project", params=params))
            first, second = project["music_takes"]
            self.assertEqual([first["score"], second["score"]], [55, 89])
            self.assertTrue(second["auto"] and second["active"])
            preview = self.client.get("/soundstage/api/project/take/audio",
                                      params={**params, "kind": "music", "slot": 0, "id": first["id"]})
            self.assertEqual(preview.content, self.sa_out.read_bytes())
            result = self._ok(self.client.post("/soundstage/api/project/music/take", params=params,
                                               json={"id": first["id"]}))
            self.assertTrue(result["music_takes"][0]["active"])
            self.assertTrue(result["music_takes"][1]["auto"])
            self.assertNotEqual(result["background_music_file"], project["background_music_file"])

    def test_soundstage_generate_with_yue2_and_stable_audio_and_save_preset(self):
        self.store.create_soundstage_project("Harbor Fog", {
            "title": "Harbor Fog",
            "text": "Lin: The lighthouse bell echoed over the empty pier.",
        })
        boot = self._ok(self.client.get("/soundstage/api/boot"))
        self.assertEqual([m["id"] for m in boot["music_models"]], ["music", "yue2", "ace_music_flash", "stable_audio"])

        # YuE2 in Soundstage
        self._ok(self.client.post(
            "/soundstage/api/project/music",
            params={"name": "Harbor Fog"},
            json={"model": "yue2"},
        ))
        self._wait_soundstage_run("Harbor Fog")
        proj_yue = self._ok(self.client.get("/soundstage/api/project", params={"name": "Harbor Fog"}))
        self.assertTrue(proj_yue["background_music"])
        self.assertEqual(proj_yue["music_model"], "yue2")

        # Save Soundstage generated track into shared library
        saved = self._ok(self.client.post(
            "/soundstage/api/project/music/save-preset",
            params={"name": "Harbor Fog"},
            json={"name": "Harbor Theme"},
        ))
        self.assertEqual(saved["saved"]["name"], "Harbor Theme")
        self.assertEqual(saved["saved"]["model"], "yue2")

        # ACE Music V1 Flash in Soundstage
        self._ok(self.client.post(
            "/soundstage/api/project/music",
            params={"name": "Harbor Fog"},
            json={"model": "ace_music_flash", "save_to_library": True, "save_name": "Harbor Fog ACE"},
        ))
        self._wait_soundstage_run("Harbor Fog")
        proj_ace = self._ok(self.client.get("/soundstage/api/project", params={"name": "Harbor Fog"}))
        self.assertEqual(proj_ace["music_model"], "ace_music_flash")
        self.assertEqual(proj_ace["music_preset"], "Harbor Fog ACE")
        self.assertIsNotNone(bgm_store.find_background_music("Harbor Fog ACE", self.runtime))

        # Stable Audio 3 Medium in Soundstage
        with (
            patch("h3_app.audio.music.write_stable_audio_music_prompt", return_value=("Misty cello underscore, no vocals.", "ok")),
            patch("h3_app.stable_audio.generate_sound_reference", return_value=self.sa_out) as sa_mock,
        ):
            self._ok(self.client.post(
                "/soundstage/api/project/music",
                params={"name": "Harbor Fog"},
                json={"model": "stable_audio", "save_to_library": True, "save_name": "Harbor Fog SA3"},
            ))
            self._wait_soundstage_run("Harbor Fog")
            sa_mock.assert_called_once()
        proj_sa = self._ok(self.client.get("/soundstage/api/project", params={"name": "Harbor Fog"}))
        self.assertEqual(proj_sa["music_model"], "stable_audio")
        self.assertEqual(proj_sa["music_preset"], "Harbor Fog SA3")
        self.assertIsNotNone(bgm_store.find_background_music("Harbor Fog SA3", self.runtime))

    def test_podcast_project_transfer_preserves_track4_music(self):
        from h3_app.project_transfer import export_project_archive, import_project_archive

        pid, _pdir = self._create_rendered_podcast()
        wav_bytes = _tone_wav_bytes(seconds=1.0, freq=260.0)
        self._ok(self.client.post(
            "/podcast/api/project/music/upload",
            data={"id": pid, "name": "Transfer Bed", "save_to_library": "false"},
            files={"file": ("bed.wav", wav_bytes, "audio/wav")},
        ))

        archive = self.root / "transfer.zip"
        export_project_archive("podcast", pid, archive, store=self.store, runtime=self.runtime)

        # Import into a fresh workspace runtime and verify music/ file + music_bus survived.
        dest_root = self.root / "dest"
        dest_runtime = _make_runtime(dest_root)
        with patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(dest_root / "workspace")}):
            dest_ws_store = WorkspaceStore(dest_root / "workspace")
            res = import_project_archive(archive, store=dest_ws_store, runtime=dest_runtime, conflict="rename")
            dest_store = podcast_schema.PodcastStore.for_runtime(dest_runtime)
            imported = dest_store.load(res["target_id"])
            imported_dir = dest_store.project_dir(res["target_id"])
            self.assertTrue(imported["music_bus"]["enabled"])
            self.assertTrue((imported_dir / imported["music_bus"]["file"]).is_file())

    def test_ace_music_flash_generation_services_path_in_podcast_and_soundstage(self):
        """Production bootstrap wires ACE Music V1 Flash via generation_services (no legacy handler)."""
        app = FastAPI()
        install_owner_cookie(app, self.store)
        seen_requests: list[tuple[object, object]] = []

        def fake_generate_ace(request, services, runtime, **kwargs):
            seen_requests.append((request, services))
            yield GenerationUpdate(str(self.ace_out), "ACE Music V1 Flash done.")

        sentinel_services = SimpleNamespace(tag="gen_services")
        install_podcast_page(
            app,
            services=PodcastPageServices(
                runtime=lambda: self.runtime,
                free_gpu=lambda: None,
                music_handlers=self.music_handlers,
                yue2_handlers=self.yue2_handlers,
                generation_services=lambda: sentinel_services,
            ),
        )
        install_soundstage_page(
            app,
            self.ss_actions,
            store=self.store,
            output_dir=self.ss_output,
            takes_dir=lambda: self.ss_takes,
            runtime_config=lambda: self.runtime,
            gpu=True,
            music=self.music_handlers,
            yue2=self.yue2_handlers,
            generation_services=lambda: sentinel_services,
            free_gpu=lambda: None,
        )
        client = TestClient(app)

        pod_boot = client.get("/podcast/api/boot").json()
        ss_boot = client.get("/soundstage/api/boot").json()
        self.assertTrue(next(m for m in pod_boot["music_models"] if m["id"] == "ace_music_flash")["available"])
        self.assertTrue(next(m for m in ss_boot["music_models"] if m["id"] == "ace_music_flash")["available"])

        pid, _ = self._create_rendered_podcast()
        self.store.create_soundstage_project("Lantern Street", {
            "title": "Lantern Street",
            "text": "Ken: Soft rain fell across the paper lanterns.",
        })
        with (
            patch("h3_ui.podcast.music_routes.is_cpu_only", return_value=False),
            patch("h3_app.podcast.haru_serving.evict_haru_server", return_value=False),
            patch("h3_app.prompt_writers.song.enhance_ace_music_flash_prompt",
                  return_value=("Gentle felt piano underscore, 84 BPM.", audio_music.INSTRUMENTAL_LYRICS, "Enhanced")),
            patch("h3_app.generation.ace_music_flash.generate_ace_music_flash", side_effect=fake_generate_ace),
        ):
            res_pod = client.post(
                f"/podcast/api/project/music/generate?id={pid}",
                json={"model": "ace_music_flash", "duration_s": 35},
            )
            self.assertEqual(res_pod.status_code, 200, res_pod.text)
            run_id = res_pod.json()["run"]["id"]
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                run = client.get(f"/podcast/api/runs/{run_id}").json()["run"]
                if not run["active"]:
                    self.assertIsNone(run.get("error"), run.get("error"))
                    break
                time.sleep(0.03)

            res_ss = client.post(
                "/soundstage/api/project/music",
                params={"name": "Lantern Street"},
                json={"model": "ace_music_flash"},
            )
            self.assertEqual(res_ss.status_code, 200, res_ss.text)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                run = client.get("/soundstage/api/run", params={"name": "Lantern Street"}).json()["run"]
                if run and not run["active"]:
                    self.assertIsNone(run.get("error"), run.get("error"))
                    break
                time.sleep(0.03)

        self.assertEqual(len(seen_requests), 2)
        for req, svcs in seen_requests:
            self.assertIs(svcs, sentinel_services)
            self.assertIn("purely instrumental", req.caption.lower())
            self.assertEqual(req.max_duration, 35)


if __name__ == "__main__":
    unittest.main()
