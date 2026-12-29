"""Tests for production-level Dubbing workflow & interactive UI APIs."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
import wave

import numpy as np

from h3_app.audio.pcm import encode_wav
from h3_app.dubbing import pipeline, segments as segment_tools, session as sessions
from h3_app.dubbing.results import Player, player_folder, save_player
from h3_app.provenance import read_snapshot, write_snapshot
from h3_ui.dubbing.page_payloads import _progress_from_status
from tests.test_dub_page import API, PageTests


def _make_wav_bytes(seconds: float = 4.0, freq: float = 440.0, rate: int = 24000) -> bytes:
    t = np.arange(int(round(seconds * rate)), dtype=np.float32) / rate
    samples = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return encode_wav(samples, rate)


class DubbingProductionWorkflowTests(PageTests):
    gpu = True

    def _session_with_audio(self, lines: list[dict], *, seconds: float = 5.0, **data) -> sessions.Session:
        wav_bytes = _make_wav_bytes(seconds=seconds)
        self.media.write_bytes(wav_bytes)
        created = sessions.create(self.runtime, self.media, video=False)
        audio_path = created.root / "audio.wav"
        audio_path.write_bytes(wav_bytes)
        created.set_file("audio", audio_path)
        created.data["duration"] = seconds
        created.data.update(data)
        created.segments = lines
        created.save()
        return created

    def test_srt_vtt_csv_roundtrip_and_import_export_routes(self):
        srt_text = (
            "1\n"
            "00:00:00,500 --> 00:00:02,000\n"
            "[Alice] Hello world!\n\n"
            "2\n"
            "00:00:02,400 --> 00:00:04,100\n"
            "Bob: Nice to meet you.\n"
        )
        parsed = segment_tools.parse_srt_or_vtt(srt_text)
        self.assertEqual(len(parsed), 2)
        self.assertEqual((parsed[0]["speaker"], parsed[0]["source"]), ("Alice", "Hello world!"))
        self.assertEqual((parsed[1]["speaker"], parsed[1]["source"]), ("Bob", "Nice to meet you."))

        vtt_text = (
            "WEBVTT\n\n"
            "00:00.200 --> 00:01.800\n"
            "<v Narrator>Welcome back.</v>\n"
        )
        vtt_parsed = segment_tools.parse_srt_or_vtt(vtt_text)
        self.assertEqual((vtt_parsed[0]["speaker"], vtt_parsed[0]["source"]), ("Narrator", "Welcome back."))

        created = self._session_with_audio([
            {"start": 0.5, "end": 2.0, "speaker": "Alice", "source": "Hello world!", "translation": "Bonjour !"},
            {"start": 2.4, "end": 4.1, "speaker": "Bob", "source": "Nice to meet you.", "translation": "Enchanté."},
        ], name="DemoClip")

        # Export CSV, Bilingual SRT, and Translated SRT
        csv_res = self.client.get(f"{API}/lines/export", params={"session": created.id, "format": "csv"})
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("Alice", csv_res.text)
        self.assertIn("Bonjour !", csv_res.text)

        bi_res = self.client.get(f"{API}/lines/export", params={"session": created.id, "format": "srt_bilingual"})
        self.assertEqual(bi_res.status_code, 200)
        self.assertIn("Bonjour !\nHello world!", bi_res.text)

        # Match external translated SRT back onto existing timestamps without losing speakers or source text
        ext_translated_srt = (
            "1\n00:00:00,520 --> 00:00:01,950\nSalut tout le monde !\n\n"
            "2\n00:00:02,450 --> 00:00:04,050\nRavi de vous rencontrer.\n"
        )
        imp_res = self.client.post(
            f"{API}/lines/import",
            data={"session": created.id, "mode": "translations", "lite": "true"},
            files={"file": ("french.srt", ext_translated_srt.encode("utf-8"), "text/plain")},
        )
        self.assertEqual(imp_res.status_code, 200, imp_res.text)
        board_lines = imp_res.json()["board"]["lines"]
        self.assertEqual([ln["translation"] for ln in board_lines], ["Salut tout le monde !", "Ravi de vous rencontrer."])
        self.assertEqual([ln["speakerId"] for ln in board_lines], ["Alice", "Bob"])
        self.assertEqual([ln["source"] for ln in board_lines], ["Hello world!", "Nice to meet you."])

        # Bootstrap a brand-new session directly from source media + SRT on CPU
        if shutil.which("ffmpeg"):
            boot_res = self.client.post(
                f"{API}/lines/import",
                data={"source": str(self.media), "mode": "new_session", "target_language": "French"},
                files={"file": ("source.srt", srt_text.encode("utf-8"), "text/plain")},
            )
            self.assertEqual(boot_res.status_code, 200, boot_res.text)
            new_sess = boot_res.json()["session"]
            self.assertEqual(len(new_sess["board"]["lines"]), 2)
            self.assertIsNotNone(new_sess["speakers"])

    def test_bulk_assign_speaker_global_rename_merge_and_find_replace(self):
        created = self._session_with_audio([
            {"start": 0.0, "end": 1.0, "speaker": "speaker1", "source": "Mei arrived.", "translation": "Mei est arrivée.", "drama3_text": "[warm] Mei est arrivée."},
            {"start": 1.2, "end": 2.2, "speaker": "speaker2", "source": "Hi Mei.", "translation": "Salut Mei."},
            {"start": 2.5, "end": 3.5, "speaker": "speaker3", "source": "Bye Mei.", "translation": "Au revoir Mei."},
        ], pipeline=pipeline.PIPELINE_GEMINI)
        pipeline.set_speaker(self.runtime, created.id, "speaker3", voice="", volume=140.0)

        # Bulk assign picked lines [1, 2] to Hero
        res_assign = self.client.post(f"{API}/lines/assign-speaker", json={
            "session": created.id,
            "picked": [1],
            "speaker": "Hero",
            "lite": True,
        })
        self.assertEqual(res_assign.status_code, 200, res_assign.text)
        self.assertEqual([ln["speakerId"] for ln in res_assign.json()["board"]["lines"]], ["speaker1", "Hero", "speaker3"])

        # Global merge speaker3 -> Hero preserves speaker settings when Hero had none
        res_merge = self.client.post(f"{API}/speaker/rename", json={
            "session": created.id,
            "from_speaker": "speaker3",
            "to_speaker": "Hero",
            "lite": True,
        })
        self.assertEqual(res_merge.status_code, 200, res_merge.text)
        self.assertEqual([ln["speakerId"] for ln in res_merge.json()["board"]["lines"]], ["speaker1", "Hero", "Hero"])
        loaded = sessions.load(self.runtime, created.id)
        self.assertEqual(pipeline.speaker_settings(loaded).get("Hero", {}).get("volume"), 140.0)

        # Atomic Find & Replace clears outdated drama3_text on modified translations
        res_rep = self.client.post(f"{API}/lines/replace", json={
            "session": created.id,
            "find": "mei",
            "replace": "Lin",
            "field": "translation",
            "case_sensitive": False,
            "lite": True,
        })
        self.assertEqual(res_rep.status_code, 200, res_rep.text)
        lines = res_rep.json()["board"]["lines"]
        self.assertEqual([ln["translation"] for ln in lines], ["Lin est arrivée.", "Salut Lin.", "Au revoir Lin."])
        self.assertEqual(lines[0]["drama3_text"], "")

    def test_speaker_reference_pinning_upload_waveform_and_padded_original(self):
        created = self._session_with_audio([
            {"start": 0.2, "end": 1.4, "speaker": "Alice", "source": "Short clip", "translation": "Court"},
            {"start": 1.6, "end": 4.4, "speaker": "Alice", "source": "Longer clean clip", "translation": "Plus long"},
        ], seconds=5.0, pipeline=pipeline.PIPELINE_GEMINI)

        # Pin Line 0 as Alice's reference even though Line 1 is longer
        pin_res = self.client.post(f"{API}/speaker/reference", json={
            "session": created.id,
            "speaker": 0,
            "ref_line": 0,
        })
        self.assertEqual(pin_res.status_code, 200, pin_res.text)
        card = pin_res.json()["session"]["speakers"]["cards"][0]
        self.assertEqual(card["ref_line"], 0)

        loaded = sessions.load(self.runtime, created.id)
        planned = pipeline._plan(loaded, [1], "One voice per speaker", self.runtime)
        self.assertEqual(planned[0].transcript, "Short clip")

        # Upload custom reference WAV for speaker 0
        custom_wav = _make_wav_bytes(seconds=2.5, freq=660.0)
        up_res = self.client.post(
            f"{API}/speaker/voice-upload",
            data={"session": created.id, "speaker": "0", "transcript": "Custom studio ref"},
            files={"file": ("alice_studio.wav", custom_wav, "audio/wav")},
        )
        self.assertEqual(up_res.status_code, 200, up_res.text)
        self.assertEqual(up_res.json()["session"]["speakers"]["cards"][0]["upload"]["name"], "alice_studio.wav")

        sample_res = self.client.get(f"{API}/speaker-sample", params={"session": created.id, "speaker": 0})
        self.assertEqual(sample_res.status_code, 200)
        self.assertEqual(sample_res.content, custom_wav)

        loaded = sessions.load(self.runtime, created.id)
        planned_up = pipeline._plan(loaded, [0], pipeline.VOICE_LINE, self.runtime)
        self.assertEqual(planned_up[0].transcript, "Custom studio ref")

        # Waveform endpoint returns normalized peaks
        wf = self.client.get(f"{API}/waveform", params={"session": created.id, "start": 0.0, "end": 4.0, "bins": 64})
        self.assertEqual(wf.status_code, 200)
        wf_json = wf.json()
        self.assertEqual(len(wf_json["peaks"]), 64)
        self.assertGreater(max(wf_json["peaks"]), 0.5)

        # Padded original clip returns X-Clip-Start / X-Clip-End headers and extended duration
        orig = self.client.get(f"{API}/original", params={"session": created.id, "line": 0, "pad": 1.0})
        self.assertEqual(orig.status_code, 200)
        self.assertEqual(orig.headers.get("x-clip-start"), "0.0")
        self.assertEqual(orig.headers.get("x-clip-end"), "2.4")
        with wave.open(io.BytesIO(orig.content), "rb") as reader:
            dur = reader.getnframes() / float(reader.getframerate())
            self.assertAlmostEqual(dur, 2.4, places=1)

    def test_shorten_to_fit_targets_overlong_lines(self):
        created = self._session_with_audio([
            {"start": 0.0, "end": 0.8, "speaker": "speaker1", "source": "Go!",
             "translation": "Please proceed immediately down the corridor without wasting another single moment!"},
            {"start": 2.0, "end": 4.0, "speaker": "speaker1", "source": "Okay.", "translation": "D'accord."},
        ], target_language="French")

        captured = {}

        def fake_refine(sources, translations, **kwargs):
            captured["sources"] = sources
            captured["seconds"] = kwargs.get("seconds")
            captured["shorten"] = kwargs.get("shorten")
            return ["Allez-y vite !"]

        with patch("h3_ui.dubbing.page.owned_generation", lambda cb, fam: cb), \
                patch("h3_ui.dubbing.page.run_job", lambda run, owner, sess, fam, vals, cb: cb(*vals)), \
                patch.object(pipeline.gemini, "refine", side_effect=fake_refine):
            started = self.client.post(f"{API}/shorten", json={"session": created.id, "picked": []})
            self.assertEqual(started.status_code, 200, started.text)
            done = self.wait("lines", created.id)
            self.assertIsNone(done["error"])

        self.assertEqual(captured["sources"], ["Go!"])
        self.assertTrue(captured["shorten"])
        self.assertTrue(len(captured["seconds"]) == 1 and captured["seconds"][0] > 0)
        reloaded = sessions.load(self.runtime, created.id)
        self.assertEqual(reloaded.segments[0]["translation"], "Allez-y vite !")
        self.assertEqual(reloaded.segments[1]["translation"], "D'accord.")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_cpu_mix_remix_and_isolated_vocal_stem_download(self):
        wav_bytes = _make_wav_bytes(seconds=2.0)
        created = self._session_with_audio([
            {"start": 0.2, "end": 1.2, "speaker": "speaker1", "source": "Hello", "translation": "Bonjour"},
        ], seconds=2.0, target_language="French")
        vocals = created.root / "vocals.wav"
        backing = created.root / "backing.wav"
        vocals.write_bytes(wav_bytes)
        backing.write_bytes(wav_bytes)
        created.set_file("vocals", vocals)
        created.set_file("backing", backing)
        created.save()

        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp3 = out_dir / "demo.mp3"
        out_mp3.write_bytes(b"placeholder")
        write_snapshot(out_mp3, {"family": "Dub & Translate", "settings": {
            "speech_volume": 100.0, "background_volume": 100.0, "fill_empty_with_original": False,
        }})
        folder = player_folder(out_mp3)
        folder.mkdir(parents=True, exist_ok=True)
        for tr in ("dub.mp3", "original.mp3", "music.mp3"):
            (folder / tr).write_bytes(b"mp3")
        save_player(folder, Player(
            None, folder / "dub.mp3", folder / "original.mp3", folder / "music.mp3", 2.0,
            [{"start": 0.2, "end": 1.2, "shown_start": 0.2, "shown_end": 1.2,
              "speaker": "speaker1", "source": "Hello", "translation": "Bonjour", "line_number": 1}],
            target_language="French", source_language="English",
        ))
        clip_samples = (0.3 * np.ones(int(1.0 * pipeline.RATE), dtype=np.float32))
        np.savez_compressed(folder / "alignment.npz", **{"0": clip_samples})
        (folder / "alignment.json").write_text(json.dumps({
            "lines": created.segments,
            "spoken": {"0": [0.2, 1.2]},
            "files": dict(created.data["files"]),
            "language": "French",
        }), encoding="utf-8")
        sessions.modify(created, lambda s: s.data.update(last_output=str(out_mp3)))

        # Payload exposes vocal_stem_url, cue_lines, and live mix metadata
        sess_payload = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]
        self.assertTrue(sess_payload["result"]["can_remix_mix"])
        self.assertIsNotNone(sess_payload["result"]["vocal_stem_url"])
        self.assertEqual(sess_payload["result"]["cue_lines"], [0])
        self.assertEqual(sess_payload["board"]["lines"][0]["placed"], [0.2, 1.2])

        # Download isolated dubbed vocal stem WAV
        stem_res = self.client.get(f"{API}/vocal-stem", params={"session": created.id})
        self.assertEqual(stem_res.status_code, 200)
        self.assertEqual(stem_res.headers["content-type"], "audio/wav")
        with wave.open(io.BytesIO(stem_res.content), "rb") as reader:
            self.assertEqual(reader.getframerate(), pipeline.RATE)
            self.assertGreater(reader.getnframes(), pipeline.RATE)

        # Remix voice & background levels on CPU
        remix_res = self.client.post(f"{API}/remix-mix", json={
            "session": created.id,
            "speech_volume": 135,
            "background_volume": 65,
        })
        self.assertEqual(remix_res.status_code, 200, remix_res.text)
        done = self.wait("remix", created.id)
        self.assertIsNone(done["error"])
        snap = read_snapshot(out_mp3)
        self.assertEqual(snap["settings"]["speech_volume"], 135.0)
        self.assertEqual(snap["settings"]["background_volume"], 65.0)

    def test_determinate_progress_parser(self):
        self.assertEqual(_progress_from_status("Voicing lines: 15/60"), 0.25)
        self.assertEqual(_progress_from_status("Refining lines 1–60 of 120"), 0.5)
        self.assertEqual(_progress_from_status("Separating vocals 75%"), 0.75)
        self.assertIsNone(_progress_from_status("Preparing the result player"))

    def test_browser_production_review_and_result_interactions(self):
        import os
        from urllib.parse import urlsplit
        try:
            from playwright.sync_api import expect, sync_playwright
        except ImportError:
            self.skipTest("playwright not installed")

        created = self._session_with_audio([
            {"start": 0.2, "end": 1.4, "speaker": "speaker1", "source": "Hello Mei", "translation": "Bonjour Mei"},
            {"start": 1.8, "end": 3.2, "speaker": "speaker2", "source": "Goodbye Mei", "translation": "Au revoir Mei"},
        ], seconds=4.0, target_language="French", pipeline=pipeline.PIPELINE_GEMINI)

        out_dir = self.runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp3 = out_dir / "browser_demo.mp3"
        out_mp3.write_bytes(b"mix")
        folder = player_folder(out_mp3)
        folder.mkdir(parents=True, exist_ok=True)
        for tr in ("dub.mp3", "original.mp3", "music.mp3"):
            (folder / tr).write_bytes(b"mp3")
        save_player(folder, Player(
            None, folder / "dub.mp3", folder / "original.mp3", folder / "music.mp3", 4.0,
            [
                {"start": 0.2, "end": 1.4, "shown_start": 0.2, "shown_end": 1.4,
                 "speaker": "speaker1", "source": "Hello Mei", "translation": "Bonjour Mei", "line_number": 1},
                {"start": 1.8, "end": 3.2, "shown_start": 1.8, "shown_end": 3.2,
                 "speaker": "speaker2", "source": "Goodbye Mei", "translation": "Au revoir Mei", "line_number": 2},
            ],
            target_language="French", source_language="English",
        ))
        np.savez_compressed(folder / "alignment.npz", **{"0": np.ones(100, dtype=np.float32)})
        (folder / "alignment.json").write_text(json.dumps({
            "lines": created.segments,
            "spoken": {"0": [0.2, 1.4], "1": [1.8, 3.2]},
            "files": dict(created.data["files"]),
            "language": "French",
        }), encoding="utf-8")
        vocals = created.root / "vocals.wav"
        backing = created.root / "backing.wav"
        vocals.write_bytes(_make_wav_bytes(seconds=4.0))
        backing.write_bytes(_make_wav_bytes(seconds=4.0))
        created.set_file("vocals", vocals)
        created.set_file("backing", backing)
        created.data["last_output"] = str(out_mp3)
        created.save()

        def serve(route):
            req = route.request
            url = urlsplit(req.url)
            path = url.path + ("?" + url.query if url.query else "")
            ct = req.headers.get("content-type") or "application/json"
            resp = self.client.request(req.method, path, content=req.post_data_buffer, headers={"content-type": ct})
            route.fulfill(status=resp.status_code, content_type=resp.headers.get("content-type"), body=resp.content)

        state = {"screen": "review", "sessionId": created.id}
        with sync_playwright() as pw:
            browser = None
            for chan in (os.environ.get("H3_BROWSER_CHANNEL"), "chrome", "msedge"):
                try:
                    browser = pw.chromium.launch(channel=chan) if chan else pw.chromium.launch()
                    break
                except Exception:
                    continue
            if browser is None:
                self.skipTest("No Chromium/Chrome/Edge browser available for Playwright")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("http://dubbing.test/**", serve)
            page.add_init_script(f"if (!localStorage.getItem('h3-dubbing-page')) localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")

            # 1. Waveform strip & ±50ms nudge buttons work in Review lines
            expect(page.locator("[data-wf-canvas]")).to_be_visible()
            expect(page.locator(".timeline .placed-bar")).to_have_count(2)
            page.locator('[data-action="nudge-time"][data-field="end"][data-delta="0.05"]').click()
            expect(page.locator('[data-line-field="end"]')).to_have_value("0:01.450")

            # 2. Live search & Find/Replace work
            page.locator("[data-review-search]").fill("Au revoir")
            expect(page.locator(".board .line-list .line-row")).to_have_count(1)
            page.locator("[data-review-search]").fill("")
            expect(page.locator(".board .line-list .line-row")).to_have_count(2)

            page.locator('[data-action="toggle-replace"]').click()
            page.locator('[data-replace-input="find"]').fill("Mei")
            page.locator('[data-replace-input="with"]').fill("Lin")
            expect(page.locator("[data-replace-count]")).to_contain_text("2 in 2 lines")
            page.locator('[data-action="apply-replace"]').click()
            expect(page.locator('.line-row[data-line-row="0"]')).to_contain_text("Bonjour Lin")

            # 3. Inline Speakers drawer renames speaker1 -> Narrator globally
            page.locator('[data-action="toggle-cast"]').click()
            expect(page.locator(".review-cast-drawer")).to_be_visible()
            page.locator('[data-rename-for="speaker1"]').fill("Narrator")
            page.locator('[data-action="rename-speaker"][data-from-speaker="speaker1"]').click()
            expect(page.locator('.line-row[data-line-row="0"] .speaker')).to_have_text("Narrator")

            # 4. Keyboard shortcuts HUD opens via '?' button
            page.locator("#shortcuts-open").click()
            expect(page.locator("#shortcuts-dialog")).to_be_visible()
            page.locator("#shortcuts-close").click()
            expect(page.locator("#shortcuts-dialog")).to_be_hidden()

            # 5. Result page shows WAV vocal stem download, live Mix bar, and per-cue inline Quick-Fix
            page.locator('button[data-screen="result"]').click()
            expect(page.get_by_label("Download Dubbed vocal stem WAV")).to_be_visible()
            page.locator('[data-action="toggle-result-mix"]').click()
            expect(page.locator("[data-result-mix-bar]")).to_be_visible()

            page.locator('[data-action="cue-quickfix"][data-line="1"]').evaluate("(btn) => btn.click()")
            expect(page.locator('[data-result-quickfix="1"]')).to_be_visible()
            page.locator("[data-quickfix-translation]").fill("À bientôt Lin")
            page.locator('[data-action="quickfix-save"][data-line="1"]').click()
            saved_lines = self.client.get(f"{API}/session", params={"id": created.id}).json()["session"]["board"]["lines"]
            self.assertEqual(saved_lines[1]["translation"], "À bientôt Lin")
            browser.close()


if __name__ == "__main__":
    unittest.main()
