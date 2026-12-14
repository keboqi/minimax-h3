"""Browser regressions for dubbing edits and completion handling. Run with python -m tests.browser_dubbing."""

import json
import os
import re
import subprocess
from threading import Event
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import expect, sync_playwright

from h3_app.dubbing import pipeline, projects, session as sessions
from h3_app.dubbing.results import Player, player_folder, save_player
from tests.test_dub_page import PageTests


class DubbingBrowserTests(PageTests):
    gpu = True

    def test_face_box_targets_selected_speaker_and_resets_to_auto(self):
        from h3_app.dubbing.lip_sync import PLAN_FILE, build_lip_sync_plan_payload
        from h3_app.dubbing.lip_sync_match import FaceTrack, Shot, SourceScan, TrackObservation, assign_speakers_to_shots

        lines = [{"speaker": spk, "start": start, "end": end, "source": spk, "translation": spk}
                 for spk, start, end in [("A", 0, 1), ("B", 1, 2)]]
        session = self.session(lines)
        self.runtime.outputs_dir.mkdir()
        dub = self.runtime.outputs_dir / "sample.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dub)], check=True)
        sessions.modify(session, lambda current: current.data.update(last_output=str(dub)))
        folder = player_folder(dub)
        folder.mkdir(parents=True)
        spoken = {"0": [0, 1], "1": [1, 2]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}))
        np.savez(folder / "alignment.npz", **{key: np.ones(1) for key in spoken})
        track = FaceTrack(7, 0, 0.5, 1.5, tuple(TrackObservation(t, (0.1, 0.1, 0.4, 0.5)) for t in (0.5, 1.5)))
        scan = SourceScan("test", 2, 160, 120, 24, (), (Shot(0, 0, 2, (track,)),), "yolo-motion")
        plan = build_lip_sync_plan_payload(dub=dub, scan=scan, lines=lines, spoken=spoken,
                                           assignments=assign_speakers_to_shots(scan, lines), windows=[])
        (folder / PLAN_FILE).write_text(json.dumps(plan))
        state = {"screen": "lipsync", "sessionId": session.id}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)

            def serve_video(route):
                url = urlsplit(route.request.url)
                response = self.client.get(url.path + "?" + url.query,
                                           headers={"Range": route.request.headers.get("range", "bytes=0-")})
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("**/api/output?*", serve_video)
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")
            page.locator('[data-ls-shot][data-ls-speaker="B"]').click()
            page.wait_for_function("document.querySelector('#ls-video')?.currentTime >= 1")
            expect(page.locator('[data-ls-action="render"]')).to_be_disabled()
            page.locator("#ls-video").evaluate("(video) => { video.currentTime = 0.5; }")
            expect(page.locator("#ls-subtitle")).to_contain_text("A")
            box = page.locator("#ls-overlay [data-track-id]")
            expect(box).to_have_attribute("data-ls-assign", "0:B")
            box.click()
            reset = page.get_by_role("button", name="Restore automatic match")
            expect(reset).to_be_visible()
            expect(page.locator('[data-ls-action="render"]')).to_be_enabled()
            reset.click()
            expect(reset).to_have_count(0)
            expect(page.locator('[data-ls-action="render"]')).to_be_disabled()
            browser.close()

    def test_workshop_automatically_loads_the_open_project_and_studio_dub(self):
        draft = self.client.post("/dubbing/api/project/save", json={
            "name": "Interview", "source": str(self.media), "settings": {"target_language": "French"},
        }).json()["project"]
        analyzed = self.session([{"start": 0, "end": 1, "source": "Hi", "translation": "Bonjour"}],
                                target_language="French")
        self.runtime.outputs_dir.mkdir()
        output = self.runtime.outputs_dir / "interview.mp3"
        output.write_bytes(b"dub")
        sessions.modify(analyzed, lambda session: session.data.update(last_output=str(output)))

        reloads = []

        def reload_from_studio(route):
            reloads.append(route.request.url)
            if len(reloads) == 1:
                route.fulfill(status=409, json={"detail": "Workshop is using the shared volume."})
                return
            if len(reloads) == 2:
                self.assertTrue(projects.attach(self.runtime, "Interview", analyzed.id,
                                                expected_session=draft["session"]))
            else:
                def update_translation(session):
                    lines = session.segments
                    lines[0]["translation"] = "Salut"
                    session.segments = lines

                sessions.modify(analyzed, update_translation)
                if len(reloads) == 3:
                    projects.save(self.runtime, "Interview", analyzed.id, None,
                                  {"target_language": "French", "notes": "Saved in Studio"})
            route.fulfill(json={"reloaded": True})

        boot = self.client.get("/dubbing/api/boot").json()
        boot.update(gpu=False, reload_volume=True, pipelines=[item for item in boot["pipelines"] if item["cloud"]])
        state = {"screen": "source", "sessionId": draft["session"], "project": draft,
                 "settings": {"target_language": "Japanese"}}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            page.route("**/api/boot", lambda route: route.fulfill(json=boot))
            page.route("**/api/reload-volume", reload_from_studio)
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.route("**/workshop-test", lambda route: route.fulfill(
                content_type="text/html", body='<iframe id="dub" src="/dubbing/" hidden></iframe>',
            ))
            page.goto("http://dubbing.test/workshop-test")
            frame = page.frame_locator("#dub")
            self.assertEqual(reloads, [])
            page.locator("#dub").evaluate("(frame) => { frame.hidden = false; }")
            expect(frame.locator(".line-row.selected")).to_contain_text("Bonjour")
            expect(frame.get_by_role("button", name="Retry Studio sync")).to_be_hidden()
            self.assertEqual(page.evaluate(
                "JSON.parse(localStorage.getItem('h3-dubbing-page')).settings.target_language"
            ), "French")
            self.assertEqual(len(reloads), 2)
            frame.get_by_role("button", name="Dub", exact=True).click()
            expect(frame.locator(".latest")).to_contain_text("Latest dub")

            page.locator("#dub").evaluate(
                "(frame) => new Promise(resolve => { frame.hidden = true; "
                "requestAnimationFrame(() => requestAnimationFrame(resolve)); })"
            )
            with page.expect_response("**/api/reload-volume"):
                page.locator("#dub").evaluate("(frame) => { frame.hidden = false; }")
            self.assertEqual(len(reloads), 3)
            frame.get_by_role("button", name="Review lines", exact=True).click()
            expect(frame.locator(".line-row.selected")).to_contain_text("Salut")
            self.assertEqual(page.evaluate(
                "JSON.parse(localStorage.getItem('h3-dubbing-page')).settings.notes"
            ), "Saved in Studio")
            browser.close()

    def test_language_change_and_new_takes_apply_to_all_requested_lines(self):
        session = self.session([
            {"start": i * 2, "end": i * 2 + 1, "source": f"Line {i + 1}", "translation": f"French {i + 1}"}
            for i in range(3)], target_language="French")
        generated = []

        def preview(request, index, **_kwargs):
            generated.append(index)
            yield pipeline.LinePreview(pipeline.RATE, np.zeros(100, dtype=np.float32), "Fresh take ready.")

        with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                patch("h3_ui.dubbing.page.run_job", lambda run, owner, session, family, values, callback: callback(*values)), \
                patch.object(self.handlers, "_hf_token", return_value=None), \
                patch.object(pipeline.gemini, "translate", return_value=["German 1", "German 2", "German 3"]) as translate, \
                patch.object(pipeline, "preview_line", side_effect=preview), sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            state = {"screen": "source", "sessionId": session.id,
                     "settings": {"target_language": "French", "translator": pipeline.TRANSLATOR_GEMINI}}
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")
            page.get_by_label("Dub into", exact=True).select_option("German")
            page.locator('[data-screen="review"]').click()
            page.locator('[data-action="pick"][data-line="1"]').check()
            page.locator(".inspector details.sub summary").click()
            with page.expect_request("**/api/lines-prompt") as prompt_request:
                page.locator('.inspector [data-action="copy-lines-prompt"]').click()
            self.assertEqual(prompt_request.value.post_data_json["target_language"], "German")
            self.assertEqual(prompt_request.value.post_data_json["picked"], [])
            page.locator('.inspector [data-action="translate"]').click()
            expect(page.locator(".readiness-title")).to_contain_text("German")
            self.assertEqual(translate.call_args.kwargs["target_language"], "German")
            saved = self.client.get("/dubbing/api/session", params={"id": session.id}).json()["session"]
            self.assertEqual([line["translation"] for line in saved["board"]["lines"]],
                             ["German 1", "German 2", "German 3"])

            page.locator('[data-action="pick"][data-line="2"]').check()
            with page.expect_request("**/api/preview") as request:
                page.get_by_role("button", name="New takes", exact=True).click()
            self.assertEqual(request.value.post_data_json["lines"], [1, 2])
            expect(page.locator('.inspector [data-run-status]')).to_contain_text("Generated fresh takes for 2 lines")
            self.assertEqual(generated, [1, 2])
            browser.close()

    def test_mobile_source_picker_and_stage_navigation(self):
        session = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hello",
                                 "translation": "Bonjour"}])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.route("http://dubbing.test/**", self.serve)
            page.goto("http://dubbing.test/dubbing/")
            expect(page.get_by_role("button", name="Analyze source", exact=True)).to_be_disabled()
            page.get_by_role("tab", name="Earlier session").focus()
            page.keyboard.press("Tab")
            expect(page.locator('[data-action="upload"]')).to_be_focused()

            state = {"screen": "review", "sessionId": session.id}
            page.evaluate("(state) => localStorage.setItem('h3-dubbing-page', JSON.stringify(state))", state)
            page.reload()
            next_stage = page.locator("#step-cta")
            expect(next_stage).to_be_visible()
            next_stage.click()
            expect(page.locator("#screen")).to_have_attribute("data-screen", "dub")
            expect(page.locator("#screen")).to_be_focused()
            browser.close()

    def test_timeline_scrolls_to_line_in_board_and_table(self):
        session = self.session([
            {"start": i * 2, "end": i * 2 + 1, "speaker": "speaker1",
             "source": f"Line {i + 1}", "translation": f"Translation {i + 1}" if i else ""}
            for i in range(40)
        ])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.route("http://dubbing.test/**", self.serve)
            state = {"screen": "review", "sessionId": session.id}
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")
            for table in (False, True):
                if table:
                    page.locator('[data-action="table-open"]').click()
                else:
                    # Timeline navigation must reveal a line hidden by the current filter.
                    page.locator('[data-action="triage-filter"][data-triage="ready"]').click()
                    expect(page.locator(".line-list .line-row")).to_have_count(39)
                    page.locator('[data-filter="untranslated"]').click()
                    expect(page.locator(".line-list .line-row")).to_have_count(1)
                page.locator('.timeline [data-line="35"]').click()
                row = page.locator('.lines-table tr[data-row="35"]' if table else '.line-row.selected')
                expect(row).to_be_in_viewport(ratio=1)
                expect(page.locator(".inspector h2")).to_have_text("Line 36")
                self.assertGreater(page.evaluate("window.scrollY"), 500)
                if not table:
                    expect(row).to_contain_text("Translation 36")
                    expect(page.locator('[data-filter="all"]')).to_have_attribute("aria-pressed", "true")
            browser.close()

    def test_auto_controls_and_batch_generation(self):
        session = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hello",
                                 "translation": "Bonjour"}])
        self.client.post("/dubbing/api/project/save", json={"name": "Interview", "session": session.id})

        def generate(*values):
            yield None, None, None, None, "**Error:** Test take failed."

        with patch.object(self.handlers, "generate_dub", generate), sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            page.goto("http://dubbing.test/dubbing/")
            page.get_by_label("Auto mode", exact=False).check()
            expect(page.get_by_role("button", name="Auto-dub source", exact=True)).to_be_visible()
            page.reload()
            expect(page.get_by_label("Auto mode", exact=False)).to_be_checked()
            page.locator("#project-list").select_option("Interview")
            expect(page.locator("#project-status")).to_have_text("Project: Interview")
            page.locator("#auto-dub").click()
            expect(page.locator("#auto-message")).to_contain_text("Test take failed.")
            page.locator("#batch-open").click()
            page.get_by_label("Interview", exact=True).check()
            page.locator("#batch-start").click()
            expect(page.locator("#batch-progress")).to_contain_text("failed")
            expect(page.locator("#batch-progress")).to_contain_text("Test take failed.")
            browser.close()

    def test_fast_auto_completion_restores_its_project_settings_and_source(self):
        previous = self.session([])
        completed = self.session([{"start": 0, "end": 1, "speaker": "speaker1", "source": "Hello",
                                   "translation": "Bonjour"}], target_language="French")
        saved = self.client.post("/dubbing/api/project/save", json={
            "name": "Batch project", "session": completed.id,
            "settings": {"preset": "Strict", "target_language": "French"},
        }).json()
        run = {"id": "fast-auto", "kind": "auto", "task": "auto", "active": False,
               "session": completed.id, "project": "Batch project", "status": "Done."}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            state = {"sessionId": previous.id, "source": {"path": str(previous.path("source"))},
                     "settings": {"preset": "Expressive", "target_language": "English"}}
            page.add_init_script("if (!localStorage.getItem('h3-dubbing-page')) "
                                 f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.route("**/api/run?*", lambda route: route.fulfill(json={"runs": {"auto": run}}))
            page.goto("http://dubbing.test/dubbing/")
            expect(page.locator("#project-status")).to_have_text("Project: Batch project")
            expect(page.locator("#screen")).to_have_attribute("data-screen", "result")
            page.wait_for_function("JSON.parse(localStorage.getItem('h3-dubbing-page')).completedAuto === 'fast-auto'")
            state = page.evaluate("JSON.parse(localStorage.getItem('h3-dubbing-page'))")
            self.assertEqual(state["settings"]["preset"], "Strict")
            self.assertEqual(state["settings"]["target_language"], "French")
            self.assertEqual(state["source"]["path"], saved["session"]["source"]["path"])
            # A single Auto keeps current edits; a batch follows the saved settings it used.
            for batch, expected in ((False, "Expressive"), (True, "Strict")):
                run.update(id=f"next-auto-{batch}", batch=batch)
                page.evaluate("""async () => {
                    const {app} = await import('./app.js');
                    app.settings.preset = 'Expressive';
                    app.watchRuns();
                }""")
                page.wait_for_function("id => JSON.parse(localStorage.getItem('h3-dubbing-page')).completedAuto === id",
                                       arg=run["id"])
                state = page.evaluate("JSON.parse(localStorage.getItem('h3-dubbing-page'))")
                self.assertEqual(state["settings"]["preset"], expected)
            page.reload()
            expect(page.locator("#project-status")).to_have_text("Project: Batch project")
            page.locator("#project-new").click()
            expect(page.locator("#project-status")).to_contain_text("Unsaved draft")
            expect(page.locator("#screen")).to_have_attribute("data-screen", "source")
            browser.close()

    def serve(self, route):
        request = route.request
        url = urlsplit(request.url)
        path = url.path + ("?" + url.query if url.query else "")
        content_type = request.headers.get("content-type") or "application/json"
        response = self.client.request(request.method, path, content=request.post_data_buffer,
                                       headers={"content-type": content_type})
        route.fulfill(status=response.status_code, content_type=response.headers.get("content-type"),
                      body=response.content)

    def test_new_project_from_saved_project(self):
        saved = self.client.post("/dubbing/api/project/save", json={
            "name": "Original", "source": str(self.media), "settings": {"target_language": "French"},
        }).json()["project"]
        replacement = self.root / "replacement.wav"
        replacement.write_bytes(b"other audio")
        copied = sessions.create(self.runtime, replacement, video=False)
        uploaded = self.client.get("/dubbing/api/source", params={"path": str(copied.path("source"))}).json()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            page.route("**/api/upload", lambda route: route.fulfill(json=uploaded))
            page.goto("http://dubbing.test/dubbing/")
            save_btn = page.locator("#project-save")
            expect(save_btn).to_be_visible()
            page.locator("#project-list").select_option("Original")
            expect(page.locator("#project-status")).to_have_text("Project: Original")
            unsaved = page.locator("#project-unsaved")
            target = page.get_by_label("Dub into", exact=True)
            expect(unsaved).to_be_hidden()
            expect(save_btn).to_be_hidden()
            with page.expect_response("**/api/project/settings") as patch_res:
                target.select_option("Japanese")
            self.assertEqual(patch_res.value.status, 200)
            expect(unsaved).to_be_hidden()
            expect(save_btn).to_be_hidden()
            self.assertEqual(projects.load(self.runtime, "Original")[0]["settings"]["target_language"], "Japanese")
            page.reload()
            expect(target).to_have_value("Japanese")
            expect(unsaved).to_be_hidden()
            expect(save_btn).to_be_hidden()
            page.get_by_role("button", name="New project").click()
            expect(page.locator("#project-status")).to_contain_text("Unsaved draft")
            expect(save_btn).to_be_visible()
            expect(unsaved).to_be_hidden()
            expect(page.get_by_label("Dub into", exact=True)).to_have_value("English")
            state = page.evaluate("JSON.parse(localStorage.getItem('h3-dubbing-page'))")
            self.assertEqual([state[key] for key in ("sessionId", "source", "project")], [None] * 3)
            page.locator("#project-list").select_option("Original")
            expect(target).to_have_value("Japanese")
            expect(save_btn).to_be_hidden()
            self.assertEqual(page.evaluate("JSON.parse(localStorage.getItem('h3-dubbing-page')).sessionId"),
                             saved["session"])
            page.locator('[data-action="replace-file"]').click()
            page.locator('[data-action="upload"]').set_input_files(replacement)
            expect(unsaved).to_be_visible()
            expect(save_btn).to_be_visible()
            page.get_by_role("button", name="Save project", exact=True).click()
            expect(unsaved).to_be_hidden()
            expect(save_btn).to_be_hidden()
            self.assertNotEqual(projects.load(self.runtime, "Original")[1].id, saved["session"])
            browser.close()

    def test_opening_a_finished_project_defers_player_until_result(self):
        session = self.session([{"start": 0, "end": 1, "source": "Hello", "translation": "Bonjour"}])
        output = self.root / "dub.mp3"
        output.write_bytes(b"mix")
        tracks = player_folder(output)
        tracks.mkdir(parents=True)
        dub, original = tracks / "dub.mp3", tracks / "original.mp3"
        dub.write_bytes(b"dub")
        original.write_bytes(b"original")
        save_player(tracks, Player(None, dub, original, None, 1, []))
        sessions.modify(session, lambda current: current.data.update(last_output=str(output)))
        self.client.post("/dubbing/api/project/save", json={"name": "Interview", "session": session.id})

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            player_requests = []
            page.on("request", lambda request: player_requests.append(request.url) if "/api/result-player" in request.url else None)
            page.goto("http://dubbing.test/dubbing/")
            page.locator("#project-list").select_option("Interview")
            expect(page.locator("#screen")).to_have_attribute("data-screen", "review")
            self.assertEqual(player_requests, [])
            page.locator('button[data-screen="result"]').click()
            expect(page.locator("#player-slot .h3-dub-player")).to_be_visible()
            self.assertEqual(len(player_requests), 1)
            browser.close()

    def test_target_language_picker(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            page.goto("http://dubbing.test/dubbing/")
            picker = page.get_by_label("Dub into", exact=True)
            picker.select_option("Chinese")
            picker.select_option("French")
            expect(picker).to_have_value("French")
            picker.select_option(label="Other language…")
            custom = page.get_by_label("Language name")
            expect(custom).to_be_focused()
            custom.fill("Swahili")
            page.reload()
            expect(custom).to_have_value("Swahili")
            picker.select_option("Same as spoken")
            expect(page.get_by_text("New text starts as")).to_be_visible()
            picker.select_option("Japanese")
            expect(page.get_by_text("New text starts as")).to_have_count(0)
            expect(picker).to_have_value("Japanese")
            browser.close()

    def test_selection_survives_delayed_timestamp_reorder(self):
        session = self.session([
            {"start": 1, "end": 5, "speaker": "speaker1", "source": "First", "translation": "One"},
            {"start": 2, "end": 3, "speaker": "speaker1", "source": "Second", "translation": "Two"},
        ])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            state = {"screen": "review", "sessionId": session.id}
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")
            page.evaluate("""async () => {
                const {api} = await import("./api.js");
                const patch = api.patch;
                api.patch = async (...args) => {
                    const data = await patch(...args);
                    await new Promise(resolve => window.releaseEdit = resolve);
                    api.patch = patch;
                    return data;
                };
            }""")
            start = page.locator('[data-line-field="start"]')
            start.fill("0:04.000")
            start.press("Alt+ArrowDown")
            translation = page.locator('[data-line-field="translation"]')
            expect(translation).to_have_value("Two")
            translation.fill("Updated second")
            page.wait_for_function("typeof window.releaseEdit === 'function'")
            page.evaluate("window.releaseEdit()")
            expect(page.locator("[data-inspector]")).to_have_attribute("data-inspector", "0")
            with page.expect_response(lambda res: res.request.method == "PATCH"):
                translation.press("Tab")
            lines = self.client.get("/dubbing/api/session", params={"id": session.id}).json()["session"]["board"]["lines"]
            self.assertEqual([(line["source"], line["translation"]) for line in lines],
                             [("Second", "Updated second"), ("First", "One")])
            browser.close()

    def test_delayed_edits_and_fast_completion(self):
        session = self.session([{"start": 1.234, "end": 2.345, "speaker": "speaker1",
                                 "source": "Hello", "translation": "Bonjour"}])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()

            page.route("http://dubbing.test/**", self.serve)
            state = {"screen": "review", "sessionId": session.id}
            page.add_init_script("if (!localStorage.getItem('h3-dubbing-page')) "
                                 f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.add_init_script("""{
                const fetch = window.fetch;
                window.fetch = async (...args) => {
                    const response = await fetch(...args);
                    if (window.delayEdit && ["PATCH", "PUT"].includes(args[1]?.method)) {
                        window.delayEdit = false;
                        await new Promise(resolve => window.releaseEdit = resolve);
                    }
                    return response;
                };
            }""")
            page.goto("http://dubbing.test/dubbing/")
            for first, second, original, translation in (
                ('[data-line-field="original"]', '[data-line-field="translation"]', "Hi", "Salut"),
                ('[data-cell="4"]', '[data-cell="5"]', "Good day", "Bonne journée"),
            ):
                if "cell" in first:
                    page.locator('[data-action="table-open"]').click()
                page.evaluate("window.delayEdit = true")
                page.locator(first).fill(original)
                page.locator(second).focus()
                page.wait_for_function("typeof window.releaseEdit === 'function'")
                page.locator(second).fill(translation)
                page.evaluate("window.releaseEdit(); delete window.releaseEdit")
                expect(page.locator(second)).to_have_value(translation)
                with page.expect_response(lambda res: res.request.method in ("PATCH", "PUT")):
                    page.locator(second).press("Tab")
                saved = self.client.get("/dubbing/api/session", params={"id": session.id}).json()["session"]
                line = saved["board"]["lines"][0]
                self.assertEqual((line["source"], line["translation"], line["s"], line["e"]),
                                 (original, translation, 1.234, 2.345))

            completed = {"id": "cached", "kind": "lines", "task": "preview", "active": False, "audio": True}
            page.route("**/api/preview", lambda route: route.fulfill(json={"run": completed}))
            page.evaluate("""async () => {
                const {app} = await import("./app.js");
                await app.startRun("preview", {session: app.sessionId, line: 0});
            }""")
            expect(page.locator('audio[src*="cached"]')).to_have_count(1)
            analysis = {"id": "analysis", "kind": "analyze", "task": "analyze", "active": True}
            page.route("**/api/analyze", lambda route: route.fulfill(json={"run": analysis}))
            page.route("**/api/run?*", lambda route: route.fulfill(json={"runs": {"analyze": analysis}}))
            page.evaluate("""async () => {
                const {app} = await import("./app.js");
                app.go("source");
                await app.startRun("analyze", {});
            }""")
            analysis.update(active=False, session=session.id, project="Reopened")
            page.reload()
            expect(page.locator("#screen")).to_have_attribute("data-screen", "review")
            state = page.evaluate("JSON.parse(localStorage.getItem('h3-dubbing-page'))")
            self.assertEqual(state["project"], {"name": "Reopened", "session": session.id})
            self.assertEqual(state["pendingRuns"], {})

            # Different revisions with equal-sized markup within the same minute.
            page.evaluate("""async () => {
                const {afterResult} = await import("./result.js");
                const slot = document.createElement("div");
                slot.id = "player-slot";
                document.body.append(slot);
                for (const revision of ["first", "later"]) {
                    const result = {html: `<audio data-test src="${revision}.mp3" preload="none"></audio>`,
                        when: "Nov 9, 08:00", timed: 0};
                    await afterResult({session: {id: "same", result}});
                }
            }""")
            expect(page.locator("#player-slot audio")).to_have_attribute("src", "later.mp3")
            browser.close()

    def test_workshop_lip_sync_disables_detect_preserves_video_and_shows_imported_plan(self):
        from h3_app.dubbing.lip_sync import PLAN_FILE, build_lip_sync_plan_payload, save_lip_sync_takes
        from h3_app.dubbing.lip_sync_match import FaceTrack, Shot, SourceScan, TrackObservation, assign_speakers_to_shots

        lines = [{"speaker": spk, "start": start, "end": end, "source": spk, "translation": spk}
                 for spk, start, end in [("A", 0.0, 0.9), ("B", 1.1, 1.9)]]
        session = self.session(lines)
        self.runtime.outputs_dir.mkdir()
        dub = self.runtime.outputs_dir / "workshop_sample.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dub)], check=True)
        assembled = dub.with_name("workshop_sample.lipsync.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:r=24:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(assembled)], check=True)
        sessions.modify(session, lambda current: current.data.update(last_output=str(dub)))
        folder = player_folder(dub)
        folder.mkdir(parents=True)
        audio = dub.with_suffix(".mp3")
        original = folder / "original.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", str(audio)], check=True)
        original.write_bytes(audio.read_bytes())
        save_player(folder, Player(dub, audio, original, None, 2.0, []))
        spoken = {"0": [0.0, 0.9], "1": [1.1, 1.9]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}))
        np.savez(folder / "alignment.npz", **{key: np.ones(100, dtype=np.float32) for key in spoken})
        t0 = FaceTrack(0, 0, 0.1, 0.8, (TrackObservation(0.4, (0.1, 0.1, 0.3, 0.4), 0.9),))
        t1 = FaceTrack(1, 1, 1.1, 1.8, (TrackObservation(1.5, (0.5, 0.1, 0.3, 0.4), 0.9),))
        scan = SourceScan("test", 2.0, 160, 120, 24.0, (1.0,), (Shot(0, 0.0, 1.0, (t0,)), Shot(1, 1.0, 2.0, (t1,))), "yolo-motion")
        plan = build_lip_sync_plan_payload(dub=dub, scan=scan, lines=lines, spoken=spoken,
                                           assignments=assign_speakers_to_shots(scan, lines), windows=[])
        (folder / PLAN_FILE).write_text(json.dumps(plan))
        save_lip_sync_takes(dub, {"dub": dub.name, "shots": {},
                                  "assembled": {"output": assembled.name, "shot_takes": {"0:A": "t1"}}})

        boot = self.client.get("/dubbing/api/boot").json()
        boot.update(gpu=False, lip_sync=False, pipelines=[item for item in boot["pipelines"] if item["cloud"]])
        state = {"screen": "lipsync", "sessionId": session.id}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)
            page.route("**/api/boot", lambda route: route.fulfill(json=boot))

            def serve_video(route):
                url = urlsplit(route.request.url)
                response = self.client.get(url.path + "?" + url.query,
                                           headers={"Range": route.request.headers.get("range", "bytes=0-")})
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("**/api/output?*", serve_video)
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")

            expect(page.locator(".ls-backend-tag")).to_have_text("yolo-motion")
            expect(page.locator("#ls-video")).to_be_visible()
            expect(page.locator('.ls-stage-bar [data-ls-action="detect"]')).to_be_disabled()
            expect(page.locator('[data-ls-action="render"]')).to_be_disabled()

            # Clicking a shot row seeks the existing <video> element without recreating it.
            page.evaluate("window.__lsVideoRef = document.getElementById('ls-video')")
            page.locator('[data-ls-shot="1"][data-ls-speaker="B"]').click()
            page.wait_for_function("document.querySelector('#ls-video')?.currentTime >= 1")
            self.assertTrue(page.evaluate("window.__lsVideoRef === document.getElementById('ls-video')"))

            # Workshop can still review and save face overrides while keeping render locked.
            page.get_by_role("button", name="Off-screen / Skip").click()
            expect(page.get_by_role("button", name="Restore automatic match")).to_be_visible()
            expect(page.locator('[data-ls-action="render"]')).to_be_disabled()

            page.locator('button[data-screen="result"]').click()
            video = page.locator(".h3-dub-player video")
            has_frame_color = """(red) => {
                const video = document.querySelector('.h3-dub-player video');
                if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return false;
                const canvas = document.createElement('canvas');
                canvas.width = canvas.height = 1;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0, 1, 1);
                return (ctx.getImageData(0, 0, 1, 1).data[0] > 200) === red;
            }"""
            page.locator('[data-player-control="video"][data-value="original"]').click()
            expect(video).to_have_attribute("src", re.compile(r"/track\?.*name=video"))
            page.wait_for_function(has_frame_color, arg=False)
            page.locator('[data-player-control="video"][data-value="lipsync"]').click()
            page.wait_for_function(has_frame_color, arg=True)
            page.locator('[data-player-control="video"][data-value="original"]').click()
            page.locator('button[data-screen="lipsync"]').click()
            expect(page.locator("#ls-video")).to_have_attribute("src", re.compile(r"name=workshop_sample\.mp4"))
            page.get_by_role("button", name="Watch assembled video").click()
            expect(video).to_have_attribute("src", re.compile(r"name=workshop_sample\.lipsync\.mp4"))

            # When no plan exists in Workshop, the onboarding Auto-detect button is disabled and Skip to Result works.
            (folder / PLAN_FILE).unlink()
            page.locator('button[data-screen="lipsync"]').click()
            page.reload()
            expect(page.locator('[data-ls-action="detect"]')).to_have_count(1)
            expect(page.locator('[data-ls-action="detect"]')).to_be_disabled()
            page.get_by_role("button", name="Skip to Result", exact=True).click()
            expect(page.locator("#screen")).to_have_attribute("data-screen", "result")

            dub.unlink()
            audio.unlink()
            page.goto("http://dubbing.test/dubbing/")
            page.locator('button[data-screen="result"]').click()
            expect(page.get_by_label("Lip-sync video")).to_have_attribute("src", re.compile(r"name=workshop_sample\.lipsync\.mp4"))
            expect(page.get_by_role("link", name="Download lip-sync MP4")).to_be_visible()
            browser.close()

    def test_face_size_range_filters_overlay_boxes_and_face_buttons(self):
        from h3_app.dubbing.lip_sync import PLAN_FILE, build_lip_sync_plan_payload
        from h3_app.dubbing.lip_sync_match import FaceTrack, Shot, SourceScan, TrackObservation, assign_speakers_to_shots

        lines = [{"speaker": "A", "start": 0, "end": 1.5, "source": "Hello", "translation": "Bonjour"}]
        session = self.session(lines)
        self.runtime.outputs_dir.mkdir()
        dub = self.runtime.outputs_dir / "crowd.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dub)], check=True)
        sessions.modify(session, lambda current: current.data.update(last_output=str(dub)))
        folder = player_folder(dub)
        folder.mkdir(parents=True)
        spoken = {"0": [0, 1.5]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}))
        np.savez(folder / "alignment.npz", **{"0": np.ones(1)})

        tracks = (
            FaceTrack(1, 0, 0.2, 1.8, tuple(TrackObservation(t, (0.05, 0.1, 0.03, 0.03)) for t in (0.3, 1.2))),
            FaceTrack(2, 0, 0.2, 1.8, tuple(TrackObservation(t, (0.25, 0.1, 0.10, 0.11)) for t in (0.3, 1.2))),
            FaceTrack(3, 0, 0.2, 1.8, tuple(TrackObservation(t, (0.55, 0.1, 0.22, 0.28)) for t in (0.3, 1.2))),
        )
        scan = SourceScan("crowd", 2, 160, 120, 24, (), (Shot(0, 0, 2, tracks),), "yolo-motion")
        plan = build_lip_sync_plan_payload(dub=dub, scan=scan, lines=lines, spoken=spoken,
                                           assignments=assign_speakers_to_shots(scan, lines), windows=[])
        (folder / PLAN_FILE).write_text(json.dumps(plan))
        state = {"screen": "lipsync", "sessionId": session.id}

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page()
            page.route("http://dubbing.test/**", self.serve)

            def serve_video(route):
                url = urlsplit(route.request.url)
                response = self.client.get(url.path + "?" + url.query,
                                           headers={"Range": route.request.headers.get("range", "bytes=0-")})
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("**/api/output?*", serve_video)
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")

            expect(page.locator("#ls-overlay .ls-face-box")).to_have_count(3)
            expect(page.get_by_role("button", name="Face #1", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Face #2", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Face #3", exact=True)).to_be_visible()
            expect(page.locator("[data-ls-hidden-faces]")).to_have_count(0)

            # Open the live Face size drawer right above the video without recreating <video>.
            page.evaluate("window.__lsSizeVideo = document.getElementById('ls-video')")
            page.locator("#ls-size-trigger").click()
            expect(page.locator("#ls-size-drawer")).to_be_visible()
            self.assertTrue(page.evaluate("window.__lsSizeVideo === document.getElementById('ls-video')"))

            # Filtering to 8%+ hides the 3% background face from both the overlay and buttons while preserving numbering.
            page.locator('[data-ls-size-preset="8,100"]').click()
            expect(page.locator("#ls-overlay .ls-face-box")).to_have_count(2)
            expect(page.get_by_role("button", name="Face #1", exact=True)).to_have_count(0)
            expect(page.get_by_role("button", name="Face #2", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Face #3", exact=True)).to_be_visible()
            expect(page.locator("[data-ls-hidden-faces]")).to_have_text("1 face hidden by size")

            # Manually picking Face #2 (11%) keeps it visible even when narrowing the range to 25%+.
            page.get_by_role("button", name="Face #2", exact=True).click()
            expect(page.get_by_role("button", name="Restore automatic match")).to_be_visible()
            page.locator('[data-ls-size-preset="25,100"]').click()
            expect(page.locator("#ls-overlay .ls-face-box")).to_have_count(2)
            expect(page.locator("#ls-overlay .ls-face-box.speaking")).to_contain_text("(manual)")
            expect(page.get_by_role("button", name="Face #2", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Face #3", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Face #1", exact=True)).to_have_count(0)
            expect(page.locator("[data-ls-hidden-faces]")).to_have_text("1 face hidden by size")

            # Saved size range persists across page reloads and clicking the hidden-faces hint opens the size drawer.
            page.reload()
            expect(page.locator("#ls-overlay .ls-face-box")).to_have_count(2)
            expect(page.get_by_role("button", name="Face #1", exact=True)).to_have_count(0)
            expect(page.locator("#ls-size-drawer")).to_be_hidden()
            page.locator("[data-ls-hidden-faces]").click()
            expect(page.locator("#ls-size-drawer")).to_be_visible()
            browser.close()

    def test_lip_sync_workbench_drawers_non_destructive_compare_and_recovery(self):
        from h3_app.dubbing.lip_sync import (
            PLAN_FILE, REPORT_FILE, TAKES_DIR, TAKES_FILE, WINDOW_CACHE_DIR,
            LipSyncWindow, build_lip_sync_plan_payload, video_fingerprint,
        )
        from h3_app.dubbing.lip_sync_match import (
            FaceTrack, Shot, ShotSpeakerAssignment, SourceScan, TrackObservation,
        )

        lines = [
            {"speaker": "A", "start": 0.0, "end": 1.0, "source": "Hello", "translation": "Hola"},
            {"speaker": "B", "start": 1.0, "end": 1.9, "source": "Yes", "translation": "Si"},
            {"speaker": "A", "start": 2.1, "end": 3.0, "source": "Cut", "translation": "Corte"},
        ]
        session = self.session(lines)
        self.runtime.outputs_dir.mkdir()
        dub = self.runtime.outputs_dir / "studio_scene.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x120:r=24:d=3.2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dub)], check=True)
        sessions.modify(session, lambda current: current.data.update(last_output=str(dub)))
        folder = player_folder(dub)
        folder.mkdir(parents=True)
        spoken = {"0": [0.0, 1.0], "1": [1.0, 1.9], "2": [2.1, 3.0]}
        (folder / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}))
        np.savez(folder / "alignment.npz", **{k: np.ones(100, dtype=np.float32) for k in spoken})

        t_a = FaceTrack(1, 0, 0.1, 1.8, (TrackObservation(0.5, (0.1, 0.1, 0.25, 0.34), 0.9),))
        t_b = FaceTrack(2, 0, 0.1, 1.8, (TrackObservation(1.4, (0.6, 0.1, 0.25, 0.31), 0.9),))
        t_c = FaceTrack(3, 1, 2.2, 2.9, (TrackObservation(2.5, (0.2, 0.1, 0.25, 0.34), 0.9),))
        scan = SourceScan(
            "scene", 3.2, 160, 120, 24.0, (2.0,),
            (Shot(0, 0.0, 2.0, (t_a, t_b)), Shot(1, 2.0, 3.2, (t_c,))),
            "yolo-mediapipe",
        )
        assignments = {
            (0, "A"): ShotSpeakerAssignment(0, "A", "matched", 1, (0.225, 0.27), 0.5, "yolo-mediapipe", 0.95),
            (0, "B"): ShotSpeakerAssignment(0, "B", "matched", 2, (0.725, 0.255), 1.4, "yolo-mediapipe", 0.95),
            (1, "A"): ShotSpeakerAssignment(1, "A", "matched", 3, (0.325, 0.27), 2.5, "yolo-mediapipe", 0.95),
        }
        win_a = LipSyncWindow("A", 0.0, 1.0, 0.0, 1.0, 0, 24, 24, 0, 24, (36, 32, 12), 0, 0.34, False)
        win_c = LipSyncWindow("A", 2.1, 3.0, 2.1, 3.0, 50, 22, 22, 0, 22, (52, 32, 12), 1, 0.34, False)
        plan = build_lip_sync_plan_payload(
            dub=dub, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=[win_a, win_c],
        )
        (folder / PLAN_FILE).write_text(json.dumps(plan))

        # Seed a real cached take preview for Shot 1 (0:A) and a failed window report for Shot 2 (1:A).
        cache_dir = folder / WINDOW_CACHE_DIR
        takes_dir = folder / TAKES_DIR
        cache_dir.mkdir(parents=True)
        takes_dir.mkdir(parents=True)
        (cache_dir / "win_a.mp4").write_bytes(dub.read_bytes())
        (takes_dir / "shot_000_t1.mp4").write_bytes(dub.read_bytes())
        takes_reg = {
            "version": 1,
            "dub": dub.name,
            "dub_fingerprint": video_fingerprint(dub),
            "shots": {
                "0:A": {
                    "active_take_id": "t1",
                    "next_number": 2,
                    "takes": [{
                        "id": "t1", "number": 1, "shot_index": 0, "speaker": "A",
                        "created_at": 1700000000.0, "engine": "h3", "settings": {"strength": 0.58, "feather": 6},
                        "track_id": 1, "preview_file": "shot_000_t1.mp4",
                        "windows": [{"window": plan["windows"][0], "cache_file": "win_a.mp4"}],
                    }],
                },
            },
            "assembled": None,
        }
        (folder / TAKES_FILE).write_text(json.dumps(takes_reg))
        (folder / REPORT_FILE).write_text(json.dumps({
            "output": "studio_scene.lipsync.mp4", "backend": "yolo-mediapipe", "engine": "h3",
            "total_windows": 2, "cached_windows": 0, "rendered_windows": 1, "skipped_windows": 0,
            "uncertain_count": 0,
            "failed_windows": [{"shot_index": 1, "speaker": "A", "start": 2.1, "end": 3.0, "error": "Landmark lost"}],
        }))

        state = {"screen": "lipsync", "sessionId": session.id}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("http://dubbing.test/**", self.serve)

            def serve_media(route):
                url = urlsplit(route.request.url)
                response = self.client.get(url.path + "?" + url.query,
                                           headers={"Range": route.request.headers.get("range", "bytes=0-")})
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route("**/api/output?*", serve_media)
            page.route("**/api/lip-sync-take-preview?*", serve_media)
            select_calls = []
            page.on("request", lambda req: select_calls.append(req.url) if "/api/lip-sync-take-select" in req.url else None)

            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")

            # Multi-speaker tabs appear for Shot 1 (A & B) and switch in place without recreating <video>.
            expect(page.locator("#ls-video")).to_be_visible()
            expect(page.locator(".ls-speaker-tabs [data-ls-speaker-tab]")).to_have_count(2)
            page.evaluate("window.__lsStageVideo = document.getElementById('ls-video')")
            page.locator('.ls-speaker-tabs [data-speaker="B"]').click()
            self.assertTrue(page.evaluate("window.__lsStageVideo === document.getElementById('ls-video')"))
            expect(page.locator("#ls-stage-hints")).to_contain_text("No solo frames")
            expect(page.locator("#ls-render-shot-btn")).to_be_disabled()

            # Switch back to speaker A and open inline Next-Take Settings drawer beside Render shot.
            page.locator('.ls-speaker-tabs [data-speaker="A"]').click()
            expect(page.locator("#ls-settings-drawer")).to_be_hidden()
            page.locator("#ls-engine-trigger").click()
            expect(page.locator("#ls-settings-drawer")).to_be_visible()
            page.locator('[data-ls-engine="musetalk"]').click()
            expect(page.locator("#ls-engine-pill-label")).to_contain_text("MuseTalk")
            self.assertTrue(page.evaluate("window.__lsStageVideo === document.getElementById('ls-video')"))

            # Non-destructive Preview A/B Compare switches video src without mutating active_take_id on server.
            page.locator('[data-ls-stage="preview"]').click()
            expect(page.locator("#ls-video")).to_have_attribute("src", "/dubbing/api/lip-sync-take-preview?session=" + session.id + "&shot_key=0%3AA&take_id=t1&v=shot_000_t1.mp4")
            expect(page.locator(".ls-compare-seg")).to_be_visible()
            page.locator('[data-ls-compare="original"]').click()
            expect(page.locator(".ls-preview-hud")).to_contain_text("Comparing original")
            expect(page.locator("#ls-video")).to_have_attribute("data-compare-orig", "true")
            self.assertEqual(select_calls, [])
            page.locator('[data-ls-compare="synced"]').click()
            expect(page.locator("#ls-video")).to_have_attribute("data-compare-orig", "false")
            self.assertEqual(select_calls, [])

            # Assembly map drawer opens inline and shows timeline tiles + changed diff row.
            page.locator('[data-ls-action="toggle-assembly"]').click()
            expect(page.locator("#ls-assembly-drawer")).to_be_visible()
            expect(page.locator("#ls-assembly-drawer .ls-map-tile")).to_have_count(3)
            expect(page.locator("#ls-assembly-drawer .ls-diff-row")).to_have_count(1)

            # Command strip "1 failed" pill jumps straight to Shot 2 with contextual recovery strip.
            page.locator('[data-ls-jump="failed"]').click()
            expect(page.locator(".ls-recovery-strip.is-fail")).to_contain_text("Landmark lost")
            expect(page.locator('[data-ls-action="retry-musetalk"]')).to_be_visible()

            # Hide skipped toggle hides the overlapping no-solo-frames row in All filter.
            page.locator('[data-ls-filter="all"]').click()
            expect(page.locator(".ls-shot-row")).to_have_count(3)
            page.locator('[data-ls-action="toggle-hide-skipped"]').click()
            expect(page.locator(".ls-shot-row")).to_have_count(2)

            finish_first = Event()
            finish_second = Event()

            def render_shots(**_kwargs):
                yield {"shot_key": "0:A", "state": "rendering"}
                if not finish_first.wait(10):
                    return
                entry = takes_reg["shots"]["0:A"]
                take = {**entry["takes"][0], "id": "t2", "number": 2}
                entry["takes"].append(take)
                entry["active_take_id"] = "t2"
                (folder / TAKES_FILE).write_text(json.dumps(takes_reg))
                yield {"shot_key": "0:A", "state": "rendered"}
                yield {"shot_key": "1:A", "state": "rendering"}
                if finish_second.wait(10):
                    yield {"rendered_shots": [take]}

            with patch("h3_ui.dubbing.page.owned_generation", lambda callback, family: callback), \
                    patch("h3_ui.dubbing.page.run_job", lambda run, owner, session, family, values, callback: callback(*values)), \
                    patch("h3_ui.dubbing.handlers.render_lip_sync_shots", side_effect=render_shots):
                try:
                    page.locator('[data-ls-check="0:A"]').check()
                    page.locator('[data-ls-check="1:A"]').check()
                    page.locator('[data-ls-action="render-selected"]').click()
                    first_badge = page.locator('[data-ls-row-badge="0:A"]')
                    second_badge = page.locator('[data-ls-row-badge="1:A"]')
                    expect(first_badge).to_have_text("Rendering…")
                    expect(second_badge).to_have_text("Queued")
                    finish_first.set()
                    expect(first_badge).to_have_text("T2 · Updated")
                    expect(second_badge).to_have_text("Rendering…")
                    page.locator('[data-ls-row-key="0:A"] button[data-ls-shot]').click()
                    expect(page.locator('[data-ls-stage="preview"]')).to_be_enabled()
                finally:
                    finish_first.set()
                    finish_second.set()
            browser.close()

    def test_review_line_voice_library_and_upload_override(self):
        from h3_app.audio import speakers as voice_library

        ref_clip = self.root / "alice.wav"
        ref_clip.write_bytes(b"RIFFalice")
        preset = voice_library.save_speaker("Alice", ref_clip, "Hello from Alice.", self.runtime)
        session = self.session([
            {"start": 0.0, "end": 2.0, "speaker": "speaker1", "source": "Hello", "translation": "Bonjour"},
            {"start": 2.5, "end": 4.5, "speaker": "speaker1", "source": "World", "translation": "Monde"},
        ])
        upload_clip = self.root / "guest_voice.wav"
        upload_clip.write_bytes(b"RIFFguest")

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("H3_BROWSER_CHANNEL"))
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("http://dubbing.test/**", self.serve)
            state = {"screen": "review", "sessionId": session.id}
            page.add_init_script(f"localStorage.setItem('h3-dubbing-page', {json.dumps(json.dumps(state))})")
            page.goto("http://dubbing.test/dubbing/")

            # Select Voice Library preset for Line 1.
            select = page.locator('[data-action="line-voice-select"]')
            select.select_option(preset.key)
            expect(page.locator('.line-row[data-line-row="0"] .chip-voice')).to_contain_text("Alice")

            # Upload a custom audio clip for Line 1 and add an optional transcript.
            page.locator('[data-line-voice-file]').set_input_files(str(upload_clip))
            expect(page.locator('.line-row[data-line-row="0"] .chip-voice')).to_contain_text("guest_voice.wav")
            tr_input = page.locator('[data-line-voice-transcript]')
            expect(tr_input).to_be_visible()
            tr_input.fill("Guest speaking")
            tr_input.blur()
            page.wait_for_function("() => document.querySelector('[data-save-indicator]')?.textContent === 'Saved'")

            saved = self.client.get("/dubbing/api/session", params={"id": session.id}).json()["session"]
            self.assertEqual(saved["board"]["lines"][0]["voice"]["kind"], "upload")
            self.assertEqual(saved["board"]["lines"][0]["voice"]["name"], "guest_voice.wav")
            self.assertEqual(saved["board"]["lines"][0]["voice"]["transcript"], "Guest speaking")

            # Reset reverts to speaker settings and removes the chip.
            page.locator('[data-action="clear-line-voice"]').click()
            expect(page.locator('.line-row[data-line-row="0"] .chip-voice')).to_have_count(0)
            browser.close()


if __name__ == "__main__":
    unittest.main()
