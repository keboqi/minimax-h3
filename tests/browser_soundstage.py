"""Soundstage module and save smoke with fake media; no GPU or hosted calls."""
from pathlib import Path
import io
import json
import re
import socket
import struct
from threading import Thread
import time
import wave

from playwright.sync_api import expect, sync_playwright
import uvicorn

from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
from h3_app.provenance import write_snapshot
from tests.test_soundstage_page_video import API, NAME, PLAN, SoundstagePageVideoTests


def run():
    fixture = SoundstagePageVideoTests()
    fixture.setUp()
    fixture.ok(fixture.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
    list(fixture.fake_export(fixture.mix.name, "qwen", "ink wash", 2, True, "landscape", "null"))
    legacy_mix = fixture.mix.with_name("legacy.mp3")
    legacy_mix.write_bytes(b"ID3")
    write_snapshot(legacy_mix, {"settings": {"duration": 2.0}})
    fixture.store.save_soundstage_project("Legacy Mix", {"text": "Mia: An older mix.", "shown_slots": 1})
    fixture.store.mark_soundstage_generated("Legacy Mix", str(legacy_mix))
    fixture.store.save_soundstage_project("Second", {
        "text": "Mia: Another draft.\nMia: Second line.\nMia: Third line.",
        "shown_slots": 1,
        "speaker_group": "Series",
        "voice_0_save_name": "Mia",
        "voice_0_description": "Warm alto studio voice.",
        "voice_0_preview_text": "Another draft.",
        "background_music": "draft_music.mp3",
    })
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(struct.pack("<" + "h" * 12000, *([0] * 12000)))
    assert fixture.client.post(
        "/soundstage/api/project/slot/upload?name=Second&kind=voice&slot=0",
        files={"file": ("mia.wav", buf.getvalue(), "audio/wav")},
    ).status_code == 200
    assert fixture.client.patch(
        "/soundstage/api/project/slot?name=Second&kind=voice&slot=0",
        json={"transcript": "Another draft."},
    ).status_code == 200
    fixture.store.save_soundstage_project("Scenes", {"script_mode": DRAMA3_SCRIPT_ADVANCED, "text": "\n".join([
        "Mia: Plums, two for one!",
        '<parallel room="small_room" stage="Mia=-0.4, Leo=0.4">',
        '  <sound loop="true" duration="20" name="rain">Steady rain</sound>',
        "  <parallel>",
        "    Leo: Who's there?",
        "    <sequential>",
        "      <#1.0#>",
        "      Mia: Only me. [laughs]",
        "    </sequential>",
        "  </parallel>",
        "  <parallel>",
        '    <sound name="door" duration="2">A door opens</sound>',
        "    Leo: [warmly] Come in.",
        "  </parallel>",
        "</parallel>",
    ])})
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(fixture.client.app, log_level="error"))
    thread = Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with sync_playwright() as playwright:
            chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
            browser = playwright.chromium.launch(headless=True, **({"executable_path": str(chrome)} if chrome.exists() else {}))
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/soundstage/", wait_until="networkidle")
            expect(page.locator("#app")).to_be_visible()
            expect(page.locator("#mode")).to_have_count(0)
            expect(page.locator("#overview-mode")).to_have_count(0)
            page.locator("#step-script").click()
            no_page_scroll = "() => document.documentElement.scrollHeight <= window.innerHeight"
            expect(page.locator("#script-overview")).to_be_visible()
            assert page.evaluate(no_page_scroll)
            assert page.evaluate("""() => {
              const chrome = document.querySelector('.studio-chrome').getBoundingClientRect();
              const bar = document.querySelector('.actionbar').getBoundingClientRect();
              return chrome.top >= 0 && bar.bottom <= window.innerHeight;
            }""")
            # The visual view reads the script as scenes; the timeline and both views find each other's lines.
            page.locator("#project").select_option("Scenes")
            expect(page.locator("#estimate .clip[data-line]")).to_have_count(6)
            expect(page.locator(".scene-band")).to_have_count(1)
            caret = "(() => { const a = document.getElementById('script-text'); return a.value.slice(0, a.selectionStart).split('\\n').length; })()"
            page.locator("#estimate .clip[data-line='13']").click()
            assert page.evaluate(caret) == 13
            expect(page.locator("#estimate .clip.active")).to_have_count(1)
            page.get_by_role("button", name="Visual", exact=True).click()
            expect(page.locator("#visual-view .vscene")).to_have_count(1)
            expect(page.locator("#visual-view .vtogether .vbranch")).to_have_count(2)
            expect(page.locator("#visual-view .vbranch-note")).to_have_text("Starts 1 s into Leo's line")
            expect(page.locator("#visual-view .vbed")).to_contain_text("rain")
            door_row = page.locator("#visual-view .vrow", has=page.locator(".vcue", has_text="door"))
            # Delivery cues show as chips beside the words, never as raw [brackets].
            expect(door_row.locator(".vcue-inline")).to_have_text("warmly")
            expect(door_row.locator(".vsaid")).to_contain_text("Come in.")
            expect(page.locator("#visual-view")).not_to_contain_text("[laughs]")
            # The outline lists the opening line and the scene, and the layout toggles hide and show its column.
            expect(page.locator("#outline-scenes .rail-scene")).to_have_count(2)
            expect(page.locator("#speakers .rail-speaker")).to_have_count(2)
            page.locator("#toggle-outline").click()
            expect(page.locator("#outline-col")).to_be_hidden()
            page.locator("#toggle-outline").click()
            expect(page.locator("#outline-col")).to_be_visible()
            page.locator("#writer-tab-paste").click()
            expect(page.locator("#apply-reply")).to_be_visible()
            page.locator("#writer-tab-built").click()
            page.locator("#visual-view .vline", has_text="Only me.").hover()
            page.get_by_role("button", name="Edit line 8 in code", exact=True).click()
            expect(page.locator("#code-view")).to_be_visible()
            assert page.evaluate(caret) == 8
            # Rewrapping after columns appear or the window narrows must grow the editor.
            original_script = page.locator("#script-text").input_value()
            page.locator("#toggle-outline").click()
            page.locator("#toggle-writer").click()
            page.locator("#script-text").fill(("Mia: " + "Some longer dialogue. " * 12 + "\n") * 30)
            fits = "() => { const a = document.getElementById('script-text'); return a.clientHeight >= a.scrollHeight; }"
            page.wait_for_function(fits)
            wide_height = page.locator("#script-text").evaluate("a => a.clientHeight")
            page.locator("#toggle-outline").click()
            page.locator("#toggle-writer").click()
            page.wait_for_function(fits)
            assert page.locator("#script-text").evaluate("a => a.clientHeight") > wide_height
            assert page.evaluate(no_page_scroll)
            page.locator("#toggle-writer").click()
            expect(page.locator("#writer-col")).to_be_hidden()
            page.set_viewport_size({"width": 700, "height": 1000})
            page.locator("#toggle-writer").click()
            expect(page.locator("#writer-col")).to_be_visible()
            page.wait_for_function(fits)
            page.set_viewport_size({"width": 1440, "height": 1000})
            page.locator("#script-text").fill(original_script)
            page.locator("#project").select_option("Night Market")
            expect(page.locator("#script-text")).to_have_value("Mia: Plums!")
            page.locator("#script-text").fill("Mia: A newer line.")
            # Switching projects flushes even a still-debounced edit.
            page.locator("#project").select_option("Second")
            expect(page.locator("#script-text")).to_have_value("Mia: Another draft.\nMia: Second line.\nMia: Third line.")
            assert fixture.store.soundstage_project("Night Market")[0]["text"] == "Mia: A newer line."
            page.locator("#step-cast").click()
            expect(page.locator("#cast-grid")).to_be_visible()
            # Voice preview audio must never flex-collapse to 0px inside the scrolling slot editor.
            expect(page.locator("#slot-editor audio")).to_be_visible()
            page.wait_for_function('() => { const a = document.querySelector("#slot-editor audio"); return a && a.readyState >= 1; }')
            assert page.evaluate("""() => {
              const editor = document.querySelector('#slot-editor').getBoundingClientRect();
              const audio = document.querySelector('#slot-editor audio').getBoundingClientRect();
              return audio.height >= 40 && audio.top >= editor.top && audio.bottom <= editor.bottom;
            }""")
            assert page.evaluate(no_page_scroll)
            page.locator('#cast-layout-toggle button[data-screen-layout="overview"]').click()
            expect(page.locator("#screen-cast .cast-side")).to_be_hidden()
            expect(page.locator("#cast-voices-card")).to_be_visible()
            expect(page.locator("#cast-sounds-card")).to_be_visible()
            page.locator('#cast-layout-toggle button[data-screen-layout="finetune"]').click()
            expect(page.locator("#cast-rail-tabs")).to_be_visible()
            page.locator('#cast-rail-tabs button[data-view="sounds"]').click()
            expect(page.locator("#cast-voices-card")).to_be_hidden()
            expect(page.locator("#cast-sounds-card")).to_be_visible()
            page.locator('#cast-rail-tabs button[data-view="voices"]').click()
            expect(page.locator("#cast-voices-card")).to_be_visible()
            expect(page.locator("#cast-sounds-card")).to_be_hidden()
            page.locator('#cast-layout-toggle button[data-screen-layout="split"]').click()
            expect(page.locator("#cast-voices-card")).to_be_visible()
            expect(page.locator("#cast-sounds-card")).to_be_visible()
            expect(page.locator("#slot-editor")).to_be_visible()
            page.locator("#open-library").click()
            expect(page.locator("#library-dialog")).to_be_visible()
            page.locator("#library-close").click()
            # Add sound lists the new, empty slot and selects it.
            page.locator("#add-sound").click()
            expect(page.locator('#sound-table tr[aria-selected="true"]')).to_contain_text("Sound 1")
            page.locator("#project").select_option("Night Market")
            # Generated projects default to the dedicated 5th Timeline tab; Generation Center opens cleanly.
            expect(page.locator("#step-mix")).to_contain_text("Speech tracks")
            expect(page.locator("#step-illustrate")).to_contain_text("Visual shots")
            expect(page.locator("#step-timeline")).to_contain_text("Timeline")
            expect(page.locator("#gen-center-open")).to_be_visible()
            page.locator("#gen-center-open").click()
            expect(page.locator("#gen-center-dialog")).to_be_visible()
            expect(page.locator("#gen-center-body")).to_contain_text("Speech Tracks & Mix")
            expect(page.locator('#gen-center-body [data-gen-setting="tts"]')).to_be_visible()
            expect(page.locator('#gen-center-body [data-gen-setting="voice"]')).to_be_visible()
            expect(page.locator('#gen-center-body [data-gen-setting="sfx"]')).to_be_visible()
            expect(page.locator('#gen-center-body [data-gen-setting="image"]')).to_be_visible()
            expect(page.locator('#gen-center-body [data-gen-setting="depth"]')).to_be_visible()
            page.locator('#gen-center-body [data-gen-setting="tts"]').click()
            expect(page.locator("#gen-center-dialog")).to_be_hidden()
            expect(page.locator("#screen-mix")).to_be_visible()
            expect(page.locator("#mix-sound-panel")).to_be_visible()

            page.locator("#step-timeline").click()
            expect(page.locator("#player .player-title")).to_be_visible()
            # Dedicated Timeline tab shows full multi-track timeline, live stage, quick-jumps in bottom actionbar, and no scroll.
            expect(page.locator("#player-view-switch")).to_have_count(0)
            expect(page.locator("#player .player-timeline-wrap")).to_be_visible()
            expect(page.locator("#player .compact-scrub-wrap")).to_be_hidden()
            expect(page.locator(".actionbar #timeline-selection-bar")).to_be_visible()
            expect(page.locator("#still-back")).to_be_visible()
            expect(page.get_by_role("button", name="Video", exact=True)).to_have_count(0)
            assert page.evaluate("() => { const s = document.querySelector('.player-timeline-scroll'); return s.scrollHeight <= s.clientHeight; }")
            assert page.evaluate(no_page_scroll)
            # Double-clicking a line clip on Timeline jumps to Speech tracks (compact player + Lines + Audio Chain).
            page.locator('#lanes .clip[data-line="0"]').dblclick()
            expect(page.locator("#screen-mix")).to_be_visible()
            expect(page.locator("#screen-mix .mix-columns")).to_be_visible()
            expect(page.locator("#player .player-timeline-wrap")).to_be_hidden()
            expect(page.locator("#player .compact-scrub-wrap")).to_be_visible()
            expect(page.locator("#inspector .audio-chain")).to_be_visible()
            expect(page.get_by_role("heading", name="Illustrated video", exact=True)).to_be_visible()
            assert page.evaluate("() => { const m = document.getElementById('screen-mix'); return m.scrollHeight <= m.clientHeight; }")
            assert page.evaluate("""() => {
              const player = document.getElementById('player').getBoundingClientRect();
              const side = document.querySelector('#screen-mix .mix-side').getBoundingClientRect();
              const lines = document.querySelector('#screen-mix .lines').getBoundingClientRect();
              return Math.abs(player.top - side.top) <= 2 && player.right <= side.left && side.height > lines.height;
            }""")
            assert page.evaluate(no_page_scroll)
            # Two clicks before the POST answers must only enqueue one remix.
            starts = []
            page.route("**/soundstage/api/speak?*", lambda route: starts.append(route))
            with page.expect_request("**/soundstage/api/speak?*"):
                page.locator("#remix").evaluate("(button) => { button.click(); button.click(); }")
            starts[0].fulfill(status=409, json={"error": "Already running"})
            expect(page.locator("#toast")).to_contain_text("Already running")
            assert len(starts) == 1
            page.unroute("**/soundstage/api/speak?*")
            page.locator("#mix-tab-sound").click()
            expect(page.locator("#mix-sound-panel")).to_be_visible()
            expect(page.locator("#inspector")).to_be_hidden()
            page.locator("#mix-tab-line").click()
            expect(page.locator("#inspector")).to_be_visible()
            expect(page.locator("#mix-sound-panel")).to_be_hidden()
            # Double-clicking a line row jumps back to Timeline focused on that clip.
            page.locator('#lines .line[data-line="0"]').dblclick()
            expect(page.locator("#screen-timeline")).to_be_visible()
            expect(page.locator("#player .player-timeline-wrap")).to_be_visible()
            expect(page.locator('#lanes .clip[data-line="0"]')).to_have_class("clip active picked")
            # Double-clicking a speaker lane header jumps to Cast & sounds for that speaker.
            page.locator('.lane-name[data-speaker="Mia"]').dblclick()
            expect(page.locator("#screen-cast")).to_be_visible()
            expect(page.locator("#slot-editor")).to_be_visible()
            # Double-clicking a shot clip on Timeline jumps to Visual shots with full-width visual lanes (no compact video stage).
            page.locator("#step-timeline").click()
            page.locator('#lanes .shot-clip[data-shot="0"]').dblclick()
            expect(page.locator("#screen-illustrate")).to_be_visible()
            expect(page.locator("#screen-illustrate .illustrate-columns")).to_be_visible()
            expect(page.locator("#player .video-area")).to_be_hidden()
            expect(page.locator("#player .compact-scrub-wrap.is-visual-compact")).to_be_visible()
            expect(page.locator("#compact-lanes .shot-clip")).to_have_count(2)
            expect(page.locator("#shot-inspector .shot-spoken-box")).to_be_visible()
            assert page.evaluate("() => { const m = document.getElementById('screen-illustrate'); return m.scrollHeight <= m.clientHeight; }")
            assert page.evaluate("""() => {
              const player = document.getElementById('player').getBoundingClientRect();
              const side = document.querySelector('#screen-illustrate .illustrate-side').getBoundingClientRect();
              const main = document.getElementById('illustrate-main').getBoundingClientRect();
              return Math.abs(player.top - side.top) <= 2 && player.right <= side.left && side.height > main.height;
            }""")
            assert page.evaluate(no_page_scroll)
            # Double-clicking a shot clip in Visual shots' compact visual strip jumps back to Timeline.
            page.locator('#compact-lanes .shot-clip[data-shot="1"]').dblclick()
            expect(page.locator("#screen-timeline")).to_be_visible()
            expect(page.locator('#lanes .shot-clip[data-shot="1"]')).to_have_class(re.compile(r"\bpicked\b"))
            page.locator("#step-illustrate").click()
            # Double-clicking a shot row also jumps back to Timeline focused on that shot clip.
            page.locator('#shot-list .shot-row[data-shot="0"]').dblclick()
            expect(page.locator("#screen-timeline")).to_be_visible()
            expect(page.locator("#player .player-timeline-wrap")).to_be_visible()
            expect(page.locator('#lanes .shot-clip[data-shot="0"]')).to_have_class(re.compile(r"\bpicked\b"))
            page.locator("#step-mix").click()
            expect(page.locator("#lines .line")).to_have_count(1)
            page.locator("#project").select_option("Legacy Mix")
            expect(page.locator("#player .player-title")).to_contain_text("Legacy Mix")
            expect(page.locator("#toast")).not_to_contain_text("reading 'end'")
            page.locator("#project").select_option("Night Market")
            expect(page.locator("#player .player-title")).to_contain_text("Night Market")
            page.locator("#step-timeline").click()
            expect(page.locator("#still-back")).to_be_visible()
            page.get_by_role("button", name="Larger subtitles", exact=True).click()
            page.locator("#project").select_option("Second")
            expect(page.locator("#project")).to_have_value("Second")
            expect(page.locator("#project-state")).to_have_text("Draft")
            assert fixture.store.soundstage_project("Night Market")[0]["video_subtitle_size"] == 110
            assert "video_subtitle_size" not in fixture.store.soundstage_project("Second")[0]
            # Failed autosaves retain the draft and prevent switching; retry saves it.
            page.locator("#step-script").click()
            page.route("**/soundstage/api/project/script?*", lambda route: route.fulfill(status=503, json={"error": "offline"}))
            page.locator("#script-text").fill("Mia: Keep this unsaved draft.")
            expect(page.locator("#save-state")).to_have_text("Not saved")
            page.locator("#project").select_option("Night Market")
            expect(page.locator("#project")).to_have_value("Second")
            expect(page.locator("#script-text")).to_have_value("Mia: Keep this unsaved draft.")
            page.unroute("**/soundstage/api/project/script?*")
            page.locator("#project").select_option("Night Market")
            expect(page.locator("#project-state")).to_have_text("Generated")
            assert fixture.store.soundstage_project("Second")[0]["text"] == "Mia: Keep this unsaved draft."
            # A same-project refresh must refetch if edits saved after its snapshot.
            page.locator("#step-script").click()
            delayed = []

            def edit_during_refresh(route):
                if delayed:
                    route.continue_()
                    return
                delayed.append(True)
                response = route.fetch()
                page.locator("#script-text").fill("Mia: Edited during refresh.")
                route.fulfill(response=response)

            page.route("**/soundstage/api/project?*", edit_during_refresh)
            page.locator("#project").select_option("Night Market")
            expect(page.locator("#script-text")).to_have_value("Mia: Edited during refresh.")
            expect(page.locator("#save-state")).to_have_text("All changes saved")
            page.wait_for_load_state("networkidle")
            expect(page.locator("#script-text")).to_have_value("Mia: Edited during refresh.")
            assert fixture.store.soundstage_project("Night Market")[0]["text"] == "Mia: Edited during refresh."
            page.unroute("**/soundstage/api/project?*")

            # A batch moving to the next item must not override a manual switch in flight.
            items = [{"name": "Night Market", "state": "producing"}, {"name": "Scenes", "state": "waiting"}]
            batch = {"id": "test-batch", "active": True, "current": "Night Market", "finished": 0, "items": items}
            page.route("**/soundstage/api/batch?projects=false", lambda route: route.fulfill(json={"batch": batch}))
            page.reload(wait_until="networkidle")
            expect(page.locator("#batch-state")).to_contain_text("Night Market")
            held_projects = []
            page.route("**/soundstage/api/project?name=Second", lambda route: held_projects.append(route))
            with page.expect_request("**/soundstage/api/project?name=Second"):
                page.locator("#project").select_option("Second")
            expect(page.locator("#project-state")).to_have_text("Opening…")
            batch.update(current="Scenes", finished=1)
            items[0]["state"] = "done"
            items[1]["state"] = "producing"
            expect(page.locator("#batch-state")).to_contain_text("Scenes")
            expect(page.locator("#project")).to_have_value("Second")

            # The new script is usable while its library request is still in flight.
            held_library = []
            page.route("**/soundstage/api/library?*", lambda route: held_library.append(route))
            with page.expect_request("**/soundstage/api/library?*"):
                held_projects[0].continue_()
            expect(page.locator("#project-state")).to_have_text("Draft")
            expect(page.locator("#script-text")).to_have_value("Mia: Keep this unsaved draft.")
            held_library[0].continue_()
            page.locator("#step-cast").click()
            expect(page.locator("#cast-music-card #music-enabled")).to_be_checked()
            volume = page.locator("#music-volume")
            ducking = page.locator("#music-ducking")
            expect(volume).to_have_value("18")
            expect(ducking).to_be_checked()
            volume.press("ArrowRight")
            ducking.uncheck()
            expect(page.locator("#music-volume-value")).to_have_text("19%")
            expect(page.locator("#save-state")).to_have_text("All changes saved")
            music = fixture.store.soundstage_project("Second")[0]
            assert music["music_volume"] == 19 and music["music_ducking"] is False
            page.locator("#music-enabled").uncheck()
            expect(volume).to_be_hidden()
            expect(page.locator("#save-state")).to_have_text("All changes saved")
            assert fixture.store.soundstage_project("Second")[0]["music_enabled"] is False
            # Project mutations already return the complete snapshot needed to open it.
            page.unroute("**/soundstage/api/library?*")
            reads = []
            page.on("request", lambda request: reads.append(request.url) if "/api/project?name=" in request.url else None)
            page.locator("#new-project").click()
            page.locator("#new-name").fill("Studio")
            page.locator("#new-name").press("Enter")
            expect(page.locator("#project")).to_have_value("Studio")
            for action, name in (("rename", "Studio Two"), ("duplicate", "Studio Copy")):
                page.locator("#project-menu summary").click()
                page.once("dialog", lambda dialog: dialog.accept(name))
                page.locator(f"#project-{action}").click()
                expect(page.locator("#project")).to_have_value(name)
            assert not reads, reads
            assert not errors, errors
            browser.close()
        print("PASS: modules, all page steps, still playback/subtitles, music controls, save-on-switch, and project loading races")
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
        fixture.doCleanups()


if __name__ == "__main__":
    run()
