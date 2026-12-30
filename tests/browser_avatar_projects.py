"""Avatar editor regression test using the real CPU page and a temporary store."""

import os

from fastapi import FastAPI
from playwright.sync_api import expect, sync_playwright

from h3_app.jobs import JOBS
from h3_app.vidu_s3 import projects
from h3_app.workspace_store import install_owner_cookie
from h3_ui.avatar import AvatarPageServices, install_avatar_page
from tests.test_project_transfer import _make_workspace, _serve_fastapi


def test_avatar_project_switch(tmp_path, monkeypatch):
    runtime, store = _make_workspace(tmp_path)
    monkeypatch.setattr(JOBS, "store", store)
    app = FastAPI()
    install_owner_cookie(app, store)
    install_avatar_page(app, services=AvatarPageServices(runtime=lambda: runtime, free_gpu=lambda: None, gpu=False))
    first, second = [
        projects.save_project(store.root, "artist", projects.default_project(name))["id"]
        for name in ("First", "Second")
    ]
    with _serve_fastapi(app) as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("H3_BROWSER_CHANNEL"))
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        page.route("https://**/*", lambda route: route.abort())
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{url}/avatar/?project={first}")
        picker = page.locator("#project-select")
        brief = page.locator("#direction-brief")
        expect(picker).to_have_value(first)
        brief.fill("Keep this direction")
        picker.select_option(second)
        expect(brief).to_have_value("")
        assert projects.load_project(store.root, "artist", first)["direction_brief"] == "Keep this direction"
        picker.select_option(first)
        expect(brief).to_have_value("Keep this direction")
        brief.fill("Retry after failure")
        page.route("**/avatar/api/projects", lambda route: route.fulfill(status=503, json={"detail": "Busy"}), times=1)
        picker.select_option(second)
        expect(picker).to_have_value(first)
        expect(brief).to_have_value("Retry after failure")
        page.once("dialog", lambda dialog: dialog.accept("Third"))
        page.locator("#new-project").click()
        expect(brief).to_have_value("")
        assert projects.load_project(store.root, "artist", first)["direction_brief"] == "Retry after failure"
        assert len(projects.list_projects(store.root, "artist")) == 3
        projects.rename_project(store.root, "artist", first, "Renamed on server")
        page.locator("#refresh-projects").click()
        expect(picker).to_contain_text("Renamed on server")
        assert not errors
        browser.close()
