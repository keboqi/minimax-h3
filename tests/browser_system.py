"""System page regressions with stubbed APIs. Run with python tests/browser_system.py."""

import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "h3_ui/system/page"


def run(id_, status, *, active=False, revision=0, **data):
    return {"id": id_, "status": status, "revision": revision, "active": active, **data}


def check_system_page(browser):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    local_board = {
        "kind": "storyboard",
        "id": "board",
        "name": "Local board",
        "has_thumbnail": True,
        "thumb_fit": "cover",
        "thumbnail_url": "/system/api/projects/thumbnail?kind=storyboard&id=board",
    }
    local_host = {
        "kind": "virtual_host",
        "id": "custom-local-vh",
        "name": "Local Maya",
        "has_thumbnail": True,
        "thumb_fit": "portrait",
        "thumbnail_url": "/system/api/projects/thumbnail?kind=virtual_host&id=custom-local-vh",
    }
    broken_proj = {
        "kind": "soundstage",
        "id": "broken-thumb",
        "name": "Broken Thumb Stage",
        "has_thumbnail": True,
        "thumb_fit": "cover",
        "thumbnail_url": "/system/api/projects/thumbnail?kind=soundstage&id=broken-thumb",
    }
    # Minimal 1x1 PNG
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    runs = {"unload": run("old-unload", "Finished", backend={"mode": "workshop"})}
    polls = 0
    model_reads = 0
    peer_reads = 0
    backend_reads = 0
    pushed = []

    def api(route):
        nonlocal polls, model_reads, peer_reads, backend_reads
        path = route.request.url.split("/system/api/", 1)[1]
        route_path = path.split("?", 1)[0]
        method = route.request.method
        if route_path == "projects/thumbnail":
            if "broken-thumb" in path:
                return route.fulfill(status=404, body=b"not found")
            return route.fulfill(status=200, content_type="image/png", body=tiny_png)
        if route_path == "projects/remote/thumbnail":
            return route.fulfill(status=200, content_type="image/png", body=tiny_png)
        if path == "backend":
            backend_reads += 1
            used = 25 if backend_reads == 1 else 10
            return route.fulfill(json={"backend": {
                "mode": "studio", "status_label": "Connected", "gpu": "Test GPU",
                "can_unload_vram": True,
                "vram": {"used_gib": used, "free_gib": 80 - used, "total_gib": 80, "used_pct": used / 80 * 100},
                "capabilities": [
                    {"label": "Sparse attention", "value": "Sage 2"},
                    {"label": "Dense attention", "value": "Flash 3"},
                ],
                "workers": {"dub_tools": "stopped", "lip_sync": "idle"},
            }})
        if path == "models":
            model_reads += 1
            if model_reads == 1:
                return route.fulfill(status=503, json={"error": "Inventory unavailable"})
            return route.fulfill(json={"items": [], "present_count": 0, "total_count": 0, "missing_count": 0})
        if path == "scan":
            runs["scan"] = run("scan", "Scanning", active=True)
        if path == "unload":
            runs["unload"] = run("new-unload", "Unloading", active=True)
        if path == "run":
            polls += 1
            if runs.get("scan", {}).get("active") and polls >= 3:
                runs["scan"] = run("scan", "Scan complete", revision=1)
            if runs["unload"]["active"]:
                runs["unload"] = run("new-unload", "Unloaded", revision=1, backend={"mode": "workshop"})
        if path == "projects/remote":
            peer_reads += 1
            body = route.request.post_data_json or {}
            if body.get("url"):
                return route.fulfill(json={"app": "Remote Studio", "push": True, "projects": [local_board] if len(pushed) > 1 else []})
            return route.fulfill(json={"projects": [local_board] if pushed else []})
        if path == "projects/import":
            body = route.request.post_data_json or {}
            pushed.append(body)
            runs["import"] = run(
                f"push-{len(pushed)}", "Finished",
                direction="push", peer_id=body.get("peer_id"), url=body.get("url"),
                message="Sent projects.",
            )
        if path in {"run", "session", "scan", "unload", "projects/import"}:
            return route.fulfill(json={"runs": runs, "tailscale_projects": True})
        payloads = {
            "projects": {"projects": [local_board, local_host, broken_proj], "counts": {"all": 3, "storyboard": 1, "virtual_host": 1, "soundstage": 1}},
            "projects/tailscale": {"peers": [{"id": "test-peer", "name": "Test Workshop"}]},
            "jobs": {"jobs": [], "counts": {"queued": 0, "active": 0, "completed": 0, "needs_attention": 0, "cancelled": 0, "total": 0}},
            "engines": {"engines": [
                {"id": "drama3", "label": "Soundstage (Drama 3)", "tasks": ["Soundstage"], "tasks_display": "Soundstage", "group": "production", "runtime": "h3_serve", "runtime_label": "Unified h3-serve", "tela_supported": False, "description": "Speech"},
                {"id": "h3", "label": "MiniMax H3", "tasks": ["Video", "Image"], "tasks_display": "Video · Image", "group": "video", "runtime": "comfyui", "runtime_label": "ComfyUI", "tela_supported": True, "description": "Video"},
            ]},
            "serve": {"serve": {
                "engine": "h3-serve",
                "state": "standby",
                "state_label": "Standby (starts on demand)",
                "base_url": "http://127.0.0.1:8090",
                "port": 8090,
                "is_remote": False,
                "loaded_models": [],
                "ready_count": 0,
                "sleeping_count": 0,
                "runner_count": 23,
                "runners": [{"kind": "drama3", "label": "Drama 3", "group": "Speech & Audio", "detail": "NVFP4 / FP8 TTS"}],
                "can_control": False,
            }},
            "tela": {"tela": {
                "engine": "tela",
                "version": "v0.6.1",
                "mode": "auto",
                "mode_label": "Auto",
                "modes": [
                    {"id": "auto", "label": "Auto", "badge": "Recommended", "description": "Auto-route to Tela on sm_120."},
                    {"id": "tela", "label": "Tela", "badge": "Native sm_120", "description": "Prefer Tela sidecar."},
                    {"id": "comfyui", "label": "ComfyUI", "badge": "Workflows only", "description": "Use ComfyUI only."},
                ],
                "state": "standby",
                "state_label": "Standby (starts on demand)",
                "port": 8192,
                "base_url": "http://127.0.0.1:8192",
                "cpu_only": False,
                "hardware_available": True,
                "hardware_reason": "Bundled Tela sm_120 runtime ready on RTX PRO 6000",
                "routing_enabled": True,
                "routing_reason": "Bundled Tela sm_120 runtime ready on RTX PRO 6000",
                "binary_installed": False,
                "bundled_available": True,
                "running": False,
                "vram_loaded": False,
                "jobs_in_progress": 0,
                "can_control": False,
                "can_free_vram": False,
                "capabilities": {
                    "supported": ["Conditioning modes: T2VA, FL2VA, Ref2VA"],
                    "comfyui_only": ["Ideogram 4.6 Magic Prompt"],
                },
            }},
            "llm": {"llm": {}},
            "gemini-key": {"gemini_key": {}},
            "hf-token": {"hf_token": {}},
            "drama3": {"drama3": {}},
            "zonos3": {"zonos3_small": {"backends": [], "precisions": []}},
        }
        assert method == "GET", (path, method)
        route.fulfill(json=payloads[path])

    def static(route):
        name = route.request.url.rsplit("/", 1)[1]
        if name == "common.js":
            return route.fulfill(path=ROOT / "h3_ui/page_static/common.js")
        route.fulfill(path=ASSETS / (name or "index.html"))

    page.route("https://system.test/system/*", static)
    page.route("https://system.test/system/api/**", api)
    page.goto("https://system.test/system/")
    expect(page.locator("#tile-vram-val")).to_have_text("25.0 / 80.0 GiB used")
    expect(page.locator("#tile-vram-sub")).to_have_text("55.0 GiB free")
    expect(page.locator("#gpu-command-body")).to_contain_text("Test GPU")
    expect(page.locator("#serve-overview-pill")).to_have_text("Standby (starts on demand)")
    expect(page.locator("#tela-overview-pill")).to_have_text("Standby (starts on demand)")
    expect(page.locator("#comfy-overview-pill")).to_have_text("Connected")

    # Verify 4-tier master-detail runtime deck switches inline inspector cleanly.
    expect(page.locator("#serve-runtime-panel")).to_be_visible()
    expect(page.locator("#tela-runtime-panel")).to_be_hidden()
    page.locator('#runtime-tier-tabs button[data-tier="tela"]').click()
    expect(page.locator("#tela-runtime-panel")).to_be_visible()
    expect(page.locator("#tela-modes")).to_be_visible()
    page.locator('#runtime-tier-tabs button[data-tier="comfyui"]').click()
    expect(page.locator("#comfy-runtime-panel")).to_be_visible()
    expect(page.locator("#runtime-caps")).to_be_visible()
    page.locator('#runtime-tier-tabs button[data-tier="workers"]').click()
    expect(page.locator("#workers-runtime-panel")).to_be_visible()
    expect(page.locator("#workers-basalt-card")).to_be_visible()
    page.locator('#runtime-tier-tabs button[data-tier="h3_serve"]').click()
    expect(page.locator("#serve-runtime-panel")).to_be_visible()

    page.get_by_role("tab", name="Maintenance").click()
    page.get_by_role("button", name="Scan historical media").click()
    page.get_by_role("tab", name="Projects").click()
    # Local Virtual Host thumbnail loads cleanly; 404 thumbnail falls back to kind badge.
    vh_row = page.locator(".prow", has_text="Local Maya")
    expect(vh_row.locator(".project-thumb img")).to_be_visible()
    page.wait_for_function("() => { const img = document.querySelector('.prow .project-thumb.kind-virtual_host img'); return img && img.complete && img.naturalWidth > 0; }")
    broken_row = page.locator(".prow", has_text="Broken Thumb Stage")
    expect(broken_row.locator(".kind-badge.kind-soundstage")).to_be_visible()
    page.locator(".prow", has_text="Local board").get_by_role("button", name="Rename").click()
    rename = page.get_by_role("textbox", name="New project name")
    rename.fill("A draft name")
    expect(page.locator("#scan-status")).to_have_text("Scan complete")
    expect(rename).to_be_focused()
    expect(rename).to_have_value("A draft name")
    rename.press("Escape")

    page.get_by_role("button", name="Push there").click()
    page.get_by_role("checkbox", name="Select Local board").check()
    page.get_by_role("button", name="Review push of 1 project").click()
    page.get_by_role("checkbox", name="Select Local board").uncheck()
    expect(page.get_by_role("group", name="Storyboard takes")).to_be_hidden()
    page.get_by_role("checkbox", name="Select Local board").check()
    expect(page.locator("#transfer-destination")).to_contain_text("Test Workshop")
    page.get_by_role("button", name="Without takes").click()
    page.get_by_role("button", name="Push 1 project").click()
    page.get_by_role("button", name="New transfer").click()
    page.get_by_role("button", name="Swap direction").click()
    expect(page.locator("#remote-projects-list")).to_contain_text("Local board")
    assert pushed[0]["storyboard_takes"] == "none"
    assert pushed[0]["direction"] == "push"
    assert peer_reads == 2

    # Switch from Tailscale to URL mode, connect to a URL, and push via URL.
    page.set_viewport_size({"width": 1440, "height": 900})
    page.get_by_role("button", name="Back to projects").click()
    main_box = page.locator("#projects-manage .main-col").bounding_box()
    aside_box = page.locator("#projects-manage .aside-col").bounding_box()
    assert main_box and aside_box and aside_box["width"] >= 420 and main_box["width"] >= 500 and abs(main_box["y"] - aside_box["y"]) < 20, (main_box, aside_box)

    page.get_by_role("button", name="URL", exact=True).click()
    expect(page.locator("#remote-url")).to_be_visible()
    page.locator("#remote-url").fill("https://remote.studio.test")
    page.get_by_role("button", name="Connect", exact=True).click()
    expect(page.locator("#conn-name")).to_have_text("Remote Studio")
    page.get_by_role("button", name="Push there").click()
    page.get_by_role("button", name="Review push of 1 project").click()
    expect(page.locator("#transfer-destination")).to_contain_text("Remote Studio")
    page.get_by_role("button", name="Push 1 project").click()
    page.get_by_role("button", name="New transfer").click()
    page.get_by_role("button", name="Swap direction").click()
    expect(page.locator("#remote-projects-list")).to_contain_text("Local board")
    assert pushed[1]["url"] == "https://remote.studio.test"
    assert pushed[1]["direction"] == "push"
    assert not pushed[1].get("peer_id")
    assert peer_reads == 4

    # Switch back to Tailscale mode easily.
    page.get_by_role("button", name="Back to projects").click()
    page.get_by_role("button", name="Tailscale", exact=True).click()
    expect(page.locator("#tailscale-peers")).to_be_visible()

    page.get_by_role("tab", name="Models & Engines").click()
    expect(page.locator("#models-load")).to_contain_text("Inventory unavailable")
    page.get_by_role("button", name="Retry").click()
    expect(page.locator("#models-content")).to_be_visible()
    expect(page.locator("#models-kpi-strip")).to_be_visible()
    expect(page.locator("#models-runtime-filters")).to_be_visible()
    page.locator('#models-subtabs button[data-subtab="engines"]').click()
    expect(page.get_by_role("heading", name="Engine capabilities (2)")).to_be_visible()
    expect(page.locator("#engine-runtime-filters")).to_be_visible()
    page.locator("#engine-runtime-filters").get_by_role("button", name="Unified h3-serve 1").click()
    expect(page.locator("#engines-grid")).to_contain_text("Soundstage (Drama 3)")
    expect(page.locator("#engines-grid")).not_to_contain_text("MiniMax H3")
    page.locator("#engine-runtime-filters").get_by_role("button", name="All runtimes 2").click()

    page.get_by_role("tab", name="Serving & Keys").click()
    expect(page.locator("#llm-content")).to_be_visible()
    expect(page.locator("#drama3-content")).to_be_visible()
    expect(page.locator("#zonos3-serving-form")).to_be_visible()

    page.locator('#serving-subtabs button[data-subtab="credentials"]').click()
    expect(page.locator("#gemini-key-form")).to_be_visible()
    expect(page.locator("#hf-token-form")).to_be_visible()
    expect(page.locator("#openai-key-form")).to_be_visible()

    page.get_by_role("tab", name="Jobs").click()
    expect(page.locator("#jobs-filter-pills")).to_be_visible()
    page.locator("#jobs-filter-pills").get_by_role("button", name="Active 0").click()
    expect(page.locator("#jobs-filter")).to_have_value("active")
    page.locator("#jobs-filter-pills").get_by_role("button", name="All 0").click()
    expect(page.locator("#jobs-filter")).to_have_value("all")

    page.get_by_role("tab", name="Runtime & GPU").click()
    page.get_by_role("button", name="Unload all models / free VRAM").click()
    expect(page.locator("#tile-vram-val")).to_have_text("10.0 / 80.0 GiB used")
    # Verify remote project type filter and virtual host transfer wording.
    remote_host = {
        "kind": "virtual_host",
        "id": "custom-host-1",
        "name": "Host Maya",
        "has_thumbnail": True,
        "thumb_fit": "portrait",
        "thumbnail_url": "/system/api/projects/remote/thumbnail?token=t1&kind=virtual_host&id=custom-host-1",
    }
    remote_board = {"kind": "storyboard", "id": "remote-board", "name": "Remote board"}
    page.unroute("https://system.test/system/api/**")
    vh_payloads = []

    def api_vh(route):
        path = route.request.url.split("/system/api/", 1)[1]
        if path == "projects/remote":
            return route.fulfill(json={
                "app": "Remote Studio",
                "push": True,
                "projects": [remote_board, remote_host],
            })
        if path == "projects/import":
            body = route.request.post_data_json or {}
            vh_payloads.append(body)
            runs["import"] = run(
                "import-vh", "Importing Virtual Host Host Maya…",
                active=True, direction="pull", url=body.get("url"),
                items=[{"index": 0, "kind": "virtual_host", "id": "custom-host-1", "name": "Host Maya", "state": "active", "phase": "Downloading", "progress": 0.4}],
            )
            return route.fulfill(json={"runs": runs, "tailscale_projects": True})
        if path == "run":
            return route.fulfill(json={"runs": runs, "tailscale_projects": True})
        return api(route)

    page.route("https://system.test/system/api/**", api_vh)
    page.get_by_role("tab", name="Projects").click()
    page.get_by_role("button", name="URL", exact=True).click()
    page.locator("#remote-url").fill("https://vh.studio.test")
    page.get_by_role("button", name="Connect", exact=True).click()
    page.get_by_role("button", name="Choose projects to import").click()
    kind_bar = page.locator("#review-kind-filters")
    expect(kind_bar).to_be_visible()
    expect(page.locator("#remote-projects-list")).to_contain_text("1 virtual host")
    kind_bar.get_by_role("button", name="Virtual Host 1").click()
    expect(page.locator("#remote-projects-list")).to_contain_text("Host Maya")
    expect(page.locator("#remote-projects-list")).not_to_contain_text("Remote board")
    expect(page.locator("#remote-projects-list .project-thumb img")).to_be_visible()
    page.wait_for_function("() => { const img = document.querySelector('#remote-projects-list .project-thumb img'); return img && img.complete && img.naturalWidth > 0; }")
    page.get_by_role("checkbox", name="Select Host Maya").check()
    expect(page.locator("#remote-import-btn")).to_have_text("Import 1 virtual host")
    page.locator("#remote-import-btn").click()
    expect(page.locator("#remote-progress")).to_contain_text("Importing 1 virtual host")
    assert vh_payloads and vh_payloads[0]["items"][0]["kind"] == "virtual_host"

    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as playwright:
        executable = os.getenv("H3_BROWSER_EXECUTABLE")
        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        if not executable and chrome.is_file():
            executable = str(chrome)
        browser = playwright.chromium.launch(executable_path=executable)
        try:
            check_system_page(browser)
        finally:
            browser.close()
