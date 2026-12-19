"""Check workspace popups against the outer viewport of a tall embedded page."""

from pathlib import Path

from playwright.sync_api import sync_playwright


def run():
    ui = Path(__file__).resolve().parents[1] / "h3_ui"
    with sync_playwright() as playwright:
        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(viewport={"width": 1000, "height": 700})
        page.set_content('<body style="margin:0;padding-top:120px">'
                         '<iframe style="width:100%;height:3200px;border:0"></iframe>')
        frame = page.frames[1]
        frame.set_content('<dialog class="library"><button>Close</button></dialog>'
                          '<div id="toast" class="toast" hidden></div>')
        frame.add_style_tag(path=ui / "h3/page/app.css")
        frame.add_script_tag(path=ui / "page_static/common.js")
        dialog = frame.locator("dialog")
        dialog.evaluate("d => d.showModal()")
        for scroll, height in [(0, 700), (1750, 700), (1750, 450)]:
            page.set_viewport_size({"width": 1000, "height": height})
            page.evaluate("y => window.scrollTo(0, y)", scroll)
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            box = dialog.bounding_box()
            center = (height + max(0, 120 - scroll)) / 2
            assert abs(box["y"] + box["height"] / 2 - center) < 1, box
        dialog.evaluate("""d => {
            d.close();
            d.firstChild.style.height = '1500px';
            d.showModal();
        }""")
        box = dialog.bounding_box()
        assert box["y"] >= 15 and box["y"] + box["height"] <= 435, box
        assert dialog.evaluate("d => d.scrollHeight > d.clientHeight")
        dialog.evaluate("d => d.close()")
        frame.evaluate("H3PageCommon.createToast().toast('Saved')")
        box = frame.locator("#toast").bounding_box()
        assert abs(box["y"] + box["height"] - 430) < 1, box
        frame.add_style_tag(path=ui / "page_static/audio_kit.css")
        frame.evaluate("""() => document.body.insertAdjacentHTML('beforeend',
            '<div class="h3-ak-modal-backdrop"><div class="h3-ak-modal" style="height:1500px"></div></div>')""")
        box = frame.locator(".h3-ak-modal").bounding_box()
        assert box["y"] >= 15 and box["y"] + box["height"] <= 435, box
        browser.close()


if __name__ == "__main__":
    run()
