import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import vm from "node:vm";

const commonSource = readFileSync(new URL("../h3_ui/page_static/common.js", import.meta.url), "utf8");
const persistenceSource = readFileSync(new URL("../h3_ui/persistence.py", import.meta.url), "utf8");

function loadCommon() {
  const ctx = {
    document: {head: null, getElementById: () => null},
    window: {},
    innerHeight: 900,
    setTimeout,
    clearTimeout,
  };
  ctx.globalThis = ctx;
  vm.runInNewContext(commonSource, ctx);
  return ctx.H3PageCommon;
}

function makeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  const storage = {
    get length() { return map.size; },
    key(index) { return [...map.keys()][index] ?? null; },
    getItem(key) { return map.has(key) ? map.get(key) : null; },
    setItem(key, value) { map.set(key, String(value)); },
    removeItem(key) { map.delete(key); },
    keys() { return [...map.keys()]; },
  };
  return storage;
}

function makeEnumerableStorage(initial = {}) {
  const data = {...initial};
  Object.defineProperty(data, "removeItem", {
    enumerable: false,
    value(key) { delete data[key]; },
  });
  return data;
}

const ALL_LOCAL_KEYS = {
  "minimax-h3:settings:v3": "encrypted",
  "h3:image-recent-models": "[]",
  "h3:llm-updated-at": "12345",
  "h3_studio_theme": "light",
  "h3_media_density": "compact",
  "h3_motion_guide_links_v1": "{}",
  "h3_podcast_workspace_state": "{}",
  "h3_podcast_mix_host_layout": "split",
  "h3_podcast_mix_transcript_open": "1",
  "h3_vh_stage_width_px": "420",
  "h3_vh_live_prefs_v1": "{}",
  "h3_vh_prefill_abc": "{}",
  "h3-dubbing-page": "{}",
  "h3-dubbing-lipsync-settings": "{}",
  "h3-remake-prefs": "{}",
  "h3-subtitle-translator": "llm",
  "h3-subtitle-model": "gemini",
  "h3-subtitle-hymt-context": "true",
  "h3-subtitle-language": "en",
  "h3-subtitle-layout": "bilingual",
  "h3-storyboard-subtitle-translator": "llm",
  "h3-storyboard-subtitle-model": "gemini",
  "h3-storyboard-hymt-context": "true",
  "h3-storyboard-timeline-compact": "false",
  "h3-storyboard-inspector-width": "520",
  "h3-storyboard-drafts:board-1": "{}",
  "h3-soundstage-project": "demo",
  "h3-soundstage-layout": "{}",
  "h3-soundstage-cast-view": "list",
  "h3-soundstage-stage-layout": "theater",
  "h3-soundstage-stage-split-size": "500",
  "h3-soundstage-stage-stack-size": "320",
  "h3-soundstage-cast-layout": "overview",
  "h3-soundstage-mix-layout": "finetune",
  "h3-soundstage-illustrate-layout": "split",
  "h3-soundstage-mp4": "{}",
  "h3-soundstage-timeline-autoscroll": "0",
  "h3-soundstage-mix-tl-open": "open",
  "h3-soundstage-visual-tl-open": "closed",
  "h3-soundstage-script-view": "visual",
  "h3-soundstage-timeline": "open",
  "h3-soundstage-shot-view": "list",
  "ss:width:cast": "420",
  "ss:width:mix": "380",
  "3d-look": "false",
  "depth-focus": "true",
  "3d-light-type": "rim",
  "3d-light-strength": "0.8",
};

const ALL_SESSION_KEYS = {
  "h3-remake-project": "proj-1",
  "h3-remake-window": "2",
  "h3-remake-draft": "{}",
  "h3-storyboard-translate-subtitles": "true",
  "h3-storyboard-hymt-context": "true",
  "h3-storyboard-review-model": "gemini",
  "h3-storyboard-board": "b-1",
  "h3-storyboard-scene": "s-2",
  "h3-storyboard-announced": "[]",
  "h3_motion_guide_links_v1:clip.mp4": "{}",
  "ss:pending:demo": "{}",
  "ss:recovery:demo": "[]",
};

test("clearBrowserSettings removes every Prism Studio localStorage and sessionStorage key while keeping unrelated keys", () => {
  const {clearBrowserSettings} = loadCommon();
  const local = makeStorage({...ALL_LOCAL_KEYS, unrelated_key: "keep", "other-app:v1": "keep"});
  const session = makeStorage({...ALL_SESSION_KEYS, unrelated_session: "keep"});
  const parentLocal = makeStorage({"minimax-h3:settings:v3": "parent", "h3_studio_theme": "light", keep_parent: "1"});
  const parentSession = makeStorage({"h3-remake-project": "p1", keep_parent_session: "1"});

  const win = {
    localStorage: local,
    sessionStorage: session,
    parent: {localStorage: parentLocal, sessionStorage: parentSession},
  };
  win.top = win.parent;

  clearBrowserSettings(win);

  assert.deepEqual(local.keys(), ["unrelated_key", "other-app:v1"]);
  assert.deepEqual(session.keys(), ["unrelated_session"]);
  assert.deepEqual(parentLocal.keys(), ["keep_parent"]);
  assert.deepEqual(parentSession.keys(), ["keep_parent_session"]);
});

test("clearBrowserSettings ignores cross-origin parent/top access errors", () => {
  const {clearBrowserSettings} = loadCommon();
  const local = makeStorage({"h3_studio_theme": "light", keep: "yes"});
  const win = {
    localStorage: local,
    sessionStorage: makeStorage(),
    get parent() { throw new Error("SecurityError"); },
    get top() { throw new Error("SecurityError"); },
  };
  clearBrowserSettings(win);
  assert.deepEqual(local.keys(), ["keep"]);
});

test("RESET_BROWSER_SETTINGS_JS in persistence.py clears all browser settings and reloads", () => {
  const match = persistenceSource.match(/RESET_BROWSER_SETTINGS_JS\s*=\s*"""([\s\S]*?)"""/);
  assert.ok(match, "RESET_BROWSER_SETTINGS_JS should be defined in persistence.py");
  const local = makeEnumerableStorage({...ALL_LOCAL_KEYS, unrelated: "keep"});
  const session = makeEnumerableStorage({...ALL_SESSION_KEYS, unrelated_s: "keep"});
  let reloaded = false;
  const ctx = {
    confirm: () => true,
    window: {localStorage: local, sessionStorage: session},
    location: {reload() { reloaded = true; }},
    console,
  };
  const fn = vm.runInNewContext(`(${match[1]})`, ctx);
  fn();
  assert.equal(reloaded, true);
  assert.deepEqual(Object.keys(local), ["unrelated"]);
  assert.deepEqual(Object.keys(session), ["unrelated_s"]);
});
