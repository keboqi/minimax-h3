import test from "node:test";
import assert from "node:assert/strict";
import {createVideo} from "../h3_ui/soundstage/page/video.js";

test("the video file button follows the current effects and reduced motion", (t) => {
  const oldWindow = globalThis.window;
  const motion = {matches: false, addEventListener() {}};
  globalThis.window = {matchMedia: () => motion};
  t.after(() => oldWindow === undefined ? delete globalThis.window : globalThis.window = oldWindow);
  const video = {subtitles: true, subtitle_size: 100, stills: {}, effects_revision: "new",
    latest: {current: true, subtitles: 100, effects_revision: "old"}};
  const requested = [];
  const {videoFileButton} = createVideo({state: {project: {video}},
    h: (tag, attrs) => ({tag, ...attrs}), saveVideoToMedia: (enabled) => requested.push(enabled)});

  videoFileButton().onclick();
  video.latest.effects_revision = "new";
  assert.equal(videoFileButton().tag, "a");
  motion.matches = true;
  videoFileButton().onclick();
  video.latest.effects_revision = null;
  assert.equal(videoFileButton().tag, "a");
  assert.deepEqual(requested, [true, false]);
});

test("Illustrate reloads untimed project plans and returns from Characters & places before speech", () => {
  const oldWindow = globalThis.window, oldDocument = globalThis.document;
  globalThis.window = {};
  globalThis.document = {activeElement: null};
  try {
    const h = (tag, attrs = {}, ...children) => ({tag, ...attrs,
      children: children.flat(Infinity).filter((child) => child != null && child !== false)});
    const surfaces = new Map();
    const $ = (id) => {
      if (!surfaces.has(id)) surfaces.set(id, {children: [], open: false,
        contains: () => false,
        setAttribute(key, value) { this[key] = value; },
        replaceChildren(...nodes) { this.children = nodes; }});
      return surfaces.get(id);
    };
    const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
    const text = (node) => typeof node === "object" ? (node.children || []).map(text).join("") : String(node);
    const project = (name, count, engine) => ({name, result: null, video: {
      engine, timing_pending: true, preset: "Custom", orientation: "landscape", limit: count,
      plan: {subjects: [], rows: Array.from({length: count}, (_, index) => ({
        index, status: "todo", beat: `${name} beat ${index}`, prompt: `${name} prompt`,
        transition: "Cut", subjects: [], start: index, end: index + 1,
      }))},
    }});
    const state = {boot: {gpu: true, video: {style_uses: {}, styles: {}, engines: []}},
      project: project("A", 2, "local"), screen: "illustrate", illustrateView: "shots",
      shotPick: 0, shotFilter: "all"};
    const video = createVideo({state, $, h});
    const button = (label) => walk($("illustrate-main")).find((node) => node.tag === "button" && text(node) === label);

    for (const next of [state.project, project("B", 137, "gpt_image"), project("A", 2, "local")]) {
      state.project = next;
      video.renderVideo();
      const count = next.video.plan.rows.length;
      assert.ok(text($("illustrate-main")).includes(`${next.name} beat 0`));
      assert.ok(!text($("illustrate-main")).includes(`${next.name === "A" ? "B" : "A"} beat 0`));
      assert.equal(button("Draw every shot again").disabled, next.video.engine !== "gpt_image");
      button("Characters & places").onclick();
      assert.equal($("illustrate-main")["aria-label"], "Characters and places");
      button(`Shot plan · ${count}`).onclick();
      assert.equal($("illustrate-main")["aria-label"], "Shot plan");
      assert.equal(walk($("illustrate-main")).filter((node) => node.class === "shot-row").length, count);
    }
  } finally {
    if (oldWindow === undefined) delete globalThis.window; else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document; else globalThis.document = oldDocument;
  }
});

test("Enhance visual effects hosts Depth & Normal controls (moved out of How it's drawn)", () => {
  const oldWindow = globalThis.window, oldDocument = globalThis.document;
  globalThis.window = {};
  globalThis.document = {activeElement: null};
  try {
    const h = (tag, attrs = {}, ...children) => ({tag, ...attrs,
      children: children.flat(Infinity).filter((child) => child != null && child !== false)});
    const surfaces = new Map();
    const $ = (id) => {
      if (!surfaces.has(id)) surfaces.set(id, {children: [], open: id === "style-dialog" || id === "effect-pass-dialog",
        contains: () => false,
        showModal() { this.open = true; },
        close() { this.open = false; },
        querySelector: (selector) => selector === ".style-body" ? {scrollTop: 0} : null,
        querySelectorAll: () => [],
        setAttribute(key, value) { this[key] = value; },
        replaceChildren(...nodes) { this.children = nodes; }});
      return surfaces.get(id);
    };
    const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
    const text = (node) => typeof node === "object" ? (node.children || []).map(text).join("") : String(node);
    const calls = [];
    const saved = [];
    const state = {
      boot: {
        gpu: true,
        video: {
          engines: [{id: "qwen", label: "Qwen Image"}],
          depth_models: [{id: "moge3-vitg", label: "MoGe-3 Giant"}, {id: "depthpro2-s", label: "Depth Pro 2 Small"}],
          default_depth_model: "moge3-vitg",
          normal_models: [{id: "off", label: "Off"}, {id: "moge3-vitg", label: "MoGe-3 Giant"}],
          default_normal_model: "moge3-vitg",
          enhancement_presets: {},
          styles: {}, style_groups: [], style_uses: {}, custom_style: "Custom", limits: [1, 64],
        },
      },
      project: {
        name: "History",
        result: {file: "mix.mp3"},
        video: {
          engine: "qwen", depth_model: "moge3-vitg", normal_model: "moge3-vitg", depth_missing: 2, normal_missing: 2,
          preset: "Custom", style: "", orientation: "landscape", limit: 2, continuity: false,
          previews: {},
          plan: {rows: [{index: 0, shot_id: "s1", status: "drawn", beat: "A", prompt: "a", subjects: [], transition: "Cut", start: 0, end: 2},
                        {index: 1, shot_id: "s2", status: "drawn", beat: "B", prompt: "b", subjects: [], transition: "Cut", start: 2, end: 4}],
                 subjects: []},
          effect_enhancement: {
            shots: [
              {shot_id: "s1", index: 0, image: "a.jpg", segmented: false, regions: [], effects: null, default: [], manual: false},
              {shot_id: "s2", index: 1, image: "b.jpg", segmented: false, regions: [], effects: null, default: [], manual: false},
            ],
            proposal: null,
          },
        },
      },
      screen: "illustrate",
      illustrateView: "shots",
      shotPick: 0,
      shotFilter: "all",
    };
    const video = createVideo({
      state, $, h,
      clock: (t) => String(t),
      saveVideo: (body) => saved.push(body),
      generateDepth: () => calls.push("depth"),
      generateNormal: () => calls.push("normal"),
      writerService: () => ({}),
    });
    const styleDepthSelect = () => walk($("style-dialog")).find((node) => node.tag === "select" && node.id === "video-depth-model");
    const enhanceBtn = () => walk($("illustrate-main")).find((node) => node.tag === "button" && text(node) === "Enhance visual effects");
    const depthButton = () => walk($("effect-pass-dialog")).find((node) => node.tag === "button" && text(node).includes("Generate depth & normals"));

    video.renderVideo();
    assert.equal(styleDepthSelect(), undefined);
    enhanceBtn().onclick();
    assert.equal(text(depthButton()), "Generate depth & normals (2)");
    assert.equal(depthButton().disabled, false);
    depthButton().onclick();
    assert.deepEqual(calls, ["depth"]);

    state.boot.gpu = false;
    video.renderVideo();
    assert.equal(depthButton().disabled, true);

    state.boot.gpu = true;
    state.project.video.depth_missing = 0;
    state.project.video.normal_missing = 0;
    video.renderVideo();
    assert.equal(depthButton(), undefined);
  } finally {
    if (oldWindow === undefined) delete globalThis.window; else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document; else globalThis.document = oldDocument;
  }
});

test("shotLanes show automatically when shots exist and double-clicking shot clip or row quick-jumps", () => {
  const oldWindow = globalThis.window, oldDocument = globalThis.document;
  globalThis.window = {getSelection: () => ({removeAllRanges() {}})};
  globalThis.document = {activeElement: null, querySelectorAll: () => []};
  try {
    const h = (tag, attrs = {}, ...children) => {
      const dataset = {};
      for (const [k, v] of Object.entries(attrs || {})) {
        if (k.startsWith("data-")) dataset[k.slice(5)] = String(v);
      }
      return {
        tag, ...attrs, dataset,
        children: children.flat(Infinity).filter((c) => c != null && c !== false),
        setAttribute(k, v) { this[k] = String(v); },
        querySelectorAll(sel) { return sel === ".shot-row" ? walk(this).filter((n) => n.class === "shot-row") : []; },
        querySelector(sel) {
          const m = sel.match(/data-shot="(\d+)"/);
          return m ? walk(this).find((n) => n.class === "shot-row" && n.dataset?.shot === m[1]) || null : null;
        },
        scrollTo() {},
      };
    };
    const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
    const surfaces = new Map();
    const $ = (id) => {
      if (id === "shot-list") return walk(surfaces.get("illustrate-main")).find((n) => n.id === "shot-list") || null;
      if (!surfaces.has(id)) surfaces.set(id, {
        children: [], open: false, contains: () => false,
        setAttribute(k, v) { this[k] = v; },
        replaceChildren(...nodes) { this.children = nodes; },
      });
      return surfaces.get(id);
    };
    const openedShots = [];
    const timelineShots = [];
    const sought = [];
    const state = {
      screen: "mix",
      illustrateView: "shots",
      shotPick: 0,
      shotFilter: "all",
      boot: {gpu: true, video: {styles: {}, style_uses: {}, engines: [], effect_presets: {rain: {label: "Rain"}}}},
      project: {
        name: "Night",
        result: {duration: 8},
        video: {
          engine: "qwen", preset: "Custom", orientation: "landscape", limit: 2,
          plan: {
            subjects: [],
            rows: [
              {index: 0, status: "drawn", beat: "Start", prompt: "p0", transition: "Cut", subjects: [], start: 0, end: 4, effects: ["rain"]},
              {index: 1, status: "drawn", beat: "End", prompt: "p1", transition: "Cut", subjects: [], start: 4, end: 8, effects: []},
            ],
          },
        },
      },
    };
    const video = createVideo({
      state, $, h, clock: (t) => `0:0${t}`, seek: (t) => sought.push(t),
      openShot: (index) => openedShots.push(index),
      focusTimelineShot: (index) => timelineShots.push(index),
    });
    // Even on Mix screen without any manual mediaMode, shotLanes renders Images + Visual effects when shots exist.
    const lanes = video.shotLanes((s, e) => ({left: `${s}`, width: `${e - s}`}));
    assert.equal(lanes.length, 2);
    const shotClip1 = walk(lanes[0].lane).find((n) => n.dataset?.shot === "1");
    shotClip1.ondblclick({stopPropagation() {}, preventDefault() {}});
    const effectClip0 = walk(lanes[1].lane).find((n) => n.dataset?.shot === "0");
    effectClip0.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.deepEqual(openedShots, [1, 0]);

    // On Illustrate, clicking a shot row updates aria-pressed in place without tearing down #shot-list,
    // and double-clicking jumps back to the timeline on that shot.
    state.screen = "illustrate";
    video.renderVideo();
    const listBefore = $("shot-list");
    const row1 = walk(listBefore).find((n) => n.class === "shot-row" && n.dataset?.shot === "1");
    row1.onclick();
    assert.equal($("shot-list"), listBefore);
    assert.equal(row1["aria-pressed"], "true");
    row1.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.deepEqual(timelineShots, [1]);
    assert.equal(sought.at(-1), 4);
  } finally {
    if (oldWindow === undefined) delete globalThis.window; else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document; else globalThis.document = oldDocument;
  }
});
