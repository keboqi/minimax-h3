import test from "node:test";
import assert from "node:assert/strict";
import {
  shotNeedsDynamicCompositor,
  syncStageHyperframe,
  videoSlotReady,
} from "../h3_ui/soundstage/page/hyperframe_host.js";
import {createVideo} from "../h3_ui/soundstage/page/video.js";
import {stageFrame} from "../h3_ui/soundstage/page/stage.js";

function makeFakeLayers() {
  const videoEl = {
    style: {},
    dataset: {},
    paused: true,
    readyState: 2,
    currentTime: 0,
    muted: true,
    src: "",
    pause() { this.paused = true; },
    play() { this.paused = false; return Promise.resolve(); },
  };
  const seekCalls = [];
  const iframe = {
    hidden: true,
    dataset: {},
    src: "",
    listeners: new Map(),
    addEventListener(evt, fn) { this.listeners.set(evt, fn); },
    contentWindow: {
      __timelines: {
        s1: {
          seek(t, opts) { seekCalls.push({t, opts}); },
          pause() {},
        },
      },
      postMessage() {},
    },
  };
  const videoWrap = {
    hidden: true,
    style: {},
    querySelector: () => videoEl,
  };
  const back = {style: {visibility: ""}};
  const front = {style: {visibility: ""}};
  return {layers: {back, front, hyperframe: iframe, videoWrap}, videoEl, iframe, videoWrap, back, front, seekCalls};
}

test("videoSlotReady and syncStageHyperframe strictly hide planned (unfilled) video slots", async () => {
  const plannedShot = {
    start: 0,
    end: 5,
    mode: "image",
    video: {enabled: true, state: "planned", description: "Later aerial", rect: {x: 50, y: 10, w: 45, h: 80}, window: {start: 0, end: 5}},
    video_url: null,
  };
  assert.equal(videoSlotReady(plannedShot), false);
  assert.equal(shotNeedsDynamicCompositor(plannedShot), false);

  const {layers, videoWrap, back} = makeFakeLayers();
  videoWrap.hidden = false;
  await syncStageHyperframe(layers, {shot: plannedShot, time: 2.0}, {playing: true});
  assert.equal(videoWrap.hidden, true);
  assert.equal(back.style.visibility, "");
});

test("syncStageHyperframe shows ready video inside its time window and hides it outside", async () => {
  const readyShot = {
    start: 2,
    end: 8,
    mode: "image",
    video: {
      enabled: true,
      state: "ready",
      media_file: "clip.mp4",
      rect: {x: 60, y: 55, w: 35, h: 38, radius: 12, fit: "cover"},
      window: {start: 1.0, end: 4.0, trim_start: 0.5, muted: true},
    },
    video_url: "/soundstage/api/video/clip?file=clip.mp4",
  };
  assert.equal(videoSlotReady(readyShot), true);
  assert.equal(shotNeedsDynamicCompositor(readyShot), true);

  const {layers, videoWrap, videoEl} = makeFakeLayers();
  // Before in-shot window (localTime = 0.5 < 1.0) -> hidden.
  await syncStageHyperframe(layers, {shot: readyShot, time: 2.5}, {playing: false});
  assert.equal(videoWrap.hidden, true);

  // Inside in-shot window (localTime = 2.0 in [1.0, 4.0]) -> visible and positioned.
  await syncStageHyperframe(layers, {shot: readyShot, time: 4.0}, {playing: false});
  assert.equal(videoWrap.hidden, false);
  assert.equal(videoWrap.style.left, "60%");
  assert.equal(videoWrap.style.width, "35%");
  assert.equal(videoEl.src, readyShot.video_url);
  assert.equal(videoEl.currentTime, 1.5); // 2.0 - 1.0 + trim 0.5

  // After in-shot window (localTime = 4.5 > 4.0) -> hidden again.
  await syncStageHyperframe(layers, {shot: readyShot, time: 6.5}, {playing: false});
  assert.equal(videoWrap.hidden, true);
});

test("syncStageHyperframe hides stills on pure motion shots and keeps them visible on hybrid shots", async () => {
  const {layers, iframe, back, seekCalls} = makeFakeLayers();
  const motionShot = {
    start: 0,
    end: 4,
    mode: "motion",
    hyperframe_url: "/soundstage/api/video/hyperframe?shot_id=shot_1",
  };
  await syncStageHyperframe(layers, {shot: motionShot, time: 1.25}, {playing: false});
  assert.equal(back.style.visibility, "hidden");
  assert.equal(iframe.hidden, false);
  assert.equal(iframe.src, motionShot.hyperframe_url);
  // Simulate iframe load and verify timeline seek.
  iframe.listeners.get("load")();
  assert.equal(seekCalls.length, 1);
  assert.equal(seekCalls[0].t, 1.25);

  const hybridShot = {
    start: 4,
    end: 8,
    mode: "hybrid",
    hyperframe_url: "/soundstage/api/video/hyperframe?shot_id=shot_2",
  };
  await syncStageHyperframe(layers, {shot: hybridShot, time: 5.0}, {playing: false});
  assert.equal(back.style.visibility, "");
  assert.equal(iframe.hidden, false);
});

test("video.js renders mode switcher, Video slots lane, and non-blocking Auto-generate videos action", () => {
  const oldWindow = globalThis.window;
  const oldDocument = globalThis.document;
  globalThis.window = {};
  globalThis.document = {activeElement: null, querySelectorAll: () => []};
  try {
    const h = (tag, attrs = {}, ...children) => ({
      tag,
      ...attrs,
      children: children.flat(Infinity).filter((c) => c != null && c !== false),
    });
    const surfaces = new Map();
    const $ = (id) => {
      if (!surfaces.has(id)) {
        surfaces.set(id, {
          children: [],
          hidden: false,
          open: false,
          classList: {remove() {}, add() {}},
          contains: () => false,
          setAttribute(k, v) { this[k] = v; },
          replaceWith(node) { surfaces.set(id, node); },
          replaceChildren(...nodes) { this.children = nodes; },
        });
      }
      return surfaces.get(id);
    };
    const walk = (n) => (typeof n === "object" && n ? [n, ...(n.children || []).flatMap(walk)] : []);
    const text = (n) => (typeof n === "object" && n ? (n.children || []).map(text).join("") : String(n ?? ""));

    const rows = [
      {
        index: 0,
        shot_id: "shot_1",
        status: "drawn",
        mode: "motion",
        beat: "Data intro",
        prompt: "Animated chart",
        transition: "Cut",
        subjects: [],
        start: 0,
        end: 4,
        hyperframe: {template_id: "split_chart_video", brief: "Chart", revision: 1},
        hyperframe_url: "/hf/1",
        video: {enabled: true, state: "planned", description: "Aerial", rect: {preset: "split", x: 50, y: 8, w: 46, h: 84}, window: {start: 0.5, end: 3.5}},
        video_url: null,
      },
      {
        index: 1,
        shot_id: "shot_2",
        status: "drawn",
        mode: "hybrid",
        beat: "Relay close-up",
        prompt: "Dish on hill",
        transition: "Dissolve",
        subjects: [],
        start: 4,
        end: 8,
        hyperframe: {template_id: "callout_lower_third", brief: "Callout", revision: 1},
        hyperframe_url: "/hf/2",
        video: {enabled: true, state: "ready", media_file: "dish.mp4", rect: {preset: "pip", x: 66, y: 60, w: 30, h: 34}, window: {start: 0, end: 4}},
        video_url: "/clip/2",
      },
    ];
    const state = {
      boot: {
        gpu: true,
        video: {
          style_uses: {},
          styles: {},
          engines: [],
          effect_presets: {},
          shot_modes: [
            {id: "image", label: "Image + VFX"},
            {id: "motion", label: "HyperFrame"},
            {id: "hybrid", label: "Hybrid"},
          ],
          hyperframe_templates: [{id: "split_chart_video", name: "Split-Screen Chart + Video", default_params: {}}],
        },
      },
      project: {
        name: "Doc",
        result: {duration: 8, lines: [], sounds: []},
        video: {
          engine: "qwen",
          preset: "Custom",
          orientation: "landscape",
          limit: 2,
          plan: {subjects: [], rows, counts: {drawn: 2, changed: 0, todo: 0}},
        },
      },
      screen: "illustrate",
      illustrateView: "shots",
      shotPick: 0,
      shotFilter: "all",
    };

    const video = createVideo({state, $, h, clock: (s) => `${s}s`});
    video.renderVideo();
    video.renderIllustrateActions("No GPU");

    const inspectorText = text($("shot-inspector"));
    assert.ok(inspectorText.includes("HyperFrame"));
    assert.ok(inspectorText.includes("Optional video slot"));
    assert.ok(inspectorText.includes("Planned placeholder"));
    assert.ok(inspectorText.includes("Match project image style"));

    const mainText = text($("illustrate-main"));
    assert.ok(mainText.includes("Generate every video again"));

    const lanes = video.shotLanes((s, e) => ({left: `${s * 10}%`, width: `${(e - s) * 10}%`}));
    const videoLane = lanes.find((l) => text(l.name) === "Video slots");
    assert.ok(videoLane, "Expected a Video slots timeline lane");
    const laneText = text(videoLane.lane);
    assert.ok(laneText.includes("Planned (hidden)"));
    assert.ok(laneText.includes("Video ✓"));

    const autoBtn = $("auto-generate-videos");
    assert.equal(autoBtn.hidden, false);
    assert.equal(autoBtn.textContent, "Generate 1 video");
    assert.ok($("action-detail").textContent.includes("stay hidden"));
  } finally {
    if (oldWindow === undefined) delete globalThis.window; else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document; else globalThis.document = oldDocument;
  }
});

test("stageFrame skips still-to-still fading across motion HyperFrame shots", () => {
  const shots = [
    {shot_id: "shot_1", mode: "motion", start: 0, end: 4, fade: 0, url: ""},
    {shot_id: "shot_2", mode: "image", start: 4, end: 8, fade: 0.5, url: "/still/2.jpg"},
    {shot_id: "shot_3", mode: "hybrid", start: 8, end: 12, fade: 0.5, url: "/still/3.jpg"},
  ];
  const f1 = stageFrame(shots, 4.1);
  assert.equal(f1.fading, false);
  assert.equal(f1.background.shot_id, "shot_2");
  const f2 = stageFrame(shots, 8.1);
  assert.equal(f2.fading, true);
  assert.equal(f2.background.shot_id, "shot_2");
});

test("Finetune studio previews live HyperFrame animation on motion and hybrid shots before speech exists", () => {
  const oldWindow = globalThis.window;
  const oldDocument = globalThis.document;
  const h = (tag, attrs = {}, ...children) => ({
    tag,
    attrs: attrs || {},
    children: children.flat(Infinity).filter((c) => c != null && c !== false),
    replaceChildren(...kids) { this.children = kids.flat(Infinity).filter((c) => c != null && c !== false); },
  });
  const nodes = new Map();
  const $ = (id) => {
    if (!nodes.has(id)) {
      nodes.set(id, {
        id, children: [], hidden: false, open: false,
        classList: {remove() {}, add() {}, toggle() {}},
        contains: () => false,
        setAttribute(k, v) { this[k] = v; },
        replaceWith(node) { nodes.set(id, node); },
        replaceChildren(...kids) { this.children = kids; },
      });
    }
    return nodes.get(id);
  };
  globalThis.window = {matchMedia: () => ({matches: false, addEventListener() {}}), localStorage: {getItem: () => null, setItem() {}}};
  globalThis.document = {getElementById: $, createElement: (tag) => h(tag), createTextNode: (v) => ({textContent: String(v)}), querySelectorAll: () => []};
  const findByClass = (root, cls) => {
    if (!root || typeof root !== "object") return null;
    if (String(root.attrs?.class || "").split(/\s+/).includes(cls)) return root;
    for (const c of root.children || []) {
      const hit = findByClass(c, cls);
      if (hit) return hit;
    }
    return null;
  };
  try {
    const rows = [
      {
        index: 0, shot_id: "shot_1", status: "drawn", mode: "motion",
        beat: "Math proof", prompt: "Geometry", transition: "Cut", subjects: [],
        start: 0, end: 6,
        hyperframe: {template_id: "full_video_title", brief: "Title", revision: 2, custom: true},
        hyperframe_url: "/soundstage/api/video/hyperframe?name=Demo&shot_id=shot_1",
      },
      {
        index: 1, shot_id: "shot_2", status: "todo", mode: "hybrid",
        beat: "Overlay beat", prompt: "Classroom", transition: "Dissolve", subjects: [],
        start: 6, end: 12,
        hyperframe: {template_id: "callout_lower_third", brief: "Overlay", revision: 1, custom: true},
        hyperframe_url: "/soundstage/api/video/hyperframe?name=Demo&shot_id=shot_2",
      },
    ];
    const state = {
      boot: {
        gpu: false,
        video: {
          style_uses: {}, styles: {}, engines: [], effect_presets: {},
          shot_modes: [
            {id: "image", label: "Image + VFX"},
            {id: "motion", label: "HyperFrame"},
            {id: "hybrid", label: "Hybrid"},
          ],
          hyperframe_templates: [],
        },
      },
      project: {
        name: "Demo",
        result: null,
        video: {
          engine: "gpt_image", preset: "Anime", orientation: "landscape", limit: 2,
          timing_pending: true,
          plan: {subjects: [], rows, counts: {drawn: 1, changed: 0, todo: 1}},
        },
      },
      screen: "illustrate", illustrateView: "shots", shotPick: 0, shotFilter: "all",
    };

    const video = createVideo({state, $, h, clock: (s) => `${s}s`, getIllustrateLayout: () => "finetune"});
    video.renderVideo();

    const inspector = $("shot-inspector");
    const motionIframe = findByClass(inspector, "shot-studio-hf-iframe");
    assert.ok(motionIframe, "Expected live HyperFrame iframe in Finetune stage before speech exists");
    assert.equal(motionIframe.src, "/soundstage/api/video/hyperframe?name=Demo&shot_id=shot_1&authoring=0");
    assert.ok(findByClass(inspector, "shot-studio-hf-play"), "Expected Play button for unspoken HyperFrame preview");
    assert.ok(findByClass(inspector, "shot-studio-hf-scrubber"), "Expected timeline scrubber for unspoken HyperFrame preview");
    assert.equal(findByClass(inspector, "shot-studio-motion-placeholder"), null);

    state.shotPick = 1;
    video.renderVideo();
    const hybridIframe = findByClass(inspector, "shot-studio-hf-iframe");
    assert.ok(hybridIframe, "Expected live HyperFrame overlay iframe on unspoken hybrid shot");
    assert.equal(hybridIframe.src, "/soundstage/api/video/hyperframe?name=Demo&shot_id=shot_2&authoring=0");
    assert.ok(findByClass(inspector, "shot-studio-empty"), "Expected base slot behind hybrid overlay when still is not drawn");
  } finally {
    if (oldWindow === undefined) delete globalThis.window; else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document; else globalThis.document = oldDocument;
  }
});
