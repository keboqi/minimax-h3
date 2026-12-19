import test from "node:test";
import assert from "node:assert/strict";
import {
  cameraFilter,
  cameraFrame,
  cameraMotion,
  cameraTransform,
  colorizeDepthRgba,
  cueElapsed,
  effectCues,
  effectsEnabled,
  isSubtleFoleySound,
  isThunderSound,
  lightningCueElapsed,
  paintEffects,
  preloadEffectDepths,
  resolveFocusDepthMeta,
  resolveShotFocusDepthMeta,
} from "../h3_ui/soundstage/page/effects.js";
import {createEffectsPass, layersToSets, setsToLayers} from "../h3_ui/soundstage/page/effects_pass.js";
import {ATMO_IDS, LIGHT_IDS, is3dEmitterLayer, parseLightColor} from "../h3_ui/soundstage/page/effects_webgpu.js";
import {paintStage} from "../h3_ui/soundstage/page/stage.js";
import {createVideo} from "../h3_ui/soundstage/page/video.js";

test("camera moves follow the displayed stills across an undrawn shot and a dissolve", (t) => {
  const globals = {window: {}, document: {querySelectorAll: () => []}, Image: class {}};
  for (const [name, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {value, configurable: true});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  const back = {dataset: {}, style: {}}, front = {dataset: {}, style: {}};
  const $ = (id) => ({"still-back": back, "still-front": front})[id];
  const state = {project: {video: {
    plan: {rows: [
      {index: 0, start: 0, image: "shot-a.png", effects: ["push_in"]},
      {index: 1, start: 4, image: null, effects: ["pan_left"]},
      {index: 2, start: 8, image: "shot-c.png", effects: ["pull_out"]},
    ]},
    stills: {shots: [
      {index: 0, start: 0, end: 4, fade: 0, url: "shot-a.png", effects: ["push_in"]},
      {index: 2, start: 8, end: 12, fade: 1, url: "shot-c.png", effects: ["pull_out"]},
    ]},
  }}};
  const {paintStills} = createVideo({state, $});

  paintStills(6);
  assert.equal(back.src, "shot-a.png");
  assert.equal(back.style.transform, "scale(1.08)");
  paintStills(8.5);
  assert.equal(back.style.transform, "scale(1.08)");
  assert.equal(front.src, "shot-c.png");
  assert.equal(front.style.opacity, "0.5");
  assert.equal(front.style.transform, "scale(1.077)");
});

test("reduced motion pauses effects unless explicitly overridden for the project", () => {
  assert.equal(effectsEnabled({}, false), true);
  assert.equal(effectsEnabled({}, true), false);
  assert.equal(effectsEnabled({effects_enabled: true}, true), false);
  assert.equal(effectsEnabled({effects_override_reduced_motion: true}, true), true);
  assert.equal(effectsEnabled({effects_enabled: false, effects_override_reduced_motion: true}, true), false);
});

test("camera moves clamp to shot boundaries and old plans remain still", () => {
  assert.equal(cameraTransform([], 0.5), "none");
  assert.equal(cameraTransform(["push_in"], -1), "scale(1)");
  assert.equal(cameraTransform(["push_in"], 2), "scale(1.08)");
  assert.equal(cameraTransform(["pull_out"], 0), "scale(1.08)");
  assert.match(cameraTransform(["pan_left"], 1), /translateX\(-3%\)/);
  assert.match(cameraTransform(["pan_up"], 0), /translateY\(-3%\)/);
  assert.match(cameraTransform(["pan_up"], 1), /translateY\(3%\)/);
  assert.match(cameraTransform(["pan_down"], 0), /translateY\(3%\)/);
  assert.match(cameraTransform(["pan_down"], 1), /translateY\(-3%\)/);
  assert.match(cameraTransform(["subtle_sway"], 0.5, 1.2), /translate\(.+\) scale\(1\.04\)/);
  assert.notEqual(cameraTransform(["impact_shake"], 0.1, 0.05), "scale(1)");
  assert.equal(cameraTransform(["impact_shake"], 0.5, 0.6), "scale(1)");
});

test("overlays reconstruct the same frame after seeking and clear when removed", () => {
  const calls = [];
  const gradient = {addColorStop() {}};
  const ctx = new Proxy({}, {get: (_, name) => (...args) => {
    calls.push([name, ...args]);
    if (name === "createRadialGradient") return gradient;
  }, set: (_, name, value) => {calls.push([name, value]); return true;}});
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  for (const effect of [
    "rain", "snow", "dust", "embers", "fog", "sunbeams", "smoke", "petals", "underwater", "fireflies",
    "lightning", "flash", "warm_glow", "cold_tint", "flicker", "vignette", "film_grain", "dream_bloom", "scanlines", "spotlight",
  ]) {
    calls.length = 0; paintEffects(canvas, [effect], 2.4); const first = [...calls];
    paintEffects(canvas, [effect], 7);
    calls.length = 0; paintEffects(canvas, [effect], 2.4);
    assert.deepEqual(calls, first);
  }
  calls.length = 0; paintEffects(canvas, [], 3);
  assert.deepEqual(calls, [["clearRect", 0, 0, 640, 360]]);
});

test("lightning reaches short shots and repeats on the same media clock", () => {
  const ctx = {clearRect() {}, fillRect() {}};
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  paintEffects(canvas, ["lightning"], 0.12);
  const peak = ctx.fillStyle;
  assert.equal(peak, "rgba(225,237,255,0.32)");
  paintEffects(canvas, ["lightning"], 0.6);
  assert.equal(ctx.fillStyle, "rgba(225,237,255,0)");
  paintEffects(canvas, ["lightning"], 7.12);
  assert.ok(Number(ctx.fillStyle.match(/,([^,]+)\)$/)[1]) > 0.31);
});

test("layered atmosphere and lighting overlays both render in one pass", () => {
  const calls = [];
  const gradient = {addColorStop() {}};
  const ctx = new Proxy({}, {get: (_, name) => (...args) => {
    calls.push(name);
    if (name === "createRadialGradient" || name === "createLinearGradient") return gradient;
  }, set: () => true});
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  paintEffects(canvas, ["rain", "lightning"], 0.12);
  assert.ok(calls.includes("moveTo"), "expected rain strokes");
  assert.ok(calls.includes("fillRect"), "expected lightning fill");
});

test("shader IDs cover all overlays", () => {
  assert.deepEqual(Object.keys(ATMO_IDS).sort(),
    ["dust", "embers", "fireflies", "fog", "heat_haze", "petals", "rain", "smoke", "snow", "sunbeams", "underwater", "water_reflection"]);
  assert.deepEqual(Object.keys(LIGHT_IDS).sort(),
    ["cold_tint", "dream_bloom", "env_light", "film_grain", "flash", "flicker", "light_3d", "lightning", "memory_grade", "scanlines", "spotlight", "vignette", "warm_glow"]);
});

test("dissolve crossfades outgoing and incoming overlays instead of cutting at shot start", () => {
  const ops = [];
  const gradient = {addColorStop() {}};
  const layer = {
    beginPath() {},
    moveTo() { this.effect = "rain"; },
    lineTo() {},
    stroke() {},
    clearRect() { this.effect = null; },
    fillRect() { this.effect ??= "vignette"; },
    createRadialGradient() { return gradient; },
    createLinearGradient() { return gradient; },
  };
  layer.canvas = {getContext: () => layer};
  const ctx = {
    save() {},
    restore() { this.globalAlpha = 1; this.globalCompositeOperation = "source-over"; },
    clearRect() {},
    drawImage(buffer) {
      assert.equal(buffer, layer.canvas);
      ops.push([layer.effect, this.globalAlpha, this.globalCompositeOperation]);
    },
  };
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx,
    ownerDocument: {createElement: () => layer.canvas}};
  // Outgoing shot has rain; incoming shot has vignette; 35% through dissolve.
  paintEffects(canvas, ["vignette"], 0.35, null, {
    fading: true,
    fadeMix: 0.35,
    backEffects: ["rain"],
    backElapsed: 4.35,
    shotIndex: 1,
    backShotIndex: 0,
  });
  assert.deepEqual(ops, [["rain", 0.65, "lighter"], ["vignette", 0.35, "lighter"]]);

  // Outgoing shot has rain; incoming shot has no effects; rain still fades out during dissolve.
  ops.length = 0;
  let backend = null;
  paintEffects(canvas, [], 0.25, (b) => { backend = b; }, {
    fading: true,
    fadeMix: 0.25,
    backEffects: ["rain"],
    backElapsed: 4.25,
  });
  assert.equal(backend, "Canvas 2D");
  assert.deepEqual(ops, [["rain", 0.75, "lighter"]]);

  ops.length = 0;
  paintEffects(canvas, ["vignette"], 0.25, null, {
    fading: true,
    fadeMix: 0.25,
    backEffects: [],
  });
  assert.deepEqual(ops, [["vignette", 0.25, "lighter"]]);
});

test("shot-seeded lightning varies flash timing across shots while keeping shot 0 deterministic", () => {
  const ctx = {clearRect() {}, fillRect() {}};
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  paintEffects(canvas, ["lightning"], 0.12, null, {shotIndex: 0});
  const shot0Style = ctx.fillStyle;
  assert.equal(shot0Style, "rgba(225,237,255,0.32)");

  paintEffects(canvas, ["lightning"], 0.12, null, {shotIndex: 2});
  const shot2Style = ctx.fillStyle;
  assert.notEqual(shot2Style, shot0Style, "subsequent storm shots do not all flash at 0.12s");
});

test("cameraMotion exposes coupled pan, zoom, and impact shake vectors", () => {
  assert.deepEqual(cameraMotion([], 0.5), {tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0});
  const pan = cameraMotion(["pan_left"], 0);
  assert.equal(pan.tx, 3);
  assert.equal(pan.scale, 1.08);
  const shakeStart = cameraMotion(["impact_shake"], 0.05, 0.05);
  assert.ok(shakeStart.shake > 0.7, "impact shake reports active decay energy");
  const shakeDone = cameraMotion(["impact_shake"], 0.8, 0.6);
  assert.equal(shakeDone.shake, 0);

  const tilt0 = cameraMotion(["dutch_tilt"], 0);
  const tilt1 = cameraMotion(["dutch_tilt"], 1);
  assert.equal(tilt0.angle, -1.5);
  assert.equal(tilt1.angle, 1.5);
  assert.match(cameraTransform(["dutch_tilt"], 0), /rotate\(-1\.5deg\) scale\(1\.04\)/);

  const focusStart = cameraMotion(["rack_focus"], 0.05, 0.05);
  assert.ok(focusStart.blur > 0.8, "rack focus starts softly defocused");
  assert.match(cameraFilter(["rack_focus"], 0.05, 0.05), /^blur\(.+px\)$/);
  const focusEnd = cameraMotion(["rack_focus"], 0.8, 1.2);
  assert.equal(focusEnd.blur, 0);
  assert.equal(cameraFilter(["rack_focus"], 0.8, 1.2), "none");
});

test("one-shot sound cues inside a shot deterministically trigger impact_shake and flash on the cue timestamp", (t) => {
  const sounds = [
    {name: "wind_bed", start: 0, end: 10, loop: true},
    {name: "prism_shatter", start: 6.0, end: 6.8, loop: false},
  ];
  // Looped beds never re-trigger; before the 6.0s one-shot cue, elapsed from shotStart (4.0) is used.
  const [{shake}] = effectCues([{start: 4, end: 8, effects: ["impact_shake"]}], sounds);
  assert.ok(Math.abs(cueElapsed(shake, 5.2) - 1.2) < 1e-6);
  // At 6.05s (elapsed = 2.05s into the [4, 8) shot), the 6.0s one-shot cue just fired 0.05s ago.
  assert.ok(Math.abs(cueElapsed(shake, 6.05) - 0.05) < 1e-6);

  // Verify paintStills re-triggers impact_shake and flash at t = 6.05s when seeking.
  const globals = {window: {}, document: {querySelectorAll: () => []}, Image: class {}};
  for (const [name, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {value, configurable: true});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  const back = {dataset: {}, style: {}}, front = {dataset: {}, style: {}};
  const ctx = {clearRect() {}, fillRect() {}};
  const overlay = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  const $ = (id) => ({"still-back": back, "still-front": front, "still-effects": overlay})[id];
  const state = {project: {
    result: {sounds},
    video: {
      plan: {rows: [
        {index: 0, start: 0, image: "shot-a.png", effects: []},
        {index: 1, start: 4, image: "shot-b.png", effects: ["impact_shake", "flash"]},
      ]},
      stills: {shots: [
        {index: 0, start: 0, end: 4, fade: 0, url: "shot-a.png", effects: []},
        {index: 1, start: 4, end: 8, fade: 0, url: "shot-b.png", effects: ["impact_shake", "flash"]},
      ]},
    },
  }};
  const {paintStills} = createVideo({state, $});

  // At 5.2s (1.2s after shot start, before the 6.0s sound cue), impact_shake and flash have settled.
  paintStills(5.2);
  assert.equal(back.style.transform, "scale(1)");
  assert.equal(ctx.fillStyle, "rgba(225,237,255,0)");

  paintStills(6);
  assert.equal(cameraMotion(["impact_shake"], 0.5, 0).shake, 1);
  assert.equal(back.style.transform, "translate(0%, 1.1%) scale(1.03)");

  // At 6.05s (0.05s after prism_shatter one-shot sound cue), both impact_shake and flash fire.
  paintStills(6.05);
  assert.notEqual(back.style.transform, "scale(1)");
  const flashAlpha = Number(ctx.fillStyle.match(/,([^,]+)\)$/)[1]);
  assert.ok(flashAlpha > 0.25, `expected flash pulse on sound cue, got ${ctx.fillStyle}`);
});

test("explicit seconds=0 is respected for rack_focus and subtle_sway", () => {
  assert.equal(cameraFilter(["rack_focus"], 0.5, 0), "blur(4.5px)");
  assert.equal(cameraFilter(["rack_focus"], 0.5), "none");
  assert.equal(cameraMotion(["subtle_sway"], 0.5, 0).tx, 0);
  assert.equal(cameraMotion(["subtle_sway"], 0.5, 0).ty, 0.55);
});

test("dense cues retrigger shake and space flashes across a cut", () => {
  const effects = ["impact_shake", "flash"];
  const shots = [{start: 0, end: 1, effects}, {start: 1, end: 2, effects}];
  const [first, second] = effectCues(shots, [
    {start: 1.75}, {start: 0.75}, {start: 0.25}, {start: 1.25}, {start: 1.5, loop: true},
  ]);
  assert.deepEqual(first, {shake: [0, 0.25, 0.75], flash: [0, 0.75]});
  assert.deepEqual(second, {shake: [1, 1.25, 1.75], flash: [1.25, 1.75]});
  assert.ok(cueElapsed(second.flash, 1.1) >= 0.45);
  assert.equal(cueElapsed(second.shake, 1.125), 0.125);
  assert.equal(cueElapsed(second.flash, 1.25), 0);
});

test("reused still URLs can have different effects on each shot", (t) => {
  const globals = {window: {}, document: {querySelectorAll: () => []}, Image: class {}};
  for (const [name, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {value, configurable: true});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  const back = {dataset: {}, style: {}}, front = {dataset: {}, style: {}};
  const $ = (id) => ({"still-back": back, "still-front": front})[id];
  const state = {project: {video: {
    plan: {rows: [
      {index: 0, start: 0, image: "shared.png", effects: ["push_in"]},
      {index: 1, start: 4, image: "shared.png", effects: ["pull_out"]},
    ]},
    stills: {shots: [
      {index: 0, start: 0, end: 4, fade: 0, url: "shared.png", effects: ["push_in"]},
      {index: 1, start: 4, end: 8, fade: 0, url: "shared.png", effects: ["pull_out"]},
    ]},
  }}};
  const {paintStills} = createVideo({state, $});

  paintStills(0);
  assert.equal(back.style.transform, "scale(1)");
  paintStills(4);
  assert.equal(back.style.transform, "scale(1.08)");
});

test("effect sets group shared targets/settings, separate differing ones, and enforce full-frame camera", () => {
  const catalog = {
    push_in: {kind: "camera", modes: ["full_frame"]},
    pull_out: {kind: "camera", modes: ["full_frame"]},
    rain: {kind: "atmosphere", modes: ["full_frame", "inside", "outside", "behind"]},
    fog: {kind: "atmosphere", modes: ["full_frame", "inside", "outside", "behind"]},
    lightning: {kind: "lighting", modes: ["full_frame", "inside", "outside"]},
    cold_tint: {kind: "lighting", modes: ["full_frame", "inside", "outside"]},
  };

  const fullFrameCombo = [
    {preset: "push_in", mode: "full_frame"},
    {preset: "lightning", mode: "full_frame", intensity: 0.7},
    {preset: "rain", mode: "full_frame", intensity: 0.7},
  ];
  const sets1 = layersToSets(fullFrameCombo, catalog);
  assert.deepEqual(sets1, [
    {mode: "full_frame", region_ids: [], presets: ["push_in", "lightning", "rain"], intensity: 0.7, feather: undefined},
  ]);
  assert.deepEqual(setsToLayers(sets1, catalog), fullFrameCombo);

  const differentIntensitiesAndFeathers = [
    {preset: "rain", mode: "full_frame", intensity: 0.7},
    {preset: "fog", mode: "full_frame", intensity: 0.4},
    {preset: "rain", mode: "inside", region_id: "region_1", feather: 1},
    {preset: "cold_tint", mode: "inside", region_id: "region_1", feather: 8},
  ];
  const sets2 = layersToSets(differentIntensitiesAndFeathers, catalog);
  assert.equal(sets2.length, 4);
  assert.deepEqual(setsToLayers(sets2, catalog), differentIntensitiesAndFeathers);

  const multiRegion = [
    {preset: "rain", mode: "inside", region_ids: ["region_1", "region_2"]},
    {preset: "cold_tint", mode: "inside", region_ids: ["region_1", "region_2"]},
  ];
  const sets3 = layersToSets(multiRegion, catalog);
  assert.deepEqual(sets3, [
    {mode: "inside", region_ids: ["region_1", "region_2"], presets: ["rain", "cold_tint"], intensity: undefined, feather: undefined},
  ]);
  assert.deepEqual(setsToLayers(sets3, catalog), multiRegion);

  // Camera presets always flatten as full_frame with no region_id, region_ids, intensity, or feather.
  assert.deepEqual(
    setsToLayers([{mode: "inside", region_ids: ["region_1", "region_2"], presets: ["pull_out"], intensity: 0.5, feather: 10}], catalog),
    [{preset: "pull_out", mode: "full_frame"}],
  );
  // Single region canonicalizes to region_id.
  assert.deepEqual(
    setsToLayers([{mode: "inside", region_ids: ["region_1"], presets: ["rain"]}], catalog),
    [{preset: "rain", mode: "inside", region_id: "region_1"}],
  );
  // Empty region_ids on a masked set falls back cleanly to full_frame without feather.
  assert.deepEqual(
    setsToLayers([{mode: "inside", region_ids: [], presets: ["rain"], feather: 6}], catalog),
    [{preset: "rain", mode: "full_frame"}],
  );
});

test("preloadEffectDepths caches URLs and settles cleanly on decode errors", async (t) => {
  const created = [];
  class FakeImage {
    set src(value) {
      this._src = value;
      created.push(value);
    }
    get src() { return this._src; }
    decode() {
      return this._src.includes("broken") ? Promise.reject(new Error("bad depth png")) : Promise.resolve();
    }
  }
  const previous = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "Image", {value: FakeImage, configurable: true});
  t.after(() => previous ? Object.defineProperty(globalThis, "Image", previous) : delete globalThis.Image);

  await preloadEffectDepths([
    {depth_url: "/depth/shot_1.png"},
    {depth_url: "/depth/shot_1.png"},
    {depth_url: "/depth/broken.png"},
    {depth_url: null},
  ]);
  assert.deepEqual(created, ["/depth/shot_1.png", "/depth/broken.png"]);
});

test("camera-only shots with depth stay Camera only when WebGPU is unavailable", () => {
  const clears = [];
  const ctx = {clearRect: (...args) => clears.push(args)};
  const canvas = {clientWidth: 320, clientHeight: 180, width: 320, height: 180, getContext: () => ctx};
  const backends = [];
  paintEffects(canvas, ["push_in"], 0.5, (backend) => backends.push(backend), {
    cam: {tx: 0, ty: 0, scale: 1.04, shake: 0, angle: 0, blur: 0},
    depthUrl: "/depth/shot_1.png",
    depthMeta: {inv_min: 0, inv_max: 0.5, depth_strength: 1},
  });
  assert.deepEqual(backends, [null]);
});

test("colorizeDepthRgba maps near inverse depth to bright warm tones and far depth to dark indigo", () => {
  const pixels = new Uint8ClampedArray([
    255, 255, 0, 255, // nearest (u = 1)
    0, 0, 255, 255,   // farthest / sky (u = 0)
  ]);
  colorizeDepthRgba(pixels);
  // Nearest pixel: bright warm yellow
  assert.ok(pixels[0] > 240 && pixels[1] > 230 && pixels[3] === 255);
  // Farthest pixel: deep dark indigo
  assert.ok(pixels[4] < 25 && pixels[5] < 20 && pixels[6] > 30 && pixels[7] === 255);
});

test("shot effects edit popup toggles Show depth / Hide depth alongside Show segments", (t) => {
  const makeNode = (tag) => ({
    tag, style: {}, dataset: {}, children: [],
    removeAttribute() {}, setAttribute(k, v) { this[k] = v; },
    decode: () => Promise.resolve(),
    getContext: () => null,
    replaceChildren(...nodes) { this.children = nodes; },
    querySelector: (selector) => selector === ".style-body" ? {scrollTop: 0} : null,
    showModal() { this.open = true; },
    close() { this.open = false; },
  });
  const previousDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const previousImg = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "document", {value: {createElement: makeNode}, configurable: true});
  Object.defineProperty(globalThis, "Image", {value: class { set src(v) { this._src = v; } decode() { return Promise.resolve(); } }, configurable: true});
  t.after(() => {
    previousDoc ? Object.defineProperty(globalThis, "document", previousDoc) : delete globalThis.document;
    previousImg ? Object.defineProperty(globalThis, "Image", previousImg) : delete globalThis.Image;
  });

  const h = (tag, attrs = {}, ...children) => ({tag, ...attrs,
    children: children.flat(Infinity).filter((child) => child != null && child !== false)});
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  const text = (node) => typeof node === "object" ? (node.textContent ?? (node.children || []).map(text).join("")) : String(node);
  const dialog = makeNode("dialog");
  const $ = (id) => id === "effect-pass-dialog" ? dialog : null;
  const shot = {
    shot_id: "shot_1", index: 0, image: "shot_1.jpg", segmented: true,
    regions: [{id: "r1", label: "person", position: "center", url: "/mask/r1.png"}],
    effects: [], default: [],
  };
  const state = {
    boot: {gpu: true, video: {enhancement_presets: {}, enhancement_max_layers: 16}},
    project: {
      name: "History",
      result: {sounds: []},
      video: {
        orientation: "landscape",
        plan: {rows: [{index: 0, start: 0, end: 4, image: "/still/shot_1.jpg"}]},
        stills: {shots: [{index: 0, shot_id: "shot_1", depth_url: "/depth/shot_1.png", depth_meta: {inv_min: 0, inv_max: 0.5}}]},
        effect_enhancement: {shots: [shot]},
      },
    },
  };
  const pass = createEffectsPass({state, $, h, call: () => {}, copy: () => {}, writer: () => ({}), interrupt: () => {}, busy: () => false});
  pass.open(shot);

  const depthBtn = () => walk(dialog).find((n) => n.tag === "button" && (text(n) === "Show depth" || text(n) === "Hide depth"));
  const stage = () => walk(dialog).find((n) => typeof n.class === "string" && n.class.includes("video-stage"));
  assert.equal(text(depthBtn()), "Show depth");
  assert.equal(stage()["data-show-depth"], "false");
  assert.ok(walk(stage()).some((n) => n.class === "pass-depth-overlay"));

  depthBtn().onclick();
  assert.equal(text(depthBtn()), "Hide depth");
  assert.equal(stage()["data-show-depth"], "true");

  depthBtn().onclick();
  assert.equal(text(depthBtn()), "Show depth");
  assert.equal(stage()["data-show-depth"], "false");
});

test("subtle Foley and quiet sounds are suppressed while thunder cues sync lightning", () => {
  assert.equal(isSubtleFoleySound({name: "soft_footsteps", start: 1.0}), true);
  assert.equal(isSubtleFoleySound({name: "脚步声", start: 1.5}), true);
  assert.equal(isSubtleFoleySound({name: "distant_knock", start: 2.0, volume: 0.5}), true);
  assert.equal(isSubtleFoleySound({name: "door_slam", start: 2.5, volume: 0.6}), false);
  assert.equal(isThunderSound({name: "thunderclap", start: 3.0}), true);
  assert.equal(isThunderSound({name: "惊雷", start: 3.5}), true);
  assert.equal(isThunderSound({name: "thunder_bed", start: 0, loop: true}), false);

  const shots = [
    {start: 0, end: 5, effects: ["impact_shake", "flash", "lightning"]},
    {start: 5, end: 9, effects: ["lightning"]},
  ];
  const sounds = [
    {name: "soft_footsteps", start: 1.0, loop: false},
    {name: "page_turn", description: "paper rustle", start: 1.8, loop: false},
    {name: "thunderclap", start: 2.5, loop: false},
    {name: "gunshot", start: 3.6, loop: false},
  ];
  const [first, second] = effectCues(shots, sounds);
  assert.deepEqual(first.shake, [0, 2.5, 3.6]);
  assert.deepEqual(first.flash, [0, 2.5, 3.6]);
  assert.deepEqual(first.lightning, [2.5]);
  assert.equal("lightning" in second, false, "shots without thunder fall back to periodic lightning");

  assert.equal(lightningCueElapsed(undefined, 6.0), -1);
  assert.equal(lightningCueElapsed(first.lightning, 1.0), 99, "stays dark prior to first thunder strike");
  assert.ok(Math.abs(lightningCueElapsed(first.lightning, 2.49) - 0.05) < 1e-6, "optical flash leads acoustic thunder by 60ms");
});

test("rack_focus S-curve holds initial defocus plateau and resolveFocusDepthMeta pulls focus across speakers", () => {
  assert.equal(cameraMotion(["rack_focus"], 0.02, 0.05).blur, 1);
  const midBlur = cameraMotion(["rack_focus"], 0.25, 0.59).blur;
  assert.ok(midBlur > 0.45 && midBlur < 0.55, `expected cosine midpoint ~0.5, got ${midBlur}`);
  assert.equal(cameraMotion(["rack_focus"], 0.8, 1.1).blur, 0);

  const baseMeta = {subject_z: 3.0, subject_uv: [0.5, 0.45], rack_start_z: 10.0};
  const focusCues = [
    {time: 0, z: 2.0, uv: [0.25, 0.5]},
    {time: 2.0, z: 8.0, uv: [0.75, 0.4]},
  ];
  const startMeta = resolveFocusDepthMeta(baseMeta, focusCues, 0.5);
  assert.equal(startMeta.focus_z, 2.0);
  assert.deepEqual(startMeta.subject_uv, baseMeta.subject_uv);

  const midPull = resolveFocusDepthMeta(baseMeta, focusCues, 2.425);
  // Midpoint in diopters between 1/2.0 (0.5) and 1/8.0 (0.125) is 0.3125 -> z = 3.2m.
  assert.ok(Math.abs(midPull.focus_z - 3.2) < 0.05, `expected diopter midpoint ~3.2m, got ${midPull.focus_z}`);
  assert.deepEqual(midPull.subject_uv, baseMeta.subject_uv);
  assert.equal(midPull.subject_z, baseMeta.subject_z);

  const settledPull = resolveFocusDepthMeta(baseMeta, focusCues, 3.2);
  assert.equal(settledPull.focus_z, 8.0);
  assert.deepEqual(settledPull.subject_uv, baseMeta.subject_uv);
});

test("single-shot effects edit supports AI enhance direction, auto-segment controls, and proposal compare/discard", async (t) => {
  const makeNode = (tag) => ({
    tag, style: {}, dataset: {}, children: [],
    removeAttribute() {}, setAttribute(k, v) { this[k] = v; },
    decode: () => Promise.resolve(),
    getContext: () => null,
    replaceChildren(...nodes) { this.children = nodes; },
    querySelector: (selector) => selector === ".style-body" ? {scrollTop: 0} : null,
    showModal() { this.open = true; },
    close() { this.open = false; },
  });
  const previousDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const previousImg = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "document", {value: {createElement: makeNode}, configurable: true});
  Object.defineProperty(globalThis, "Image", {value: class { set src(v) { this._src = v; } decode() { return Promise.resolve(); } }, configurable: true});
  t.after(() => {
    previousDoc ? Object.defineProperty(globalThis, "document", previousDoc) : delete globalThis.document;
    previousImg ? Object.defineProperty(globalThis, "Image", previousImg) : delete globalThis.Image;
  });

  const h = (tag, attrs = {}, ...children) => ({tag, ...attrs,
    children: children.flat(Infinity).filter((child) => child != null && child !== false)});
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  const text = (node) => typeof node === "object" ? (node.textContent ?? (node.children || []).map(text).join("")) : String(node);
  const dialog = makeNode("dialog");
  const $ = (id) => id === "effect-pass-dialog" ? dialog : null;

  const catalog = {
    push_in: {kind: "camera", label: "Slow push in", modes: ["full_frame"]},
    rain: {kind: "atmosphere", label: "Rain", modes: ["full_frame", "inside", "outside", "behind"]},
    warm_glow: {kind: "lighting", label: "Warm glow", modes: ["full_frame", "inside", "outside"]},
  };
  const shot = {
    shot_id: "shot_1", index: 0, image: "shot_1.jpg", segmented: false,
    regions: [],
    effects: [{preset: "rain", mode: "full_frame"}],
    default: [{preset: "rain", mode: "full_frame"}],
    proposal: null,
  };
  const calls = [];
  const state = {
    boot: {gpu: true, video: {enhancement_presets: catalog, enhancement_max_layers: 16}},
    project: {
      name: "Lantern Night",
      result: {sounds: []},
      video: {
        orientation: "landscape",
        plan: {rows: [{index: 0, start: 0, end: 4, image: "/still/shot_1.jpg"}]},
        stills: {shots: [{index: 0, shot_id: "shot_1", depth_url: "/depth/shot_1.png", depth_meta: {inv_min: 0, inv_max: 0.5}}]},
        effect_enhancement: {shots: [shot]},
      },
    },
  };
  const writerCfg = {prompt_writer_backend: "Gemini", gemini_prompt_model: "gemini-2.5-pro"};
  const pass = createEffectsPass({
    state, $, h,
    call: async (path, body) => { calls.push([path, body]); return {}; },
    copy: () => {},
    writer: () => writerCfg,
    interrupt: () => {},
    busy: () => false,
  });

  pass.open(shot);

  const backgroundButton = label => walk(dialog).find(n => n.tag === "button" && text(n) === label);
  await backgroundButton("Generate 3D background").onclick();
  assert.deepEqual(calls.pop(), ["/project/video/effects/background", {
    shot_id: "shot_1", image: "shot_1.jpg", enabled: true,
  }]);
  state.project.video.stills.shots[0].background_url = "/depth/shot_1.0123456789abcdef.moebius1.png";
  state.project.video.stills.shots[0].background_status = "outdated";
  state.project.video.stills.shots[0].background_outdated_reason = "segments_changed";
  pass.render(true);
  await backgroundButton("Regenerate 3D background").onclick();
  assert.deepEqual(calls.pop(), ["/project/video/effects/background", {
    shot_id: "shot_1", image: "shot_1.jpg", enabled: true, force: true,
  }]);
  await backgroundButton("Use standard fill").onclick();
  assert.deepEqual(calls.pop(), ["/project/video/effects/background", {
    shot_id: "shot_1", image: "shot_1.jpg", enabled: false,
  }]);
  const diagnostics = () => walk(dialog).find(n => n["aria-label"] === "3D Look diagnostics");
  assert.deepEqual(diagnostics().children.map(text), ["Final image", "Warp depth", "Focus map", "3D normals", "Clean plate"]);
  diagnostics().onchange({target: {value: "4"}});
  assert.ok(backgroundButton("3D Look: On"));
  assert.ok(backgroundButton("Focus: Off").disabled);
  diagnostics().onchange({target: {value: "0"}});
  backgroundButton("Focus: On").onclick();
  assert.ok(!backgroundButton("Focus: Off").disabled);
  backgroundButton("Focus: Off").onclick();
  assert.equal(calls.length, 0, "diagnostic and focus controls must not save shot changes");

  // Unsegmented shot offers "Segment shot" instead of "+ Add segment".
  assert.ok(walk(dialog).some((n) => n.tag === "button" && text(n) === "Segment shot"));
  assert.ok(!walk(dialog).some((n) => n.tag === "button" && text(n) === "+ Add segment"));

  // Typing a direction and clicking "Enhance with gemini-2.5-pro" sends draft_effects + direction + writer.
  const dirInput = walk(dialog).find((n) => n.tag === "input" && n["aria-label"] === "Enhancement direction");
  dirInput.oninput({target: {value: "warm glow inside lantern"}});
  const enhanceBtn = walk(dialog).find((n) => n.tag === "button" && text(n) === "Enhance with gemini-2.5-pro");
  enhanceBtn.onclick();
  assert.deepEqual(calls.at(-1), [
    "/project/video/effects/shot/generate",
    {
      shot_id: "shot_1",
      image: "shot_1.jpg",
      draft_effects: [{preset: "rain", mode: "full_frame"}],
      direction: "warm glow inside lantern",
      writer: writerCfg,
    },
  ]);

  // Simulate completed single-shot proposal arriving with a newly added SAM segment (`custom_1`).
  shot.segmented = true;
  shot.regions = [
    {id: "region_1", label: "person", position: "middle left", url: "/mask/r1.png"},
    {id: "custom_1", label: "brass lantern", position: "middle right", url: "/mask/c1.png"},
  ];
  shot.proposal = {
    id: "prop_1",
    action: "replace",
    effects: [
      {preset: "push_in", mode: "full_frame"},
      {preset: "warm_glow", mode: "inside", region_id: "custom_1", intensity: 0.75, feather: 6},
    ],
    summary: "Added push-in and warm glow inside the brass lantern.",
    added_regions: ["custom_1"],
    warnings: [],
  };
  pass.render(true);

  const allText = text(dialog);
  assert.ok(allText.includes("Suggested enhancement loaded"));
  assert.ok(allText.includes("Added push-in and warm glow inside the brass lantern."));
  assert.ok(allText.includes("+ brass lantern"));
  assert.ok(allText.includes("2 sets · 2 / 16 effects"));

  // Compare before / Show suggestion toggles preview cleanly.
  const compareBtn = () => walk(dialog).find((n) => n.tag === "button" && (text(n) === "Compare before" || text(n) === "Show suggestion"));
  assert.equal(text(compareBtn()), "Compare before");
  compareBtn().onclick();
  assert.equal(text(compareBtn()), "Show suggestion");
  compareBtn().onclick();
  assert.equal(text(compareBtn()), "Compare before");

  // Focus pins select actual segments and preserve start/end order on save.
  Object.assign(shot.regions[0], {box: [0, 0, 0.45, 1], depth_m: 2});
  Object.assign(shot.regions[1], {box: [0.55, 0, 1, 1], depth_m: 6});
  pass.render(true);
  for (const [label, x] of [["Focus start", 20], ["Focus end", 80]]) {
    const stage = walk(dialog).find(n => n.class?.includes("video-stage pass-preview"));
    stage.classList = {toggle() {}};
    stage.getBoundingClientRect = () => ({left: 0, top: 0, width: 100, height: 50});
    const controls = walk(dialog).find(n => n.class === "pass-focus-controls");
    for (const button of controls.children) button.setAttribute = () => {};
    controls.children.find(button => text(button) === label).onclick();
    stage.onclick({clientX: x, clientY: 25});
  }
  assert.deepEqual(walk(dialog).filter(n => n.class === "pass-focus-pin").map(text), ["A", "B"]);
  await walk(dialog).find(n => n.tag === "button" && text(n) === "Save shot effects").onclick();
  assert.deepEqual(calls.at(-1)[1].effects[0].focus_regions, ["region_1", "custom_1"]);
  dialog.showModal();

  // Discard restores pre-proposal draftSets (1 set · 1 / 16 effects) and calls dismiss_proposal.
  const discardBtn = walk(dialog).find((n) => n.tag === "button" && text(n) === "Discard");
  shot.proposal = null;
  await discardBtn.onclick();
  pass.render(true);
  assert.deepEqual(calls.at(-1), [
    "/project/video/effects/shot",
    {shot_id: "shot_1", image: "shot_1.jpg", dismiss_proposal: true},
  ]);
  assert.ok(text(dialog).includes("1 set · 1 / 16 effects"));
});

test("video action bar reports accurate titles for effects enhancement runs and errors instead of Drawing stopped", async () => {
  const {readFileSync} = await import("node:fs");
  const source = readFileSync(new URL("../h3_ui/soundstage/page/video.js", import.meta.url), "utf8");
  assert.ok(source.includes('enhance_effects: "Enhancing visual effects…"'));
  assert.ok(source.includes('enhance_effects: "Effects enhancement stopped"'));
  assert.ok(source.includes('segment_effects: "Segmentation stopped"'));
  assert.ok(source.includes('refine_effect_mask: "Mask update stopped"'));
});

test("WebGPU dissolve avoids borrowing incoming depth for outgoing shot and preserves non-layered effects", async () => {
  const {readFileSync} = await import("node:fs");
  const webgpu = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  const effects = readFileSync(new URL("../h3_ui/soundstage/page/effects.js", import.meta.url), "utf8");
  assert.ok(!webgpu.includes("scene?.backDepthImage ?? scene?.depthImage"));
  assert.ok(!webgpu.includes("scene.backDepthImage ?? scene.depthImage"));
  assert.ok(!webgpu.includes("scene?.backDepthMeta ?? scene?.depthMeta"));
  assert.ok(!webgpu.includes("scene.backDepthMeta ?? scene.depthMeta"));
  assert.ok(webgpu.includes("const maskScale = Math.min(1, 1280 / Math.max(first.naturalWidth, first.naturalHeight))"));
  assert.ok(effects.includes("scene?.layers ?? fullFrame(effects)"));
  assert.ok(effects.includes("scene?.backLayers ?? fullFrame(scene?.backEffects)"));
});

test("effect sets round-trip custom anchors and separate differing anchors", () => {
  const catalog = {
    warm_glow: {kind: "lighting"},
    sunbeams: {kind: "atmosphere"},
    rain: {kind: "atmosphere"},
  };
  const sets = layersToSets([
    {preset: "warm_glow", mode: "full_frame", intensity: 0.8, anchor: [0.25, 0.6]},
    {preset: "sunbeams", mode: "full_frame", intensity: 0.8, anchor: [0.25, 0.6]},
    {preset: "warm_glow", mode: "full_frame", intensity: 0.8, anchor: [0.75, 0.3]},
  ], catalog);
  assert.equal(sets.length, 2);
  assert.deepEqual(sets[0].presets, ["warm_glow", "sunbeams"]);
  assert.deepEqual(sets[0].anchor, [0.25, 0.6]);
  assert.deepEqual(sets[1].anchor, [0.75, 0.3]);

  const flat = setsToLayers([
    {mode: "full_frame", region_ids: [], presets: ["warm_glow", "rain"], intensity: 0.8, anchor: [0.25, 0.6]},
  ], catalog);
  assert.deepEqual(flat[0].anchor, [0.25, 0.6]);
  assert.equal(flat[1].anchor, undefined);
});

test("stage_interact maps letterboxed coordinates, hit-tests SAM regions, and drives 3D Look/Focus toggles and light mode", async () => {
  const {clientPointToImageUv, hitTestRegionsAt, formatDepthLabel, createStageInteractor} =
    await import("../h3_ui/soundstage/page/stage_interact.js");

  // 16:9 image inside a square 200x200 stage -> vertical letterboxing [0.21875..0.78125].
  const stageEl = {getBoundingClientRect: () => ({left: 0, top: 0, width: 200, height: 200})};
  const wideImg = {naturalWidth: 1600, naturalHeight: 900};
  const center = clientPointToImageUv(100, 100, stageEl, wideImg);
  assert.equal(center.inside, true);
  assert.ok(Math.abs(center.u - 0.5) < 1e-4 && Math.abs(center.v - 0.5) < 1e-4);
  const topBar = clientPointToImageUv(100, 10, stageEl, wideImg);
  assert.equal(topBar.inside, false);

  const regions = [
    {id: "bg", label: "wall", box: [0, 0, 1, 1], depth_m: 8.5, depth_band: "background"},
    {id: "fg", label: "lantern", box: [0.2, 0.3, 0.4, 0.7], depth_m: 1.8, depth_band: "foreground"},
  ];
  const hit = hitTestRegionsAt(regions, 0.3, 0.5);
  assert.equal(hit?.id, "fg");
  assert.equal(formatDepthLabel(1.8, hit), "lantern · 1.8 m · foreground");

  const shot = {
    shot_id: "shot_1",
    url: "shot_1.jpg",
    depth_meta: {subject_z: 4.0},
    regions,
  };
  let updates = 0;
  const listeners = new Map();
  const fakeStage = {
    getBoundingClientRect: () => ({left: 0, top: 0, width: 200, height: 100}),
    addEventListener: (ev, fn) => listeners.set(ev, fn),
    removeEventListener: (ev) => listeners.delete(ev),
  };
  const interactor = createStageInteractor({
    getShot: () => shot,
    getStill: () => ({naturalWidth: 200, naturalHeight: 100}),
    onUpdate: () => { updates += 1; },
  });
  interactor.bind(fakeStage);
  assert.equal(interactor.getMode(), "off");
  assert.equal(interactor.getParallax(), false);
  assert.equal(interactor.getState(shot).parallax, false);
  interactor.setParallax(true);
  assert.equal(interactor.getParallax(), true);
  assert.equal(interactor.getState(shot).parallax, true);
  interactor.setParallax(false);
  assert.equal(interactor.getParallax(), false);
  interactor.setMode("light");
  assert.equal(interactor.getMode(), "light");
  // Focus is an on/off toggle for depth/focus effects (default off); there is no click-to-focus on an item.
  assert.equal(interactor.getFocus(), false);
  assert.equal(interactor.getState(shot).focus, false);
  interactor.setFocus(true);
  assert.equal(interactor.getFocus(), true);
  assert.equal(interactor.getState(shot).focus, true);
  interactor.setFocus(false);
  assert.equal(interactor.getFocus(), false);
  assert.equal(interactor.getState(shot).focus, false);
  assert.equal(interactor.pullFocusAt, undefined);
  assert.equal(interactor.setMode("focus"), undefined);
  assert.equal(interactor.getMode(), "light");
  assert.ok(updates >= 1);
  interactor.unbind();

  const {readFileSync} = await import("node:fs");
  const stageSrc = readFileSync(new URL("../h3_ui/soundstage/page/stage.js", import.meta.url), "utf8");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  const mixSrc = readFileSync(new URL("../h3_ui/soundstage/page/mix.js", import.meta.url), "utf8");
  assert.ok(stageSrc.includes("interaction?.parallax === false"));
  assert.ok(stageSrc.includes("parallax_scale: 0"));
  assert.ok(webgpuSrc.includes("960 / Math.max(1, stillSlot.width, stillSlot.height)"));
  assert.ok(mixSrc.includes('id: "stage-3d-look"'));
  assert.ok(mixSrc.includes('id: "stage-focus"'));
  assert.ok(stageSrc.includes("interaction?.focus !== false"));
  assert.ok(stageSrc.includes("focusOff: !focusOn"));
});

test("camera moves deliver organic Steadicam arcs, handheld micro-roll, and rotational impact impulse", () => {
  const panMid = cameraMotion(["pan_left"], 0.5);
  assert.ok(Math.abs(panMid.ty) > 0.2, "pan_left includes subtle Steadicam vertical arc mid-move");
  assert.ok(panMid.scale > 1.08, "pan_left breathes slightly in scale mid-move");
  assert.ok(panMid.angle < 0, "pan_left banks subtly into the pan");
  const panEnd = cameraMotion(["pan_left"], 1);
  assert.equal(panEnd.ty, 0);
  assert.equal(panEnd.angle, 0);
  assert.equal(panEnd.scale, 1.08);

  const swayMid = cameraMotion(["subtle_sway"], 0.5, 1.3);
  assert.ok(Math.abs(swayMid.angle) > 0.05, "subtle_sway adds organic handheld roll");

  const shakeMid = cameraMotion(["impact_shake"], 0.1, 0.04);
  assert.ok(Math.abs(shakeMid.angle) > 0.1, "impact_shake adds rotational roll kick");

  const tiltMid = cameraMotion(["dutch_tilt"], 0.5);
  assert.ok(Math.abs(tiltMid.tx) > 0.2, "dutch_tilt adds lateral tension drift mid-shot");
});

test("colorizeDepthRgba LUT maps endpoints and intermediate depths monotonically", () => {
  const pixels = new Uint8ClampedArray([
    0, 0, 0, 255,       // u = 0.0 -> dark indigo (13, 8, 41)
    128, 0, 0, 255,     // u ~ 0.5 -> warm crimson/orange midtone
    255, 255, 0, 255,   // u = 1.0 -> bright yellow (252, 242, 156)
  ]);
  colorizeDepthRgba(pixels);
  assert.deepEqual([...pixels.slice(0, 4)], [13, 8, 41, 255]);
  assert.ok(pixels[4] > 150 && pixels[4] < 245, `mid red ${pixels[4]}`);
  assert.equal(pixels[7], 255);
  assert.deepEqual([...pixels.slice(8, 12)], [252, 242, 156, 255]);
});

test("WebGPU shader module exposes optimized parallax and normal sharing helpers", async () => {
  const {WGSL, WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {camMoves, pointerEngaged} = await import("../h3_ui/soundstage/page/effects_webgpu.js");
  assert.ok(WGSL.includes("struct ParallaxSample"));
  assert.ok(WGSL.includes("struct ParallaxHit"));
  assert.ok(WGSL.includes("struct SurfaceInfo"));
  assert.ok(WGSL.includes("struct DepthStrata"));
  assert.ok(WGSL.includes("backBgTex"));
  assert.ok(WGSL.includes("frontBgTex"));
  assert.ok(WGSL.includes("fn decodeNormInvDepthFast("));
  assert.ok(WGSL.includes("fn projectPosToUv("));
  assert.ok(WGSL.includes("fn resolveSurfaceInfo("));
  assert.ok(WGSL.includes("fn computeDepthStrata("));
  assert.ok(WGSL.includes("fn sampleSoftShadow("));
  assert.ok(WGSL.includes("wetGloss"));
  assert.ok(WGSL.includes("charCov"));
  assert.ok(WGSL.includes("fn rainLayerDepth("));
  assert.ok(WGSL.includes("fn rainFloorSplash3D("));
  assert.ok(WGSL.includes("fn rainWallRunnels3D("));
  assert.ok(WGSL.includes("fn rainEdgeSplash("));
  assert.ok(WGSL.includes("fn rainGlassBeads("));
  assert.ok(WGSL.includes("fn emberLayerDepth("));
  assert.ok(WGSL.includes("fn bubbleLayerDepth("));
  assert.ok(WGSL.includes("fn petalLayerDepth("));
  assert.ok(WGSL.includes("fn fireflyLayerDepth("));
  assert.ok(WGSL.includes("fn fbm2("));
  assert.ok(WGSL.includes("fn fbm3("));
  assert.ok(WGSL.includes("const RG8_DECODE"));
  assert.ok(WGSL.includes("struct BaseOut"));
  assert.ok(WGSL.includes("fn packParallaxData("));
  assert.ok(WGSL.includes("fn unpackParallaxData("));
  assert.ok(WGSL.includes("fn sampleNormalAo("));
  assert.ok(WGSL.includes("fn waterCausticRgb("));
  assert.ok(WGSL.includes("backNormalAoTex"));
  assert.ok(WGSL.includes("frontNormalAoTex"));
  assert.ok(WGSL_PREP.includes("fn fsRefineDepth("));
  assert.ok(WGSL_PREP.includes("fn fsBakeNormalAo("));
  assert.ok(WGSL_PREP.includes("fn fsWarpDepthDown("));
  assert.ok(WGSL_PREP.includes("fn fsWarpDepthBlur("));
  const {readFileSync} = await import("node:fs");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  assert.ok(webgpuSrc.includes("gpuCompositeHdrPipeline"));
  assert.ok(webgpuSrc.includes("gpuBakeNormalAoPipeline"));
  assert.ok(webgpuSrc.includes("parallaxMotionActive"));
  assert.ok(webgpuSrc.includes("rgba16float"));
  assert.equal(camMoves({tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0}), false);
  assert.equal(camMoves({tx: 0, ty: 0, scale: 1.05, shake: 0, angle: 0, blur: 0}), true);
  assert.equal(camMoves(null, ["rack_focus"]), true);
  assert.equal(pointerEngaged(null), false);
  assert.equal(pointerEngaged({active: 0.5, mode: 1, parallaxX: 0, parallaxY: 0}), true);
  assert.equal(pointerEngaged({active: 0, mode: 0, parallaxX: 0.2, parallaxY: 0}), true);
});

test("stage, effects, and export pipeline forward SAM regions for full-frame scene segment occlusion", async () => {
  const {readFileSync} = await import("node:fs");
  const stage = readFileSync(new URL("../h3_ui/soundstage/page/stage.js", import.meta.url), "utf8");
  const effects = readFileSync(new URL("../h3_ui/soundstage/page/effects.js", import.meta.url), "utf8");
  const webgpu = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  const exportHtml = readFileSync(new URL("../h3_ui/soundstage/page/export_stage.html", import.meta.url), "utf8");
  assert.ok(stage.includes("regions: shot.regions || null"));
  assert.ok(stage.includes("backRegions: fading ? (background.regions || null) : null"));
  assert.ok(effects.includes("attachRegionAssets"));
  assert.ok(webgpu.includes("syncSceneRegionsTexture"));
  assert.ok(webgpu.includes("CHARACTER_REGION_RE"));
  assert.ok(webgpu.includes("hasSceneSeg"));
  assert.ok(exportHtml.includes("preloadRegionMasks"));
});

test("interrupted focus cues stay continuous on rapid switches, ties and reverse seeks", () => {
  const meta = {subject_z: 2};
  const cues = [
    {time: 0, z: 2}, {time: 1, z: 8}, {time: 1.3, z: 2},
    {time: 1.52, z: 10}, {time: 1.65, z: 5}, {time: 1.65, z: 3},
  ];
  const focus = t => resolveFocusDepthMeta(meta, cues, t).focus_z;
  assert.equal(focus(3), 3);
  assert.ok(Math.abs(focus(1.3) - 2.4384) < 0.001);
  for (const {time} of cues.slice(1)) {
    assert.ok(Math.abs(1 / focus(time - 0.0001) - 1 / focus(time + 0.0001)) < 0.001);
  }
  for (const t of [2.1, 1.65, 1.34, 0, 1.59, 1.1]) {
    assert.equal(focus(t), resolveFocusDepthMeta(meta, cues.slice(), t).focus_z);
  }
});

test("rack focus changes lens targets without steering the camera or light anchors", () => {
  const meta = {subject_z: 3, subject_uv: [0.5, 0.4]};
  const layers = [{
    preset: "rack_focus", focus_pull: "subject_shift", focus_regions: ["a", "b"],
    focus_depths_m: [2, 8], focus_centers: [[0.2, 0.5], [0.8, 0.6]],
  }];
  for (const [p, z, uv] of [[0, 2, [0.2, 0.5]], [1, 8, [0.8, 0.6]]]) {
    const resolved = resolveShotFocusDepthMeta(meta, layers, null, p, p * 4, ["rack_focus", "push_in"]);
    assert.equal(resolved.focus_z, z);
    assert.deepEqual(resolved.focus_uv, uv);
    assert.deepEqual(resolved.subject_uv, [0.5, 0.4]);
  }
});

test("3D camera moves drive viewpoint orbitX/orbitY and resolveShotFocusDepthMeta pulls focus across regions", () => {
  const pushMid = cameraFrame(["push_in"], 0.5, 2.0);
  assert.ok(Math.abs(pushMid.orbitX) > 0.3, `expected push_in 3D orbit arc, got ${pushMid.orbitX}`);
  const lookStart = cameraFrame(["look_3d"], 0.0, 0.0);
  const lookEnd = cameraFrame(["look_3d"], 1.0, 4.0);
  assert.ok(lookStart.orbitX < -0.5 && lookEnd.orbitX > 0.5, "look_3d should arc across 3D viewpoint");
  const dollyMid = cameraFrame(["dolly_focus"], 0.5, 2.0);
  assert.ok(dollyMid.scale > 1.02 && dollyMid.orbitY < -0.1, "dolly_focus should combine 3D dolly and vertical arc");

  const meta = {
    subject_z: 3.0,
    z_p10: 1.4,
    z_p25: 2.2,
    z_p50: 6.0,
    z_p90: 22.0,
    rack_start_z: 14.0,
    subject_uv: [0.5, 0.5],
  };
  const layers = [{
    preset: "dolly_focus",
    mode: "full_frame",
    focus_pull: "near_to_far",
    focus_regions: ["region_fg", "region_bg"],
    focus_depths_m: [1.5, 12.0],
    focus_centers: [[0.3, 0.6], [0.7, 0.3]],
  }];
  const startFocus = resolveShotFocusDepthMeta(meta, layers, null, 0.05, 0.2, ["dolly_focus"]);
  const midFocus = resolveShotFocusDepthMeta(meta, layers, null, 0.38, 1.5, ["dolly_focus"]);
  const endFocus = resolveShotFocusDepthMeta(meta, layers, null, 0.9, 3.6, ["dolly_focus"]);
  assert.equal(startFocus.focus_z, 1.5);
  assert.ok(midFocus.focus_z > 1.5 && midFocus.focus_z < 12.0, `expected smooth diopter focus pull, got ${midFocus.focus_z}`);
  assert.equal(endFocus.focus_z, 12.0);
  assert.ok(endFocus.subject_uv[0] > startFocus.subject_uv[0], "subject_uv 3D pivot should track focused region");
});

test("dynamic 3D light colors, shader uniforms, Canvas 2D fallback, and effect sets round-trip cleanly", async () => {
  assert.deepEqual(parseLightColor("cyan"), [0.36, 0.88, 1.0]);
  const parsedHex = parseLightColor("#ff8040");
  assert.ok(parsedHex && Math.abs(parsedHex[0] - 1) < 0.01 && Math.abs(parsedHex[1] - 0.502) < 0.01);
  assert.equal(parseLightColor("invalid_color"), null);

  const {WGSL} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  assert.ok(WGSL.includes("fn evalLightDynamics("));
  assert.ok(WGSL.includes("lightColorParams: vec4f"));
  assert.ok(WGSL.includes("lightStyleParams: vec4f"));
  assert.ok(WGSL.includes("camera3dParams: vec4f"));
  assert.ok(WGSL.includes("light == 11u"));
  assert.ok(WGSL.includes("light == 12u"));
  assert.ok(WGSL.includes("let invPivot = 1.0 / clamp(dp.subjectZ, 1.0, 8.0)"));
  assert.doesNotMatch(WGSL, /let (?:invPivot|pivotZ) = .*focusZ/);

  const catalog = {
    look_3d: {kind: "camera"},
    light_3d: {kind: "lighting"},
    env_light: {kind: "lighting"},
    warm_glow: {kind: "lighting"},
    rain: {kind: "atmosphere"},
  };
  const layers = [
    {preset: "look_3d", mode: "full_frame", focus_pull: "near_to_far", focus_regions: ["region_1", "region_2"]},
    {preset: "env_light", mode: "full_frame", intensity: 0.75, anchor: [0.45, 0.1], color: "night", light_level: "dramatic", light_motion: "clouds"},
    {preset: "light_3d", mode: "full_frame", intensity: 0.85, anchor: [0.62, 0.44], color: "cyan", light_level: "dramatic", light_motion: "sweep"},
    {preset: "warm_glow", mode: "full_frame", intensity: 0.85, anchor: [0.62, 0.44], color: "amber", light_level: "subtle", light_motion: "flicker"},
  ];
  const sets = layersToSets(layers, catalog);
  assert.equal(sets.length, 3, "differing light styles should stay in separate sets");
  assert.deepEqual(setsToLayers(sets, catalog), layers);

  // Canvas 2D fallback paints light_3d and env_light cleanly without throwing.
  const calls = [];
  const gradient = {addColorStop() {}};
  const ctx = new Proxy({}, {get: (_, name) => (...args) => {
    calls.push(name);
    if (name === "createRadialGradient" || name === "createLinearGradient") return gradient;
  }, set: () => true});
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  paintEffects(canvas, ["light_3d"], 0.8);
  paintEffects(canvas, ["env_light"], 0.8);
  assert.ok(calls.includes("fillRect"), "expected Canvas 2D light_3d/env_light fill");
});

test("single-region focus_regions locks focus, keeps depth/center alignment, gates 3D emitters, and preserves Canvas 2D blur", async () => {
  const meta = {
    subject_z: 3.0,
    z_p10: 1.4,
    z_p25: 2.2,
    z_p50: 6.0,
    z_p90: 22.0,
    rack_start_z: 14.0,
    subject_uv: [0.5, 0.5],
  };

  // Single-region focus_regions without focus_pull locks shallow on push_in, while dolly_focus still pulls.
  const locked = resolveShotFocusDepthMeta(meta, [{
    preset: "push_in",
    mode: "full_frame",
    focus_regions: ["region_fg"],
    focus_depths_m: [1.8],
    focus_centers: [[0.32, 0.58]],
  }], null, 0.5, 2.0, ["push_in"]);
  assert.equal(locked.focus_z, 1.8);
  assert.deepEqual(locked.subject_uv, [0.32, 0.58]);
  assert.equal(locked.explicit_focus_pull, true);

  const dollySingle = resolveShotFocusDepthMeta(meta, [{
    preset: "dolly_focus",
    mode: "full_frame",
    focus_regions: ["region_fg"],
    focus_depths_m: [1.8],
    focus_centers: [[0.32, 0.58]],
  }], null, 0.1, 0.4, ["dolly_focus"]);
  assert.notEqual(dollySingle.focus_z, 1.8, "dolly_focus with 1 focus region should pull focus rather than locking shallow");

  // Invalid depth entry skips its paired center cleanly without misaligning subsequent entries.
  const aligned = resolveShotFocusDepthMeta(meta, [{
    preset: "look_3d",
    mode: "full_frame",
    focus_regions: ["region_bad", "region_good"],
    focus_depths_m: [null, 7.5],
    focus_centers: [[0.1, 0.1], [0.76, 0.42]],
  }], null, 0.5, 2.0, ["look_3d"]);
  assert.equal(aligned.focus_z, 7.5);
  assert.deepEqual(aligned.subject_uv, [0.76, 0.42]);

  // 3D emitter promotion only triggers for point practical lights targeting light_source regions, never env_light or openings.
  const lampRegion = {id: "r_lamp", role: "light_source"};
  const windowRegion = {id: "r_win", role: "opening"};
  assert.equal(is3dEmitterLayer({preset: "light_3d", mode: "inside", region_id: "r_lamp", region_role: "light_source"}, [lampRegion], true), true);
  assert.equal(is3dEmitterLayer({preset: "warm_glow", mode: "inside", region_id: "r_lamp"}, [lampRegion], true), true);
  assert.equal(is3dEmitterLayer({preset: "flicker", mode: "inside", region_id: "r_lamp"}, [lampRegion], true), true);
  assert.equal(is3dEmitterLayer({preset: "env_light", mode: "inside", region_id: "r_lamp", region_role: "light_source"}, [lampRegion], true), false);
  assert.equal(is3dEmitterLayer({preset: "light_3d", mode: "inside", region_id: "r_win", region_role: "opening"}, [windowRegion], true), false);
  assert.equal(is3dEmitterLayer({preset: "warm_glow", mode: "inside", region_ids: ["r_lamp", "r_win"], region_role: "mixed"}, [lampRegion, windowRegion], true), false);
  assert.equal(is3dEmitterLayer({preset: "warm_glow", mode: "inside", region_id: "r_lamp", region_role: "light_source"}, [lampRegion], false), false);

  // Canvas 2D fallback retains rack_focus blur when explicit_focus_pull is active.
  const filters = [];
  const makeCtx = () => new Proxy({}, {
    get(target, prop) {
      if (prop === "canvas") return target.canvas;
      if (prop in target) return target[prop];
      return (..._args) => {};
    },
    set(target, prop, value) {
      if (prop === "filter") filters.push(value);
      target[prop] = value;
      return true;
    },
  });
  const doc = {
    createElement() {
      const ctx = makeCtx();
      const el = {width: 0, height: 0, getContext: () => ctx};
      ctx.canvas = el;
      return el;
    },
  };
  const overlayCtx = makeCtx();
  const overlay = {clientWidth: 640, clientHeight: 360, width: 640, height: 360, ownerDocument: doc, style: {}, getContext: () => overlayCtx};
  overlayCtx.canvas = overlay;
  const back = {style: {}, naturalWidth: 640, naturalHeight: 360, currentSrc: "shot.png", src: "shot.png", complete: true};
  const front = {style: {}};
  const shot = {
    index: 0,
    start: 0,
    end: 4,
    fade: 0,
    effects: ["rack_focus"],
    effect_layers: [{preset: "rack_focus", mode: "full_frame", focus_pull: "rack_in"}],
    depth_meta: meta,
    cues: {shake: [], flash: []},
  };
  paintStage({back, front, overlay}, {shot, background: shot, fading: false, time: 0.05}, true);
  assert.ok(filters.some((f) => typeof f === "string" && f.startsWith("blur(")), `expected Canvas 2D rack_focus blur, got ${JSON.stringify(filters)}`);

  // Verify probeWebGPU({ layers: true }), layerPassOps cleanup, and value-based sceneSegMemo caching.
  const {readFileSync} = await import("node:fs");
  const effectsSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects.js", import.meta.url), "utf8");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  assert.ok(effectsSrc.includes("probeWebGPU(repaintLast, { layers: true })"));
  assert.ok(webgpuSrc.includes("memo.invMin === invMin"));
  assert.ok(webgpuSrc.includes("l.focus_regions?.length"));
  assert.ok(webgpuSrc.replace(/\r\n/g, "\n").includes("finally {\n    renderTargets.trim();\n    layerPassOps.length = 0;\n    resolvedLayers.length = 0;\n  }"));
});

test("WebGPU layered 2.5D shaders expose fsLayerWarp, fsLayerDofComposite, and remove outward cliff dilation", async () => {
  const {WGSL, WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  assert.ok(WGSL.includes("fn samplePackedLayerDepth("));
  assert.ok(WGSL.includes("fn fsLayerWarp("));
  assert.ok(WGSL.includes("fn fsLayerDofComposite("));
  assert.ok(!WGSL.includes("dp.focusZ = 0.0;\n    let zCenter"));
  assert.ok(WGSL.includes("tap.a <= 0.01"));
  assert.ok(!WGSL_PREP.includes("nearHi > lo + span * 0.58"));
});

test("WebGPU pipeline preserves highlights in linear light, jitters floor splashes, avoids 720p cap, and prompts respect baked lighting", async () => {
  const {WGSL} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {readFileSync} = await import("node:fs");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  const batchPrompt = readFileSync(new URL("../prompts/prompt_soundstage_effects.txt", import.meta.url), "utf8");
  const shotPrompt = readFileSync(new URL("../prompts/prompt_soundstage_shot_effects.txt", import.meta.url), "utf8");

  assert.ok(WGSL.includes("fn srgbToLinear("));
  assert.ok(WGSL.includes("fn linearToSrgb("));
  assert.ok(WGSL.includes("fn loadExactTexel("));
  assert.ok(WGSL.includes("hiProtect"));
  assert.ok(WGSL.includes("ambientShare"));
  assert.ok(WGSL.includes("let jitter = (rndPos - vec2f(0.5)) * 0.50;"));

  assert.ok(webgpuSrc.includes('syncRenderTarget(`${prefix}A`, w, h, "rgba16float")'));
  assert.ok(webgpuSrc.includes('syncRenderTarget(`${prefix}B`, w, h, "rgba16float")'));
  assert.ok(webgpuSrc.includes('createFragmentPipeline(device, layout, module, "vs", "fsLayer", ["rgba16float"])'));
  assert.ok(!webgpuSrc.includes("layerCount >= 3 ? Math.min(1280, baseMax)"));

  assert.match(batchPrompt, /baked lighting/i);
  assert.match(shotPrompt, /baked lighting/i);
});

test("WebGPU permanent HDR, multi-scale bloom, crisp detail, and optimized host pipelines", async () => {
  const {WGSL, WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {readFileSync} = await import("node:fs");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");

  assert.ok(!WGSL.includes("qualityParams"));
  assert.ok(!WGSL.includes("BLOOM_TAPS4"));
  assert.ok(!WGSL.includes("applyHighlightBloom"));
  assert.ok(!WGSL.includes("fsLayerPresent"));
  assert.ok(!webgpuSrc.includes("RENDER_QUALITY_OPTIONS"));
  assert.ok(!webgpuSrc.includes("gpuLayerPresentPipeline"));
  assert.ok(!webgpuSrc.includes("gpuCompositePipeline"));

  assert.ok(WGSL.includes("fn ditherOut("));
  assert.ok(WGSL.includes("fn tonemapHdr("));
  assert.ok(WGSL.includes("fn sampleCrispStill("));
  assert.ok(WGSL_PREP.includes("fn fsBloomDown("));
  assert.ok(WGSL_PREP.includes("fn fsBloomUp("));
  assert.ok(WGSL_PREP.includes("fn fsPostPresent("));
  assert.ok(webgpuSrc.includes("ADDITIVE_RGB_BLEND"));
  assert.ok(webgpuSrc.includes("POST_PRESENT_SLOT"));
});

test("2.5D simulation shaders expose smooth heightfield, foreground cliff detection, depth-gated background sampling, VOGEL12, and moving-eye 3D speculars", async () => {
  const {WGSL, WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {readFileSync} = await import("node:fs");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");

  assert.ok(WGSL.includes("fn decodeNormInvDepthSmooth("));
  assert.ok(WGSL.includes("fn cameraEyePos3D("));
  assert.ok(WGSL.includes("const VOGEL12"));
  assert.ok(WGSL.includes("steadyEngage"));
  assert.ok(WGSL.includes("let bgNear = min(prevD, prevPrevD);"));
  assert.ok(WGSL.includes("(curD - prevD) > 0.12"));
  assert.ok(WGSL.includes("phaseBoost"));
  assert.ok(WGSL_PREP.includes("@group(0) @binding(4) var texC: texture_2d<f32>;"));
  assert.ok(WGSL.includes("if (tapN <= bgNear + 0.08)"));
  assert.ok(WGSL.includes("sampleHoleColor(tex, warpDepthTex"));
  assert.ok(WGSL.includes("mapped.bgPlateUv"));
  assert.ok(WGSL.includes("dp.hasDepth > 1.5"));
  assert.ok(webgpuSrc.includes("runPass(gpuWarpDepthDownPipeline"));
  assert.ok(webgpuSrc.includes("useSceneSeg ? sceneSeg?.view"));
});

test("stage_interact cushions letterbox margins smoothly and converges with zero overshoot via critically-damped spring", async (t) => {
  const {clientPointToImageUv, createStageInteractor} = await import("../h3_ui/soundstage/page/stage_interact.js");
  const prevRaf = Object.getOwnPropertyDescriptor(globalThis, "requestAnimationFrame");
  const prevCaf = Object.getOwnPropertyDescriptor(globalThis, "cancelAnimationFrame");
  let rafQueue = [];
  Object.defineProperty(globalThis, "requestAnimationFrame", {
    value: (cb) => { rafQueue.push(cb); return rafQueue.length; },
    configurable: true,
  });
  Object.defineProperty(globalThis, "cancelAnimationFrame", {
    value: () => { rafQueue = []; },
    configurable: true,
  });
  t.after(() => {
    prevRaf ? Object.defineProperty(globalThis, "requestAnimationFrame", prevRaf) : delete globalThis.requestAnimationFrame;
    prevCaf ? Object.defineProperty(globalThis, "cancelAnimationFrame", prevCaf) : delete globalThis.cancelAnimationFrame;
  });

  // 200x200 square stage displaying a 200x100 (2:1) landscape still -> 50px top/bottom letterbox bars.
  const fakeStage = {
    getBoundingClientRect: () => ({left: 0, top: 0, width: 200, height: 200}),
    listeners: new Map(),
    addEventListener(ev, fn) { this.listeners.set(ev, fn); },
    removeEventListener(ev) { this.listeners.delete(ev); },
  };
  const still = {naturalWidth: 200, naturalHeight: 100};
  const ptBar = clientPointToImageUv(180, 42, fakeStage, still);
  assert.equal(ptBar.inside, false, "y=42 lies inside top letterbox bar");
  assert.equal(ptBar.stageInside, true, "y=42 is still inside stage container");
  assert.ok(ptBar.marginDist > 0 && ptBar.marginDist < 0.22, `expected gentle marginDist, got ${ptBar.marginDist}`);

  const shot = {shot_id: "s1", url: "s1.jpg", depth_meta: {subject_z: 3.5}};
  const interactor = createStageInteractor({
    getShot: () => shot,
    getStill: () => still,
    initialParallax: true,
  });
  interactor.bind(fakeStage);

  // Move pointer to right edge inside image (x=200, y=100 -> targetPx = +1.0) and step spring frames.
  fakeStage.listeners.get("pointermove")({clientX: 200, clientY: 100, altKey: false, shiftKey: false});
  let now = 1000;
  let prevPx = 0;
  for (let step = 0; step < 30 && rafQueue.length; step++) {
    const fn = rafQueue.shift();
    now += 16;
    fn(now);
    const curPx = interactor.getState(shot)?.pointer?.parallaxX ?? 0;
    assert.ok(curPx >= prevPx - 1e-6, `spring should advance monotonically: ${curPx} < ${prevPx}`);
    assert.ok(curPx <= 1.0001, `critically-damped spring must never overshoot +1.0: got ${curPx}`);
    prevPx = curPx;
  }
  assert.ok(prevPx > 0.99, `expected spring to converge to +1.0, got ${prevPx}`);

  // Touching slightly into the top letterbox bar (y=42) cushions smoothly instead of dropping straight to 0.
  fakeStage.listeners.get("pointermove")({clientX: 200, clientY: 42, altKey: false, shiftKey: false});
  for (let step = 0; step < 25 && rafQueue.length; step++) {
    const fn = rafQueue.shift();
    now += 16;
    fn(now);
  }
  const cushionedPx = interactor.getState(shot)?.pointer?.parallaxX ?? 0;
  assert.ok(cushionedPx > 0.2 && cushionedPx < 0.95, `expected cushioned letterbox parallax, got ${cushionedPx}`);
  interactor.unbind();
});

test("stage preserves explicit look_3d/dolly_focus parallax when manual 3D Look is Off, and Visual Effects editors toggle 3D Look", async (t) => {
  const {readFileSync} = await import("node:fs");
  const stageSrc = readFileSync(new URL("../h3_ui/soundstage/page/stage.js", import.meta.url), "utf8");
  const pickerSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_picker.js", import.meta.url), "utf8");
  assert.ok(stageSrc.includes('explicit3dMove'));
  assert.ok(pickerSrc.includes('"3D Look: On" : "3D Look"'));

  // Verify DOM toggle in Visual Effects editor (createEffectsPass) switches "3D Look" <-> "3D Look: On".
  const makeNode = (tag) => ({
    tag, style: {}, dataset: {}, children: [],
    removeAttribute() {}, setAttribute(k, v) { this[k] = v; },
    decode: () => Promise.resolve(),
    getContext: () => null,
    replaceChildren(...nodes) { this.children = nodes; },
    querySelector: (selector) => selector === ".style-body" ? {scrollTop: 0} : null,
    showModal() { this.open = true; },
    close() { this.open = false; },
  });
  const previousDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const previousImg = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "document", {value: {createElement: makeNode}, configurable: true});
  Object.defineProperty(globalThis, "Image", {value: class { set src(v) { this._src = v; } decode() { return Promise.resolve(); } }, configurable: true});
  t.after(() => {
    previousDoc ? Object.defineProperty(globalThis, "document", previousDoc) : delete globalThis.document;
    previousImg ? Object.defineProperty(globalThis, "Image", previousImg) : delete globalThis.Image;
  });

  const h = (tag, attrs = {}, ...children) => ({tag, ...attrs,
    children: children.flat(Infinity).filter((child) => child != null && child !== false)});
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  const text = (node) => typeof node === "object" ? (node.textContent ?? (node.children || []).map(text).join("")) : String(node);
  const dialog = makeNode("dialog");
  const $ = (id) => id === "effect-pass-dialog" ? dialog : null;

  const catalog = {look_3d: {kind: "camera", label: "3D Look", modes: ["full_frame"]}};
  const shot = {
    shot_id: "shot_1", index: 0, image: "shot_1.jpg", segmented: false,
    regions: [], effects: [{preset: "look_3d", mode: "full_frame"}],
    default: [{preset: "look_3d", mode: "full_frame"}], proposal: null,
  };
  const state = {
    boot: {gpu: true, video: {enhancement_presets: catalog, enhancement_max_layers: 16}},
    project: {
      name: "Stage 3D",
      result: {sounds: []},
      video: {
        orientation: "landscape",
        plan: {rows: [{index: 0, start: 0, end: 4, image: "/still/shot_1.jpg"}]},
        stills: {shots: [{index: 0, shot_id: "shot_1", depth_url: "/depth/shot_1.png", depth_meta: {inv_min: 0, inv_max: 0.5}}]},
        effect_enhancement: {shots: [shot]},
      },
    },
  };
  const pass = createEffectsPass({
    state, $, h,
    call: async () => ({}),
    copy: () => {},
    writer: () => ({}),
    interrupt: () => {},
    busy: () => false,
  });
  pass.open(shot);
  const lookBtnOff = walk(dialog).find((n) => n.tag === "button" && text(n) === "3D Look");
  assert.ok(lookBtnOff, "expected 3D Look toggle button in Visual Effects editor");
  assert.equal(lookBtnOff["aria-pressed"], "false");
  lookBtnOff.onclick();
  const lookBtnOn = walk(dialog).find((n) => n.tag === "button" && text(n) === "3D Look: On");
  assert.ok(lookBtnOn, "expected clicking 3D Look toggle to activate 3D Look: On");
  assert.equal(lookBtnOn["aria-pressed"], "true");
});

test("focus skips invalid planes without shifting centers and only dolly tracks a moving target", () => {
  const meta = Object.freeze({subject_z: 3, subject_uv: [0.5, 0.46]});
  const layer = {
    focus_pull: "subject_shift",
    focus_depths_m: [0, 2, NaN, 6, 10],
    focus_centers: [[0, 0], [0.2, 0.3], [1, 1], [0.6, 0.7], [0.9, 0.9]],
  };
  const cues = [{time: 0, z: 8}, {time: 1, z: 12}];
  for (const preset of ["rack_focus", "dolly_focus"]) {
    const sample = p => resolveShotFocusDepthMeta(meta, [{...layer, preset}], cues, p, p * 3);
    assert.deepEqual(sample(0).focus_uv, [0.2, 0.3]);
    assert.deepEqual(sample(1).focus_uv, [0.6, 0.7]);
    const mid = sample(0.49);
    assert.equal(mid.focus_z, 3); // Midpoint in diopters between 2 m and 6 m.
    assert.deepEqual(mid.focus_uv, [0.4, 0.5]);
    assert.deepEqual(mid.subject_uv, preset === "dolly_focus" ? mid.focus_uv : meta.subject_uv);
  }
});

test("focus switching trajectories eliminate round3 scale freezing, widen focus pull to C2 smootherstep", async (t) => {
  const {createStageInteractor} = await import("../h3_ui/soundstage/page/stage_interact.js");

  // 1) Sub-micron round6 camera motion: 0 frozen scale frames across a 90-frame dolly_focus shot.
  const scales = [];
  for (let i = 0; i < 90; i++) {
    const p = i / 89;
    scales.push(cameraFrame(["dolly_focus"], p, p * 3.0).scale);
  }
  let frozenSteps = 0;
  for (let i = 1; i < scales.length; i++) {
    if (Math.abs(scales[i] - scales[i - 1]) < 1e-9) frozenSteps++;
    assert.ok(scales[i] > scales[i - 1], `dolly_focus scale must advance smoothly every frame (${i}): ${scales[i - 1]} -> ${scales[i]}`);
  }
  assert.equal(frozenSteps, 0);

  // 2) C2 smootherstep focus pull spans p = 0.12..0.86 (~70% active shot duration) with smooth diopter progression.
  const meta = {
    subject_z: 2.0, z_p10: 1.4, z_p25: 2.0, z_p50: 4.5, z_p90: 22.0, rack_start_z: 18.0, subject_uv: [0.3, 0.5],
  };
  const layers = [{
    preset: "dolly_focus", mode: "full_frame", focus_pull: "near_to_far",
    focus_regions: ["fg", "bg"], focus_depths_m: [2.0, 4.2], focus_centers: [[0.3, 0.5], [0.7, 0.5]],
  }];
  const invFocus = [];
  for (let i = 0; i < 90; i++) {
    const p = i / 89;
    const dm = resolveShotFocusDepthMeta(meta, layers, null, p, p * 3.0, ["dolly_focus"]);
    invFocus.push(1 / dm.focus_z);
  }
  const activeSteps = invFocus.slice(1).filter((v, idx) => Math.abs(v - invFocus[idx]) > 1e-4).length;
  assert.ok(activeSteps / 89 > 0.65, `expected smooth focus glide across >65% of shot, got ${activeSteps}/89`);
});

test("WebGPU optical DoF exposes VOGEL16, near-field CoC dilation, layer defocus coherence, and suppresses redundant CSS blur", async () => {
  const {WGSL} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {readFileSync} = await import("node:fs");
  const stageSrc = readFileSync(new URL("../h3_ui/soundstage/page/stage.js", import.meta.url), "utf8");
  const passSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_pass.js", import.meta.url), "utf8");
  const pickerSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_picker.js", import.meta.url), "utf8");

  assert.ok(WGSL.includes("const VOGEL16"));
  assert.ok(WGSL.includes("fn opticalCocCurve("));
  assert.ok(WGSL.includes("fn computeOpticalCoc("));
  assert.ok(WGSL.includes("nearMaxCoc"));
  assert.ok(WGSL.includes("gatherCoc"));
  assert.ok(WGSL.includes("let hasBehind = signedCenterR < -0.25 && behindWeight > 0.0001;"));
  assert.ok(WGSL.includes("layerCoc"));
  assert.ok(WGSL.includes("defocusAlbedoMix"));
  assert.ok(stageSrc.includes('overlay.style?.visibility === "hidden"'));
  assert.ok(passSrc.includes("0.005"));
  assert.ok(pickerSrc.includes("0.005"));

  // Verify stage.js suppresses DOM CSS filter blur on still when WebGPU canvas is presenting (overlay hidden).
  const overlay = {
    clientWidth: 320, clientHeight: 180, width: 320, height: 180,
    style: {visibility: "hidden"},
    getContext: () => ({clearRect() {}}),
  };
  const back = {style: {filter: "blur(4px)"}, naturalWidth: 320, naturalHeight: 180, currentSrc: "s.png", src: "s.png", complete: true};
  const front = {style: {}};
  const shot = {
    index: 0, start: 0, end: 4, fade: 0,
    effects: ["rack_focus"],
    cues: {shake: [], flash: []},
  };
  paintStage({back, front, overlay}, {shot, background: shot, fading: false, time: 0.05}, true);
  assert.equal(back.style.filter, "none");
});

test("MoGe-2 normal visualization, alpha-weighted fsBakeNormalAo fallback, and Show normals toggles work across pass and picker", async (t) => {
  const {colorizeNormalRgba} = await import("../h3_ui/soundstage/page/effects.js");
  const {WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {openEffectsPicker} = await import("../h3_ui/soundstage/page/effects_picker.js");

  // 1) colorizeNormalRgba converts OpenCV (+Y down, B=-nz) to human-readable (+Y up, periwinkle +Z) while preserving A=0.
  const px = new Uint8ClampedArray([
    128, 128, 255, 255, // front-facing wall (0, 0, -1) -> (128, 127, 255, 255)
    128, 0, 0, 255,     // upward-facing floor (0, -1, 0) -> bright green (128, 255, 128, 255)
    128, 128, 255, 0,   // masked sky (A=0) -> left transparent
  ]);
  colorizeNormalRgba(px);
  assert.deepEqual([...px.slice(0, 4)], [128, 127, 255, 255]);
  assert.deepEqual([...px.slice(4, 8)], [128, 255, 128, 255]);
  assert.equal(px[11], 0);

  // 2) WGSL_PREP fsBakeNormalAo blends MoGe-2 RGBA validity with Depth Pro 2 fallback via 4-tap alpha-weighted lookup.
  assert.ok(WGSL_PREP.includes("let mogeCov = clamp(w00 + w10 + w01 + w11, 0.0, 1.0);"));
  assert.ok(WGSL_PREP.includes("let blended = mix(nDepth, nMoge, mogeCov);"));

  // 3) Quick preset picker (openEffectsPicker) renders Show normals / Hide normals mutually exclusively with Show depth.
  const makeNode = (tag) => ({
    tag, style: {}, dataset: {}, classList: {toggle() {}, add() {}, remove() {}}, children: [], value: tag === "select" ? "shot" : "",
    removeAttribute() {}, setAttribute(k, v) { this[k] = v; },
    addEventListener() {}, removeEventListener() {},
    decode: () => Promise.resolve(),
    getContext: () => null,
    replaceChildren(...nodes) { this.children = nodes; },
    querySelector: () => ({textContent: ""}),
    querySelectorAll: () => [],
    showModal() { this.open = true; },
    close() { this.open = false; this.onclose?.(); },
  });
  const prevWin = Object.getOwnPropertyDescriptor(globalThis, "window");
  const prevImg = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "window", {value: {matchMedia: () => null}, configurable: true});
  Object.defineProperty(globalThis, "Image", {value: class { set src(v) { this._src = v; } decode() { return Promise.resolve(); } }, configurable: true});
  t.after(() => {
    prevWin ? Object.defineProperty(globalThis, "window", prevWin) : delete globalThis.window;
    prevImg ? Object.defineProperty(globalThis, "Image", prevImg) : delete globalThis.Image;
  });

  const h = (tag, attrs = {}, ...children) => {
    const node = {...makeNode(tag), ...attrs};
    node.children = children.flat(Infinity).filter((c) => c != null && c !== false);
    return node;
  };
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  const text = (node) => typeof node === "object" ? (node.textContent ?? (node.children || []).map(text).join("")) : String(node);
  const pickerDialog = makeNode("dialog");
  pickerDialog.open = true;
  openEffectsPicker({
    h,
    dialog: pickerDialog,
    row: {index: 0, image: "/still/s0.jpg", effects: []},
    orientation: "landscape",
    presets: {light_3d: {kind: "lighting", label: "3D Light", description: "3D relighting"}},
    depthUrl: "/depth/s0.png",
    depthMeta: {inv_min: 0, inv_max: 0.5},
    normalUrl: "/normal/s0.png",
    save: async () => true,
    restoreFocus: () => {},
  });

  const findBtn = (lbl) => walk(pickerDialog).find((n) => n.tag === "button" && text(n) === lbl);
  const frameNode = walk(pickerDialog).find((n) => n.class === "effect-preview-frame");
  assert.ok(findBtn("Show depth"));
  assert.ok(findBtn("Show normals"));
  findBtn("Show depth").onclick();
  assert.equal(frameNode.dataset.showDepth, "true");
  assert.equal(frameNode.dataset.showNormal, "false");
  findBtn("Show normals").onclick();
  assert.equal(frameNode.dataset.showNormal, "true");
  assert.equal(frameNode.dataset.showDepth, "false");
  assert.ok(findBtn("Hide normals"));
  pickerDialog.close();
});

test("Phase 1-5: orthogonal impact_shake, unified layer aliases, bloom fast-skip, water_reflection, heat_haze, memory_grade, and optical transitions", async (t) => {
  const {
    CAMERA_IMPULSE_PRESETS,
    PRESET_ALIASES,
    canonicalizeEffectLayer,
    normalizeEffectLayers,
  } = await import("../h3_ui/soundstage/page/effects.js");
  const {
    TRANSITION_MODE_IDS,
    presetBloomStrength,
    resolveLayersBloomStrength,
  } = await import("../h3_ui/soundstage/page/effects_webgpu.js");
  const {WGSL, WGSL_PREP} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const {openEffectsPicker} = await import("../h3_ui/soundstage/page/effects_picker.js");

  // 1) WGSL & WGSL_PREP brace/paren structural balance + new shader branches
  for (const [label, code] of [["WGSL", WGSL], ["WGSL_PREP", WGSL_PREP]]) {
    let braces = 0, parens = 0;
    const stripped = code.replace(/\/\/[^\n]*/g, '');
    for (const ch of stripped) {
      if (ch === "{") braces++;
      else if (ch === "}") braces--;
      else if (ch === "(") parens++;
      else if (ch === ")") parens--;
      assert.ok(braces >= 0 && parens >= 0, `${label} unbalanced closing delimiter`);
    }
    assert.equal(braces, 0, `${label} brace count mismatch`);
    assert.equal(parens, 0, `${label} paren count mismatch`);
  }
  assert.ok(WGSL.includes("transitionParams: vec4f"));
  assert.ok(WGSL.includes("atmo == 11u"));
  assert.ok(WGSL.includes("atmo == 12u"));
  assert.ok(WGSL.includes("light == 13u"));
  assert.ok(WGSL.includes("transMode == 1"));
  assert.ok(WGSL.includes("transMode == 2"));
  assert.ok(WGSL.includes("transMode == 3"));
  assert.ok(WGSL.includes("if (floorMask > 0.01 && vistaFade > 0.01 && distFade > 0.02)"));

  // 2) Orthogonal impact_shake composes over push_in and decays back cleanly to pure push_in
  assert.ok(CAMERA_IMPULSE_PRESETS.has("impact_shake"));
  const purePush = cameraFrame(["push_in"], 0.25, 1.0, 0.08);
  const shakenPush = cameraFrame(["push_in", "impact_shake"], 0.25, 1.0, 0.08);
  assert.ok(shakenPush.shake > 0.5, "expected active impact_shake impulse at cueSeconds=0.08");
  assert.notEqual(shakenPush.tx, purePush.tx, "expected impact_shake lateral displacement on top of push_in");
  assert.ok(shakenPush.scale > purePush.scale, "expected impact_shake scale punch on top of push_in");
  const settledPush = cameraFrame(["push_in", "impact_shake"], 0.25, 1.0, 0.8);
  assert.equal(settledPush.shake, 0);
  assert.equal(settledPush.scale, purePush.scale);
  assert.equal(settledPush.orbitX, purePush.orbitX);

  // effectCues detects layer.impulse === "impact_shake"
  const impulseCues = effectCues(
    [{start: 0, end: 4, effects: ["push_in"], effect_layers: [{preset: "push_in", mode: "full_frame", impulse: "impact_shake"}]}],
    [{name: "explosion", start: 1.5, volume: 0.9}],
  );
  assert.deepEqual(impulseCues[0].shake, [0, 1.5]);

  // 3) Unified layer normalization & alias resolution
  assert.ok(PRESET_ALIASES.warm_glow);
  const resolved = normalizeEffectLayers(["warm_glow", {preset: "rack_focus", mode: "full_frame"}], {resolveAliases: true});
  assert.equal(resolved[0].preset, "light_3d");
  assert.equal(resolved[0].alias_of, "warm_glow");
  assert.equal(resolved[0].color, "warm");
  assert.equal(canonicalizeEffectLayer({preset: "warm_glow", color: "cyan"}).color, "cyan");
  assert.equal(resolved[1].preset, "dolly_focus");
  assert.equal(resolved[1].focus_pull, "rack_in");

  // 4) Phase 2 Bloom fast-skip: non-emissive presets return 0 bloomStrength while emissive/halation presets return > 0
  assert.equal(presetBloomStrength(ATMO_IDS.rain, 0), 0);
  assert.equal(presetBloomStrength(ATMO_IDS.heat_haze, LIGHT_IDS.vignette), 0);
  assert.equal(resolveLayersBloomStrength([{preset: "rain"}, {preset: "film_grain"}]), 0);
  assert.ok(presetBloomStrength(ATMO_IDS.water_reflection, 0) > 0);
  assert.ok(presetBloomStrength(0, LIGHT_IDS.memory_grade) > 0);
  assert.ok(resolveLayersBloomStrength([], [], TRANSITION_MODE_IDS.rack_dissolve) > 0);
  const glow = [{preset: "dream_bloom", intensity: 0.5}];
  assert.equal(resolveLayersBloomStrength([{preset: "dream_bloom", intensity: 0}]), 0);
  assert.equal(resolveLayersBloomStrength(glow), 0.16);
  assert.equal(resolveLayersBloomStrength([], glow, 0, 0), 0);
  assert.equal(resolveLayersBloomStrength([], glow, 0, 0.25), 0.04);
  assert.equal(resolveLayersBloomStrength(glow, [], 0, 1), 0);
  assert.equal(resolveLayersBloomStrength([], [], TRANSITION_MODE_IDS.rack_dissolve, 1), 0);

  // 5) Canvas 2D renders water_reflection, heat_haze, and memory_grade without throwing
  const calls = [];
  const gradient = {addColorStop() {}};
  const ctx = new Proxy({}, {
    get: (_, name) => (...args) => {
      calls.push(name);
      if (name === "createRadialGradient" || name === "createLinearGradient") return gradient;
    },
    set: () => true,
  });
  const canvas = {clientWidth: 640, clientHeight: 360, getContext: () => ctx};
  paintEffects(canvas, ["water_reflection", "memory_grade"], 1.2);
  paintEffects(canvas, ["heat_haze"], 0.9);
  assert.ok(calls.includes("fillRect"));

  // 6) Optical transitions: rack_dissolve drives outgoing & incoming blur in paintStage; whip_pan translates stills in CSS fallback
  const overlay = {clientWidth: 320, clientHeight: 180, width: 320, height: 180, style: {visibility: "visible"}, getContext: () => null};
  const back = {style: {}, dataset: {}};
  const front = {style: {}, dataset: {}};
  const s0 = {index: 0, start: 0, end: 2, fade: 0, transition: "cut", effects: [], cues: {shake: [], flash: []}};
  const s1 = {index: 1, start: 2, end: 4, fade: 0.6, transition: "rack_dissolve", effects: [], cues: {shake: [], flash: []}};
  paintStage({back, front, overlay}, {shot: s1, background: s0, fading: true, time: 2.3}, true);
  assert.match(back.style.filter, /^blur\(/);
  assert.match(front.style.filter, /^blur\(/);

  const s2 = {index: 2, start: 4, end: 6, fade: 0.4, transition: "whip_pan", effects: [], cues: {shake: [], flash: []}};
  paintStage({back, front, overlay}, {shot: s2, background: s1, fading: true, time: 4.2}, true);
  assert.match(back.style.transform, /^translateX\(/);
  assert.match(front.style.transform, /^translateX\(/);

  // 7) layersToSets & setsToLayers group orthogonal base camera + impact_shake cleanly
  const camCatalog = {
    push_in: {kind: "camera", label: "Slow push in", modes: ["full_frame"]},
    impact_shake: {kind: "camera", label: "Impact shake", modes: ["full_frame"]},
    water_reflection: {kind: "atmosphere", label: "Water reflection", modes: ["full_frame", "inside", "outside", "behind"]},
    memory_grade: {kind: "lighting", label: "Flashback grade", modes: ["full_frame", "inside", "outside"]},
  };
  const camStack = [
    {preset: "push_in", mode: "full_frame", focus_pull: "near_to_far"},
    {preset: "impact_shake", mode: "full_frame"},
    {preset: "memory_grade", mode: "full_frame", intensity: 0.8, color: "amber"},
  ];
  const grouped = layersToSets(camStack, camCatalog);
  assert.equal(grouped.length, 1);
  assert.deepEqual(grouped[0].presets, ["push_in", "impact_shake", "memory_grade"]);
  const roundTripped = setsToLayers(grouped, camCatalog);
  assert.deepEqual(roundTripped, camStack);

  // 8) Quick picker allows selecting push_in + impact_shake simultaneously
  const makeNode = (tag) => ({
    tag, style: {}, dataset: {}, classList: {toggle() {}, add() {}, remove() {}}, children: [], value: tag === "select" ? "camera" : "",
    removeAttribute() {}, setAttribute(k, v) { this[k] = v; },
    addEventListener() {}, removeEventListener() {},
    decode: () => Promise.resolve(),
    getContext: () => null,
    replaceChildren(...nodes) { this.children = nodes; },
    querySelector: () => ({textContent: ""}),
    querySelectorAll: () => [],
    showModal() { this.open = true; },
    close() { this.open = false; this.onclose?.(); },
  });
  const prevWin = Object.getOwnPropertyDescriptor(globalThis, "window");
  const prevImg = Object.getOwnPropertyDescriptor(globalThis, "Image");
  Object.defineProperty(globalThis, "window", {value: {matchMedia: () => null}, configurable: true});
  Object.defineProperty(globalThis, "Image", {value: class { set src(v) { this._src = v; } decode() { return Promise.resolve(); } }, configurable: true});
  t.after(() => {
    prevWin ? Object.defineProperty(globalThis, "window", prevWin) : delete globalThis.window;
    prevImg ? Object.defineProperty(globalThis, "Image", prevImg) : delete globalThis.Image;
  });
  const h = (tag, attrs = {}, ...children) => {
    const node = {...makeNode(tag), ...attrs};
    node.children = children.flat(Infinity).filter((c) => c != null && c !== false);
    return node;
  };
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  let savedEffects = null;
  const pickerDialog = makeNode("dialog");
  openEffectsPicker({
    h,
    dialog: pickerDialog,
    row: {index: 0, image: "", effects: ["push_in"]},
    orientation: "landscape",
    presets: camCatalog,
    save: async (eff) => { savedEffects = eff; return true; },
    restoreFocus: () => {},
  });
  const shakeCard = walk(pickerDialog).find((n) => n.tag === "button" && n["data-effect"] === "impact_shake");
  assert.ok(shakeCard, "expected impact_shake card in camera tab");
  shakeCard.onclick();
  const applyBtn = walk(pickerDialog).find((n) => n.tag === "button" && n.children?.[0] === "Apply effects");
  await applyBtn.onclick();
  assert.deepEqual(savedEffects, ["push_in", "impact_shake"]);
});

test("manual 3D light supports type and strength controls with gentler default", async () => {
  const {
    CURSOR_LIGHT_TYPES,
    DEFAULT_CURSOR_LIGHT_STRENGTH,
    createStageInteractor,
  } = await import("../h3_ui/soundstage/page/stage_interact.js");
  const {WGSL} = await import("../h3_ui/soundstage/page/effects_shaders.js");

  assert.equal(DEFAULT_CURSOR_LIGHT_STRENGTH, 0.55);
  assert.deepEqual(CURSOR_LIGHT_TYPES.map((t) => t.id), ["point", "sun", "moon", "spot", "fire"]);
  assert.ok(WGSL.includes("ptrLightType") && WGSL.includes("ptrStrength"));

  let updates = 0;
  let moveHandler = null;
  const stageEl = {
    getBoundingClientRect: () => ({left: 0, top: 0, width: 200, height: 100}),
    addEventListener: (name, fn) => { if (name === "pointermove") moveHandler = fn; },
    removeEventListener: () => {},
  };
  const shot = {shot_id: "s1", url: "/s1.jpg", depth_meta: {subject_z: 3.0}};
  const interactor = createStageInteractor({
    getShot: () => shot,
    getStill: () => ({naturalWidth: 200, naturalHeight: 100}),
    onUpdate: () => { updates += 1; },
    initialMode: "light",
  });
  interactor.bind(stageEl);
  assert.equal(interactor.getLightType(), "point");
  assert.equal(interactor.getLightStrength(), 0.55);

  interactor.setLightType("sun");
  interactor.setLightStrength(0.35);
  assert.equal(interactor.getLightType(), "sun");
  assert.equal(interactor.getLightStrength(), 0.35);

  interactor.setLightStrength(5.0);
  assert.equal(interactor.getLightStrength(), 1.0);
  interactor.setLightStrength(0.01);
  assert.equal(interactor.getLightStrength(), 0.15);
  interactor.setLightType("unknown_type");
  assert.equal(interactor.getLightType(), "point");

  interactor.setLightType("moon");
  interactor.setLightStrength(0.45);
  const origRaf = globalThis.requestAnimationFrame;
  let rafCb = null;
  globalThis.requestAnimationFrame = (cb) => { rafCb = cb; return 1; };
  try {
    moveHandler({clientX: 120, clientY: 40});
    rafCb?.(16);
    const st = interactor.getState(shot);
    assert.equal(st.pointer?.lightType, "moon");
    assert.equal(st.pointer?.lightStrength, 0.45);
    assert.ok(updates > 0);

    // Lock light on click, nudge Z offset, and read spec for saving to shot.
    assert.equal(interactor.toggleLightLockAt(100, 50), true);
    interactor.nudgeLightZ(0.5);
    const spec = interactor.getCurrentLightSpec(shot);
    assert.equal(spec.locked, true);
    assert.equal(spec.lightType, "moon");
    assert.equal(spec.z, 3.5);
    assert.equal(interactor.toggleLightLockAt(100, 50), true);
    assert.equal(interactor.getCurrentLightSpec(shot).locked, false);
  } finally {
    globalThis.requestAnimationFrame = origRaf;
    interactor.unbind();
  }
});

test("emit mode, light_type, indoor/outdoor env_light, and anchor_z round-trip cleanly", async () => {
  const {is3dEmitterLayer} = await import("../h3_ui/soundstage/page/effects_webgpu.js");
  const {layersToSets, setsToLayers} = await import("../h3_ui/soundstage/page/effects_pass.js");
  const {WGSL} = await import("../h3_ui/soundstage/page/effects_shaders.js");

  // Explicit emit mode works on ANY segmented region (e.g. role: "object"), not just light_source.
  const objectRegions = [{id: "r1", label: "armillary sphere", role: "object"}];
  assert.equal(is3dEmitterLayer({preset: "light_3d", mode: "emit", region_id: "r1"}, objectRegions, true), true);
  assert.equal(is3dEmitterLayer({preset: "env_light", mode: "emit", region_id: "r1"}, objectRegions, true), true);
  assert.equal(is3dEmitterLayer({preset: "light_3d", mode: "inside", region_id: "r1"}, objectRegions, true), false);
  assert.equal(is3dEmitterLayer({preset: "fog", mode: "emit", region_id: "r1"}, objectRegions, true), false);

  // Round-trip emit, light_type, and anchor_z through effects_pass sets.
  const catalog = {
    light_3d: {kind: "lighting"},
    env_light: {kind: "lighting"},
  };
  const input = [
    {preset: "light_3d", mode: "emit", region_id: "r1", intensity: 0.6, anchor: [0.5, 0.35], anchor_z: 4.2, light_type: "area", color: "cyan"},
    {preset: "env_light", mode: "full_frame", intensity: 0.5, light_type: "indoor", color: "warm"},
  ];
  const sets = layersToSets(input, catalog);
  assert.equal(sets.length, 2);
  assert.equal(sets[0].mode, "emit");
  assert.equal(sets[0].light_type, "area");
  assert.equal(sets[0].anchor_z, 4.2);
  assert.equal(sets[1].light_type, "indoor");
  const out = setsToLayers(sets, catalog);
  assert.deepEqual(out, input);

  // Shader exposes light type dispatch, indoor env mode, and true emitter depth placement.
  assert.ok(WGSL.includes("styleLightType"));
  assert.ok(WGSL.includes("isIndoorEnv"));
  assert.ok(WGSL.includes("emitLightZ"));
});

test("light_track and light_regions evaluate smooth 3D trajectories and round-trip through effects_pass", async () => {
  const {evaluateLightTrack} = await import("../h3_ui/soundstage/page/effects_webgpu.js");
  const {layersToSets, setsToLayers} = await import("../h3_ui/soundstage/page/effects_pass.js");

  // 3-point 3D track: starts at p0, passes near p1 at midpoint, ends at p2, with diopter-linear Z.
  const pts = [[0.15, 0.30, 2.0], [0.50, 0.50, 4.0], [0.85, 0.30, 8.0]];
  const start = evaluateLightTrack(pts, 0.0, 0);
  const mid = evaluateLightTrack(pts, 0.5, 1.5);
  const end = evaluateLightTrack(pts, 1.0, 3.0);
  assert.equal(start.u, 0.15);
  assert.equal(start.z, 2.0);
  assert.ok(Math.abs(mid.u - 0.5) < 0.02 && Math.abs(mid.v - 0.5) < 0.02, `unexpected midpoint: ${JSON.stringify(mid)}`);
  assert.ok(mid.z > 2.0 && mid.z < 8.0, `expected intermediate depth at midpoint, got ${mid.z}`);
  assert.equal(end.u, 0.85);
  assert.equal(end.z, 8.0);

  // 2D-only track leaves z=0 so the shader samples live metric depth at (u, v) like manual 3D light.
  const flatMid = evaluateLightTrack([[0.2, 0.4], [0.8, 0.4]], 0.5, 1.0);
  assert.equal(flatMid.z, 0);
  assert.ok(Math.abs(flatMid.u - 0.5) < 0.02);

  // Looping preview mode (shotProgress < 0) smoothly oscillates with seconds.
  const loop0 = evaluateLightTrack([[0.2, 0.4], [0.8, 0.4]], -1, 0);
  const loop1 = evaluateLightTrack([[0.2, 0.4], [0.8, 0.4]], -1, Math.PI / 0.65);
  assert.ok(loop0.u < 0.25 && loop1.u > 0.75);

  // Round-trip light_track and light_regions through layersToSets / setsToLayers.
  const catalog = {light_3d: {kind: "lighting"}};
  const layers = [
    {preset: "light_3d", mode: "full_frame", intensity: 0.55, light_type: "spot", light_track: [[0.1, 0.3], [0.5, 0.45], [0.9, 0.3]]},
    {preset: "light_3d", mode: "full_frame", intensity: 0.6, light_type: "point", light_regions: ["r1", "r2", "r1"]},
  ];
  const sets = layersToSets(layers, catalog);
  assert.equal(sets.length, 2);
  assert.deepEqual(setsToLayers(sets, catalog), layers);
});

test("effects_presets decouples Canvas 2D and memoizes light styles, region chains, and track splines", async () => {
  const {readFileSync} = await import("node:fs");
  const canvas2dSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_canvas2d.js", import.meta.url), "utf8");
  assert.ok(canvas2dSrc.includes('./effects_presets.js'));
  assert.ok(!canvas2dSrc.includes('./effects_webgpu.js'));

  const {
    evaluateLightTrack,
    parseLightColor,
    resolveLayerLightStyle,
    resolveRegionChainPoints,
  } = await import("../h3_ui/soundstage/page/effects_presets.js");

  // Hex colors cache and return identical RGB array
  const c1 = parseLightColor("#336699");
  const c2 = parseLightColor("#336699");
  assert.equal(c1, c2);
  assert.deepEqual(c1, [0x33 / 255, 0x66 / 255, 0x99 / 255]);

  // Light style memoizes on stable layer and updates if layer mutates
  const layer = {preset: "light_3d", light_level: "dramatic", light_motion: "orbit", light_type: "spot"};
  const s1 = resolveLayerLightStyle(layer);
  const s2 = resolveLayerLightStyle(layer);
  assert.equal(s1, s2);
  layer.light_level = "subtle";
  const s3 = resolveLayerLightStyle(layer);
  assert.notEqual(s3, s1);
  assert.equal(s3.levelId, 1);

  // Region chain memoizes for stable (regionIds, shotRegions)
  const regionIds = ["a", "b"];
  const shotRegions = [
    {id: "a", box: [0.1, 0.2, 0.3, 0.4], depth_m: 2.0},
    {id: "b", box: [0.6, 0.4, 0.8, 0.6], depth_m: 6.0},
  ];
  const chain1 = resolveRegionChainPoints(regionIds, shotRegions);
  const chain2 = resolveRegionChainPoints(regionIds, shotRegions);
  assert.equal(chain1, chain2);

  // Track spline memoizes arc-length LUT and reacts to in-place waypoint edits
  const pts = [[0.1, 0.2, 2.0], [0.9, 0.8, 6.0]];
  const pA = evaluateLightTrack(pts, 0.5, 1.0);
  const pB = evaluateLightTrack(pts, 0.5, 1.0);
  assert.deepEqual(pA, pB);
  pts[1][0] = 0.5;
  const pC = evaluateLightTrack(pts, 0.5, 1.0);
  assert.ok(pC.u < pA.u, "mutated waypoint should invalidate spline cache");

  // Zero-alpha Canvas 2D lightning skips composite save/fillRect/restore
  const ops = [];
  const ctx = {
    clearRect() {},
    save() { ops.push("save"); },
    restore() { ops.push("restore"); },
    fillRect() { ops.push("fillRect"); },
  };
  paintEffects({clientWidth: 320, clientHeight: 180, getContext: () => ctx}, ["lightning"], 0.6);
  assert.equal(ctx.fillStyle, "rgba(225,237,255,0)");
  assert.deepEqual(ops, []);
});

test("WebGPU engine defers layered pipelines, caches multi-layer base/lens passes, and reuses paused temporal frames", async (t) => {
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const prevBufUsage = Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage");
  const prevTexUsage = Object.getOwnPropertyDescriptor(globalThis, "GPUTextureUsage");
  const prevStage = Object.getOwnPropertyDescriptor(globalThis, "GPUShaderStage");
  const prevDpr = Object.getOwnPropertyDescriptor(globalThis, "devicePixelRatio");

  globalThis.GPUBufferUsage = {UNIFORM: 1, COPY_DST: 2};
  globalThis.GPUTextureUsage = {TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4, COPY_SRC: 8};
  globalThis.GPUShaderStage = {FRAGMENT: 2};
  Object.defineProperty(globalThis, "devicePixelRatio", {value: 1, configurable: true});

  let pendingResolvers = [];
  const fragments = [];
  let pipelinesStartedBeforeResolve = 0;
  let pipelinesResolved = 0;
  const executedFrames = [];
  let writeBufferCount = 0;

  const mockDevice = {
    limits: {maxTextureDimension2D: 8192},
    lost: new Promise(() => {}),
    createShaderModule: ({code}) => ({code}),
    createBindGroupLayout: (desc) => ({desc}),
    createPipelineLayout: (desc) => ({desc}),
    createSampler: (desc) => ({desc}),
    createBuffer: (desc) => ({desc, destroy() {}}),
    createBindGroup: (desc) => ({desc}),
    createTexture: (desc) => ({
      desc,
      createView: () => ({texDesc: desc}),
      destroy() {},
    }),
    createRenderPipelineAsync: (desc) => {
      fragments.push(desc.fragment);
      if (pipelinesResolved === 0) pipelinesStartedBeforeResolve++;
      return new Promise((resolve) => {
        pendingResolvers.push(() => {
          pipelinesResolved++;
          resolve({entryPoint: desc.fragment.entryPoint, formats: desc.fragment.targets.map((x) => x.format)});
        });
      });
    },
    createCommandEncoder: () => {
      const passes = [];
      return {
        beginRenderPass: (desc) => {
          const rec = {entryPoint: null, attachments: desc.colorAttachments.length};
          passes.push(rec);
          return {
            setPipeline(p) { rec.entryPoint = p.entryPoint; },
            setBindGroup() {},
            draw() {},
            end() {},
          };
        },
        finish: () => ({passes}),
      };
    },
    queue: {
      writeBuffer: () => { writeBufferCount++; },
      writeTexture: () => {},
      copyExternalImageToTexture: () => {},
      submit: (cmds) => {
        for (const cmd of cmds) executedFrames.push(cmd.passes.map((p) => p.entryPoint));
      },
    },
  };

  Object.defineProperty(globalThis, "navigator", {
    value: {
      gpu: {
        getPreferredCanvasFormat: () => "bgra8unorm",
        requestAdapter: async () => ({requestDevice: async () => mockDevice}),
      },
    },
    configurable: true,
  });

  t.after(() => {
    prevNav ? Object.defineProperty(globalThis, "navigator", prevNav) : delete globalThis.navigator;
    prevBufUsage ? Object.defineProperty(globalThis, "GPUBufferUsage", prevBufUsage) : delete globalThis.GPUBufferUsage;
    prevTexUsage ? Object.defineProperty(globalThis, "GPUTextureUsage", prevTexUsage) : delete globalThis.GPUTextureUsage;
    prevStage ? Object.defineProperty(globalThis, "GPUShaderStage", prevStage) : delete globalThis.GPUShaderStage;
    prevDpr ? Object.defineProperty(globalThis, "devicePixelRatio", prevDpr) : delete globalThis.devicePixelRatio;
  });

  const webgpu = await import(`../h3_ui/soundstage/page/effects_webgpu.js?mock=${Date.now()}`);
  const probe = webgpu.probeWebGPU();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pipelinesStartedBeforeResolve, 1);
  assert.equal(fragments[0].constants.OVERLAY_ONLY, 1);
  for (const resolve of pendingResolvers) resolve();
  pendingResolvers = [];
  assert.equal(await probe, true);
  const layersReady = webgpu.probeWebGPU(null, {layers: true});
  const concurrent = webgpu.probeWebGPU(null, {layers: true});
  assert.deepEqual(fragments.filter(f => f.entryPoint === "fsRefineDepth").map(f => f.constants.DEPTH_AXIS), [0, 1]);
  assert.deepEqual(fragments.filter(f => f.entryPoint === "fsMask").map(f => f.targets[0].format), ["r8unorm"]);
  assert.equal(new Set(fragments.map(f => f.entryPoint + JSON.stringify(f.constants))).size, fragments.length);
  for (const resolve of pendingResolvers) resolve();
  assert.ok(await layersReady && await concurrent);

  const gpuCtx = {
    configure() {},
    getCurrentTexture: () => ({createView: () => ({swap: true})}),
  };
  let gpuCanvas = null;
  const parent = {
    querySelector: (sel) => (sel === ".still-effects-gpu" ? gpuCanvas : null),
  };
  const ownerDocument = {
    createElement: () => ({
      className: "",
      style: {},
      width: 0,
      height: 0,
      parentElement: parent,
      setAttribute() {},
      getContext: (kind) => (kind === "webgpu" ? gpuCtx : null),
    }),
  };
  const hostCanvas = {
    parentElement: parent,
    ownerDocument,
    style: {visibility: "visible"},
    after(el) { gpuCanvas = el; },
  };
  const still = {complete: true, naturalWidth: 640, naturalHeight: 360, currentSrc: "/still/a.jpg", src: "/still/a.jpg"};
  const depth = {complete: true, naturalWidth: 320, naturalHeight: 180, currentSrc: "/depth/a.png", src: "/depth/a.png"};
  const depthMeta = {inv_min: 0.01, inv_max: 0.8, subject_z: 2.5, focus_z: 2.5, depth_strength: 1, parallax_scale: 1};

  // Two uncoalesced layers (differing intensities) with optical DoF lensPass enabled.
  const twoLayers = [
    {preset: "rain", mode: "full_frame", intensity: 0.8},
    {preset: "vignette", mode: "full_frame", intensity: 0.5},
  ];
  const baseScene = {stillBack: still, depthImage: depth, depthMeta, cam: {tx: 0, ty: 0, scale: 1, angle: 0, blur: 0, shake: 0}};

  // Frame 1: runs prep + fsBase + fsLens + 2x fsLayer + fsPostPresent
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, twoLayers, 0.5, 640, 360, baseScene), true);
  assert.ok(executedFrames[0].includes("fsBase"));
  assert.ok(executedFrames[0].includes("fsLens"));
  assert.equal(executedFrames[0].filter((p) => p === "fsRefineDepth").length, 2);
  assert.equal(executedFrames[0].filter((p) => p === "fsLayer").length, 2);

  // Frame 2 (same camera/focus, new time): skips BOTH fsBase and fsLens on multi-layer shot!
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, twoLayers, 0.533, 640, 360, baseScene), true);
  assert.ok(!executedFrames[1].includes("fsBase"), `expected multi-layer base cache hit, got ${JSON.stringify(executedFrames[1])}`);
  assert.ok(!executedFrames[1].includes("fsLens"), `expected multi-layer lens cache hit, got ${JSON.stringify(executedFrames[1])}`);
  assert.equal(executedFrames[1].filter((p) => p === "fsLayer").length, 2);

  // Frame 3 (camera moved): invalidates cached base and re-runs fsBase + fsLens.
  const movedScene = {...baseScene, cam: {tx: 1.5, ty: 0, scale: 1, angle: 0, blur: 0, shake: 0}};
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, twoLayers, 0.566, 640, 360, movedScene), true);
  assert.ok(executedFrames[2].includes("fsBase"));
  assert.ok(executedFrames[2].includes("fsLens"));

  // Temporal-eligible fog shot: paused repaint (dt === 0) skips fsVolume and fsLayer completely.
  const fogLayers = [{preset: "fog", mode: "full_frame", intensity: 0.9}];
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.0, 640, 360, {...baseScene, progress: 0.25}), true);
  assert.ok(executedFrames[3].includes("fsVolume"));
  assert.ok(executedFrames[3].includes("fsVolumeResolve"));

  const writesBeforePaused = writeBufferCount;
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.0, 640, 360, {...baseScene, progress: 0.25}), true);
  assert.deepEqual(executedFrames[4], ["fsPostPresent"], `expected paused temporal reuse, got ${JSON.stringify(executedFrames[4])}`);
  assert.equal(writeBufferCount, writesBeforePaused, "paused temporal reuse should skip uniform upload");

  // Advancing frame (dt = 0.033) blends with fsTemporal.
  assert.equal(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.033, 640, 360, {...baseScene, progress: 0.26}), true);
  assert.ok(executedFrames[5].includes("fsVolume"));
  assert.ok(executedFrames[5].includes("fsVolumeResolve"));
  assert.ok(executedFrames[5].includes("fsTemporal"));
  const moved = {...baseScene, cam: {...baseScene.cam, tx: 0.25, scale: 1.005}};
  assert.ok(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.066, 640, 360, moved));
  assert.ok(executedFrames[6].includes("fsBase"));
  assert.ok(executedFrames[6].includes("fsTemporal"));
  assert.ok(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.099, 640, 360,
    {...moved, cam: {...moved.cam, tx: 10}}));
  assert.ok(!executedFrames[7].includes("fsTemporal"));

  // Changing only the focus plane must invalidate both the base and fog history,
  // while geometry preparation remains reusable.
  const refocused = {...moved, cam: {...moved.cam, tx: 10}, depthMeta: {...depthMeta, focus_z: 6}};
  assert.ok(webgpu.renderWebGPULayers(hostCanvas, fogLayers, 1.132, 640, 360, refocused));
  const passes = executedFrames.at(-1);
  assert.deepEqual(passes.filter(p => ["fsRefineDepth", "fsBase", "fsLens", "fsTemporal"].includes(p)),
    ["fsBase", "fsLens"]);

  for (const scene of [
    {...refocused, layerDiagnostic: 2},
    {...refocused, depthMeta: {...depthMeta, focus_z: 0}},
    {...refocused, depthImage: null},
  ]) {
    assert.ok(webgpu.renderWebGPULayers(hostCanvas, [], 1.2, 640, 360, scene));
    assert.ok(executedFrames.at(-1).includes("fsBase"));
    assert.ok(!executedFrames.at(-1).includes("fsLens"));
  }
});

test("export_gpu createStillPass caches CSS transform matrices and skips redundant uniform uploads", async (t) => {
  const prevDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const prevComputed = Object.getOwnPropertyDescriptor(globalThis, "getComputedStyle");
  const prevMatrix = Object.getOwnPropertyDescriptor(globalThis, "DOMMatrix");
  const prevBufUsage = Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage");
  const prevTexUsage = Object.getOwnPropertyDescriptor(globalThis, "GPUTextureUsage");

  globalThis.GPUBufferUsage = {UNIFORM: 1, COPY_DST: 2};
  globalThis.GPUTextureUsage = {TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4, COPY_SRC: 8};

  let computedStyleCalls = 0;
  let uniformWrites = 0;
  Object.defineProperty(globalThis, "getComputedStyle", {
    value: () => {
      computedStyleCalls++;
      return {transform: "matrix(1.04, 0, 0, 1.04, 0, 0)"};
    },
    configurable: true,
  });
  Object.defineProperty(globalThis, "DOMMatrix", {
    value: class FakeMatrix {
      constructor() { this.a = 1; this.b = 0; this.c = 0; this.d = 1; this.e = 0; this.f = 0; }
      inverse() { return this; }
      translateSelf(dx, dy = 0) {
        this.e += this.a * dx + this.c * dy;
        this.f += this.b * dx + this.d * dy;
        return this;
      }
      scaleSelf(sx, sy = sx) {
        this.a *= sx; this.b *= sx; this.c *= sy; this.d *= sy;
        return this;
      }
      rotateSelf(deg) {
        const r = deg * Math.PI / 180, cos = Math.cos(r), sin = Math.sin(r);
        const {a, b, c, d} = this;
        this.a = a * cos + c * sin; this.b = b * cos + d * sin;
        this.c = -a * sin + c * cos; this.d = -b * sin + d * cos;
        return this;
      }
    },
    configurable: true,
  });
  Object.defineProperty(globalThis, "document", {
    value: {
      createElement: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          configure() {},
          unconfigure() {},
          getCurrentTexture: () => ({createView: () => ({})}),
        }),
      }),
    },
    configurable: true,
  });

  t.after(() => {
    prevDoc ? Object.defineProperty(globalThis, "document", prevDoc) : delete globalThis.document;
    prevComputed ? Object.defineProperty(globalThis, "getComputedStyle", prevComputed) : delete globalThis.getComputedStyle;
    prevMatrix ? Object.defineProperty(globalThis, "DOMMatrix", prevMatrix) : delete globalThis.DOMMatrix;
    prevBufUsage ? Object.defineProperty(globalThis, "GPUBufferUsage", prevBufUsage) : delete globalThis.GPUBufferUsage;
    prevTexUsage ? Object.defineProperty(globalThis, "GPUTextureUsage", prevTexUsage) : delete globalThis.GPUTextureUsage;
  });

  const device = {
    createShaderModule: () => ({}),
    createRenderPipelineAsync: async () => ({getBindGroupLayout: () => ({})}),
    createSampler: () => ({}),
    createBuffer: () => ({destroy() {}}),
    createTexture: () => ({createView: () => ({}), destroy() {}}),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({setPipeline() {}, setBindGroup() {}, draw() {}, end() {}}),
      finish: () => ({}),
    }),
    queue: {
      copyExternalImageToTexture() {},
      writeBuffer() { uniformWrites++; },
      submit() {},
    },
  };

  const {createStillPass} = await import("../h3_ui/soundstage/page/export_gpu.js");
  const pass = await createStillPass({device, format: "bgra8unorm"}, 1280, 720);
  const back = {naturalWidth: 1280, naturalHeight: 720, src: "a.jpg", style: {transform: "scale(1.04)", opacity: "1"}};
  const front = {naturalWidth: 1280, naturalHeight: 720, src: "b.jpg", style: {transform: "none", opacity: "0.5"}};

  // Standard camera transforms are parsed directly via parseStillTransform without getComputedStyle.
  pass.draw({back, front}, false);
  assert.equal(computedStyleCalls, 0);
  assert.equal(uniformWrites, 1);

  // Identical transform & opacity on next frame skips both getComputedStyle and writeBuffer!
  pass.draw({back, front}, false);
  assert.equal(computedStyleCalls, 0);
  assert.equal(uniformWrites, 1);

  // Changing transform recomputes matrix and updates uniform buffer without getComputedStyle.
  back.style.transform = "scale(1.06)";
  pass.draw({back, front}, false);
  assert.equal(computedStyleCalls, 0);
  assert.equal(uniformWrites, 2);

  // Non-camera CSS transforms fall back to getComputedStyle once and remain cached across frames.
  back.style.transform = "skewX(4deg)";
  pass.draw({back, front}, false);
  assert.equal(computedStyleCalls, 1);
  assert.equal(uniformWrites, 3);
  pass.draw({back, front}, false);
  assert.equal(computedStyleCalls, 1);
  assert.equal(uniformWrites, 3);
  pass.close();
});

test("render target pool trims least recently used textures after submission", async () => {
  const {RenderTargetPool} = await import("../h3_ui/soundstage/page/effects_webgpu.js");
  const destroyed = [];
  const pool = new RenderTargetPool(64, (width, height, format) => {
    const target = {width, height, format, texture: {destroy: () => destroyed.push(target)}};
    return target;
  });
  const get = name => pool.acquire(name, 2, 2, "rgba16float");
  const a = get("a"), b = get("b");
  assert.equal(a, get("a"));
  get("c");
  assert.equal(pool.bytes, 96);
  assert.equal(destroyed.length, 0);
  pool.trim();
  assert.deepEqual(destroyed, [b]);
  assert.equal(pool.bytes, 64);
  pool.acquire("a", 1, 1, "rgba8unorm");
  assert.deepEqual(destroyed, [b, a]);
  pool.trim(0);
  assert.equal(pool.bytes, 0);
});

test("quick picker handoff preserves masked lights and carries unsaved choices", async () => {
  const {mergeQuickSelection} = await import("../h3_ui/soundstage/page/effects_pass.js");
  const light = {preset: "warm_glow", mode: "inside", region_id: "lamp", anchor_z: 2};
  const layers = [light, {preset: "rain", mode: "full_frame"}];
  const changes = {initial: ["rain"], selected: ["fog"]};
  assert.deepEqual(mergeQuickSelection(layers, changes, {fog: {kind: "atmosphere"}}),
    [light, {preset: "fog", mode: "full_frame"}]);
  assert.equal(layers[1].preset, "rain");
});

test("PR 8 & PR 9: WGSL layer specialization overrides, Karis optical bokeh, disocclusion tracking, and A/B split-wipe", async () => {
  const {readFileSync} = await import("node:fs");
  const {WGSL: shadersSrc} = await import("../h3_ui/soundstage/page/effects_shaders.js");
  const webgpuSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_webgpu.js", import.meta.url), "utf8");
  const passSrc = readFileSync(new URL("../h3_ui/soundstage/page/effects_pass.js", import.meta.url), "utf8");

  assert.match(shadersSrc, /override LAYER_ATMO_ACTIVE:\s*bool\s*=\s*true;/);
  assert.match(shadersSrc, /override LAYER_LIGHT_ACTIVE:\s*bool\s*=\s*true;/);
  assert.match(shadersSrc, /override LAYER_HAS_DEPTH:\s*bool\s*=\s*true;/);
  assert.match(shadersSrc, /let revealed = packed.w > 1.5/);
  assert.match(shadersSrc, /catEyeMask/);
  assert.match(webgpuSrc, /getSpecializedLayerPipeline/);
  assert.match(webgpuSrc, /totalAuxiliaryTextureBytes/);
  assert.match(passSrc, /pass-ab-raw/);
  assert.match(passSrc, /A\/B Wipe/);
});
