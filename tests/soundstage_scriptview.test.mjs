import test from "node:test";
import assert from "node:assert/strict";
import {createScriptView, matchReadySound, buildLineTakeMap} from "../h3_ui/soundstage/page/scriptview.js";

function makeNode(tag, attrs = {}, ...children) {
  const classes = new Set(String(attrs.class || "").split(/\s+/).filter(Boolean));
  const dataset = {};
  const attrMap = {};
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("data-")) {
      const camel = key.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      dataset[camel] = String(value);
    }
    attrMap[key] = value;
  }
  const node = {
    tag,
    attrs: attrMap,
    dataset,
    style: {},
    hidden: false,
    offsetHeight: 0,
    children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
    classList: {
      contains: (name) => classes.has(name),
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      toggle: (name, force) => {
        if (force === undefined) {
          if (classes.has(name)) classes.delete(name);
          else classes.add(name);
        } else if (force) classes.add(name);
        else classes.delete(name);
      },
    },
    get className() { return [...classes].join(" "); },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k]; },
    closest() { return null; },
    replaceChildren(...next) { this.children = next.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false); },
    append(...next) { this.children.push(...next.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false)); },
    querySelectorAll(selector) {
      const out = [];
      const walk = (el) => {
        if (!el || typeof el !== "object") return;
        for (const child of el.children || []) {
          if (child && typeof child === "object") {
            if (matchesSelector(child, selector)) out.push(child);
            walk(child);
          }
        }
      };
      walk(this);
      return out;
    },
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
  };
  return node;
}

function matchesSelector(el, selector) {
  if (selector === ".vplay") return el.classList.contains("vplay");
  if (selector === ".vcues") return el.classList.contains("vcues");
  if (selector === ".picked") return el.classList.contains("picked");
  if (selector === "[data-line]") return el.dataset.line !== undefined;
  const lineMatch = /^\[data-line="(\d+)"\]:not\(\.vedit\)$/.exec(selector);
  if (lineMatch) return el.dataset.line === lineMatch[1] && !el.classList.contains("vedit");
  return false;
}

function walkNodes(root) {
  if (!root || typeof root !== "object") return [];
  return [root, ...(root.children || []).flatMap(walkNodes)];
}

test("matchReadySound matches ready clips by name, slug, and description only when ready", () => {
  const sounds = [
    {slot: 0, name: "radio_static", save_name: "radio_static", description: "Harsh radio burst", ready: true, clip: "/clip/radio"},
    {slot: 1, name: "Heavy Rain", save_name: "Heavy Rain", description: "Steady rain on tin roof", ready: true, clip: "/clip/rain"},
    {slot: 2, name: "thunder", save_name: "thunder", description: "Distant rumble", ready: false, clip: null},
  ];
  assert.equal(matchReadySound({name: "RADIO_STATIC", desc: ""}, sounds), "/clip/radio");
  assert.equal(matchReadySound({name: "heavy_rain", desc: ""}, sounds), "/clip/rain");
  assert.equal(matchReadySound({name: "unknown", desc: "Steady rain on tin roof"}, sounds), "/clip/rain");
  assert.equal(matchReadySound({name: "thunder", desc: "Distant rumble"}, sounds), null);
});

test("buildLineTakeMap maps lines using actual estimate or fallback speech matching", () => {
  const root = {
    type: "group", kind: "sequential", children: [
      {type: "line", n: 2, speaker: "Elena", text: "Look at the voltmeter."},
      {type: "line", n: 4, speaker: "Marcus", text: "We shut it down."},
      {type: "line", n: 6, speaker: "Elena", text: "Unspoken new line."},
    ],
  };
  const takeA = {key: "t1", speaker: "Elena", text: "Look at the voltmeter.", start: 0, end: 2};
  const takeB = {key: "t2", speaker: "Marcus", text: "We shut it down.", start: 2, end: 4};
  const result = {
    lines: [
      {speaker: "Elena", text: "Look at the voltmeter.", start: 0, end: 2},
      {speaker: "Marcus", text: "We shut it down.", start: 2, end: 4},
    ],
    takes: [takeA, takeB],
  };
  // With actual estimate
  const estimate = {
    actual: true,
    lines: [
      {line: 2, speaker: "Elena", text: "Look at the voltmeter.", start: 0, end: 2},
      {line: 4, speaker: "Marcus", text: "We shut it down.", start: 2, end: 4},
    ],
  };
  const actualMap = buildLineTakeMap(root, result, estimate);
  assert.equal(actualMap.get(2), takeA);
  assert.equal(actualMap.get(4), takeB);
  assert.equal(actualMap.get(6), undefined);

  // Fallback without estimate
  const fallbackMap = buildLineTakeMap(root, result, null);
  assert.equal(fallbackMap.get(2), takeA);
  assert.equal(fallbackMap.get(4), takeB);
  assert.equal(fallbackMap.get(6), undefined);
});

test("renderVisual places play buttons below edit only for ready lines, cues, and scene beds and toggles playback", () => {
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  try {
    const scriptText = [
      `<parallel room="station">`,
      `<sound name="rain_bed" loop="true">Steady rain</sound>`,
      `<sound name="missing_bed" loop="true">Wind howl</sound>`,
      `Elena: Look at the voltmeter.`,
      `Elena: Not spoken yet.`,
      `<parallel>`,
      `Marcus: We shut the generators down.`,
      `<sequential><#1.4#>Elena: Wait.</sequential>`,
      `</parallel>`,
      `<sound name="radio_static" duration="3">Harsh VHF burst</sound>`,
      `<sound name="door_creak" duration="2">Rusty hinge</sound>`,
      `</parallel>`,
    ].join("\n");

    const visualBox = makeNode("div", {id: "visual-view"});
    const elements = new Map([
      ["visual-view", visualBox],
      ["script-text", {value: scriptText}],
      ["outline-scenes", makeNode("div", {id: "outline-scenes"})],
    ]);
    const $ = (id) => elements.get(id) || null;
    const h = makeNode;
    const svg = (path, size = 16, fill = false) => makeNode("svg", {"data-path": path, width: size, fill: fill ? "currentColor" : "none"});

    const previewAudio = {
      paused: true,
      ended: false,
      currentTime: 0,
      src: "",
      dataset: {},
      listeners: new Map(),
      addEventListener(type, fn) { this.listeners.set(type, fn); },
      removeAttribute(attr) { if (attr === "src") this.src = ""; },
      play() { this.paused = false; return Promise.resolve(); },
      pause() { this.paused = true; },
    };

    const state = {
      boot: {advanced: "Advanced"},
      project: {
        name: "Demo",
        script: {script_mode: "Advanced", text: scriptText},
        sounds: [
          {slot: 0, name: "rain_bed", save_name: "rain_bed", ready: true, clip: "/soundstage/api/clip?slot=0"},
          {slot: 1, name: "missing_bed", save_name: "missing_bed", ready: false, clip: null},
          {slot: 2, name: "radio_static", save_name: "radio_static", ready: true, clip: "/soundstage/api/clip?slot=2"},
          {slot: 3, name: "door_creak", save_name: "door_creak", ready: false, clip: null},
        ],
        result: {
          lines: [
            {speaker: "Elena", text: "Look at the voltmeter.", start: 0, end: 2},
            {speaker: "Marcus", text: "We shut the generators down.", start: 2, end: 5},
          ],
          takes: [
            {key: "take-elena", speaker: "Elena", text: "Look at the voltmeter.", start: 0, end: 2},
            {key: "take-marcus", speaker: "Marcus", text: "We shut the generators down.", start: 2, end: 5},
          ],
        },
      },
      estimate: null,
    };

    const view = createScriptView({
      state,
      $,
      h,
      svg,
      toneColor: (tone) => `var(--tone-${tone})`,
      scriptSpeakers: () => [{name: "Elena", tone: "0"}, {name: "Marcus", tone: "1"}],
      paintEditor: () => {},
      NAME: /^(\s*)([^\s:：<>[\]{}|][^:：<>[\]{}|\n]{0,39}?)(\s*[:：])/,
      clock: () => "0:00",
      rows: () => ({placed: [], count: 1}),
      previewAudio,
      takeUrl: (take) => `/soundstage/api/take?key=${take.key}`,
    });

    view.renderVisual();

    const all = walkNodes(visualBox);
    const playButtons = all.filter((n) => n.classList?.contains("vplay"));
    assert.deepEqual(
      playButtons.map((b) => b.dataset.playUrl),
      [
        "/soundstage/api/clip?slot=0",
        "/soundstage/api/take?key=take-elena",
        "/soundstage/api/take?key=take-marcus",
        "/soundstage/api/clip?slot=2",
      ],
    );

    // Every play button sits immediately after its edit button in its actions container.
    for (const container of all.filter((n) => n.classList?.contains("vactions") || n.classList?.contains("vactions-sound"))) {
      assert.equal(container.children[0].classList.contains("vedit"), true);
      if (container.children.length > 1) {
        assert.equal(container.children[1].classList.contains("vplay"), true);
      }
    }

    // Ready sound wrappers get has-play; unready ones do not.
    const bedWraps = all.filter((n) => n.classList?.contains("vbed-wrap"));
    assert.equal(bedWraps[0].classList.contains("has-play"), true);
    assert.equal(bedWraps[1].classList.contains("has-play"), false);

    // Toggle play/pause and switch tracks.
    const firstPlay = playButtons[0];
    const secondPlay = playButtons[1];
    view.togglePlay(firstPlay);
    assert.equal(previewAudio.paused, false);
    assert.equal(previewAudio.src, "/soundstage/api/clip?slot=0");
    assert.equal(firstPlay.classList.contains("playing"), true);
    assert.equal(firstPlay.getAttribute("aria-pressed"), "true");

    // Clicking the same button pauses it.
    view.togglePlay(firstPlay);
    assert.equal(previewAudio.paused, true);
    assert.equal(firstPlay.classList.contains("playing"), false);
    assert.equal(firstPlay.getAttribute("aria-pressed"), "false");

    // Clicking another button switches source and marks only the new button playing.
    view.togglePlay(secondPlay);
    assert.equal(previewAudio.paused, false);
    assert.equal(previewAudio.src, "/soundstage/api/take?key=take-elena");
    assert.equal(firstPlay.classList.contains("playing"), false);
    assert.equal(secondPlay.classList.contains("playing"), true);

    // stopPreview({clear: true}) pauses and resets playing state.
    view.stopPreview({clear: true});
    assert.equal(previewAudio.paused, true);
    assert.equal(previewAudio.src, "");
    assert.equal(secondPlay.classList.contains("playing"), false);
  } finally {
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
  }
});
