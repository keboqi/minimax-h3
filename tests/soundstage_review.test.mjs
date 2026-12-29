import test from "node:test";
import assert from "node:assert/strict";
import {createMix, lineTakes} from "../h3_ui/soundstage/page/mix.js";
import {createApi, interruptedRun} from "../h3_ui/soundstage/page/transport.js";
import {createProjects} from "../h3_ui/soundstage/page/project.js";
import {createLibrary} from "../h3_ui/soundstage/page/library.js";
import {bindFullscreen} from "../h3_ui/soundstage/page/fullscreen.js";

test("publishing reads split progress updates and detects failed or truncated responses", async (t) => {
  const api = createApi("/api", () => "project");
  const updates = [];
  const run = (...chunks) => {
    t.mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
        controller.close();
      },
    }), {headers: {"content-type": "application/x-ndjson"}}));
    return api("/publish", {onProgress: event => updates.push(event.stage)});
  };
  assert.deepEqual(await run('{"stage":"Up', 'loading"}\n{"stage":"Deploying"}\n{"url":"ok"}\n'), {url: "ok"});
  assert.deepEqual(updates, ["Uploading", "Deploying"]);
  await assert.rejects(run('{"error":"Access denied"}\n'), /Access denied/);
  await assert.rejects(run('{"stage":"Uploading"}\n'), /Lost the publishing connection/);
});

test("overlapping dialogue selects only its own speaker's take", () => {
  const a = {key: "a", speaker: "A", text: "Opening", start: 0, end: 5};
  const b = {key: "b", speaker: "B", text: "Reply", start: 1, end: 2};
  assert.deepEqual(lineTakes({lines: [{speaker: "B", text: "Reply", start: 1}], takes: [a, b]}), [b]);
  assert.deepEqual(lineTakes({lines: [{speaker: "C", text: "Reply", start: 1}], takes: [a, b]}), [null]);
});

test("repeated overlapping lines keep their owning take or explicit absence", () => {
  const line = {speaker: "A", text: "Again", start: 1};
  const takes = ["first", "second"].map(key => ({...line, key, end: 3}));
  const lines = [1, 1, null, 0].map(take => ({...line, take}));
  assert.deepEqual(lineTakes({lines, takes}), [takes[1], takes[1], null, takes[0]]);
});

test("interrupted runs are distinct from completion and failure", () => {
  assert.equal(interruptedRun({active: false, status: "Interrupted."}), true);
  assert.equal(interruptedRun({active: false, status: "Auto interrupted."}), true);
  assert.equal(interruptedRun({active: false, stop_requested: true}), true);
  assert.equal(interruptedRun({active: true, stop_requested: true}), false);
  assert.equal(interruptedRun({active: false, stop_requested: true, error: "failed"}), false);
  assert.equal(interruptedRun({active: false, status: "Done."}), false);
});

test("saving video settings redraws and synchronizes the player's shot lane", async () => {
  const calls = [], noop = () => {};
  const state = {project: {name: "A", script: {writer: {}}, video: {limit: 2}}};
  const projects = createProjects({state, scope: () => "A", named: (path) => path,
    api: async () => ({name: "A", script: {writer: {}}, video: {limit: 3}}),
    renderSaveState: noop, renderHeader: noop, renderSteps: noop, renderSettings: noop,
    renderScript: noop, queueEstimate: noop, renderVideo: () => calls.push("video"),
    renderActions: noop, renderPlayer: () => calls.push("player"), sync: () => calls.push("sync"),
    castAnswered: noop, toast: noop});
  projects.saves.queue("A", "video", {video_limit: 3});
  await projects.flushEdits();
  assert.equal(state.project.video.limit, 3);
  assert.deepEqual(calls, ["video", "player", "sync"]);
});

test("voice library drafts survive generation and polling rerenders", async () => {
  const h = (tag, attrs = {}, ...children) => ({tag, ...attrs, children: children.flat(Infinity).filter(Boolean)});
  const surfaces = new Map();
  const $ = (id) => {
    if (!surfaces.has(id)) surfaces.set(id, {open: true, children: [], replaceChildren(...nodes) { this.children = nodes; }});
    return surfaces.get(id);
  };
  const picked = {key: "mia", name: "Mia", group: "Global", description: "Old description", transcript: "Old words"};
  const data = {groups: ["Global"], speakers: [picked], sounds: []};
  const run = {id: "run", key: "mia", active: false, takes: [], status: "Done"};
  const noop = () => {};
  let api = async () => ({takes_run: run});
  const lib = createLibrary({state: {project: {name: "A", cast_settings: {speaker_group: "Global"}}}, $, h,
    API: "/api", api: (...args) => api(...args), castAnswered: noop, loadLibrary: noop,
    renderSlotEditor: noop, field: (label, input) => h("label", {}, label, input), toast: noop,
    poller: (callback) => () => callback(noop)});
  Object.assign(lib.libraryState, {data, picked: "mia"});
  lib.renderLibrary();
  const walk = (node) => typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : [];
  let fields = walk($("library-body")).filter((node) => node.tag === "textarea");
  fields[0].oninput({target: {value: "New description"}});
  fields[1].oninput({target: {value: "New words"}});
  await lib.tryVoices(picked, 1, "New description", "New words");
  await lib.pollTakes();
  fields = walk($("library-body")).filter((node) => node.tag === "textarea");
  assert.deepEqual(fields.map((node) => node.value), ["New description", "New words"]);

  // A concurrent save/rename acknowledges submitted fields but preserves newer typing.
  let release;
  const response = new Promise((resolve) => { release = resolve; });
  api = async (path) => path === "/library/speaker/update" ? response : data;
  const saving = lib.libraryCall("/library/speaker/update", {
    key: "mia", name: "Mia", description: "New description", transcript: "New words"});
  fields[0].oninput({target: {value: "Edited while saving"}});
  picked.key = "renamed-mia";
  picked.description = "New description";
  picked.transcript = "New words";
  release({key: picked.key});
  await saving;
  assert.equal(lib.libraryState.drafts.has("mia"), false);
  assert.deepEqual(lib.libraryState.drafts.get(picked.key), {description: "Edited while saving"});
});

test("renderLines includes start-end timestamps formatted like illustrate", () => {
  const prevDoc = globalThis.document;
  globalThis.document = {fullscreenEnabled: false, fullscreenElement: null};
  try {
    const h = (tag, attrs = {}, ...children) => ({tag, ...attrs, children: children.flat(Infinity).filter(Boolean)});
    const surfaces = new Map();
    const $ = (id) => {
      if (!surfaces.has(id)) surfaces.set(id, {
        children: [],
        addEventListener() {},
        replaceChildren(...nodes) { this.children = nodes; },
      });
      return surfaces.get(id);
    };
    const clock = (seconds) => {
      const whole = Math.floor(seconds);
      return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
    };
    const state = {
      boot: {gpu: false},
      filter: "all",
      picked: 0,
      project: {
        result: {
          lines: [
            {speaker: "narrator", text: "First line.", start: 0, end: 2.4},
            {speaker: "lin", text: "Second line.", start: 11.2, end: 18.9},
          ],
          takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/api", STATUS_LABELS: {new: "New"}, FILTERS: [["all", "All"]], ICONS: {},
      clock, lineTakes, speakerTone: () => "narrator", toneColor: () => "#fff",
      pick: () => {}, svg: () => null,
    });
    mix.renderLines();
    const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
    const times = walk($("lines")).filter((node) => node.class === "line-time num");
    assert.deepEqual(times.map((node) => node.children.join("")), ["0:00–0:02", "0:11–0:18"]);
  } finally {
    globalThis.document = prevDoc;
  }
});

test("clicking a timed word selects its line and seeks to the word timestamp", () => {
  const prevDoc = globalThis.document;
  globalThis.document = {fullscreenEnabled: false, fullscreenElement: null};
  try {
    const h = (tag, attrs = {}, ...children) => ({tag, ...attrs, children: children.flat(Infinity).filter(Boolean)});
    const surfaces = new Map();
    const $ = (id) => {
      if (!surfaces.has(id)) surfaces.set(id, {
        children: [], addEventListener() {}, replaceChildren(...nodes) { this.children = nodes; },
      });
      return surfaces.get(id);
    };
    const picked = [];
    const sought = [];
    const state = {
      boot: {gpu: false},
      filter: "all", picked: 0,
      project: {
        result: {
          lines: [
            {speaker: "Elena", text: "First.", start: 0, end: 1},
            {speaker: "Marcus", text: "Three nights.", start: 2, end: 4,
              words: {lead: "", items: [{text: "Three", start: 2.1, end: 2.5}, {text: " nights.", start: 2.6, end: 3.4}]}},
          ],
          takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/api", STATUS_LABELS: {new: "New"}, FILTERS: [["all", "All"]], ICONS: {},
      clock: (s) => `0:0${Math.floor(s)}`, lineTakes, speakerTone: () => "0", toneColor: () => "#fff",
      pick: (index, opts) => picked.push([index, opts]), seek: (t) => sought.push(t), svg: () => null,
    });
    mix.renderLines();
    const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
    const word = walk($("lines")).find((node) => node.class === "word" && node.children.join("") === "Three");
    word.onclick({stopPropagation() {}});
    assert.deepEqual(picked, [[1, {seek: false}]]);
    assert.deepEqual(sought, [2.1]);
  } finally {
    globalThis.document = prevDoc;
  }
});

test("voice library keeps stable audio src across polling and marks unsaved drafts", async () => {
  const h = (tag, attrs = {}, ...children) => ({tag, ...attrs, children: children.flat(Infinity).filter(Boolean)});
  const surfaces = new Map();
  const $ = (id) => {
    if (!surfaces.has(id)) surfaces.set(id, {open: true, children: [], replaceChildren(...nodes) { this.children = nodes; }});
    return surfaces.get(id);
  };
  const picked = {key: "elena", name: "Elena", group: "Global", description: "Calm", transcript: "Hello"};
  const data = {groups: ["Global"], speakers: [picked], sounds: []};
  const noop = () => {};
  const lib = createLibrary({
    state: {project: {name: "A", cast_settings: {speaker_group: "Global"}}}, $, h,
    API: "/api", api: async () => ({takes_run: {id: "r", key: "elena", active: false, takes: [], status: "Done"}}),
    castAnswered: noop, loadLibrary: noop, renderSlotEditor: noop,
    field: (label, input) => h("label", {}, label, input), toast: noop,
    poller: (cb) => () => cb(noop),
  });
  Object.assign(lib.libraryState, {data, picked: "elena"});
  lib.renderLibrary();
  const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
  const src1 = walk($("library-body")).find((n) => n.tag === "audio").src;
  const textareas = walk($("library-body")).filter((n) => n.tag === "textarea");
  textareas[0].oninput({target: {value: "Updated voice"}});
  lib.renderLibrary();
  const src2 = walk($("library-body")).find((n) => n.tag === "audio").src;
  const dirtyBadge = walk($("library-body")).find((n) => n.class === "library-dirty-badge");
  assert.equal(src1, src2);
  assert.ok(dirtyBadge);
});

test("renderPlayer places Fullscreen below video and renders Exact timeline clips in compact mode", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  globalThis.window = {matchMedia: () => ({matches: false})};
  const h = (tag, attrs = {}, ...children) => {
    const dataset = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("data-")) dataset[k.slice(5)] = String(v);
    }
    return {
      tag, ...attrs, dataset,
      children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
      addEventListener() {},
      append(...children) { this.children.push(...children); },
      setAttribute(k, v) { this[k] = v; },
      replaceChildren(...nodes) { this.children = nodes; },
      querySelectorAll() { return []; },
      cloneNode() { return {tag, ...attrs, dataset, children: []}; },
    };
  };
  const box = {
    children: [],
    parentElement: {hidden: false},
    classList: {toggle() {}},
    requestFullscreen() {},
    addEventListener() {},
    replaceChildren(...nodes) { this.children = nodes; },
  };
  const mixVideo = {hidden: false};
  globalThis.document = {
    fullscreenEnabled: true,
    fullscreenElement: null,
    body: {append() {}},
    createElement: (tag) => h(tag),
    querySelectorAll: () => [],
  };
  try {
    const $ = (id) => (id === "player" ? box : null);
    const state = {
      screen: "mix",
      boot: {video: {subtitle_sizes: [80, 120, 10]}},
      project: {
        name: "Beacon",
        title: "The Beacon",
        video: {subtitles: true, subtitle_size: 100, effects_enabled: true, orientation: "landscape", stills: {orientation: "landscape"}},
        result: {
          title: "The Beacon",
          version: "1",
          file: "mix.mp3",
          duration: 10,
          speakers: [{name: "Elena", tone: "0"}],
          lines: [
            {speaker: "Elena", text: "Line one.", start: 0, end: 4},
            {speaker: "Elena", text: "Line two.", start: 5, end: 9},
          ],
          sounds: [],
          takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: () => {}, rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {id: "video-file"}, "Save to Media"),
      visualSource: () => "stills", shotLanes: () => [], getPlayer: () => ({paused: true}), toast: () => {},
    });
    mix.renderPlayer();
    const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
    const head = box.children[0];
    const deck = box.children[1];
    assert.equal(walk(head).find((n) => n.id === "player-fullscreen"), undefined);
    const stageControls = walk(deck).find((n) => String(n.class || "").includes("stage-controls"));
    assert.ok(walk(stageControls).find((n) => n.id === "player-fullscreen"));
    assert.equal(walk(stageControls).find((n) => n.id === "stage-quality"), undefined);
    // Default subtitle controls select Cinematic + 50% Avatar + 30% Box and apply matching stage CSS vars.
    const videoStage = walk(deck).find((n) => n.id === "video-stage");
    assert.equal(videoStage.style["--gd-avatar-scale"], "0.5");
    assert.equal(videoStage.style["--gd-box-alpha"], "0.3");
    assert.equal(walk(stageControls).find((n) => n.id === "subtitle-style").value, "cinema");
    assert.equal(walk(stageControls).find((n) => n.id === "dialogue-tune-controls").hidden, false);
    assert.equal(walk(stageControls).find((n) => n.id === "dialogue-avatar-size").value, "50");
    assert.equal(walk(stageControls).find((n) => n.id === "dialogue-avatar-size-value").children.join(""), "50%");
    assert.equal(walk(stageControls).find((n) => n.id === "dialogue-box-opacity").value, "30");
    assert.equal(walk(stageControls).find((n) => n.id === "dialogue-box-opacity-value").children.join(""), "30%");
    const compact = walk(deck).find((n) => n.class === "compact-scrub-wrap");
    assert.ok(walk(compact).some((n) => n.tag === "strong" && n.children.join("") === "Exact timeline"));
    const compactLanes = walk(compact).find((n) => n.id === "compact-lanes");
    assert.equal(walk(compactLanes).filter((n) => n.class === "clip").length, 2);
    assert.ok(walk(compactLanes).find((n) => n.id === "compact-playhead"));
    // No Audio/Video toggle and no Timeline/Lines switch: Timeline is a dedicated 5th tab.
    assert.equal(walk(head).find((n) => n.tag === "button" && n.children.join("") === "Video"), undefined);
    assert.equal(walk(head).find((n) => n.tag === "button" && n.children.join("") === "Audio"), undefined);
    assert.equal(walk(head).find((n) => n.id === "player-view-switch"), undefined);
    const openTimeline = walk(head).find((n) => n.id === "player-open-timeline");
    assert.ok(openTimeline);
    assert.equal(openTimeline.children.join(""), "Open Stage");
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }
});

test("5-tab Timeline & Speech tracks: compact on mix, full on timeline, and bidirectional double-click jump-thru", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.window = {matchMedia: () => ({matches: false}), getSelection: () => ({removeAllRanges() {}})};
  globalThis.requestAnimationFrame = (fn) => fn();
  const makeClassList = () => {
    const set = new Set();
    return {
      add(c) { set.add(c); },
      remove(c) { set.delete(c); },
      toggle(c, force) { if (force === undefined) set.has(c) ? set.delete(c) : set.add(c); else if (force) set.add(c); else set.delete(c); },
      has(c) { return set.has(c); },
    };
  };
  const h = (tag, attrs = {}, ...children) => {
    const dataset = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("data-")) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        dataset[camel] = String(v);
      }
    }
    const node = {
      tag, ...attrs, dataset,
      classList: makeClassList(),
      children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
      addEventListener() {},
      setAttribute(k, v) { this[k] = String(v); },
      replaceChildren(...nodes) { this.children = nodes; },
      querySelectorAll(sel) {
        const all = walk(this);
        if (sel === "[data-track-group]") return all.filter((n) => n.dataset?.trackGroup);
        return [];
      },
      querySelector(sel) {
        const m = sel.match(/^\.clip\[data-line="(\d+)"\]$/);
        if (m) return walk(this).find((n) => String(n.class || "").includes("clip") && n.dataset?.line === m[1]) || null;
        if (sel === ".timeline") return walk(this).find((n) => n.class === "timeline") || null;
        return null;
      },
      focus() { this.focused = true; },
      scrollIntoView() { this.scrolled = true; },
      cloneNode() { return {tag, ...attrs, dataset, children: []}; },
    };
    return node;
  };
  const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
  const mixCols = {hidden: false};
  const screenMix = {classList: makeClassList(), querySelector: (sel) => sel === ".mix-columns" ? mixCols : null};
  const linesList = {children: [], replaceChildren(...nodes) { this.children = nodes; }};
  const box = {
    children: [],
    parentElement: {hidden: false},
    classList: makeClassList(),
    addEventListener() {},
    querySelector(sel) { return walk(this).find((n) => sel === ".timeline" && n.class === "timeline") || null; },
    replaceChildren(...nodes) { this.children = nodes; },
  };
  const mixVideo = {hidden: false};
  globalThis.document = {
    fullscreenEnabled: false,
    fullscreenElement: null,
    body: {append() {}},
    querySelectorAll: () => [],
  };
  try {
    const $ = (id) => {
      if (id === "player") return box;
      if (id === "screen-mix") return screenMix;
      if (id === "lines") return linesList;
      if (id === "lanes") return walk(box).find((n) => n.id === "lanes") || null;
      return null;
    };
    const openedLines = [];
    const openedSpeakers = [];
    const openedSounds = [];
    let openedMusic = 0;
    const shown = [];
    const picked = [];
    const state = {
      screen: "timeline",
      filter: "all",
      picked: 0,
      boot: {video: {subtitle_sizes: [80, 120, 10]}},
      project: {
        name: "Beacon",
        title: "The Beacon",
        result: {
          title: "The Beacon", version: "1", file: "mix.mp3", duration: 10,
          speakers: [{name: "Elena", tone: "0"}],
          lines: [
            {speaker: "Elena", text: "Line one.", start: 0, end: 4},
            {speaker: "Elena", text: "Line two.", start: 5, end: 9},
          ],
          sounds: [{name: "rain", loop: true, start: 0, end: 10}],
          music: {start: 0, end: 10},
          takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: (i, o) => { state.picked = i; picked.push([i, o]); },
      rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {}, "Save"),
      visualSource: () => null, shotLanes: () => [], getPlayer: () => ({paused: true}), toast: () => {},
      show: (screen) => { state.screen = screen; shown.push(screen); mix.renderPlayer(); },
      openLine: (index) => openedLines.push(index),
      openCastSpeaker: (name) => openedSpeakers.push(name),
      openCastSound: (name) => openedSounds.push(name),
      openCastMusic: () => { openedMusic += 1; },
    });
    mix.renderPlayer();
    mix.renderLines();
    // On Timeline tab: player is full-scale (not compact, has is-timeline-screen).
    assert.equal(box.classList.has("is-compact"), false);
    assert.equal(box.classList.has("is-timeline-screen"), true);
    assert.equal(mixCols.hidden, false);

    // Double-click voice clip → openLine in Speech tracks.
    const clip1 = walk($("lanes")).find((n) => n.dataset?.line === "1");
    clip1.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.deepEqual(openedLines, [1]);

    // Double-click speaker lane header → openCastSpeaker in Cast & sounds.
    const speakerLane = walk(box).find((n) => n.dataset?.speaker === "Elena" && String(n.class || "").includes("lane-name"));
    speakerLane.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.deepEqual(openedSpeakers, ["Elena"]);

    // Double-click sound clip → openCastSound in Cast & sounds.
    const soundClip = walk($("lanes")).find((n) => n.dataset?.sound === "0");
    soundClip.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.deepEqual(openedSounds, ["rain"]);

    // Double-click background music clip → openCastMusic in Cast & sounds.
    const musicClip = walk($("lanes")).find((n) => n.dataset?.music === "true");
    musicClip.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.equal(openedMusic, 1);

    // Switch to Speech tracks (mix): player becomes compact, mix columns stay visible.
    state.screen = "mix";
    mix.renderPlayer();
    assert.equal(box.classList.has("is-compact"), true);
    assert.equal(box.classList.has("is-timeline-screen"), false);
    assert.equal(mixCols.hidden, false);

    // Double-click a line row jumps back to Timeline tab and focuses that clip.
    const row1 = walk(linesList).find((n) => n.class === "line" && n.dataset?.line === "1");
    row1.ondblclick({stopPropagation() {}, preventDefault() {}});
    assert.equal(state.screen, "timeline");
    assert.equal(box.classList.has("is-compact"), false);
    const clip1After = walk($("lanes")).find((n) => n.dataset?.line === "1");
    assert.equal(clip1After.classList.has("picked"), true);
    assert.equal(clip1After.focused, true);
    assert.deepEqual(picked.at(-1), [1, {seek: true}]);

    // On Visual shots (illustrate): player is compact (hides video stage) and renders visual shot lanes in #compact-lanes.
    const focusedShots = [];
    const mixVisual = createMix({
      state: {
        ...state,
        screen: "illustrate",
        project: {
          ...state.project,
          video: {plan: {rows: [{index: 0, start: 0, end: 5}, {index: 1, start: 5, end: 10}]}},
        },
      },
      $, h, API: "/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: () => {}, rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {}, "Save"),
      visualSource: () => null,
      shotLanes: (_place, opts) => [{
        name: h("span", {class: "lane-name shot-lane-name"}, "Visuals"),
        lane: h("div", {class: "lane shot-lane"}, [
          h("button", {type: "button", class: "shot-clip", "data-shot": 0, ondblclick: () => opts?.onDoubleClick?.(0)}, "1"),
        ]),
      }],
      getPlayer: () => ({paused: true}), toast: () => {},
      focusTimelineShot: (idx) => focusedShots.push(idx),
    });
    mixVisual.renderPlayer();
    assert.equal(box.classList.has("is-compact"), true);
    const visualCompact = walk(box).find((n) => String(n.class || "").includes("is-visual-compact"));
    assert.ok(visualCompact);
    const visualShotClip = walk(visualCompact).find((n) => n.dataset?.shot === "0");
    assert.ok(visualShotClip);
    visualShotClip.ondblclick();
    assert.deepEqual(focusedShots, [0]);
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test("fullscreen moves compact timeline into player-head before rate button and restores it on exit", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.window = {matchMedia: () => ({matches: false})};
  globalThis.requestAnimationFrame = (fn) => fn();
  const makeClassList = () => {
    const set = new Set();
    return {
      toggle(c, force) { if (force) set.add(c); else set.delete(c); },
      has(c) { return set.has(c); },
    };
  };
  const attachParent = (parent, child) => {
    if (child && typeof child === "object") child.parentElement = parent;
  };
  const h = (tag, attrs = {}, ...children) => {
    const node = {
      tag, ...attrs, dataset: {},
      classList: makeClassList(),
      children: [],
      parentElement: null,
      addEventListener() {},
      append(...children) { this.children.push(...children); },
      setAttribute(k, v) { this[k] = String(v); },
      replaceChildren(...nodes) {
        this.children = nodes;
        for (const n of nodes) attachParent(this, n);
      },
      querySelectorAll() { return []; },
      cloneNode() { return {tag, ...attrs, dataset: {}, children: []}; },
      insertBefore(child, ref) {
        if (child.parentElement?.children) {
          const prevIdx = child.parentElement.children.indexOf(child);
          if (prevIdx >= 0) child.parentElement.children.splice(prevIdx, 1);
        }
        const idx = ref ? this.children.indexOf(ref) : -1;
        if (idx >= 0) this.children.splice(idx, 0, child);
        else this.children.push(child);
        child.parentElement = this;
      },
    };
    for (const c of children.flat(Infinity)) {
      if (c === null || c === undefined || c === false) continue;
      node.children.push(c);
      attachParent(node, c);
    }
    return node;
  };
  const listeners = new Map();
  const box = {
    children: [],
    parentElement: {hidden: false},
    classList: makeClassList(),
    requestFullscreen() {},
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    replaceChildren(...nodes) {
      this.children = nodes;
      for (const n of nodes) attachParent(this, n);
    },
  };
  globalThis.document = {
    fullscreenEnabled: true,
    fullscreenElement: null,
    body: {append() {}},
    createElement: (tag) => h(tag),
    querySelectorAll: () => [],
  };
  try {
    const $ = (id) => (id === "player" ? box : null);
    const state = {
      screen: "mix",
      boot: {video: {subtitle_sizes: [80, 120, 10]}},
      project: {
        name: "Beacon",
        title: "The Beacon",
        video: {subtitles: true, subtitle_size: 100, effects_enabled: true, orientation: "landscape", stills: {orientation: "landscape"}},
        result: {
          title: "The Beacon", version: "1", file: "mix.mp3", duration: 10,
          speakers: [{name: "Elena", tone: "0"}],
          lines: [{speaker: "Elena", text: "Line one.", start: 0, end: 4}],
          sounds: [], takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo: {hidden: false}, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: () => {}, rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {id: "video-file"}, "Save to Media"),
      visualSource: () => "stills", shotLanes: () => [], getPlayer: () => ({paused: true}), toast: () => {},
    });
    mix.renderPlayer();
    const head = box.children[0];
    const deck = box.children[1];
    const compact = deck.children.find((n) => n.class === "compact-scrub-wrap");
    const rate = head.children.find((n) => n.id === "player-rate");
    const actions = head.children.find((n) => n.class === "player-head-actions");
    assert.ok(compact);
    assert.ok(actions);
    assert.equal(compact.parentElement, deck);

    // Enter fullscreen: compact timeline moves into head before rate button.
    globalThis.document.fullscreenElement = box;
    for (const fn of listeners.get("fullscreenchange") || []) fn();
    assert.equal(compact.parentElement, head);
    assert.equal(head.children.indexOf(compact), head.children.indexOf(rate) - 1);

    // Exit fullscreen: compact timeline returns to deck before timeline wrap.
    globalThis.document.fullscreenElement = null;
    for (const fn of listeners.get("fullscreenchange") || []) fn();
    assert.equal(compact.parentElement, deck);
    assert.equal(head.children.includes(compact), false);
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test("bindFullscreen auto-hides chrome and cursor when idle, wakes on move, and stays visible over controls", async () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const makeBus = () => {
    const map = new Map();
    return {
      addEventListener(type, fn) {
        if (!map.has(type)) map.set(type, []);
        map.get(type).push(fn);
      },
      emit(type, event = {}) {
        for (const fn of map.get(type) || []) fn(event);
      },
    };
  };
  const docBus = makeBus();
  const winBus = makeBus();
  const viewBus = makeBus();
  const classes = new Set();
  const view = {
    classList: {
      toggle(name, force) {
        if (force) classes.add(name);
        else classes.delete(name);
      },
      has(name) { return classes.has(name); },
    },
    requestFullscreen() {},
    addEventListener: viewBus.addEventListener,
  };
  const button = {hidden: true, textContent: "", addEventListener() {}};
  const stageTarget = {closest: () => null};
  const barTarget = {closest: (sel) => (sel.includes(".stage-controls") ? {} : null)};

  globalThis.document = {
    fullscreenEnabled: true,
    fullscreenElement: null,
    activeElement: null,
    addEventListener: docBus.addEventListener,
  };
  globalThis.window = {addEventListener: winBus.addEventListener};

  try {
    const controller = new AbortController();
    bindFullscreen(view, button, () => {}, controller.signal, {idleMs: 30});
    assert.equal(classes.has("is-fs-idle"), false);

    // Enter fullscreen: starts visible, then auto-hides after idle timeout.
    globalThis.document.fullscreenElement = view;
    viewBus.emit("fullscreenchange");
    assert.equal(button.textContent, "Exit fullscreen");
    assert.equal(classes.has("is-fs-idle"), false);
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), true);

    // Real pointer movement wakes chrome; synthetic 0px move while idle does not.
    viewBus.emit("pointermove", {clientX: 200, clientY: 200, target: stageTarget});
    assert.equal(classes.has("is-fs-idle"), false);
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), true);
    viewBus.emit("mousemove", {clientX: 200, clientY: 200, target: stageTarget});
    assert.equal(classes.has("is-fs-idle"), true);
    viewBus.emit("pointermove", {clientX: 212, clientY: 200, target: stageTarget});
    assert.equal(classes.has("is-fs-idle"), false);

    // Hovering over top/bottom bar keeps chrome visible while idle.
    viewBus.emit("pointermove", {clientX: 220, clientY: 700, target: barTarget});
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), false);

    // Dragging a control keeps chrome visible even if pointer moves off bar, until pointerup.
    viewBus.emit("pointerdown", {clientX: 220, clientY: 700, target: barTarget});
    viewBus.emit("pointerleave");
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), false);
    winBus.emit("pointerup", {target: stageTarget});
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), true);

    // Keyboard shortcut wakes chrome and re-hides after idle.
    docBus.emit("keydown", {key: " "});
    assert.equal(classes.has("is-fs-idle"), false);
    await wait(50);
    assert.equal(classes.has("is-fs-idle"), true);

    // Exiting fullscreen immediately restores chrome and cursor.
    globalThis.document.fullscreenElement = null;
    viewBus.emit("fullscreenchange");
    assert.equal(button.textContent, "Fullscreen");
    assert.equal(classes.has("is-fs-idle"), false);
    controller.abort();
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
  }
});

test("Stage layout toggle defaults to split, switches to stack/theater, persists prefs, and restores timeline on clip jump", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const hadStorage = Object.prototype.hasOwnProperty.call(globalThis, "localStorage");
  const prevStorage = globalThis.localStorage;
  const store = new Map();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    writable: true,
    value: {
      getItem: (key) => (store.has(key) ? store.get(key) : null),
      setItem: (key, value) => store.set(key, String(value)),
    },
  });

  const makeClassList = () => {
    const set = new Set();
    return {
      add(c) { set.add(c); },
      remove(c) { set.delete(c); },
      toggle(c, force) { if (force === undefined) set.has(c) ? set.delete(c) : set.add(c); else if (force) set.add(c); else set.delete(c); },
      has(c) { return set.has(c); },
    };
  };
  const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
  const h = (tag, attrs = {}, ...children) => {
    const dataset = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("data-")) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        dataset[camel] = String(v);
      }
    }
    return {
      tag, ...attrs, dataset,
      classList: makeClassList(),
      children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
      addEventListener() {},
      append(...children) { this.children.push(...children); },
      setAttribute(k, v) { this[k] = String(v); },
      replaceChildren(...nodes) { this.children = nodes; },
      querySelectorAll(sel) {
        const all = walk(this);
        if (sel === "[data-track-group]") return all.filter((n) => n.dataset?.trackGroup);
        if (sel === "button[data-stage-layout]") return all.filter((n) => n.tag === "button" && n.dataset?.stageLayout);
        return [];
      },
      querySelector(sel) {
        const m = sel.match(/^\.clip\[data-line="(\d+)"\]$/);
        if (m) return walk(this).find((n) => String(n.class || "").includes("clip") && n.dataset?.line === m[1]) || null;
        if (sel === ".timeline") return walk(this).find((n) => n.class === "timeline") || null;
        return null;
      },
      focus() { this.focused = true; },
      scrollIntoView() { this.scrolled = true; },
      cloneNode() { return {tag, ...attrs, dataset, children: []}; },
    };
  };
  const styleProps = new Map();
  const box = {
    children: [],
    dataset: {},
    style: {
      setProperty(k, v) { styleProps.set(k, v); },
      removeProperty(k) { styleProps.delete(k); },
    },
    parentElement: {hidden: false},
    classList: makeClassList(),
    addEventListener() {},
    querySelector(sel) { return walk(this).find((n) => sel === ".timeline" && n.class === "timeline") || null; },
    replaceChildren(...nodes) { this.children = nodes; },
  };
  const mixVideo = {hidden: false};
  globalThis.document = {
    createElement: (tag) => h(tag),
    fullscreenEnabled: false,
    fullscreenElement: null,
    body: {append() {}},
    querySelectorAll: () => [],
  };
  globalThis.window = {matchMedia: () => ({matches: false})};
  try {
    const $ = (id) => {
      if (id === "player") return box;
      return walk(box).find((n) => n.id === id) || null;
    };
    let sourceMode = "video";
    const state = {
      screen: "timeline",
      boot: {gpu: true, video: {subtitle_sizes: [60, 160, 10]}},
      picked: 0,
      filter: "all",
      project: {
        name: "stage_layout_demo",
        title: "Stage Layout Demo",
        video: {subtitles: true, subtitle_size: 100, orientation: "landscape"},
        result: {
          version: "v1",
          duration: 12,
          file: "mix.wav",
          speakers: [{name: "Elena", tone: "0"}],
          lines: [{speaker: "Elena", text: "Line one", start: 0, end: 4, take: 0}],
          takes: [{key: "t0", speaker: "Elena", text: "Line one", status: "new", start: 0, end: 4}],
          sounds: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/soundstage/api", STATUS_LABELS: {}, FILTERS: [["all", "All"]], ICONS: {play: "", pause: "", prev: "", next: ""},
      takeAudio: {paused: true, dataset: {}}, mixVideo, clock: (s) => `0:${String(Math.floor(s)).padStart(2, "0")}`,
      isRunning: () => false, lineTakes: (r) => r.takes, flushStage: async () => {}, named: (p) => p,
      pick: () => {}, rows: (s) => ({placed: s.map(() => 0), count: 1}), saveSettings: () => {}, saveVideo: () => {},
      seek: () => {}, speak: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toggleTake: () => {}, toneColor: () => "#444", videoFileButton: () => null, visualSource: () => sourceMode,
      shotLanes: () => [], getPlayer: () => null, playback: {toggle() {}}, toast: () => {},
      show: (screen) => { state.screen = screen; mix.renderPlayer(); },
    });

    // Default layout is split (left/right with preview on left).
    mix.renderPlayer();
    assert.equal(box.dataset.stageLayout, "split");
    const splitBtn = $("stage-layout-split");
    const stackBtn = $("stage-layout-stack");
    const theaterBtn = $("stage-layout-theater");
    const resizer = $("stage-resizer");
    assert.ok(splitBtn && stackBtn && theaterBtn && resizer);
    assert.equal(splitBtn["aria-pressed"], "true");
    assert.equal(stackBtn["aria-pressed"], "false");
    assert.equal(resizer["aria-orientation"], "vertical");
    assert.equal(resizer.hidden, false);

    // Switch to stack (top/bottom with preview on top).
    stackBtn.onclick();
    assert.equal(box.dataset.stageLayout, "stack");
    assert.equal(stackBtn["aria-pressed"], "true");
    assert.equal(splitBtn["aria-pressed"], "false");
    assert.equal(resizer["aria-orientation"], "horizontal");
    assert.equal(resizer.hidden, false);
    assert.equal(store.get("h3-soundstage-stage-layout"), "stack");

    // Keyboard resize in stack mode persists custom height and Home resets it.
    resizer.onkeydown({key: "ArrowDown", preventDefault() {}});
    assert.ok(styleProps.get("--stage-stack-height"));
    resizer.onkeydown({key: "Home", preventDefault() {}});
    assert.equal(styleProps.has("--stage-stack-height"), false);

    // Switch to theater (preview focus + compact scrub bar).
    theaterBtn.onclick();
    assert.equal(box.dataset.stageLayout, "theater");
    assert.equal(theaterBtn["aria-pressed"], "true");
    assert.equal(resizer.hidden, true);
    assert.equal(store.get("h3-soundstage-stage-layout"), "theater");

    // Jumping to a clip while in theater restores the last timeline layout (stack).
    mix.focusTimelineClip('.clip[data-line="0"]');
    assert.equal(box.dataset.stageLayout, "stack");
    assert.equal(resizer.hidden, false);

    // Audio-only project omits layout toggle and resizer.
    sourceMode = null;
    mix.renderPlayer();
    assert.equal($("stage-layout-toggle"), null);
    assert.equal($("stage-resizer"), null);
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    if (hadStorage) Object.defineProperty(globalThis, "localStorage", {value: prevStorage, configurable: true, writable: true});
    else delete globalThis.localStorage;
  }
});

test("zoomed timeline auto-scrolls horizontally on pick, seek, zoom, and playback when not in Fit mode, resets on Fit, and respects Auto-scroll toggle", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const hadStorage = Object.prototype.hasOwnProperty.call(globalThis, "localStorage");
  const prevStorage = globalThis.localStorage;
  const store = new Map();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    writable: true,
    value: {
      getItem: (key) => (store.has(key) ? store.get(key) : null),
      setItem: (key, value) => store.set(key, String(value)),
    },
  });
  const makeClassList = () => {
    const set = new Set();
    return {
      add(c) { set.add(c); },
      remove(c) { set.delete(c); },
      toggle(c, force) { if (force === undefined) set.has(c) ? set.delete(c) : set.add(c); else if (force) set.add(c); else set.delete(c); },
      has(c) { return set.has(c); },
    };
  };
  const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
  const h = (tag, attrs = {}, ...children) => {
    const dataset = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("data-")) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        dataset[camel] = String(v);
      }
    }
    const style = (attrs && attrs.style && typeof attrs.style === "object") ? {...attrs.style} : {};
    const node = {
      tag, ...attrs, dataset, style,
      classList: makeClassList(),
      children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
      clientWidth: 400,
      scrollWidth: 400,
      scrollLeft: 0,
      scrollCalls: [],
      scrollTo(opts) {
        this.scrollCalls.push(opts);
        if (typeof opts?.left === "number") this.scrollLeft = opts.left;
      },
      addEventListener() {},
      setAttribute(k, v) { this[k] = String(v); },
      querySelectorAll(sel) {
        const all = walk(this);
        if (sel === "button") return all.filter((n) => n.tag === "button");
        if (sel === "button[data-timeline-autoscroll]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineAutoscroll);
        if (sel === "button[data-timeline-center]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineCenter);
        return [];
      },
      querySelector() { return null; },
      replaceChildren(...nodes) { this.children = nodes; },
      cloneNode() { return {tag, ...attrs, dataset, style: {}, children: []}; },
    };
    return node;
  };
  const box = {
    children: [],
    dataset: {},
    parentElement: {hidden: false},
    classList: makeClassList(),
    addEventListener() {},
    querySelectorAll(sel) {
      const all = walk(this);
      if (sel === "button[data-timeline-autoscroll]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineAutoscroll);
      if (sel === "button[data-timeline-center]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineCenter);
      return [];
    },
    querySelector() { return null; },
    replaceChildren(...nodes) { this.children = nodes; },
  };
  globalThis.document = {fullscreenEnabled: false, fullscreenElement: null, body: {append() {}}, querySelectorAll: () => []};
  globalThis.window = {matchMedia: () => ({matches: false})};
  try {
    const $ = (id) => (id === "player" ? box : walk(box).find((n) => n.id === id) || null);
    let currentTime = 7;
    const state = {
      screen: "mix",
      picked: 0,
      filter: "all",
      boot: {gpu: true, video: {subtitle_sizes: [60, 160, 10]}},
      project: {
        name: "zoom_sync_demo",
        title: "Zoom Sync Demo",
        video: {subtitles: false, subtitle_size: 100, orientation: "landscape"},
        result: {
          version: "v1", duration: 10, file: "mix.wav",
          speakers: [{name: "Elena", tone: "0"}],
          lines: [
            {speaker: "Elena", text: "Early", start: 0, end: 2, take: 0},
            {speaker: "Elena", text: "Late", start: 6, end: 8, take: 1},
          ],
          takes: [], sounds: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/soundstage/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo: {hidden: false}, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: () => {}, rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {}, "Save"),
      visualSource: () => null, shotLanes: () => [], getPlayer: () => ({paused: true, currentTime, duration: 10}), toast: () => {},
    });
    mix.renderPlayer();
    const compactScroll = walk(box).find((n) => String(n.class || "").includes("compact-speech-scroll"));
    assert.ok(compactScroll);
    const zoomGroup = walk(box).find((n) => n["aria-label"] === "Speech timeline zoom");
    const fitBtn = zoomGroup.children.find((b) => b.children.join("") === "Fit");
    const x2Btn = zoomGroup.children.find((b) => b.children.join("") === "2×");
    const x4Btn = zoomGroup.children.find((b) => b.children.join("") === "4×");
    assert.ok(fitBtn && x2Btn && x4Btn);

    // Fit mode (1×) keeps scrollLeft at 0.
    mix.syncTimelineScroll({time: 7, reason: "pick"});
    assert.equal(compactScroll.scrollLeft, 0);

    // Zoom to 4× → scrollWidth becomes 1600 for 400px viewport, centers t = 7s (1120 - 200 = 920).
    compactScroll.scrollWidth = 1600;
    x4Btn.onclick();
    assert.equal(compactScroll.scrollLeft, 920);
    assert.deepEqual(mix.getTimelineZoomState(), {full: 1, speech: 4, visual: 1});

    // Picking t = 8s advances scrollLeft to center 8s (1280 - 200 = 1080).
    mix.syncTimelineScroll({time: 8, reason: "pick"});
    assert.equal(compactScroll.scrollLeft, 1080);

    // Toggling Auto-scroll OFF suppresses playback auto-scroll, while Center forces it.
    const autoBtn = walk(box).find((n) => n.dataset?.timelineAutoscroll && String(n.dataset?.zoomScope || "") === "");
    const compactWrap = walk(box).find((n) => n.class === "compact-scrub-wrap");
    const compactAutoBtn = walk(compactWrap).find((n) => n.dataset?.timelineAutoscroll);
    const compactCenterBtn = walk(compactWrap).find((n) => n.dataset?.timelineCenter);
    assert.ok(autoBtn && compactAutoBtn && compactCenterBtn);
    compactAutoBtn.onclick();
    assert.equal(mix.getTimelineAutoScroll(), false);
    mix.syncTimelineScroll({time: 2, reason: "play"});
    assert.equal(compactScroll.scrollLeft, 1080);
    currentTime = 2;
    compactCenterBtn.onclick();
    assert.equal(compactScroll.scrollLeft, 120);

    // Returning to Fit resets scrollLeft to 0.
    compactScroll.scrollWidth = 400;
    fitBtn.onclick();
    assert.equal(compactScroll.scrollLeft, 0);
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    if (hadStorage) Object.defineProperty(globalThis, "localStorage", {value: prevStorage, configurable: true, writable: true});
    else delete globalThis.localStorage;
  }
});

test("Step 3 is Voices-only with Mini/Full toggle; Step 4 defaults to Mini shots timeline and toggles to Full", () => {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevStorage = globalThis.localStorage;
  const hadStorage = "localStorage" in globalThis;
  const store = new Map();
  Object.defineProperty(globalThis, "localStorage", {
    value: {getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v))},
    configurable: true,
    writable: true,
  });
  const makeClassList = () => {
    const set = new Set();
    return {
      add: (c) => set.add(c),
      remove: (c) => set.delete(c),
      toggle: (c, force) => { if (force === undefined) set.has(c) ? set.delete(c) : set.add(c); else if (force) set.add(c); else set.delete(c); },
      contains: (c) => set.has(c),
      has: (c) => set.has(c),
    };
  };
  const walk = (node) => (node && typeof node === "object" ? [node, ...(node.children || []).flatMap(walk)] : []);
  const h = (tag, attrs = {}, ...children) => {
    const dataset = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("data-")) {
        dataset[k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = String(v);
      }
    }
    return {
      tag, ...attrs, dataset,
      style: attrs?.style ? {...attrs.style} : {},
      classList: makeClassList(),
      children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
      addEventListener() {},
      setAttribute(k, v) { this[k] = String(v); },
      querySelectorAll(sel) {
        const all = walk(this);
        if (sel === "[data-track-group]") return all.filter((n) => n.dataset?.trackGroup);
        if (sel === "button") return all.filter((n) => n.tag === "button");
        return [];
      },
      querySelector() { return null; },
      replaceChildren(...nodes) { this.children = nodes; },
      cloneNode() { return {tag, ...attrs, dataset, style: {}, children: []}; },
    };
  };
  const box = {
    children: [],
    dataset: {},
    parentElement: {hidden: false},
    classList: makeClassList(),
    addEventListener() {},
    querySelectorAll(sel) {
      const all = walk(this);
      if (sel === "button[data-timeline-autoscroll]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineAutoscroll);
      if (sel === "button[data-timeline-center]") return all.filter((n) => n.tag === "button" && n.dataset?.timelineCenter);
      return [];
    },
    querySelector(sel) {
      const all = walk(this);
      if (sel === ".timeline") return all.find((n) => String(n.class || "").split(/\s+/).includes("timeline")) || null;
      return null;
    },
    replaceChildren(...nodes) { this.children = nodes; },
  };
  globalThis.document = {fullscreenEnabled: false, fullscreenElement: null, body: {append() {}}, querySelectorAll: () => []};
  globalThis.window = {matchMedia: () => ({matches: false})};
  try {
    const $ = (id) => (id === "player" ? box : walk(box).find((n) => n.id === id) || null);
    const pickedShots = [];
    const state = {
      screen: "mix",
      picked: 0,
      shotPick: 0,
      filter: "all",
      boot: {gpu: true, video: {subtitle_sizes: [60, 160, 10]}},
      project: {
        name: "voices_and_mini_shots",
        title: "Voices & Mini Shots",
        video: {
          subtitles: false, subtitle_size: 100, orientation: "landscape",
          plan: {
            rows: [
              {index: 0, start: 0, end: 5, status: "drawn", mode: "image", beat: "Opening", video: {enabled: false}},
              {index: 1, start: 5, end: 10, status: "drawn", mode: "motion", beat: "Title card", video: {enabled: true, state: "ready"}, video_url: "/v.mp4"},
            ],
          },
          effect_enhancement: {shots: []},
        },
        result: {
          version: "v1", duration: 10, file: "mix.wav",
          speakers: [{name: "Elena", tone: "0"}],
          lines: [{speaker: "Elena", text: "Hello", start: 0, end: 4, take: 0}],
          sounds: [{name: "rain", start: 0, end: 10, loop: true}],
          takes: [],
        },
      },
    };
    const mix = createMix({
      state, $, h, API: "/soundstage/api", STATUS_LABELS: {}, FILTERS: [], ICONS: {play: ""},
      mixVideo: {hidden: false}, clock: (s) => `0:0${Math.floor(s)}`, isRunning: () => false, lineTakes,
      named: (p) => p, pick: () => {}, rows: (items) => ({placed: items.map(() => 0), count: 1}),
      seek: () => {}, speakerTone: () => "0", svg: () => null, sync: () => {},
      toneColor: () => "#4ecdc4", videoFileButton: () => h("button", {}, "Save"),
      visualSource: () => null,
      shotLanes: () => [{name: h("span", {class: "lane-name shot-lane-name"}, "Visuals"), lane: h("div", {class: "lane shot-lane"})}],
      pickShot: (idx) => pickedShots.push(idx),
      getPlayer: () => ({paused: true, currentTime: 0, duration: 10}),
      toast: () => {},
    });

    // Step 3 Overview: Voices-only, hides Shots/Sounds toggles & sound legend, starts collapsed (Mini) and expands to Full.
    mix.renderPlayer();
    const allMixNodes = walk(box);
    assert.equal(allMixNodes.find((n) => String(n.class || "").includes("timeline-track-toggles")), undefined);
    assert.equal(allMixNodes.some((n) => n.children?.includes?.("Looped bed")), false);
    assert.equal(box.classList.contains("is-docked"), true);
    assert.equal(box.classList.contains("is-expanded"), false);
    assert.equal(box.classList.contains("is-overview-timeline"), false);
    const expandMixBtn = allMixNodes.find((n) => n.id === "player-timeline-expand");
    assert.ok(expandMixBtn);
    assert.equal(expandMixBtn["aria-expanded"], "false");
    for (const el of allMixNodes.filter((n) => n.dataset?.trackGroup)) {
      assert.equal(el.hidden, el.dataset.trackGroup !== "voices");
    }
    expandMixBtn.onclick();
    assert.equal(box.classList.contains("is-expanded"), true);
    assert.equal(box.classList.contains("is-overview-timeline"), true);
    assert.equal(expandMixBtn["aria-expanded"], "true");
    expandMixBtn.onclick();
    assert.equal(box.classList.contains("is-expanded"), false);

    // Step 1 Script & Step 2 Cast & sounds: docked Voices-only player with Mini/Full toggle, matching Step 3.
    for (const screen of ["script", "cast"]) {
      state.screen = screen;
      mix.renderPlayer();
      const nodes = walk(box);
      assert.equal(nodes.find((n) => String(n.class || "").includes("timeline-track-toggles")), undefined);
      assert.equal(nodes.some((n) => n.children?.includes?.("Looped bed")), false);
      assert.equal(box.classList.contains("is-docked"), true);
      assert.equal(box.classList.contains("is-expanded"), false);
      assert.equal(box.classList.contains("is-overview-timeline"), false);
      const expandBtn = nodes.find((n) => n.id === "player-timeline-expand");
      assert.ok(expandBtn);
      assert.equal(expandBtn["aria-expanded"], "false");
      expandBtn.onclick();
      assert.equal(box.classList.contains("is-expanded"), true);
      assert.equal(box.classList.contains("is-overview-timeline"), true);
      assert.equal(expandBtn["aria-expanded"], "true");
      expandBtn.onclick();
      assert.equal(box.classList.contains("is-expanded"), false);
    }

    // Step 4 Illustrate: starts collapsed with Mini single-strip shots timeline, clicking selects shot, expanding shows 3-lane grid.
    state.screen = "illustrate";
    mix.renderPlayer();
    const miniShots = walk(box).filter((n) => String(n.class || "").includes("mini-shot-clip"));
    assert.equal(miniShots.length, 2);
    miniShots[1].onclick({stopPropagation() {}});
    assert.deepEqual(pickedShots, [1]);
    const visualZoom = () => walk(box).find((n) => n["aria-label"] === "Visuals timeline zoom");
    visualZoom().children[1].onclick();
    assert.equal(walk(box).find((n) => n.id === "compact-lanes").style.minWidth, "200%");
    assert.deepEqual(mix.getTimelineZoomState(), {full: 1, speech: 1, visual: 2});
    const expandVisBtn = walk(box).find((n) => n.id === "player-timeline-expand");
    assert.ok(expandVisBtn);
    assert.equal(expandVisBtn["aria-expanded"], "false");
    expandVisBtn.onclick();
    const grid = walk(box).find((n) => String(n.class || "").includes("compact-visual-grid"));
    assert.equal(grid.style.minWidth, "200%");
    assert.equal(visualZoom().children[1]["aria-pressed"], "true");
    visualZoom().children[0].onclick();
    assert.equal(grid.style.minWidth, "");
    assert.equal(visualZoom().children[1]["aria-pressed"], "false");
    assert.equal(walk(box).filter((n) => String(n.class || "").includes("mini-shot-clip")).length, 0);
    assert.equal(walk(box).find((n) => n.id === "player-timeline-expand")["aria-expanded"], "true");
  } finally {
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    if (hadStorage) Object.defineProperty(globalThis, "localStorage", {value: prevStorage, configurable: true, writable: true});
    else delete globalThis.localStorage;
  }
});
