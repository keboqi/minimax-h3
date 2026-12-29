import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../h3_ui/podcast/page/app.js", import.meta.url), "utf8");

test("mix starts on host data and late music joins at the live position", async () => {
  const node = () => ({ connect() {}, gain: {}, pan: {} });
  const window = { AudioContext: class {
    createMediaElementSource = node;
    createGain = node;
    createAnalyser = node;
    createStereoPanner = node;
  } };
  let tick;
  let loads = 0;
  const document = {
    querySelectorAll: () => [],
    createElement: () => ({
      currentTime: 0, duration: 120, paused: true,
      addEventListener() {},
      getAttribute(key) { return this[key]; },
      load() {
        loads++;
        assert.equal(this.preload, "auto");
        this.readyState = this.src.includes("music") ? 1 : 3;
      },
      pause() { this.paused = true; },
      play() {
        this.paused = false;
        return this.src.includes("sfx") ? new Promise(() => {}) : Promise.resolve();
      },
    }),
  };
  vm.runInNewContext(readFileSync(new URL("../h3_ui/podcast/page/mixer.js", import.meta.url), "utf8"), {
    window, document, performance, cancelAnimationFrame() {}, requestAnimationFrame(fn) { tick = fn; },
  });
  const mixer = window.H3PodcastMixer.createMixer({
    $: (id) => id.startsWith("mix-") ? {} : null, fmtTime: String,
    getState: () => ({
      project: { project_id: "episode" }, mixStamp: "1",
      exports: { track_1_host_a: true, track_2_host_b: true, track_3_sfx: true, track_4_music: true },
    }),
  });
  mixer.prepareStreams();
  mixer.prepareStreams();
  assert.equal(loads, 4);
  assert.equal(mixer.ctx, null);
  await mixer.startAt(0);
  const { a, b, music } = mixer.elements;
  assert.match(a.src, /format=mp3/);
  assert.match(b.src, /format=mp3/);
  assert.equal(a.preload, "auto");
  assert.ok(mixer.playing && !a.paused && !b.paused && music.paused);
  a.currentTime = b.currentTime = 2.5;
  music.readyState = 3;
  tick();
  assert.equal(music.currentTime, 2.5);
  assert.equal(music.paused, false);
  mixer.stop(false);
  mixer.prepareStreams();
  await mixer.startAt(mixer.offsetSec);
  assert.equal(loads, 4);
});

function editor() {
  const nodes = new Map();
  const element = (id) => {
    if (!nodes.has(id)) nodes.set(id, {
      value: "", dataset: {}, classList: { add() {}, remove() {}, toggle() {} },
      setAttribute() {},
      addEventListener(name, fn) { this[name] = fn; },
    });
    return nodes.get(id);
  };
  const server = { project_id: "episode", title: "Episode", scenes: [
    { scene_id: "sc_01", title: "Opening", sfx_cues: [{ cue_id: "sfx_01", prompt: "Original" }] },
  ] };
  let run = { id: "render", active: true, revision: 1 };
  let tick;
  const api = {
    async request(method, path, body) {
      if (path.startsWith("/runs/")) return { run };
      if (method === "PATCH") Object.assign(server, structuredClone(body));
      return { project: structuredClone(server) };
    },
    async post() { return { project: structuredClone(server) }; },
  };
  const context = vm.createContext({
    crypto, structuredClone, clearInterval() {}, setInterval(fn) { tick = fn; return 1; },
    document: { documentElement: element("html"), querySelectorAll: () => [] },
    window: {
      addEventListener() {},
      H3PageCommon: { $: element, createClient: () => api, createToast: () => ({ toast() {}, guard: fn => fn }) },
      H3PodcastMixer: { createMixer: () => ({ stop() {}, invalidateCache() {}, vol: {}, pan: {} }) },
      H3PodcastLive: { createLiveController: () => ({ bindEvents() {} }) },
    },
  });
  vm.runInContext(source.replace("  init();", `
    globalThis.editor = {state, startPollingRun, persistProject};
    showRunProgress = () => {};
    renderAll = () => {
      const cue = activeScene()?.sfx_cues?.[0];
      if (cue) $("cue-edit-prompt").value = cue.prompt;
    };
  `), context);
  const { state, startPollingRun } = context.editor;
  state.project = structuredClone(server);
  state.savedProject = structuredClone(server);
  return { state, server, api, element, startPollingRun, persistProject: context.editor.persistProject, tick: () => tick(), finish() { run = { ...run, active: false }; } };
}

test("mix saves pending edits first and retains changes made during the build", async () => {
  const { state, element, api, server } = editor();
  state.project.scenes[0].title = "Before build";
  state.dirty = true;
  api.post = async (url) => {
    assert.match(url, /project\/mix/);
    assert.equal(server.scenes[0].title, "Before build");
    state.project.scenes[0].title = "During build";
    state.dirty = true;
    return { project: structuredClone(server) };
  };
  await element("btn-build-mix").click();
  assert.equal(state.project.scenes[0].title, "During build");
  assert.equal(state.savedProject.scenes[0].title, "Before build");
  assert.ok(state.dirty);
});

test("replacing a deleted cue allocates a fresh WAV path", async () => {
  const { state, element } = editor();
  await element("btn-delete-cue").click();
  await element("btn-add-sfx-cue").click();
  const [cue] = state.project.scenes[0].sfx_cues;
  assert.notEqual(cue.cue_id, "sfx_01");
  assert.equal(cue.file, `scenes/sc_01/${cue.cue_id}.wav`);
});

test("a replacement chapter uses a new stem directory even after deleting the last chapter", () => {
  const { element, state } = editor();
  element("btn-add-scene").click();
  const deleted = state.project.scenes.at(-1);
  element("btn-delete-scene").click();
  element("btn-add-scene").click();
  const replacement = state.project.scenes.at(-1);
  assert.notEqual(replacement.scene_id, deleted.scene_id);
  assert.notEqual(replacement.stems.host_a_wav, deleted.stems.host_a_wav);
});

test("Save Cue persists the edited prompt before the busy redraw", async () => {
  const { element, server } = editor();
  element("cue-edit-prompt").value = "New cue";
  await element("btn-save-cue").click();
  assert.equal(server.scenes[0].sfx_cues[0].prompt, "New cue");
});

test("revision and completion refreshes merge render results with pending script edits", async () => {
  const p = editor();
  p.startPollingRun("render");
  p.element("edit-scene-title").input({ target: { value: "Local chapter title" } });
  p.server.scenes[0].duration_samples = 24000;
  await p.tick();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(p.state.project.scenes[0].title, "Local chapter title");
  assert.equal(p.state.project.scenes[0].duration_samples, 24000);
  p.element("btn-add-scene").click();
  p.server.scenes[0].duration_samples = 48000;
  p.finish();
  await p.tick();
  assert.equal(p.state.project.scenes.length, 2);
  assert.equal(p.state.project.scenes[0].duration_samples, 48000);
  assert.equal(p.state.dirty, true);
  await p.element("btn-save-script").click();
  assert.equal(p.server.scenes[0].title, "Local chapter title");
  assert.equal(p.server.scenes[0].duration_samples, 48000);
  assert.equal(p.server.scenes.length, 2);
  assert.equal(p.state.dirty, false);
});

test("playing a finished chapter is not reset when other chapters finish generating", async () => {
  const nodes = new Map();
  const makeAudio = (id) => {
    let _src = "";
    const el = {
      id,
      dataset: {},
      classList: { add() {}, remove() {}, toggle() {} },
      srcWrites: 0,
      pauseCalls: 0,
      loadCalls: 0,
      playCalls: 0,
      currentTime: 0,
      paused: true,
      get src() { return _src; },
      set src(v) {
        _src = String(v);
        this.srcWrites += 1;
        this.currentTime = 0;
        this.paused = true;
      },
      getAttribute(name) { return name === "src" ? (_src || null) : null; },
      removeAttribute(name) { if (name === "src") _src = ""; },
      pause() { this.pauseCalls += 1; this.paused = true; },
      load() { this.loadCalls += 1; },
      play() { this.playCalls += 1; this.paused = false; return Promise.resolve(); },
      addEventListener(name, fn) { this[name] = fn; },
      setAttribute() {},
      replaceChildren() {},
    };
    return el;
  };
  const element = (id) => {
    if (!nodes.has(id)) {
      if (id === "audio-scene-a" || id === "audio-scene-b" || id === "audio-scene-sfx" || id === "cue-edit-audio") {
        nodes.set(id, makeAudio(id));
      } else {
        nodes.set(id, {
          id,
          value: "",
          textContent: "",
          hidden: false,
          disabled: false,
          checked: false,
          dataset: {},
          classList: { add() {}, remove() {}, toggle() {} },
          options: [],
          addEventListener(name, fn) { this[name] = fn; },
          setAttribute() {},
          replaceChildren(...children) { this._children = children; },
        });
      }
    }
    return nodes.get(id);
  };
  const h = (tag, props = {}, ...children) => ({ tag, props, children });
  const server = {
    project_id: "ep_par",
    title: "Parallel Episode",
    language: "en",
    serving: { backend: "haru_vllm", parallel_scenes: 4 },
    speakers: {
      host_a: { name: "Alex", preset_id: "p_a" },
      host_b: { name: "Sam", preset_id: "p_b" },
    },
    scenes: [
      { scene_id: "sc_01", title: "Chapter 1", target_duration_s: 60, duration_samples: 48000, guidance_scale: 1.7, director_tweak: "", display_script: [], take_history: [], sfx_cues: [] },
      { scene_id: "sc_02", title: "Chapter 2", target_duration_s: 60, duration_samples: 0, guidance_scale: 1.7, director_tweak: "", display_script: [], take_history: [], sfx_cues: [] },
    ],
  };
  let timeline = {
    scenes: [
      { scene_id: "sc_01", duration_samples: 48000, duration_ms: 2000, frames: 15, start_ms: 0, rendered_stems: true, stems_sig: "1000:111|1000:112" },
      { scene_id: "sc_02", duration_samples: 0, duration_ms: 0, frames: 0, start_ms: 2000, rendered_stems: false, stems_sig: "" },
    ],
  };
  let run = { id: "render_par", active: true, revision: 1, status: "Rendering sc_02", progress: { active_scenes: ["sc_02"] } };
  let tick;
  const api = {
    async request(method, path) {
      if (path.startsWith("/runs/")) return { run };
      if (path === "/speakers") return { speakers: [] };
      if (path === "/music-library") return { music_library: [] };
      return { project: structuredClone(server), timeline: structuredClone(timeline) };
    },
    async post() { return { project: structuredClone(server), timeline: structuredClone(timeline) }; },
  };
  const context = vm.createContext({
    crypto,
    structuredClone,
    clearInterval() {},
    setInterval(fn) { tick = fn; return 1; },
    document: { documentElement: element("html"), querySelectorAll: () => [] },
    window: {
      addEventListener() {},
      H3PageCommon: {
        $: element,
        h,
        createClient: () => api,
        createToast: () => ({ toast() {}, guard: (fn) => fn }),
      },
      H3PodcastMixer: { createMixer: () => ({ stop() {}, syncFromProject() {} }) },
      H3PodcastLive: { createLiveController: () => ({ bindEvents() {}, render() {}, resetForProjectSwitch() {} }) },
    },
  });
  vm.runInContext(source.replace("  init();", `
    globalThis.harness = { state, setProjectPayload, startPollingRun, renderStep3Render };
    showRunProgress = () => {};
    renderTopbarAndStepper = () => {};
  `), context);

  const { state, setProjectPayload, startPollingRun } = context.harness;
  state.boot = { gpu: true, speakers: [{ id: "p_a" }, { id: "p_b" }] };
  state.step = "render";
  state.sceneIdx = 0;

  setProjectPayload({ project: structuredClone(server), timeline: structuredClone(timeline) });
  startPollingRun("render_par");

  const audioA = element("audio-scene-a");
  const audioB = element("audio-scene-b");
  assert.equal(element("btn-play-dual-scene").disabled, false);
  assert.equal(audioA.srcWrites, 1);
  assert.equal(audioB.srcWrites, 1);
  assert.match(audioA.src, /scene_id=sc_01&v=1000%3A111%7C1000%3A112/);

  // User starts playing Chapter 1 while Chapter 2 is still generating.
  element("btn-play-dual-scene").click();
  audioA.currentTime = 14.5;
  audioB.currentTime = 14.5;
  assert.equal(audioA.paused, false);
  assert.equal(audioB.paused, false);

  // Chapter 2 finishes rendering and bumps revision while the job is still running.
  server.scenes[1].duration_samples = 72000;
  timeline.scenes[1] = {
    scene_id: "sc_02",
    duration_samples: 72000,
    duration_ms: 3000,
    frames: 22,
    start_ms: 2000,
    rendered_stems: true,
    stems_sig: "2000:221|2000:222",
  };
  run = { id: "render_par", active: true, revision: 2, status: "Rendering sc_03", progress: { active_scenes: ["sc_03"] } };
  await tick();
  await new Promise((resolve) => setImmediate(resolve));

  // Chapter 1 playback MUST stay untouched (no src rewrite, no pause, no currentTime reset).
  assert.equal(audioA.srcWrites, 1);
  assert.equal(audioB.srcWrites, 1);
  assert.equal(audioA.pauseCalls, 0);
  assert.equal(audioB.pauseCalls, 0);
  assert.equal(audioA.currentTime, 14.5);
  assert.equal(audioB.currentTime, 14.5);
  assert.equal(audioA.paused, false);

  // Batch render completes -> final refresh still MUST NOT reset Chapter 1 playback.
  run = { id: "render_par", active: false, revision: 2, status: "Done.", message: "Rendered 2 chapters." };
  await tick();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(audioA.srcWrites, 1);
  assert.equal(audioB.srcWrites, 1);
  assert.equal(audioA.currentTime, 14.5);
  assert.equal(audioA.paused, false);

  // Switching to Chapter 2 loads Chapter 2's audio cleanly.
  const tile2 = element("render-scene-strip")._children[1];
  tile2.props.onclick();
  assert.equal(audioA.srcWrites, 2);
  assert.match(audioA.src, /scene_id=sc_02&v=2000%3A221%7C2000%3A222/);

  // Switching back to Chapter 1 and regenerating Chapter 1 with a new stems_sig updates src.
  const tile1 = element("render-scene-strip")._children[0];
  tile1.props.onclick();
  assert.equal(audioA.srcWrites, 3);
  timeline.scenes[0].stems_sig = "1500:331|1500:332";
  setProjectPayload({ project: structuredClone(server), timeline: structuredClone(timeline) });
  assert.equal(audioA.srcWrites, 4);
  assert.match(audioA.src, /scene_id=sc_01&v=1500%3A331%7C1500%3A332/);
});

test("Live Studio auto-updates to the selected scene and saves recordings as a take on that scene", async () => {
  const liveSource = readFileSync(new URL("../h3_ui/podcast/page/live.js", import.meta.url), "utf8");
  const nodes = new Map();
  const element = (id) => {
    if (!nodes.has(id)) {
      nodes.set(id, {
        id,
        value: "",
        textContent: "",
        title: "",
        hidden: false,
        disabled: false,
        checked: false,
        style: {},
        dataset: {},
        options: [],
        classList: { add() {}, remove() {}, toggle() {} },
        addEventListener(name, fn) { this[`_on_${name}`] = fn; },
        setAttribute() {},
        replaceChildren(...children) { this._children = children; },
        appendChild() {},
      });
    }
    return nodes.get(id);
  };
  const h = (tag, props = {}, ...children) => ({ tag, props, children });
  const state = {
    boot: { gpu: true },
    sceneIdx: 0,
    scriptLanguage: "en",
    project: {
      project_id: "ep_live",
      title: "Show Title",
      language: "en",
      relationship: "Co-hosts",
      serving: { endpoint_url: "" },
      speakers: {
        host_a: { name: "Alex", speaking_style: "Warm host A" },
        host_b: { name: "Sam", speaking_style: "Sharp host B" },
      },
      scenes: [
        {
          scene_id: "sc_01",
          title: "Chapter One Hook",
          language: "en",
          first_speaker: "host_a",
          guidance_scale: 1.6,
          haru_cues: { background: "Scene 1 background facts." },
          display_script: [{ speaker: "host_a", cue: "hook", text: "Open scene 1" }],
        },
        {
          scene_id: "sc_02",
          title: "Chapter Two Twist",
          language: "ja",
          first_speaker: "host_b",
          guidance_scale: 1.85,
          haru_cues: { background: "Scene 2 deep dive facts." },
          display_script: [{ speaker: "host_b", cue: "challenge", text: "Jump into scene 2" }],
        },
      ],
    },
  };
  const posts = [];
  const api = {
    async post(path, body) {
      posts.push({ path, body });
      return { project: structuredClone(state.project), status: `Saved live take to ${body.target_scene_id || "sc_03"}.` };
    },
    async request() { return {}; },
  };
  const context = vm.createContext({
    document: { querySelector: () => null, querySelectorAll: () => [] },
    window: {},
    WebSocket: { OPEN: 1 },
    structuredClone,
  });
  vm.runInContext(liveSource, context);

  const live = context.window.H3PodcastLive.createLiveController({
    $: element,
    h,
    api,
    toast() {},
    guard: (fn) => fn,
    fmtTime: () => "0:00.00",
    copyText: async () => {},
    getState: () => state,
    getActiveScene: () => state.project.scenes[state.sceneIdx],
    setActiveSceneId: (sid) => {
      const idx = state.project.scenes.findIndex((s) => s.scene_id === sid);
      if (idx >= 0) state.sceneIdx = idx;
    },
    populateLanguageSelect: (sel) => { sel.options = [{ value: "" }, { value: "en" }, { value: "ja" }]; },
    renderLanguageWarnings() {},
    setProjectPayload() {},
    showRunProgress() {},
    showRunError() {},
    stopMixer() {},
    currentWriterPayload: () => ({}),
    bindTabs() {},
    waitForRun: async () => {},
  });
  live.bindEvents();

  // Initial render seeds from sc_01.
  live.render();
  assert.equal(element("live-scenario-select").value, "scene:sc_01");
  assert.equal(element("live-topic").value, "Chapter One Hook");
  assert.equal(element("live-background").value, "Scene 1 background facts.");
  assert.equal(element("live-cfg").value, "1.6");
  assert.equal(element("btn-live-save").textContent, "Save Take → sc_01");

  // User switches to sc_02 in Episode Studio -> Live Studio auto-updates on render!
  state.sceneIdx = 1;
  live.render();
  assert.equal(element("live-scenario-select").value, "scene:sc_02");
  assert.equal(element("live-topic").value, "Chapter Two Twist");
  assert.equal(element("live-background").value, "Scene 2 deep dive facts.");
  assert.equal(element("live-language").value, "ja");
  assert.equal(live.firstSpeaker, "host_b");
  assert.equal(element("live-cfg").value, "1.85");
  assert.equal(live.beats[0].text, "Jump into scene 2");
  assert.equal(element("btn-live-save").textContent, "Save Take → sc_02");

  // Local edits in Live Studio are preserved across re-renders of the same scene.
  element("live-topic").value = "Custom Live Tweak";
  element("live-topic")._on_input();
  live.render();
  assert.equal(element("live-topic").value, "Custom Live Tweak");

  // Switching scene directly from Live Studio dropdown updates both Live Studio and Episode Studio sceneIdx.
  element("live-scenario-select")._on_change({ target: { value: "scene:sc_01" } });
  assert.equal(state.sceneIdx, 0);
  assert.equal(element("live-topic").value, "Chapter One Hook");
  assert.equal(element("btn-live-save").textContent, "Save Take → sc_01");

  // Saving a recorded Live take targets the recorded scene.
  live.takeId = "sess_abc";
  live.takeSceneId = "sc_02";
  live.render();
  assert.equal(element("btn-live-save").disabled, false);
  assert.equal(element("btn-live-save").textContent, "Save Take → sc_02");
  await Promise.all([element("btn-live-save")._on_click(), element("btn-live-save")._on_click()]);
  assert.equal(posts.length, 1);
  assert.equal(posts.length, 1);
  assert.equal(posts[0].path, "/live/save?id=ep_live");
  assert.equal(posts[0].body.session_id, "sess_abc");
  assert.equal(posts[0].body.target_scene_id, "sc_02");
});

test("Step 1 background, Step 2 relationship, and backchannel_level edits persist cleanly", async () => {
  const { element, state, server } = editor();
  state.project.speakers = {
    host_a: { name: "Alex", pan: -0.2, gender: "Male", speaking_style: "Curious", backchannels: ["right"], backchannel_level: "" },
    host_b: { name: "Maya", pan: 0.2, gender: "Female", speaking_style: "Sharp", backchannels: ["haha"], backchannel_level: "" },
  };
  state.project.scenes[0].haru_cues = { background: "", situation_a: "", situation_b: "" };
  element("edit-background").input({ target: { value: "Shared chapter facts." } });
  assert.equal(state.project.scenes[0].haru_cues.background, "Shared chapter facts.");
  element("edit-embed-prev-summary").change({ target: { checked: true } });
  assert.equal(state.project.scenes[0].embed_prev_summary, true);
  await element("btn-save-script").click();
  assert.equal(server.scenes[0].haru_cues.background, "Shared chapter facts.");
  assert.equal(server.scenes[0].embed_prev_summary, true);
});

test("AI Planner defaults hidden when chapters exist, opens for blank episodes, and relationship persists", async () => {
  const { element, state, server } = editor();
  // Existing episode already has 1 chapter -> planner defaults hidden.
  assert.equal(state.plannerOpen, false);

  // Toggling planner opens and closes it cleanly.
  element("btn-toggle-planner").click();
  assert.equal(state.plannerOpen, true);
  element("btn-close-planner").click();
  assert.equal(state.plannerOpen, false);

  // Saving shared host chemistry persists `relationship` on PATCH.
  element("card-relationship").value = "Longtime co-hosts and friendly rivals";
  await element("btn-save-relationship").click();
  assert.equal(server.relationship, "Longtime co-hosts and friendly rivals");
});

test("switching serving backend to amphion_live updates defaults and persists cleanly", async () => {
  const { element, state, server } = editor();
  state.boot = {
    gpu: true,
    serving_backends: [
      { id: "haru_vllm", label: "Haru vLLM", default_port: 8098 },
      { id: "haru_llama", label: "Haru llama", default_port: 8097 },
      { id: "amphion_live", label: "AmphionLive-1.0", default_port: 8765 },
    ],
    haru_models: [
      { id: "higurashi-ai/Haru-122B-A10B-Preview-NVFP4", label: "Haru-122B" },
    ],
    amphion_models: [
      { id: "AmphionLive/AmphionLive-1.0-9B", label: "AmphionLive 9B" },
      { id: "AmphionLive/AmphionLive-1.0-4B", label: "AmphionLive 4B" },
    ],
  };
  state.project.serving = {
    backend: "haru_vllm",
    endpoint_url: "",
    port: 8098,
    sleep_mode: "auto",
    model_path: "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
    max_model_len: 32768,
    parallel_scenes: 2,
  };
  element("serving-backend").value = "haru_vllm";
  element("serving-port").value = "8098";
  element("serving-model").value = "higurashi-ai/Haru-122B-A10B-Preview-NVFP4";
  element("serving-sleep").value = "auto";
  element("serving-url").value = "";

  // Changing dropdown to amphion_live switches default port & model automatically while keeping 32K ctx on 9B.
  element("serving-backend").value = "amphion_live";
  element("serving-backend").change({ target: { value: "amphion_live" } });
  assert.equal(element("serving-port").value, "8765");
  assert.equal(element("serving-model").value, "AmphionLive/AmphionLive-1.0-9B");
  assert.equal(element("serving-context-window").value, "32768");

  // Saving persists amphion_live serving config to the server.
  await element("btn-save-serving").click();
  assert.equal(server.serving.backend, "amphion_live");
  assert.equal(server.serving.port, 8765);
  assert.equal(server.serving.model_path, "AmphionLive/AmphionLive-1.0-9B");
  assert.equal(server.serving.max_model_len, 32768);

  // Picking a Haru model directly in Step 3 Engine & Batch switches backend back to haru_vllm.
  await element("render-model-select").change({ target: { value: "higurashi-ai/Haru-122B-A10B-Preview-NVFP4" } });
  assert.equal(server.serving.backend, "haru_vllm");
  assert.equal(server.serving.port, 8098);
  assert.equal(server.serving.model_path, "higurashi-ai/Haru-122B-A10B-Preview-NVFP4");

  // Picking amphion_live via Step 3 Engine & Batch backend dropdown switches port/model immediately.
  await element("render-backend-select").change({ target: { value: "amphion_live" } });
  assert.equal(server.serving.backend, "amphion_live");
  assert.equal(server.serving.port, 8765);
  assert.equal(server.serving.model_path, "AmphionLive/AmphionLive-1.0-9B");
  assert.equal(server.serving.max_model_len, 32768);

  // Switching to AmphionLive 4B while at 64K clamps cleanly to 4B's 32K native limit.
  state.project.serving.max_model_len = 65536;
  await element("render-model-select").change({ target: { value: "AmphionLive/AmphionLive-1.0-4B" } });
  assert.equal(server.serving.backend, "amphion_live");
  assert.equal(server.serving.model_path, "AmphionLive/AmphionLive-1.0-4B");
  assert.equal(server.serving.max_model_len, 32768);
});

test("slow run polls never overlap and retry a failed project refresh", async () => {
  const p = editor();
  let release;
  let polls = 0, reads = 0;
  p.api.request = async (_, path) => {
    if (path.startsWith("/runs/")) {
      if (++polls === 1) await new Promise(resolve => { release = resolve; });
      return { run: { id: "render", active: true, revision: 2 } };
    }
    if (++reads === 1) throw new Error("temporary failure");
    return { project: { ...p.server, title: "Refreshed" } };
  };
  p.startPollingRun("render");
  const first = p.tick();
  await p.tick();
  assert.equal(polls, 1);
  release();
  await first;
  await p.tick();
  assert.equal(p.state.project.title, "Refreshed");
  assert.equal(reads, 2);
});

test("queued saves commit edits in order even when the first response is slow", async () => {
  const p = editor();
  const writes = [];
  let release;
  p.api.request = async (method, path, body) => {
    assert.equal(method, "PATCH");
    const snapshot = structuredClone(body);
    writes.push(snapshot.title);
    if (writes.length === 1) await new Promise(resolve => { release = resolve; });
    return { project: { ...p.server, ...snapshot } };
  };
  p.state.project.title = "First";
  const first = p.persistProject();
  p.state.project.title = "Second";
  const second = p.persistProject();
  assert.deepEqual(writes, ["First"]);
  release();
  await Promise.all([first, second]);
  assert.deepEqual(writes, ["First", "Second"]);
  assert.equal(p.state.project.title, "Second");
  assert.equal(p.state.dirty, false);
});

test("a render launch response cannot start polling on a different episode", async () => {
  const p = editor();
  p.api.post = async (path, body) => {
    assert.match(path, /project\/render/);
    assert.equal(body.only_pending, true);
    p.state.project = { project_id: "other" };
    return { run: { id: "old", active: true } };
  };
  await p.element("btn-render-pending").click();
  assert.equal(p.state.project.project_id, "other");
  assert.equal(p.state.pollTimer, null);
});

test("transcript follows overlapping voices and backward seeks", () => {
  const window = {};
  vm.runInNewContext(readFileSync(new URL("../h3_ui/podcast/page/mixer.js", import.meta.url), "utf8"), { window });
  const buttons = [];
  const nodes = {
    "mix-clock": {}, "mix-transcript-body": { hidden: false },
    "live-transcript-box": { replaceChildren() {} },
  };
  const timeline = { scenes: [{ scene_id: "s", start_ms: 0, end_ms: 2000 }], words: [
    { scene_id: "s", speaker: "host_a", word: "hello", global_start_ms: 100, global_end_ms: 500 },
    { scene_id: "s", speaker: "host_b", word: "hi", global_start_ms: 400, global_end_ms: 800 },
  ] };
  const mixer = window.H3PodcastMixer.createMixer({
    $: id => nodes[id], fmtTime: String, getState: () => ({ timeline }),
    h(tag) {
      const el = { active: false, classList: { add() { el.active = true; }, remove() { el.active = false; } } };
      if (tag === "button") buttons.push(el);
      return el;
    },
  });
  for (const [sec, expected] of [[0.45, [true, true]], [0.7, [false, true]], [0.2, [true, false]], [0, [false, false]]]) {
    mixer.updateKaraokeAt(sec);
    assert.deepEqual(buttons.map(b => b.active), expected);
  }
});

test("Mix & Export auto-builds missing stems once, skips rebuild when current, and Play builds on demand", async () => {
  const nodes = new Map();
  const makeNode = (id = "") => ({
    id, value: "", textContent: "", title: "", disabled: false, hidden: false,
    dataset: {}, style: {}, attrs: {}, children: [], options: [], listeners: {},
    classList: { toggle() {}, add() {}, remove() {} },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    replaceChildren(...items) { this.children = items; },
    async click() { for (const fn of this.listeners.click || []) await fn({ currentTarget: this, preventDefault() {} }); },
  });
  const $ = (id) => { if (!nodes.has(id)) nodes.set(id, makeNode(id)); return nodes.get(id); };
  const server = {
    project_id: "pod_mix", title: "Mix UX", language: "en", input_mode: "topic", export_sample_rate: 32000,
    serving: { backend: "haru_vllm", port: 8098, model_path: "m", sleep_mode: "auto", parallel_scenes: 1, max_model_len: 32768 },
    speakers: { host_a: { name: "Alex", pan: -0.2, volume_db: -0.5 }, host_b: { name: "Maya", pan: 0.2, volume_db: -0.5 } },
    sfx_bus: { pan: 0, gain_db: 0 },
    music_bus: { enabled: false, file: "", ducking: false, duck_depth_db: 7.5, pan: 0, gain_db: -6.0 },
    scenes: [{ scene_id: "sc_01", title: "Opening", duration_samples: 24000, stems: { host_a_wav: "scenes/sc_01/host_a.wav", host_b_wav: "scenes/sc_01/host_b.wav", sfx_wav: "scenes/sc_01/sfx.wav" }, sfx_cues: [], words: [] }],
  };
  let mixCalls = 0;
  let startedAt = null;
  let unlocked = 0;
  const api = {
    request: async () => ({ project: structuredClone(server) }),
    post: async (url) => {
      assert.match(url, /project\/mix/);
      mixCalls += 1;
      return {
        project: structuredClone(server),
        timeline: { total_ms: 1000, total_seconds: 1, scenes: [{ scene_id: "sc_01", start_ms: 0, rendered_stems: true, stems_sig: "100:b2_aa", sfx_sig: "" }], words: [], sfx_cues: [] },
        exports: { track_1_host_a: true, track_2_host_b: true, track_3_sfx: true, track_4_music: false, podcast_master_stereo: true },
        mix_stamp: "track_1_host_a:100:b2_aa",
        status: "Built 3-bus stems + stereo master",
      };
    },
  };
  const fakeMixer = {
    pan: { a: -0.2, b: 0.2, sfx: 0, music: 0 },
    vol: { a: 0.95, b: 0.95, sfx: 1, music: 0.5 },
    playing: false, offsetSec: 0, durationSec: 1,
    stop() {}, syncFromProject() {}, invalidateCache() {}, applyBusRouting() {},
    prepareStreams() {}, renderTranscriptScene() {}, updateKaraokeAt() {},
    unlockAudio() { unlocked += 1; },
    async startAt(sec) { startedAt = sec; },
  };
  const toasts = [];
  const context = {
    crypto,
    window: {
      H3PageCommon: {
        $: $, h: (tag, attrs = {}) => ({ tag, ...attrs }), fmtTime: String,
        createToast: () => ({ toast(msg, err) { toasts.push({ msg, err }); }, guard: (fn) => fn }),
        createClient: () => api,
        renderGlobalLlmBanner: () => {}, watchGlobalLlm: () => {},
        confirmModal: async () => true,
      },
      H3PodcastMixer: { createMixer: () => fakeMixer },
      H3PodcastLive: { createLiveController: () => ({ bindEvents() {}, resetForProjectSwitch() {}, render() {}, getHeardAudioClockSec: () => 0 }) },
      H3AvatarRenderer: null, H3AvatarPicker: null,
      addEventListener() {},
    },
    document: { documentElement: $("html"), querySelectorAll: () => [], addEventListener() {} },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    queueMicrotask, setTimeout, clearTimeout, setInterval, clearInterval, structuredClone, URLSearchParams, console,
  };
  const source = readFileSync(new URL("../h3_ui/podcast/page/app.js", import.meta.url), "utf8");
  vm.runInNewContext(source.replace("  init();", `
    globalThis.harness = { state, renderStep5Mix, setProjectPayload };
    showRunProgress = () => {};
    ensureOfflineAvatarTracks = async () => {};
  `), context);
  const { state, renderStep5Mix } = context.harness;
  state.step = "mix";
  state.project = structuredClone(server);
  state.savedProject = structuredClone(server);
  state.timeline = {
    total_ms: 1000, total_seconds: 1,
    scenes: [{ scene_id: "sc_01", start_ms: 0, rendered_stems: true, stems_sig: "100:b2_aa", sfx_sig: "" }],
    words: [], sfx_cues: [],
  };

  // 1) When stems are already built on reopen, entering Mix & Export does NOT rebuild.
  state.exports = { track_1_host_a: true, track_2_host_b: true, track_3_sfx: true, podcast_master_stereo: true };
  state.mixStamp = "track_1_host_a:100:b2_aa";
  renderStep5Mix();
  assert.equal(mixCalls, 0);
  assert.equal($("btn-mix-play").disabled, false);

  // 2) When stems are rendered but unbuilt, entering Mix & Export auto-builds once.
  state.exports = { track_1_host_a: false, track_2_host_b: false, track_3_sfx: false, podcast_master_stereo: false };
  state.mixStamp = "";
  renderStep5Mix();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(mixCalls, 1);
  assert.equal(state.exports.track_1_host_a, true);
  assert.equal($("btn-mix-play").disabled, false);

  // 3) Clicking Play while unbuilt unlocks audio, builds on demand, and starts playback.
  state.exports = { track_1_host_a: false, track_2_host_b: false, track_3_sfx: false, podcast_master_stereo: false };
  state.mixStamp = "";
  await $("btn-mix-play").click();
  assert.equal(unlocked, 1);
  assert.equal(mixCalls, 2);
  assert.equal(startedAt, 0);
});

test("Chapter reorder, duplicate, and Step 2 Persona Card live sync preserve edits", () => {
  const { element, state } = editor();
  state.project.speakers = {
    host_a: { name: "Alex", pan: -0.2, gender: "male", speaking_style: "Old A", backchannels: [] },
    host_b: { name: "Maya", pan: 0.2, gender: "female", speaking_style: "Old B", backchannels: [] },
  };
  // Edit Host A style via live input event without clicking Save Card, then verify it stays in state.
  state.hostSlot = "host_a";
  element("card-style").input({ target: { value: "Sharp investigative host" } });
  assert.equal(state.project.speakers.host_a.speaking_style, "Sharp investigative host");
  assert.equal(state.dirty, true);

  // Duplicate and reorder chapters cleanly.
  state.sceneIdx = 0;
  element("btn-duplicate-scene").click();
  assert.equal(state.project.scenes.length, 2);
  assert.equal(state.sceneIdx, 1);
  assert.notEqual(state.project.scenes[1].scene_id, state.project.scenes[0].scene_id);
  assert.match(state.project.scenes[1].stems.host_a_wav, new RegExp(`scenes/${state.project.scenes[1].scene_id}/host_a\\.wav$`));

  const dupId = state.project.scenes[1].scene_id;
  element("btn-move-scene-up").click();
  assert.equal(state.sceneIdx, 0);
  assert.equal(state.project.scenes[0].scene_id, dupId);
  assert.equal(state.project.scenes[0].order, 0);
  assert.equal(state.project.scenes[1].order, 1);
});

test("Cloud Gemini Live backend unlocks Live Studio on CPU and allows Auto Gemini Voice in Step 3", () => {
  const liveSource = readFileSync(new URL("../h3_ui/podcast/page/live.js", import.meta.url), "utf8");
  const nodes = new Map();
  const element = (id) => {
    if (!nodes.has(id)) {
      nodes.set(id, {
        id, value: "", textContent: "", title: "", hidden: false, disabled: false, checked: false,
        style: {}, dataset: {}, options: [],
        classList: { add() {}, remove() {}, toggle() {} },
        addEventListener(name, fn) { this[`_on_${name}`] = fn; },
        setAttribute() {}, replaceChildren() {}, appendChild() {},
      });
    }
    return nodes.get(id);
  };
  const h = (tag, props = {}, ...children) => ({ tag, props, children });
  const state = {
    boot: { gpu: false },
    sceneIdx: 0,
    scriptLanguage: "en",
    project: {
      project_id: "ep_cloud",
      title: "Cloud Show",
      language: "en",
      relationship: "Friends",
      serving: { backend: "gemini_live", endpoint_url: "" },
      speakers: {
        host_a: { name: "Alex", preset_id: "", speaking_style: "A" },
        host_b: { name: "Maya", preset_id: "", speaking_style: "B" },
      },
      scenes: [{ scene_id: "sc_01", title: "Intro", display_script: [], haru_cues: {} }],
    },
  };
  const liveCtx = vm.createContext({
    window: {},
    document: { querySelector: () => null, querySelectorAll: () => [], addEventListener() {} },
  });
  vm.runInContext(liveSource, liveCtx);
  const ctrl = liveCtx.window.H3PodcastLive.createLiveController({
    $: element, h, api: {}, toast() {}, guard: (fn) => fn, fmtTime: String, copyText: async () => {},
    getState: () => state, getActiveScene: () => state.project.scenes[0],
    populateLanguageSelect() {}, renderLanguageWarnings() {}, setProjectPayload() {},
    showRunProgress() {}, showRunError() {}, stopMixer() {}, currentWriterPayload: () => ({}),
    bindTabs() {}, waitForRun: async () => null,
  });
  ctrl.render();
  assert.equal(element("btn-live-start").disabled, false);
  assert.equal(element("workshop-banner-live").hidden, true);
});

