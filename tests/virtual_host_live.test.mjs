import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  backendSupportsRuntimeBeats,
  backendSupportsVision,
  initVirtualHostLive,
} from "../h3_ui/avatar/page/virtual_hosts_live.js";

test("Virtual Host flushes partial mic packets before release and ignores stopped calls", async (t) => {
  const sent = [];
  let socket;
  let stopped = 0;
  const stream = { getTracks: () => [{ stop() { stopped++; } }] };
  const processor = { connect() {}, disconnect() {} };
  class AudioContext {
    sampleRate = 24000;
    createGain() { return { gain: {}, connect() {} }; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return processor; }
    async close() {}
  }
  class Socket {
    static OPEN = 1;
    readyState = 1;
    constructor() { socket = this; }
    send(data) { sent.push(data); }
    close() { this.readyState = 3; }
  }
  const button = () => ({
    classList: { toggle() {} },
    addEventListener(event, fn) { this[event] = fn; },
  });
  const start = button();
  const ptt = button();
  const buttons = { "btn-vh-live-start": start, "btn-vh-live-ptt": ptt };
  for (const [key, value] of Object.entries({
    window: { AudioContext, location: { protocol: "http:", host: "localhost" } },
    document: { getElementById: (id) => buttons[id] },
    localStorage: { getItem: () => JSON.stringify({ vadMode: "ptt" }) },
    navigator: { mediaDevices: { getUserMedia: async () => stream } },
    WebSocket: Socket,
  })) {
    const old = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (old) Object.defineProperty(globalThis, key, old);
      else delete globalThis[key];
    });
  }
  const ctrl = initVirtualHostLive({
    req: async () => ({ ready: true }),
    getSelectedHost: () => ({ id: "a", name: "Alex" }),
    isGpu: () => true,
    toast(message, error) { if (error) assert.fail(message); },
  });
  ctrl.init();
  await start.click();
  socket.onopen();
  await Promise.resolve();
  ptt.pointerdown({ preventDefault() {} });
  processor.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(128).fill(0.5) } });
  assert.equal(sent.length, 1);
  ptt.pointerup();
  assert.equal(sent[1].byteLength, 256);
  assert.equal(JSON.parse(sent[2]).type, "user_turn_end");
  ctrl.stopCall(true);
  assert.equal(stopped, 1);

  await start.click();
  socket.onopen();
  ctrl.stopCall(true);
  await Promise.resolve();
  assert.equal(stopped, 2);
});

test("backendSupportsRuntimeBeats and backendSupportsVision match backend capabilities", () => {
  assert.equal(backendSupportsRuntimeBeats("amphion_live"), true);
  assert.equal(backendSupportsRuntimeBeats("fish_realtime1_mini"), true);
  assert.equal(backendSupportsRuntimeBeats("gemini_live"), true);
  assert.equal(backendSupportsRuntimeBeats("gemini_live_duplex"), false);
  assert.equal(backendSupportsRuntimeBeats("haru_vllm"), false);
  assert.equal(backendSupportsRuntimeBeats("haru_llama"), false);
  assert.equal(
    backendSupportsRuntimeBeats("custom_rt", [{ id: "custom_rt", supports_runtime_beats: true }]),
    true,
  );
  assert.equal(backendSupportsVision("gemini_live"), true);
  assert.equal(backendSupportsVision("gemini_live_duplex"), true);
  assert.equal(backendSupportsVision("amphion_live"), false);
  assert.equal(backendSupportsVision("haru_vllm"), false);
});

test("Virtual Host See option gates on selected backend and reacts to camera status", async (t) => {
  const sent = [];
  let socket;
  let videoTrack;
  let camStopped = 0;
  const makeEl = (extra = {}) => ({
    hidden: false,
    disabled: false,
    textContent: "",
    className: "",
    title: "",
    value: "",
    attrs: {},
    classList: { toggle() {} },
    setAttribute(k, v) { this.attrs[k] = v; },
    replaceChildren() {},
    addEventListener(ev, fn) { this[ev] = fn; },
    ...extra,
  });
  const els = {
    "btn-vh-live-start": makeEl(),
    "btn-vh-live-camera": makeEl(),
    "vh-live-camera-status": makeEl(),
    "vh-live-camera-box": makeEl({ hidden: true }),
    "vh-live-camera-hint": makeEl(),
    "vh-live-camera-preview": makeEl({ videoWidth: 640, videoHeight: 480, play: async () => {} }),
    "vh-live-backend": makeEl(),
    "vh-live-backend-caps": makeEl(),
  };
  class AudioContext {
    sampleRate = 24000;
    createGain() { return { gain: {}, connect() {} }; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return { connect() {}, disconnect() {} }; }
    async close() {}
  }
  class Socket {
    static OPEN = 1;
    readyState = 1;
    constructor() { socket = this; }
    send(data) { sent.push(data); }
    close() { this.readyState = 3; }
  }
  for (const [key, value] of Object.entries({
    window: { AudioContext, location: { protocol: "http:", host: "localhost" } },
    document: {
      getElementById: (id) => els[id] || null,
      createElement: (tag) => {
        if (tag === "canvas") {
          return {
            width: 0,
            height: 0,
            getContext: () => ({ drawImage() {} }),
            toDataURL: () => "data:image/jpeg;base64,RkFLRV9KUEVH",
          };
        }
        return makeEl();
      },
    },
    localStorage: { getItem: () => JSON.stringify({ backend: "amphion_live" }), setItem() {} },
    navigator: {
      mediaDevices: {
        getUserMedia: async (constraints) => {
          if (constraints.video) {
            videoTrack = { stop() { camStopped++; }, onended: null };
            return { getTracks: () => [videoTrack], getVideoTracks: () => [videoTrack] };
          }
          return { getTracks: () => [{ stop() {} }] };
        },
      },
    },
    WebSocket: Socket,
  })) {
    const old = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (old) Object.defineProperty(globalThis, key, old);
      else delete globalThis[key];
    });
  }

  const ctrl = initVirtualHostLive({
    req: async (method, url) => {
      if (url.startsWith("/virtual-hosts/live/config")) {
        return {
          backends: [
            { id: "amphion_live", label: "Amphion", short: "Amphion", supports_runtime_beats: true, supports_vision: false, is_cloud: false },
            { id: "gemini_live", label: "Gemini Live 1", short: "Gemini Live 1", supports_runtime_beats: true, supports_vision: true, is_cloud: true },
          ],
          models_by_backend: {
            amphion_live: [{ id: "AmphionLive/AmphionLive-1.0-9B", label: "9B" }],
            gemini_live: [{ id: "gemini-live-1", label: "Gemini Live 1" }],
          },
          gemini_live_voices: [{ id: "Puck", label: "Puck" }],
          speakers: [],
          personas: [],
          languages: [],
          vram: { haru_state: "warm", api_key_ready: true },
        };
      }
      return { ready: true };
    },
    getSelectedHost: () => ({ id: "rin", name: "Rin" }),
    isGpu: () => false,
    toast() {},
  });
  ctrl.init();
  ctrl.setViewMode("live");
  await new Promise((r) => setTimeout(r, 10));

  // On non-vision backend (amphion_live), See button is disabled and status is Vision: N/A.
  assert.equal(els["btn-vh-live-camera"].disabled, true);
  assert.equal(els["vh-live-camera-status"].textContent, "Vision: N/A");

  // Switch to gemini_live -> See button becomes enabled.
  await els["vh-live-backend"].change({ target: { value: "gemini_live" } });
  assert.equal(els["btn-vh-live-camera"].disabled, false);
  assert.equal(els["vh-live-camera-status"].textContent, "Camera Off");

  // Toggle See On -> camera starts and status becomes Camera Ready.
  await els["btn-vh-live-camera"].click();
  assert.equal(els["vh-live-camera-status"].textContent, "Camera Ready");
  assert.equal(els["vh-live-camera-box"].hidden, false);

  // Start call on CPU-only mode -> sends see_enabled: true and streams JPEG frame.
  await els["btn-vh-live-start"].click();
  socket.onopen();
  await new Promise((r) => setTimeout(r, 10));
  const startMsg = JSON.parse(sent[0]);
  assert.equal(startMsg.type, "start");
  assert.equal(startMsg.see_enabled, true);

  socket.onmessage({ data: JSON.stringify({ type: "ready", session_id: "s1", host_name: "Rin", backend_label: "Gemini Live 1", supports_runtime_beats: true, supports_vision: true, vision_active: true }) });
  assert.equal(els["vh-live-camera-status"].textContent, "Seeing · 1 FPS");
  const parsedSent = sent.filter((s) => typeof s === "string").map((s) => JSON.parse(s));
  assert.ok(parsedSent.some((m) => m.type === "video_frame" && m.data === "RkFLRV9KUEVH"));

  // Simulate camera disconnect mid-call -> status updates to Camera Lost and notifies server.
  videoTrack.onended();
  assert.equal(els["vh-live-camera-status"].textContent, "Camera Lost");
  const afterDrop = sent.filter((s) => typeof s === "string").map((s) => JSON.parse(s));
  assert.ok(afterDrop.some((m) => m.type === "vision_state" && m.enabled === false));
  ctrl.stopCall(true);
  assert.ok(camStopped >= 1);
});

test("createSingleHostPreview live mode buffers 30 Hz visemes and responds to barge-in & user voice", () => {
  const src = fs.readFileSync(path.resolve("h3_ui/virtual_hosts/avatar.js"), "utf8");
  const rafQueue = [];
  const ctx2d = {
    clearRect() {},
    save() {},
    restore() {},
    translate() {},
    scale() {},
    rotate() {},
    drawImage() {},
    beginPath() {},
    arc() {},
    fill() {},
    stroke() {},
    setTransform() {},
  };
  const canvas = {
    width: 384,
    height: 576,
    clientWidth: 384,
    clientHeight: 576,
    offsetParent: {},
    getContext: () => ctx2d,
  };
  const sandbox = {
    window: {
      devicePixelRatio: 1,
      matchMedia: () => ({ matches: false }),
    },
    document: { createElement: () => canvas },
    performance: { now: () => 100 },
    requestAnimationFrame: (fn) => {
      rafQueue.push(fn);
      return rafQueue.length;
    },
    cancelAnimationFrame() {},
    console,
    Math,
    Date,
    Map,
    Set,
    Array,
    Number,
    String,
    Boolean,
    Float32Array,
    Uint8Array,
    JSON,
    setTimeout,
    clearTimeout,
  };
  vm.runInNewContext(src, sandbox);

  const states = [];
  const pv = sandbox.window.H3PodcastAvatar.createSingleHostPreview({
    canvas,
    onStateChange: (playing, mode) => states.push([playing, mode]),
  });

  pv.startLive(() => 0.20);
  assert.equal(pv.playing, true);
  assert.equal(pv.mode, "live");
  assert.deepEqual(states.at(-1), [true, "live"]);

  pv.pushLiveFrame({
    elapsed_s: 0.25,
    env: [0.2, 0.5, 0.8, 0.4],
    vis: [0.1, 0.4, -0.5, 0.0],
    rms: 0.15,
    user_rms: 0.08,
    text: "Haha really?!",
  });
  assert.equal(pv.liveBuf.length, 4);

  pv.setLivePartnerLevel(0.12);
  assert.ok(pv.livePartnerOpen > 0.3);

  pv.clearLiveBuffer();
  assert.equal(pv.liveBuf.length, 0);

  pv.stopLive();
  assert.equal(pv.playing, false);
  assert.equal(pv.mode, "idle");
});

test("Podcast Live Studio controller supports Play Host A / B interactive co-host mode and barge-in", async () => {
  const src = fs.readFileSync(path.resolve("h3_ui/podcast/page/live.js"), "utf8");
  const nodes = new Map();
  const makeEl = (id, extra = {}) => ({
    id,
    value: "",
    textContent: "",
    hidden: false,
    disabled: false,
    checked: true,
    dataset: {},
    style: {},
    options: [],
    listeners: {},
    attrs: {},
    classList: {
      set: new Set(),
      add(c) { this.set.add(c); },
      remove(c) { this.set.delete(c); },
      toggle(c, v) { if (v) this.set.add(c); else this.set.delete(c); },
    },
    setAttribute(k, v) { this.attrs[k] = v; },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(type, fn) {
      if (!this.listeners[type]) this.listeners[type] = [];
      this.listeners[type].push(fn);
    },
    click() { (this.listeners.click || []).forEach((fn) => fn({ currentTarget: this })); },
    replaceChildren() {},
    appendChild() {},
    ...extra,
  });
  const $ = (id) => {
    if (!nodes.has(id)) nodes.set(id, makeEl(id));
    return nodes.get(id);
  };

  const roleButtons = [
    makeEl("role-ai", { dataset: { role: "" } }),
    makeEl("role-a", { dataset: { role: "host_a" } }),
    makeEl("role-b", { dataset: { role: "host_b" } }),
  ];
  const vadButtons = [
    makeEl("vad-auto", { dataset: { vad: "auto" } }),
    makeEl("vad-ptt", { dataset: { vad: "ptt" } }),
  ];

  const sentWs = [];
  let activeWs = null;
  class FakeWebSocket {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.OPEN;
      activeWs = this;
    }
    send(data) { sentWs.push(data); }
    close() { this.readyState = 3; }
  }

  let stoppedSources = 0;
  let stoppedTracks = 0;
  let resumeMic;
  let micRequested = false;
  class FakeAudioContext {
    currentTime = 1.0;
    state = micRequested ? "suspended" : "running";
    destination = {};
    resume() {
      return new Promise((resolve) => { resumeMic = resolve; });
    }
    createGain() { return { gain: { value: 1 }, connect() { return this; } }; }
    createStereoPanner() { return { pan: { value: 0 }, connect() { return this; } }; }
    createBuffer(_ch, len) {
      const data = new Float32Array(len);
      return { getChannelData: () => data };
    }
    createBufferSource() {
      return {
        buffer: null,
        connect() {},
        start() {},
        stop() { stoppedSources += 1; },
      };
    }
    close() { return Promise.resolve(); }
  }

  const prepareCalls = [];
  const sandbox = {
    window: {
      location: { protocol: "http:", host: "127.0.0.1:8000" },
      AudioContext: FakeAudioContext,
    },
    document: {
      querySelector: () => null,
      querySelectorAll: (sel) => {
        if (sel === "#live-human-role-seg button") return roleButtons;
        if (sel === "#live-vad-seg button") return vadButtons;
        return [];
      },
      addEventListener() {},
    },
    navigator: {
      mediaDevices: {
        async getUserMedia() {
          micRequested = true;
          return { getTracks: () => [{ stop() { stoppedTracks++; } }] };
        },
      },
    },
    WebSocket: FakeWebSocket,
    atob: (s) => Buffer.from(s, "base64").toString("binary"),
    Set,
    Map,
    Float32Array,
    Int16Array,
    Uint8Array,
    ArrayBuffer,
    JSON,
    Number,
    String,
    Boolean,
    Math,
    console,
  };
  vm.runInNewContext(src, sandbox);

  const state = {
    boot: { gpu: true },
    project: {
      project_id: "ep_cohost",
      title: "Co-Host Show",
      language: "en",
      serving: { backend: "amphion_live" },
      speakers: {
        host_a: { name: "Alex", speaking_style: "Host A style" },
        host_b: { name: "Maya", speaking_style: "Host B style" },
      },
      scenes: [],
    },
  };
  let liveCleared = 0;
  const ctrl = sandbox.window.H3PodcastLive.createLiveController({
    $,
    h: (tag, props = {}, ...children) => ({ tag, props, children }),
    api: {
      async post(pathArg, body) {
        prepareCalls.push([pathArg, body]);
        return { ready: true };
      },
      async request() { return {}; },
    },
    toast() {},
    guard: (fn) => fn,
    fmtTime: (ms) => String(ms),
    copyText: async () => {},
    getState: () => state,
    getActiveScene: () => null,
    populateLanguageSelect() {},
    renderLanguageWarnings() {},
    setProjectPayload() {},
    showRunProgress() {},
    showRunError() {},
    stopMixer() {},
    currentWriterPayload: () => ({}),
    bindTabs() {},
    waitForRun: async () => {},
    avatarStage: {
      pushLiveFrame() {},
      clearLiveBuffer() { liveCleared += 1; },
      triggerReaction() {},
    },
  });

  ctrl.bindEvents();
  ctrl.render();
  assert.equal($("live-cohost-bar").hidden, true);
  assert.equal($("btn-live-start").textContent, "Go Live");

  // Switch to Play Host A
  roleButtons[1].click();
  assert.equal(ctrl.humanRole, "host_a");
  assert.equal($("live-cohost-bar").hidden, false);
  assert.equal($("btn-live-start").textContent, "Talk Live");
  assert.equal($("live-name-a").textContent, "YOU · Alex");
  assert.equal($("live-name-b").textContent, "AI · Maya");

  // Start interactive call
  await $("btn-live-start").listeners.click[0]();
  assert.equal(prepareCalls.length, 1);
  assert.equal(prepareCalls[0][1].human_role, "host_a");

  assert.ok(activeWs);
  activeWs.onopen();
  await new Promise(setImmediate);
  assert.equal(typeof resumeMic, "function");
  const startMsg = JSON.parse(sentWs[0]);
  assert.equal(startMsg.type, "start");
  assert.equal(startMsg.human_role, "host_a");
  assert.equal(startMsg.audio_transport, "pcm16");

  // Send typed line as Host A
  $("live-user-chat-input").value = "Hey Maya, what do you think?";
  $("btn-live-user-send").click();
  assert.deepEqual(JSON.parse(sentWs[1]), { type: "user_text", text: "Hey Maya, what do you think?" });

  // Receive audio frame then barge-in flush
  const pcmB64 = Buffer.alloc(1600).toString("base64");
  activeWs.onmessage({
    data: JSON.stringify({
      type: "frame",
      elapsed_s: 0.2,
      audio_a: pcmB64,
      audio_b: pcmB64,
      rms_a: 0.0,
      rms_b: 0.1,
    }),
  });
  assert.equal(ctrl.activePcmSources.size, 2);

  activeWs.onmessage({ data: JSON.stringify({ type: "barge_in", elapsed_s: 0.3 }) });
  assert.equal(ctrl.activePcmSources.size, 0);
  assert.equal(stoppedSources, 2);
  assert.ok(liveCleared >= 2);

  ctrl.stopSession();
  assert.equal(stoppedTracks, 1);
  resumeMic();
});

test("Virtual Host Live 3-zone view toggles transcript column and 3-tab director console", (t) => {
  const makeNode = (id, extra = {}) => ({
    id,
    hidden: false,
    textContent: "",
    dataset: {},
    attrs: {},
    children: [],
    listeners: {},
    classList: {
      set: new Set(),
      toggle(c, v) { if (v) this.set.add(c); else this.set.delete(c); },
    },
    setAttribute(k, v) { this.attrs[k] = v; },
    querySelectorAll() { return []; },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    click() { (this.listeners.click || []).forEach((fn) => fn({ currentTarget: this })); },
    replaceChildren(...ch) { this.children = ch; },
    append(...ch) { this.children.push(...ch); },
    ...extra,
  });

  const nodes = new Map();
  const get = (id) => {
    if (!nodes.has(id)) nodes.set(id, makeNode(id));
    return nodes.get(id);
  };
  const tabBtns = ["cues", "persona", "engine"].map((name) =>
    makeNode(`tab-${name}`, { dataset: { consoleTab: name } }),
  );
  nodes.set("vh-live-console-tabs", makeNode("vh-live-console-tabs", {
    querySelectorAll: () => tabBtns,
  }));

  const stored = new Map();
  for (const [key, value] of Object.entries({
    document: {
      getElementById: (id) => get(id),
      querySelectorAll: () => [],
      createElement: (tag) => makeNode(tag),
      addEventListener() {},
    },
    localStorage: {
      getItem: (k) => stored.get(k) ?? null,
      setItem: (k, v) => stored.set(k, v),
    },
  })) {
    const old = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (old) Object.defineProperty(globalThis, key, old);
      else delete globalThis[key];
    });
  }

  const ctrl = initVirtualHostLive({
    req: async () => ({ backends: [], models_by_backend: {}, speakers: [], personas: [], languages: [] }),
    getSelectedHost: () => ({ id: "host-rin", name: "Rin", style: "anime" }),
    getCatalog: () => [{ id: "host-rin", name: "Rin", style: "anime" }],
    isGpu: () => true,
  });
  ctrl.init();

  ctrl.setViewMode("live");
  assert.equal(get("vh-library-col").hidden, true);
  assert.equal(get("vh-live-transcript-col").hidden, false);
  assert.equal(get("vh-live-console-col").hidden, false);
  assert.equal(get("vh-console-panel-cues").hidden, false);
  assert.equal(get("vh-console-panel-persona").hidden, true);
  assert.equal(get("vh-console-panel-engine").hidden, true);

  tabBtns[1].click();
  assert.equal(get("vh-console-panel-cues").hidden, true);
  assert.equal(get("vh-console-panel-persona").hidden, false);
  assert.equal(tabBtns[1].attrs["aria-selected"], "true");

  tabBtns[2].click();
  assert.equal(get("vh-console-panel-persona").hidden, true);
  assert.equal(get("vh-console-panel-engine").hidden, false);

  get("btn-vh-live-clear-transcript").click();
  assert.equal(get("vh-live-turn-count").textContent, "0 turns");

  ctrl.setViewMode("library");
  assert.equal(get("vh-library-col").hidden, false);
  assert.equal(get("vh-live-transcript-col").hidden, true);
  assert.equal(get("vh-live-console-col").hidden, true);
});
