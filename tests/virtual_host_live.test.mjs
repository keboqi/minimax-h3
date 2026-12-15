import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import { backendSupportsRuntimeBeats } from "../h3_ui/avatar/page/virtual_hosts_live.js";

test("backendSupportsRuntimeBeats matches AmphionLive and Fish Realtime1-Mini only", () => {
  assert.equal(backendSupportsRuntimeBeats("amphion_live"), true);
  assert.equal(backendSupportsRuntimeBeats("fish_realtime1_mini"), true);
  assert.equal(backendSupportsRuntimeBeats("haru_vllm"), false);
  assert.equal(backendSupportsRuntimeBeats("haru_llama"), false);
  assert.equal(
    backendSupportsRuntimeBeats("custom_rt", [{ id: "custom_rt", supports_runtime_beats: true }]),
    true,
  );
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
  class FakeAudioContext {
    currentTime = 1.0;
    state = "running";
    destination = {};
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
    navigator: {},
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
});
