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
