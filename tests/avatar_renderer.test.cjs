const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../h3_ui/virtual_hosts/avatar.js"), "utf8");
const model = (texture) => ({ ok: true, json: async () => ({
  canvas: [320, 480], layers: [{ group: "body", texture }],
}) });

function compactModel(texture, revision = "abc") {
  const form = new FormData();
  form.append("@model", JSON.stringify({ canvas: [320, 480], layers: [{ texture }] }));
  form.append(texture, new Blob([texture]), "cut");
  return new Response(form, { headers: { "X-Avatar-Revision": revision } });
}

function setup(fetch, fails = () => false, schedule = setTimeout) {
  let frame;
  const drawn = [];
  const composites = [];
  const ctx = new Proxy({
    drawImage: img => { drawn.push(img.url); composites.push(img.url); },
    clearRect: () => { drawn.length = 0; },
    createRadialGradient: () => ({ addColorStop() {} }),
    createLinearGradient: () => ({ addColorStop() {} }),
  }, { get: (obj, prop) => obj[prop] || (() => {}) });
  const canvas = { getContext: () => ctx, offsetParent: {} };
  const window = {};
  vm.runInNewContext(source, {
    window, fetch, performance, AbortSignal, DOMException, setTimeout: schedule, clearTimeout,
    createImageBitmap: async blob => ({ url: await blob.text() }),
    document: { createElement: () => canvas },
    requestAnimationFrame: cb => { frame = cb; return 1; },
    Image: class {
      set src(url) {
        this.url = url;
        if (fails(url)) this.onerror();
        else this.onload();
      }
    },
  });
  const api = window.H3PodcastAvatar;
  const preview = api.createSingleHostPreview({ canvas });
  preview.startLoop();
  let now = performance.now();
  return { api, preview, canvas, composites, draw: () => { composites.length = 0; frame(now += 80); return drawn; } };
}

test("transient texture failure retries once, permanent failure clears the old host and allows retry", async () => {
  let failures = 0;
  const { preview, draw } = setup(async url => model(url.includes("/a/") ? "a.png" : "b.png"),
    url => url.includes("b.png") && ++failures <= 3);
  await preview.setHost({ avatar_id: "a" });
  assert.match(draw()[0], /a.png/);
  await preview.setHost({ avatar_id: "b" });
  assert.equal(failures, 2);
  assert.match(preview.error.message, /b.png/);
  assert.deepEqual(draw(), []);
  await preview.setHost({ avatar_id: "b" });
  assert.equal(preview.error, null);
  assert.match(draw()[0], /b.png\?retry/);
});

test("fresh pages reuse versioned URLs and catalog changes replace the cached host", async () => {
  const requests = [];
  const open = () => setup((url, opts) => {
    requests.push([url, opts.cache]);
    return model("face.png");
  });
  const host = { avatar_id: "custom-a", asset_rev: "v1" };
  const first = open(), second = open();
  for (const page of [first, second]) {
    await page.preview.setHost(host);
    assert.match(page.draw()[0], /face.png\?v=v1$/);
  }
  assert.deepEqual(requests[0], ["/podcast/api/avatars/custom-a/model.json?v=v1", "force-cache"]);
  assert.deepEqual(requests[1], requests[0]);
  await second.preview.setHost({ ...host, asset_rev: "v2" });
  assert.match(second.draw()[0], /face.png\?v=v2$/);
});

test("Soundstage loads custom host base cuts together and shares deferred expressions with export", async () => {
  const calls = [];
  const { api } = setup(async url => {
    calls.push(url);
    const form = new FormData();
    if (!url.includes("expressions=true")) {
      form.append("@model", JSON.stringify({layers: [
        {texture: "body.png"}, {texture: "face.png"},
        {texture: "smile.png", expression: "smile"},
      ]}));
    }
    for (const name of url.includes("expressions=true") ? ["smile.png"] : ["body.png", "face.png"]) {
      form.append(name, new Blob([name]), "cut");
    }
    return new Response(form, {headers: {"X-Avatar-Revision": "abc"}});
  });
  const host = await api.loadPuppet("custom-test", "/soundstage/api", true, {assetRev: "abc"});
  assert.deepEqual([...host.textures.keys()].sort(), ["body.png", "face.png"]);
  const base = "/soundstage/api/avatars/custom-test";
  assert.deepEqual(calls, [base + "/preview?v=abc"]);
  await Promise.all([host.ensureExpressions(), host.ensureExpressions()]);
  assert.equal(host.textures.get("smile.png").url, "smile.png");
  assert.equal(calls.length, 2);
  assert.equal(calls[1], base + "/preview?expressions=true&v=abc");
});

test("a slow previous revision cannot overwrite a rebundled host", async () => {
  let finish;
  const first = new Promise(resolve => { finish = resolve; });
  const { preview, draw } = setup(url => url.includes("?v=") ? model("new.png") : first);
  const slow = preview.setHost({ avatar_id: "a" });
  await preview.setHost({ avatar_id: "a", forceReload: true });
  finish(model("old.png"));
  await slow;
  assert.match(draw()[0], /new.png/);
});

test("disabling one host during a shared request leaves the other host active", async () => {
  let finish, calls = 0;
  const { api, canvas } = setup(() => new Promise(resolve => { calls++; finish = resolve; }));
  const stage = api.createDualHostStage({ canvasA: canvas, canvasB: canvas });
  const host = { avatar_id: "a" };
  const both = stage.setHosts(host, host);
  const single = stage.setHosts({ enabled: false }, host);
  assert.equal(stage.loadingA, false);
  assert.equal(stage.loadingB, true);
  assert.equal(calls, 1);
  finish(compactModel("a.png"));
  await Promise.all([both, single]);
  assert.equal(stage.avatarIdA, "");
  assert.equal(stage.avatarIdB, "a");
  assert.equal(stage.loadingB, false);
});

test("podcast stages share compact textures while full previews stay independent across reloads", async () => {
  let calls = 0;
  const { api, canvas, preview, draw } = setup(url => {
    calls++;
    return url.includes("/preview") ? compactModel("face.png") : model("face.png");
  });
  const stage = api.createDualHostStage({ canvasA: canvas, canvasB: canvas });
  const host = { avatar_id: "host" };
  await stage.setHosts(host, host);
  const compact = await api.loadPuppet("host", "/podcast/api", true);
  assert.equal(calls, 1);
  assert.equal(compact.textures.get("face.png").url, "face.png");
  await preview.setHost(host);
  assert.match(draw()[0], /face.png$/);
  assert.equal(calls, 2);
  api.invalidatePuppet("host");
  await stage.setHosts(host, host);
  await preview.setHost(host);
  assert.equal(calls, 4);
  const fresh = await api.loadPuppet("host", "/podcast/api", true);
  assert.notEqual(fresh, compact);
  assert.equal(fresh.textures.get("face.png").url, "face.png");
});

test("paused Mix recovers failed models and uses original images when compact requests fail", async () => {
  let calls = 0;
  const states = [];
  const { api, canvas, draw } = setup(async () => {
    if (++calls === 1) throw new Error("temporary failure");
    if (calls === 2) return new Response(null, { status: 404 });
    return model("face.png");
  }, url => url.includes("size=small"), (fn, ms) => setTimeout(fn, ms === 1000 ? 0 : ms));
  const stage = api.createDualHostStage({
    canvasA: canvas, canvasB: { ...canvas },
    onLoadState: (target, id, loading, error) => {
      if (target === canvas) states.push([id, loading, error]);
    },
  });
  stage.startLoop(() => ({ mode: "offline", playing: false }));
  await stage.setHosts({ avatar_id: "a" }, { avatar_id: "a" });
  assert.equal(calls, 3);
  assert.deepEqual(states, [["a", true, null], ["a", false, null]]);
  assert.match(draw()[0], /face.png\?retry=/);
});

test("a disabled slot cannot be revived by a pending automatic retry", async () => {
  let resume;
  const { api, canvas } = setup(async () => { throw new Error("offline"); }, undefined, fn => { resume = fn; });
  const stage = api.createDualHostStage({ canvasA: canvas, canvasB: canvas });
  const pending = stage.setHosts({ avatar_id: "a" }, null);
  await new Promise(resolve => setImmediate(resolve));
  await stage.setHosts(null, null);
  resume();
  await pending;
  assert.equal(stage.avatarIdA, "");
  assert.equal(stage.loadingA, false);
  assert.equal(stage.errorA, null);
});

test("two-frame mouth uses open for a rounded vowel", async () => {
  const { api, preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    canvas: [320, 480], layers: [{ role: "mouth", frames: ["closed.png", "open.png"], visemes: ["closed", "open"] }],
  }) }));
  await preview.setHost({ avatar_id: "a" });
  assert.match(draw()[0], /closed.png/);
  api.HostRigState.prototype.step = function () { this.mouthViseme = "round"; };
  assert.match(draw()[0], /open.png/);
});

test("a single surviving vowel stays visible during speech", async () => {
  const { api, preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    layers: [{ role: "mouth", frames: ["closed.png", "round.png"], visemes: ["closed", "round"] }],
  }) }));
  await preview.setHost({ avatar_id: "a" });
  api.HostRigState.prototype.step = function () { this.mouthViseme = "half"; };
  assert.match(draw()[0], /round.png/);
});

test("opaque expressions cannot cover blink lids", async () => {
  const { api, preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    layers: [
      { role: "lid_L", texture: "lid.png" },
      { role: "expr", expression: "smile", texture: "smile.png" },
      { group: "hair_front", texture: "hair.png" },
    ],
  }) }), undefined, (fn, ms) => ms === 400 ? fn() : setTimeout(fn, ms));
  await preview.setHost({ avatar_id: "a" });
  api.HostRigState.prototype.step = function () {
    this.params.eyeLOpen = 0;
    this.expressions.smile = 1;
  };
  assert.deepEqual(draw().map(url => url.split("/").pop()), ["smile.png", "lid.png", "hair.png"]);
});

test("listeners turn inward, ignore syllable gaps and nod once after a phrase", () => {
  const { api } = setup(() => model("face.png"));
  for (const seat of [-1, 1]) {
    const rig = new api.HostRigState(seat, 1.17);
    let frame = 0;
    const listen = (frames, level) => {
      for (let i = 0; i < frames; i++) rig.step(1 / 30, frame++ / 30, {}, { mouthOpen: level });
    };
    listen(20, 0.7);
    assert.equal(rig.gazeMode, "partner");
    assert.ok(rig.params.angleX * seat < -5);
    assert.ok(rig.lean > 0.4);
    listen(4, 0);
    assert.equal(rig.nodImpulse, 0);
    listen(5, 0.4);
    listen(10, 0);
    assert.ok(rig.nodImpulse < -5);
    listen(50, 0);
    assert.ok(Math.abs(rig.nodImpulse) < 0.05);
    assert.ok(rig.lean < 0.02);
  }
});

test("speech shifts posture, laughter moves shoulders and surprise pulls back", () => {
  const { api } = setup(() => model("face.png"));
  const rig = new api.HostRigState(-1, 1.17);
  const positions = [];
  for (let i = 0; i < 90; i++) {
    const textDelta = i === 16 || i === 17 ? "哈" : i === 60 ? "!" : "";
    rig.step(1 / 30, i / 30, { mouthOpen: 0.6, textDelta }, {});
    if (i === 15) assert.ok(rig.lean > 0.8);
    if (i === 24) assert.equal(rig.exprTarget, "smile");
    if (i >= 17 && i < 43) positions.push(rig.params.moveY);
    if (i === 80) assert.ok(rig.lean < -0.7);
  }
  assert.ok(Math.max(...positions) - Math.min(...positions) > 0.005);
});

test("Mix delivers skipped word cues once to the correct host and skips seek gaps", () => {
  const { api, canvas, draw } = setup(() => model("face.png"));
  const stage = api.createDualHostStage({ canvasA: canvas, canvasB: canvas });
  const cues = [];
  api.HostRigState.prototype.step = function (dt, sec, input) {
    if (input.textDelta) cues.push([this.seat, input.textDelta]);
  };
  stage.setOfflineTrack({ fps: 30 }, [
    { speaker: "host_b", word: "？", global_start_ms: 40 },
    { speaker: "host_a", word: "!", global_start_ms: 600 },
  ]);
  let sec = 0;
  stage.startLoop(() => ({ mode: "offline", playing: true, playheadSec: sec }));
  draw();
  sec = 0.1;
  draw();
  draw();
  sec = 2;
  draw();
  assert.deepEqual(cues, [[1, "？"]]);
});

test("questions lift the inward brow and surprise contracts irises independently of speech", () => {
  const { api } = setup(() => model("face.png"));
  for (const mirrored of [false, true]) {
    const rig = new api.HostRigState(-1, 1.17);
    rig.mirrored = mirrored;
    rig.step(1 / 30, 0, { textDelta: "？" }, {});
    assert.equal(rig.params.browLY > rig.params.browRY, mirrored);
    rig.triggerReaction("surprised", 0.6);
    for (let i = 1; i < 90; i++) {
      rig.step(1 / 30, i / 30, {}, {});
      if (i === 10) assert.ok(rig.params.irisScale < 0.94);
      assert.equal(rig.mouthViseme, "closed");
    }
    assert.ok(Math.abs(rig.params.irisScale - 1) < 0.001);
    assert.ok(Math.abs(rig.params.browLY - rig.params.browRY) < 0.002);
  }
});

test("new brow cuts use both halves under expression patches", async () => {
  const { preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    layers: [
      { id: "brows", texture: "brows.png", x: 10, y: 10, w: 60, h: 8, split_x: 40 },
      { role: "expr", expression: "smile", texture: "smile.png" },
    ],
  }) }), undefined, (fn, ms) => ms === 400 ? fn() : setTimeout(fn, ms));
  await preview.setHost({ avatar_id: "a" });
  preview.triggerReaction("smile");
  draw();
  assert.deepEqual(draw().map(url => url.split("/").pop()), ["brows.png", "brows.png", "smile.png"]);
});

test("brow cuts fade out cleanly under expressions that redraw brows", async () => {
  const { preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    layers: [
      { id: "brows", texture: "brows.png", x: 10, y: 40, w: 60, h: 12, split_x: 40 },
      { role: "expr", expression: "surprised", texture: "surprised.png", x: 5, y: 30, w: 80, h: 60, covers_brows: true },
    ],
  }) }), undefined, (fn, ms) => ms === 400 ? fn() : setTimeout(fn, ms));
  await preview.setHost({ avatar_id: "a" });
  preview.triggerReaction("surprised", 3.0);
  let last = [];
  for (let i = 0; i < 12; i++) last = draw();
  // Once surprised reaches peak alpha, resting brows.png is hidden so no double eyebrow appears
  assert.deepEqual(last.map(url => url.split("/").pop()), ["surprised.png"]);
});

test("a smile keeps neutral brows visible while expression textures are pending", async () => {
  const { preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    layers: [
      { id: "brows", texture: "brows.png" },
      { role: "expr", expression: "smile", texture: "smile.png" },
    ],
  }) }), undefined, (fn, ms) => ms === 400 ? 0 : setTimeout(fn, ms));
  await preview.setHost({ avatar_id: "a" });
  preview.triggerReaction("smile");
  draw();
  assert.match(draw()[0], /brows.png/);
});

test("separate expression eyes are composited above the face patch and below hair", async () => {
  const { preview, draw, composites } = setup(async () => ({ ok: true, json: async () => ({
    layers: [
      { role: "eye_L", texture: "eye.png", w: 50, h: 40 },
      { role: "expr", expression: "smile", texture: "smile.png" },
      { role: "expr_eye_L", expression: "smile", texture: "happy.png", w: 50, h: 40 },
      { group: "hair_front", texture: "hair.png" },
    ],
  }) }), undefined, (fn, ms) => ms === 400 ? fn() : setTimeout(fn, ms));
  await preview.setHost({ avatar_id: "a" });
  preview.triggerReaction("smile");
  draw();
  draw();
  assert.deepEqual(composites.filter(Boolean).map(url => url.split("/").pop()), ["smile.png", "happy.png", "hair.png"]);
});

test("catalog merges concurrent reads and keeps a newer mutation over a late list", async () => {
  let finish, calls = 0;
  const { api } = setup(() => new Promise(resolve => { calls++; finish = resolve; }));
  const hosts = api.createCatalog("/avatar/api");
  const first = hosts.loadCatalog(), second = hosts.loadCatalog(true);
  const custom = { id: "custom-cat", name: "Nori", source: "custom", style: "anime", asset_rev: "v2" };
  hosts.setCatalog([custom]);
  finish({ ok: true, json: async () => ({ avatars: [] }) });
  await Promise.all([first, second]);
  assert.equal(calls, 1);
  assert.equal(hosts.findAvatar(custom.id), custom);
  assert.equal(hosts.filterHosts("custom", "NOR")[0], custom);
  assert.equal(hosts.filterHosts("chibi", "").length, 0);
  assert.equal(hosts.thumbUrl(custom.id), "/avatar/api/avatars/custom-cat/thumb?v=v2");
});

test("compact previews share a request per API and recover a stale revision once", async () => {
  const urls = [];
  const { api } = setup(url => {
    urls.push(url);
    return url.endsWith("?v=old") ? new Response(null, {status: 409}) : compactModel("face.png");
  });
  const load = base => api.loadPuppet("abc", base, true, { assetRev: "old" });
  const [a, b] = await Promise.all([load("/avatar/api"), load("/avatar/api")]);
  assert.equal(a, b);
  assert.notEqual(await load("/podcast/api"), a);
  assert.deepEqual(urls, ["/avatar/api/avatars/abc/preview?v=old", "/avatar/api/avatars/abc/preview",
    "/podcast/api/avatars/abc/preview?v=old", "/podcast/api/avatars/abc/preview"]);
});

test("MultiPendulumChain and Bezier primitives produce smooth coupled lag and boundary accuracy", () => {
  const { api } = setup(() => model("face.png"));
  assert.equal(api.evalBezier1D(0, 2, 5, 8, 11), 2);
  assert.equal(api.evalBezier1D(1, 2, 5, 8, 11), 11);
  assert.ok(Math.abs(api.evalBezier1D(0.5, 0, 1, 1, 0) - 0.75) < 1e-6);

  const dx = new Float32Array(16).fill(4);
  const dy = new Float32Array(16).fill(-3);
  const out = new Float32Array(2);
  api.evalCubicWarpDeltaInto(0.35, 0.7, dx, dy, out);
  assert.ok(Math.abs(out[0] - 4) < 1e-5);
  assert.ok(Math.abs(out[1] - (-3)) < 1e-5);

  const chain = new api.MultiPendulumChain([
    { length: 0.9, reaction: 1.0, damping: 5.0, stiffness: 45, scale: 1.0 },
    { length: 1.3, reaction: 1.2, damping: 4.0, stiffness: 32, scale: 1.1 },
  ]);
  const res = new Float32Array(2);
  for (let i = 0; i < 12; i++) chain.stepInto(1 / 60, 0.4, 2.5, res);
  assert.ok(Math.abs(res[0]) > 0.05);
  assert.ok(Math.abs(res[1]) > 0.05);
});

test("procedural expressions drive cheek blush, brow angle and multi-stage hair physics", () => {
  const { api } = setup(() => model("face.png"));
  const rig = new api.HostRigState(-1, 1.5);
  rig.triggerReaction("shy", 1.5);
  for (let i = 0; i < 20; i++) rig.step(1 / 30, i / 30, {}, {});
  assert.ok(rig.params.cheekBlush > 0.6);
  assert.ok(rig.params.cheekPuff > 0.2);

  rig.triggerReaction("angry", 1.5);
  for (let i = 20; i < 50; i++) rig.step(1 / 30, i / 30, { mouthOpen: 0.5, vowel: -0.8 }, {});
  assert.ok(rig.params.browLAngle < -0.35);
  assert.ok(rig.params.browRAngle < -0.35);
  assert.ok(rig.params.mouthFunnel > 0.4);
  assert.ok(rig.params.eyeLOpen < 0.9);
});

test("procedural angry/sad/shy draw visible brows-over-bangs and face effects on Canvas2D", async () => {
  const { preview, draw } = setup(async () => ({ ok: true, json: async () => ({
    canvas: [320, 480],
    anchors: { head: { cx: 160, cy: 140, rx: 70, ry: 85 } },
    layers: [
      { id: "face", texture: "face.png", x: 90, y: 60, w: 140, h: 160 },
      { id: "eye_L", role: "eye_L", texture: "eyeL.png", x: 110, y: 120, w: 32, h: 24 },
      { id: "eye_R", role: "eye_R", texture: "eyeR.png", x: 178, y: 120, w: 32, h: 24 },
      { id: "brows", texture: "brows.png", x: 108, y: 100, w: 104, h: 14, split_x: 160 },
      { id: "front_hair", group: "hair_front", texture: "hair.png", x: 80, y: 40, w: 160, h: 120 },
    ],
  }) }));
  await preview.setHost({ avatar_id: "compact-host" });
  preview.triggerReaction("angry", 2.0);
  let last = [];
  for (let i = 0; i < 6; i++) last = draw();
  const names = last.filter(Boolean).map(u => u.split("/").pop());
  // Brows must draw both underneath AND as a translucent over-bangs pass after front_hair
  assert.ok(names.lastIndexOf("brows.png") > names.indexOf("hair.png"));
});

test("detectTextReaction and HostRigState auto-drive all 5 emotions from stage cues and dialogue", () => {
  const { api } = setup(() => model("face.png"));
  assert.equal(api.detectTextReaction("Look at the voltmeter", { cues: "[quietly amazed]" }).expr, "surprised");
  assert.equal(api.detectTextReaction("You knew?", { cues: "[turning on him, accusing]" }).expr, "angry");
  assert.equal(api.detectTextReaction("You knew?", { cues: "[turning on him, accusing]" }).question, true);
  assert.equal(api.detectTextReaction("We had no choice.", { cues: "[heavy with regret] [sighs]" }).expr, "sad");
  assert.equal(api.detectTextReaction("这回走得正好。", { cues: "[softly, smiling to him]" }).expr, "smile");
  assert.equal(api.detectTextReaction("真不好意思啦").expr, "shy");

  // Streaming text chunks into HostRigState drives shy, angry, and sad automatically during speech
  const rig = new api.HostRigState(-1, 1.5);
  rig.step(1 / 30, 0.0, { mouthOpen: 0.5, textDelta: "真不好" }, {});
  rig.step(1 / 30, 0.04, { mouthOpen: 0.5, textDelta: "意思" }, {});
  assert.equal(rig.exprTarget, "shy");
  for (let i = 2; i < 16; i++) rig.step(1 / 30, i / 30, { mouthOpen: 0.4 }, {});
  assert.ok(rig.params.cheekBlush > 0.4);
  assert.ok(rig.params.cheekPuff > 0.15);

  rig.step(1 / 30, 1.6, { mouthOpen: 0.6, textDelta: "[furious] Stop!" }, {});
  assert.equal(rig.exprTarget, "angry");
  rig.step(1 / 30, 2.2, { mouthOpen: 0.3, textDelta: "[sighs] I'm so sorry." }, {});
  assert.equal(rig.exprTarget, "sad");
});

test("Next-Gen WebGL2 mesh puppet uses hardware stencil + bangs shadow and falls back cleanly on Canvas2D", async () => {
  const meshModel = {
    format: "baocut-puppet",
    version: 2,
    rig_type: "mesh_webgl2",
    canvas: [512, 768],
    anchors: { head: { cx: 256, cy: 200, rx: 90, ry: 110 }, neck_y: 310, chest: { cx: 256, cy: 520, rx: 120, ry: 80 } },
    rig: { pipeline: "nextgen", bangs_shadow: { alpha: 0.14, offset_y: 7 } },
    layers: [
      { id: "back_hair", role: "back_hair", group: "hair", texture: "textures/back_hair.png", x: 100, y: 60, w: 312, h: 420, mesh: [8, 8] },
      { id: "body_inner", role: "body_inner", group: "body", texture: "textures/body_inner.png", x: 110, y: 280, w: 292, h: 480, mesh: [8, 16] },
      { id: "face_base", role: "face_base", group: "head", texture: "textures/face_base.png", x: 166, y: 90, w: 180, h: 220, mesh: [8, 8] },
      { id: "eye_L_sclera", role: "eye_L_sclera", group: "face", texture: "textures/eye_L_sclera.png", x: 270, y: 170, w: 36, h: 22, mesh: [4, 2] },
      { id: "eye_L_iris", role: "eye_L_iris", group: "face", texture: "textures/eye_L_iris.png", x: 278, y: 171, w: 20, h: 20, mesh: [4, 4], clip_by: "eye_L_sclera" },
      { id: "mouth_closed", role: "mouth_closed", group: "face", texture: "textures/mouth_closed.png", x: 236, y: 256, w: 40, h: 12, mesh: [4, 2] },
      { id: "brow_L", role: "brow_L", group: "face", texture: "textures/brow_L.png", x: 268, y: 152, w: 40, h: 10, mesh: [4, 2] },
      { id: "hair_bangs", role: "hair_bangs", group: "hair", texture: "textures/hair_bangs.png", x: 150, y: 70, w: 212, h: 110, mesh: [6, 6] },
    ],
  };

  // 1) Canvas2D graceful fallback when WebGL2 context is unavailable (standard test harness)
  const { api, preview, draw } = setup(async () => ({ ok: true, json: async () => meshModel }));
  await preview.setHost({ avatar_id: "custom-nextgen" });
  const drawn2d = draw().map(u => u.split("/").pop());
  assert.ok(drawn2d.includes("face_base.png"));
  assert.ok(drawn2d.includes("hair_bangs.png"));
  assert.ok(api.isMeshPuppet(await api.loadPuppet("custom-nextgen", "/podcast/api", false)));

  // 2) WebGL2 hardware path with mock GL2 context verifying stencil masking + shadow mode (u_mode == 3)
  let glDrawCalls = 0;
  let stencilUses = 0;
  let shadowModes = 0;
  let premulUploads = 0;
  let fragSrc = "";
  let blitted = false;
  const glMock = new Proxy({
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4,
    STENCIL_TEST: 5, EQUAL: 6, ALWAYS: 7, UNPACK_PREMULTIPLY_ALPHA_WEBGL: 8,
    createShader: (type) => ({ type }),
    shaderSource: (sh, src) => { if (sh.type === 2) fragSrc = src; },
    getShaderParameter: () => true,
    createProgram: () => ({}),
    getProgramParameter: () => true,
    getAttribLocation: () => 0,
    getUniformLocation: (_, name) => name,
    createTexture: () => ({}),
    pixelStorei: (pname, val) => { if (pname === 8 && val === true) premulUploads++; },
    createBuffer: () => ({}),
    createVertexArray: () => ({}),
    uniform1i: (loc, v) => { if (loc === "u_mode" && v === 3) shadowModes++; },
    stencilFunc: (fn) => { if (fn === 6) stencilUses++; },
    drawElements: () => { glDrawCalls++; },
  }, { get: (o, k) => (k in o ? o[k] : () => {}) });

  const ctx2d = new Proxy({
    drawImage: (src) => { if (src && src._isGlCanvas) blitted = true; },
    createRadialGradient: () => ({ addColorStop() {} }),
  }, { get: (o, k) => (k in o ? o[k] : () => {}) });

  const stageCanvas = { getContext: (type) => (type === "2d" ? ctx2d : null), offsetParent: {} };
  const windowObj = {};
  vm.runInNewContext(source, {
    window: windowObj,
    fetch: async () => ({ ok: true, json: async () => meshModel }),
    performance, AbortSignal, DOMException, setTimeout, clearTimeout,
    document: {
      createElement: () => ({
        _isGlCanvas: true,
        width: 0,
        height: 0,
        getContext: (type) => (type === "webgl2" ? glMock : ctx2d),
      }),
    },
    requestAnimationFrame: () => 1,
    Image: class { set src(u) { this.url = u; this.onload(); } },
  });
  const glApi = windowObj.H3PodcastAvatar;
  const puppet = await glApi.loadPuppet("custom-ng-gl", "/podcast/api", false);
  const renderer = new glApi.PuppetCanvasRenderer(stageCanvas);
  const rig = new glApi.HostRigState(-1, 1.0);
  assert.equal(rig.params.irisScale, 1, "irises must render before the first physics step");
  rig.step(1 / 30, 0.1, {}, {});
  renderer.setPuppet(puppet);
  renderer.render(rig);
  assert.ok(glDrawCalls >= 8);
  assert.ok(stencilUses >= 2);
  assert.ok(shadowModes >= 1);
  assert.ok(premulUploads >= 8);
  assert.match(fragSrc, /outColor\s*=\s*c\s*\*\s*u_opacity/);
  assert.equal(blitted, true);
});
