const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../h3_ui/podcast/page/avatar.js"), "utf8");
const model = (texture) => ({ ok: true, json: async () => ({
  canvas: [320, 480], layers: [{ group: "body", texture }],
}) });

function setup(fetch, fails = () => false) {
  let frame;
  const drawn = [];
  const ctx = new Proxy({
    drawImage: img => drawn.push(img.url),
    clearRect: () => { drawn.length = 0; },
    createRadialGradient: () => ({ addColorStop() {} }),
  }, { get: (obj, prop) => obj[prop] || (() => {}) });
  const canvas = { getContext: () => ctx, offsetParent: {} };
  const window = {};
  vm.runInNewContext(source, {
    window, fetch, performance, AbortSignal, setTimeout, clearTimeout,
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
  return { api, preview, canvas, draw: () => { frame(now += 80); return drawn; } };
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
  finish(model("a.png"));
  await Promise.all([both, single]);
  assert.equal(stage.avatarIdA, "");
  assert.equal(stage.avatarIdB, "a");
  assert.equal(stage.loadingB, false);
});

test("podcast stages share compact textures while full previews stay independent across reloads", async () => {
  let calls = 0;
  const { api, canvas, preview, draw } = setup(() => { calls++; return model("face.png"); });
  const stage = api.createDualHostStage({ canvasA: canvas, canvasB: canvas });
  const host = { avatar_id: "host" };
  await stage.setHosts(host, host);
  const compact = await api.loadPuppet("host", "/podcast/api", true);
  assert.equal(calls, 1);
  assert.match(compact.textures.get("face.png").url, /face.png\?size=small$/);
  await preview.setHost(host);
  assert.match(draw()[0], /face.png$/);
  assert.equal(calls, 2);
  api.invalidatePuppet("host");
  await stage.setHosts(host, host);
  await preview.setHost(host);
  assert.equal(calls, 4);
  const fresh = await api.loadPuppet("host", "/podcast/api", true);
  assert.match(fresh.textures.get("face.png").url, /\?v=\d+&size=small$/);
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
