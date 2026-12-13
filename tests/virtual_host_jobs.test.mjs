import test from "node:test";
import assert from "node:assert/strict";
import { initVirtualHostsManager, pollHostRun } from "../h3_ui/avatar/page/virtual_hosts.js";

test("one click upgrades the selected host and reloads the preview", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });
  const button = { addEventListener(type, handler) { this[type] = handler; } };
  const elements = { "btn-vh-upgrade": button, "vh-stage-canvas": {} };
  globalThis.document = { getElementById: id => elements[id], addEventListener() {} };
  const previews = [], calls = [];
  globalThis.window = { H3PodcastAvatar: { createSingleHostPreview: () => ({
    startLoop() {}, setHost(host) { previews.push(host); },
  }) } };
  globalThis.fetch = async (url, { method }) => {
    calls.push([url, method]);
    const avatar = { id: "custom-old", source: "custom", name: "Host", can_upgrade: method === "GET" };
    return { ok: true, json: async () => ({ avatar, avatars: [avatar] }) };
  };
  await initVirtualHostsManager({}).show();
  assert.equal(button.hidden, false);
  await button.click({ currentTarget: button });
  assert.deepEqual(calls.at(-1), ["/avatar/api/avatars/custom-old/layers/rebundle?upgrade=true", "POST"]);
  assert.equal(previews.at(-1).forceReload, true);
  assert.equal(button.hidden, true);
});

test("cleaning requires confirmation and leaves the host available for inspection", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });
  const clean = { addEventListener(type, handler) { this[type] = handler; } };
  const edit = { addEventListener() {} };
  const controls = { "btn-vh-clean": clean, "btn-vh-edit-layers": edit };
  globalThis.document = { getElementById: id => controls[id], addEventListener() {} };
  globalThis.window = { confirm: () => false };
  const deletes = [];
  globalThis.fetch = async (url, { method }) => {
    if (method === "DELETE") deletes.push(url);
    const avatar = { id: "custom-a", name: "Host", source: "custom", has_sources: !deletes.length };
    return { ok: true, json: async () => ({ avatars: [avatar] }) };
  };
  await initVirtualHostsManager({}).show();
  assert.equal(clean.hidden, false);
  await clean.click({ currentTarget: clean });
  assert.deepEqual(deletes, []);
  globalThis.window.confirm = () => true;
  await clean.click({ currentTarget: clean });
  assert.deepEqual(deletes, ["/avatar/api/avatars/custom-a/sources"]);
  assert.equal(clean.hidden, true);
  assert.equal(edit.textContent, "Inspect Cuts");
});

test("failed generation keeps the draft available for a one-click retry", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
  });
  const control = () => ({ addEventListener(type, handler) { this[type] = handler; } });
  const upload = control(), build = control(), status = {};
  const elements = { "vh-create-upload-base": upload, "btn-vh-create-build": build, "vh-create-status": status };
  globalThis.document = { getElementById: id => elements[id], addEventListener() {} };
  const builds = [];
  globalThis.fetch = async (url, { body }) => {
    let data = {};
    if (url.endsWith("/import-base")) data = { draft: { draft_id: "saved" } };
    if (url.endsWith("/build")) {
      builds.push(JSON.parse(body));
      data = { run: { id: "run" } };
    }
    if (url.endsWith("/vh-runs/run")) data = { run: { active: false, error: "Invalid partmap" } };
    return { ok: true, json: async () => data };
  };
  await initVirtualHostsManager({ isGpu: () => true }).show();
  await upload.change({ target: { files: [new Blob(["portrait"])] } });
  await build.click();
  assert.equal(status.textContent, "Invalid partmap");
  assert.match(build.textContent, /Retry Build/);
  assert.equal(build.disabled, false);
  await build.click();
  assert.deepEqual(builds.map(request => request.draft_id), ["saved", "saved"]);
});

test("job polling recovers from transient errors and resets the delay", async () => {
  const replies = [new TypeError("offline"), {}, { run: { active: true } },
    Object.assign(new Error("busy"), { status: 503 }), { run: { active: false, result: { id: 1 } } }];
  const delays = [];
  const done = await pollHostRun(async () => {
    const next = replies.shift();
    if (next instanceof Error) throw next;
    return next;
  }, () => {}, ms => delays.push(ms));
  assert.equal(done.result.id, 1);
  assert.deepEqual(delays, [700, 1400, 700, 700]);
});

test("a missing job, interruption or provider failure never reports success", async () => {
  const noRetry = () => assert.fail("unexpected retry");
  const missing = async () => { throw Object.assign(new Error("missing"), { status: 404 }); };
  await assert.rejects(pollHostRun(missing, () => {}, noRetry), /missing/);
  for (const run of [{ status: "Interrupted." }, { error: "provider failed" }]) {
    const read = async () => ({ run: { active: false, ...run } });
    await assert.rejects(pollHostRun(read, () => {}, noRetry), /Interrupted|provider failed/);
  }
});

test("polling gives up after four retries", async () => {
  let attempts = 0;
  await assert.rejects(pollHostRun(async () => { attempts++; return {}; }, () => {}, () => {}),
    /may still be running/);
  assert.equal(attempts, 5);
});
