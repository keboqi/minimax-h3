import test from "node:test";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { initVirtualHostsManager, pollHostRun, resolveCreatePrefill } from "../h3_ui/avatar/page/virtual_hosts.js";

const browser = { window: {}, fetch: (...args) => fetch(...args) };
vm.runInNewContext(readFileSync(new URL("../h3_ui/virtual_hosts/avatar.js", import.meta.url), "utf8"), browser);
const { createCatalog } = browser.window.H3PodcastAvatar;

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
  globalThis.window = { H3PodcastAvatar: { createCatalog, createSingleHostPreview: () => ({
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
  globalThis.window = { H3PodcastAvatar: { createCatalog }, confirm: () => false };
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
  globalThis.window = { H3PodcastAvatar: { createCatalog } };
  t.after(() => { delete globalThis.window; });
  const builds = [];
  globalThis.fetch = async (url, { body }) => {
    let data = { avatars: [] };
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

test("both workspaces open the Studio creator without starting a local job or video project", async t => {
  const links = [];
  const context = {
    window: { H3PodcastAvatar: { createCatalog }, open: (...args) => links.push(args) },
    document: { addEventListener() {} },
  };
  vm.runInNewContext(readFileSync(new URL("../h3_ui/virtual_hosts/avatar_picker.js", import.meta.url), "utf8"), context);
  for (const apiBase of ["/podcast/api", "/soundstage/api"]) {
    context.window.H3AvatarPicker.createPicker({ apiBase }).openCreator();
  }
  assert.deepEqual(links, Array(2).fill(["/avatar/?tab=virtual_hosts&create=1", "_blank", "noopener"]));

  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });
  const modal = { hidden: true, addEventListener() {} };
  globalThis.document = { getElementById: id => id === "vh-creator-modal" ? modal : null, addEventListener() {} };
  globalThis.window = context.window;
  globalThis.fetch = async () => ({ ok: true, json: async () => ({ avatars: [] }) });
  const requests = [], errors = [];
  const element = { addEventListener() {}, replaceChildren() {} };
  const app = readFileSync(new URL("../h3_ui/avatar/page/app.js", import.meta.url), "utf8");
  vm.runInNewContext(app.slice(app.indexOf("(() =>")), {
    initVirtualHostsManager, URLSearchParams,
    window: { location: new URL(links[0][0], "https://studio.test"), matchMedia: () => ({}) },
    document: { documentElement: { dataset: {} }, querySelectorAll: () => [] },
    H3PageCommon: {
      $: () => element, activeLlmBanner() {}, watchGlobalLlm() {},
      createToast: () => ({ toast: msg => errors.push(msg), guard: fn => fn }),
      createClient: () => ({ request: async (method, path) => { requests.push(path); return {}; } }),
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(errors, []);
  assert.deepEqual(requests, ["/boot"]);
  assert.equal(modal.hidden, false);
});

test("returning from Studio refreshes the picker and shows custom hosts without assigning one", async () => {
  const elements = [];
  class Element {
    constructor() { elements.push(this); }
    append() {}
    focus() {}
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, fn) { this[type] = fn; }
  }
  const preset = { id: "preset", name: "Preset", style: "anime" };
  const created = { id: "new", name: "New", source: "custom", style: "chibi" };
  let reads = 0;
  const context = {
    Node: Element,
    document: { addEventListener() {}, body: new Element(), createElement: () => new Element(), createTextNode: String },
    window: { open() {} },
    fetch: async () => ({ ok: true, json: async () => ({ avatars: ++reads === 1 ? [preset] : [preset, created] }) }),
  };
  for (const script of ["avatar", "avatar_picker"]) {
    vm.runInNewContext(readFileSync(new URL(`../h3_ui/virtual_hosts/${script}.js`, import.meta.url), "utf8"), context);
  }
  context.window.H3PodcastAvatar.createSingleHostPreview = () => ({ startLoop() {}, stop() {}, setHost() {} });
  const picker = context.window.H3AvatarPicker.createPicker();
  const selections = [];
  const opts = { onSelect: cfg => selections.push(cfg.avatar_id) };
  await picker.open(opts);
  elements.find(el => el.textContent === "Anime").click();
  elements.find(el => el.textContent === "Create Virtual Host").click();
  await picker.open(opts);
  assert.equal(reads, 2);
  assert.deepEqual(selections, []);
  const grid = elements.find(el => el.className === "h3-av-grid");
  assert.equal(grid.children.length, 2); // None and the newly created host.
  grid.children[1].click();
  assert.deepEqual(selections, ["new"]);
});

test("Soundstage character prefill transfers name, looks description, and same-origin ref portrait directly to create form", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });

  // 1) resolveCreatePrefill consumes localStorage handoff and rejects unsafe external ref URLs
  const store = new Map();
  const mockStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, v),
    removeItem: k => store.delete(k),
  };
  mockStorage.setItem("h3_vh_prefill_tok1", JSON.stringify({
    name: "林小满",
    prompt: "14-year-old girl, high black ponytail, navy sailor uniform",
    refUrl: "/soundstage/api/projects/demo/still/lin_xiaoman.png",
    style: "anime",
    source: "Soundstage",
  }));
  const prefill = resolveCreatePrefill(new URLSearchParams("tab=virtual_hosts&create=1&prefill=tok1"), mockStorage);
  assert.deepEqual(prefill, {
    name: "林小满",
    prompt: "14-year-old girl, high black ponytail, navy sailor uniform",
    refUrl: "/soundstage/api/projects/demo/still/lin_xiaoman.png",
    style: "anime",
    source: "Soundstage",
  });
  assert.equal(store.has("h3_vh_prefill_tok1"), false);

  const unsafe = resolveCreatePrefill(new URLSearchParams("name=A&ref_url=https://evil.example/a.png"));
  assert.equal(unsafe.refUrl, "");

  // 2) Opening Virtual Hosts manager with createPrefill auto-fills inputs and submits the fetched ref image
  const makeEl = (extra = {}) => ({
    value: "", hidden: false, textContent: "", files: [],
    addEventListener(type, fn) { this[type] = fn; },
    removeAttribute(attr) { delete this[attr]; },
    ...extra,
  });
  const baseBtn = makeEl();
  const clearBtn = makeEl();
  const elements = {
    "vh-creator-modal": makeEl({ hidden: true }),
    "vh-create-name": makeEl(),
    "vh-create-prompt": makeEl(),
    "vh-create-ref": makeEl(),
    "vh-create-mode-badge": makeEl(),
    "vh-prefill-ref-bar": makeEl({ hidden: true }),
    "vh-prefill-ref-img": makeEl(),
    "vh-prefill-ref-label": makeEl(),
    "btn-vh-clear-prefill-ref": clearBtn,
    "btn-vh-create-base": baseBtn,
  };
  globalThis.document = { getElementById: id => elements[id], addEventListener() {} };
  globalThis.window = { H3PodcastAvatar: { createCatalog } };

  let sentForm = null;
  globalThis.fetch = async (url, opts = {}) => {
    if (url === prefill.refUrl) {
      return { ok: true, blob: async () => new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" }) };
    }
    if (String(url).endsWith("/create/base")) {
      sentForm = opts.body;
      return { ok: true, json: async () => ({ run: { id: "r1" } }) };
    }
    if (String(url).endsWith("/vh-runs/r1")) {
      return { ok: true, json: async () => ({ run: { active: false, result: { draft: { draft_id: "d1" } } } }) };
    }
    return { ok: true, json: async () => ({ avatars: [] }) };
  };

  await initVirtualHostsManager({ isGpu: () => true, createOnOpen: true, createPrefill: prefill }).show();
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(elements["vh-create-name"].value, "林小满");
  assert.equal(elements["vh-create-prompt"].value, prefill.prompt);
  assert.equal(elements["vh-prefill-ref-bar"].hidden, false);
  assert.equal(elements["vh-create-mode-badge"].textContent, "I2I Reference");

  await baseBtn.click();
  assert.ok(sentForm instanceof FormData);
  assert.equal(sentForm.get("prompt"), prefill.prompt);
  assert.ok(sentForm.get("reference_image") instanceof File);
  assert.match(sentForm.get("reference_image").name, /_ref\.png$/);

  clearBtn.click();
  assert.equal(elements["vh-prefill-ref-bar"].hidden, true);
  assert.equal(elements["vh-create-mode-badge"].textContent, "T2I");
});

test("creator forwards auto_regenerate toggle on build request", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });
  const control = (extra = {}) => ({ addEventListener(type, handler) { this[type] = handler; }, ...extra });
  const upload = control(), build = control(), autoRegen = control({ checked: false }), status = {};
  const elements = {
    "vh-create-upload-base": upload,
    "btn-vh-create-build": build,
    "vh-create-auto-regen": autoRegen,
    "vh-create-status": status,
  };
  globalThis.document = { getElementById: id => elements[id], addEventListener() {} };
  globalThis.window = { H3PodcastAvatar: { createCatalog } };

  const builds = [];
  globalThis.fetch = async (url, { body } = {}) => {
    let data = { avatars: [] };
    if (url.endsWith("/import-base")) data = { draft: { draft_id: "saved" } };
    if (url.endsWith("/build")) {
      builds.push(JSON.parse(body));
      data = { run: { id: "run-ok" } };
    }
    if (url.endsWith("/vh-runs/run-ok")) data = { run: { active: false, result: { avatars: [], avatar: { id: "a1" }, status: "Done" } } };
    return { ok: true, json: async () => data };
  };

  await initVirtualHostsManager({ isGpu: () => true }).show();
  await upload.change({ target: { files: [new Blob(["portrait"])] } });
  await build.click();
  assert.equal(builds.length, 1);
  assert.equal(builds[0].auto_regenerate, false);
  assert.equal(builds[0].edit_model, "gpt_image");

  autoRegen.checked = true;
  await build.click();
  assert.equal(builds.length, 2);
  assert.equal(builds[1].auto_regenerate, true);
  assert.equal(builds[1].edit_model, "gpt_image");
});

test("one-click generate runs base portrait and auto-rig build in one click with default settings", async t => {
  const original = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = original;
    delete globalThis.document;
    delete globalThis.window;
  });
  const makeEl = (extra = {}) => ({
    value: "", hidden: false, textContent: "", files: [],
    addEventListener(type, fn) { this[type] = fn; },
    removeAttribute(attr) { delete this[attr]; },
    ...extra,
  });
  const modal = makeEl({ hidden: true });
  const oneClickBtn = makeEl();
  const buildBtn = makeEl();
  const step1Pane = makeEl({ hidden: false });
  const step2Pane = makeEl({ hidden: true });
  const elements = {
    "vh-creator-modal": modal,
    "vh-creator-step1-pane": step1Pane,
    "vh-creator-step2-pane": step2Pane,
    "vh-create-name": makeEl({ value: "Lin Xiaoman" }),
    "vh-create-prompt": makeEl({ value: "High black ponytail, navy sailor uniform" }),
    "btn-vh-create-oneclick": oneClickBtn,
    "btn-vh-create-build": buildBtn,
    "vh-create-status": makeEl(),
  };
  globalThis.document = { getElementById: id => elements[id], addEventListener() {} };
  globalThis.window = { H3PodcastAvatar: { createCatalog } };

  let baseForm = null;
  let buildReq = null;
  let failBuild = false;
  globalThis.fetch = async (url, opts = {}) => {
    const s = String(url);
    if (s.endsWith("/create/base")) {
      baseForm = opts.body;
      return { ok: true, json: async () => ({ run: { id: "r-base" } }) };
    }
    if (s.endsWith("/vh-runs/r-base")) {
      return { ok: true, json: async () => ({ run: { active: false, result: { draft: { draft_id: "d-oneclick" }, preview_url: "/p.png" } } }) };
    }
    if (s.endsWith("/create/build")) {
      buildReq = JSON.parse(opts.body);
      return { ok: true, json: async () => ({ run: { id: "r-build" } }) };
    }
    if (s.endsWith("/vh-runs/r-build")) {
      if (failBuild) {
        return { ok: true, json: async () => ({ run: { active: false, error: "Temporary build error" } }) };
      }
      const avatar = { id: "custom-lin", name: "Lin Xiaoman", source: "custom" };
      return { ok: true, json: async () => ({ run: { active: false, result: { avatar, avatars: [avatar], status: "Created!" } } }) };
    }
    return { ok: true, json: async () => ({ avatars: [] }) };
  };

  await initVirtualHostsManager({ isGpu: () => false, createOnOpen: true }).show();
  assert.equal(modal.hidden, false);

  // Happy path: single click runs base + build with GPT Image defaults and closes modal
  await oneClickBtn.click();
  assert.ok(baseForm instanceof FormData);
  assert.equal(baseForm.get("base_model"), "gpt_image");
  assert.equal(baseForm.get("prompt"), "High black ponytail, navy sailor uniform");
  assert.deepEqual(buildReq, {
    draft_id: "d-oneclick",
    name: "Lin Xiaoman",
    pipeline: "compact",
    expression_preset: "full",
    edit_model: "gpt_image",
    auto_regenerate: false,
  });
  assert.equal(modal.hidden, true);

  // If Step 2 fails, draft is preserved and creator switches to Step 2 for one-click retry
  failBuild = true;
  modal.hidden = false;
  await oneClickBtn.click();
  assert.equal(step2Pane.hidden, false);
  assert.match(buildBtn.textContent, /Retry Build/);
  assert.equal(buildBtn.disabled, false);
});
