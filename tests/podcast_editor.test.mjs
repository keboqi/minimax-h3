import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../h3_ui/podcast/page/app.js", import.meta.url), "utf8");

function editor() {
  const nodes = new Map();
  const element = (id) => {
    if (!nodes.has(id)) nodes.set(id, {
      value: "", dataset: {}, classList: { add() {}, remove() {}, toggle() {} },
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
      H3PodcastMixer: { createMixer: () => ({}) },
      H3PodcastLive: { createLiveController: () => ({ bindEvents() {} }) },
    },
  });
  vm.runInContext(source.replace("  init();", `
    globalThis.editor = {state, startPollingRun};
    showRunProgress = () => {};
    renderAll = () => {
      const cue = activeScene()?.sfx_cues?.[0];
      if (cue) $("cue-edit-prompt").value = cue.prompt;
    };
  `), context);
  const { state, startPollingRun } = context.editor;
  state.project = structuredClone(server);
  state.savedProject = structuredClone(server);
  return { state, server, element, startPollingRun, tick: () => tick(), finish() { run = { ...run, active: false }; } };
}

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
