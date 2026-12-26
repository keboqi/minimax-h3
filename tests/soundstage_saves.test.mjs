import test from "node:test";
import assert from "node:assert/strict";
import {createSaves} from "../h3_ui/soundstage/page/saves.js";
import {createProjects} from "../h3_ui/soundstage/page/project.js";
import {createApi, createPoller, StaleResponse, submitAudioRun} from "../h3_ui/soundstage/page/transport.js";

const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
};

test("audio starts show progress during saves, prevent double clicks and poll only after acceptance", async (t) => {
  const frames = [];
  globalThis.requestAnimationFrame = fn => frames.push(fn);
  t.after(() => { delete globalThis.requestAnimationFrame; });
  for (const key of ["castRun", "run"]) {
    const state = {}, save = deferred(), post = deferred(), events = [];
    const start = () => submitAudioRun({
      state, key, flush: () => save.promise,
      submit: () => { events.push("post"); return post.promise; },
      render: () => events.push(state[key]?.starting ? "starting" : "ready"),
      poll: () => events.push("poll"), failed: assert.fail,
    });
    const first = start();
    await start();
    frames.shift()();
    assert.equal(state[key].active, true);
    assert.deepEqual(events, ["starting"]);
    save.resolve();
    await Promise.resolve();
    await start();
    assert.deepEqual(events, ["starting", "post"]);
    post.resolve({active: true});
    await first;
    assert.deepEqual(events, ["starting", "post", "poll", "ready"]);
  }
});

test("audio start restores controls on failure and ignores a previous project's response", async (t) => {
  globalThis.requestAnimationFrame = () => {};
  t.after(() => { delete globalThis.requestAnimationFrame; });
  const previous = {active: false}, state = {run: previous}, errors = [];
  const start = submit => submitAudioRun({
    state, key: "run", flush: async () => {}, submit, poll: assert.fail,
    render: () => {}, failed: e => errors.push(e.message),
  });
  await start(async () => { throw new Error("offline"); });
  assert.equal(state.run, previous);
  assert.deepEqual(errors, ["offline"]);
  const post = deferred();
  const first = start(() => post.promise);
  await Promise.resolve();
  state.run = null;
  post.resolve({active: true});
  await first;
  assert.equal(state.run, null);
});

test("flush waits for in-flight saves and drains edits in order", async () => {
  const first = deferred(), calls = [];
  const saves = createSaves({send: async (name, key, body) => {
    calls.push({name, key, body});
    if (calls.length === 1) await first.promise;
    return body;
  }});
  saves.queue("A", "script", {text: "old"});
  const running = saves.flush("A");
  await Promise.resolve();
  assert.equal(saves.revision("A"), 0);
  saves.queue("A", "script", {text: "new"});
  assert.equal(saves.flush("A"), running);
  assert.equal(calls.length, 1);
  first.resolve();
  await running;
  assert.equal(saves.revision("A"), 2);
  assert.deepEqual(calls.map((call) => call.body.text), ["old", "new"]);
  assert.equal(saves.status("A"), "saved");
});

test("failed edits survive and newer edits win when retried", async () => {
  const first = deferred(), calls = [];
  const saves = createSaves({send: async (name, key, body) => {
    calls.push({...body});
    if (calls.length === 1) await first.promise;
  }});
  saves.queue("A", "script", {text: "old", title: "Keep"});
  const running = saves.flush("A");
  await Promise.resolve();
  saves.queue("A", "script", {text: "new"});
  first.reject(new Error("offline"));
  await assert.rejects(running, /offline/);
  assert.equal(saves.revision("A"), 0);
  assert.equal(saves.status("A"), "failed");
  assert.deepEqual(saves.edits("A").script, {text: "new", title: "Keep"});
  await saves.flush("A");
  assert.equal(saves.revision("A"), 1);
  assert.deepEqual(calls[1], {text: "new", title: "Keep"});
});

test("settings and video edits retain their originating project", async () => {
  const calls = [];
  const saves = createSaves({send: async (...args) => calls.push(args)});
  saves.queue("A", "video", {video_style: "A style"});
  saves.queue("A", "settings", {parallel: 3});
  saves.queue("B", "video", {video_style: "B style"});
  await saves.flush("A");
  await saves.flush("B");
  assert.deepEqual(calls.map(([name, key]) => [name, key]), [["A", "video"], ["A", "settings"], ["B", "video"]]);
});

test("a save failure rejects the barrier before a dependent action", async () => {
  let started = false;
  const saves = createSaves({send: async () => { throw new Error("offline"); }});
  saves.queue("A", "slot:voice:0", {description: "changed"});
  await assert.rejects(async () => { await saves.flush("A"); started = true; });
  assert.equal(started, false);
});

test("transport rejects old answers after switching away and back", async (t) => {
  const reply = deferred();
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  globalThis.fetch = async () => reply.promise;
  let scope = "A:1";
  const api = createApi("/api", () => scope);
  const request = api("/rewrite");
  scope = "A:3";
  reply.resolve({ok: true, json: async () => ({name: "A"})});
  await assert.rejects(request, StaleResponse);
});

test("stopping a poller cancels its scheduled request", async () => {
  let calls = 0;
  const poll = createPoller(async () => calls++, {delay: 1});
  poll(); poll.stop();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(calls, 0);
});

test("reconcile preserves video effects toggles and saveSettings awaits server response", async () => {
  const reply = deferred();
  const noop = () => {};
  const state = {project: {name: "A", settings: {temperature: 1.0}, video: {effects_enabled: true, effects_override_reduced_motion: false}}};
  const {saves, reconcile, saveSettings} = createProjects({
    state,
    api: async (_path, {body}) => {
      if ("temperature" in body) {
        await reply.promise;
        return {name: "A", settings: {temperature: 0.75}, video: {...state.project.video}};
      }
      return {name: "A", settings: {...state.project.settings}, video: {effects_enabled: false, effects_override_reduced_motion: true}};
    },
    named: (path, name) => `${path}?name=${name}`,
    scope: () => "A:1",
    renderSaveState: noop, renderHeader: noop, renderSteps: noop, renderSettings: noop,
    renderScript: noop, queueEstimate: noop, renderVideo: noop, renderActions: noop,
    renderPlayer: noop, sync: noop, castAnswered: noop, toast: noop,
  });

  saves.queue("A", "video", {video_effects: false, video_effects_override_reduced_motion: true}, 5000);
  reconcile({name: "A", settings: {temperature: 1.0}, video: {effects_enabled: true, effects_override_reduced_motion: false}});
  assert.equal(state.project.video.effects_enabled, false);
  assert.equal(state.project.video.effects_override_reduced_motion, true);
  assert.equal("undefined" in state.project.video, false);
  await saves.flush("A");

  const saving = saveSettings({temperature: 0.75});
  let done = false;
  saving.then(() => { done = true; });
  await Promise.resolve();
  assert.equal(done, false);
  reply.resolve();
  await saving;
  assert.equal(done, true);
  assert.equal(state.project.settings.temperature, 0.75);
});

test("video_style patch updates state in-place without tearing down player or header", async () => {
  const calls = [];
  const renders = {header: 0, settings: 0, steps: 0, video: [], actions: 0, player: 0, sync: 0};
  const stillsRef = {shots: [{index: 0, depth_meta: {auto_strength: 0.8, depth_strength: 0.8, parallax_scale: 1.0}}]};
  const state = {
    project: {
      name: "A",
      video: {
        style: "Old style",
        preset: "Digital painting",
        orientation: "landscape",
        subtitles: true,
        subtitle_size: 100,
        effects_enabled: true,
        effects_override_reduced_motion: false,
        export_resolution: "720p",
        plan: {
          rows: [{index: 0, status: "drawn"}],
          subjects: [{key: "mia", kind: "characters", portrait_current: true}],
          counts: {drawn: 1, changed: 0, todo: 0},
        },
        stills: stillsRef,
      },
    },
  };
  const noop = () => {};
  const {saves} = createProjects({
    state,
    api: async (path, {body}) => {
      calls.push({path, body});
      if (path.includes("patch=1")) {
        return {
          name: "A",
          video_patch: {
            style: body.video_style,
            preset: "Pixel art",
            depth_style: {flat: true, parallax_scale: 0.0},
            row_statuses: ["changed"],
            counts: {drawn: 0, changed: 1, todo: 0},
            portrait_current: {mia: false},
          },
        };
      }
      return {name: "A", video: {...state.project.video, engine: body.video_engine}};
    },
    named: (path, name) => `${path}${path.includes("?") ? "&" : "?"}name=${name}`,
    scope: () => "A:1",
    renderSaveState: noop,
    renderHeader: () => { renders.header++; },
    renderSteps: () => { renders.steps++; },
    renderSettings: () => { renders.settings++; },
    renderScript: noop, queueEstimate: noop,
    renderVideo: (opts) => { renders.video.push(opts); },
    renderActions: () => { renders.actions++; },
    renderPlayer: () => { renders.player++; },
    sync: () => { renders.sync++; },
    castAnswered: noop, toast: noop,
  });

  saves.queue("A", "video", {video_style: "Crisp pixel art"}, 0);
  await saves.flush("A");
  assert.equal(calls[0].path, "/project/video?patch=1&name=A");
  assert.equal(state.project.video.preset, "Pixel art");
  assert.equal(state.project.video.plan.rows[0].status, "changed");
  assert.deepEqual(state.project.video.plan.counts, {drawn: 0, changed: 1, todo: 0});
  assert.equal(state.project.video.plan.subjects[0].portrait_current, false);
  assert.equal(state.project.video.stills, stillsRef);
  assert.equal(state.project.video.stills.shots[0].depth_meta.depth_strength, 0);
  assert.equal(state.project.video.stills.shots[0].depth_meta.parallax_scale, 0);
  assert.equal(renders.player, 0);
  assert.equal(renders.header, 0);
  assert.equal(renders.settings, 0);
  assert.deepEqual(renders.video, [{patch: true}]);
  assert.equal(renders.sync, 1);

  // Heavy fields like video_engine still use the full endpoint and re-render.
  saves.queue("A", "video", {video_engine: "flux3"}, 0);
  await saves.flush("A");
  assert.equal(calls[1].path, "/project/video?name=A");
  assert.equal(renders.player, 1);
  assert.equal(renders.header, 1);
});
