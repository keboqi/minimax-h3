import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const window = {};
runInNewContext(readFileSync(new URL("../h3_ui/audio/page/takes.js", import.meta.url), "utf8"), {window});
const {alignmentHandoff, displayTakes, selectedStageTake} = window.H3AudioTakes;

const stage = (take) => ({title: take.title, pathHint: take.audio_path, url: take.audio_url});

test("a restored speech slot hands alignment the selected recording and its saved script", () => {
  const newest = {id: "new", kind: "tts", audio_url: "/new.wav", draft: {text: "New line"}};
  const restored = {
    id: "saved", kind: "tts", title: "Saved speech", audio_url: "/saved.wav",
    audio_path: "saved.wav", draft: {text: "Recorded line"},
  };
  const state = {activeMode: "tts", recentTakes: [newest, restored], ui: {take_a: "new", take_b: "saved"}};
  assert.equal(selectedStageTake(state, "A"), newest);
  const selected = selectedStageTake(state, "B");
  assert.equal(selected, restored);
  const handoff = alignmentHandoff(stage(selected), "tts", displayTakes(state), "Current draft");
  assert.equal(handoff.clip.path, restored.audio_path);
  assert.equal(handoff.clip.url, restored.audio_url);
  assert.equal(handoff.transcript, restored.draft.text);
});

test("Song & Music keeps its own selected take and hands off its audio", () => {
  const items = [
    {index: 0, number: 1, url: "/first.wav", path: "first.wav"},
    {index: 1, number: 2, url: "/second.wav", path: "second.wav"},
  ];
  const state = {activeMode: "music", songState: {takes: {items, a: 0, b: 1}}, recentTakes: [], ui: {}};
  const selected = selectedStageTake(state, "A");
  assert.equal(selected.audio_url, "/first.wav");
  const handoff = alignmentHandoff(stage(selected), "music", displayTakes(state), "Current draft");
  assert.equal(handoff.clip.path, "first.wav");
  assert.equal(handoff.transcript, undefined);

  const stableTakes = [
    {id: "legacy-song", kind: "song", audio_url: "/legacy.wav", audio_path: "legacy.wav"},
    {id: "duck-mix", kind: "music", audio_url: "/duck.wav", audio_path: "duck.wav"},
    {id: "sfx-one", kind: "sfx", audio_url: "/sfx.wav", audio_path: "sfx.wav"},
  ];
  const stableState = {activeMode: "music", smEngineOverride: "stable_audio", recentTakes: stableTakes, ui: {}};
  assert.deepEqual(displayTakes(stableState).map((t) => t.id), ["legacy-song", "duck-mix"]);
});
