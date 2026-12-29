import test from "node:test";
import assert from "node:assert/strict";
import {createCast, takePicker} from "../h3_ui/soundstage/page/cast.js";

test("Cast keeps checked sound slots across filters and sends numeric take counts", () => {
  const state = {
    boot: {stable_audio_gpu: true, slots: {voices: 0}, voice_engines: [], asr_models: []},
    project: {name: "Market", speakers: [], script: {text: ""}, cast_settings: {}, sounds: [
      {slot: 2, name: "Rain", description: "Heavy rain", ready: true, loop: true},
      {slot: 4, name: "Bell", description: "Door bell", loop: false},
      {slot: 7, name: "Wind", description: "Gusts", source: "saved"},
    ]},
  };
  const nodes = new Map(), calls = [], settings = [];
  const $ = (id) => {
    if (!nodes.has(id)) nodes.set(id, {replaceChildren(...children) { this.children = children; }, querySelectorAll: () => []});
    return nodes.get(id);
  };
  const controls = new Map();
  const h = (tag, attrs, ...children) => {
    const el = {...attrs, tag, children: children.flat()};
    if (attrs.id || attrs["aria-label"]) controls.set(attrs.id || attrs["aria-label"], el);
    return el;
  };
  const openedSettings = [];
  const cast = createCast({
    state, $, h, NAME: /never/, scriptSpeakers: () => [], autoRunning: () => false,
    make: (...args) => calls.push(args), saveCastSettings: (body) => settings.push(body),
    openCastGeneratorSettings: (which) => openedSettings.push(which),
  });
  cast.renderCastLists();
  assert.equal($("sound-batch-actions").children[0].disabled, true);
  assert.equal(controls.has("Select Wind for regeneration"), false);
  controls.get("Select Rain for regeneration").onchange({target: {checked: true}});
  state.castSoundFilter = "shot";
  cast.renderCastLists();
  const [selected, all] = $("sound-batch-actions").children;
  assert.equal(selected.disabled, false);
  selected.onclick();
  all.onclick();
  assert.deepEqual(calls, [["sounds", null, {slots: [2]}], ["sounds", null, {regenerate_all: true}]]);
  state.project.cast_settings.voice_engine = "Drama 3";
  cast.renderGeneratorSettings();
  for (const key of ["voice_takes", "sound_takes", "music_takes"]) {
    const select = $(key);
    assert.deepEqual(select.children.map((option) => option.value), ["1", "2", "3"]);
    assert.equal(select.children[0].selected, true);
    select.onchange({target: {value: "3"}});
  }
  assert.deepEqual(settings, [{voice_takes: 3}, {sound_takes: 3}, {music_takes: 3}]);
  assert.equal($("voice-model-link").textContent, "Drama 3 ↗");
  assert.equal($("sound-model-link").textContent, "Stable Audio 3 Medium ↗");
  $("voice-model-link").onclick();
  $("sound-model-link").onclick();
  assert.deepEqual(openedSettings, ["voice", "sfx-settings"]);
});

test("Take history shows preview, score, automatic choice and manual selection separately", () => {
  const nodes = [], picked = [];
  function h(tag, attrs, ...children) {
    const node = {tag, ...attrs, children: children.flat()};
    nodes.push(node);
    return node;
  }
  takePicker(h, [
    {id: "a", batch: "new", number: 1, score: 0, active: true},
    {id: "b", batch: "new", number: 2, score: 95, auto: true},
    {id: "c", batch: "old", number: 1, score: null, auto: true},
  ], {url: (id) => "/preview/" + id, pick: (id) => picked.push(id), busy: false});
  const byTag = (tag) => nodes.filter((node) => node.tag === tag);
  assert.equal(byTag("details")[0].class, "pt-compare");
  assert.deepEqual(byTag("select").map(n => n["aria-label"]), ["Take A","Take B"]);
  assert.deepEqual(byTag("details").slice(1).map((node) => node.open), [true, false]);
  assert.deepEqual(byTag("audio").filter(node => node.src).map((node) => node.src), ["/preview/a", "/preview/b", "/preview/c"]);
  assert.deepEqual(byTag("span").filter(n => n.class !== "small muted").flatMap((node) => node.children),
    ["0/100", "95/100", "Auto pick", "Unscored", "Auto pick"]);
  const choices = byTag("button").filter(n => n["aria-label"]);
  assert.equal(choices[0].disabled, true);
  choices[1].onclick();
  assert.deepEqual(picked, ["b"]);
});
