import test from "node:test";
import assert from "node:assert/strict";
import {activeSpeech} from "../h3_ui/soundstage/page/stage.js";
import {paintEffects, prepareStageEffects} from "../h3_ui/soundstage/page/effects.js";
import {frameSize} from "../h3_ui/soundstage/page/browser_export.js";

test("browser export uses the drawn orientation and selected resolution", () => {
  assert.deepEqual(frameSize({stills: {}}), [1280, 720]);
  assert.deepEqual(frameSize({stills: {orientation: "portrait"}, export_resolution: "1080p"}), [1080, 1920]);
});

test("stage selects matching captions through early starts, overlaps and gaps", () => {
  const lines = [{start: 1, end: 3}, {start: 2, end: 2.5}];
  assert.equal(activeSpeech(lines, 0).active, -1);
  assert.equal(activeSpeech(lines, 0.96).active, 0);
  assert.deepEqual(activeSpeech(lines, 2), {active: 1, lit: new Set([0, 1])});
  assert.equal(activeSpeech(lines, 2.6).active, 0);
  assert.equal(activeSpeech(lines, 4).active, 1);
});

test("camera moves avoid GPU setup and overlay layout reads", () => {
  assert.equal(prepareStageEffects([{effects: ["push_in"]}]), false);
  const canvas = {get clientWidth() { assert.fail("forced layout"); }};
  let backend;
  paintEffects(canvas, ["push_in"], 1, value => { backend = value; });
  assert.equal(backend, null);
});

test("browser export rejects a failed effects pass before Canvas 2D fallback", () => {
  const overlay = {getContext() { assert.fail("unexpected Canvas 2D fallback"); }};
  assert.throws(() => paintEffects(overlay, ["rain"], 0, null, {
    exportSize: {width: 1280, height: 720}, shotIndex: 2,
  }), /WebGPU could not render shot 3/);
});
