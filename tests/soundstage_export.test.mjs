import test from "node:test";
import assert from "node:assert/strict";
import {activeSpeech, highlightWords} from "../h3_ui/soundstage/page/stage.js";
import {paintEffects, prepareStageEffects} from "../h3_ui/soundstage/page/effects.js";
import {exportConfig} from "../h3_ui/soundstage/page/export_settings.js";
import {frameSize} from "../h3_ui/soundstage/page/browser_export.js";

test("indexed selection matches script order through overlaps, ties, gaps and seeks", () => {
  const lines = Array.from({length: 200}, (_, i) => {
    const start = (i * 43) % 97;
    return {start, end: start + (i % 11 ? 0.4 : 8)};
  });
  for (const time of [...Array.from({length: 1100}, (_, i) => i / 10), 22, 0, 99, 7.95]) {
    const started = lines.map((_, i) => i).filter(i => lines[i].start <= time + 0.05);
    const lit = started.filter(i => lines[i].end > time);
    if (!lit.length && started.length) lit.push(started.at(-1));
    const actual = activeSpeech(lines, time);
    assert.deepEqual([...actual.lit], lit);
    assert.equal(actual.active, lit.at(-1) ?? -1);
  }
});

test("word highlighting skips stable frames and resets after seeks and DOM replacement", () => {
  let reads = 0;
  const classes = {};
  const word = {dataset: {start: "1", end: "2"}, classList: {toggle(k, v) { classes[k] = v; }}};
  const row = {firstChild: {}, querySelectorAll() { reads++; return [word]; }};
  for (const time of [0, 0.8, 1, 2]) highlightWords(row, time);
  assert.equal(reads, 2);
  assert.equal(classes.current, true);
  highlightWords(row, 2.08);
  assert.equal(classes.current, false);
  highlightWords(row, 0);
  assert.equal(classes.spoken, false);
  row.firstChild = {};
  highlightWords(row, 0);
  assert.equal(reads, 5);
});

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

test("frame selection reuses a gap, handles out-of-order lines and resets on backward seeks", () => {
  const lines = [{start: 4, end: 5}, {start: 1, end: 4.2}];
  const gap = activeSpeech(lines, 0);
  assert.equal(activeSpeech(lines, 0.9), gap);
  assert.equal(activeSpeech(lines, 0.95).active, 1);
  assert.deepEqual(activeSpeech(lines, 4).lit, new Set([0, 1]));
  assert.equal(activeSpeech(lines, 4.2).active, 0);
  assert.equal(activeSpeech(lines, 5).active, 1);
  assert.equal(activeSpeech(lines, 0).active, -1);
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

test("compact preserves the existing bitrate and higher presets raise it", () => {
  const video = {stills: {}, export_resolution: "720p"};
  const settings = {height: 720, quality: "compact", fps: 24};
  const compact = exportConfig(video, settings);
  assert.deepEqual(compact, exportConfig(video));
  assert.equal(compact.bitrate, 1280 * 720 * 5);
  assert.equal(compact.audioBitrate, 160000);
  for (const height of [720, 1080, 1440, 2160]) {
    const high = exportConfig(video, {height, quality: "high", fps: 24});
    const maximum = exportConfig(video, {height, quality: "maximum", fps: 24});
    assert.ok(high.bitrate > exportConfig(video, {...settings, height}).bitrate);
    assert.ok(maximum.bitrate > high.bitrate);
    assert.equal(high.latencyMode, "quality");
  }
  assert.equal(video.export_resolution, "720p");
});

test("4K portrait at 60 fps and custom bitrate limits", () => {
  const video = {stills: {orientation: "portrait"}};
  const settings = {height: 2160, quality: "custom", fps: 60, mbps: 72};
  const config = exportConfig(video, settings);
  assert.deepEqual([config.width, config.height, config.fps, config.bitrate], [2160, 3840, 60, 72000000]);
  assert.equal(config.codec, "avc1.420034");
  for (const invalid of [{mbps: 0}, {mbps: 101}, {fps: 0}, {quality: "bad"}, {height: 4000}]) {
    assert.throws(() => exportConfig(video, {...settings, ...invalid}), /valid MP4/);
  }
});
