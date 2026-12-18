import test from "node:test";
import assert from "node:assert/strict";
import {activeSpeech, highlightWords} from "../h3_ui/soundstage/page/stage.js";
import {paintEffects, prepareStageEffects} from "../h3_ui/soundstage/page/effects.js";
import {readFileSync} from "node:fs";
import {exportConfig, exportStats} from "../h3_ui/soundstage/page/export_settings.js";
import {parseStillTransform} from "../h3_ui/soundstage/page/export_gpu.js";
import {createDialogueExportRenderer, lineWordTokens, nextSubtitleWordChange, splitWrappablePieces} from "../h3_ui/soundstage/page/dialogue_export.js";
import {
  dialogueFontFamily,
  dialogueHighlightColors,
  isNarratorSpeaker,
  resolveDialogueFrame,
  speakerAccentColor,
} from "../h3_ui/soundstage/page/dialogue_stage.js";
import {
  frameSize,
  createChunkedStreamTarget,
  openExportMuxTarget,
  parseWavHeader,
  scanMp3Frames,
  selectH264EncoderConfig,
} from "../h3_ui/soundstage/page/browser_export.js";

test("export timing reports rendered seconds per elapsed second once frames arrive", () => {
  const clock = s => "0:" + String(Math.floor(s)).padStart(2, "0");
  assert.equal(exportStats(clock, 0, 0), "0:00");
  assert.equal(exportStats(clock, 3, 0), "0:03");
  assert.equal(exportStats(clock, 42, 88.2), "0:42 · 2.1×");
  assert.equal(exportStats(clock, 4.5, 2.25), "0:04 · 0.5×");
});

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

test("chunked StreamTarget supports random-access header patches across block boundaries", async () => {
  const chunked = createChunkedStreamTarget(4096);
  const payload = new Uint8Array(9000);
  for (let i = 0; i < payload.length; i++) payload[i] = i & 0xff;
  chunked.target.options.onData(payload, 0);
  // Patch 4 bytes across the first 4096-byte block boundary.
  chunked.target.options.onData(new Uint8Array([0xde, 0xad, 0xbe, 0xef]), 4094);
  assert.equal(chunked.byteLength, 9000);
  const blob = chunked.toBlob("video/mp4");
  const bytes = new Uint8Array(await blob.arrayBuffer());
  assert.equal(bytes.byteLength, 9000);
  assert.deepEqual([...bytes.subarray(4094, 4098)], [0xde, 0xad, 0xbe, 0xef]);
  assert.equal(bytes[0], 0);
  assert.equal(bytes[8999], 8999 & 0xff);
});

test("openExportMuxTarget falls back cleanly to chunked StreamTarget without OPFS", async () => {
  const dest = await openExportMuxTarget({storage: null, chunkSize: 4096});
  assert.equal(dest.mode, "chunked_stream");
  assert.equal(dest.fastStart, "fragmented");
  dest.target.options.onData(new Uint8Array([1, 2, 3, 4]), 0);
  const blob = await dest.finalize();
  assert.deepEqual([...new Uint8Array(await blob.arrayBuffer())], [1, 2, 3, 4]);
});

test("parseWavHeader and scanMp3Frames parse streaming audio headers without OfflineAudioContext", () => {
  // Minimal 16-bit stereo 48 kHz WAV header + 4 frames (16 bytes of PCM)
  const wav = new ArrayBuffer(44 + 16);
  const v = new DataView(wav);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  v.setUint32(4, 36 + 16, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); // PCM
  v.setUint16(22, 2, true); // stereo
  v.setUint32(24, 48000, true);
  v.setUint32(28, 48000 * 4, true);
  v.setUint16(32, 4, true);
  v.setUint16(34, 16, true);
  writeStr(36, "data");
  v.setUint32(40, 16, true);
  const parsed = parseWavHeader(wav);
  assert.equal(parsed.channels, 2);
  assert.equal(parsed.sampleRate, 48000);
  assert.equal(parsed.totalFrames, 4);
  assert.equal(parsed.dataOffset, 44);

  // Two MPEG-1 Layer III 128 kbps 48 kHz stereo frames: frameLen = floor(144 * 128000 / 48000) = 384 bytes
  const mp3Buf = new Uint8Array(384 * 2);
  for (const off of [0, 384]) {
    mp3Buf[off] = 0xff;
    mp3Buf[off + 1] = 0xfb; // MPEG1 Layer3 no CRC
    mp3Buf[off + 2] = 0x94; // 128 kbps (index 9), 48 kHz (index 1), pad 0
    mp3Buf[off + 3] = 0x00; // stereo
  }
  const scanned = scanMp3Frames(mp3Buf);
  assert.equal(scanned.frames.length, 2);
  assert.equal(scanned.sampleRate, 48000);
  assert.equal(scanned.channels, 2);
  assert.equal(scanned.totalSamples, 2304);
});

test("shared dialogue_export.js renders styled dialogue and is mounted in export_stage.html", () => {
  const pieces = lineWordTokens({text: "Hello 世界"}).flatMap(splitWrappablePieces);
  assert.deepEqual(pieces.map((p) => p.text), ["Hello", " ", "世", "界"]);
  const draw = createDialogueExportRenderer({
    video: {subtitle_style: "rpg", subtitle_size: 100, avatar_size: 100, dialogue_opacity: 88},
    tracks: null,
    puppets: new Map(),
    width: 1280,
    height: 720,
    fps: 24,
  });
  assert.equal(typeof draw, "function");
  assert.ok(draw.bandFor({cast: []})?.y > 300);
  assert.equal(draw.bandFor({cast: [{key: "a"}]}), null);

  // Default dialogue export uses Cinematic + 50% Avatar (boxScale=0.75) + 30% Box (alpha=0.300).
  const defaultDraw = createDialogueExportRenderer({
    video: {},
    tracks: null,
    puppets: new Map(),
    width: 1280,
    height: 720,
    fps: 24,
  });
  assert.equal(defaultDraw.bandFor({cast: []}), null);
  const rects = [];
  const fakeCtx = {
    fillStyle: "", strokeStyle: "", lineWidth: 0, font: "", textAlign: "", textBaseline: "",
    fillRect(x, y, w, h) { rects.push({x, y, w, h, fill: this.fillStyle}); },
    beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, save() {}, restore() {},
    measureText(s) { return {width: s.length * 10}; },
    fillText() {},
  };
  const line = {speaker: "Mia", text: "Hello", start: 0, end: 2};
  assert.equal(defaultDraw(fakeCtx, 0.5, {cast: [], activeLines: [{index: 0, line}], primaryLine: {index: 0, line}}), true);
  assert.equal(rects.length, 2);
  assert.equal(rects[0].fill, "rgba(0, 0, 0, 0.300)");
  assert.ok(Math.abs(rects[0].h - 720 * 0.11 * 0.75) < 1e-6);
  assert.equal(rects[1].fill, "rgba(0, 0, 0, 0.300)");
  assert.ok(Math.abs(rects[1].h - 720 * 0.25 * 0.75) < 1e-6);

  const html = readFileSync(new URL("../h3_ui/soundstage/page/export_stage.html", import.meta.url), "utf8");
  assert.match(html, /avatar\.js/);
  assert.match(html, /dialogue_export\.js/);
  assert.match(html, /dialogue-overlay/);
  assert.match(html, /renderWebCodecsMP4/);
});

test("parseStillTransform resolves camera CSS transforms without getComputedStyle", (t) => {
  const prev = globalThis.DOMMatrix;
  class FakeMatrix {
    constructor() { this.a = 1; this.b = 0; this.c = 0; this.d = 1; this.e = 0; this.f = 0; }
    translateSelf(tx, ty) {
      this.e += this.a * tx + this.c * ty;
      this.f += this.b * tx + this.d * ty;
      return this;
    }
    scaleSelf(sx, sy = sx) {
      this.a *= sx; this.b *= sx; this.c *= sy; this.d *= sy;
      return this;
    }
    rotateSelf(deg) {
      const r = deg * Math.PI / 180, cos = Math.cos(r), sin = Math.sin(r);
      const {a, b, c, d} = this;
      this.a = a * cos + c * sin; this.b = b * cos + d * sin;
      this.c = -a * sin + c * cos; this.d = -b * sin + d * cos;
      return this;
    }
  }
  globalThis.DOMMatrix = FakeMatrix;
  t.after(() => { if (prev === undefined) delete globalThis.DOMMatrix; else globalThis.DOMMatrix = prev; });

  const id = parseStillTransform("none", 1920, 1080);
  assert.deepEqual([id.a, id.d, id.e, id.f], [1, 1, 0, 0]);
  const pan = parseStillTransform("translateX(-3%) scale(1.08)", 1000, 500);
  assert.ok(Math.abs(pan.a - 1.08) < 1e-6);
  assert.ok(Math.abs(pan.e - (-30)) < 1e-6);
  const full = parseStillTransform("translate(2%, -1%) rotate(90deg) scale(1.04)", 1000, 500);
  assert.ok(Math.abs(full.e - 20) < 1e-6 && Math.abs(full.f - (-5)) < 1e-6);
  assert.ok(Math.abs(full.a) < 1e-6 && Math.abs(full.b - 1.04) < 1e-6);
  assert.equal(parseStillTransform("skewX(10deg)", 1920, 1080), null);
});

test("selectH264EncoderConfig prefers hardware acceleration and falls back cleanly", async (t) => {
  const prev = globalThis.VideoEncoder;
  t.after(() => { if (prev === undefined) delete globalThis.VideoEncoder; else globalThis.VideoEncoder = prev; });

  const calls = [];
  globalThis.VideoEncoder = {
    async isConfigSupported(cfg) {
      calls.push(cfg.hardwareAcceleration || "default");
      return {supported: cfg.hardwareAcceleration === "prefer-hardware"};
    },
  };
  const base = {codec: "avc1.420028", width: 1920, height: 1080, framerate: 24, bitrate: 18e6};
  const chosenHw = await selectH264EncoderConfig(base);
  assert.equal(chosenHw.hardwareAcceleration, "prefer-hardware");
  assert.deepEqual(calls, ["prefer-hardware"]);

  calls.length = 0;
  globalThis.VideoEncoder = {
    async isConfigSupported(cfg) {
      calls.push(cfg.hardwareAcceleration || "default");
      return {supported: cfg.hardwareAcceleration !== "prefer-hardware"};
    },
  };
  const chosenFallback = await selectH264EncoderConfig(base);
  assert.equal(chosenFallback.hardwareAcceleration, undefined);
  assert.deepEqual(calls, ["prefer-hardware", "default"]);
});

test("refined subtitle styles render distinct VN tab, RPG non-duplicate header, Cinema eyebrow & narrator parity", () => {
  assert.equal(isNarratorSpeaker("Narrator"), true);
  assert.equal(isNarratorSpeaker("旁白"), true);
  assert.equal(isNarratorSpeaker("Mia"), false);
  assert.equal(speakerAccentColor("Mia"), speakerAccentColor("mia"));
  assert.match(dialogueFontFamily("rpg"), /Georgia/);
  assert.equal(dialogueHighlightColors("rpg").spoken, "#fde68a");
  assert.equal(dialogueHighlightColors("cinema").spoken, "#ffffff");

  const makeCtx = () => {
    const texts = [];
    const gradients = [];
    return {
      texts,
      gradients,
      fillStyle: "", strokeStyle: "", lineWidth: 0, font: "", textAlign: "", textBaseline: "",
      shadowColor: "", shadowBlur: 0, shadowOffsetX: 0, shadowOffsetY: 0,
      createLinearGradient(x0, y0, x1, y1) {
        const g = {x0, y0, x1, y1, stops: [], addColorStop(o, c) { this.stops.push([o, c]); }};
        gradients.push(g);
        return g;
      },
      fillRect() {}, rect() {}, roundRect() {}, beginPath() {}, closePath() {},
      moveTo() {}, lineTo() {}, fill() {}, stroke() {}, clip() {}, save() {}, restore() {},
      measureText(s) { return {width: s.length * 10}; },
      fillText(text, x, y) { texts.push({text, x, y, font: this.font, fill: this.fillStyle, align: this.textAlign, shadowBlur: this.shadowBlur}); },
    };
  };

  // 1. Visual Novel: floating nameplate tab + continue indicator; narrator omits tab and uses italics.
  const vnDraw = createDialogueExportRenderer({
    video: {subtitle_style: "vn", subtitle_size: 100, avatar_size: 80, dialogue_opacity: 40},
    tracks: null, puppets: new Map(), width: 1280, height: 720, fps: 24,
  });
  const vnCtx = makeCtx();
  const miaLine = {speaker: "Mia", text: "Hello there", start: 0, end: 2};
  vnDraw(vnCtx, 0.5, {cast: [], activeLines: [{index: 0, line: miaLine}], primaryLine: {index: 0, line: miaLine}});
  assert.ok(vnCtx.texts.some((t) => t.text === "Mia" && t.fill === speakerAccentColor("Mia")));
  assert.ok(vnCtx.texts.some((t) => t.text === "▾"));
  assert.ok(vnCtx.texts.some((t) => t.text === "Hello" && t.shadowBlur > 0));

  const vnNarrCtx = makeCtx();
  const narrLine = {speaker: "Narrator", text: "Night fell.", start: 0, end: 2};
  vnDraw(vnNarrCtx, 0.5, {cast: [], activeLines: [{index: 0, line: narrLine}], primaryLine: {index: 0, line: narrLine}});
  assert.ok(!vnNarrCtx.texts.some((t) => t.text === "Narrator"));
  assert.ok(vnNarrCtx.texts.some((t) => t.text === "Night" && t.font.startsWith("italic ")));

  // 2. RPG Box: omits duplicate speaker name inside box when speaker is on stage; uses serif + warm gold highlight.
  const rpgDraw = createDialogueExportRenderer({
    video: {subtitle_style: "rpg", subtitle_size: 100, avatar_size: 80, dialogue_opacity: 70},
    tracks: null, puppets: new Map(), width: 1280, height: 720, fps: 24,
  });
  const rpgCtx = makeCtx();
  const timedLine = {
    speaker: "Mia", text: "Onward!", start: 0, end: 2,
    words: {lead: "", items: [{text: "Onward!", start: 0, end: 1}]},
  };
  rpgDraw(rpgCtx, 0.5, {
    cast: [{key: "mia", name: "Mia", avatarId: "a1", slot: "left", speaking: true, highlighted: true}],
    activeLines: [{index: 0, line: timedLine}],
    primaryLine: {index: 0, line: timedLine},
  });
  assert.ok(!rpgCtx.texts.some((t) => t.text === "Mia"));
  assert.ok(rpgCtx.texts.some((t) => t.text === "Onward!" && t.fill === "#fde68a" && t.font.includes("Georgia")));

  // 3. Cinema: feathered gradient at low opacity, centered uppercase eyebrow when no avatars, no continue arrow.
  const cinDraw = createDialogueExportRenderer({
    video: {subtitle_style: "cinema", subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30},
    tracks: null, puppets: new Map(), width: 1280, height: 720, fps: 24,
  });
  const cinCtx = makeCtx();
  cinDraw(cinCtx, 0.5, {cast: [], activeLines: [{index: 0, line: miaLine}], primaryLine: {index: 0, line: miaLine}});
  assert.ok(cinCtx.texts.some((t) => t.text === "MIA" && t.align === "center"));
  assert.ok(!cinCtx.texts.some((t) => t.text === "▾"));
  assert.equal(cinCtx.gradients.length, 2);
  assert.equal(cinCtx.gradients[0].stops.at(-1)[1], "rgba(0, 0, 0, 0.000)");

  // 4. Classic via unified single-authority renderer: warm gold speaker prefix, narrator italics, 0% outline mode, live setConfig.
  const classicDraw = createDialogueExportRenderer({
    video: {subtitle_style: "classic", subtitle_size: 100, dialogue_opacity: 0},
    tracks: null, puppets: new Map(), width: 1280, height: 720, fps: 24,
  });
  assert.ok(classicDraw.bandFor({cast: []})?.y > 400);
  const strokes = [];
  const classicCtx = {
    ...makeCtx(),
    strokeText(text) { strokes.push(text); },
  };
  classicDraw(classicCtx, 0.5, {cast: [], activeLines: [{index: 0, line: miaLine}], primaryLine: {index: 0, line: miaLine}});
  assert.ok(classicCtx.texts.some((t) => t.text === "Mia: " && t.fill === "#fde68a"));
  assert.ok(strokes.includes("Hello"));
  assert.equal(classicDraw.setConfig({subtitleStyle: "vn", dialogueOpacity: 50}), true);
  assert.equal(classicDraw.setConfig({subtitleStyle: "vn", dialogueOpacity: 50}), false);
});

test("Broadcast CC silent SFX badges and untimed Kinetic Pop word boundaries advance during export", () => {
  const sounds = [{name: "rain", loop: true, start: 1.0, end: 6.0}];
  const before = resolveDialogueFrame([], new Map(), 0.5, "caption", {sounds});
  assert.deepEqual(before.sfx, []);
  assert.equal(nextSubtitleWordChange([], 0.5, {style: "caption", sounds}), 1.0);

  const during = resolveDialogueFrame([], new Map(), 1.2, "caption", {sounds});
  assert.deepEqual(during.sfx, ["[♪ rain]"]);
  assert.ok(Math.abs(nextSubtitleWordChange([], 1.2, {style: "caption", sounds}) - 3.501) < 1e-6);

  const after = resolveDialogueFrame([], new Map(), 3.6, "caption", {sounds});
  assert.deepEqual(after.sfx, []);

  const untimed = {speaker: "Mia", text: "One two three", start: 0, end: 3};
  assert.ok(Math.abs(nextSubtitleWordChange([untimed], 0.2, {style: "kinetic"}) - 1.0) < 1e-6);
  assert.ok(Math.abs(nextSubtitleWordChange([untimed], 1.2, {style: "kinetic"}) - 2.0) < 1e-6);
  assert.equal(nextSubtitleWordChange([untimed], 2.2, {style: "kinetic"}), Infinity);
});
