import test from "node:test";
import rich from "../h3_ui/page_static/rich_subtitles.js";
import assert from "node:assert/strict";
import {activeSoundCaptions, createUnifiedSubtitleRenderer, fitMinCanvasSize} from "../h3_ui/soundstage/page/subtitle_renderer.js";

import {
  DEFAULT_AVATAR_SIZE,
  DEFAULT_DIALOGUE_OPACITY,
  DEFAULT_DIALOGUE_STYLE,
  DIALOGUE_STYLES,
  buildSpeakerAvatarMap,
  computeStageCast,
  createDialogueStage,
  dialogueRoster,
  normalizeDialogueStyle,
  sampleSpeakerLip,
  styleUsesAvatars,
} from "../h3_ui/soundstage/page/dialogue_stage.js";

const SPEAKERS = [
  { slot: 0, name: "Mia", avatar: { avatar_id: "host-rin", enabled: true, flip_x: false } },
  { slot: 1, name: "Leo", avatar: { avatar_id: "host-ren", enabled: true, flip_x: true } },
  { slot: 2, name: "Kenji", avatar: { avatar_id: "host-kenji", enabled: true, flip_x: false } },
  { slot: 3, name: "Narrator", avatar: { avatar_id: "", enabled: true, flip_x: false } },
  { slot: 4, name: "Hidden", avatar: { avatar_id: "host-mio", enabled: false, flip_x: false } },
];

test("avatar hold expires independently of text and responds to edits on a paused frame", () => {
  const lines = [{ speaker: "Mia", start: 0, end: 2, text: "Hello" }];
  for (const [resolve, map] of [
    [computeStageCast, buildSpeakerAvatarMap(SPEAKERS)],
    [rich.computeStageCast, rich.videoAvatarMap({ show_avatar: true, avatar_mode: "per_speaker", speaker_avatars: { Mia: "host-rin" } })],
    [rich.computeStageCast, rich.videoAvatarMap({ show_avatar: true, avatar_mode: "single", avatar_id: "host-rin" })],
  ]) {
    const at = (time, avatarHold) => resolve(lines, map, time, "rpg", { avatarHold });
    assert.equal(at(1, 0).cast.length, 1);
    assert.equal(at(2, 0).cast.length, 0);
    assert.equal(at(2, 0).primaryLine.line, lines[0]);
    assert.equal(at(2, 6).cast.length, 1);
    assert.equal(at(7.99, 6).cast.length, 1);
    assert.equal(at(8, 6).cast.length, 1);
    assert.equal(at(8.01, 6).cast.length, 0);
    assert.equal(at(8.01, 12).cast.length, 1);
    assert.equal(at(8.01, 0).cast.length, 0);
    assert.equal(at(19.99).cast.length, 1);
    assert.equal(at(20.01).cast.length, 0);
    assert.equal(at(20.01, 23).cast.length, 1);
    assert.equal(at(25.01, 23).cast.length, 0);
  }
});

const LINES = [
  { speaker: "Mia", start: 0.0, end: 2.5, text: "Welcome back to the harbor." },
  { speaker: "Leo", start: 2.8, end: 5.2, text: "Took me long enough to get here." },
  { speaker: "Mia", start: 4.5, end: 6.5, text: "Watch out!" }, // overlaps Leo at 4.5..5.2
  { speaker: "Narrator", start: 7.0, end: 9.0, text: "The rain grew heavier." },
  { speaker: "Kenji", start: 9.5, end: 12.0, text: "We should move inside." },
];

test("dialogue shares a scene until a speech, caption hold or conversation boundary", () => {
  const lines = [LINES[4], LINES[0]];
  const {avatarMap, ids} = dialogueRoster(lines, SPEAKERS);
  assert.deepEqual(ids, new Set(["host-kenji", "host-rin"]));
  const at = time => computeStageCast(lines, avatarMap, time, "vn");
  const first = at(0);
  assert.equal(first.cast[0].name, "Mia");
  assert.equal(at(2), first);
  assert.equal(at(2.5).activeLines.length, 0);
  assert.equal(at(3).primaryLine.index, 1);
  assert.equal(at(3.1).primaryLine, null);
  assert.equal(at(20.5).cast.length, 2);
  assert.deepEqual(at(20.51).cast.map(c => c.name), ["Kenji"]);
  assert.equal(at(1).primaryLine.index, 1);
});

test("dialogue subtitles still appear without assigned avatars", () => {
  const scene = computeStageCast(LINES, new Map(), 4.8, "cinema");
  assert.deepEqual(scene.cast, []);
  assert.deepEqual(scene.activeLines.map(entry => entry.index), [1, 2]);
});

test("only paused hosts own an animation loop and switching away cancels it", async () => {
  const queued = new Map();
  let id = 0;
  globalThis.requestAnimationFrame = fn => { queued.set(++id, fn); return id; };
  globalThis.cancelAnimationFrame = key => queued.delete(key);
  const h = () => ({
    dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    append(child) { child.parentElement = this; }, replaceChildren() {}, remove() {},
  });
  globalThis.window = {devicePixelRatio: 1};
  globalThis.document = {createElement: () => ({setAttribute() {}, getContext: () => null})};
  const stage = createDialogueStage({h, loadHost: async () => ({})});
  const args = {stageEl: h(), style: "vn", subtitles: true, lines: LINES, speakers: SPEAKERS, time: 1};
  try {
    stage.sync({...args, playing: true});
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(queued.size, 0);
    stage.sync({...args, playing: false});
    stage.sync({...args, playing: false});
    assert.equal(queued.size, 1);
    stage.sync({...args, playing: true});
    assert.equal(queued.size, 0);
    stage.sync({...args, playing: false});
    stage.sync({...args, style: "classic"});
    assert.equal(queued.size, 1);
    stage.sync({...args, subtitles: false});
    assert.equal(queued.size, 0);
  } finally {
    stage.destroy();
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
    delete globalThis.document;
    delete globalThis.window;
  }
});

test("a returning host keeps one seat across expired turns, third speakers and seeks", () => {
  const lines = [...LINES, {...LINES[1], start: 24, end: 29}, {...LINES[0], start: 48, end: 50}];
  for (const style of ["vn", "rpg", "cinema"]) {
    const map = buildSpeakerAvatarMap(SPEAKERS);
    const seats = new Map();
    for (const t of [1, 3, 10, 24, 49, 4.8, 25, 2]) {
      const {cast} = computeStageCast(lines, map, t, style);
      assert.ok(cast.some(c => c.speaking));
      assert.equal(new Set(cast.map(c => c.slot)).size, cast.length);
      for (const c of cast) {
        if (seats.has(c.key)) assert.equal(c.slot, seats.get(c.key));
        seats.set(c.key, c.slot);
      }
    }
    assert.equal(seats.size, 3);
  }
});

test("speaker labels follow their avatars in single and overlapping captions", () => {
  const labels = [];
  const ctx = new Proxy({
    measureText: text => ({width: text.length * 10}),
    fillText(text, x) { labels.push([text, x]); },
    createLinearGradient: () => ({addColorStop() {}}),
  }, {get: (obj, key) => obj[key] ?? (() => {})});
  for (const style of ["cinema", "vn", "rpg"]) {
    const draw = createUnifiedSubtitleRenderer({video: {subtitle_style: style}, width: 1280, height: 720});
    const map = buildSpeakerAvatarMap(SPEAKERS);
    for (const t of [3.5, 4.8]) {
      if (style === "rpg" && t === 3.5) continue; // RPG single-name tags are painted by the puppet rig.
      labels.length = 0;
      draw(ctx, t, computeStageCast(LINES, map, t, style));
      assert.ok(labels.some(([s, x]) => s.toLowerCase() === "leo" && x > 640));
      if (t === 4.8) assert.ok(labels.some(([s, x]) => s === "Mia:" && x < 640));
    }
  }
});

test("normalizeDialogueStyle falls back to cinema default for unknown values", () => {
  assert.equal(DEFAULT_DIALOGUE_STYLE, "cinema");
  assert.equal(DEFAULT_AVATAR_SIZE, 50);
  assert.equal(DEFAULT_DIALOGUE_OPACITY, 30);
  assert.equal(normalizeDialogueStyle("classic"), "classic");
  assert.equal(normalizeDialogueStyle("vn"), "vn");
  assert.equal(normalizeDialogueStyle("RPG"), "rpg");
  assert.equal(normalizeDialogueStyle("cinema"), "cinema");
  assert.equal(normalizeDialogueStyle("unknown"), "cinema");
  assert.equal(normalizeDialogueStyle(""), "cinema");
  assert.equal(normalizeDialogueStyle(undefined), "cinema");
});

test("buildSpeakerAvatarMap includes only enabled speakers with an avatar_id", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  assert.equal(map.size, 3);
  assert.equal(map.get("mia").avatarId, "host-rin");
  assert.equal(map.get("leo").flipX, true);
  assert.equal(map.has("narrator"), false);
  assert.equal(map.has("hidden"), false);
});

test("classic style includes assigned avatars", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  const res = computeStageCast(LINES, map, 1.0, "classic");
  assert.equal(res.cast.length, 1);
});

test("visual novel keeps conversing characters in stable left/right slots and dims listener", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  // At t=3.5, Leo is speaking and Mia spoke recently -> Mia stays left (dimmed), Leo is right (speaking)
  const res = computeStageCast(LINES, map, 3.5, "vn");
  assert.equal(res.cast.length, 2);
  assert.deepEqual(
    res.cast.map((c) => [c.name, c.slot, c.speaking, c.highlighted]),
    [
      ["Mia", "left", false, false],
      ["Leo", "right", true, true],
    ],
  );
});

test("overlapping speech highlights both active speakers simultaneously", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  // At t=4.8, both Leo (2.8..5.2) and Mia (4.5..6.5) are speaking together
  const res = computeStageCast(LINES, map, 4.8, "rpg");
  assert.equal(res.activeLines.length, 2);
  assert.equal(res.cast.length, 2);
  assert.equal(res.cast.every((c) => c.speaking && c.highlighted), true);
});

test("narrator line dims on-stage characters without removing them mid-conversation", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  const res = computeStageCast(LINES, map, 7.5, "vn");
  assert.equal(res.cast.length, 2);
  assert.equal(res.cast.every((c) => !c.speaking && !c.highlighted), true);
});

test("3-character conversation keeps its seats in portrait and cinema", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  const vnLand = computeStageCast(LINES, map, 10.0, "vn", { portrait: false });
  assert.equal(vnLand.cast.length, 3);
  assert.deepEqual(vnLand.cast.map((c) => c.slot), ["left", "center", "right"]);

  const vnPort = computeStageCast(LINES, map, 10.0, "vn", { portrait: true });
  assert.equal(vnPort.cast.length, 3);

  const cinema = computeStageCast(LINES, map, 10.0, "cinema");
  assert.equal(cinema.cast.length, 3);
  assert.deepEqual(cinema.cast.map((c) => c.slot), ["left", "center", "right"]);
});

test("sampleSpeakerLip reads 30Hz tracks and falls back to synthetic speech", () => {
  const tracks = {
    fps: 30,
    speakers: {
      mia: { mouth: [0.0, 0.4, 0.85], vowel: [0.0, -0.3, 0.6] },
    },
  };
  const s = sampleSpeakerLip("mia", 2 / 30, [], tracks);
  assert.equal(s.mouthOpen, 0.85);
  assert.equal(s.vowel, 0.6);

  const fallback = sampleSpeakerLip("leo", 3.2, [{ index: 1, line: LINES[1] }], null);
  assert.ok(fallback.mouthOpen > 0.1);
});

test("simultaneously speaking characters steal an idle seat instead of evicting each other", () => {
  const speakers = [
    { slot: 0, name: "Vale", avatar: { avatar_id: "av-vale", enabled: true } },
    { slot: 1, name: "Rue", avatar: { avatar_id: "av-rue", enabled: true } },
    { slot: 2, name: "Finch", avatar: { avatar_id: "av-finch", enabled: true } },
  ];
  speakers.push({ slot: 3, name: "Ash", avatar: { avatar_id: "av-ash", enabled: true } });
  // Then Finch and Vale speak simultaneously while Rue is silent.
  const lines = [
    { speaker: "Vale", start: 0, end: 2, text: "Welcome." },
    { speaker: "Rue", start: 2.2, end: 4, text: "Indeed." },
    { speaker: "Ash", start: 4.1, end: 4.8, text: "Yes." },
    { speaker: "Finch", start: 5, end: 7, text: "Objection!" },
    { speaker: "Vale", start: 5.5, end: 7.5, text: "Going twice!" },
  ];
  const map = buildSpeakerAvatarMap(speakers);
  for (const style of ["rpg", "cinema"]) {
    const { cast } = computeStageCast(lines, map, 6.0, style);
    const names = new Set(cast.map((c) => c.name));
    assert.equal(names.has("Vale"), true);
    assert.equal(names.has("Finch"), true);
    assert.deepEqual(new Set(cast.filter(c => c.speaking).map(c => c.name)), new Set(["Vale", "Finch"]));
  }
});

test("cinematic wraps long lines at 50% avatar scale without truncating and aligns right-slot text", () => {
  const drawn = [];
  const stroked = [];
  const ctx = new Proxy({
    measureText: (text) => ({ width: text.length * 11 }),
    fillText(text, x, y) { drawn.push({ text, x, y }); },
    strokeText(text, x, y) { stroked.push({ text, x, y }); },
    createLinearGradient: () => ({ addColorStop() {} }),
  }, { get: (obj, key) => obj[key] ?? (() => {}) });

  const draw = createUnifiedSubtitleRenderer({
    video: { subtitle_style: "cinema", subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30 },
    width: 1280,
    height: 720,
  });
  const longLine = {
    speaker: "Rue",
    start: 0,
    end: 5,
    text: "To make your own cut, pull the project into Workshop, inspect the shots and change a cue. Try sending that whale the other way.",
  };
  const cast = [
    { key: "vale", name: "Vale", avatarId: "av-vale", slot: "left", speaking: false, highlighted: false },
    { key: "rue", name: "Rue", avatarId: "av-rue", slot: "right", speaking: true, highlighted: true },
  ];
  draw(ctx, 1.0, { cast, activeLines: [{ index: 0, line: longLine }], primaryLine: { index: 0, line: longLine } });
  const joined = drawn.map((d) => d.text).join("").replace(/\s+/g, " ");
  assert.match(joined, /whale the other way\./);
  assert.ok(stroked.length > 0, "low box opacity should apply subtle text outline");
  const lastBody = drawn.find((d) => d.text.includes("whale"));
  assert.ok(lastBody && lastBody.x > 400, "right-slot speaker text should align right toward avatar");
});

test("all 4 styles render 3 simultaneous speakers, right-align right-slot overlap text, and trim punctuation space", () => {
  const threeLines = [
    {
      speaker: "Duke",
      start: 1,
      end: 3,
      text: "I bid one pearl .",
      words: {
        items: [
          { text: "I ", start: 1.0, end: 1.2 },
          { text: "bid ", start: 1.2, end: 1.5 },
          { text: "one ", start: 1.5, end: 1.8 },
          { text: "pearl ", start: 1.8, end: 2.2 },
          { text: " .", start: 2.2, end: 2.4 },
        ],
      },
    },
    { speaker: "Finch", start: 1, end: 3, text: "I bid one pearl !" },
    { speaker: "Pearl", start: 1, end: 3, text: "I bid one pearl ." },
  ];
  const cast = [
    { key: "finch", name: "Finch", avatarId: "av-finch", slot: "left", speaking: true, highlighted: true },
    { key: "duke", name: "Duke", avatarId: "av-duke", slot: "right", speaking: true, highlighted: true },
  ];
  const activeLines = threeLines.map((line, index) => ({ index, line }));

  for (const style of ["classic", "vn", "rpg", "cinema"]) {
    const drawn = [];
    const ctx = new Proxy({
      measureText: (text) => ({ width: text.length * 10 }),
      fillText(text, x, y) { drawn.push({ text, x, y }); },
      createLinearGradient: () => ({ addColorStop() {} }),
    }, { get: (obj, key) => obj[key] ?? (() => {}) });
    const draw = createUnifiedSubtitleRenderer({
      video: { subtitle_style: style, subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30 },
      width: 1280,
      height: 720,
    });
    draw(ctx, 1.9, { cast: style === "classic" ? [] : cast, activeLines, primaryLine: activeLines[2] });
    const full = drawn.map((d) => d.text).join("");
    assert.ok(full.includes("Duke"), `${style} should show Duke`);
    assert.ok(full.includes("Finch"), `${style} should show Finch`);
    assert.ok(full.includes("Pearl"), `${style} should show Pearl`);
    assert.equal(full.includes("pearl ."), false, `${style} should strip space before period`);
    assert.equal(full.includes("pearl !"), false, `${style} should strip space before exclamation`);
    if (style !== "classic") {
      const dukeWord = drawn.find((d) => d.text.trim() === "pearl" && d.y === drawn.find((l) => l.text === "Duke")?.y);
      assert.ok(dukeWord && dukeWord.x > 600, `${style} right-slot overlap text should sit near right-aligned Duke label`);
    }
  }
});

test("all 5 new subtitle styles normalize, respect avatar mode, and render cleanly", () => {
  const newStyles = ["ensemble", "bubble", "kinetic", "lower_third", "caption"];
  for (const s of newStyles) {
    assert.equal(DIALOGUE_STYLES.includes(s), true);
    assert.equal(normalizeDialogueStyle(s), s);
  }
  assert.equal(styleUsesAvatars("ensemble"), true);
  assert.equal(styleUsesAvatars("bubble"), true);
  assert.equal(styleUsesAvatars("lower_third"), true);
  assert.equal(styleUsesAvatars("kinetic"), true);
  assert.equal(styleUsesAvatars("caption"), true);
  assert.equal(styleUsesAvatars("classic"), true);

  const lines = [
    { speaker: "Duke", start: 1, end: 3, text: "I bid one pearl.", cues: "stress" },
    { speaker: "Finch", start: 1, end: 3, text: "I bid one pearl!", cues: "fast" },
    { speaker: "Pearl", start: 1, end: 3, text: "I bid one pearl.", cues: "whisper" },
  ];
  const activeLines = lines.map((line, index) => ({ index, line }));
  const cast = [
    { key: "duke", name: "Duke", avatarId: "av-duke", slot: "left", speaking: true, highlighted: true },
    { key: "finch", name: "Finch", avatarId: "av-finch", slot: "center", speaking: true, highlighted: true },
    { key: "pearl", name: "Pearl", avatarId: "av-pearl", slot: "right", speaking: true, highlighted: true },
  ];
  const sounds = [
    { name: "gavel_strike", start: 1.5, end: 2.6, loop: false },
    { name: "auction_murmur", start: 0.5, end: 30, loop: true },
  ];

  assert.deepEqual(activeSoundCaptions(sounds, 2.0), ["[gavel strike]", "[♪ auction murmur]"]);
  assert.deepEqual(activeSoundCaptions(sounds, 6.0), []);

  for (const style of newStyles) {
    const drawn = [];
    const ctx = new Proxy({
      measureText: (text) => ({ width: text.length * 10 }),
      fillText(text, x, y) { drawn.push({ text, x, y }); },
      createLinearGradient: () => ({ addColorStop() {} }),
    }, { get: (obj, key) => obj[key] ?? (() => {}) });
    const draw = createUnifiedSubtitleRenderer({
      video: { subtitle_style: style, subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30 },
      width: 1280,
      height: 720,
    });
    const ok = draw(ctx, 2.0, {
      cast: styleUsesAvatars(style) ? cast : [],
      activeLines,
      primaryLine: activeLines[0],
      sounds,
    });
    assert.equal(ok, true, `${style} should render`);
    const textAll = drawn.map((d) => d.text).join(" ");
    assert.match(textAll, /pearl/i, `${style} should render dialogue text`);
    if (style === "caption") {
      assert.match(textAll, /\[gavel strike\]/, "caption should render active SFX badge");
    }
    if (style === "lower_third") {
      assert.match(textAll, /STRESS/, "lower_third should render cue tag badge");
    }
  }
});

test("small stage avatars preserve offscreen rig aspect ratio uniformly", () => {
  const prevAvatar = globalThis.H3PodcastAvatar;
  const prevDocument = globalThis.document;
  class FakeRig {
    constructor() { this.seat = -1; this.speechEnergy = 0; this.mirrored = false; }
    step() {}
  }
  class FakeRenderer {
    constructor(canvas) { this.canvas = canvas; this.puppet = null; this.flipX = false; }
    setPuppet(puppet, {flipX = false} = {}) { this.puppet = puppet; this.flipX = flipX; }
    render() {}
  }
  globalThis.H3PodcastAvatar = { HostRigState: FakeRig, PuppetCanvasRenderer: FakeRenderer };
  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, "canvas");
      return { width: 0, height: 0 };
    },
  };
  try {
    const puppet = { id: "host-rue" };
    const line = { speaker: "Rue", start: 0, end: 3, text: "I bid my voice." };
    const activeLines = [{ index: 0, line }];
    const cast = [{ key: "rue", name: "Rue", avatarId: "host-rue", slot: "left", speaking: true, highlighted: true }];
    for (const [width, height] of [[460, 259], [981, 552]]) {
      for (const style of ["caption", "cinema", "vn"]) {
        const draws = [];
        const ctx = new Proxy({
          measureText: (text) => ({ width: text.length * 8 }),
          drawImage(img, sx, sy, sw, sh) { draws.push({ img, sx, sy, sw, sh }); },
          createLinearGradient: () => ({ addColorStop() {} }),
        }, { get: (obj, key) => obj[key] ?? (() => {}) });
        const draw = createUnifiedSubtitleRenderer({
          video: { subtitle_style: style, subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30 },
          getPuppet: () => puppet,
          width,
          height,
        });
        const ok = draw(ctx, 1.0, { cast, activeLines, primaryLine: activeLines[0], sounds: [] });
        assert.equal(ok, true, `${style} at ${width}x${height} should render`);
        assert.ok(draws.length > 0, `${style} at ${width}x${height} should draw avatar rig`);
        for (const { img, sw, sh } of draws) {
          assert.ok(Math.min(img.width, img.height) >= 120, `${style} at ${width}x${height} rig should stay >= 120px on shorter side`);
          const rigAspect = img.width / img.height;
          const dstAspect = sw / sh;
          assert.ok(
            Math.abs(rigAspect - dstAspect) < 0.02,
            `${style} at ${width}x${height} aspect mismatch: rig=${img.width}x${img.height} (${rigAspect.toFixed(3)}) vs dst=${sw.toFixed(1)}x${sh.toFixed(1)} (${dstAspect.toFixed(3)})`,
          );
        }
      }
    }
  } finally {
    if (prevAvatar === undefined) delete globalThis.H3PodcastAvatar;
    else globalThis.H3PodcastAvatar = prevAvatar;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
  }
});

test("dialogue stage syncs canvas buffer immediately from live stage dimensions", () => {
  const createdCanvas = { width: 0, height: 0, setAttribute() {}, getContext: () => new Proxy({
    measureText: (text) => ({ width: text.length * 8 }),
    createLinearGradient: () => ({ addColorStop() {} }),
  }, { get: (obj, key) => obj[key] ?? (() => {}) }) };
  const stageEl = {
    clientWidth: 460,
    clientHeight: 259,
    dataset: {},
    classList: { toggle() {} },
    querySelectorAll: () => [],
    append(child) { child.parentElement = this; },
    replaceChildren() {},
    remove() {},
  };
  const h = () => ({
    dataset: {},
    classList: { toggle() {} },
    querySelectorAll: () => [],
    append(child) { child.parentElement = this; },
    replaceChildren() {},
    remove() {},
  });
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.document = { createElement: () => createdCanvas };
  const stage = createDialogueStage({ h, loadHost: async () => ({}) });
  try {
    stage.sync({ stageEl, style: "caption", subtitles: true, lines: LINES, speakers: SPEAKERS, time: 1, playing: true });
    assert.equal(createdCanvas.width, 460);
    assert.equal(createdCanvas.height, 259);
    // Simulate reparent/resize before ResizeObserver delivers a callback
    stageEl.clientWidth = 981;
    stageEl.clientHeight = 552;
    stage.sync({ stageEl, style: "caption", subtitles: true, lines: LINES, speakers: SPEAKERS, time: 1, playing: true });
    assert.equal(createdCanvas.width, 981);
    assert.equal(createdCanvas.height, 552);
  } finally {
    stage.destroy();
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
    delete globalThis.document;
    delete globalThis.window;
  }
});

test("fitMinCanvasSize preserves aspect ratio for landscape, portrait, and large dimensions", () => {
  assert.deepEqual(fitMinCanvasSize(80, 45, 120), { w: 213, h: 120 });
  assert.deepEqual(fitMinCanvasSize(45, 80, 120), { w: 120, h: 213 });
  assert.deepEqual(fitMinCanvasSize(320, 180, 120), { w: 320, h: 180 });
  assert.deepEqual(fitMinCanvasSize(0, 0, 68), { w: 68, h: 68 });
});

test("all subtitle styles draw each simultaneous host once in landscape and portrait", t => {
  const previous = { document: globalThis.document, avatar: globalThis.H3PodcastAvatar };
  t.after(() => {
    globalThis.document = previous.document;
    globalThis.H3PodcastAvatar = previous.avatar;
  });
  globalThis.document = { createElement: () => ({}) };
  globalThis.H3PodcastAvatar = {
    HostRigState: class { step() {} },
    PuppetCanvasRenderer: class {
      constructor(canvas) { this.canvas = canvas; }
      setPuppet(puppet) { this.puppet = puppet; this.canvas.id = puppet.id; }
      render() {}
    },
  };
  for (const count of [2, 3, 4]) {
    const lines = Array.from({length: count}, (_, i) => ({speaker: "S" + i, start: 0, end: 2, text: "Hello"}));
    const speakers = lines.map(({speaker}, i) => ({name: speaker, avatar: {avatar_id: "host" + i}}));
    const assignments = Object.fromEntries(speakers.map(s => [s.name, s.avatar.avatar_id]));
    const opts = {show_avatar: true, avatar_mode: "per_speaker", speaker_avatars: assignments};
    for (const [resolve, create, map] of [
      [computeStageCast, createUnifiedSubtitleRenderer, buildSpeakerAvatarMap(speakers)],
      [rich.computeStageCast, rich.createUnifiedSubtitleRenderer, rich.videoAvatarMap(opts)],
    ]) {
      for (const style of DIALOGUE_STYLES) {
        for (const [width, height, size] of [
          [1280, 720, 50], [720, 1280, 50], [1280, 720, 160], [720, 1280, 160],
        ]) {
          const scene = resolve(lines, map, 1, style, {portrait: height > width});
          const label = [style, width, count, size].join("/");
          assert.equal(scene.cast.length, count, label);
          const rects = [];
          const captions = [];
          let offsetY = 0;
          const stack = [];
          const ctx = new Proxy({
            measureText: text => ({width: text.length * 8}),
            save() { stack.push(offsetY); },
            restore() { offsetY = stack.pop(); },
            translate(x, y) { offsetY += y; },
            fillText(text, x, y) {
              if (text.trim() === "Hello") captions.push({x, y: y + offsetY});
            },
            drawImage: (img, x, y, w, h) => rects.push({id: img.id, x, y: y + offsetY, w, h}),
            createLinearGradient: () => ({addColorStop() {}}),
          }, {get: (obj, key) => obj[key] ?? (() => {})});
          const draw = create({
            video: {...opts, subtitle_style: style, avatar_size: size},
            getPuppet: id => ({id}), width, height,
          });
          draw(ctx, 1, scene);
          assert.deepEqual(rects.map(r => r.id).sort(), Object.values(assignments), label);
          const flanked = ["classic", "cinema", "rpg"].includes(style);
          for (const [i, {x, y, w, h}] of rects.entries()) {
            assert.ok(w > 0 && h > 0 && x >= 0 && y >= 0 && x + w <= width + 0.01 && y + h <= height + 0.01, label);
            for (const r of rects.slice(i + 1)) {
              assert.ok(x + w <= r.x + 0.01 || r.x + r.w <= x + 0.01 ||
                y + h <= r.y + 0.01 || r.y + r.h <= y + 0.01, label);
            }
            if (flanked) assert.ok(x + w <= width * 0.31 || x >= width * 0.69, label);
            if (style === "lower_third") assert.equal(w, h, label);
          }
          if (style === "kinetic") {
            const mid = rects.reduce((sum, r) => sum + r.x + r.w / 2, 0) / count;
            assert.ok(Math.abs(mid - width / 2) < 1, label);
          }
          if (style === "bubble" || style === "ensemble") {
            assert.equal(captions.length, count, label);
            assert.ok(captions.every(c => c.y > height * 0.8), label);
          }
          if (count !== 2) continue;
          // After a third speaker leaves, a remaining host may still have the center seat.
          for (const slots of [["left", "center"], ["center", "right"]]) {
            rects.length = captions.length = 0;
            const cast = scene.cast.map((entry, i) => ({
              ...entry, slot: slots[i], speaking: !i, highlighted: !i,
            }));
            draw(ctx, 1, {cast, activeLines: scene.activeLines.slice(0, 1), primaryLine: scene.activeLines[0]});
            const activeOnly = ["bubble", "kinetic", "lower_third"].includes(style);
            assert.equal(rects.length, activeOnly ? 1 : 2, label);
            if (activeOnly) assert.equal(rects[0].id, "host0", label);
            const [left, right] = rects.sort((a, b) => a.x - b.x);
            if (flanked) assert.ok(left.x < width * 0.05 && right.x + right.w > width * 0.95, label);
            assert.ok(captions.length, label);
            for (const {x, y} of captions) {
              if (style === "vn" || style === "ensemble") {
                assert.ok(y >= Math.max(left.y + left.h, right.y + right.h), label);
              } else if (flanked) {
                assert.ok(x > left.x + left.w && x < right.x, label);
              } else if (style === "caption") {
                assert.ok(x > right.x + right.w, label);
              }
              assert.ok(y > height * 0.75 && y < height, label);
            }
          }
        }
      }
    }
  }
});

test("lower_third renders narrator avatar when the narrator has an enabled avatar", (t) => {
  const prevAvatar = globalThis.H3PodcastAvatar;
  const prevDocument = globalThis.document;
  t.after(() => {
    if (prevAvatar === undefined) delete globalThis.H3PodcastAvatar;
    else globalThis.H3PodcastAvatar = prevAvatar;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
  });
  globalThis.document = { createElement: () => ({}) };
  globalThis.H3PodcastAvatar = {
    HostRigState: class { step() {} },
    PuppetCanvasRenderer: class {
      constructor(canvas) { this.canvas = canvas; }
      setPuppet(puppet) { this.puppet = puppet; this.canvas.id = puppet.id; }
      render() {}
    },
  };
  const speakers = [
    { slot: 0, name: "Narrator", avatar: { avatar_id: "host-narrator", enabled: true, flip_x: false } },
  ];
  const lines = [
    { speaker: "Narrator", start: 0, end: 4, text: "The beam hits two parallel lines." },
  ];
  const map = buildSpeakerAvatarMap(speakers);
  const scene = computeStageCast(lines, map, 1.0, "lower_third");
  assert.equal(scene.cast.length, 1);

  const rects = [];
  const texts = [];
  const ctx = new Proxy({
    measureText: (text) => ({ width: text.length * 8 }),
    fillText(text, x, y) { texts.push({ text, x, y }); },
    drawImage: (img, x, y, w, h) => rects.push({ id: img.id, x, y, w, h }),
    createLinearGradient: () => ({ addColorStop() {} }),
  }, { get: (obj, key) => obj[key] ?? (() => {}) });

  const draw = createUnifiedSubtitleRenderer({
    video: { subtitle_style: "lower_third", subtitle_size: 100, avatar_size: 50, dialogue_opacity: 30 },
    getPuppet: (id) => ({ id }),
    width: 1280,
    height: 720,
  });
  const ok = draw(ctx, 1.0, scene);
  assert.equal(ok, true);
  assert.equal(rects.length, 1, "lower_third should render narrator avatar medallion");
  assert.equal(rects[0].id, "host-narrator");
  assert.equal(rects[0].w, rects[0].h);
  assert.ok(texts.some((t) => t.text.includes("parallel")), "lower_third should still render narrator text");
  assert.equal(texts.some((t) => t.text.toUpperCase() === "NARRATOR"), false, "lower_third should keep omitting narrator name header");
});
