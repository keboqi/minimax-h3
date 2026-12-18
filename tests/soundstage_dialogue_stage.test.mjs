import test from "node:test";
import assert from "node:assert/strict";
import {createUnifiedSubtitleRenderer} from "../h3_ui/soundstage/page/subtitle_renderer.js";

import {
  DEFAULT_AVATAR_SIZE,
  DEFAULT_DIALOGUE_OPACITY,
  DEFAULT_DIALOGUE_STYLE,
  buildSpeakerAvatarMap,
  computeStageCast,
  createDialogueStage,
  dialogueRoster,
  normalizeDialogueStyle,
  sampleSpeakerLip,
} from "../h3_ui/soundstage/page/dialogue_stage.js";

const SPEAKERS = [
  { slot: 0, name: "Mia", avatar: { avatar_id: "host-rin", enabled: true, flip_x: false } },
  { slot: 1, name: "Leo", avatar: { avatar_id: "host-ren", enabled: true, flip_x: true } },
  { slot: 2, name: "Kenji", avatar: { avatar_id: "host-kenji", enabled: true, flip_x: false } },
  { slot: 3, name: "Narrator", avatar: { avatar_id: "", enabled: true, flip_x: false } },
  { slot: 4, name: "Hidden", avatar: { avatar_id: "host-mio", enabled: false, flip_x: false } },
];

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

test("classic style returns no avatars on stage", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  const res = computeStageCast(LINES, map, 1.0, "classic");
  assert.equal(res.cast.length, 0);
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

test("3-character conversation uses 3 slots in vn landscape and caps at 2 in portrait/cinema", () => {
  const map = buildSpeakerAvatarMap(SPEAKERS);
  const vnLand = computeStageCast(LINES, map, 10.0, "vn", { portrait: false });
  assert.equal(vnLand.cast.length, 3);
  assert.deepEqual(vnLand.cast.map((c) => c.slot), ["left", "center", "right"]);

  const vnPort = computeStageCast(LINES, map, 10.0, "vn", { portrait: true });
  assert.equal(vnPort.cast.length, 2);

  const cinema = computeStageCast(LINES, map, 10.0, "cinema");
  assert.equal(cinema.cast.length, 2);
  assert.deepEqual(cinema.cast.map((c) => c.slot), ["right", "left"]);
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
