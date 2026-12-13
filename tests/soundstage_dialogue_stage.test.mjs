import test from "node:test";
import assert from "node:assert/strict";

import {
  buildSpeakerAvatarMap,
  computeStageCast,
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

test("normalizeDialogueStyle falls back to classic for unknown values", () => {
  assert.equal(normalizeDialogueStyle("vn"), "vn");
  assert.equal(normalizeDialogueStyle("RPG"), "rpg");
  assert.equal(normalizeDialogueStyle("cinema"), "cinema");
  assert.equal(normalizeDialogueStyle("unknown"), "classic");
  assert.equal(normalizeDialogueStyle(""), "classic");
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
