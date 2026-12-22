import assert from "node:assert/strict";
import test from "node:test";
import RS from "../h3_ui/page_static/rich_subtitles.js";

test("video subtitle options preserve explicit settings and infer legacy opacity", () => {
  assert.equal(RS.videoSubtitleOptions().opacity, 66);
  assert.equal(RS.videoSubtitleOptions({ style: "vn" }).opacity, 30);
  assert.equal(RS.videoSubtitleOptions({ backdrop: false }).opacity, 0);
  const settings = RS.videoSubtitleOptions({
    style: " RPG ", opacity: 0, backdrop: true, karaoke: false,
    default_speaker: " Host ", avatar_flip_x: true,
  });
  assert.equal(settings.style, "rpg");
  assert.equal(settings.opacity, 0);
  assert.equal(settings.karaoke, false);
  assert.equal(settings.default_speaker, "Host");
  assert.equal(settings.avatar_flip_x, true);
  assert.deepEqual(RS.videoSubtitleOptions(settings), settings);
});

function mockCanvasContext() {
  const texts = [];
  const rects = [];
  const ctx = {
    font: "",
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "miter",
    textAlign: "left",
    textBaseline: "top",
    shadowColor: "",
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    filter: "",
    globalAlpha: 1,
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    quadraticCurveTo() {},
    arc() {},
    clip() {},
    fill() {},
    stroke() {},
    clearRect() {},
    rect(x, y, w, h) { rects.push({ x, y, w, h }); },
    roundRect(x, y, w, h) { rects.push({ x, y, w, h }); },
    fillRect(x, y, w, h) { rects.push({ x, y, w, h }); },
    strokeText() {},
    drawImage() {},
    createLinearGradient() { return { addColorStop() {} }; },
    measureText(text) {
      const m = /(\d+(?:\.\d+)?)px/.exec(this.font || "");
      const px = m ? Number(m[1]) : 16;
      return { width: String(text || "").length * px * 0.56 };
    },
    fillText(text, x, y) {
      texts.push({ text: String(text), x, y, fillStyle: this.fillStyle, font: this.font });
    },
  };
  return { ctx, texts, rects };
}

test("all 9 styles render cleanly without avatars, with speaker ON (default Narrator) and speaker OFF", () => {
  const lineUnnamed = {
    speaker: "",
    text: "Hello world from storyboard",
    start: 0,
    end: 3,
    words: [
      { text: "Hello", start: 0.0, end: 0.5 },
      { text: "world", start: 0.6, end: 1.1 },
      { text: "from", start: 1.2, end: 1.5 },
      { text: "storyboard", start: 1.6, end: 2.5 },
    ],
    secondary: {
      text: "来自故事板的问候",
      start: 0,
      end: 3,
    },
  };

  for (const style of RS.DIALOGUE_STYLES) {
    // Speaker ON -> unnamed line defaults to "Narrator"
    const on = mockCanvasContext();
    const rOn = RS.createUnifiedSubtitleRenderer({
      video: {
        subtitle_style: style,
        subtitle_size: 100,
        dialogue_opacity: 40,
        karaoke: true,
        show_speaker: true,
        default_speaker: "Narrator",
        show_avatar: false,
      },
      width: 1280,
      height: 720,
    });
    const drewOn = rOn(on.ctx, 0.8, {
      cast: [],
      activeLines: [{ index: 0, line: lineUnnamed }],
      primaryLine: { index: 0, line: lineUnnamed },
      sounds: [],
    });
    assert.equal(drewOn, true, `style ${style} should draw with speaker ON`);
    const joinedOn = on.texts.map((t) => t.text).join(" ");
    assert.match(joinedOn, /Narrator/i, `style ${style} should show default Narrator when speaker ON`);
    assert.match(joinedOn, /Hello/, `style ${style} should render primary text`);
    assert.match(joinedOn, /来/, `style ${style} should render bilingual secondary text`);

    // Speaker OFF -> "Narrator" must NOT appear
    const off = mockCanvasContext();
    const rOff = RS.createUnifiedSubtitleRenderer({
      video: {
        subtitle_style: style,
        subtitle_size: 100,
        dialogue_opacity: 40,
        karaoke: false,
        show_speaker: false,
        default_speaker: "Narrator",
        show_avatar: false,
      },
      width: 1280,
      height: 720,
    });
    const drewOff = rOff(off.ctx, 0.8, {
      cast: [],
      activeLines: [{ index: 0, line: lineUnnamed }],
      primaryLine: { index: 0, line: lineUnnamed },
      sounds: [],
    });
    assert.equal(drewOff, true, `style ${style} should draw with speaker OFF`);
    const joinedOff = off.texts.map((t) => t.text).join(" ");
    assert.doesNotMatch(joinedOff, /Narrator/i, `style ${style} should hide speaker label when speaker OFF`);
  }
});

test("single-avatar mode maps unnamed lines to one shared virtual host and respects showAvatar toggle", () => {
  const lines = [
    { speaker: "", text: "Welcome to the video!", start: 0, end: 2.5 },
  ];
  const map = RS.buildSpeakerAvatarMap([], {
    singleAvatar: { avatarId: "host_single", flipX: false, name: "Narrator" },
  });
  const onScene = RS.resolveDialogueFrame(lines, map, 1.0, "vn", { showAvatar: true });
  assert.equal(onScene.cast.length, 1);
  assert.equal(onScene.cast[0].avatarId, "host_single");
  assert.equal(onScene.cast[0].speaking, true);

  const offScene = RS.resolveDialogueFrame(lines, map, 1.0, "vn", { showAvatar: false });
  assert.equal(offScene.cast.length, 0);
});

test("buildDubLines and buildStoryboardLines normalize bilingual and dual-timing cues", () => {
  const dubCues = [
    {
      speaker: "Speaker 1",
      start: 0.5,
      end: 2.0,
      shown_start: 0.4,
      shown_end: 2.2,
      source: "Good morning",
      source_words: [{ text: "Good", start: 0.5, end: 0.9 }, { text: "morning", start: 1.0, end: 1.8 }],
      translation: "早上好",
      translation_words: [],
    },
  ];
  const both = RS.buildDubLines(dubCues, "both");
  assert.equal(both.length, 1);
  assert.equal(both[0].text, "早上好");
  assert.equal(both[0].secondary.text, "Good morning");
  assert.equal(both[0].start, 0.4);
  assert.equal(both[0].end, 2.2);

  const sbCues = [
    { speaker: "Elena", text: "Hello", translation: "你好", start: 0, end: 2 },
  ];
  const sbBilingual = RS.buildStoryboardLines(sbCues, "bilingual");
  assert.equal(sbBilingual[0].text, "Hello");
  assert.equal(sbBilingual[0].secondary.text, "你好");
  const sbTranslated = RS.buildStoryboardLines(sbCues, "translated");
  assert.equal(sbTranslated[0].text, "你好");
  assert.equal(sbTranslated[0].secondary, undefined);
});

test("bilingual_order swaps primary/secondary rows in buildDubLines, buildStoryboardLines, and buildTranslatedLines", () => {
  const dubCues = [
    { speaker: "Speaker 1", start: 0, end: 2, shown_start: 0, shown_end: 2, source: "Hello", translation: "你好" },
  ];
  const origFirst = RS.buildDubLines(dubCues, "both", { bilingual_order: "original_first" });
  assert.equal(origFirst[0].text, "Hello");
  assert.equal(origFirst[0].secondary.text, "你好");

  const sbCues = [
    { speaker: "Elena", text: "Hello", translation: "你好", start: 0, end: 2, cues: "[soft]" },
  ];
  const transFirst = RS.buildStoryboardLines(sbCues, "bilingual", { bilingual_order: "translation_first" });
  assert.equal(transFirst[0].text, "你好");
  assert.equal(transFirst[0].secondary.text, "Hello");
  assert.equal(transFirst[0].cues, "[soft]");
});

test("autoSplitLongLines pages long bilingual sentences and slices aligned word timings", () => {
  const longText = "We walked down the quiet avenue as the streetlights flickered on, and everyone stopped to watch the rain fall across the empty square.";
  const longTrans = "我们沿着安静的大道走着，路灯闪烁亮起，所有人都停下来看着雨水落满空旷的广场。";
  const words = longText.split(/\s+/).map((w, i) => ({ text: w, start: i * 0.25, end: (i + 1) * 0.25 }));
  const built = RS.buildTranslatedLines(
    [{ speaker: "Narrator", text: longText, translation: longTrans, start: 0, end: words.length * 0.25, words }],
    { display: "bilingual", order: "original_first", autoSplit: true, style: "classic" },
  );
  assert.ok(built.length >= 2, "long sentence should auto-split into >= 2 pages");
  assert.equal(built[0].start, 0);
  assert.equal(built[built.length - 1].end, words.length * 0.25);
  assert.ok(built.every((page) => Boolean(page.secondary?.text)), "each page keeps synchronized secondary translation");
  assert.ok(built.every((page) => Array.isArray(page.words) && page.words.length > 0), "each page preserves sliced words");

  const unsplit = RS.buildTranslatedLines(
    [{ speaker: "Narrator", text: longText, translation: longTrans, start: 0, end: words.length * 0.25, words }],
    { display: "bilingual", order: "original_first", autoSplit: false, style: "classic" },
  );
  assert.equal(unsplit.length, 1);
});

test("consecutive split lines of the same speaker transition cleanly without 50ms two-line flicker", () => {
  const splitLines = [
    { speaker: "Boris", text: "First half of the sentence.", start: 0.0, end: 1.5 },
    { speaker: "Boris", text: "Second half of the sentence.", start: 1.5, end: 3.0 },
  ];
  const emptyMap = new Map();
  for (const t of [1.45, 1.46, 1.49, 1.499]) {
    const frame = RS.computeStageCast(splitLines, emptyMap, t, "cinema");
    assert.deepEqual(frame.activeLines.map((e) => e.index), [0], `at t=${t} only first split cue should be active`);
  }
  const atBoundary = RS.computeStageCast(splitLines, emptyMap, 1.5, "cinema");
  assert.deepEqual(atBoundary.activeLines.map((e) => e.index), [1], "at exact boundary t=1.5 second split cue takes over cleanly");

  // Even a tiny 2ms rounding overlap for the same speaker must not trigger multi-line overlap layout
  const overlappingSameSpeaker = [
    { speaker: "Boris", text: "Part one.", start: 0.0, end: 1.502 },
    { speaker: "Boris", text: "Part two.", start: 1.500, end: 3.0 },
  ];
  const selOverlap = RS.computeStageCast(overlappingSameSpeaker, emptyMap, 1.501, "cinema");
  assert.deepEqual(selOverlap.activeLines.map((e) => e.index), [1]);

  // Genuine simultaneous overlap between two different speakers still keeps both active
  const twoSpeakers = [
    { speaker: "Boris", text: "I think—", start: 0.0, end: 2.0 },
    { speaker: "Elena", text: "Wait!", start: 1.0, end: 2.5 },
  ];
  const selBoth = RS.computeStageCast(twoSpeakers, emptyMap, 1.2, "cinema");
  assert.deepEqual(selBoth.activeLines.map((e) => e.index), [0, 1]);
});
