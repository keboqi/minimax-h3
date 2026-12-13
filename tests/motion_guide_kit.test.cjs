"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const window = {};
vm.runInNewContext(fs.readFileSync(require.resolve("../h3_ui/page_static/motion_guide_kit.js"), "utf8"), {window});
const {adaptPrompt} = window.MotionGuideKit;

test("editing a guide replaces only its own instruction, including decimal timing", () => {
  const visual = "Follow the dancer in <Video 2>. Match <Picture 1> and <Video 1>.";
  const audio = "overall_soundscape: Follow the rhythm in <Video 2>.\nnon_diegetic_music: None";
  const raw = "integrated_multimodal_description: [Shot 1] " + visual + "\n" + audio;
  const first = adaptPrompt(raw, "<Video 2>", "Track {VIDEO_TAG} from 0.5 seconds. Keep framing.");
  const edited = adaptPrompt(first.prompt, "<Video 2>", "Pan as in <Video 3>", [], first.directive);
  assert.equal(edited.prompt,
    "integrated_multimodal_description: [Shot 1] Pan as in <Video 2>. " + visual + "\n" + audio);
  assert.equal(adaptPrompt(edited.prompt, "<Video 2>", edited.directive).prompt, edited.prompt);
});

test("default guide legend and empty H3 visual fields preserve the audio boundary", () => {
  const audio = "overall_soundscape: Quiet";
  const raw = "integrated_multimodal_description:\n" + audio;
  const first = adaptPrompt(raw, "<Video 1>", "", [{name: "Dog", color: "#00FF00"}]);
  assert.match(first.prompt, /#00ff00 = Dog/);
  const updated = adaptPrompt(first.prompt, "<Video 1>", "Track {VIDEO_TAG}");
  assert.equal(updated.prompt, "integrated_multimodal_description: Track <Video 1>.\n" + audio);
});
