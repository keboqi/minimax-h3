import test from "node:test";
import assert from "node:assert/strict";
import {createPlayback, fetchMix, mixAudioUrl} from "../h3_ui/soundstage/page/mix_audio.js";

test("export retries the same project and version after a temporary 404", async t => {
  const url = mixAudioUrl("/soundstage/api", "A & B #1", "123+music");
  assert.equal(url, "/soundstage/api/audio?v=123%2Bmusic&name=A%20%26%20B%20%231");
  let calls = 0;
  t.mock.method(globalThis, "fetch", async (path, options) => {
    assert.equal(path, url);
    assert.equal(options.cache, calls ? "reload" : "default");
    return ++calls === 1 ? new Response(null, {status: 404}) : new Response("mix");
  });
  const messages = [];
  const data = await fetchMix(url, new AbortController().signal, message => messages.push(message));
  assert.equal(new TextDecoder().decode(data), "mix");
  assert.match(messages[1], /Retrying/);
  assert.equal(calls, 2);
});

test("cancelling an export interrupts the audio backoff", async t => {
  const controller = new AbortController();
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(null, {status: 503}));
  const pending = fetchMix("/audio", controller.signal);
  await Promise.resolve();
  controller.abort();
  await assert.rejects(pending, {name: "AbortError"});
  assert.equal(fetch.mock.callCount(), 1);
});

function fixture() {
  const messages = [];
  const player = Object.assign(new EventTarget(), {
    paused: true, currentTime: 4, playbackRate: 1.25, readyState: 0, error: null,
    play() { this.paused = false; return Promise.resolve(); },
    pause() { this.paused = true; this.dispatchEvent(new Event("pause")); },
    load() { this.error = null; this.currentTime = 0; this.playbackRate = 1; },
  });
  const playback = createPlayback(() => player, () => {}, text => messages.push(text));
  playback.observe(player);
  return {player, playback, messages};
}

test("pause while buffering cancels the pending start without an error", async () => {
  const {player, playback, messages} = fixture();
  let rejectPlay;
  player.play = () => {
    player.paused = false;
    return new Promise((_, reject) => { rejectPlay = reject; });
  };
  playback.toggle();
  assert.equal(playback.status(), "Buffering…");
  playback.toggle();
  rejectPlay(new DOMException("Interrupted", "AbortError"));
  await Promise.resolve();
  assert.equal(playback.requested(), false);
  assert.deepEqual(messages, []);
});

test("network errors resume at the previous time and speed unless paused", async t => {
  t.mock.timers.enable({apis: ["setTimeout"]});
  const {player, playback} = fixture();
  playback.play();
  await Promise.resolve();
  const fail = () => {
    player.error = {code: 2};
    player.paused = true;
    player.dispatchEvent(new Event("error"));
    assert.match(playback.status(), /Retrying/);
  };
  fail();
  t.mock.timers.tick(500);
  assert.equal(player.paused, false);
  assert.equal(player.currentTime, 4);
  assert.equal(player.playbackRate, 1.25);
  fail();
  playback.toggle();
  t.mock.timers.tick(15000);
  assert.equal(player.paused, true);
  assert.equal(playback.requested(), false);
});
