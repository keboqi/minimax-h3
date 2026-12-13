import test from "node:test";
import assert from "node:assert/strict";
import {createHostLoader} from "../h3_ui/soundstage/page/host_loader.js";

const flush = () => new Promise(resolve => setImmediate(resolve));

test("a host keeps loading offstage and returns without another request", async () => {
  const calls = [], changes = [];
  const pending = new Map();
  const loader = createHostLoader({
    load(id, priority) {
      calls.push([id, priority]);
      return new Promise(resolve => pending.set(id, resolve));
    },
    changed: () => changes.push(true),
  });
  loader.schedule(["a"], ["a", "b", "c", "d"]);
  await flush();
  assert.deepEqual(calls, [["a", "high"], ["b", "low"]]);
  loader.schedule(["d"], ["a", "b", "c", "d"]);
  pending.get("a")({id: "a"});
  await flush();
  assert.equal(changes.length, 0);
  assert.deepEqual(calls[2], ["d", "high"]);
  loader.schedule(["a", "d"], ["a", "b", "c", "d"]);
  assert.equal(loader.get("a").puppet.id, "a");
  pending.get("d")({id: "d"});
  await flush();
  assert.equal(changes.length, 1);
  assert.deepEqual(calls.map(c => c[0]), ["a", "b", "d", "c"]);
});

test("a failed host retries only when explicitly requested and does not block other speakers", async () => {
  const calls = [];
  const loader = createHostLoader({concurrency: 1, load: async id => {
    calls.push(id);
    if (calls.length === 1) throw new Error("offline");
    return {id};
  }});
  loader.schedule(["a"], ["b"]);
  await flush();
  assert.equal(loader.get("a").state, "failed");
  assert.equal(loader.get("b").state, "ready");
  loader.schedule(["b"], ["a"]);
  loader.schedule(["a"], ["b"]);
  await flush();
  assert.deepEqual(calls, ["a", "b"]);
  loader.retry("a");
  loader.retry("a");
  await flush();
  assert.equal(loader.get("a").state, "ready");
  assert.deepEqual(calls, ["a", "b", "a"]);
});
