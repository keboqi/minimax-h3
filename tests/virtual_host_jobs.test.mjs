import test from "node:test";
import assert from "node:assert/strict";
import { pollHostRun } from "../h3_ui/avatar/page/virtual_hosts.js";

test("job polling recovers from transient errors and resets the delay", async () => {
  const replies = [new TypeError("offline"), {}, { run: { active: true } },
    Object.assign(new Error("busy"), { status: 503 }), { run: { active: false, result: { id: 1 } } }];
  const delays = [];
  const done = await pollHostRun(async () => {
    const next = replies.shift();
    if (next instanceof Error) throw next;
    return next;
  }, () => {}, ms => delays.push(ms));
  assert.equal(done.result.id, 1);
  assert.deepEqual(delays, [700, 1400, 700, 700]);
});

test("a missing job, interruption or provider failure never reports success", async () => {
  const noRetry = () => assert.fail("unexpected retry");
  const missing = async () => { throw Object.assign(new Error("missing"), { status: 404 }); };
  await assert.rejects(pollHostRun(missing, () => {}, noRetry), /missing/);
  for (const run of [{ status: "Interrupted." }, { error: "provider failed" }]) {
    const read = async () => ({ run: { active: false, ...run } });
    await assert.rejects(pollHostRun(read, () => {}, noRetry), /Interrupted|provider failed/);
  }
});

test("polling gives up after four retries", async () => {
  let attempts = 0;
  await assert.rejects(pollHostRun(async () => { attempts++; return {}; }, () => {}, () => {}),
    /may still be running/);
  assert.equal(attempts, 5);
});
