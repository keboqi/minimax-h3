// Asset lifetime belongs to the cast, independent of the canvases currently on stage.
export function createHostLoader({load, changed, concurrency = 2}) {
  const hosts = new Map();
  let queue = [];
  let active = 0;
  let visible = new Set();

  function pump() {
    while (active < concurrency && queue.length) {
      const id = queue.shift();
      const host = hosts.get(id);
      if (host.state !== "queued") continue;
      host.state = "loading";
      active++;
      const priority = visible.has(id) ? "high" : "low";
      Promise.resolve().then(() => load(id, priority)).then(puppet => {
        if (!puppet) throw new Error("No host data returned.");
        host.puppet = puppet;
        host.state = "ready";
      }).catch(error => {
        host.error = error;
        host.state = "failed";
      }).finally(() => {
        active--;
        pump();
        if (visible.has(id) && hosts.get(id) === host) changed?.();
      });
    }
  }

  function schedule(onStage, upcoming) {
    visible = new Set(onStage);
    queue = [];
    for (const id of new Set([...onStage, ...upcoming])) {
      if (!hosts.has(id)) hosts.set(id, {state: "queued"});
      if (hosts.get(id).state === "queued") queue.push(id);
    }
    pump();
  }

  function retry(id) {
    if (hosts.get(id)?.state !== "failed") return;
    hosts.set(id, {state: "queued"});
    queue.unshift(id);
    pump();
    changed?.();
  }

  function clear() {
    visible.clear();
    queue = [];
    hosts.clear();
  }

  return {schedule, retry, clear, get: id => hosts.get(id)};
}
