export class StaleResponse extends Error {}

// Reserve the controls before flushing edits. Only the server response can
// start polling or enable Interrupt. A project switch replaces the reservation.
export async function submitAudioRun({state, key, pending, flush, submit, render, poll, failed}) {
  const previous = state[key];
  if (previous?.active) return;
  const starting = {...pending, active: true, starting: true, status: "Starting generation…"};
  state[key] = starting;
  let accepted;
  try {
    // Let a clean project dispatch its POST before rebuilding the editor.
    requestAnimationFrame(() => { if (state[key] === starting) render(); });
    await flush();
    if (state[key] !== starting) return;
    const run = await submit();
    if (state[key] !== starting || !run) return;
    accepted = run;
  } catch (error) {
    if (state[key] === starting) failed(error);
  } finally {
    if (state[key] === starting) {
      state[key] = accepted || previous;
      if (accepted) poll();
      render();
    }
  }
}

async function readProgress(response, onProgress) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  let result;
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error || event.url) result = event;
        else onProgress(event);
      }
    }
    if (!result) throw new Error("Lost the publishing connection. Check Cloudflare Pages before retrying.");
    return result;
  } finally {
    reader.releaseLock();
  }
}

export function createApi(base, scope) {
  return async function api(path, options = {}) {
    const {unscoped = false, onProgress, ...request} = options;
    const before = scope();
    const init = {...request, headers: {"Content-Type": "application/json", ...(request.headers || {})}};
    if (init.body && typeof init.body !== "string") init.body = JSON.stringify(init.body);
    if (init.method === "PATCH" && init.keepalive === undefined && (!init.body || init.body.length < 60000)) {
      init.keepalive = true;
    }
    const response = await fetch(`${base}${path}`, init);
    let data = {};
    if (onProgress && response.headers.get("content-type")?.includes("application/x-ndjson")) {
      data = await readProgress(response, onProgress);
    } else {
      try { data = await response.json(); } catch { /* Empty or failed response. */ }
    }
    if (!unscoped && before !== scope()) throw new StaleResponse("The project changed while the request was running.");
    if (!response.ok || data.error) throw new Error(data.error || data.detail || `Request failed (${response.status}).`);
    return data;
  };
}

export function createPoller(step, {delay = 1500, failed = () => {}, scope = () => null, retry = true} = {}) {
  let timer = null;
  let generation = 0;
  let pendingWhileHidden = false;
  function stop() { generation++; clearTimeout(timer); timer = null; pendingWhileHidden = false; }
  function runNow(token, owner) {
    if (token !== generation || owner !== scope()) return;
    const next = () => { if (token === generation && owner === scope()) again(); };
    Promise.resolve(step(next)).catch((error) => {
      if (token !== generation || owner !== scope()) return;
      failed(error);
      if (retry) next();
    });
  }
  function again() {
    clearTimeout(timer);
    const token = generation, owner = scope();
    const isHidden = () => typeof document !== "undefined" && Boolean(document.hidden);
    const wait = isHidden() ? Math.max(delay * 4, 6000) : delay;
    timer = setTimeout(() => {
      if (token !== generation || owner !== scope()) return;
      if (isHidden()) { pendingWhileHidden = true; again(); return; }
      pendingWhileHidden = false;
      runNow(token, owner);
    }, wait);
  }
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && pendingWhileHidden) {
        pendingWhileHidden = false;
        const token = generation, owner = scope();
        clearTimeout(timer);
        timer = setTimeout(() => runNow(token, owner), 50);
      }
    });
  }
  again.stop = stop;
  return again;
}

export function interruptedRun(run) {
  return Boolean(run && !run.active && !run.error &&
    (run.stop_requested || run.status === "Interrupted." || run.status === "Auto interrupted."));
}
