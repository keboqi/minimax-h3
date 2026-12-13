const delays = [500, 1500, 3000, 5000];

export function mixAudioUrl(api, name, version) {
  return `${api}/audio?v=${encodeURIComponent(version)}&name=${encodeURIComponent(name)}`;
}

// A newly published mix can be temporarily unreadable. Never reuse a cached
// range from metadata playback or switch to a different project's soundtrack.
export async function fetchMix(url, signal, status) {
  for (let attempt = 0; ; attempt++) {
    signal.throwIfAborted();
    status?.(attempt ? `Retrying audio (${attempt}/${delays.length})…` : "Loading audio…");
    let response;
    try {
      response = await fetch(url, {signal, cache: attempt ? "reload" : "default"});
      if (response.status === 200) return await response.arrayBuffer();
    } catch (error) {
      signal.throwIfAborted();
      if (attempt === delays.length) throw error;
    }
    const code = response?.status;
    if (attempt === delays.length || (code && code < 500 && ![206, 404, 408, 429].includes(code))) {
      throw new Error(`Cannot load the project mix (${code}). Refresh the project and check audio playback.`);
    }
    await new Promise((resolve, reject) => {
      const cancel = () => { clearTimeout(timer); reject(signal.reason); };
      const timer = setTimeout(() => {
        signal.removeEventListener("abort", cancel);
        resolve();
      }, delays[attempt]);
      signal.addEventListener("abort", cancel, {once: true});
    });
  }
}

// Keep the user's intent separate from HTMLMediaElement.paused. A failed
// request can pause the element while we're waiting to retry.
export function createPlayback(getPlayer, sync, toast) {
  let active = null;
  function pause() {
    const player = getPlayer();
    const pending = Boolean(active);
    clearTimeout(active?.timer);
    active = null;
    if (!player.paused) player.pause();
    if (pending) sync();
  }

  function failed(request) {
    if (active !== request || request.timer || request.player !== getPlayer()) return;
    const player = request.player;
    if (request.attempt >= delays.length || player.error?.code === 3) {
      active = null;
      toast("The mix couldn’t load. Press Play to retry or refresh the project.");
      sync();
      return;
    }
    request.timer = setTimeout(() => {
      request.timer = null;
      if (active === request && getPlayer() === player) start(request, true);
    }, delays[request.attempt++]);
    sync();
  }

  async function start(request, reload) {
    const {player} = request;
    try {
      if (reload) {
        const time = player.currentTime, rate = player.playbackRate;
        player.load();
        player.playbackRate = rate;
        if (time > 0) player.currentTime = time;
      }
      await player.play();
      if (active === request) request.attempt = 0;
    } catch (error) {
      if (active !== request || player !== getPlayer()) return;
      if (player.error && player.error.code !== 1) return failed(request);
      active = null;
      if (error.name !== "AbortError") toast("Cannot start playback. " + error.message);
      sync();
    }
  }

  function play() {
    const player = getPlayer();
    if (active?.player === player && (active.timer || !player.paused)) return;
    clearTimeout(active?.timer);
    active = {player, attempt: 0, timer: null};
    start(active, Boolean(player.error));
    sync();
  }

  function observe(player) {
    for (const event of ["waiting", "canplay", "playing", "pause", "error", "ended"]) {
      player.addEventListener(event, () => {
        if (player !== getPlayer()) return;
        if (active?.player === player) {
          if (event === "error" && player.error && player.error.code !== 1) failed(active);
          if (event === "ended" && player.ended) active = null;
          if (event === "pause" && player.paused && !player.error && !active.timer) active = null;
        }
        sync();
      });
    }
  }

  const requested = () => active?.player === getPlayer() || !getPlayer().paused;
  function status() {
    const player = getPlayer();
    if (active?.player === player && active.timer) return `Retrying audio (${active.attempt}/${delays.length})…`;
    if (requested() && player.readyState < 3) return player.currentTime ? "Buffering…" : "Loading audio…";
    return player.error ? "Press Play to retry" : "";
  }
  return {observe, requested, status, play, pause, toggle: () => requested() ? pause() : play()};
}
