// Shared viewport-shell chrome, tablists, persistent UI preferences and overview badges for Soundstage.

const LAYOUT_KEY = "h3-soundstage-layout";
const CAST_VIEW_KEY = "h3-soundstage-cast-view";
export const STAGE_LAYOUT_KEY = "h3-soundstage-stage-layout";
export const STAGE_SPLIT_SIZE_KEY = "h3-soundstage-stage-split-size";
export const STAGE_STACK_SIZE_KEY = "h3-soundstage-stage-stack-size";
export const STAGE_LAYOUTS = Object.freeze(["split", "stack", "theater"]);
export const SCREEN_LAYOUTS = Object.freeze(["overview", "split", "finetune"]);
export const CAST_LAYOUT_KEY = "h3-soundstage-cast-layout";
export const MIX_LAYOUT_KEY = "h3-soundstage-mix-layout";
export const ILLUSTRATE_LAYOUT_KEY = "h3-soundstage-illustrate-layout";

/** Normalize a saved Stage layout mode to one of "split", "stack", or "theater". */
export function normalizeStageLayout(value) {
  return STAGE_LAYOUTS.includes(value) ? value : "split";
}

/** Normalize a saved screen layout preset to one of "overview", "split", or "finetune". */
export function normalizeScreenLayout(value) {
  return SCREEN_LAYOUTS.includes(value) ? value : "split";
}

/** Read a saved UI preference string safely when storage may be blocked or absent. */
export function readPref(key, fallback = null) {
  try {
    const value = globalThis.localStorage?.getItem(key);
    return value ?? fallback;
  } catch {
    return fallback;
  }
}

/** Persist a UI preference string safely when storage may be blocked or absent. */
export function writePref(key, value) {
  try {
    globalThis.localStorage?.setItem(key, String(value));
  } catch { /* Storage may be blocked. */ }
}

/** Return true when the user has requested reduced motion. */
export function prefersReducedMotion() {
  return Boolean(globalThis.window?.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
}

/** Stop propagation, prevent default, and clear accidental text selection on double-click actions. */
export function clearDblClick(event) {
  event?.stopPropagation?.();
  event?.preventDefault?.();
  globalThis.window?.getSelection?.()?.removeAllRanges?.();
}

/** Create a lightweight inline preview audio toggle shared by Cast and Speech inspector controls. */
export function createPreviewPlayer(getAudio) {
  let playingUrl = null;
  let activeUpdate = null;
  const isPlaying = (url) => {
    const audio = getAudio?.();
    return Boolean(url && audio && !audio.paused && playingUrl === url);
  };
  const toggle = (url, onUpdate = () => {}) => {
    const audio = getAudio?.();
    if (!audio || !url) return;
    if (isPlaying(url)) {
      audio.pause();
      playingUrl = null;
      activeUpdate = null;
      onUpdate();
      return;
    }
    const prevUpdate = activeUpdate;
    playingUrl = url;
    activeUpdate = onUpdate;
    audio.src = url;
    audio.onended = () => {
      if (playingUrl === url) {
        playingUrl = null;
        activeUpdate = null;
        onUpdate();
      }
    };
    audio.onpause = () => {
      if (playingUrl === url) {
        playingUrl = null;
        activeUpdate = null;
        onUpdate();
      }
    };
    audio.play().catch(() => {
      if (playingUrl === url) {
        playingUrl = null;
        activeUpdate = null;
        onUpdate();
      }
    });
    if (prevUpdate && prevUpdate !== onUpdate) prevUpdate();
    onUpdate();
  };
  return {isPlaying, toggle};
}

/** Wire click and arrow-key navigation for an ARIA tablist whose tabs expose aria-controls. */
export function bindTablist($, tabIds) {
  const tabs = tabIds.map((id) => $(id)).filter(Boolean);
  const select = (tabOrId, focus = false) => {
    const target = typeof tabOrId === "string" ? $(tabOrId) : tabOrId;
    if (!target || !tabs.includes(target)) return;
    for (const tab of tabs) {
      const on = tab === target;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      const controls = tab.getAttribute?.("aria-controls") ?? tab["aria-controls"];
      const panel = controls ? $(controls) : null;
      if (panel) panel.hidden = !on;
    }
    if (focus) target.focus?.();
  };
  for (const tab of tabs) {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (event) => {
      const index = tabs.indexOf(tab);
      let next = -1;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      if (next < 0) return;
      event.preventDefault?.();
      select(tabs[next], true);
    });
  }
  return {select};
}

/** Create the Soundstage shell layout controller for column toggles, tabs, cast filter, screen layout presets and overviews. */
export function createLayout({$, clock, onLayoutChange = null}) {
  let mixTablist = null;
  let activeMixTab = "mix-tab-line";
  const SCREEN_KEYS = {
    cast: CAST_LAYOUT_KEY,
    mix: MIX_LAYOUT_KEY,
    illustrate: ILLUSTRATE_LAYOUT_KEY,
  };
  const screenLayouts = {
    cast: normalizeScreenLayout(readPref(CAST_LAYOUT_KEY, "split")),
    mix: normalizeScreenLayout(readPref(MIX_LAYOUT_KEY, "split")),
    illustrate: normalizeScreenLayout(readPref(ILLUSTRATE_LAYOUT_KEY, "split")),
  };

  function getScreenLayout(screen) {
    return screenLayouts[screen] || "split";
  }

  function applyMixPanelsForLayout(mode) {
    const inspector = $("inspector");
    const soundPanel = $("mix-sound-panel");
    if (mode === "finetune") {
      if (inspector) inspector.hidden = false;
      if (soundPanel) soundPanel.hidden = false;
    } else if (mixTablist) {
      mixTablist.select(activeMixTab, false);
    } else {
      if (inspector) inspector.hidden = activeMixTab !== "mix-tab-line";
      if (soundPanel) soundPanel.hidden = activeMixTab !== "mix-tab-sound";
    }
  }

  function applyScreenLayout(screen, mode) {
    const next = normalizeScreenLayout(mode);
    screenLayouts[screen] = next;
    const screenEl = $(`screen-${screen}`);
    if (screenEl?.dataset) {
      screenEl.dataset[`${screen}Layout`] = next;
    }
    const toggle = $(`${screen}-layout-toggle`);
    for (const button of toggle?.querySelectorAll?.("button[data-screen-layout]") || []) {
      button.setAttribute("aria-pressed", String(button.dataset?.screenLayout === next));
    }
    if (screen === "mix") applyMixPanelsForLayout(next);
  }

  function ensureInspectorLayout(screen) {
    if (screen in SCREEN_KEYS && screenLayouts[screen] === "overview") {
      setScreenLayout(screen, "split");
    }
  }

  function setScreenLayout(screen, mode, {persist = true} = {}) {
    if (!(screen in SCREEN_KEYS)) return;
    const next = normalizeScreenLayout(mode);
    const changed = screenLayouts[screen] !== next;
    screenLayouts[screen] = next;
    if (persist) writePref(SCREEN_KEYS[screen], next);
    applyScreenLayout(screen, next);
    if (changed && typeof onLayoutChange === "function") onLayoutChange(screen, next);
  }

  function bindScreenLayouts() {
    for (const screen of Object.keys(SCREEN_KEYS)) {
      applyScreenLayout(screen, screenLayouts[screen]);
      const toggle = $(`${screen}-layout-toggle`);
      if (!toggle) continue;
      toggle.addEventListener("click", (event) => {
        const button = event.target?.closest?.("button[data-screen-layout]");
        if (button) setScreenLayout(screen, button.dataset.screenLayout);
      });
    }
  }

  function bindScriptColumns() {
    const screen = $("screen-script");
    const outlineButton = $("toggle-outline");
    const writerButton = $("toggle-writer");
    if (!screen || !outlineButton || !writerButton) return;
    let layout = {outline: true, writer: true};
    try {
      layout = {...layout, ...JSON.parse(readPref(LAYOUT_KEY, "{}") || "{}")};
    } catch { /* Ignore corrupted JSON preferences. */ }
    const apply = () => {
      screen.classList.toggle("hide-outline", !layout.outline);
      screen.classList.toggle("hide-writer", !layout.writer);
      outlineButton.setAttribute("aria-pressed", String(layout.outline));
      writerButton.setAttribute("aria-pressed", String(layout.writer));
    };
    const toggle = (key) => () => {
      layout = {...layout, [key]: !layout[key]};
      writePref(LAYOUT_KEY, JSON.stringify(layout));
      apply();
    };
    outlineButton.addEventListener("click", toggle("outline"));
    writerButton.addEventListener("click", toggle("writer"));
    apply();
  }

  function setCastView(view) {
    const filter = $("cast-view-filter");
    const railTabs = $("cast-rail-tabs");
    const voices = $("cast-voices-card");
    const sounds = $("cast-sounds-card");
    const audioCol = $("cast-audio-col");
    const castMain = $("cast-main");
    if (!voices || !sounds) return;
    const next = view === "voices" || view === "sounds" ? view : "split";
    writePref(CAST_VIEW_KEY, next);
    for (const container of [filter, railTabs]) {
      for (const button of container?.querySelectorAll?.("button[data-view]") || []) {
        button.setAttribute("aria-pressed", String(button.dataset.view === next));
      }
    }
    voices.hidden = next === "sounds";
    sounds.hidden = next === "voices";
    if (audioCol) audioCol.hidden = next === "voices";
    if (castMain) castMain.dataset.castView = next;
  }

  function bindCastViewFilter() {
    const filter = $("cast-view-filter");
    const railTabs = $("cast-rail-tabs");
    if (!filter && !railTabs) {
      setCastView(screenLayouts.cast === "finetune" ? "voices" : "split");
      return;
    }
    const saved = readPref(CAST_VIEW_KEY, "split");
    const initial = screenLayouts.cast === "finetune"
      ? (saved === "sounds" ? "sounds" : "voices")
      : (filter ? saved : "split");
    setCastView(initial);
    const onClick = (event) => {
      const button = event.target?.closest?.("button[data-view]");
      if (button) setCastView(button.dataset.view);
    };
    filter?.addEventListener("click", onClick);
    railTabs?.addEventListener("click", onClick);
  }

  function bind() {
    bindScriptColumns();
    bindTablist($, ["writer-tab-built", "writer-tab-paste"]);
    mixTablist = bindTablist($, ["mix-tab-line", "mix-tab-sound"]);
    for (const tabId of ["mix-tab-line", "mix-tab-sound"]) {
      $(tabId)?.addEventListener("click", () => {
        activeMixTab = tabId;
        if (screenLayouts.mix === "finetune") applyMixPanelsForLayout("finetune");
      });
    }
    bindCastViewFilter();
    bindScreenLayouts();
  }

  function selectMixTab(tabId, focus = false) {
    activeMixTab = tabId || activeMixTab;
    if (focus) ensureInspectorLayout("mix");
    mixTablist?.select(activeMixTab, focus);
    if (screenLayouts.mix === "finetune") {
      applyMixPanelsForLayout("finetune");
    }
  }

  function ensureCastSection(kind) {
    const target = kind === "sound" ? $("cast-sounds-card") : $("cast-voices-card");
    if (target?.hidden) setCastView("split");
  }

  function renderScriptOverview(project, estimate) {
    if (!project) return;
    const lines = $("overview-lines");
    if (lines) lines.textContent = String(project.lines || 0);
    const assets = $("overview-assets");
    if (assets) {
      const total = project.cast.length;
      const ready = project.cast.filter((speaker) => speaker.ready).length;
      assets.textContent = total ? `${ready}/${total}` : "0/0";
      assets.dataset.state = total && ready === total ? "ready" : "needs";
    }
    const dur = $("overview-duration");
    const durLabel = $("overview-duration-label");
    if (dur) {
      const exact = Boolean(estimate?.lines?.length ? estimate.actual : project.result);
      if (estimate?.lines?.length) {
        const duration = estimate.duration || Math.max(...estimate.lines.map((line) => line.end));
        dur.textContent = estimate.actual ? clock(duration) : `≈ ${clock(duration)}`;
      } else {
        dur.textContent = project.result ? clock(project.result.duration) : "—";
      }
      if (durLabel) durLabel.textContent = exact ? "Exact time" : "Est. time";
    }
  }

  function renderCastOverview(project) {
    if (!project) return;
    const speakers = project.speakers || [];
    const sounds = project.sounds || [];
    const voicesBadge = $("cast-overview-voices");
    if (voicesBadge) {
      const ready = speakers.filter((speaker) => speaker.ready).length;
      voicesBadge.textContent = speakers.length ? `Voices ${ready}/${speakers.length}` : "No voices";
      voicesBadge.dataset.state = speakers.length && ready === speakers.length ? "ready" : "needs";
    }
    const soundsBadge = $("cast-overview-sounds");
    if (soundsBadge) {
      const ready = sounds.filter((sound) => sound.ready).length;
      soundsBadge.textContent = sounds.length ? `Sounds ${ready}/${sounds.length}` : "No sounds";
      soundsBadge.dataset.state = !sounds.length || ready === sounds.length ? "ready" : "needs";
    }
    const musicBadge = $("cast-overview-music");
    if (musicBadge) {
      const ms = project.music_settings;
      if (ms?.music_enabled) {
        musicBadge.hidden = false;
        musicBadge.textContent = ms.music_volume ? `Music On · ${ms.music_volume}%${ms.music_ducking ? " ducked" : ""}` : "Music On · muted";
        musicBadge.dataset.state = project.background_music ? "ready" : "needs";
      } else {
        musicBadge.hidden = true;
      }
    }
  }

  return {
    bind,
    selectMixTab,
    setCastView,
    ensureCastSection,
    renderScriptOverview,
    renderCastOverview,
    getScreenLayout,
    ensureInspectorLayout,
    setScreenLayout,
    setCastLayout: (mode, opts) => setScreenLayout("cast", mode, opts),
    setMixLayout: (mode, opts) => setScreenLayout("mix", mode, opts),
    setIllustrateLayout: (mode, opts) => setScreenLayout("illustrate", mode, opts),
  };
}
