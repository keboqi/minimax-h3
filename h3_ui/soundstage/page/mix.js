import {takePicker} from "./cast.js";
import {exportDropdown, exportStats} from "./export_settings.js";
import {mixAudioUrl} from "./mix_audio.js";
import {stageLayers} from "./stage.js";
import {effectsEnabled} from "./effects.js";
import {bindFullscreen} from "./fullscreen.js";
import {
  avatarHoldControl,
  DEFAULT_AVATAR_SIZE,
  DEFAULT_DIALOGUE_OPACITY,
  DEFAULT_DIALOGUE_STYLE,
  DIALOGUE_STYLE_OPTIONS,
  styleUsesAvatars,
} from "./dialogue_stage.js";
import {
  STAGE_LAYOUT_KEY,
  STAGE_SPLIT_SIZE_KEY,
  STAGE_STACK_SIZE_KEY,
  clearDblClick,
  createPreviewPlayer,
  normalizeStageLayout,
  prefersReducedMotion,
  readPref,
  writePref,
} from "./layout.js";

// Mix view and local controls for Soundstage.
const takesByResult = new WeakMap();

export function lineTakes(result) {
  const cached = takesByResult.get(result);
  if (cached) return cached;
  // Current snapshots carry the exact owning take, even for repeated or overlapping lines.
  if (result.lines.every((line) => "take" in line)) {
    const matches = result.lines.map((line) => result.takes[line.take] ?? null);
    takesByResult.set(result, matches);
    return matches;
  }
  const bySpeaker = new Map();
  for (const take of result.takes) {
    if (!bySpeaker.has(take.speaker)) bySpeaker.set(take.speaker, []);
    bySpeaker.get(take.speaker).push(take);
  }
  const matches = result.lines.map((line) => {
    const sameSpeaker = bySpeaker.get(line.speaker) || [];
    const timed = sameSpeaker.filter((take) => take.start != null && take.start - 0.01 <= line.start && line.start < take.end);
    return timed.find((take) => take.text.includes(line.text)) ?? timed[0]
      ?? sameSpeaker.find((take) => take.text.includes(line.text)) ?? null;
  });
  takesByResult.set(result, matches);
  return matches;
}

export function createMix({state, api, retryHost, $, h, API, STATUS_LABELS, FILTERS, ICONS, takeAudio, mixVideo, clock, isRunning, lineTakes, flushStage, named, pick, rows, saveSettings, saveVideo, seek, speak, speakerTone, svg, sync, toggleTake, toneColor, videoFileButton, visualSource, shotLanes, pickShot = null, getPlayer, playback, toast, clearHistoryTakes = () => {}, jumpToScript = () => {}, openLine = () => {}, openSound = () => {}, openShot = () => {}, focusTimelineShot = null, openCastSpeaker = () => {}, openCastSound = () => {}, openCastMusic = () => {}, openSpeechSettings = null, show = () => {}, previewAudio = null, findScriptLine = () => null, selectMixTab = null, stageInteraction = null, setMixLayout = () => {}}) {
  const box = $("player");
  const RATES = [1, 1.25, 1.5, 0.85];
  const TIMELINE_AUTOSCROLL_KEY = "h3-soundstage-timeline-autoscroll";
  const MIX_TIMELINE_OPEN_KEY = "h3-soundstage-mix-tl-open";
  const VISUAL_TIMELINE_OPEN_KEY = "h3-soundstage-visual-tl-open";
  const STAGE_LAYOUT_OPTIONS = [
    {
      id: "split",
      label: "Left / right split layout",
      title: "Left / right split (preview left, timeline right)",
      icon: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM11 4v16M14 9h4M14 13h4M14 16h2.5",
    },
    {
      id: "stack",
      label: "Top / bottom layout",
      title: "Top / bottom layout (preview on top, full-width timeline below)",
      icon: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM3 13h18M6.5 16.5h11",
    },
    {
      id: "theater",
      label: "Theater focus layout",
      title: "Theater focus (large preview with compact scrub bar)",
      icon: "M5 4h14a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM4 20h16M10 18.5v3",
    },
  ];
  const readSizePref = (key) => {
    const parsed = Number(readPref(key, ""));
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  };
  const trackGroups = {shots: true, voices: true, sounds: true};
  const timelineOpenKey = (screen) => (screen === "illustrate" ? VISUAL_TIMELINE_OPEN_KEY : MIX_TIMELINE_OPEN_KEY);
  const isTimelineOpen = (screen = state.screen) => readPref(timelineOpenKey(screen), "") === "open";
  const setTimelineOpen = (open, screen = state.screen) => {
    const next = Boolean(open);
    writePref(timelineOpenKey(screen), next ? "open" : "closed");
    return next;
  };
  let stageLayout = normalizeStageLayout(readPref(STAGE_LAYOUT_KEY, "split"));
  let lastTimelineLayout = stageLayout === "theater" ? "split" : stageLayout;
  let stageSplitWidth = readSizePref(STAGE_SPLIT_SIZE_KEY);
  let stageStackHeight = readSizePref(STAGE_STACK_SIZE_KEY);
  let playerHead = null;
  let playerDeck = null;
  let stageAreaEl = null;
  let videoStageEl = null;
  let stageControlsEl = null;
  let embeddedTargets = null;
  let compactScrubEl = null;
  let rateButtonEl = null;
  let timelineWrapEl = null;
  let stageLayoutGroupEl = null;
  let stageResizerEl = null;
  const zoomLevels = {full: 1, speech: 1, visual: 1};
  let timelineAutoScroll = readPref(TIMELINE_AUTOSCROLL_KEY, "1") !== "0";
  let manualScrollUntil = 0;
  const viewports = {};
  let playbackRate = 1;
  let pickedSound = null;
  let timelineSelection = null;
  let timelineSpotlight = null;
  const castRefPreview = createPreviewPlayer(() => previewAudio);

  const clampNum = (value, min, max) => Math.max(min, Math.min(max, value));
  const getActiveFocusTime = () => {
    const result = state.project?.result;
    if (!result) return 0;
    const playerTime = getPlayer?.()?.currentTime;
    if (typeof playerTime === "number" && Number.isFinite(playerTime)) return playerTime;
    const line = result.lines?.[state.picked];
    if (line && line.start != null && line.end != null) return (line.start + line.end) / 2;
    return 0;
  };
  const updateMinimap = (scrollEl, minimapEl, thumbEl, headEl, zoom, frac, overrideLeft = null) => {
    if (!minimapEl || !scrollEl) return;
    minimapEl.hidden = zoom <= 1;
    if (zoom <= 1) return;
    const clientW = scrollEl.clientWidth || 0;
    const scrollW = scrollEl.scrollWidth || (clientW * zoom);
    if (scrollW <= 0) return;
    const curLeft = overrideLeft !== null ? overrideLeft : (scrollEl.scrollLeft || 0);
    const widthPct = clientW > 0 ? clampNum((clientW / scrollW) * 100, 4, 100) : clampNum(100 / zoom, 4, 100);
    const leftPct = clampNum((curLeft / scrollW) * 100, 0, Math.max(0, 100 - widthPct));
    if (thumbEl?.style) {
      thumbEl.style.left = `${leftPct}%`;
      thumbEl.style.width = `${widthPct}%`;
    }
    if (headEl?.style) {
      headEl.style.left = `${clampNum(frac * 100, 0, 100)}%`;
    }
  };
  const syncAutoScrollButtons = () => {
    const buttons = box?.querySelectorAll?.("button[data-timeline-autoscroll]") || [];
    for (const btn of buttons) {
      btn.setAttribute?.("aria-pressed", String(timelineAutoScroll));
    }
    const centerBtns = box?.querySelectorAll?.("button[data-timeline-center]") || [];
    for (const btn of centerBtns) {
      const scope = btn.dataset?.zoomScope;
      btn.disabled = (viewports[scope]?.getZoom() ?? 1) <= 1;
    }
  };
  const setTimelineAutoScroll = (next, {persist = true} = {}) => {
    timelineAutoScroll = Boolean(next);
    if (persist) writePref(TIMELINE_AUTOSCROLL_KEY, timelineAutoScroll ? "1" : "0");
    syncAutoScrollButtons();
    if (timelineAutoScroll) {
      manualScrollUntil = 0;
      syncTimelineScroll({time: getActiveFocusTime(), force: true, reason: "zoom"});
    }
  };
  const syncTimelineScroll = ({time = null, fraction = null, behavior = "smooth", force = false, reason = "sync"} = {}) => {
    const duration = state.project?.result?.duration || getPlayer?.()?.duration || 0;
    const rawFrac = typeof fraction === "number" && Number.isFinite(fraction)
      ? fraction
      : (duration > 0 ? ((time ?? getActiveFocusTime()) / duration) : 0);
    const frac = clampNum(rawFrac, 0, 1);
    const effectiveBehavior = prefersReducedMotion() ? "auto" : behavior;
    for (const {el, getZoom, minimap, thumb, head} of Object.values(viewports)) {
      const zoom = getZoom();
      if (zoom <= 1) {
        if ((el.scrollLeft || 0) !== 0) el.scrollLeft = 0;
        updateMinimap(el, minimap, thumb, head, zoom, frac, 0);
        continue;
      }
      const clientW = el.clientWidth || 0;
      const scrollW = el.scrollWidth || (clientW * zoom);
      const maxScroll = Math.max(0, scrollW - clientW);
      if (maxScroll <= 0) {
        updateMinimap(el, minimap, thumb, head, zoom, frac, 0);
        continue;
      }
      let nextLeft = null;
      const posX = frac * scrollW;
      const viewStart = el.scrollLeft || 0;
      const viewEnd = viewStart + clientW;
      if (force || reason === "center" || reason === "zoom") {
        nextLeft = clampNum(posX - clientW / 2, 0, maxScroll);
      } else if ((reason === "pick" || reason === "seek") && timelineAutoScroll) {
        manualScrollUntil = 0;
        nextLeft = clampNum(posX - clientW / 2, 0, maxScroll);
      } else if (reason === "play" && timelineAutoScroll && Date.now() >= manualScrollUntil) {
        if (posX < viewStart + clientW * 0.12 || posX > viewEnd - clientW * 0.18) {
          nextLeft = clampNum(posX - clientW * 0.35, 0, maxScroll);
        }
      }
      if (nextLeft !== null) {
        if (typeof el.scrollTo === "function") {
          el.scrollTo({left: nextLeft, behavior: effectiveBehavior});
        }
        el.scrollLeft = nextLeft;
        updateMinimap(el, minimap, thumb, head, zoom, frac, nextLeft);
      } else {
        updateMinimap(el, minimap, thumb, head, zoom, frac);
      }
    }
    syncAutoScrollButtons();
  };
  const bindManualScrollGuard = (scrollEl) => {
    if (!scrollEl?.addEventListener) return;
    scrollEl.addEventListener("wheel", () => {
      manualScrollUntil = Date.now() + 1600;
    }, {passive: true});
    scrollEl.addEventListener("pointerdown", (event) => {
      if (!event?.target?.closest?.(".clip, .shot-clip, .video-slot-clip")) {
        manualScrollUntil = Date.now() + 1600;
      }
    });
  };
  const buildMinimap = (scrollEl, getZoom) => {
    const thumb = h("span", {class: "timeline-minimap-thumb"});
    const head = h("span", {class: "timeline-minimap-playhead"});
    const minimap = h("div", {
      class: "timeline-minimap",
      hidden: getZoom() <= 1,
      role: "group",
      "aria-label": "Zoomed timeline viewport overview",
      title: "Click or drag to pan zoomed timeline",
    }, thumb, head);
    const panTo = (event) => {
      const rect = minimap.getBoundingClientRect?.();
      if (!rect?.width || !scrollEl) return;
      const ratio = clampNum((event.clientX - rect.left) / rect.width, 0, 1);
      const clientW = scrollEl.clientWidth || 0;
      const scrollW = scrollEl.scrollWidth || (clientW * getZoom());
      const maxScroll = Math.max(0, scrollW - clientW);
      if (maxScroll <= 0) return;
      manualScrollUntil = Date.now() + 1600;
      const targetLeft = clampNum(ratio * scrollW - clientW / 2, 0, maxScroll);
      scrollEl.scrollLeft = targetLeft;
      const dur = state.project?.result?.duration || getPlayer?.()?.duration || 0;
      const frac = dur > 0 ? clampNum(getActiveFocusTime() / dur, 0, 1) : 0;
      updateMinimap(scrollEl, minimap, thumb, head, getZoom(), frac, targetLeft);
    };
    let dragging = false;
    minimap.addEventListener?.("pointerdown", (event) => {
      if (event.button !== 0) return;
      dragging = true;
      minimap.setPointerCapture?.(event.pointerId);
      panTo(event);
    });
    minimap.addEventListener?.("pointermove", (event) => { if (dragging) panTo(event); });
    const endPan = (event) => { if (dragging) { dragging = false; minimap.releasePointerCapture?.(event.pointerId); } };
    minimap.addEventListener?.("pointerup", endPan);
    minimap.addEventListener?.("pointercancel", endPan);
    scrollEl.addEventListener?.("scroll", () => {
      const dur = state.project?.result?.duration || getPlayer?.()?.duration || 0;
      const frac = dur > 0 ? clampNum(getActiveFocusTime() / dur, 0, 1) : 0;
      updateMinimap(scrollEl, minimap, thumb, head, getZoom(), frac);
    });
    return {minimap, thumb, head};
  };
  const buildAutoScrollControls = (scope, getZoom) => h("div", {class: "timeline-sync-controls"},
    h("button", {
      type: "button",
      class: "btn btn-small timeline-autoscroll-btn",
      "data-timeline-autoscroll": "true",
      "aria-pressed": String(timelineAutoScroll),
      title: "Auto-scroll zoomed timeline to keep the active line or shot in view",
      onclick: () => setTimelineAutoScroll(!timelineAutoScroll),
    }, "Auto-scroll"),
    h("button", {
      type: "button",
      class: "btn btn-small timeline-center-btn",
      "data-timeline-center": "true",
      "data-zoom-scope": scope,
      disabled: getZoom() <= 1,
      title: "Center active line or playhead in zoomed timeline",
      onclick: () => {
        manualScrollUntil = 0;
        syncTimelineScroll({time: getActiveFocusTime(), force: true, behavior: "smooth", reason: "center"});
      },
    }, "Center"));

  function buildViewport(track, content, {name, renderRuler} = {}) {
    const isFull = track === "full";
    const scope = isFull ? "full" : "compact";
    const label = {full: "Timeline", visual: "Visuals timeline", speech: "Speech timeline"}[track];
    const title = name ?? label.toLowerCase();
    const scrollClass = isFull ? "player-timeline-scroll" : `compact-${track}-scroll`;
    const getZoom = () => zoomLevels[track];
    const el = h("div", {class: scrollClass}, content);
    const applyZoom = () => {
      const level = getZoom();
      if (content.style) content.style.minWidth = level > 1 ? `${level * 100}%` : "";
      el.classList?.toggle?.("is-zoomed", level > 1);
    };
    applyZoom();
    bindManualScrollGuard(el);
    const levels = isFull ? [1, 2, 4, 8] : [1, 2, 4];
    const buttons = levels.map((level) => h("button", {
      type: "button", "aria-pressed": String(getZoom() === level),
      title: level === 1 ? `Fit full ${title}` : `Zoom ${title} ${level}×`,
      onclick: () => {
        if (getZoom() === level) return;
        zoomLevels[track] = level;
        applyZoom();
        renderRuler?.();
        buttons.forEach((btn, i) => btn.setAttribute("aria-pressed", String(levels[i] === level)));
        manualScrollUntil = 0;
        syncTimelineScroll({time: getActiveFocusTime(), force: true, behavior: "auto", reason: "zoom"});
        sync();
      },
    }, level === 1 ? "Fit" : `${level}×`));
    el.addEventListener?.("wheel", event => {
      if (!(event.ctrlKey || event.metaKey) || !event.deltaY) return;
      event.preventDefault();
      const x = event.clientX - el.getBoundingClientRect().left;
      const ratio = (el.scrollLeft + x) / Math.max(1, el.scrollWidth);
      const i = clampNum(levels.indexOf(getZoom()) + (event.deltaY < 0 ? 1 : -1), 0, levels.length - 1);
      zoomLevels[track] = levels[i];
      applyZoom();
      renderRuler?.();
      buttons.forEach((b,n) => b.setAttribute("aria-pressed", String(n === i)));
      manualScrollUntil = Date.now() + 1800;
      el.scrollLeft = ratio * el.scrollWidth - x;
    }, {passive:false});
    el.addEventListener?.("pointerdown", event => {
      if (event.button !== 1) return;
      event.preventDefault();
      const start = el.scrollLeft;
      el.setPointerCapture(event.pointerId);
      el.onpointermove = move => {
        manualScrollUntil = Date.now() + 1800;
        el.scrollLeft = start + event.clientX - move.clientX;
      };
      el.onlostpointercapture = () => el.onpointermove = null;
    });
    const viewport = {
      el, getZoom, ...buildMinimap(el, getZoom),
      syncControls: buildAutoScrollControls(scope, getZoom),
      zoomControls: h("div", {class: "seg timeline-zoom", role: "group", "aria-label": `${label} zoom`}, buttons),
    };
    viewports[scope] = viewport;
    return viewport;
  }

  const applyStageSizes = () => {
    if (!box?.style) return;
    if (stageSplitWidth) box.style.setProperty?.("--stage-split-width", `${Math.round(stageSplitWidth)}px`);
    else box.style.removeProperty?.("--stage-split-width");
    if (stageStackHeight) box.style.setProperty?.("--stage-stack-height", `${Math.round(stageStackHeight)}px`);
    else box.style.removeProperty?.("--stage-stack-height");
  };

  const applyStageLayout = () => {
    if (box?.dataset) box.dataset.stageLayout = stageLayout;
    for (const button of stageLayoutGroupEl?.querySelectorAll?.("button[data-stage-layout]") || []) {
      button.setAttribute("aria-pressed", String(button.dataset?.stageLayout === stageLayout));
    }
    if (stageResizerEl) {
      stageResizerEl.hidden = stageLayout === "theater";
      stageResizerEl.setAttribute?.("aria-orientation", stageLayout === "stack" ? "horizontal" : "vertical");
    }
    applyStageSizes();
  };

  const setStageLayout = (nextLayout, {persist = true} = {}) => {
    const normalized = normalizeStageLayout(nextLayout);
    if (normalized !== "theater") lastTimelineLayout = normalized;
    stageLayout = normalized;
    if (persist) writePref(STAGE_LAYOUT_KEY, normalized);
    applyStageLayout();
    syncStageView(Boolean(state.project?.result));
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
    else sync();
  };

  const applyStageVideoMount = () => {
    if (!videoStageEl) return false;
    const fullscreenActive = document.fullscreenElement === box;
    const useEmbedded = Boolean(
      !fullscreenActive
      && state.screen === "illustrate"
      && embeddedTargets?.stageHost?.isConnected,
    );
    if (useEmbedded) {
      if (videoStageEl.parentElement !== embeddedTargets.stageHost) {
        embeddedTargets.stageHost.replaceChildren(videoStageEl);
      }
      videoStageEl.classList?.add?.("is-studio-embedded");
      if (stageControlsEl && embeddedTargets.controlsHost?.isConnected) {
        if (stageControlsEl.parentElement !== embeddedTargets.controlsHost) {
          embeddedTargets.controlsHost.replaceChildren(stageControlsEl);
        }
        stageControlsEl.classList?.add?.("is-studio-embedded");
      }
      return true;
    }
    if (stageAreaEl) {
      const needStageBack = videoStageEl.parentElement !== stageAreaEl;
      const needControlsBack = Boolean(stageControlsEl && stageControlsEl.parentElement !== stageAreaEl);
      if (needStageBack || needControlsBack) {
        stageAreaEl.replaceChildren(...[videoStageEl, stageControlsEl].filter(Boolean));
      }
    }
    videoStageEl.classList?.remove?.("is-studio-embedded");
    stageControlsEl?.classList?.remove?.("is-studio-embedded");
    return false;
  };
  const mountStageVideo = (targets = null) => {
    embeddedTargets = targets && targets.stageHost ? targets : null;
    if (!embeddedTargets) {
      applyStageVideoMount();
      return false;
    }
    return applyStageVideoMount();
  };

  const isVoicesDockedScreen = (screen = state.screen) => screen === "mix" || screen === "script" || screen === "cast";

  const syncStageView = (enabled = Boolean(state.project?.result)) => {
    const onTimeline = state.screen === "timeline";
    const fullscreenActive = document.fullscreenElement === box;
    const voicesDocked = isVoicesDockedScreen();
    const isDocked = enabled && (voicesDocked || state.screen === "illustrate") && !fullscreenActive;
    const isExpanded = isTimelineOpen();
    box.classList.toggle("is-compact", enabled && !onTimeline && !fullscreenActive);
    box.classList.toggle("is-docked", isDocked);
    box.classList.toggle("is-expanded", isDocked && isExpanded);
    box.classList.toggle("is-overview-timeline", enabled && voicesDocked && isExpanded && !fullscreenActive);
    box.classList.toggle("is-timeline-screen", enabled && onTimeline && !fullscreenActive);
    const expandBtn = box.querySelector?.("#player-timeline-expand") || $("player-timeline-expand");
    expandBtn?.setAttribute?.("aria-expanded", String(isExpanded));
    if (compactScrubEl && playerHead && playerDeck) {
      if (fullscreenActive) {
        if (compactScrubEl.parentElement !== playerHead) {
          playerHead.insertBefore?.(compactScrubEl, rateButtonEl);
        }
      } else if (compactScrubEl.parentElement !== playerDeck) {
        playerDeck.insertBefore?.(compactScrubEl, timelineWrapEl);
      }
    }
    applyStageVideoMount();
    for (const name of ["mix", "illustrate"]) {
      const screenEl = $(`screen-${name}`);
      if (!screenEl) continue;
      const cols = screenEl.querySelector?.(`.${name}-columns`);
      if (cols) cols.hidden = false;
    }
  };
  const showTimeline = () => {
    if (state.screen !== "timeline") {
      show("timeline");
    } else {
      syncStageView(Boolean(state.project?.result));
    }
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
  };
  const resetStageViews = () => {
    timelineSelection = null;
    timelineSpotlight = null;
  };
  const isTrackGroupVisible = (grp) => {
    if (isVoicesDockedScreen()) return grp === "voices";
    return trackGroups[grp];
  };
  const applyTrackVisibility = () => {
    const timelineEl = box.querySelector?.(".timeline");
    if (!timelineEl) return;
    for (const el of timelineEl.querySelectorAll?.("[data-track-group]") || []) {
      const grp = el.dataset?.trackGroup;
      if (grp && grp in trackGroups) el.hidden = !isTrackGroupVisible(grp);
    }
  };
  const applyTimelineSpotlight = (spotlight = null) => {
    timelineSpotlight = spotlight;
    const lanesEl = $("lanes");
    const timelineEl = box.querySelector?.(".timeline");
    const clips = lanesEl?.querySelectorAll?.(".clip, .shot-clip, .video-slot-clip") || [];
    const headers = timelineEl?.querySelectorAll?.(".lane-name[data-speaker], .lane-name[data-music]") || [];
    if (!spotlight) {
      for (const el of clips) {
        el.classList?.remove?.("is-spotlight", "is-dimmed");
      }
      for (const el of headers) {
        el.classList?.remove?.("is-spotlight", "is-dimmed");
      }
      renderTimelineSelectionBar();
      return;
    }
    const targetSpeaker = spotlight.speaker ? spotlight.speaker.trim().toLowerCase() : "";
    const targetSound = spotlight.soundName ? spotlight.soundName.trim().toLowerCase() : "";
    const targetMusic = Boolean(spotlight.music);
    for (const el of clips) {
      let match = false;
      if (targetSpeaker && el.dataset?.speaker) {
        match = el.dataset.speaker.trim().toLowerCase() === targetSpeaker;
      } else if (targetSound && el.dataset?.soundName) {
        match = el.dataset.soundName.trim().toLowerCase() === targetSound;
      } else if (targetMusic && el.dataset?.music === "true") {
        match = true;
      }
      el.classList?.toggle?.("is-spotlight", match);
      el.classList?.toggle?.("is-dimmed", !match);
    }
    for (const el of headers) {
      const match = Boolean(
        (targetSpeaker && el.dataset?.speaker?.trim().toLowerCase() === targetSpeaker)
        || (targetMusic && el.dataset?.music === "true"),
      );
      el.classList?.toggle?.("is-spotlight", match);
      el.classList?.toggle?.("is-dimmed", !match);
    }
    renderTimelineSelectionBar();
  };
  const setTimelineSelection = (sel) => {
    timelineSelection = sel;
    renderTimelineSelectionBar();
  };
  const focusTimelineClip = (selector, {spotlight = null} = {}) => {
    if (stageLayout === "theater") setStageLayout(lastTimelineLayout);
    showTimeline();
    for (const clip of document.querySelectorAll?.("#lanes .clip.picked, #lanes .shot-clip.picked, #lanes .video-slot-clip.picked") || []) {
      clip.classList.remove("picked");
    }
    applyTimelineSpotlight(spotlight);
    const clip = $("lanes")?.querySelector?.(selector);
    if (!clip) return;
    clip.classList.add("picked");
    clip.focus?.({preventScroll: true});
    clip.scrollIntoView?.({block: "nearest", inline: "center", behavior: "smooth"});
  };
  const highlightTimeline = (spotlight) => {
    if (stageLayout === "theater") setStageLayout(lastTimelineLayout);
    showTimeline();
    applyTimelineSpotlight(spotlight);
    const lanesEl = $("lanes");
    if (!lanesEl) return;
    const firstMatch = lanesEl.querySelector?.(".is-spotlight");
    if (firstMatch) {
      firstMatch.classList?.add?.("picked");
      firstMatch.focus?.({preventScroll: true});
      firstMatch.scrollIntoView?.({block: "nearest", inline: "center", behavior: "smooth"});
    }
  };

  function coveringShotForTime(time) {
    const planRows = state.project?.video?.plan?.rows || [];
    if (!planRows.length) return null;
    return planRows.find((r) => r.start <= time + 0.01 && time < r.end) || null;
  }

  function firstLineInRange(start, end) {
    const lines = state.project?.result?.lines || [];
    const idx = lines.findIndex((l) => l.start < end && l.end > start);
    return idx >= 0 ? idx : -1;
  }

  function renderTimelineSelectionBar() {
    const bar = $("timeline-selection-bar");
    if (!bar) return;
    const result = state.project?.result;
    const busySave = Boolean(state.videoRun?.active && state.videoRun.kind === "save");
    if (!result || state.screen !== "timeline" || isRunning() || busySave) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const sel = timelineSelection;
    const planRows = state.project?.video?.plan?.rows || [];
    const clearSpotlightBtn = timelineSpotlight
      ? h("button", {type: "button", class: "btn btn-small", onclick: () => applyTimelineSpotlight(null)}, "Clear highlight")
      : null;

    if (sel?.kind === "line" && result.lines[sel.index]) {
      const line = result.lines[sel.index];
      const shot = coveringShotForTime((line.start + line.end) / 2);
      const scriptNum = findScriptLine("line", sel.index);
      bar.replaceChildren(
        h("div", {class: "tl-sel-info"},
          h("span", {class: "tl-sel-tag", style: {"--sel-color": toneColor(speakerTone(line.speaker))}}, `Line ${sel.index + 1}`),
          h("strong", {}, line.speaker),
          h("span", {class: "tl-sel-text muted small"}, line.text),
          h("span", {class: "num muted small"}, `${clock(line.start)}–${clock(line.end)}`)),
        h("div", {class: "tl-sel-jumps"},
          h("button", {type: "button", class: "btn btn-small", onclick: () => jumpToScript("line", sel.index)}, scriptNum ? `1 Script L${scriptNum}` : "1 Script"),
          h("button", {type: "button", class: "btn btn-small", onclick: () => openCastSpeaker(line.speaker)}, `2 Cast · ${line.speaker}`),
          h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => openLine(sel.index)}, "3 Speech tracks"),
          shot ? h("button", {type: "button", class: "btn btn-small", onclick: () => openShot(shot.index)}, `4 Shot #${shot.index + 1}`) : null,
          clearSpotlightBtn));
      return;
    }
    if (sel?.kind === "sound" && result.sounds?.[sel.index]) {
      const sound = result.sounds[sel.index];
      bar.replaceChildren(
        h("div", {class: "tl-sel-info"},
          h("span", {class: `tl-sel-tag ${sound.loop ? "is-bed" : "is-cue"}`}, sound.loop ? "Looped bed" : "One-shot"),
          h("strong", {}, sound.name),
          sound.description ? h("span", {class: "tl-sel-text muted small"}, sound.description) : null,
          h("span", {class: "num muted small"}, `${clock(sound.start)}–${clock(sound.end)}`)),
        h("div", {class: "tl-sel-jumps"},
          h("button", {type: "button", class: "btn btn-small", onclick: () => jumpToScript("sound", sel.index)}, "1 Script"),
          h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => openCastSound(sound.name)}, "2 Cast & sounds"),
          h("button", {type: "button", class: "btn btn-small", onclick: () => openSound(sel.index)}, "3 Speech tracks"),
          clearSpotlightBtn));
      return;
    }
    if (sel?.kind === "shot" && planRows[sel.index]) {
      const shot = planRows[sel.index];
      const lineIdx = firstLineInRange(shot.start, shot.end);
      bar.replaceChildren(
        h("div", {class: "tl-sel-info"},
          h("span", {class: "tl-sel-tag is-shot"}, `Shot #${shot.index + 1}`),
          h("strong", {}, shot.beat || `Shot ${shot.index + 1}`),
          h("span", {class: "num muted small"}, `${clock(shot.start)}–${clock(shot.end)}`)),
        h("div", {class: "tl-sel-jumps"},
          lineIdx >= 0 ? h("button", {type: "button", class: "btn btn-small", onclick: () => jumpToScript("line", lineIdx)}, "1 Script") : null,
          lineIdx >= 0 ? h("button", {type: "button", class: "btn btn-small", onclick: () => openLine(lineIdx)}, `3 Line ${lineIdx + 1}`) : null,
          h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => openShot(shot.index)}, "4 Visual shots"),
          clearSpotlightBtn));
      return;
    }
    if (sel?.kind === "speaker" && sel.name) {
      const firstIdx = result.lines.findIndex((l) => l.speaker === sel.name);
      const count = result.lines.filter((l) => l.speaker === sel.name).length;
      bar.replaceChildren(
        h("div", {class: "tl-sel-info"},
          h("span", {class: "tl-sel-tag", style: {"--sel-color": toneColor(speakerTone(sel.name))}}, "Speaker"),
          h("strong", {}, sel.name),
          h("span", {class: "muted small"}, `${count} line${count === 1 ? "" : "s"} in mix`)),
        h("div", {class: "tl-sel-jumps"},
          h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => openCastSpeaker(sel.name)}, "2 Cast & sounds"),
          firstIdx >= 0 ? h("button", {type: "button", class: "btn btn-small", onclick: () => openLine(firstIdx)}, "3 Speech tracks") : null,
          clearSpotlightBtn));
      return;
    }
    if (sel?.kind === "music") {
      bar.replaceChildren(
        h("div", {class: "tl-sel-info"},
          h("span", {class: "tl-sel-tag is-bed"}, "Music"),
          h("strong", {}, "Background music"),
          h("span", {class: "muted small"}, `Loops under the full ${clock(result.duration)} timeline`)),
        h("div", {class: "tl-sel-jumps"},
          h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => openCastMusic()}, "2 Background music"),
          clearSpotlightBtn));
      return;
    }
    bar.replaceChildren(
      h("div", {class: "tl-sel-info"},
        h("span", {class: "tl-sel-tag is-shot"}, "Master Stage"),
        h("span", {class: "muted small"}, `${result.lines.length} lines · ${result.sounds.length} sounds${planRows.length ? ` · ${planRows.length} shots` : ""} · Click any clip to quick-jump, or double-click clips & lane headers to jump directly.`)),
      h("div", {class: "tl-sel-jumps"},
        h("button", {type: "button", class: "btn btn-small", onclick: () => show("script")}, "1 Script"),
        h("button", {type: "button", class: "btn btn-small", onclick: () => show("cast")}, "2 Cast"),
        h("button", {type: "button", class: "btn btn-small", onclick: () => show("mix")}, "3 Speech"),
        state.boot?.video ? h("button", {type: "button", class: "btn btn-small", onclick: () => show("illustrate")}, "4 Shots") : null,
        clearSpotlightBtn));
  }
  const fullscreenButton = h("button", {type: "button", class: "btn btn-small", id: "player-fullscreen", hidden: true}, "Fullscreen");
  const fullscreen = bindFullscreen(box, fullscreenButton, toast);
  // Repaint the effects canvas at the new size even while playback is paused.
  box.addEventListener("fullscreenchange", () => {
    syncStageView();
    requestAnimationFrame(sync);
  });

  function setSubtitles(on) {
    state.project.video.subtitles = on;
    saveVideo({video_subtitles: on});
    const box = $("subtitles-on");
    if (box) box.checked = on;
    for (const button of document.querySelectorAll("#subtitle-size button")) button.disabled = !on || sizeLimit(button);
    const styleSel = $("subtitle-style");
    if (styleSel) styleSel.disabled = !on;
    const avRange = $("dialogue-avatar-size");
    if (avRange) avRange.disabled = !on;
    const hold = $("dialogue-avatar-hold");
    if (hold) hold.disabled = !on;
    const opRange = $("dialogue-box-opacity");
    if (opRange) opRange.disabled = !on;
    refreshVideoFile();
    sync();
  }

  function setSubtitleStyle(style) {
    const video = state.project.video;
    video.subtitle_style = style || DEFAULT_DIALOGUE_STYLE;
    const avatarCtrl = $("dialogue-avatar-control");
    if (avatarCtrl) avatarCtrl.hidden = !styleUsesAvatars(video.subtitle_style);
    saveVideo({video_subtitle_style: video.subtitle_style});
    refreshVideoFile();
    sync();
  }

  function setAvatarSize(val) {
    const [low, high] = state.boot.video?.avatar_sizes || [50, 160];
    const video = state.project.video;
    video.avatar_size = Math.min(high, Math.max(low, Math.round(Number(val) || DEFAULT_AVATAR_SIZE)));
    $("video-stage")?.style.setProperty("--gd-avatar-scale", String(video.avatar_size / 100));
    const out = $("dialogue-avatar-size-value");
    if (out) out.textContent = `${video.avatar_size}%`;
    refreshVideoFile();
    saveVideo({video_avatar_size: video.avatar_size}, {later: true});
    sync();
  }

  function setDialogueOpacity(val) {
    const [low, high] = state.boot.video?.dialogue_opacities || [0, 100];
    const video = state.project.video;
    const raw = Number(val);
    video.dialogue_opacity = Math.min(high, Math.max(low, Math.round(Number.isFinite(raw) ? raw : DEFAULT_DIALOGUE_OPACITY)));
    $("video-stage")?.style.setProperty("--gd-box-alpha", String(video.dialogue_opacity / 100));
    const out = $("dialogue-box-opacity-value");
    if (out) out.textContent = `${video.dialogue_opacity}%`;
    refreshVideoFile();
    saveVideo({video_dialogue_opacity: video.dialogue_opacity}, {later: true});
    sync();
  }

  // The saved video has its subtitles burned in, so changing them asks for a new one.
  const refreshVideoFile = () => $("video-file")?.replaceWith(videoFileButton());

  function sizeLimit(button) {
    const [low, high] = state.boot.video.subtitle_sizes;
    const size = state.project.video.subtitle_size;
    return button.dataset.step === "-1" ? size <= low : size >= high;
  }

  function setSubtitleSize(direction) {
    const [low, high, step] = state.boot.video.subtitle_sizes;
    const video = state.project.video;
    video.subtitle_size = Math.min(high, Math.max(low, video.subtitle_size + direction * step));
    $("video-stage")?.style.setProperty("--caption-scale", String(video.subtitle_size / 100));
    $("subtitle-size-value").textContent = `${video.subtitle_size}%`;
    for (const button of document.querySelectorAll("#subtitle-size button")) button.disabled = sizeLimit(button);
    refreshVideoFile();
    saveVideo({video_subtitle_size: video.subtitle_size}, {later: true});
    sync();
  }

  function subtitleControls() {
    const video = state.project.video;
    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    const effectsOn = effectsEnabled(video, reducedMotion);
    const motionPaused = video.effects_enabled !== false && reducedMotion && !effectsOn;
    const sizeButton = (direction, label, text) => {
      const button = h("button", {type: "button", "data-step": String(direction), "aria-label": label, title: label,
                                  onclick: () => setSubtitleSize(direction)}, text);
      button.disabled = !video.subtitles || sizeLimit(button);
      return button;
    };
    return h("div", {class: "stage-controls subtitle-controls"},
      h("label", {class: "check", title: "Show or hide the subtitles (C)"},
        h("input", {type: "checkbox", id: "subtitles-on", checked: video.subtitles,
                    onchange: (event) => setSubtitles(event.target.checked)}),
        "Subtitles"),
      h("div", {class: "seg subtitle-size", id: "subtitle-size", role: "group", "aria-label": "Subtitle size"},
        sizeButton(-1, "Smaller subtitles", "A−"),
        h("span", {class: "num small", id: "subtitle-size-value", "aria-live": "polite"}, `${video.subtitle_size}%`),
        sizeButton(1, "Larger subtitles", "A+")),
      (() => {
        const bootStyles = Array.isArray(state.boot.video?.subtitle_styles) ? state.boot.video.subtitle_styles : [];
        const seen = new Set(bootStyles.map((item) => item.id));
        const styles = [
          ...bootStyles,
          ...DIALOGUE_STYLE_OPTIONS.filter((item) => !seen.has(item.id)),
        ];
        const curStyle = video.subtitle_style || DEFAULT_DIALOGUE_STYLE;
        return h("select", {
          id: "subtitle-style",
          class: "subtitle-style-select",
          "aria-label": "Dialogue subtitle style",
          title: "Choose subtitle & virtual host dialogue style",
          disabled: !video.subtitles,
          value: curStyle,
          onchange: (event) => setSubtitleStyle(event.target.value),
        }, styles.map((item) => h("option", {value: item.id, selected: item.id === curStyle}, item.label)));
      })(),
      (() => {
        const curStyle = video.subtitle_style || DEFAULT_DIALOGUE_STYLE;
        const [avLow, avHigh, avStep] = state.boot.video?.avatar_sizes || [50, 160, 10];
        const [opLow, opHigh, opStep] = state.boot.video?.dialogue_opacities || [0, 100, 5];
        const avVal = video.avatar_size ?? DEFAULT_AVATAR_SIZE;
        const opVal = video.dialogue_opacity ?? DEFAULT_DIALOGUE_OPACITY;
        return h("div", {
          class: "dialogue-tune-controls",
          id: "dialogue-tune-controls",
          hidden: false,
          role: "group",
          "aria-label": "Dialogue avatar and box settings",
        },
          h("label", {
            class: "dialogue-slider",
            id: "dialogue-avatar-control",
            hidden: !styleUsesAvatars(curStyle),
            title: "Adjust character avatar size",
          },
            h("span", {class: "muted small"}, "Avatar"),
            h("input", {
              id: "dialogue-avatar-size",
              type: "range",
              min: String(avLow),
              max: String(avHigh),
              step: String(avStep),
              disabled: !video.subtitles,
              value: String(avVal),
              oninput: (event) => setAvatarSize(event.target.value),
            }),
            h("span", {id: "dialogue-avatar-size-value", class: "num small muted"}, `${avVal}%`)),
          avatarHoldControl(video.avatar_hold, !video.subtitles, seconds => {
            state.project.video.avatar_hold = seconds;
            refreshVideoFile();
            saveVideo({video_avatar_hold: seconds}, {later: true});
            sync();
          }),
          h("label", {class: "dialogue-slider", title: "Adjust subtitle box opacity (0% = no box, 100% = solid)"},
            h("span", {class: "muted small"}, "Box"),
            h("input", {
              id: "dialogue-box-opacity",
              type: "range",
              min: String(opLow),
              max: String(opHigh),
              step: String(opStep),
              disabled: !video.subtitles,
              value: String(opVal),
              oninput: (event) => setDialogueOpacity(event.target.value),
            }),
            h("span", {id: "dialogue-box-opacity-value", class: "num small muted"}, `${opVal}%`)),
          h("label", {class: "check small", title: "Automatically split long sentences into timed pages so subtitles never clip"},
            h("input", {
              id: "subtitle-auto-split",
              type: "checkbox",
              disabled: !video.subtitles,
              checked: video.subtitle_auto_split === true,
              onchange: (event) => {
                video.subtitle_auto_split = event.target.checked;
                refreshVideoFile();
                saveVideo({video_subtitle_auto_split: video.subtitle_auto_split});
                sync();
              },
            }),
            "Auto-split"));
      })(),
      (() => {
        const transInfo = state.project.subtitle_translations || {};
        const hasTrans = Boolean(transInfo.has_active);
        const displayMode = video.subtitle_translation_display || "bilingual";
        const bilingualOrder = video.subtitle_bilingual_order || "original_first";
        const secSize = video.subtitle_secondary_size ?? 78;
        const bootVideo = state.boot.video || {};
        const languages = Array.isArray(bootVideo.subtitle_languages) ? bootVideo.subtitle_languages : [];
        const translators = Array.isArray(bootVideo.subtitle_translators) ? bootVideo.subtitle_translators : [];
        const models = Array.isArray(bootVideo.subtitle_translation_models) ? bootVideo.subtitle_translation_models : [];
        const SubtitleKit = window.H3SubtitleKit;

        const controls = [];
        if (hasTrans) {
          controls.push(
            h("div", {
              class: "seg subtitle-translation-display",
              id: "subtitle-translation-display",
              role: "group",
              "aria-label": "Subtitle translation display",
            },
              [["original", "Original"], ["bilingual", "Bilingual"], ["translated", transInfo.active_language || "Translated"]].map(([id, label]) =>
                h("button", {
                  type: "button",
                  disabled: !video.subtitles,
                  "aria-pressed": String(displayMode === id),
                  onclick: () => {
                    video.subtitle_translation_display = id;
                    refreshVideoFile();
                    saveVideo({video_subtitle_translation_display: id});
                    renderPlayer();
                    sync();
                  },
                }, label))),
          );
          if (displayMode === "bilingual") {
            controls.push(
              h("select", {
                id: "subtitle-bilingual-order",
                class: "subtitle-style-select",
                "aria-label": "Bilingual top row",
                disabled: !video.subtitles,
                value: bilingualOrder,
                onchange: (e) => {
                  video.subtitle_bilingual_order = e.target.value;
                  refreshVideoFile();
                  saveVideo({video_subtitle_bilingual_order: video.subtitle_bilingual_order});
                  sync();
                },
              },
                h("option", {value: "original_first", selected: bilingualOrder === "original_first"}, "Original top"),
                h("option", {value: "translation_first", selected: bilingualOrder === "translation_first"}, "Translation top")),
              h("label", {class: "dialogue-slider", title: "Secondary subtitle row size (% of primary)"},
                h("span", {class: "muted small"}, "2nd"),
                h("input", {
                  id: "subtitle-secondary-size",
                  type: "range",
                  min: "60",
                  max: "110",
                  step: "5",
                  disabled: !video.subtitles,
                  value: String(secSize),
                  oninput: (e) => {
                    video.subtitle_secondary_size = Number(e.target.value);
                    const out = $("subtitle-secondary-size-value");
                    if (out) out.textContent = `${video.subtitle_secondary_size}%`;
                    refreshVideoFile();
                    saveVideo({video_subtitle_secondary_size: video.subtitle_secondary_size}, {later: true});
                    sync();
                  },
                }),
                h("span", {id: "subtitle-secondary-size-value", class: "num small muted"}, `${secSize}%`)),
            );
          }
        }

        if (SubtitleKit && languages.length) {
          const prefs = SubtitleKit.loadPrefs();
          let chosenLang = transInfo.active_language || prefs.language || languages[0] || "English";
          let chosenTrans = SubtitleKit.resolveTranslator({translators, gpu: Boolean(state.boot.gpu), saved: prefs.translator});
          let chosenModel = SubtitleKit.resolveModel({models, saved: prefs.model});
          let includeCtx = Boolean(prefs.includeContext);

          const langSelect = h("select", {
            class: "field",
            "aria-label": "Subtitle translation language",
            onchange: (e) => {
              chosenLang = e.target.value;
              SubtitleKit.savePref("language", chosenLang);
            },
          });
          SubtitleKit.populateLanguageSelect(langSelect, languages, chosenLang);

          const wordAligned = Boolean(state.project?.result?.word_timing);
          let withRefine = state.subtitleWithRefine !== false;
          let refineNote = state.subtitleRefineNote || "";

          const statusEl = h("p", {class: "small muted h3-sub-status"}, state.subtitleTransStatus || "");
          const noteInput = h("input", {
            type: "text",
            class: "field",
            value: refineNote,
            placeholder: "Optional note (e.g. keep names in English)",
            "aria-label": "Optional translation & refine note",
            hidden: !withRefine,
            disabled: Boolean(state.subtitleTransBusy),
            oninput: (e) => {
              refineNote = e.target.value;
              state.subtitleRefineNote = refineNote;
            },
          });
          const translateBtn = h("button", {
            type: "button",
            class: "btn primary sm",
            disabled: Boolean(state.subtitleTransBusy),
            onclick: async () => {
              state.subtitleTransBusy = true;
              state.subtitlePopoverOpen = true;
              state.subtitleTransStatus = withRefine
                ? `Translating, splitting & polishing (${chosenLang})…`
                : `Translating subtitles to ${chosenLang}…`;
              renderPlayer();
              try {
                const body = {
                  ...SubtitleKit.buildTranslationOptions({
                    language: chosenLang,
                    translator: chosenTrans,
                    model: chosenModel,
                    includeContext: includeCtx,
                  }),
                  refine: withRefine,
                  allow_split: withRefine,
                  instruction: withRefine ? refineNote.trim() : "",
                };
                const updated = await api(
                  `/project/subtitles/translate?name=${encodeURIComponent(state.project.name)}`,
                  {method: "POST", body: JSON.stringify(body)},
                );
                const rr = updated?.refine_result;
                state.subtitleTransStatus = rr
                  ? `Done · ${chosenLang} (${rr.split_count ? `${rr.split_count} split, ` : ""}${rr.changed_count ?? 0} polished).`
                  : `Translated to ${chosenLang}.`;
                if (updated) {
                  state.project = updated;
                  sync();
                }
              } catch (err) {
                state.subtitleTransStatus = err?.message || "Translation failed.";
              } finally {
                state.subtitleTransBusy = false;
                renderPlayer();
              }
            },
          }, state.subtitleTransBusy
            ? (withRefine ? "Translating & refining…" : "Translating…")
            : (withRefine ? "Translate & Refine" : "Translate subtitles"));

          const revertBtn = transInfo.can_revert ? h("button", {
            type: "button",
            class: "btn sm",
            disabled: Boolean(state.subtitleTransBusy),
            onclick: async () => {
              state.subtitleTransBusy = true;
              state.subtitlePopoverOpen = true;
              renderPlayer();
              try {
                const updated = await api(
                  `/project/subtitles/refine?name=${encodeURIComponent(state.project.name)}`,
                  {method: "POST", body: JSON.stringify({language: transInfo.active_language || "", revert: true})},
                );
                state.subtitleTransStatus = "Reverted to unrefined translation.";
                if (updated) {
                  state.project = updated;
                  sync();
                }
              } catch (err) {
                state.subtitleTransStatus = err?.message || "Revert failed.";
              } finally {
                state.subtitleTransBusy = false;
                renderPlayer();
              }
            },
          }, "Revert") : null;

          const pickerHost = h("div");
          const mountPicker = () => {
            pickerHost.replaceChildren(SubtitleKit.renderTranslatorPicker({
              gpu: Boolean(state.boot.gpu),
              translators,
              models,
              globalLlmSummary: bootVideo.global_llm_summary || "",
              translator: chosenTrans,
              model: chosenModel,
              includeContext: includeCtx,
              onChange: (next) => {
                chosenTrans = next.translator;
                chosenModel = next.model;
                includeCtx = next.includeContext;
                mountPicker();
              },
            }));
          };
          mountPicker();

          const alignPill = wordAligned
            ? h("span", {class: "h3-align-pill is-ready", title: "Word-level timestamps active: splits stay exact"}, "✓ Word-aligned")
            : h("span", {class: "h3-align-pill is-warn", title: "Run Time words first for exact split & karaoke timing"}, "Run Time words first");

          const menuEl = h("details", {
            class: "menu subtitle-translate-menu",
            id: "subtitle-translate-menu",
            open: Boolean(state.subtitlePopoverOpen),
            ontoggle: (e) => { state.subtitlePopoverOpen = Boolean(e.target.open); },
          },
            h("summary", {class: "btn btn-small", title: "Translate, split & polish subtitles"},
              hasTrans ? `🌐 ${transInfo.active_language}` : "🌐 Translate"),
            h("div", {class: "menu-items subtitle-translate-popover"},
              h("div", {class: "row between gap-sm"},
                h("strong", {class: "small"}, "Subtitle Translation"),
                alignPill),
              h("label", {class: "stack tight"},
                h("span", {class: "small muted"}, "Target language"),
                langSelect),
              pickerHost,
              h("label", {
                class: "check-row small h3-refiner-split-opt",
                title: "In one pass: keep spoken original words verbatim, split long sentences on word timestamps, and polish translations for screen",
              },
                h("input", {
                  type: "checkbox",
                  checked: withRefine,
                  disabled: Boolean(state.subtitleTransBusy),
                  onchange: (e) => {
                    withRefine = e.target.checked;
                    state.subtitleWithRefine = withRefine;
                    noteInput.hidden = !withRefine;
                    translateBtn.textContent = withRefine ? "Translate & Refine" : "Translate subtitles";
                  },
                }),
                h("span", {}, "Split long lines & polish with LLM")),
              noteInput,
              h("div", {class: "row gap-sm h3-refiner-actions"}, translateBtn, revertBtn),
              statusEl));
          controls.push(menuEl);
        }
        return controls.length ? h("div", {class: "row gap-sm subtitle-translation-bar", style: "display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap"}, ...controls) : null;
      })(),
      visualSource() === "stills" ? h("label", {class: "check", title: motionPaused
        ? "Your system requests reduced motion. Turn this on to play effects for this project."
        : "Include visual effects in playback and saved videos"},
        h("input", {type: "checkbox", id: "effects-on", checked: effectsOn,
          onchange: (event) => {
            video.effects_enabled = event.target.checked;
            video.effects_override_reduced_motion = event.target.checked && Boolean(reducedMotion);
            saveVideo({video_effects: video.effects_enabled,
              video_effects_override_reduced_motion: video.effects_override_reduced_motion});
            const hint = $("effects-motion-hint");
            if (hint) hint.hidden = true;
            sync();
          }}), "FX") : null,
      visualSource() === "stills" ? h("span", {id: "effects-engine", class: "muted small"}, "FX · Idle") : null,
      visualSource() === "stills" && stageInteraction ? (() => {
        const interact = stageInteraction();
        const curMode = interact?.getMode?.() || "off";
        const parallaxOn = Boolean(interact?.getParallax?.());
        const focusOn = Boolean(interact?.getFocus?.());
        return h("div", {class: "seg stage-interact-seg", id: "stage-interact-mode", role: "group", "aria-label": "Interactive stage mode"},
          h("button", {
            type: "button",
            id: "stage-3d-look",
            "data-parallax": "toggle",
            "aria-pressed": String(parallaxOn),
            disabled: !effectsOn,
            title: "Toggle 2.5D depth parallax movement",
            onclick: () => interact?.setParallax?.(!interact.getParallax?.()),
          }, "3D Look"),
          h("button", {
            type: "button",
            id: "stage-focus",
            "data-focus": "toggle",
            "aria-pressed": String(focusOn),
            disabled: !effectsOn,
            title: "Toggle depth-of-field focus effects (focus pulls, rack focus, background blur)",
            onclick: () => interact?.setFocus?.(!interact.getFocus?.()),
          }, "Focus"),
          [
            ["light", "3D Light", "Move cursor to relight the 3D scene with live depth-map shadows"],
          ].map(([id, label, tip]) => h("button", {
            type: "button",
            "data-mode": id,
            "aria-pressed": String(curMode === id),
            disabled: !effectsOn,
            title: tip,
            onclick: () => interact?.setMode?.(interact.getMode?.() === id ? "off" : id),
          }, label)));
      })() : null,
      visualSource() === "stills" && stageInteraction ? (() => {
        const interact = stageInteraction();
        const curMode = interact?.getMode?.() || "off";
        const types = interact?.lightTypes || [];
        const curType = interact?.getLightType?.() || "point";
        const curPct = Math.round((interact?.getLightStrength?.() ?? 0.55) * 100);
        return h("div", {
          class: "stage-light-controls",
          id: "stage-light-controls",
          hidden: curMode !== "light",
          role: "group",
          "aria-label": "Manual 3D light settings",
        },
          h("select", {
            id: "stage-light-type",
            class: "stage-light-select",
            "aria-label": "3D light type",
            disabled: !effectsOn,
            value: curType,
            onchange: (event) => interact?.setLightType?.(event.target.value),
          }, types.map((item) => h("option", {value: item.id, selected: item.id === curType}, item.label))),
          h("label", {class: "stage-light-strength", title: "3D light strength"},
            h("input", {
              id: "stage-light-strength",
              type: "range",
              min: "15",
              max: "100",
              step: "5",
              disabled: !effectsOn,
              value: String(curPct),
              oninput: (event) => interact?.setLightStrength?.(Number(event.target.value) / 100),
            }),
            h("span", {id: "stage-light-strength-val", class: "muted small"}, `${curPct}%`)),
          h("button", {
            type: "button",
            id: "stage-light-save",
            class: "btn btn-small",
            disabled: !effectsOn || !interact?.canSaveLight?.(),
            title: "Save this 3D light position, type, and strength to the current shot",
            onclick: () => interact?.saveManualLight?.(),
          }, "Save light"));
      })() : null,
      visualSource() === "stills" ? h("span", {id: "effects-motion-hint", class: "muted small", hidden: !motionPaused},
        "Reduced motion") : null,
      fullscreen ? fullscreenButton : null);
  }

  let persistentStills = null;
  let stillsClickHandler = null;
  let download = null;
  let publishing = false;
  function publishLabel() {
    return publishing ? "Publishing…" : "Publish to Cloudflare";
  }
  async function publishSite(event) {
    if (publishing) return;
    const name = state.project.name;
    publishing = true;
    const button = event.currentTarget;
    button.disabled = true;
    button.firstElementChild.textContent = publishLabel();
    button.closest("details")?.removeAttribute("open");
    const start = performance.now();
    const elapsed = () => clock(Math.floor((performance.now() - start) / 1000));
    const timer = h("span", {class: "num muted"}, elapsed());
    const status = h("div", {role: "status"}, "Saving edits…");
    const bar = h("progress", {"aria-label": "Cloudflare publishing progress"});
    const detail = h("div", {class: "small muted num", hidden: true});
    const panel = h("aside", {class: "publish-progress"},
      h("div", {class: "publish-heading"}, h("strong", {}, "Cloudflare · " + name), timer),
      status, bar, detail);
    document.body.append(panel);
    const interval = setInterval(() => { timer.textContent = elapsed(); }, 1000);
    function onProgress({stage, done, total, bytes, totalBytes, cached}) {
      const fraction = totalBytes ? bytes / totalBytes : total ? done / total : null;
      if (fraction === null) bar.removeAttribute("value");
      else bar.value = fraction;
      status.textContent = total === 0 ? "All files already uploaded"
        : total ? stage + " · " + Math.floor(fraction * 100) + "%" : stage;
      const mb = n => (n / 1048576).toFixed(1);
      const parts = [];
      if (total) parts.push(done + "/" + total + " files");
      if (totalBytes) parts.push(mb(bytes) + "/" + mb(totalBytes) + " MiB");
      if (cached) parts.push(cached + " cached");
      detail.hidden = !parts.length;
      detail.textContent = parts.join(" · ");
    }
    try {
      await flushStage();
      if (state.project?.name !== name) return;
      const {url, ready} = await api(named("/project/video/publish", name), {
        method: "POST", body: {public: true, progress: true}, unscoped: true, onProgress,
      });
      if (!url) throw new Error("Cloudflare did not return a site URL.");
      const link = h("a", {href: url, target: "_blank", rel: "noopener noreferrer",
        style: "overflow-wrap:anywhere;color:inherit"}, url);
      const dialog = h("dialog", {class: "dialog", "aria-label": "Cloudflare Pages", onclose: () => dialog.remove()},
        h("form", {method: "dialog"},
          h("strong", {}, ready ? "Published to Cloudflare" : "Cloudflare is still deploying"),
          h("div", {}, name + " · Public website · " + elapsed()), link,
          h("div", {class: "dialog-buttons"},
            h("button", {class: "btn", type: "submit"}, "Close"),
            h("button", {class: "btn btn-primary", type: "button", onclick: async (e) => {
              const copy = e.currentTarget;
              try {
                await navigator.clipboard.writeText(url);
                copy.textContent = "Copied";
              } catch {
                window.prompt("Copy the public URL", url);
              }
            }}, "Copy link"))));
      document.body.append(dialog);
      dialog.showModal();
    } catch (error) {
      toast("Publishing failed. " + error.message);
    } finally {
      clearInterval(interval);
      panel.remove();
      publishing = false;
      const control = $("publish-site");
      if (control) {
        control.disabled = false;
        control.firstElementChild.textContent = publishLabel();
      }
    }
  }
  let exportingSite = false;
  async function exportSite(event) {
    if (exportingSite) return;
    const button = event.currentTarget;
    const name = state.project.name;
    const filename = name + "-site.zip";
    const url = API + named("/project/video/site", name);
    exportingSite = true;
    button.disabled = true;
    button.textContent = "Packaging website…";
    try {
      let file = null;
      if (typeof window.showSaveFilePicker === "function") {
        try {
          file = await window.showSaveFilePicker({
            suggestedName: filename,
            types: [{description: "Static website", accept: {"application/zip": [".zip"]}}],
          });
        } catch (pickerError) {
          if (pickerError?.name === "AbortError") throw pickerError;
          file = null;
        }
      }
      if (state.project?.name !== name) return;
      await flushStage();
      const response = await fetch(url, {method: "POST"});
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.error || detail.detail || "Could not create the website ZIP.");
      }
      if (file) {
        await response.body.pipeTo(await file.createWritable());
      } else {
        const href = URL.createObjectURL(await response.blob());
        h("a", {href, download: filename}).click();
        setTimeout(() => URL.revokeObjectURL(href), 60000);
      }
      toast("Website ZIP ready. Publish the extracted folder with index.html at its root.");
    } catch (error) {
      if (error.name !== "AbortError") toast("Website export failed. " + error.message);
    } finally {
      exportingSite = false;
      const control = $("export-site");
      if (control) {
        control.disabled = false;
        control.textContent = "Export website (HTML ZIP)";
      }
    }
  }
  function downloadStats() {
    return exportStats(clock, (performance.now() - download.started) / 1000, download.rendered);
  }
  function downloadLabel() {
    return "Cancel · " + download.progress + " · " + downloadStats();
  }
  function updateDownload() {
    const button = $("browser-export");
    if (button && download) button.textContent = downloadLabel();
  }
  function exportButton() {
    if (!download) return exportDropdown(h, state.project, exportVideo);
    return h("div", {id: "browser-export-control"},
      h("button", {type: "button", class: "btn btn-small", id: "browser-export", title: "Cancel browser export",
        onclick: () => download?.controller.abort()}, downloadLabel()));
  }

  async function exportVideo(settings) {
    if (download) return;
    const refresh = () => $("browser-export-control")?.replaceWith(exportButton());
    const controller = new AbortController();
    download = {controller, progress: "Preparing WebGPU…", started: performance.now(), rendered: 0};
    refresh();
    const timer = setInterval(updateDownload, 1000);
    try {
      await flushStage();
      controller.signal.throwIfAborted();
      const {name, video, result, speakers} = state.project;
      const interaction = stageInteraction?.();
      const options = {
        settings, video: structuredClone(video), result: structuredClone({sounds: result.sounds, lines: result.lines}),
        speakers: structuredClone(speakers || []),
        projectName: name,
        mixVersion: result.version,
        audioUrl: mixAudioUrl(API, name, result.version) + "&export=1", signal: controller.signal,
        enabled: effectsEnabled(video, window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches),
        interaction: {focus: interaction?.getFocus(), parallax: interaction?.getParallax()},
        onProgress(percent, rendered) {
          download.rendered = rendered;
          options.onStatus("WebGPU · " + percent + "%");
        },
        onStatus(progress) {
          if (controller.signal.aborted || download.progress === progress) return;
          download.progress = progress;
          updateDownload();
        },
      };
      const {renderMP4} = await import("./browser_export.js");
      const blob = await renderMP4(options);
      controller.signal.throwIfAborted();
      const url = URL.createObjectURL(blob);
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      h("a", {href: url, download: name + ".mp4"}).click();
      toast("MP4 exported · " + downloadStats());
    } catch (error) {
      if (!controller.signal.aborted) toast("Browser export failed. " + error.message + " You can use Save to Media.");
    } finally {
      clearInterval(timer);
      controller.abort(); // Stop any pending audio retry if GPU setup failed.
      download = null;
      refresh();
    }
  }

  function renderPlayer() {
    for (const key of Object.keys(viewports)) delete viewports[key];
    const result = state.project.result;
    const source = result ? visualSource() : null;
    const showingVideo = Boolean(source);
    const hostScreenHidden = Boolean(box.closest?.("main")?.hidden || box.parentElement?.hidden);
    if (!showingVideo || hostScreenHidden) fullscreen?.exit();
    if (!result) {
      playerHead = playerDeck = compactScrubEl = rateButtonEl = timelineWrapEl = stageLayoutGroupEl = stageResizerEl = null;
      syncStageView(false);
      renderTimelineSelectionBar();
      box.replaceChildren(h("div", {class: "not-spoken"},
        h("strong", {}, "Not spoken yet"),
        h("p", {class: "muted"}, "Speak renders the project as last saved in the Soundstage tab. "
          + "Its timeline, lines and takes appear here.")));
      return;
    }
    const openTimelineBtn = state.screen !== "timeline" ? h("button", {
      type: "button",
      class: "btn btn-small",
      id: "player-open-timeline",
      title: "Open Master Stage & Export",
      onclick: () => show("timeline"),
    }, "Open Stage") : null;
    const playButton = h("button", {type: "button", class: "play", id: "play", "aria-label": "Play",
                                    onclick: () => playback.toggle()}, svg(ICONS.play, 18, true));
    const rateButton = h("button", {
      type: "button", class: "btn btn-small player-rate num", id: "player-rate",
      title: "Cycle playback speed",
      onclick: () => {
        playbackRate = RATES[(RATES.indexOf(playbackRate) + 1) % RATES.length];
        const p = getPlayer();
        if (p) p.playbackRate = playbackRate;
        rateButton.textContent = `${playbackRate}×`;
      },
    }, `${playbackRate}×`);
    const stageLayoutToggle = state.screen === "timeline" && showingVideo ? h("div", {
      class: "seg layout-toggle stage-layout-toggle",
      id: "stage-layout-toggle",
      role: "group",
      "aria-label": "Stage layout",
    }, STAGE_LAYOUT_OPTIONS.map((option) => h("button", {
      type: "button",
      id: `stage-layout-${option.id}`,
      "data-stage-layout": option.id,
      "aria-pressed": String(stageLayout === option.id),
      "aria-label": option.label,
      title: option.title,
      onclick: () => setStageLayout(option.id),
    }, svg(option.icon, 16)))) : null;
    const visualShotCount = state.project.video?.plan?.rows?.length || 0;
    const hasVisualShots = state.screen === "illustrate" && visualShotCount > 0;
    const expandToggle = (isVoicesDockedScreen() || hasVisualShots) ? (() => {
      const expanded = isTimelineOpen();
      const label = state.screen === "illustrate" ? "Shots timeline" : "Voices timeline";
      const meta = state.screen === "illustrate"
        ? ` · ${visualShotCount} shot${visualShotCount === 1 ? "" : "s"}`
        : ` · ${result.lines.length} line${result.lines.length === 1 ? "" : "s"}`;
      return h("button", {
        type: "button",
        id: "player-timeline-expand",
        class: "estimate-toggle timeline-expand-toggle",
        "aria-expanded": String(expanded),
        title: state.screen === "illustrate" ? "Expand or collapse visual timeline lanes" : "Expand or collapse speaker timeline lanes",
        onclick: () => {
          const next = setTimelineOpen(!isTimelineOpen());
          if (state.screen === "illustrate") {
            renderPlayer();
          } else {
            syncStageView(Boolean(state.project?.result));
            expandToggle.setAttribute?.("aria-expanded", String(next));
          }
          syncTimelineScroll({time: getActiveFocusTime(), force: true, behavior: "auto", reason: "zoom"});
          sync();
        },
      }, svg("m6 15 6-6 6 6", 14), h("span", {class: "timeline-expand-label"}, label), h("span", {class: "muted small timeline-expand-meta"}, meta));
    })() : null;
    const head = h("div", {class: "player-head"},
      playButton,
      expandToggle,
      h("button", {type: "button", class: "btn btn-small", id: "retry-stage-host", hidden: true,
        onclick: retryHost}, "Retry host"),
      h("div", {class: "player-title"},
        h("strong", {}, result.title || state.project.title || state.project.name),
        h("span", {class: "muted small num", id: "clock"}, `0:00 / ${clock(result.duration)}`),
        h("span", {class: "muted small", id: "playback-status", role: "status", hidden: true})),
      h("span", {class: "spacer player-head-spacer"}),
      stageLayoutToggle,
      rateButton,
      h("div", {class: "player-head-actions"},
        openTimelineBtn,
        state.production ? h("button", {type:"button", class:"btn btn-small", id:"pt-range",
          title:"Mark I / O · Shift + arrows for frames", onclick:state.production.switchRange}, "Range") : null,
        state.screen === "timeline" && showingVideo && source === "stills" ? exportButton() : null,
        state.screen === "timeline" && showingVideo ? videoFileButton() : null,
        state.screen === "timeline" ? h("details", {class: "menu stage-more-menu"},
          h("summary", {class: "btn btn-small", title: "Export website, download audio or SRT, or clean unused takes"}, "More ▾"),
          h("div", {class: "menu-items"},
            source === "stills" ? h("button", {
              type: "button", id: "export-site", disabled: exportingSite, onclick: exportSite,
              title: "Bundle the player, mix, clips, images and animation for static hosting",
            }, exportingSite ? "Packaging website…" : "Export website (HTML ZIP)") : null,
            source === "stills" ? h("button", {
              type: "button", id: "publish-site", disabled: publishing, onclick: publishSite,
              title: "Publish the mix, images, video and animation publicly. Publishing again updates the same URL.",
            }, h("span", {}, publishLabel()), h("small", {class: "muted", style: "display:block"}, "Public website")) : null,
            h("a", {class: "menu-link-item", href: mixAudioUrl(API, state.project.name, result.version), download: result.file,
              title: "Download mix audio"}, showingVideo ? "Download audio" : "Download"),
            result.lines?.length
              ? h("a", {class: "menu-link-item", href: `${API}${named("/subtitles?format=srt")}`, title: "Download SRT subtitles"}, "Download SRT subtitles")
              : null,
            h("button", {
              type: "button",
              id: "clear-history-takes",
              disabled: isRunning(),
              title: "Remove unused history takes from disk while keeping this mix's takes and Media outputs",
              onclick: () => clearHistoryTakes(),
            }, "Clean unused takes"))) : null));
    let stage = null;
    stageAreaEl = null;
    videoStageEl = null;
    stageControlsEl = null;
    if (showingVideo) {
      const playing = () => playback.toggle();
      const stills = source === "stills";
      // The stills slide along the mix's audio; an older mix with only a rendered video plays that.
      const onStageClick = (event) => {
        if (stageInteraction?.()?.handleStageClick?.(event)) return;
        playing();
      };
      const picture = stills
        ? (() => {
            stillsClickHandler = onStageClick;
            if (!persistentStills) {
              persistentStills = h("div", {class: "stills", onclick: (event) => stillsClickHandler?.(event)},
                Object.values(stageLayers(sync)));
            }
            return persistentStills;
          })()
        : mixVideo;
      mixVideo.hidden = stills;
      if (stills) document.body.append(mixVideo);
      else mixVideo.onclick = playing;
      // Drawn stills keep the frame they were drawn in; a tall one gets a tall stage.
      const tall = (stills ? state.project.video.stills.orientation : state.project.video.orientation) === "portrait";
      const curMode = stageInteraction?.()?.getMode?.() || "parallax";
      videoStageEl = h("div", {class: tall ? "video-stage portrait" : "video-stage", id: "video-stage",
                "data-interact-mode": curMode,
                style: {
                  "--caption-scale": String(state.project.video.subtitle_size / 100),
                  "--gd-avatar-scale": String((state.project.video.avatar_size ?? DEFAULT_AVATAR_SIZE) / 100),
                  "--gd-box-alpha": String((state.project.video.dialogue_opacity ?? DEFAULT_DIALOGUE_OPACITY) / 100),
                }},
        picture,
        stills ? h("div", {class: "stage-hover-mask", id: "stage-hover-mask", "aria-hidden": "true"}) : null,
        stills ? h("span", {class: "stage-interact-hud", id: "stage-interact-hud", "aria-live": "off", hidden: true}) : null,
        h("p", {class: "video-caption", id: "video-caption", "aria-live": "off"}));
      stageControlsEl = subtitleControls();
      stageAreaEl = h("div", {class: tall ? "video-area is-portrait" : "video-area"},
        videoStageEl,
        stageControlsEl);
      stage = stageAreaEl;
    } else {
      mixVideo.hidden = true;
      document.body.append(mixVideo);
    }

    const duration = result.duration || Math.max(0, ...result.lines.map((line) => line.end));
    const place = (start, end) => ({left: `${Math.min(start / duration, 1) * 100}%`,
                                    width: `${Math.max(end - start, 0) / duration * 100}%`});
    // One lane per speaker, in the cast's order, under a "Voices" heading; each clip keeps its line's index.
    const laneHeight = (count) => ({"--rows": count});
    const names = [...new Set([...result.speakers.map((speaker) => speaker.name), ...result.lines.map((line) => line.speaker)])]
      .filter((name) => result.lines.some((line) => line.speaker === name));
    const lanes = [];
    const tracks = [];
    const shots = shotLanes(place);
    if (shots.length) {
      const shotGroup = h("span", {class: "lane-group lane-group-shots", "data-track-group": "shots"}, "Shots");
      const shotGap = h("span", {class: "lane-gap", "data-track-group": "shots", "aria-hidden": "true"});
      for (const item of shots) {
        item.name?.setAttribute?.("data-track-group", "shots");
        if (item.name?.dataset) item.name.dataset.trackGroup = "shots";
        item.lane?.setAttribute?.("data-track-group", "shots");
        if (item.lane?.dataset) item.lane.dataset.trackGroup = "shots";
      }
      lanes.push(shotGroup, ...shots.map(({name}) => name));
      tracks.push(shotGap, ...shots.map(({lane}) => lane));
    }
    lanes.push(h("span", {class: "lane-group", "data-track-group": "voices"}, "Voices"));
    tracks.push(h("span", {class: "lane-gap", "data-track-group": "voices", "aria-hidden": "true"}));
    for (const name of names) {
      const indexes = result.lines.flatMap((line, index) => (line.speaker === name ? [index] : []));
      const placed = rows(indexes.map((index) => result.lines[index]));
      const color = toneColor(speakerTone(name));
      lanes.push(h("button", {
        type: "button",
        class: "lane-name lane-name-btn",
        "data-speaker": name,
        "data-track-group": "voices",
        style: {...laneHeight(placed.count), color},
        title: `${name} · click to spotlight, double-click to open in Cast & sounds`,
        onclick: () => {
          const same = timelineSpotlight?.speaker === name;
          setTimelineSelection({kind: "speaker", name});
          applyTimelineSpotlight(same ? null : {speaker: name});
        },
        ondblclick: (event) => {
          clearDblClick(event);
          openCastSpeaker(name);
        },
      }, h("i", {style: {background: color}}), name));
      tracks.push(h("div", {class: "lane", "data-track-group": "voices", style: {"--rows": placed.count}}, indexes.map((index, at) => {
        const line = result.lines[index];
        return h("button", {
          type: "button", class: "clip", "data-line": index, "data-speaker": line.speaker,
          title: `${line.speaker}: ${line.text} · double-click to edit in Speech tracks`,
          "aria-label": `Play from ${line.speaker}: ${line.text}`,
          style: {...place(line.start, line.end), "--row": placed.placed[at], background: color},
          onclick: (event) => {
            event.stopPropagation();
            pickedSound = null;
            applyTimelineSpotlight(null);
            pick(index, {seek: true});
            setTimelineSelection({kind: "line", index});
          },
          ondblclick: (event) => {
            clearDblClick(event);
            pickedSound = null;
            openLine(index);
          },
        });
      })));
    }
    const hasAudioExtras = Boolean(result.sounds.length || (result.music && duration > 0));
    if (hasAudioExtras) {
      lanes.push(h("span", {class: "lane-group", "data-track-group": "sounds"}, "Sounds"));
      tracks.push(h("span", {class: "lane-gap", "data-track-group": "sounds", "aria-hidden": "true"}));
    }
    if (result.sounds.length) {
      const soundRows = rows(result.sounds);
      // The sounds lane has no name of its own; an empty one keeps the names column level with it.
      lanes.push(h("span", {class: "lane-name", "data-track-group": "sounds", style: laneHeight(soundRows.count)}, "Effects"));
      tracks.push(h("div", {class: "lane", "data-track-group": "sounds", style: {"--rows": soundRows.count}},
        result.sounds.map((sound, index) => h("button", {
          type: "button", class: `clip ${sound.loop ? "bed" : "cue"}`, "data-sound": index, "data-sound-name": sound.name,
          title: `${sound.name} (${sound.loop ? "looped" : "one-shot"}) · double-click to open in Cast & sounds`,
          "aria-label": `Play from sound: ${sound.name}`,
          style: {...place(sound.start, sound.end), "--row": soundRows.placed[index]},
          onclick: (event) => {
            event.stopPropagation();
            for (const clip of document.querySelectorAll("#lanes .clip.picked, #lanes .shot-clip.picked, #lanes .video-slot-clip.picked")) clip.classList.remove("picked");
            event.currentTarget.classList.add("picked");
            pickedSound = sound;
            applyTimelineSpotlight(null);
            setTimelineSelection({kind: "sound", index, name: sound.name});
            if (state.screen === "mix") {
              selectMixTab?.("mix-tab-line");
              renderInspector();
            }
            seek(sound.start);
          },
          ondblclick: (event) => {
            clearDblClick(event);
            pickedSound = sound;
            openCastSound(sound.name);
          },
        }, h("span", {"aria-hidden": "true"}, sound.name)))));
    }
    if (result.music && duration > 0) {
      lanes.push(h("button", {
        type: "button",
        class: "lane-name lane-name-btn",
        "data-music": "true",
        "data-track-group": "sounds",
        style: laneHeight(1),
        title: "Background music · double-click to open in Cast & sounds",
        onclick: () => {
          const same = Boolean(timelineSpotlight?.music);
          setTimelineSelection({kind: "music"});
          applyTimelineSpotlight(same ? null : {music: true});
        },
        ondblclick: (event) => {
          clearDblClick(event);
          openCastMusic();
        },
      }, "Music"));
      tracks.push(h("div", {class: "lane", "data-track-group": "sounds", style: {"--rows": 1}},
        h("button", {
          type: "button", class: "clip bed", "data-music": "true",
          title: "Background music · double-click to open in Cast & sounds",
          style: {...place(result.music.start, result.music.end), "--row": 0},
          "aria-label": "Play from the start of background music",
          onclick: (event) => {
            event.stopPropagation();
            applyTimelineSpotlight(null);
            setTimelineSelection({kind: "music"});
            seek(0);
          },
          ondblclick: (event) => {
            clearDblClick(event);
            openCastMusic();
          },
        }, h("span", {"aria-hidden": "true"}, "Background music"))));
    }
    const buildRuler = (track, {minTicks = 3, stepSeconds = 10, title = null} = {}) => {
      const el = h("div", {class: "ruler num", "aria-hidden": "true", title});
      const render = () => {
        const ticks = Math.min(24, Math.max(minTicks, Math.floor(duration / stepSeconds) * zoomLevels[track]));
        el.replaceChildren(...Array.from({length: ticks}, (_, index) => {
          const at = duration * index / ticks;
          return h("span", {style: {left: `${at / duration * 100}%`}}, clock(at));
        }));
      };
      const redraw = () => {
        render();
        if (state.production) {
          el.append(h("i", {class:"pt-span",hidden:true}));
          requestAnimationFrame(state.production.paintRange);
        }
      };
      redraw();
      return {el, render:redraw};
    };
    const buildCompactScrub = (viewport, titleText, countText, {wrapClass = "", extraHead = null, beforeSync = null} = {}) =>
      h("div", {class: wrapClass ? `compact-scrub-wrap ${wrapClass}` : "compact-scrub-wrap"},
        h("div", {class: "compact-scrub-head"},
          h("span", {class: "compact-scrub-title"}, h("strong", {}, titleText), countText),
          extraHead,
          h("span", {class: "spacer"}),
          beforeSync,
          viewport.syncControls,
          viewport.zoomControls,
          h("span", {class: "num compact-scrub-dur"}, clock(duration))),
        viewport.el,
        viewport.minimap);
    const {el: ruler, render: renderRuler} = buildRuler("full", {title: "Drag ruler to scrub"});
    const lanesBox = h("div", {class: "lanes", id: "lanes"}, tracks, h("span", {class: "playhead", id: "playhead", hidden: true}));
    const seekFromEvent = (event, target, {behavior = "smooth"} = {}) => {
      const rect = target.getBoundingClientRect();
      if (!rect.width || duration <= 0) return;
      const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
      const time = ratio * duration;
      seek(event.altKey || !state.production ? time : state.production.snap(time, 7 * duration / rect.width), false, {behavior});
    };
    const bindScrub = (el, {clips = null, dragFromClip = false, behavior = "auto"} = {}) => {
      let drag = null;
      el.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        const onClip = clips && event.target.closest(clips);
        if (onClip && !dragFromClip) return;
        drag = {id: event.pointerId, x: event.clientX, active: !onClip};
        if (drag.active) {
          el.setPointerCapture?.(drag.id);
          seekFromEvent(event, el);
        }
      });
      el.addEventListener("pointermove", (event) => {
        if (!drag) return;
        // Speech clips keep their click action until the pointer moves past the drag threshold.
        if (!drag.active) {
          if (Math.abs(event.clientX - drag.x) <= 4) return;
          drag.active = true;
          el.setPointerCapture?.(drag.id);
        }
        seekFromEvent(event, el, {behavior});
      });
      const endDrag = () => {
        if (drag?.active) el.releasePointerCapture?.(drag.id);
        drag = null;
      };
      el.addEventListener("pointerup", endDrag);
      el.addEventListener("pointercancel", endDrag);
      if (clips) el.addEventListener("click", (event) => {
        if (!event.target.closest(clips)) seekFromEvent(event, el);
      });
    };
    bindScrub(ruler);
    bindScrub(lanesBox, {clips: ".clip, .shot-clip"});
    const timeline = h("div", {
      class: "timeline", role: "group", "aria-label": "Mix timeline",
    }, h("span"), ruler, h("div", {class: "lane-names"}, lanes), lanesBox);
    const full = buildViewport("full", timeline, {renderRuler});
    const positioned = (result.speakers || []).filter((s) => typeof s.pan === "number");
    const stereoStage = positioned.length ? h("span", {class: "stereo-stage", title: "Stereo speaker placement (Left · Center · Right)"},
      "L",
      h("span", {class: "stereo-stage-track"}, positioned.map((s) => h("span", {
        class: "stereo-stage-dot",
        title: `${s.name} (${s.pan < -0.05 ? `Left ${Math.round(Math.abs(s.pan) * 100)}%` : s.pan > 0.05 ? `Right ${Math.round(s.pan * 100)}%` : "Center"})`,
        style: {left: `${((s.pan + 1) / 2) * 100}%`, background: toneColor(s.tone)},
      }))),
      "R") : null;
    const isMixScreen = isVoicesDockedScreen();
    const trackToggles = isMixScreen ? null : h("div", {class: "seg timeline-track-toggles", role: "group", "aria-label": "Visible timeline track groups"},
      [
        shots.length ? ["shots", "Shots"] : null,
        ["voices", "Voices"],
        hasAudioExtras ? ["sounds", "Sounds"] : null,
      ].filter(Boolean).map(([id, label]) => h("button", {
        type: "button",
        "data-group-toggle": id,
        "aria-pressed": String(isTrackGroupVisible(id)),
        title: `Show or hide ${label} tracks`,
        onclick: (event) => {
          const next = !isTrackGroupVisible(id);
          trackGroups[id] = next;
          event.currentTarget.setAttribute("aria-pressed", String(next));
          applyTrackVisibility();
        },
      }, label)));
    const legend = h("div", {class: "legend", title: "Drag ruler to scrub · double-click any clip or lane header to jump"},
      result.speakers.map((speaker) => h("span", {}, h("i", {style: {background: toneColor(speaker.tone)}}), speaker.name)),
      !isMixScreen && result.sounds.length ? [h("span", {}, h("i", {style: {background: "var(--bed-line)"}}), "Looped bed"),
                              h("span", {}, h("i", {style: {background: "var(--cue-line)"}}), "One-shot effect")] : null,
      stereoStage,
      h("span", {class: "spacer"}),
      trackToggles,
      full.syncControls,
      full.zoomControls);
    const jumpShotToTimeline = (index) => {
      if (focusTimelineShot) focusTimelineShot(index);
      else focusTimelineClip(`.shot-clip[data-shot="${index}"]`);
    };
    const visualRows = state.screen === "illustrate" ? (state.project.video?.plan?.rows || []) : [];
    const visualOpen = isTimelineOpen("illustrate");
    const compactVisualShots = state.screen === "illustrate" && visualOpen
      ? shotLanes(place, {onDoubleClick: jumpShotToTimeline, doubleClickHint: "open on Timeline"})
      : [];
    let compactScrub;
    if (state.screen === "illustrate" && !visualOpen && visualRows.length > 0) {
      const MODE_LABELS = {image: "Image + VFX", motion: "HyperFrame", hybrid: "Hybrid"};
      const enhancedMap = new Map(
        (state.project.video?.effect_enhancement?.shots || [])
          .filter((s) => Array.isArray(s.effects) && s.effects.length > 0)
          .map((s) => [s.index, s.effects.length]),
      );
      const hasImage = visualRows.some((r) => (r.mode || "image") === "image");
      const hasMotion = visualRows.some((r) => r.mode === "motion");
      const hasHybrid = visualRows.some((r) => r.mode === "hybrid");
      const hasVideo = visualRows.some((r) => Boolean(r.video?.enabled));
      const miniLegend = h("div", {class: "mini-shot-legend", "aria-hidden": "true"},
        hasImage ? h("span", {class: "mini-legend-item"}, h("i", {class: "mini-dot is-image"}), "Image") : null,
        hasMotion ? h("span", {class: "mini-legend-item"}, h("i", {class: "mini-dot is-motion"}), "HF") : null,
        hasHybrid ? h("span", {class: "mini-legend-item"}, h("i", {class: "mini-dot is-hybrid"}), "Hybrid") : null,
        hasVideo ? h("span", {class: "mini-legend-item"}, h("i", {class: "mini-dot is-video"}), "Video") : null);
      const miniLane = h("div", {class: "lane mini-shot-lane"}, visualRows.map((row) => {
        const mode = row.mode || "image";
        const videoReady = Boolean(row.video?.enabled && row.video?.state === "ready" && row.video_url);
        const hasVfx = Boolean((row.effects?.length || 0) > 0 || (enhancedMap.get(row.index) || 0) > 0);
        return h("button", {
          type: "button",
          class: `mini-shot-clip shot-${row.status || "drawn"} shot-mode-${mode}${hasVfx ? " has-vfx" : ""}`,
          "data-shot": row.index,
          "aria-pressed": String(row.index === state.shotPick),
          "aria-label": `Shot ${row.index + 1}, ${clock(row.start)}–${clock(row.end)}: ${row.beat || ""}`,
          title: `Shot ${row.index + 1} · ${MODE_LABELS[mode] || "Image + VFX"} · ${row.beat || ""} · ${clock(row.start)}–${clock(row.end)} · double-click to open on Stage`,
          style: place(row.start, row.end),
          onclick: (event) => {
            event?.stopPropagation?.();
            (pickShot || openShot)(row.index);
          },
          ondblclick: (event) => {
            event?.stopPropagation?.();
            event?.preventDefault?.();
            window.getSelection?.()?.removeAllRanges();
            jumpShotToTimeline(row.index);
          },
        },
          h("span", {class: "mini-shot-num", "aria-hidden": "true"}, String(row.index + 1)),
          row.video?.enabled ? h("i", {
            class: `mini-shot-vdot ${videoReady ? "is-ready" : "is-planned"}`,
            "aria-hidden": "true",
          }) : null);
      }));
      const compactLanesBox = h("div", {
        class: "lanes compact-lanes compact-visual-mini-lanes",
        id: "compact-lanes",
        title: "Click a shot to inspect, drag to scrub, or double-click to open on Stage",
      },
        miniLane,
        h("span", {class: "compact-playhead", id: "compact-playhead", hidden: true, "aria-hidden": "true"}));
      bindScrub(compactLanesBox, {clips: ".mini-shot-clip"});
      const compact = buildViewport("visual", compactLanesBox, {name: "shots timeline"});
      compactScrub = buildCompactScrub(
        compact,
        "Shots timeline",
        ` · ${visualRows.length} shot${visualRows.length === 1 ? "" : "s"}`,
        {wrapClass: "is-visual-compact is-visual-mini", extraHead: miniLegend},
      );
    } else if (compactVisualShots.length) {
      const {el: compactRuler, render: renderCompactRuler} = buildRuler("visual", {minTicks: 4, stepSeconds: 15});
      const compactLanesBox = h("div", {
        class: "lanes compact-lanes compact-visual-lanes",
        id: "compact-lanes",
        title: "Click a shot to inspect, drag to scrub, or double-click to open on Timeline",
      },
      h("span", {class: "lane-gap", "aria-hidden": "true"}),
      ...compactVisualShots.map(({lane}) => lane),
      h("span", {class: "compact-playhead", id: "compact-playhead", hidden: true, "aria-hidden": "true"}));
      bindScrub(compactRuler);
      bindScrub(compactLanesBox, {clips: ".clip, .shot-clip, .video-slot-clip", behavior: "smooth"});
      const compactNames = h("div", {class: "lane-names"},
        h("span", {class: "lane-group lane-group-shots"}, "Shots"),
        ...compactVisualShots.map(({name}) => name));
      const compactGrid = h("div", {
        class: "timeline compact-visual-grid",
      }, h("span"), compactRuler, compactNames, compactLanesBox);
      const compact = buildViewport("visual", compactGrid, {renderRuler: renderCompactRuler});
      const shotCount = state.project.video?.plan?.rows?.length || 0;
      compactScrub = buildCompactScrub(
        compact,
        "Visuals timeline",
        ` · ${shotCount} shot${shotCount === 1 ? "" : "s"}`,
        {wrapClass: "is-visual-compact"},
      );
    } else {
      const compactVoices = rows(result.lines);
      const compactLanes = [
        h("div", {class: "lane", style: {"--rows": compactVoices.count}}, result.lines.map((line, index) => h("button", {
          type: "button", class: "clip", "data-line": index,
          title: `${line.speaker}: ${line.text} · click to seek, double-click to view on timeline`,
          "aria-label": `Play from ${line.speaker}: ${line.text}`,
          style: {...place(line.start, line.end), "--row": compactVoices.placed[index], background: toneColor(speakerTone(line.speaker))},
          onclick: (event) => { event.stopPropagation(); pickedSound = null; pick(index, {seek: true}); },
          ondblclick: (event) => {
            clearDblClick(event);
            if (document.fullscreenElement === box) return;
            pickedSound = null;
            pick(index, {seek: true});
            focusTimelineClip(`.clip[data-line="${index}"]`);
          },
        }))),
      ];
      const compactLanesBox = h("div", {
        class: "lanes compact-lanes",
        id: "compact-lanes",
        title: "Click or drag to scrub mix",
      },
        compactLanes,
        h("span", {class: "compact-playhead", id: "compact-playhead", hidden: true, "aria-hidden": "true"}));
      bindScrub(compactLanesBox, {clips: ".clip", dragFromClip: true});
      const compact = buildViewport("speech", compactLanesBox);
      compactScrub = buildCompactScrub(
        compact,
        "Exact timeline",
        ` · ${result.lines.length} line${result.lines.length === 1 ? "" : "s"}`,
        {beforeSync: stereoStage ? stereoStage.cloneNode(true) : null},
      );
    }
    let stageResizer = null;
    if (showingVideo && state.screen === "timeline") {
      const clampSize = (mode, value) => {
        if (mode === "stack") {
          const maxH = Math.max(360, Math.round((globalThis.innerHeight || 900) * 0.72));
          return Math.max(180, Math.min(maxH, Math.round(value)));
        }
        const deckWidth = playerDeck?.getBoundingClientRect?.().width || globalThis.innerWidth || 1280;
        const maxW = Math.max(320, Math.round(deckWidth * 0.72));
        return Math.max(160, Math.min(maxW, Math.round(value)));
      };
      const resetCurrentSize = () => {
        if (stageLayout === "stack") {
          stageStackHeight = null;
          writePref(STAGE_STACK_SIZE_KEY, "");
        } else if (stageLayout === "split") {
          stageSplitWidth = null;
          writePref(STAGE_SPLIT_SIZE_KEY, "");
        }
        applyStageSizes();
        if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
        else sync();
      };
      let resizeState = null;
      stageResizer = h("div", {
        class: "stage-resizer",
        id: "stage-resizer",
        role: "separator",
        tabindex: "0",
        "aria-label": "Resize preview and timeline",
        "aria-orientation": stageLayout === "stack" ? "horizontal" : "vertical",
        title: "Drag to resize preview and timeline · Double-click to reset",
        hidden: stageLayout === "theater",
        ondblclick: (event) => {
          event.preventDefault();
          resetCurrentSize();
        },
        onkeydown: (event) => {
          if (stageLayout === "theater") return;
          if (event.key === "Home" || event.key === "0") {
            event.preventDefault();
            resetCurrentSize();
            return;
          }
          const delta = stageLayout === "stack"
            ? (event.key === "ArrowDown" ? 24 : event.key === "ArrowUp" ? -24 : 0)
            : (event.key === "ArrowRight" ? 24 : event.key === "ArrowLeft" ? -24 : 0);
          if (!delta) return;
          event.preventDefault();
          if (stageLayout === "stack") {
            const current = stageStackHeight ?? $("video-stage")?.getBoundingClientRect?.().height ?? 320;
            stageStackHeight = clampSize("stack", current + delta);
            writePref(STAGE_STACK_SIZE_KEY, stageStackHeight);
          } else {
            const current = stageSplitWidth ?? stage?.getBoundingClientRect?.().width ?? 380;
            stageSplitWidth = clampSize("split", current + delta);
            writePref(STAGE_SPLIT_SIZE_KEY, stageSplitWidth);
          }
          applyStageSizes();
          if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
          else sync();
        },
      });
      stageResizer.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || stageLayout === "theater") return;
        const mode = stageLayout === "stack" ? "stack" : "split";
        const startSize = mode === "stack"
          ? (stageStackHeight ?? $("video-stage")?.getBoundingClientRect?.().height ?? 320)
          : (stageSplitWidth ?? stage?.getBoundingClientRect?.().width ?? 380);
        resizeState = {mode, pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, startSize};
        stageResizer.setPointerCapture?.(event.pointerId);
        box.classList.add("is-resizing");
        event.preventDefault();
      });
      stageResizer.addEventListener("pointermove", (event) => {
        if (!resizeState) return;
        const delta = resizeState.mode === "stack"
          ? event.clientY - resizeState.startY
          : event.clientX - resizeState.startX;
        const next = clampSize(resizeState.mode, resizeState.startSize + delta);
        if (resizeState.mode === "stack") stageStackHeight = next;
        else stageSplitWidth = next;
        applyStageSizes();
        if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
      });
      const endResize = () => {
        if (!resizeState) return;
        stageResizer.releasePointerCapture?.(resizeState.pointerId);
        box.classList.remove("is-resizing");
        if (resizeState.mode === "stack" && stageStackHeight) writePref(STAGE_STACK_SIZE_KEY, stageStackHeight);
        if (resizeState.mode === "split" && stageSplitWidth) writePref(STAGE_SPLIT_SIZE_KEY, stageSplitWidth);
        resizeState = null;
        if (typeof requestAnimationFrame === "function") requestAnimationFrame(sync);
      };
      stageResizer.addEventListener("pointerup", endResize);
      stageResizer.addEventListener("pointercancel", endResize);
    }
    const timelineWrap = h("div", {class: "player-timeline-wrap"},
      full.el,
      full.minimap,
      legend);
    const deck = h("div", {class: "player-deck"},
      stage,
      stageResizer,
      compactScrub,
      timelineWrap);
    playerHead = head;
    playerDeck = deck;
    compactScrubEl = compactScrub;
    rateButtonEl = rateButton;
    timelineWrapEl = timelineWrap;
    stageLayoutGroupEl = stageLayoutToggle;
    stageResizerEl = stageResizer;
    box.replaceChildren(head, deck);
    applyTrackVisibility();
    syncStageView(true);
    applyStageLayout();
    applyTimelineSpotlight(timelineSpotlight);
    if (getPlayer()) getPlayer().playbackRate = playbackRate;
  }

  function wordNodes(line, lineIndex = null) {
    if (!line.words) return [line.text];
    return [line.words.lead, ...line.words.items.map((word) =>
      h("span", {
        class: "word", "data-start": word.start, "data-end": word.end,
        title: `Jump to ${clock(word.start)}`,
        onclick: (event) => {
          event.stopPropagation();
          pickedSound = null;
          if (lineIndex !== null) pick(lineIndex, {seek: false});
          seek(Number(word.start));
        },
      }, word.text))];
  }

  const selectedTakeKeys = new Set();
  let selectedLinesProject = null;

  function syncSelectedTakes(result) {
    if (selectedLinesProject !== state.project?.name) {
      selectedTakeKeys.clear();
      selectedLinesProject = state.project?.name || null;
    }
    const validKeys = new Set(
      (result ? lineTakes(result) : []).map((take) => take?.key).filter(Boolean)
    );
    for (const key of [...selectedTakeKeys]) {
      if (!validKeys.has(key)) selectedTakeKeys.delete(key);
    }
    return validKeys;
  }

  function renderLinesBatchBar() {
    const bar = $("lines-batch-actions");
    if (!bar) return;
    const result = state.project?.result;
    if (!result || !result.lines?.length) {
      bar.replaceChildren();
      bar.hidden = true;
      return;
    }
    syncSelectedTakes(result);
    const takes = lineTakes(result);
    const flaggedKeys = [...new Set(takes.filter((t) => t?.status === "flagged" && t.key).map((t) => t.key))];
    const visibleKeys = [...new Set(
      result.lines
        .map((_line, index) => takes[index])
        .filter((t) => t?.key && (state.filter === "all" || t.status === state.filter))
        .map((t) => t.key)
    )];
    const allVisibleSelected = visibleKeys.length > 0 && visibleKeys.every((k) => selectedTakeKeys.has(k));
    const selCount = selectedTakeKeys.size;
    const canRegen = Boolean(state.boot.gpu && !isRunning() && selCount > 0);
    bar.hidden = visibleKeys.length === 0 && flaggedKeys.length === 0 && selCount === 0;
    bar.replaceChildren(...[
      flaggedKeys.length > 0 ? h("button", {
        type: "button",
        class: "btn btn-small btn-flag-select",
        title: "Select all flagged takes for batch regeneration",
        onclick: () => {
          selectedTakeKeys.clear();
          for (const key of flaggedKeys) selectedTakeKeys.add(key);
          renderLines();
        },
      }, `Select flagged (${flaggedKeys.length})`) : null,
      visibleKeys.length > 0 ? h("button", {
        type: "button",
        class: "btn btn-small",
        onclick: () => {
          if (allVisibleSelected) {
            for (const key of visibleKeys) selectedTakeKeys.delete(key);
          } else {
            for (const key of visibleKeys) selectedTakeKeys.add(key);
          }
          renderLines();
        },
      }, allVisibleSelected ? "Unselect visible" : `Select visible (${visibleKeys.length})`) : null,
      selCount > 0 ? h("button", {
        type: "button",
        class: "btn btn-small",
        onclick: () => { selectedTakeKeys.clear(); renderLines(); },
      }, "Clear") : null,
      h("span", {class: "spacer"}),
      h("button", {
        type: "button",
        id: "regenerate-selected-lines",
        class: `btn btn-small${selCount > 0 ? " btn-primary" : ""}`,
        "data-gpu": true,
        disabled: !canRegen,
        title: !state.boot.gpu
          ? "Open Soundstage in Studio to regenerate lines on the GPU."
          : selCount > 0
            ? `Regenerate ${selCount} selected take${selCount === 1 ? "" : "s"} in parallel, then remix`
            : "Select one or more lines (or click Select flagged) to batch regenerate",
        onclick: () => {
          const keys = [...selectedTakeKeys];
          if (keys.length) {
            selectedTakeKeys.clear();
            renderLines();
            speak("regenerate", null, keys);
          }
        },
      }, selCount > 0 ? `Regenerate selected (${selCount})` : "Regenerate selected"),
    ].filter(Boolean));
  }

  function renderFilters() {
    const result = state.project.result;
    const takes = result ? lineTakes(result) : [];
    const count = (status) => takes.filter((take) => take?.status === status).length;
    $("filters").replaceChildren(...FILTERS.map(([id, label]) => {
      const total = id === "all" ? takes.length : count(id);
      return h("button", {type: "button", "aria-pressed": String(state.filter === id), disabled: id !== "all" && !total,
                          onclick: () => { state.filter = id; renderFilters(); renderLines(); sync(); }},
               `${label} ${total}`);
    }));
    const badges = $("mix-mode-badges");
    if (badges) {
      const flagged = count("flagged");
      const engId = state.project?.settings?.tts_engine || "drama3";
      const eng = state.boot?.tts_engines?.find((item) => item.id === engId);
      badges.replaceChildren(...[
        h("span", {class: "overview-badge", "data-state": takes.length ? "ready" : "idle"},
          result ? `${result.lines.length} lines · ${clock(result.duration)}` : "Not spoken yet"),
        flagged > 0 ? h("span", {class: "overview-badge is-flagged"}, `${flagged} flagged`) : null,
        eng ? h("button", {
          type: "button",
          class: "overview-badge model-link-badge",
          title: `Speech engine: ${eng.label} — click to open Speech settings`,
          onclick: () => openSpeechSettings?.(),
        }, `${eng.label} ↗`) : null,
      ].filter(Boolean));
    }
    renderLinesBatchBar();
  }

  function renderLines() {
    const list = $("lines");
    const result = state.project.result;
    if (!result || !result.lines.length) {
      renderLinesBatchBar();
      list.replaceChildren(h("li", {class: "lines-empty"}, result
        ? "This mix was made before line timings were recorded. Remix it to get its lines."
        : "Lines appear here once the project is spoken."));
      return;
    }
    syncSelectedTakes(result);
    const takes = lineTakes(result);
    list.replaceChildren(...result.lines.map((line, index) => {
      const take = takes[index];
      if (state.filter !== "all" && take?.status !== state.filter) return null;
      const timing = line.start != null && line.end != null ? `${clock(line.start)}–${clock(line.end)}` : "";
      const checked = Boolean(take?.key && selectedTakeKeys.has(take.key));
      return h("li", {class: `line-item${checked ? " is-checked" : ""}`},
        take?.key ? h("input", {
          type: "checkbox",
          class: "line-check",
          checked,
          "aria-label": `Select line ${index + 1} for batch regeneration`,
          title: `Select line ${index + 1} for batch regeneration`,
          onclick: (event) => event.stopPropagation(),
          onchange: (event) => {
            if (event.target.checked) selectedTakeKeys.add(take.key);
            else selectedTakeKeys.delete(take.key);
            renderLines();
          },
        }) : h("span", {class: "line-check-spacer", "aria-hidden": "true"}),
        h("button", {type: "button", class: "line", "data-line": index, "aria-pressed": String(index === state.picked),
                     title: "Double-click to view on timeline",
                     onclick: () => { pickedSound = null; pick(index, {seek: true, scroll: false}); },
                     ondblclick: (event) => {
                       clearDblClick(event);
                       pickedSound = null;
                       pick(index, {seek: true});
                       focusTimelineClip(`.clip[data-line="${index}"]`);
                     }},
          h("span", {class: "line-number num"}, index + 1),
          h("span", {class: "line-speaker", style: {color: toneColor(speakerTone(line.speaker))}}, line.speaker),
          h("span", {class: "line-time num"}, timing),
          h("span", {class: "line-text"}, wordNodes(line, index)),
          take ? h("span", {class: `status status-${take.status}`}, STATUS_LABELS[take.status]) : h("span")),
        h("span", {class: "line-quick-actions"},
          h("button", {
            type: "button",
            class: "btn btn-small line-finetune-btn",
            title: `Open Line ${index + 1} in Finetune workbench`,
            onclick: (event) => {
              event.stopPropagation();
              pickedSound = null;
              pick(index, {seek: true});
              setMixLayout("finetune");
            },
          }, "Finetune →")));
    }).filter(Boolean));
    renderLinesBatchBar();
  }

  function renderInspector() {
    const box = $("inspector");
    const result = state.project.result;
    if (!result || !result.lines.length) {
      box.replaceChildren(h("h2", {}, "Picked line"),
        h("p", {class: "muted small"}, "Pick a line to hear its take before staging and effects, or to make a new take."));
      return;
    }
    if (pickedSound) {
      const sound = pickedSound;
      const idx = (result.sounds || []).indexOf(sound);
      box.replaceChildren(...[
        h("div", {class: "inspector-head"},
          h("span", {}, sound.loop ? "Looped bed" : "One-shot effect"),
          h("span", {"aria-hidden": "true"}, "·"),
          h("strong", {}, sound.name),
          h("span", {class: "spacer"}),
          h("button", {type: "button", class: "btn btn-small", onclick: () => { pickedSound = null; renderInspector(); }}, "Back to line")),
        sound.description ? h("p", {class: "inspector-text"}, sound.description) : null,
        h("p", {class: "muted small num"}, `${clock(sound.start)} – ${clock(sound.end)} (${Math.max(0, (sound.end - sound.start)).toFixed(1)} s)`),
        h("div", {class: "inspector-actions"},
          h("button", {type: "button", class: "btn btn-primary", onclick: () => seek(sound.start, true)}, "Play in mix"),
          h("button", {type: "button", class: "btn", onclick: () => openCastSound(sound.name)}, "Edit in Cast & sounds"),
          idx >= 0 ? h("button", {type: "button", class: "btn", onclick: () => jumpToScript("sound", idx)}, "View in Script") : null,
          idx >= 0 ? h("button", {type: "button", class: "btn", onclick: () => focusTimelineClip(`.clip[data-sound="${idx}"]`)}, "Show on Timeline") : null),
      ].filter(Boolean));
      return;
    }
    const line = result.lines[state.picked];
    const take = lineTakes(result)[state.picked];
    const step = (by) => () => pick(Math.max(0, Math.min(result.lines.length - 1, state.picked + by)), {seek: true});
    const playTake = h("button", {type: "button", class: "btn btn-icon", id: "take-play", "aria-label": "Play this take",
                                  disabled: !take, onclick: () => toggleTake(take)}, svg(ICONS.play, 14, true));
    const scriptNum = findScriptLine("line", state.picked);
    const castSpeaker = (state.project.speakers || []).find((s) => s.name.trim().toLowerCase() === line.speaker.trim().toLowerCase());
    const coveringShot = coveringShotForTime((line.start + line.end) / 2);
    const activeSounds = [];
    const seenSoundNames = new Set();
    for (const s of (result.sounds || [])) {
      if (s.start < line.end && s.end > line.start && !seenSoundNames.has(s.name)) {
        seenSoundNames.add(s.name);
        activeSounds.push(s);
      }
    }
    const isRefPlaying = castRefPreview.isPlaying(castSpeaker?.clip);
    const toggleCastRef = () => castRefPreview.toggle(castSpeaker?.clip, renderInspector);
    const audioChain = h("div", {class: "audio-chain", "aria-label": "Linked audio chain"},
      h("button", {type: "button", class: "chain-link", title: "Open this line in Script", onclick: () => jumpToScript("line", state.picked)},
        scriptNum ? `1 Script L${scriptNum}` : "1 Script"),
      h("span", {class: "chain-sep", "aria-hidden": "true"}, "→"),
      h("button", {type: "button", class: "chain-link", title: `Open ${line.speaker} in Cast & sounds`, onclick: () => openCastSpeaker(line.speaker)},
        h("i", {style: {background: toneColor(speakerTone(line.speaker))}}), `2 ${line.speaker}`),
      h("span", {class: "chain-sep", "aria-hidden": "true"}, "→"),
      h("span", {class: "chain-link is-current"}, take ? `3 Take · ${STATUS_LABELS[take.status] || take.status}` : "3 Speech"),
      h("span", {class: "chain-sep", "aria-hidden": "true"}, "→"),
      coveringShot ? h("button", {type: "button", class: "chain-link", title: `Open Shot #${coveringShot.index + 1} in Visual shots`, onclick: () => openShot(coveringShot.index)}, `4 Shot #${coveringShot.index + 1}`) : null,
      coveringShot ? h("span", {class: "chain-sep", "aria-hidden": "true"}, "→") : null,
      h("button", {type: "button", class: "chain-link", title: "Jump to this line on Stage", onclick: () => focusTimelineClip(`.clip[data-line="${state.picked}"]`)}, "5 Stage"));
    const castRefBox = castSpeaker ? h("div", {class: "inspector-cast-ref"},
      h("div", {class: "inspector-cast-ref-info"},
        h("span", {class: "label"}, "Cast reference voice"),
        h("span", {class: `slot-chip ${castSpeaker.ready ? "ready" : "missing"}`}, castSpeaker.ready ? "Voice ready" : "No voice")),
      h("div", {class: "inspector-cast-ref-actions"},
        castSpeaker.clip && previewAudio ? h("button", {
          type: "button", class: `btn btn-small${isRefPlaying ? " btn-primary" : ""}`,
          onclick: toggleCastRef,
        }, isRefPlaying ? "Pause Cast ref" : "Audition Cast voice") : null,
        h("button", {type: "button", class: "btn btn-small", onclick: () => openCastSpeaker(line.speaker)}, "Edit in Cast"))) : null;
    const activeSoundsBox = activeSounds.length ? h("div", {class: "inspector-sounds"},
      h("span", {class: "label"}, "Sounds under this line"),
      h("div", {class: "inspector-sound-chips"}, activeSounds.map((s) => h("button", {
        type: "button",
        class: `sound-wire-chip ${s.loop ? "is-bed" : "is-cue"}`,
        title: `Open ${s.name} in Cast & sounds`,
        onclick: () => openCastSound(s.name),
      }, s.name, h("span", {class: "muted"}, s.loop ? "loop" : "cue"))))) : null;
    box.replaceChildren(...[
      h("div", {class: "inspector-head"},
        h("span", {}, `Line ${state.picked + 1}`), h("span", {"aria-hidden": "true"}, "·"),
        h("strong", {style: {color: toneColor(speakerTone(line.speaker))}}, line.speaker),
        line.start != null && line.end != null
          ? h("span", {class: "num muted small"}, `${clock(line.start)}–${clock(line.end)}`)
          : null,
        h("span", {class: "spacer"}),
        h("button", {type: "button", class: "btn btn-icon", "aria-label": "Previous line", onclick: step(-1),
                     disabled: state.picked === 0}, svg(ICONS.prev)),
        h("button", {type: "button", class: "btn btn-icon", "aria-label": "Next line", onclick: step(1),
                     disabled: state.picked >= result.lines.length - 1}, svg(ICONS.next))),
      audioChain,
      h("p", {class: "inspector-text"}, wordNodes(line, state.picked)),
      take ? h("div", {class: "take"},
        playTake,
        h("div", {class: "take-bar"}, h("span", {id: "take-progress"})),
        h("span", {class: "muted small num"}, take.seconds ? `${take.seconds} s` : ""),
        h("span", {class: `status status-${take.status}`}, STATUS_LABELS[take.status]))
        : h("p", {class: "muted small"}, "This line has no saved take."),
      takePicker(h, take?.auditions, {
        busy: isRunning(),
        url: (id) => API + named(`/take?key=${encodeURIComponent(id)}&v=${encodeURIComponent(id)}`),
        pick: (id) => speak("remix", take.key, null, id),
      }),
      castRefBox,
      activeSoundsBox,
      take && take.text !== line.text ? h("p", {class: "muted small"}, `Spoken in one take with: “${take.text}”`) : null,
      take?.warnings.length ? h("ul", {class: "warnings"}, take.warnings.map((warning) => h("li", {}, warning))) : null,
      h("div", {class: "inspector-actions"},
        h("button", {type: "button", class: "btn btn-primary", id: "regenerate", "data-gpu": true, disabled: !take || !state.boot.gpu || isRunning(),
                     onclick: () => speak("regenerate", take.key)}, "Regenerate line"),
        h("button", {type: "button", class: "btn", onclick: () => seek(line.start, true)}, "Play in mix"),
        h("button", {type: "button", class: "btn", onclick: () => jumpToScript("line", state.picked)}, "View in Script")),
      h("p", {class: "muted small"}, "Regenerate creates a new batch for this line. Choosing a saved take remixes without generating speech.")].filter(Boolean));
  }

  function renderSettings() {
    const settings = state.project.settings;
    const activeEngine = settings.tts_engine || "drama3";
    const isZonos3 = activeEngine === "zonos3_small";
    const isS2Pro = activeEngine === "s2_pro";
    const engineControls = $("speech-engine-controls");
    if (engineControls && state.boot.tts_engines) {
      const switchEngine = (engineId) => {
        if (engineId === activeEngine) return;
        const patch = {tts_engine: engineId};
        const currentTuple = [Number(settings.temperature), Number(settings.top_p), Number(settings.top_k)];
        const same = (a, b) => a && b && Math.abs(a[0] - b[0]) < 0.001 && Math.abs(a[1] - b[1]) < 0.001 && a[2] === b[2];
        const dramaDefault = state.boot.presets?.Expressive || [2.0, 1.0, 30];
        const s2proDefault = state.boot.s2pro_presets?.Natural || [0.8, 0.8, 30];
        const zonos3Default = state.boot.zonos3_presets?.Natural || [0.75, 0.69, 80];
        const wasKnownDefault = same(currentTuple, dramaDefault) || same(currentTuple, s2proDefault) || same(currentTuple, zonos3Default);
        if (wasKnownDefault) {
          const nextDefault = engineId === "zonos3_small"
            ? zonos3Default
            : (engineId === "s2_pro" ? s2proDefault : dramaDefault);
          patch.temperature = nextDefault[0];
          patch.top_p = nextDefault[1];
          patch.top_k = nextDefault[2];
        }
        saveSettings(patch);
      };
      engineControls.replaceChildren(
        h("div", {class: "field"},
          h("span", {class: "label"}, "Speech engine"),
          h("div", {class: "seg", role: "group", "aria-label": "Speech engine"},
            ...state.boot.tts_engines.map((eng) => h("button", {
              type: "button",
              "aria-pressed": String(activeEngine === eng.id),
              onclick: () => switchEngine(eng.id),
            }, eng.label))),
          h("span", {class: "muted small"}, isZonos3
            ? "ZONOS3-Small (Apache 2.0 · 44.1 kHz): uses its backend's official default sampling automatically; [cues], <scoped> tags & <#pauses#> are auto-handled."
            : (isS2Pro
              ? "Fish Audio S2 Pro (4.5B · lightweight): compatible with Drama 3 [cues] and {phonemes} directly without script translation."
              : "Drama 3: native multi-speaker bracket cues and phoneme overrides."))),
      );
    }
    const presetsEl = $("presets");
    if (isZonos3) {
      presetsEl.hidden = true;
      presetsEl.replaceChildren();
    } else {
      presetsEl.hidden = false;
      const presetTable = (isS2Pro && state.boot.s2pro_presets) ? state.boot.s2pro_presets : state.boot.presets;
      const names = Object.keys(presetTable);
      const buttons = names.map((name) => h("button", {
        type: "button", "aria-pressed": String(settings.preset === name),
        onclick: () => saveSettings({temperature: presetTable[name][0], top_p: presetTable[name][1],
                                     top_k: presetTable[name][2]}),
      }, name));
      if (!settings.preset) buttons.push(h("button", {type: "button", "aria-pressed": "true", disabled: true}, "Custom"));
      presetsEl.replaceChildren(...buttons);
    }
    $("word-timing").checked = settings.word_timing;
    $("auto-illustrate").checked = settings.auto_illustrate;
    const autoVfx = $("auto-vfx-layers");
    if (autoVfx) autoVfx.checked = Boolean(settings.auto_vfx_layers);
    $("auto-save").checked = settings.auto_save_speakers;
    const speechTakesEl = $("speech_takes");
    if (speechTakesEl) {
      const current = Number(settings.speech_takes || 1);
      if (typeof document === "undefined" || document.activeElement !== speechTakesEl) {
        speechTakesEl.replaceChildren(...[1, 2, 3].map((n) =>
          h("option", {value: String(n), selected: n === current}, String(n))));
        speechTakesEl.value = String(current);
      }
      speechTakesEl.onchange = (event) => saveSettings({speech_takes: Number(event.target.value)});
    }
    // Leave the sliders alone while one is being dragged or typed in.
    if ($("speech-settings").contains(document.activeElement)) return;
    const sliders = [
      ...(isZonos3 && state.boot.ranges.zonos3_reference_cfg
        ? [
            ["zonos3_reference_cfg", "Reference CFG", "Classifier-free guidance toward the reference voice (1.0 = off, 1–5)."],
            ["zonos3_tag_cfg", "Tag CFG", "Classifier-free guidance toward inline [cues] and expressive tags (1.0 = off, 1–5)."],
          ]
        : []),
      ["temperature", "Temperature", isZonos3 ? "0.75 is recommended for ZONOS3-Small." : (isS2Pro ? "0.8 is recommended for S2 Pro." : "")],
      ["top_p", "Top-p", isZonos3 ? "0.69 is recommended for ZONOS3-Small." : (isS2Pro ? "0.8 is recommended for S2 Pro." : "")],
      ["top_k", "Top-k", isZonos3 ? "80 is recommended for ZONOS3-Small." : (isS2Pro ? "1–30 for S2 Pro (30 recommended; 0 = uncapped)." : "0 keeps all candidates. Small caps can make speech stall at pauses.")],
      ["parallel", "Parallel requests", "Lines go out in parallel with their speaker's clip."],
      ["retries", "Retries per chunk", "Extra attempts for failed audio checks, separate from takes per line."],
      ["max_frames", "Maximum audio frames per take", "21.5 frames a second; 8192 is about 6.3 minutes. Only limits a take that runs on."],
    ];
    $("speech-settings").replaceChildren(
      ...sliders.map(([key, label, hint]) => {
      const [min, max, step] = state.boot.ranges[key];
      // The server keeps values inside their range; show what it kept.
      const commit = async (value) => {
        if (value === "") return;
        await saveSettings({[key]: Number(value)});
        number.value = range.value = state.project.settings[key];
      };
      const number = h("input", {type: "number", min, max, step, value: settings[key], "aria-label": label,
                                 onchange: (event) => commit(event.target.value)});
      const range = h("input", {type: "range", min, max, step, value: settings[key], "aria-label": label,
                                oninput: (event) => { number.value = event.target.value; },
                                onchange: (event) => commit(event.target.value)});
      return h("div", {class: "slider-row"}, h("span", {class: "label"}, label), range, number,
               hint ? h("span", {class: "hint"}, hint) : null);
    }), h("p", {class: "muted small"}, isZonos3
      ? "ZONOS3-Small runs on native zonos3-serve (CuTe DSL), SGLang-Omni, or Remote / Zyphra Cloud (configure in System -> Speech Serving)."
      : "Drama 3 runs on SGLang-Omni (Linux, CUDA) or ComfyUI; the checkpoint downloads on first use."));
  }

  // -- Illustrated video -----------------------------------------------------
  return {setSubtitles, sizeLimit, setSubtitleSize, subtitleControls, mountStageVideo, renderPlayer, showTimeline, resetStageViews, setStageLayout, focusTimelineClip, highlightTimeline, setTimelineSelection, renderTimelineSelectionBar, syncTimelineScroll, setTimelineAutoScroll, getTimelineAutoScroll: () => timelineAutoScroll, getTimelineZoomState: () => ({...zoomLevels}), wordNodes, renderFilters, renderLines, renderInspector, renderSettings};
}
