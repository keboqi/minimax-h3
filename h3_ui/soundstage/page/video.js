import {effectsEnabled, effectTrack, lastAtOrBefore, preloadShotAssets, prepareStageEffects, warmUpcomingShot} from "./effects.js";
import {openEffectsPicker} from "./effects_picker.js";
import {exportStats} from "./export_settings.js";
import {createEffectsPass, layerRegionIds, maskCssUrl} from "./effects_pass.js";
import {clearDblClick, prefersReducedMotion, readPref, writePref} from "./layout.js";
import {createMotionStudio} from "./motion_studio.js";
import {findStillShot, paintStage, showStageStills, shotStartTime, stageFrame, stageTimeline} from "./stage.js";
import {
  CURSOR_LIGHT_TYPES,
  DEFAULT_CURSOR_LIGHT_STRENGTH,
  DEFAULT_CURSOR_LIGHT_TYPE,
  createStageInteractor,
  formatDepthLabel,
} from "./stage_interact.js";

const EMPTY = Object.freeze([]);
const startOf = (shot) => shot.start;

// The Illustrate step: the shot plan and its characters and places, drawn into stills that slide
// along the mix in the shared player. Save to Media renders them as a video from the player.
export function createVideo({state, $, h, API = "/soundstage/api", api = null, named = (p) => p, mixAudio, mixVideo, playback, clock, saveVideo, seek, renderPlayer, sync, saveVideoToMedia, planShots, drawImages, drawPreviews, generateDepth, generateNormal, interruptVideo, copyPlannerPrompt, applyPlannerReply, effectCall, copyEffectsPrompt, writerService, editShot, editSubject, openCharacterAvatar = null, avatarMeta = null, avatarThumb = null, show, toneColor, speakerTone, getPlayer, setPlayer, toast = () => {}, openShot = () => {}, openLine = () => {}, openCastSpeaker = () => {}, jumpToScript = () => {}, focusTimelineShot = () => {}, mountStageVideo = () => false, onPickShot = () => {}, getIllustrateLayout = () => "split", setIllustrateLayout = () => {}, syncTimelineScroll = () => {}, getTimelineAutoScroll = () => true}) {
  const SHOT_VIEW_KEY = "h3-soundstage-shot-view";
  let shotViewMode = readPref(SHOT_VIEW_KEY, "grid") === "list" ? "list" : "grid";
  let shotInspectorTab = "prompt";
  let lastScrolledShot = -1;
  let singleShotPlayback = null;
  let studioHfPreview = null;

  function stopStudioHfPreview() {
    if (!studioHfPreview) return;
    if (studioHfPreview.rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(studioHfPreview.rafId);
    }
    studioHfPreview.rafId = 0;
    studioHfPreview.playing = false;
    try {
      studioHfPreview.iframe?.contentWindow?.postMessage({type: "hf:pause"}, "*");
    } catch { /* ignore */ }
    if (studioHfPreview.playBtn) studioHfPreview.playBtn.textContent = "Play";
  }

  function seekStudioHfPreview(preview, t, isPlaying = false) {
    if (!preview) return;
    const dur = preview.duration;
    preview.time = Math.max(0, Math.min(dur, Number(t) || 0));
    try {
      const win = preview.iframe?.contentWindow;
      if (win) {
        const tl = win.__timelines && Object.values(win.__timelines)[0];
        if (tl && typeof tl.seek === "function") {
          tl.seek(preview.time, {playing: isPlaying, exact: false});
        } else if (typeof win.renderHyperframe === "function") {
          win.renderHyperframe(preview.time, {playing: isPlaying, exact: false});
        } else {
          win.postMessage({type: "hf:seek", time: preview.time, playing: isPlaying, exact: false}, "*");
        }
      }
    } catch { /* ignore */ }
    if (preview.scrubber) preview.scrubber.value = String(preview.time);
    if (preview.readout) preview.readout.textContent = `${preview.time.toFixed(2)}s / ${dur.toFixed(2)}s`;
  }

  function startStudioHfPreview(preview) {
    if (!preview || studioHfPreview !== preview) return;
    if (preview.time >= preview.duration - 0.04) preview.time = 0;
    preview.playing = true;
    preview.lastTick = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (preview.playBtn) preview.playBtn.textContent = "Pause";
    const step = (now) => {
      if (studioHfPreview !== preview || !preview.playing) return;
      const dt = Math.min(0.1, Math.max(0, (now - preview.lastTick) / 1000));
      preview.lastTick = now;
      const next = preview.time + dt;
      if (next >= preview.duration) {
        seekStudioHfPreview(preview, preview.duration, false);
        stopStudioHfPreview();
        return;
      }
      seekStudioHfPreview(preview, next, true);
      if (typeof requestAnimationFrame === "function") {
        preview.rafId = requestAnimationFrame(step);
      }
    };
    if (typeof requestAnimationFrame === "function") {
      preview.rafId = requestAnimationFrame(step);
    }
  }
  const isApiEngine = (id) => Boolean(state.boot.video?.engines?.some((e) => e.id === id && e.api) || id === "gpt_image");
  const canDraw = () => Boolean(state.boot.gpu || isApiEngine(state.project?.video?.engine));
  const STATUS = {drawn: ["Drawn", "status-drawn"], changed: ["Changed", "status-changed"], todo: ["Not drawn", "status-todo"]};
  const MODE_BADGES = {image: ["Image + VFX", "is-mode-image"], motion: ["HyperFrame", "is-mode-motion"], hybrid: ["Hybrid", "is-mode-hybrid"]};
  const KINDS = [["characters", "Characters"], ["locations", "Places"], ["props", "Props"]];
  const isVideoReady = (row) => Boolean(row?.video?.enabled && row.video.state === "ready" && row.video_url);
  const isVideoPlanned = (row) => Boolean(row?.video?.enabled && !isVideoReady(row));
  const plannedVideoCount = (rows) => rows.filter(isVideoPlanned).length;
  const enabledVideoCount = (rows) => rows.filter((row) => Boolean(row?.video?.enabled)).length;
  const isModel3dReadyRow = (row) => Boolean(row?.model3d?.enabled && row.model3d.state === "ready" && row.model3d_url);
  const isModel3dPlannedRow = (row) => Boolean(row?.model3d?.enabled && !isModel3dReadyRow(row));
  const plannedModel3dCount = (rows) => rows.filter(isModel3dPlannedRow).length;
  const enabledModel3dCount = (rows) => rows.filter((row) => Boolean(row?.model3d?.enabled)).length;

  function generateVideos(which = "missing") {
    return effectCall("/project/video/slot-video/generate", {
      which,
      enhance_prompt: state.project.video?.enhance_video_prompt !== false,
      ...(typeof writerService === "function" ? writerService() : {}),
    });
  }

  function generateModels3d(which = "missing") {
    return effectCall("/project/video/slot-model3d/generate", {
      which,
      source_kind: "text",
    });
  }

  async function setH3Backend(mode) {
    const data = await effectCall("/project/video/h3-backend", {mode});
    renderVideo();
    return data;
  }

  const motionStudio = createMotionStudio({
    state,
    $,
    h,
    API,
    api,
    named,
    clock,
    editShot,
    videoCall: effectCall,
    setH3Backend,
    saveVideo,
    writerService,
    toast,
    onUpdated: () => {
      renderVideo();
      renderPlayer();
      sync();
    },
  });

  function videoRunning(kind) {
    const run = state.videoRun;
    return Boolean((!kind && state.run?.active) || (run?.active && (!kind || run.kind === kind)));
  }

  const launchQuickPicker = (row, enhancement = null) => {
    if (!row) return;
    const video = state.project?.video || {};
    const presets = state.boot.video?.effect_presets || {};
    const stillShot = findStillShot(video.stills?.shots, row);
    openEffectsPicker({
      h, dialog: $("effects-dialog"), row, orientation: video.orientation, presets,
      depthUrl: stillShot?.depth_url ?? null,
      depthMeta: stillShot?.depth_meta ?? null,
      normalUrl: stillShot?.normal_url ?? null,
      regions: stillShot?.regions ?? null,
      openEnhanceEditor: enhancement ? changes => effectPass.open(enhancement, changes) : null,
      save: (effects) => editShot({index: row.index, effects}),
      restoreFocus: () => $("shot-effects")?.focus(),
    });
  };
  const effectPass = createEffectsPass({state, $, h, call: effectCall, copy: copyEffectsPrompt,
    writer: writerService, interrupt: interruptVideo, busy: videoRunning,
    openQuickPicker: launchQuickPicker, saveVideo, generateDepth, generateNormal});

  /** What Video shows: the drawn stills, an older mix's rendered video, or nothing yet. */
  function visualSource() {
    const video = state.project.video;
    if (video?.stills?.shots?.length) return "stills";
    return video?.latest ? "file" : null;
  }

  /** The header's video file reflects the current stills, subtitles and visual effects. */
  function videoFileButton() {
    const video = state.project.video;
    const saving = videoRunning("save");
    const subtitles = video.subtitles ? video.subtitle_size : 0;
    const includeEffects = effectsEnabled(video, reducedMotion?.matches);
    const effects = includeEffects ? video.effects_revision : null;
    const current = video.latest?.current && (video.latest.subtitles ?? 0) === subtitles
      && (video.latest.effects_revision ?? null) === (effects ?? null);
    if (video.latest && (current || !video.stills)) {
      return h("a", {class: "btn btn-small", id: "video-file", href: video.latest.url, download: video.latest.file,
                     title: "This video is in Media too."}, "Download video");
    }
    const resLabel = video.export_resolution || "720p";
    const statusText = saving ? String(state.videoRun?.status || "") : "";
    const pctMatch = statusText.match(/(\d+)%/);
    const saveLabel = !saving
      ? "Save to Media"
      : /installing.*chromium/i.test(statusText)
        ? "Installing Chromium…"
        : pctMatch
          ? `Saving… ${pctMatch[1]}%`
          : "Saving to Media…";
    return h("button", {type: "button", class: "btn btn-small", id: "video-file", disabled: saving || videoRunning("draw") || videoRunning("depth") || videoRunning("normal") || videoRunning("background"),
                        title: statusText || `Render a ${resLabel} video with the mix from these images, with the selected visual effects and subtitles, and add it to Media`,
                        onclick: () => saveVideoToMedia(includeEffects)},
      saving ? saveLabel + " · " + exportStats(clock, state.videoRun.elapsed_seconds, state.videoRun.rendered_seconds) : saveLabel);
  }

  const rowsOf = () => state.project.video?.plan?.rows || EMPTY;
  const needsDrawing = (rows) => rows.filter((row) => row.status !== "drawn").length;
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  function scrollShotIntoView(index, {behavior = "smooth"} = {}) {
    if (state.screen !== "illustrate" || index < 0) return false;
    const activeList = $("shot-list");
    const item = activeList?.querySelector?.(`.shot-row[data-shot="${index}"]`);
    if (!activeList || !item) return false;
    const effectiveBehavior = prefersReducedMotion() ? "auto" : behavior;
    const listRect = activeList.getBoundingClientRect?.();
    const itemRect = item.getBoundingClientRect?.();
    let itemTop, itemHeight;
    if (listRect && itemRect && listRect.height > 0) {
      itemTop = (activeList.scrollTop || 0) + (itemRect.top - listRect.top);
      itemHeight = itemRect.height;
    } else {
      itemTop = (item.offsetTop || 0) - (activeList.offsetTop || 0);
      itemHeight = item.offsetHeight || 0;
    }
    const targetTop = Math.max(0, itemTop - ((activeList.clientHeight || 0) - itemHeight) / 2);
    activeList.scrollTo?.({top: targetTop, behavior: effectiveBehavior});
    return true;
  }

  /** Pick a shot: it opens in the panel, and the player & zoomed timeline jump to it. */
  function pickShot(index, {jump = true, scroll = true, syncTimeline = true} = {}) {
    const row = rowsOf()[index];
    if (!row) return;
    if (singleShotPlayback && singleShotPlayback.index !== index) singleShotPlayback = null;
    state.shotPick = index;
    if (jump && state.project.result) seek(shotStartTime(state.project?.video?.stills?.shots, row));
    if (state.screen === "illustrate") {
      const list = $("shot-list");
      if (list && state.illustrateView === "shots") {
        for (const item of list.querySelectorAll?.(".shot-row") || []) {
          item.setAttribute("aria-pressed", String(Number(item.dataset.shot) === index));
        }
        renderInspector(rowsOf());
      } else {
        renderIllustrate();
      }
      if (scroll && scrollShotIntoView(index)) {
        lastScrolledShot = index;
      }
    }
    for (const clip of document.querySelectorAll?.("#lanes [data-shot], #compact-lanes [data-shot]") || []) {
      clip.setAttribute("aria-pressed", String(Number(clip.dataset.shot) === index));
    }
    if (syncTimeline && !state.project.video?.timing_pending && row.start != null && row.end != null) {
      syncTimelineScroll({time: (row.start + row.end) / 2, reason: "pick"});
    }
    onPickShot(index);
  }

  // The stills on the mix's clock: the shot under the playhead, dissolving over the one before it.
  const preloaded = new Set();
  const warmedShots = new WeakSet();
  let timeline = null;
  let lastMaskShot = null, lastMaskBackground = null, lastPlaying;
  let activeShot = -1, lanes = null, compactLanes = null, list = null;
  let observedOverlay = null;
  let currentFrame = null;
  let boundStillsEl = null;
  const stageResize = typeof ResizeObserver === "function" ? new ResizeObserver(() => sync()) : null;
  const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)");
  reducedMotion?.addEventListener("change", () => { renderPlayer(); sync(); });

  let lastInteractStageEl = null;
  let lastInteractMode = null;
  let lastInteractParallax = null;
  let lastInteractFocus = null;
  let lastHoverMaskUrl = "";
  let lastHudText = "";

  function updateStageInteractUi(hoverRegion = undefined, hoverInfo = undefined) {
    const stageEl = $("video-stage");
    const hud = $("stage-interact-hud");
    const hoverMask = $("stage-hover-mask");
    const mode = stageInteractor.getMode();
    const parallaxOn = stageInteractor.getParallax();
    const focusOn = stageInteractor.getFocus();
    if (stageEl && stageEl.dataset.interactMode !== mode) stageEl.dataset.interactMode = mode;
    if (mode !== lastInteractMode || parallaxOn !== lastInteractParallax || focusOn !== lastInteractFocus || stageEl !== lastInteractStageEl) {
      if (stageEl !== lastInteractStageEl) {
        lastHoverMaskUrl = "";
        lastHudText = "";
      }
      lastInteractMode = mode;
      lastInteractParallax = parallaxOn;
      lastInteractFocus = focusOn;
      lastInteractStageEl = stageEl;
      const lookBtn = $("stage-3d-look");
      if (lookBtn) lookBtn.setAttribute("aria-pressed", String(parallaxOn));
      const focusBtn = $("stage-focus");
      if (focusBtn) focusBtn.setAttribute("aria-pressed", String(focusOn));
      for (const btn of document.querySelectorAll("#stage-interact-mode button[data-mode]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
      }
      const lightControls = $("stage-light-controls");
      if (lightControls) lightControls.hidden = mode !== "light";
    }
    const lightTypeEl = $("stage-light-type");
    if (lightTypeEl && lightTypeEl.value !== stageInteractor.getLightType()) {
      lightTypeEl.value = stageInteractor.getLightType();
    }
    const lightStrengthPct = Math.round(stageInteractor.getLightStrength() * 100);
    const lightStrengthEl = $("stage-light-strength");
    if (lightStrengthEl && Number(lightStrengthEl.value) !== lightStrengthPct) {
      lightStrengthEl.value = String(lightStrengthPct);
    }
    const lightStrengthVal = $("stage-light-strength-val");
    if (lightStrengthVal && lightStrengthVal.textContent !== `${lightStrengthPct}%`) {
      lightStrengthVal.textContent = `${lightStrengthPct}%`;
    }
    const interactState = stageInteractor.getState(currentFrame?.shot);
    if (hoverMask) {
      const activeRegion = hoverRegion !== undefined ? hoverRegion : interactState?.hoveredRegion;
      const nextUrl = (activeRegion?.url && hoverInfo?.shiftKey) ? activeRegion.url : "";
      if (nextUrl !== lastHoverMaskUrl) {
        lastHoverMaskUrl = nextUrl;
        if (nextUrl) {
          hoverMask.style.setProperty("--seg-mask", maskCssUrl(nextUrl));
          hoverMask.dataset.active = "true";
        } else {
          delete hoverMask.dataset.active;
        }
      }
    }
    if (hud) {
      let text = "";
      const zOff = stageInteractor.getLightZOffset?.() || 0;
      const zTag = Math.abs(zOff) >= 0.05 ? ` (${zOff > 0 ? "+" : ""}${zOff.toFixed(1)}m)` : "";
      const locked = Boolean(interactState?.lockedLight);
      if (locked && mode === "light") {
        text = `3D Light locked${zTag} · Scroll Z · Click to unlock`;
      } else if (hoverInfo?.inside && (mode === "light" || hoverRegion)) {
        const label = formatDepthLabel(hoverInfo.z, hoverRegion);
        if (label) {
          text = mode === "light" ? `3D Light · ${label}${zTag} · Click to lock` : label;
        }
      }
      if (text !== lastHudText) {
        lastHudText = text;
        hud.textContent = text;
        hud.hidden = !text;
      }
    }
    const saveLightBtn = $("stage-light-save");
    if (saveLightBtn) {
      saveLightBtn.disabled = !stageInteractor.getCurrentLightSpec(currentFrame?.shot);
    }
  }

  const stageInteractor = createStageInteractor({
    getShot: () => currentFrame?.shot ?? null,
    getStill: () => $("still-back"),
    isEnabled: () => Boolean(state.project?.video && effectsEnabled(state.project.video, reducedMotion?.matches)),
    onUpdate: () => sync(),
    onHoverRegion: (region, info) => updateStageInteractUi(region, info),
    initialMode: "off",
    initialParallax: readPref("3d-look", "true") !== "false",
    initialFocus: readPref("depth-focus", "false") === "true",
    initialLightType: readPref("3d-light-type", DEFAULT_CURSOR_LIGHT_TYPE),
    initialLightStrength: readPref("3d-light-strength", DEFAULT_CURSOR_LIGHT_STRENGTH),
  });

  const stageInteraction = {
    getMode: () => stageInteractor.getMode(),
    setMode: (nextMode) => {
      stageInteractor.setMode(nextMode);
      updateStageInteractUi();
    },
    getParallax: () => stageInteractor.getParallax(),
    setParallax: (on) => {
      const next = Boolean(on);
      writePref("3d-look", next);
      stageInteractor.setParallax(next);
      updateStageInteractUi();
    },
    getFocus: () => stageInteractor.getFocus(),
    setFocus: (on) => {
      const next = Boolean(on);
      writePref("depth-focus", next);
      stageInteractor.setFocus(next);
      updateStageInteractUi();
    },
    lightTypes: CURSOR_LIGHT_TYPES,
    getLightType: () => stageInteractor.getLightType(),
    setLightType: (nextType) => {
      stageInteractor.setLightType(nextType);
      writePref("3d-light-type", stageInteractor.getLightType());
      updateStageInteractUi();
    },
    getLightStrength: () => stageInteractor.getLightStrength(),
    setLightStrength: (nextStrength) => {
      stageInteractor.setLightStrength(nextStrength);
      writePref("3d-light-strength", stageInteractor.getLightStrength());
      updateStageInteractUi();
    },
    canSaveLight: () => Boolean(stageInteractor.getCurrentLightSpec(currentFrame?.shot)),
    saveManualLight: async () => {
      const shot = currentFrame?.shot;
      const spec = stageInteractor.getCurrentLightSpec(shot);
      if (!shot || !spec || !effectCall) return false;
      const round4 = (v) => Math.round(v * 10000) / 10000;
      const round3 = (v) => Math.round(v * 1000) / 1000;
      const level = spec.lightStrength <= 0.4 ? "subtle" : (spec.lightStrength >= 0.8 ? "dramatic" : "balanced");
      const presetMap = {
        point: {preset: "light_3d", light_type: "point", color: "warm", light_motion: "steady"},
        sun: {preset: "env_light", light_type: "outdoor", color: "daylight", light_motion: "steady"},
        moon: {preset: "env_light", light_type: "outdoor", color: "moonlight", light_motion: "steady"},
        spot: {preset: "light_3d", light_type: "spot", color: "warm", light_motion: "steady"},
        fire: {preset: "light_3d", light_type: "point", color: "fire", light_motion: "flicker"},
      };
      const base = presetMap[spec.lightType] || presetMap.point;
      const useEmit = Boolean(spec.region?.id && (spec.lightType === "point" || spec.lightType === "spot" || spec.lightType === "fire"));
      const layer = {
        ...base,
        mode: useEmit ? "emit" : "full_frame",
        ...(useEmit ? {region_id: spec.region.id} : {}),
        intensity: round3(spec.lightStrength),
        anchor: [round4(spec.u), round4(spec.v)],
        ...(spec.z >= 0.15 ? {anchor_z: round3(spec.z)} : {}),
        light_level: level,
      };
      const passShots = state.project?.video?.effect_enhancement?.shots || [];
      const item = passShots.find((s) => (shot.shot_id && s.shot_id === shot.shot_id) || s.index === shot.index);
      const existing = Array.isArray(item?.applied)
        ? item.applied.map((entry) => ({...entry}))
        : (shot.effects || []).map((preset) => ({preset, mode: "full_frame"}));
      const maxLayers = state.boot.video?.enhancement_max_layers || 16;
      const next = [...existing];
      if (next.length >= maxLayers) {
        const replaceIdx = next.findLastIndex((entry) => entry.preset === "light_3d" || entry.preset === "env_light");
        if (replaceIdx >= 0) next[replaceIdx] = layer;
        else next[next.length - 1] = layer;
      } else {
        next.push(layer);
      }
      await effectCall("shot", {
        ...(shot.shot_id ? {shot_id: shot.shot_id} : {}),
        index: shot.index,
        effects: next,
      });
      stageInteractor.clearLightLock();
      stageInteractor.setMode("off");
      updateStageInteractUi();
      return true;
    },
    handleStageClick: (event) => {
      if (!state.project?.video || !effectsEnabled(state.project.video, reducedMotion?.matches)) return false;
      const mode = stageInteractor.getMode();
      if (mode === "light") {
        const handled = stageInteractor.toggleLightLockAt(event.clientX, event.clientY);
        if (handled) updateStageInteractUi();
        return handled;
      }
      return false;
    },
  };

  function updateStudioPlayButton() {
    const btn = $("shot-studio-play-btn");
    if (!btn) return;
    const player = getPlayer?.();
    const isPlayingThis = Boolean(singleShotPlayback && singleShotPlayback.index === state.shotPick && player && !player.paused);
    const label = isPlayingThis ? "Pause" : "Play shot";
    if (btn.textContent !== label) btn.textContent = label;
  }

  function updateShotHighlights(current) {
    const nextLanes = $("lanes"), nextCompact = $("compact-lanes"), nextList = $("shot-list");
    const playingNow = Boolean(getPlayer?.() && !getPlayer().paused);
    if (state.screen === "illustrate" && current >= 0 && !singleShotPlayback && playingNow && current !== state.shotPick) {
      const inspectorEl = $("shot-inspector");
      const activeEl = typeof document !== "undefined" ? document.activeElement : null;
      const editingInspector = Boolean(inspectorEl?.contains?.(activeEl) && activeEl?.matches?.("input, textarea, select"));
      if (!editingInspector) {
        pickShot(current, {jump: false, scroll: getTimelineAutoScroll(), syncTimeline: false});
      }
    }
    if (current === activeShot && nextLanes === lanes && nextCompact === compactLanes && nextList === list) return;
    activeShot = current;
    lanes = nextLanes;
    compactLanes = nextCompact;
    list = nextList;
    for (const clip of lanes?.querySelectorAll("[data-shot]") || EMPTY) {
      clip.classList.toggle("active", Number(clip.dataset.shot) === current);
    }
    for (const clip of compactLanes?.querySelectorAll("[data-shot]") || EMPTY) {
      clip.classList.toggle("active", Number(clip.dataset.shot) === current);
    }
    for (const item of list?.querySelectorAll(".shot-row") || EMPTY) {
      item.classList.toggle("playing", Number(item.dataset.shot) === current);
    }
    if (state.screen === "illustrate" && current >= 0 && current !== lastScrolledShot && getTimelineAutoScroll()) {
      if (scrollShotIntoView(current, {behavior: "smooth"})) {
        lastScrolledShot = current;
      }
    }
  }

  let warmedWebGPUStills = null;
  function warmStageWebGPU() {
    const video = state.project?.video;
    const stills = video?.stills?.shots;
    if (!stills?.length || warmedWebGPUStills === stills) return;
    const enabled = effectsEnabled(video, reducedMotion?.matches);
    if (prepareStageEffects(stills, enabled, () => sync?.())) {
      warmedWebGPUStills = stills;
    }
  }

  function playbackShots(stills, sounds) {
    if (timeline?.stills === stills && timeline.sounds === sounds) return timeline.shots;
    const shots = stageTimeline(stills, sounds);
    timeline = {stills, sounds, shots};
    return shots;
  }

  function paintStills(time) {
    const player = getPlayer?.();
    const isPlaying = Boolean(player && !player.paused);
    if (singleShotPlayback) {
      if (state.screen !== "illustrate" || !isPlaying) {
        singleShotPlayback = null;
        updateStudioPlayButton();
      } else if (time >= singleShotPlayback.end - 0.04) {
        const ended = singleShotPlayback;
        singleShotPlayback = null;
        playback?.pause?.();
        seek(ended.start, false);
        updateStudioPlayButton();
        return;
      } else if (time < singleShotPlayback.start - 0.35 || time > singleShotPlayback.end + 0.35) {
        singleShotPlayback = null;
        updateStudioPlayButton();
      }
    }
    const rows = rowsOf();
    const row = rows[lastAtOrBefore(rows, time + 0.01, startOf)];
    updateShotHighlights(row?.index ?? -1);
    updateStudioPlayButton();
    const back = $("still-back"), front = $("still-front"), overlay = $("still-effects");
    const hyperframe = $("still-hyperframe"), videoWrap = $("still-video-wrap"), model3dWrap = $("still-model3d-wrap");
    if (observedOverlay !== overlay) {
      stageResize?.disconnect();
      if (overlay) stageResize?.observe(overlay);
      observedOverlay = overlay;
    }
    const video = state.project.video, stills = video?.stills?.shots;
    if (!back || !front || !stills?.length) return;
    warmStageWebGPU();
    const shots = playbackShots(stills, state.project.result?.sounds);
    const enabled = effectsEnabled(video, reducedMotion?.matches);
    const engine = $("effects-engine");
    const layers = {back, front, overlay, hyperframe, videoWrap, model3dWrap};
    const frame = stageFrame(shots, time, {playing: Boolean(isPlaying || playback?.requested?.())});
    showStageStills(layers, frame);
    currentFrame = frame;
    const stillsEl = back.parentElement;
    if (stillsEl !== boundStillsEl) {
      boundStillsEl = stillsEl;
      stageInteractor.bind(stillsEl);
      updateStageInteractUi();
    }
    const playing = !getPlayer?.()?.paused;
    if (frame.shot !== lastMaskShot || frame.background !== lastMaskBackground || playing !== lastPlaying) {
      lastPlaying = playing;
      lastMaskShot = frame.shot;
      lastMaskBackground = frame.background;
      const lookahead = playing || frame.shot?.mode === "motion" ? 2 : 1;
      const relevant = [frame.background, ...shots.slice(frame.index, frame.index + lookahead)];
      preloadShotAssets(relevant).then(sync, sync);
      updateStageInteractUi();
    }
    const interactArg = enabled ? {...(stageInteractor.getState(frame.shot) || {}), playing} : {playing};
    paintStage(layers, frame, enabled, (backend, hasEffects) => {
      if (!engine) return;
      const inactive = frame.shot?.mode === "motion" ? "HyperFrame"
        : video.effects_enabled === false ? "Off" : !enabled ? "Paused"
        : hasEffects ? "Camera only" : "Idle";
      const label = `Effects engine · ${backend ?? inactive}`;
      if (engine.textContent !== label) engine.textContent = label;
    }, interactArg);
    if (!playing) return;
    // Fetch the next images before they are due, so a cut never waits on the network.
    for (let i = frame.index + 1; i < Math.min(shots.length, frame.index + 3); i++) {
      const {url} = shots[i];
      if (url && !preloaded.has(url)) {
        preloaded.add(url);
        while (preloaded.size > 128) preloaded.delete(preloaded.values().next().value);
        new Image().src = url;
      }
    }
    const nextShot = shots[frame.index + 1];
    if (enabled && overlay?.ownerDocument && nextShot?.effect_layers?.length && !warmedShots.has(nextShot) && nextShot.start - time <= 1.5) {
      if (warmUpcomingShot(overlay.ownerDocument, nextShot)) warmedShots.add(nextShot);
    }
  }

  /** The player's shot images and their visual effects share the shot plan's timing. */
  function shotLanes(place, {onDoubleClick = openShot, doubleClickHint = "edit in Visual shots"} = {}) {
    const rows = rowsOf();
    const lanes = [];
    if (rows.length) {
      const lane = h("div", {class: "lane shot-lane"}, rows.map((row) => {
        const mode = row.mode || "image";
        const modeTag = mode === "motion" ? "HF" : mode === "hybrid" ? "HYB" : "";
        return h("button", {
          type: "button", class: `shot-clip shot-${row.status} shot-mode-${mode}`, "data-shot": row.index,
          "aria-pressed": String(row.index === state.shotPick),
          "aria-label": `Shot ${row.index + 1}, ${clock(row.start)}: ${row.beat} (${MODE_BADGES[mode]?.[0] || "Image + VFX"})`,
          title: `Shot ${row.index + 1} · ${MODE_BADGES[mode]?.[0] || "Image + VFX"} · ${row.beat} · double-click to ${doubleClickHint}`,
          style: place(row.start, row.end),
          onclick: (event) => { event.stopPropagation(); pickShot(row.index); },
          ondblclick: (event) => {
            clearDblClick(event);
            onDoubleClick(row.index);
          },
        }, shotThumbnail(row), h("span", {"aria-hidden": "true"}, modeTag ? `${row.index + 1} · ${modeTag}` : row.index + 1));
      }));
      lanes.push({name: h("span", {class: "lane-name shot-lane-name"}, "Visuals"), lane});

      const videoSlots = rows.filter((row) => row.video?.enabled);
      if (videoSlots.length) {
        const vLane = h("div", {class: "lane video-slot-lane"}, videoSlots.map((row) => {
          const ready = isVideoReady(row);
          const dur = Math.max(0.2, row.end - row.start);
          const win = row.video.window || {};
          const vStart = Math.max(0, Math.min(dur, Number(win.start) || 0));
          const vEnd = Math.max(vStart + 0.1, Math.min(dur, win.end != null ? Number(win.end) : dur));
          return h("button", {
            type: "button",
            class: `video-slot-clip ${ready ? "is-ready" : "is-planned"}`,
            "data-shot": row.index,
            "aria-pressed": String(row.index === state.shotPick),
            title: ready
              ? `Shot ${row.index + 1} video: ${row.video.media_file} (${vStart.toFixed(1)}s–${vEnd.toFixed(1)}s) · double-click to ${doubleClickHint}`
              : `Shot ${row.index + 1} planned video (hidden at runtime/export): ${row.video.description || "No clip attached"} · double-click to ${doubleClickHint}`,
            style: place(row.start + vStart, row.start + vEnd),
            onclick: (event) => { event.stopPropagation(); pickShot(row.index); },
            ondblclick: (event) => {
              clearDblClick(event);
              onDoubleClick(row.index);
            },
          }, h("span", {"aria-hidden": "true"}, ready ? "Video ✓" : "Planned (hidden)"));
        }));
        lanes.push({name: h("span", {class: "lane-name video-slot-lane-name"}, "Video slots"), lane: vLane});
      }
    }
    const applied = new Map((state.project.video?.effect_enhancement?.shots || [])
      .filter((shot) => shot.effects !== null).map((shot) => [shot.index, shot.effects.map((layer) => layer.preset)]));
    const effectRows = applied.size ? rows.map((row) => applied.has(row.index) ?
      {...row, effects: applied.get(row.index)} : row) : rows;
    const effects = effectTrack(h, {shots: effectRows, presets: state.boot.video?.effect_presets, place,
      picked: state.shotPick, pick: (shot) => pickShot(shot.index), onDoubleClick: (shot) => onDoubleClick(shot.index)});
    if (effects) lanes.push(effects);
    return lanes;
  }

  function videoField(label, input, hint) {
    return h("label", {class: "field"}, h("span", {class: "label"}, label), input,
             hint ? h("span", {class: "muted small"}, hint) : null);
  }

  function statusChip(status) {
    const [label, name] = STATUS[status];
    return h("span", {class: `status ${name}`}, label);
  }

  function shotThumbnail(row) {
    return row.image ? h("img", {loading: "lazy", decoding: "async", fetchpriority: "low",
      src: `${row.image}&thumb=true`, alt: ""}) : null;
  }

  function thumb(row) {
    const mode = row.mode || "image";
    if (mode === "motion") {
      const tpl = (state.boot.video?.hyperframe_templates || []).find((t) => t.id === row.hyperframe?.template_id);
      const tplLabel = tpl?.name && tpl.name !== "HyperFrame" ? tpl.name : "";
      const beatLabel = row.beat || "";
      return h("span", {class: "shot-thumb shot-thumb-motion", style: tpl?.accent ? {"--hf-accent": tpl.accent} : null},
        h("span", {class: "shot-hf-badge"}, tplLabel ? `HF · ${tplLabel}` : "HF"),
        beatLabel ? h("span", {class: "shot-hf-beat"}, beatLabel) : null,
        h("span", {class: "shot-number"}, row.index + 1));
    }
    return h("span", {class: "shot-thumb"},
      shotThumbnail(row) || h("span", {class: "shot-empty"}, "Not drawn"),
      mode === "hybrid" ? h("span", {class: "shot-hf-overlay-tag"}, "+HF") : null,
      h("span", {class: "shot-number"}, row.index + 1));
  }

  function modeChip(row) {
    const mode = row.mode || "image";
    const [label, cls] = MODE_BADGES[mode] || MODE_BADGES.image;
    return h("span", {class: `shot-pill ${cls}`}, label);
  }

  function isModel3dReady(row) {
    return Boolean(row?.model3d?.enabled && row.model3d.state === "ready" && row.model3d_url);
  }

  function videoSlotChip(row) {
    if (!row.video?.enabled) return null;
    const ready = isVideoReady(row);
    return h("span", {
      class: `shot-pill ${ready ? "is-video-ready" : "is-video-planned"}`,
      title: ready ? `Attached video: ${row.video.media_file}` : "Planned video slot (hidden at runtime & export until filled)",
    }, ready ? "Video ✓" : "Video slot");
  }

  function model3dSlotChip(row) {
    if (!row.model3d?.enabled) return null;
    const ready = isModel3dReady(row);
    return h("span", {
      class: `shot-pill ${ready ? "is-model3d-ready" : "is-model3d-planned"}`,
      title: ready ? `Attached 3D model: ${row.model3d.media_file}` : "Planned 3D object slot (hidden at runtime & export until filled)",
    }, ready ? "3D ✓" : "3D slot");
  }

  // -- The Speech tracks pointer ---------------------------------------------
  function renderPointer() {
    const box = $("video-panel");
    const video = state.project.video;
    box.hidden = !state.boot.video || !video || !state.project.result;
    if (box.hidden) return;
    const rows = rowsOf();
    const needs = needsDrawing(rows);
    box.replaceChildren(
      h("div", {class: "video-pointer-text"},
        h("h2", {}, "Illustrated video"),
        h("span", {class: "muted small"}, !rows.length ? "Plan shots and draw them in Visual shots; drawn shots play automatically in the Timeline."
          : needs ? `${plural(rows.length, "shot")} planned, ${needs} still to draw. Drawn shots play automatically in the Timeline.`
          : `${plural(rows.length, "shot")} drawn. Watch them in Timeline or Save to Media.`)),
      h("button", {type: "button", class: "btn btn-small", onclick: () => show("illustrate")}, "Open Visual shots"));
  }

  // -- The Illustrate step ---------------------------------------------------
  function renderShotList(rows) {
    const video = state.project.video;
    const needs = needsDrawing(rows);
    const motionCount = rows.filter((r) => (r.mode || "image") === "motion").length;
    const hybridCount = rows.filter((r) => (r.mode || "image") === "hybrid").length;
    const videoCount = rows.filter((r) => r.video?.enabled).length;
    if (state.shotFilter === "needs" && !needs) state.shotFilter = "all";
    if (state.shotFilter === "motion" && !motionCount) state.shotFilter = "all";
    if (state.shotFilter === "hybrid" && !hybridCount) state.shotFilter = "all";
    if (state.shotFilter === "video" && !videoCount) state.shotFilter = "all";
    const shown = rows.filter((row) => {
      if (state.shotFilter === "needs") return row.status !== "drawn";
      if (state.shotFilter === "image") return (row.mode || "image") === "image";
      if (state.shotFilter === "motion") return row.mode === "motion";
      if (state.shotFilter === "hybrid") return row.mode === "hybrid";
      if (state.shotFilter === "video") return Boolean(row.video?.enabled);
      return true;
    });
    const filterButtons = [
      ["all", `All ${rows.length}`, false],
      ["needs", `Needs drawing ${needs}`, !needs],
      ...(motionCount || hybridCount ? [
        ["image", `Image ${rows.filter((r) => (r.mode || "image") === "image").length}`, false],
        ["motion", `HyperFrame ${motionCount}`, !motionCount],
        ["hybrid", `Hybrid ${hybridCount}`, !hybridCount],
      ] : []),
      ...(videoCount ? [["video", `Video ${videoCount}`, false]] : []),
    ];
    const viewToggle = h("div", {class: "seg seg-compact shot-view-toggle", role: "group", "aria-label": "Shot list display"},
      [["grid", "Grid"], ["list", "List"]].map(([id, label]) => h("button", {
        type: "button",
        "aria-pressed": String(shotViewMode === id),
        title: `Show shots as ${label.toLowerCase()}`,
        onclick: () => {
          if (shotViewMode === id) return;
          shotViewMode = id;
          writePref(SHOT_VIEW_KEY, id);
          renderIllustrate();
        },
      }, label)));
    const railFilterSelect = h("select", {
      class: "shot-rail-filter-select",
      "aria-label": "Filter shots",
      value: state.shotFilter,
      onchange: (e) => { state.shotFilter = e.target.value; renderIllustrate(); },
    }, filterButtons.map(([id, label, disabled]) => h("option", {
      value: id, disabled, selected: state.shotFilter === id,
    }, label)));
    const head = h("div", {class: "shot-list-tools"},
      h("div", {class: "seg", role: "group", "aria-label": "Show shots"},
        filterButtons.map(([id, label, disabled]) => h("button", {
          type: "button", "aria-pressed": String(state.shotFilter === id), disabled,
          onclick: () => { state.shotFilter = id; renderIllustrate(); }}, label))),
      railFilterSelect,
      viewToggle);
    if (!rows.length) {
      const saved = video.plan.saved_settings;
      if (saved) {
        const busy = videoRunning();
        return [null, h("div", {class: "illustrate-empty"},
          h("strong", {}, "The saved plan was made for another Minimum shots"),
          h("p", {class: "muted"}, `It was planned for ${minimum(saved.limit)}. Restore that to see its shots again `
            + `in any style or frame, or plan for the current ${minimum(video.limit)}.`),
          h("div", {class: "illustrate-empty-actions"},
            h("button", {type: "button", class: "btn btn-primary", disabled: busy,
                         onclick: () => saveVideo({video_limit: saved.limit})}, "Restore that plan"),
            h("button", {type: "button", class: "btn", onclick: openDrawing}, "Change settings")))];
      }
      return [null, h("div", {class: "illustrate-empty"},
        h("strong", {}, "No shot plan yet"),
        h("p", {class: "muted"}, "Plan shots reads the script or timed mix and its Cast voices, then describes one image per story beat. "
          + "The style and frame are added when drawing, so you can change them later without planning again."),
        h("div", {class: "illustrate-empty-actions"},
          h("button", {type: "button", class: "btn", onclick: openDrawing}, "Choose style & settings")))];
    }
    const busy = videoRunning();
    const list = h("ol", {class: "shot-list", id: "shot-list", "data-shot-view": shotViewMode}, shown.map((row) => h("li", {class: "shot-card-item"},
      h("button", {type: "button", class: "shot-row", "data-shot": row.index, "aria-pressed": String(row.index === state.shotPick),
                   title: "Double-click to view on timeline",
                   onclick: () => pickShot(row.index),
                   ondblclick: (event) => {
                     clearDblClick(event);
                     if (!state.project.result) {
                       toast("Speak the project first to view it on the timeline.");
                       return;
                     }
                     pickShot(row.index);
                     focusTimelineShot(row.index);
                   }},
        thumb(row),
        h("span", {class: "shot-body"},
          h("span", {class: "shot-meta"},
            h("span", {class: "num shot-time"}, video.timing_pending ? "Timing after speech" : `${clock(row.start)}–${clock(row.end)}`),
            modeChip(row),
            videoSlotChip(row),
            model3dSlotChip(row),
            h("span", {class: `kind ${row.transition === "Cut" ? "kind-shot" : "kind-loop"}`}, row.transition),
            row.mode === "motion" ? null : statusChip(row.status)),
          h("span", {class: "shot-beat"}, row.beat),
          h("span", {class: "shot-prompt muted"}, row.mode === "motion" ? (row.hyperframe?.brief || row.prompt) : row.prompt))),
      h("div", {class: "shot-card-quick-actions"},
        row.mode !== "motion" && row.status !== "drawn" ? h("button", {
          type: "button", class: "btn btn-small",
          disabled: busy || !canDraw() || (video.timing_pending && !state.project.result && !isApiEngine(video.engine)),
          onclick: (ev) => { ev.stopPropagation(); drawImages([row.index]); },
        }, "Draw") : null,
        h("button", {
          type: "button", class: "btn btn-small shot-finetune-btn",
          title: `Open Shot ${row.index + 1} in Shot Studio`,
          onclick: (ev) => {
            ev.stopPropagation();
            pickShot(row.index);
            setIllustrateLayout("finetune");
          },
        }, "Finetune →")))));
    return [head, list];
  }

  const PREFILL_PREFIX = "h3_vh_prefill_";

  function inferAvatarStyle(preset, styleText) {
    const raw = `${preset || ""} ${styleText || ""}`.toLowerCase();
    if (!raw.trim()) return "";
    if (/chibi|q-?version|nendoroid/.test(raw)) return "chibi";
    if (/3d|figurine|pixar|vinyl|clay/.test(raw)) return "studio3d";
    if (/flat|vector|minimal|editorial|cartoon|comic|cel[- ]?shad|western animation/.test(raw)) return "editorial";
    if (/watercolor|gouache|storybook|painterly|oil|ink wash/.test(raw)) return "editorial";
    if (/anime|manga|ghibli|shinkai|cel/.test(raw)) return "anime";
    return "";
  }

  function openCreateVirtualHost(item, liveAnchor) {
    const video = state.project?.video || {};
    const useRef = Boolean(video.continuity && item.portrait);
    const name = String(item.speaker || item.key || "").trim();
    const prompt = String(liveAnchor ?? item.anchor ?? "").trim();
    const payload = {
      name,
      prompt,
      refUrl: useRef ? String(item.portrait) : "",
      style: inferAvatarStyle(video.preset, video.style),
      source: "Soundstage",
      createdAt: Date.now(),
    };
    let token = "";
    try {
      const now = Date.now();
      for (let i = localStorage.length - 1; i >= 0; i--) {
        const k = localStorage.key(i);
        if (!k || !k.startsWith(PREFILL_PREFIX)) continue;
        try {
          const old = JSON.parse(localStorage.getItem(k) || "{}");
          if (!old.createdAt || now - old.createdAt > 10 * 60 * 1000) localStorage.removeItem(k);
        } catch { localStorage.removeItem(k); }
      }
      token = `${now.toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
      localStorage.setItem(PREFILL_PREFIX + token, JSON.stringify(payload));
    } catch { token = ""; }
    const q = new URLSearchParams({tab: "virtual_hosts", create: "1"});
    if (token) {
      q.set("prefill", token);
    } else {
      if (name) q.set("name", name);
      if (prompt) q.set("prompt", prompt.slice(0, 1200));
      if (payload.refUrl) q.set("ref_url", payload.refUrl);
      if (payload.style) q.set("style", payload.style);
    }
    window.open(`/avatar/?${q.toString()}`, "_blank", "noopener");
  }

  function renderLooks() {
    const plan = state.project.video.plan;
    if (!plan.subjects.length) {
      return h("div", {class: "illustrate-empty"}, h("strong", {}, plan.rows.length ? "No recurring characters, props or places" : "No shot plan yet"),
        h("p", {class: "muted"}, plan.rows.length ? "The planner found nothing that recurs across shots." : "Plan shots first: the planner writes how each character, prop and place looks."));
    }
    const busy = videoRunning();
    const keepConsistent = Boolean(state.project.video.continuity);
    return h("div", {class: "looks"}, KINDS.map(([kind, title]) => {
      const items = plan.subjects.filter((item) => item.kind === kind);
      if (!items.length) return null;
      return h("section", {class: "looks-group", "aria-label": title},
        h("h3", {}, title),
        h("div", {class: `looks-grid looks-${kind}`}, items.map((item) => {
          const voice = kind === "characters" && item.voice ? h("div", {class: "look-voice"},
            h("span", {class: "label"}, `Voice from Cast & sounds · ${item.speaker}`),
            h("span", {class: "small"}, item.voice),
            item.conflicts?.length ? h("p", {class: "look-conflict", role: "alert"},
              h("strong", {}, "The looks disagree with the voice. "), item.conflicts.join(" "),
              " Edit the looks below, or the voice in Cast & sounds.") : null) : null;
          const art = kind === "characters"
            ? h("span", {class: "look-portrait"}, item.portrait ? h("img", {src: item.portrait, alt: `Portrait of ${item.key}`}) : h("span", {class: "shot-empty"}, "Drawn with its first shot"))
            : null;
          const anchorInput = h("textarea", {rows: 3, value: item.anchor, disabled: busy,
            onchange: (event) => editSubject({kind, key: item.key, anchor: event.target.value})});
          const hasConsistentPortrait = kind === "characters" && keepConsistent && Boolean(item.portrait);
          const castVoiceBtn = kind === "characters" && item.speaker ? h("button", {
            type: "button",
            class: "btn btn-small",
            title: `Open ${item.speaker}'s voice in Cast & sounds`,
            onclick: () => openCastSpeaker(item.speaker),
          }, "Cast voice") : null;
          const useAvatarBtn = kind === "characters" && openCharacterAvatar ? h("button", {
            type: "button",
            class: "btn btn-small",
            disabled: busy,
            title: item.avatar_id
              ? "Change or clear the existing virtual host used as this character's visual reference"
              : "Link an existing virtual host as this character's visual reference portrait",
            onclick: () => openCharacterAvatar(item),
          }, item.avatar_id ? "Change avatar…" : "Use avatar…") : null;
          const createAvatarBtn = kind === "characters" ? h("button", {
            type: "button",
            class: "btn btn-small look-avatar-btn",
            title: hasConsistentPortrait
              ? "Open Virtual Host Creator pre-filled with this character's reference portrait and description"
              : "Open Virtual Host Creator pre-filled with this character's looks description",
            onclick: () => openCreateVirtualHost(item, anchorInput.value),
          }, "Create avatar ↗") : null;
          const linkedAvatarMeta = kind === "characters" && item.avatar_id && avatarMeta ? avatarMeta(item.avatar_id) : null;
          const linkedAvatarBar = kind === "characters" && item.avatar_id ? h("div", {
            class: "row tight wrap",
            style: {gap: "8px", alignItems: "center", padding: "4px 6px", borderRadius: "6px", background: "rgba(255,255,255,0.04)"},
          },
            avatarThumb ? h("img", {
              src: avatarThumb(item.avatar_id),
              alt: linkedAvatarMeta?.name || item.avatar_id,
              style: {width: "24px", height: "24px", borderRadius: "4px", objectFit: "cover"},
            }) : null,
            h("span", {class: "small"},
              `Ref: ${linkedAvatarMeta?.name || item.avatar_id}`,
              item.avatar_source === "cast" ? " (from Cast)" : ""),
            h("label", {
              class: "check small",
              style: {marginLeft: "auto"},
              title: "When checked, redraws the character's portrait into this project's art style & wardrobe before matching shots. Uncheck to reuse the avatar portrait directly.",
            },
              h("input", {
                type: "checkbox",
                checked: item.adapt_style !== false,
                disabled: busy,
                onchange: (event) => editSubject({kind: "characters", key: item.key, adapt_style: Boolean(event.target.checked)}),
              }),
              "Adapt to scene style"),
          ) : null;
          return h("article", {
            class: `look-card${item.conflicts?.length ? " look-warn" : ""}${state.focusSubject === item.key ? " look-highlight" : ""}`,
            "data-subject": item.key,
          },
            art,
            h("div", {class: "look-body"},
              h("div", {class: "look-head"},
                h("strong", {style: kind === "characters" && item.speaker ? {color: toneColor(speakerTone(item.speaker))} : {}}, item.key),
                h("span", {class: "muted small"}, `In ${plural(item.uses, "shot")}`),
                item.portrait && item.portrait_current === false ? h("span", {class: "status status-changed"}, "Looks changed") : null,
                castVoiceBtn,
                useAvatarBtn,
                createAvatarBtn),
              linkedAvatarBar,
              voice,
              h("label", {class: "field"}, h("span", {class: "label"}, "Looks in every shot"), anchorInput)));
        })));
    }));
  }

  function renderVideoSlotCard(row, busy) {
    const timingPending = Boolean(state.project?.video?.timing_pending);
    const dur = timingPending ? 6.0 : Math.max(0.4, (Number(row.end) || 4) - (Number(row.start) || 0));
    const v = row.video;
    const enabled = Boolean(v?.enabled);
    const ready = isVideoReady(row);
    const rect = v?.rect || {preset: row.mode === "image" ? "pip" : "split", x: 50, y: 8, w: 46, h: 84, radius: 14, fit: "cover"};
    const win = v?.window || {start: 0, end: dur, trim_start: 0, muted: true};
    const presets = state.boot.video?.video_layout_presets || [
      {id: "full", label: "Full", x: 0, y: 0, w: 100, h: 100, radius: 0, fit: "cover"},
      {id: "split", label: "Split", x: 50, y: 8, w: 46, h: 84, radius: 14, fit: "cover"},
      {id: "pip", label: "PiP", x: 66, y: 60, w: 30, h: 34, radius: 14, fit: "cover"},
      {id: "inset", label: "Inset", x: 22, y: 14, w: 56, h: 72, radius: 16, fit: "cover"},
    ];
    const uploadInput = h("input", {
      type: "file",
      accept: "video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov",
      hidden: true,
      onchange: (e) => {
        const f = e.target.files?.[0];
        if (f) motionStudio.uploadLocalVideo(row.index, f);
        e.target.value = "";
      },
    });
    const vStart = Math.max(0, Math.min(dur, Number(win.start) || 0));
    const vEnd = Math.max(vStart + 0.1, Math.min(dur, win.end != null ? Number(win.end) : dur));
    return h("div", {class: "shot-slot-card"},
      uploadInput,
      state.production ? h("div",{class:"pt-row"},
        h("button",{type:"button",class:"btn btn-small",onclick:()=>state.production.open("Stock",row.index)},"Browse stock"),
        enabled ? h("button",{type:"button",class:"btn btn-small",onclick:()=>state.production.open("Position",row.index)},"Position on canvas") : null) : null,
      h("div", {class: "shot-slot-head"},
        h("label", {class: "check"},
          h("input", {
            type: "checkbox",
            checked: enabled,
            disabled: busy,
            onchange: (e) => {
              if (e.target.checked) {
                editShot({
                  index: row.index,
                  video: {
                    enabled: true,
                    state: ready ? "ready" : "planned",
                    description: v?.description || row.beat || "",
                    rect,
                    window: {start: 0, end: dur, trim_start: 0, muted: true},
                  },
                });
              } else {
                editShot({index: row.index, video: {enabled: false}});
              }
            },
          }),
          h("strong", {}, "Optional video slot")),
        videoSlotChip(row)),
      !enabled
        ? h("p", {class: "muted small"}, "Pre-plan a video clip (description, screen box, time window) or attach from Media. Empty slots stay hidden at runtime & export.")
        : [
            h("div", {class: `shot-slot-banner ${ready ? "is-ready" : "is-planned"}`},
              h("span", {class: "small"}, ready
                ? `Attached: ${v.media_file} (${v.source || "media"})`
                : "Planned placeholder · hides cleanly in playback & export until filled."),
              h("div", {class: "shot-slot-actions"},
                h("button", {
                  type: "button", class: "btn btn-small btn-primary",
                  disabled: busy || !state.boot?.gpu,
                  title: state.boot?.gpu ? "Generate video clip on GPU" : "Video generation needs Studio GPU",
                  onclick: () => motionStudio.generateShotVideo(row.index),
                }, ready ? "Regenerate" : "Generate now"),
                h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => motionStudio.openMediaVideoPicker(row.index),
                }, "Select from Media"),
                h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => uploadInput.click(),
                }, "Upload"),
                ready ? h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => editShot({index: row.index, video: {state: "planned", media_file: "", origin: ""}}),
                }, "Unassign") : null)),
            h("label", {class: "field"},
              h("span", {class: "label"}, "Video description"),
              h("textarea", {
                rows: 2, value: v.description || "", disabled: busy,
                placeholder: "What should this video clip show?",
                onchange: (e) => editShot({index: row.index, video: {description: e.target.value}}),
              })),
            h("div", {class: "field"},
              h("label", {class: "check"},
                h("input", {
                  type: "checkbox",
                  checked: v.match_style !== false,
                  disabled: busy,
                  onchange: (e) => editShot({index: row.index, video: {match_style: e.target.checked}}),
                }),
                `Match project image style (${state.project.video?.preset || "current"})`),
              h("span", {class: "muted small"}, "Turn off for archival, telemetry, or contrasting live-action clips.")),
            h("div", {class: "shot-slot-placement"},
              h("div", {class: "mini-stage-box", title: `x:${Math.round(rect.x)}% y:${Math.round(rect.y)}% w:${Math.round(rect.w)}% h:${Math.round(rect.h)}%`},
                h("div", {
                  class: `mini-stage-rect ${ready ? "is-ready" : "is-planned"}`,
                  style: {left: `${rect.x}%`, top: `${rect.y}%`, width: `${rect.w}%`, height: `${rect.h}%`, borderRadius: `${Math.min(8, Math.round((rect.radius || 0) / 3))}px`},
                }, ready ? "VID" : "SLOT")),
              h("div", {class: "shot-slot-presets"},
                h("span", {class: "label"}, "Position & size"),
                h("div", {class: "seg"}, presets.map((p) => h("button", {
                  type: "button", disabled: busy, "aria-pressed": String(rect.preset === p.id),
                  onclick: () => editShot({index: row.index, video: {rect: {preset: p.id, x: p.x, y: p.y, w: p.w, h: p.h, radius: p.radius, fit: p.fit}}}),
                }, p.label.split(" ")[0]))),
                h("div", {class: "shot-slot-xywh"},
                  [["X", "x"], ["Y", "y"], ["W", "w"], ["H", "h"]].map(([lbl, k]) => h("label", {class: "small muted"},
                    lbl,
                    h("input", {
                      type: "number", min: "0", max: "100", step: "2", value: String(Math.round(rect[k] ?? 0)), disabled: busy,
                      onchange: (e) => editShot({index: row.index, video: {rect: {...rect, preset: "custom", [k]: Number(e.target.value)}}}),
                    })))))),
            h("div", {class: "shot-slot-window"},
              h("div", {class: "shot-slot-win-head"},
                h("span", {class: "label"}, "In-shot time frame"),
                h("span", {class: "num small muted"}, `${vStart.toFixed(1)}s – ${vEnd.toFixed(1)}s of ${dur.toFixed(1)}s`)),
              h("div", {class: "shot-slot-win-bar"},
                h("span", {
                  class: `shot-slot-win-fill ${ready ? "is-ready" : "is-planned"}`,
                  style: {left: `${(vStart / dur) * 100}%`, width: `${Math.max(4, ((vEnd - vStart) / dur) * 100)}%`},
                })),
              h("div", {class: "shot-slot-win-inputs"},
                h("label", {class: "small muted"}, "In (s)",
                  h("input", {
                    type: "number", min: "0", max: String(dur), step: "0.1", value: vStart.toFixed(1), disabled: busy,
                    onchange: (e) => editShot({index: row.index, video: {window: {...win, start: Number(e.target.value)}}}),
                  })),
                h("label", {class: "small muted"}, "Out (s)",
                  h("input", {
                    type: "number", min: "0.2", max: String(dur), step: "0.1", value: vEnd.toFixed(1), disabled: busy,
                    onchange: (e) => editShot({index: row.index, video: {window: {...win, end: Number(e.target.value)}}}),
                  }))))]);
  }

  function renderModel3dSlotCard(row, busy, enhancement) {
    const dur = Math.max(0.4, (Number(row.end) || 4) - (Number(row.start) || 0));
    const m = row.model3d;
    const enabled = Boolean(m?.enabled);
    const ready = isModel3dReady(row);
    const rect = m?.rect || {preset: "split", x: 50, y: 10, w: 46, h: 54, radius: 14, fit: "cover"};
    const win = m?.window || {start: 0, end: dur};
    const motion = m?.motion || {preset: "turntable", speed: 1.0, azimuth: 25, elevation: 16, zoom: 1.0, lighting: "studio", wireframe: false, transparent_bg: true};
    const presets = state.boot.video?.video_layout_presets || [
      {id: "full", label: "Full frame", x: 0, y: 0, w: 100, h: 100, radius: 0, fit: "cover"},
      {id: "split", label: "Split right", x: 50, y: 10, w: 46, h: 54, radius: 14, fit: "cover"},
      {id: "pip", label: "Corner PiP", x: 66, y: 32, w: 30, h: 32, radius: 14, fit: "cover"},
      {id: "inset", label: "Upper inset", x: 54, y: 10, w: 40, h: 34, radius: 14, fit: "cover"},
    ];
    const motionPresets = state.boot.video?.model3d_motion_presets || [
      {id: "turntable", label: "360° Turntable"},
      {id: "hero_arc", label: "Hero Orbit Arc"},
      {id: "float_inspect", label: "Floating Inspect"},
      {id: "reveal_zoom", label: "Reveal Dolly Zoom"},
      {id: "static", label: "Static Pose"},
    ];
    const regions = enhancement?.regions || [];
    const regionPick = regions.length
      ? h("select", {disabled: busy, "aria-label": "SAM region source"},
          h("option", {value: ""}, "Whole shot still"),
          regions.map((r) => h("option", {value: r.id}, `Region: ${r.label || r.id}`)))
      : null;
    const videoCfg = state.project?.video || {};
    const engines = state.boot.video?.engines || [];
    const engineLabelOf = (id) => engines.find((eng) => eng.id === id)?.label || id || "Image model";
    const drawEngineId = videoCfg.engine || "";
    const drawEngineLabel = engineLabelOf(drawEngineId);
    const project3dEngineId = videoCfg.model3d_engine || "";
    const defaultOptionLabel = project3dEngineId
      ? `Project 3D model (${engineLabelOf(project3dEngineId)})`
      : `Same as draw shots (${drawEngineLabel})`;
    const effectiveEngineLabel = engineLabelOf(m?.image_engine || project3dEngineId || drawEngineId);
    const promptInput = h("textarea", {
      rows: 2,
      value: m?.description || "",
      disabled: busy,
      placeholder: "Describe the 3D object to generate on a clean studio background…",
      onchange: (e) => editShot({index: row.index, model3d: {description: e.target.value}}),
    });
    const engineSelect = h("select", {
      disabled: busy,
      value: m?.image_engine || "",
      "aria-label": "3D concept image model",
      onchange: (e) => editShot({index: row.index, model3d: {image_engine: e.target.value}}),
    },
      h("option", {value: "", selected: !m?.image_engine}, defaultOptionLabel),
      engines.map((eng) => h("option", {value: eng.id, selected: eng.id === m?.image_engine}, eng.label)));
    const matchStyleCheck = h("input", {
      type: "checkbox",
      checked: m?.match_style !== false,
      disabled: busy,
      onchange: (e) => editShot({index: row.index, model3d: {match_style: e.target.checked}}),
    });
    const textureCheck = h("input", {
      type: "checkbox",
      checked: m?.with_texture !== false,
      disabled: busy,
      onchange: (e) => editShot({index: row.index, model3d: {with_texture: e.target.checked}}),
    });
    const uploadInput = h("input", {
      type: "file",
      accept: ".glb,model/gltf-binary",
      hidden: true,
      onchange: (e) => {
        const f = e.target.files?.[0];
        if (f) motionStudio.uploadLocalModel3d(row.index, f);
        e.target.value = "";
      },
    });
    const mStart = Math.max(0, Math.min(dur, Number(win.start) || 0));
    const mEnd = Math.max(mStart + 0.1, Math.min(dur, win.end != null ? Number(win.end) : dur));
    return h("div", {class: "shot-slot-card"},
      uploadInput,
      h("div", {class: "shot-slot-head"},
        h("label", {class: "check"},
          h("input", {
            type: "checkbox",
            checked: enabled,
            disabled: busy,
            onchange: (e) => {
              if (e.target.checked) {
                editShot({
                  index: row.index,
                  model3d: {
                    enabled: true,
                    state: ready ? "ready" : "planned",
                    description: m?.description || row.beat || "",
                    rect,
                    window: {start: 0, end: dur},
                    motion,
                  },
                });
              } else {
                editShot({index: row.index, model3d: {enabled: false}});
              }
            },
          }),
          h("strong", {}, "Optional 3D object slot (.glb)")),
        model3dSlotChip(row)),
      !enabled
        ? h("p", {class: "muted small"}, "Embed a time-synced 3D GLB object (acts like an embedded video slot). Generate from text (clean-background image → 3D) or pick a .glb from Media.")
        : [
            h("div", {class: `shot-slot-banner ${ready ? "is-ready" : "is-planned"}`},
              h("div", {class: "ms-concept-row"},
                row.model3d_concept_url ? h("a", {
                  href: row.model3d_concept_url,
                  target: "_blank",
                  rel: "noopener",
                  title: "Open generated clean-background concept image",
                }, h("img", {class: "ms-concept-thumb", src: row.model3d_concept_url, alt: "3D concept image"})) : null,
                h("span", {class: "small"}, ready
                  ? `Attached 3D: ${m.media_file} (${m.source || "media"})`
                  : `Planned 3D placeholder · generates a clean-background image with ${effectiveEngineLabel}, then 3D GLB. Hides cleanly until filled.`)),
              h("div", {class: "shot-slot-actions"},
                h("button", {
                  type: "button", class: "btn btn-small btn-primary",
                  disabled: busy || !state.boot?.gpu,
                  title: state.boot?.gpu
                    ? `Generate clean-background image with ${effectiveEngineLabel}, then convert to 3D GLB via Kandinsky3D`
                    : "3D generation needs Studio GPU",
                  onclick: () => motionStudio.generateShotModel3d(row.index, {
                    sourceKind: "text",
                    prompt: promptInput.value.trim(),
                    imageEngine: engineSelect.value,
                    matchStyle: matchStyleCheck.checked,
                    withTexture: textureCheck.checked,
                  }),
                }, ready ? "Regenerate" : "Generate now"),
                h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => motionStudio.openMediaModel3dPicker(row.index, {tab: "models"}),
                }, "Select from Media"),
                h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => uploadInput.click(),
                }, "Upload .glb"),
                ready ? h("a", {
                  class: "btn btn-small",
                  href: row.model3d_url,
                  download: m.media_file || "model3d.glb",
                }, "Export .glb") : null,
                ready ? h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: () => editShot({index: row.index, model3d: {state: "planned", media_file: "", origin: ""}}),
                }, "Unassign") : null)),
            h("label", {class: "field"},
              h("span", {class: "label"}, "3D object prompt (clean-background image first)"),
              promptInput),
            h("label", {class: "field"},
              h("span", {class: "label"}, "3D image model"),
              engineSelect),
            h("div", {class: "field"},
              h("label", {class: "check"},
                matchStyleCheck,
                `Match project image style (${videoCfg.preset || "current"})`),
              h("label", {class: "check"},
                textureCheck,
                "Generate PBR texture (Kandinsky3D-tex)")),
            h("details", {class: "more"},
              h("summary", {class: "small"}, "Or build 3D from an existing image"),
              h("div", {class: "more-body"},
                regionPick ? h("label", {class: "field"},
                  h("span", {class: "label"}, "Source still region (SAM 3.1)"),
                  regionPick) : null,
                h("div", {class: "shot-slot-actions"},
                  row.image ? h("button", {
                    type: "button", class: "btn btn-small",
                    disabled: busy || !state.boot?.gpu,
                    title: state.boot?.gpu ? "Generate 3D GLB from this shot's illustrated still via Kandinsky3D" : "3D generation needs Studio GPU",
                    onclick: () => motionStudio.generateShotModel3d(row.index, {
                      sourceKind: "shot_still",
                      regionId: regionPick?.value || "",
                      withTexture: textureCheck.checked,
                    }),
                  }, "3D from Shot Still") : null,
                  h("button", {
                    type: "button", class: "btn btn-small",
                    disabled: busy || !state.boot?.gpu,
                    title: state.boot?.gpu ? "Pick an existing image from Media Library and convert it to 3D" : "3D generation needs Studio GPU",
                    onclick: () => motionStudio.openMediaModel3dPicker(row.index, {tab: "images"}),
                  }, "3D from Media Image…")))),
            h("div", {class: "shot-slot-placement"},
              h("div", {class: "mini-stage-box", title: `x:${Math.round(rect.x)}% y:${Math.round(rect.y)}% w:${Math.round(rect.w)}% h:${Math.round(rect.h)}%`},
                h("div", {
                  class: `mini-stage-rect ${ready ? "is-ready" : "is-planned"}`,
                  style: {left: `${rect.x}%`, top: `${rect.y}%`, width: `${rect.w}%`, height: `${rect.h}%`, borderRadius: `${Math.min(8, Math.round((rect.radius || 0) / 3))}px`},
                }, ready ? "3D" : "3D?")),
              h("div", {class: "shot-slot-presets"},
                h("span", {class: "label"}, "Position & size"),
                h("div", {class: "seg"}, presets.map((p) => h("button", {
                  type: "button", disabled: busy, "aria-pressed": String(rect.preset === p.id),
                  onclick: () => editShot({index: row.index, model3d: {rect: {preset: p.id, x: p.x, y: p.y, w: p.w, h: p.h, radius: p.radius, fit: p.fit}}}),
                }, p.label.split(" ")[0]))),
                h("div", {class: "shot-slot-xywh"},
                  [["X", "x"], ["Y", "y"], ["W", "w"], ["H", "h"]].map(([lbl, k]) => h("label", {class: "small muted"},
                    lbl,
                    h("input", {
                      type: "number", min: "0", max: "100", step: "2", value: String(Math.round(rect[k] ?? 0)), disabled: busy,
                      onchange: (e) => editShot({index: row.index, model3d: {rect: {...rect, preset: "custom", [k]: Number(e.target.value)}}}),
                    })))))),
            h("label", {class: "field"},
              h("span", {class: "label"}, "3D camera motion"),
              h("select", {
                disabled: busy,
                value: motion.preset || "turntable",
                onchange: (e) => editShot({index: row.index, model3d: {motion: {...motion, preset: e.target.value}}}),
              }, motionPresets.map((p) => h("option", {value: p.id, selected: p.id === motion.preset}, p.label)))),
            h("div", {class: "shot-slot-window"},
              h("div", {class: "shot-slot-win-head"},
                h("span", {class: "label"}, "In-shot time frame"),
                h("span", {class: "num small muted"}, `${mStart.toFixed(1)}s – ${mEnd.toFixed(1)}s of ${dur.toFixed(1)}s`)),
              h("div", {class: "shot-slot-win-bar"},
                h("span", {
                  class: `shot-slot-win-fill ${ready ? "is-ready" : "is-planned"}`,
                  style: {left: `${(mStart / dur) * 100}%`, width: `${Math.max(4, ((mEnd - mStart) / dur) * 100)}%`},
                })),
              h("div", {class: "shot-slot-win-inputs"},
                h("label", {class: "small muted"}, "In (s)",
                  h("input", {
                    type: "number", min: "0", max: String(dur), step: "0.1", value: mStart.toFixed(1), disabled: busy,
                    onchange: (e) => editShot({index: row.index, model3d: {window: {...win, start: Number(e.target.value)}}}),
                  })),
                h("label", {class: "small muted"}, "Out (s)",
                  h("input", {
                    type: "number", min: "0.2", max: String(dur), step: "0.1", value: mEnd.toFixed(1), disabled: busy,
                    onchange: (e) => editShot({index: row.index, model3d: {window: {...win, end: Number(e.target.value)}}}),
                  })))),
            (row.mode === "motion" || row.mode === "hybrid") ? h("div", {class: "shot-slot-actions"},
              h("button", {
                type: "button", class: "btn btn-small",
                onclick: () => motionStudio.openMotionStudio(row.index, {tab: "model3d"}),
              }, "Open 3D in Motion Studio")) : null]);
  }

  let lastInspectorShot = -1;
  function renderInspector(rows) {
    const video = state.project.video;
    const box = $("shot-inspector");
    box.hidden = !rows.length;
    if (box.hidden) { stopStudioHfPreview(); studioHfPreview = null; mountStageVideo(null); lastInspectorShot = -1; return; }
    if (!rows[state.shotPick]) state.shotPick = 0;
    const row = rows[state.shotPick];
    const layoutMode = getIllustrateLayout();
    const isStudio = layoutMode === "finetune";
    box.classList?.toggle?.("is-studio", isStudio);
    const prevBodyScroll = row.index === lastInspectorShot ? (box.querySelector?.(".shot-inspector-body")?.scrollTop ?? 0) : 0;
    lastInspectorShot = row.index;
    const mode = row.mode || "image";
    const busy = videoRunning();
    const presets = state.boot.video.effect_presets || {};
    const hfTemplates = state.boot.video?.hyperframe_templates || [];
    const enhancement = video.effect_enhancement?.shots.find((item) => item.index === row.index);
    const regionsById = new Map((enhancement?.regions || []).map((r) => [r.id, r.label]));
    const effectLayers = enhancement?.effects ?? (row.effects || []).map((id) => ({preset: id, mode: "full_frame"}));
    const effectChips = effectLayers.map((layer) => {
      const name = presets[layer.preset]?.label;
      if (!name) return null;
      const rids = layerRegionIds(layer);
      const names = rids.map((id) => regionsById.get(id)).filter(Boolean);
      const modeLabel = layer.mode && layer.mode !== "full_frame"
        ? `${layer.mode[0].toUpperCase()}${layer.mode.slice(1)}${names.length ? ` ${names.join(" + ")}` : ""}`
        : "";
      return modeLabel ? `${name} · ${modeLabel}` : name;
    }).filter(Boolean);
    const subjects = new Map(state.project.video.plan.subjects.map((item) => [item.key, item]));
    const step = (by) => pickShot(Math.min(rows.length - 1, Math.max(0, row.index + by)));
    const draw = {drawn: "Draw this shot again", changed: "Redraw with the new prompt", todo: "Draw this shot"}[row.status];
    const modeChoices = state.boot.video?.shot_modes || [
      {id: "image", label: "Image + VFX"},
      {id: "motion", label: "HyperFrame"},
      {id: "hybrid", label: "Hybrid"},
    ];
    const resultLines = state.project.result?.lines || [];
    const spokenLines = resultLines
      .map((line, index) => ({line, index}))
      .filter(({line}) => line.start < row.end && line.end > row.start);
    const spokenLimit = 2;
    const spokenBox = spokenLines.length ? h("div", {class: "shot-spoken-box"},
      h("span", {class: "label"}, `Spoken during this shot (${spokenLines.length})`),
      h("div", {class: "shot-spoken-list"},
        spokenLines.slice(0, spokenLimit).map(({line, index}) => h("div", {class: "shot-spoken-item"},
          h("button", {
            type: "button", class: "shot-spoken-btn",
            title: `Open Line ${index + 1} in Speech tracks`,
            onclick: () => openLine(index),
          },
            h("i", {style: {background: toneColor(speakerTone(line.speaker))}}),
            h("strong", {}, line.speaker),
            h("span", {class: "shot-spoken-text"}, line.text)),
          h("button", {
            type: "button", class: "btn-link-tiny",
            title: `View Line ${index + 1} in Script`,
            onclick: () => jumpToScript("line", index),
          }, "Script")))),
      spokenLines.length > spokenLimit ? h("span", {class: "muted small"}, `+ ${spokenLines.length - spokenLimit} more line${spokenLines.length - spokenLimit === 1 ? "" : "s"}`) : null) : null;
    const hfTemplateSelect = h("select", {
      disabled: busy,
      "aria-label": "HyperFrame template",
      value: row.hyperframe?.template_id || (mode === "hybrid" ? "callout_lower_third" : "split_chart_video"),
      onchange: (e) => {
        const tpl = hfTemplates.find((t) => t.id === e.target.value);
        if (!tpl) return;
        editShot({
          index: row.index,
          hyperframe: {
            template_id: tpl.id,
            custom: false,
            content_hash: "",
            alpha: mode === "hybrid" ? true : tpl.alpha,
            params: {...tpl.default_params},
          },
        });
      },
    }, hfTemplates.map((t) => h("option", {value: t.id, selected: t.id === row.hyperframe?.template_id}, t.name)));
    const hfCard = (mode === "motion" || mode === "hybrid") ? h("div", {class: "shot-hf-card"},
      h("div", {class: "shot-slot-head"},
        h("strong", {}, mode === "hybrid" ? "HyperFrame Overlay (Alpha)" : "HyperFrame Composition"),
        h("span", {class: "muted small"}, `v${row.hyperframe?.revision || 1}${row.hyperframe?.custom ? " · custom" : ""}`)),
      mode === "hybrid"
        ? h("div", {class: "shot-hf-row"},
            hfTemplateSelect,
            h("input", {
              type: "text",
              value: row.hyperframe?.brief || "",
              disabled: busy,
              "aria-label": "Animation brief",
              placeholder: "Animation brief…",
              title: "Describe the animation, callouts, or data graphics for this shot…",
              onchange: (e) => editShot({index: row.index, hyperframe: {brief: e.target.value}}),
            }))
        : [
            h("label", {class: "field"},
              h("span", {class: "label"}, "Template"),
              hfTemplateSelect),
            h("label", {class: "field"},
              h("span", {class: "label"}, "Animation brief"),
              h("textarea", {
                rows: 2, value: row.hyperframe?.brief || "", disabled: busy,
                placeholder: "Describe the animation, callouts, or data graphics for this shot…",
                onchange: (e) => editShot({index: row.index, hyperframe: {brief: e.target.value}}),
              })),
          ],
      h("div", {class: "shot-slot-actions"},
        mode !== "motion" ? h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => motionStudio.openMotionStudio(row.index, {tab: "params"})}, "Motion Studio") : null,
        h("button", {type: "button", class: "btn btn-small", onclick: () => motionStudio.openMotionStudio(row.index, {tab: "ai"})}, "AI Direct"),
        h("button", {type: "button", class: "btn btn-small", onclick: () => motionStudio.openMotionStudio(row.index, {tab: "source"})}, "Source"))) : null;

    const transitionField = h("div", {class: "field"}, h("span", {class: "label"}, "Comes in with"),
      h("div", {class: "seg", role: "group", "aria-label": "Transition"}, (
        state.boot.video?.transitions?.map((t) => t.label)
        || ["Cut", "Dissolve", "Depth dissolve", "Rack dissolve", "Whip pan"]
      ).map((name) => h("button", {
        type: "button", "aria-pressed": String(row.transition === name), disabled: busy || (row.index === 0 && name !== "Cut"),
        onclick: () => row.transition !== name && editShot({index: row.index, transition: name})}, name))));

    const subjectsField = mode !== "motion" && row.subjects.length ? h("div", {class: "field"}, h("span", {class: "label"}, "Shows"),
      h("div", {class: "shot-subjects"}, row.subjects.map((key) => h("button", {
        type: "button", class: "chip chip-quiet", onclick: () => {
          state.focusSubject = key;
          state.illustrateView = "looks";
          renderIllustrate();
          const card = $("illustrate-main")?.querySelector?.(`[data-subject="${CSS?.escape ? CSS.escape(key) : key}"]`);
          card?.scrollIntoView?.({behavior: "smooth", block: "center"});
        },
        title: subjects.get(key)?.anchor || ""}, key)))) : null;

    const tabItems = [
      ["prompt", "Prompt & Story", null],
      ["video", "Video & 3D", (row.video?.enabled || row.model3d?.enabled)
        ? ((isVideoReady(row) || isModel3dReady(row)) ? "Ready" : "Planned")
        : null],
      ["vfx", "VFX & Masks", effectChips.length || enhancement?.regions?.length ? `${effectChips.length || enhancement.regions.length}` : null],
    ];
    const tabsBar = h("div", {class: "tabs shot-inspector-tabs", role: "tablist", "aria-label": "Shot inspector sections"},
      tabItems.map(([id, label, badge]) => h("button", {
        type: "button",
        role: "tab",
        id: `shot-tab-${id}`,
        "aria-controls": `shot-panel-${id}`,
        "aria-selected": String(shotInspectorTab === id),
        tabindex: shotInspectorTab === id ? 0 : -1,
        onclick: () => {
          if (shotInspectorTab === id) return;
          shotInspectorTab = id;
          renderInspector(rows);
        },
      }, label, badge ? h("span", {class: "shot-tab-badge"}, badge) : null)));

    const promptPanel = [
      h("div", {class: "field"},
        h("span", {class: "label"}, "Visual mode"),
        h("div", {class: "seg seg-fill", role: "group", "aria-label": "Shot visual mode"},
          modeChoices.map((item) => h("button", {
            type: "button",
            "aria-pressed": String(mode === item.id),
            disabled: busy,
            onclick: () => mode !== item.id && editShot({index: row.index, mode: item.id}),
          }, item.label)))),
      h("div", {class: "field"}, h("span", {class: "label"}, "Story beat"), h("span", {class: "shot-inspector-beat"}, row.beat)),
      !isStudio ? spokenBox : null,
      hfCard,
      mode !== "motion" ? [
        h("label", {class: "field"}, h("span", {class: "label"}, "Image prompt"),
          h("textarea", {
            rows: mode === "hybrid" ? 2 : 3,
            value: row.prompt,
            disabled: busy,
            title: mode === "hybrid" ? "@name brings in a character, prop or place as Characters & places describes it." : undefined,
            onchange: (event) => editShot({index: row.index, prompt: event.target.value}),
          }),
          mode === "hybrid" ? null : h("span", {class: "muted small"}, "@name brings in a character, prop or place as Characters & places describes it.")),
        subjectsField,
      ] : null,
      transitionField,
    ];

    const videoPanel = [renderVideoSlotCard(row, busy), renderModel3dSlotCard(row, busy, enhancement)];

    const regionCount = enhancement?.regions?.length || 0;
    const stillShot = findStillShot(video.stills?.shots, row);
    const vfxPanel = mode === "motion"
      ? [h("p", {class: "muted small"}, "HyperFrame shots render animated graphics directly without still-image VFX layers.")]
      : [
          h("div", {class: "shot-vfx-stats"},
            h("div", {class: "overview-stat"}, h("strong", {}, String(effectChips.length)), h("span", {}, "VFX layers")),
            h("div", {class: "overview-stat"}, h("strong", {}, String(regionCount)), h("span", {}, "Region masks")),
            h("div", {class: "overview-stat"}, h("strong", {}, stillShot?.depth_url ? "Ready" : "Missing"), h("span", {}, "Depth map"))),
          h("button", {type: "button", id: "shot-effects", class: "effect-summary", "aria-haspopup": "dialog",
            "aria-controls": enhancement?.segmented || enhancement?.proposal ? "effect-pass-dialog" : "effects-dialog", disabled: busy,
            onclick: () => {
              if (enhancement?.segmented || enhancement?.proposal) { effectPass.open(enhancement); return; }
              launchQuickPicker(row, enhancement);
            }},
            h("span", {class: "effect-summary-head"},
              h("strong", {}, "Visual effects", effectChips.length > 1 ? h("span", {class: "muted small"}, ` · ${effectChips.length} layers`) : null,
                enhancement?.proposal ? h("span", {class: "chip"}, "Suggestion") : null),
              h("span", {class: "drawn-chip-edit"}, "Edit")),
            h("span", {class: "effect-summary-chips"}, effectChips.length
              ? effectChips.map((label) => h("span", {class: "chip"}, label))
              : h("span", {class: "muted small"}, "No effects selected"))),
          regionCount ? h("div", {class: "shot-mask-chips"},
            h("span", {class: "label"}, "Segmented regions"),
            h("div", {class: "pass-seg-list"}, (enhancement?.regions || []).map((reg) => h("span", {
              class: "pass-seg-chip",
              style: {"--seg-color": reg.color || "var(--accent)"},
            }, h("span", {class: "pass-seg-dot"}), h("span", {class: "pass-seg-text"}, reg.label || reg.id))))) : null,
          h("div", {class: "inspector-actions"},
            h("button", {
              type: "button", class: "btn btn-small btn-primary", disabled: busy,
              onclick: () => effectPass.open(enhancement),
            }, "Open Enhance VFX Studio")),
        ];

    const allTabPanels = [
      h("div", {class: "shot-tab-panel", id: "shot-panel-prompt", role: "tabpanel", "aria-labelledby": "shot-tab-prompt", hidden: shotInspectorTab !== "prompt"}, ...promptPanel),
      h("div", {class: "shot-tab-panel", id: "shot-panel-video", role: "tabpanel", "aria-labelledby": "shot-tab-video", hidden: shotInspectorTab !== "video"}, ...videoPanel),
      h("div", {class: "shot-tab-panel", id: "shot-panel-vfx", role: "tabpanel", "aria-labelledby": "shot-tab-vfx", hidden: shotInspectorTab !== "vfx"}, ...vfxPanel),
    ];

    const headEl = h("div", {class: "inspector-head shot-inspector-head"},
      h("div", {class: "shot-inspector-title-row"},
        h("h2", {}, `Shot ${row.index + 1}`),
        h("span", {class: "num muted small"}, video.timing_pending ? "Timing after speech" : `${clock(row.start)}–${clock(row.end)}`),
        h("span", {class: "shot-inspector-nav"},
          h("button", {type: "button", class: "btn btn-icon", "aria-label": "Previous shot", disabled: row.index === 0, onclick: () => step(-1)}, "‹"),
          h("button", {type: "button", class: "btn btn-icon", "aria-label": "Next shot", disabled: row.index === rows.length - 1, onclick: () => step(1)}, "›"))),
      h("div", {class: "shot-inspector-badges"},
        modeChip(row),
        video.protected_shots?.includes(row.shot_id) ? h("span",{class:"chip"},"Protected") : null,
        mode === "motion" ? null : statusChip(row.status)));

    const footEl = h("div", {class: "shot-inspector-foot"},
      state.project.result ? h("button", {
        type: "button", class: "btn",
        title: `Jump to Shot ${row.index + 1} on Stage`,
        onclick: () => focusTimelineShot(row.index),
      }, "Stage") : null,
      mode === "motion"
        ? h("button", {type: "button", class: "btn btn-primary", disabled: busy,
                       onclick: () => motionStudio.openMotionStudio(row.index, {tab: "video"})}, "Open Motion Studio")
        : h("button", {type: "button", class: "btn btn-primary", disabled: busy || !canDraw() || (video.timing_pending && !state.project.result && !isApiEngine(video.engine)),
                       onclick: () => drawImages([row.index])}, draw));

    if (isStudio) {
      const portrait = (video.stills?.orientation || video.orientation) === "portrait";
      const controlsHost = h("div", {class: "shot-studio-controls-host", id: "shot-studio-controls-host"});
      const stageHost = h("div", {class: "shot-studio-stage-host", id: "shot-studio-stage-host"});
      const playerNow = getPlayer?.();
      const isPlayingThisShot = Boolean(singleShotPlayback && singleShotPlayback.index === row.index && playerNow && !playerNow.paused);
      const studioStage = h("div", {class: "card shot-studio-stage"},
        h("div", {class: "shot-studio-stage-head"},
          controlsHost,
          state.project.result ? h("button", {
            type: "button",
            id: "shot-studio-play-btn",
            class: "btn btn-small",
            title: "Play only this shot and pause at its end",
            onclick: () => {
              const p = getPlayer?.();
              if (singleShotPlayback && singleShotPlayback.index === row.index && p && !p.paused) {
                singleShotPlayback = null;
                playback?.pause?.();
                updateStudioPlayButton();
                return;
              }
              const cur = Number(p?.currentTime) || 0;
              const start = shotStartTime(state.project?.video?.stills?.shots, row);
              const startAt = (cur > start + 0.05 && cur < row.end - 0.15) ? cur : start;
              singleShotPlayback = {index: row.index, start, end: row.end};
              seek(startAt, true);
              updateStudioPlayButton();
            },
          }, isPlayingThisShot ? "Pause" : "Play shot") : null),
        h("div", {class: "shot-studio-canvas"}, stageHost),
        spokenBox);

      const studioDock = h("div", {class: "card shot-studio-dock"},
        headEl,
        tabsBar,
        h("div", {class: "shot-inspector-body"}, ...allTabPanels),
        footEl);

      box.replaceChildren(studioStage, studioDock);
      stopStudioHfPreview();
      studioHfPreview = null;
      const mounted = Boolean(state.project.result && mountStageVideo({stageHost, controlsHost}));
      if (!mounted) {
        const hasHfPreview = Boolean((row.mode === "motion" || row.mode === "hybrid") && row.hyperframe_url);
        if (hasHfPreview) {
          const previewDur = video.timing_pending
            ? 6.0
            : Math.max(0.4, (Number(row.end) || 6.0) - (Number(row.start) || 0));
          const sep = row.hyperframe_url.includes("?") ? "&" : "?";
          const hfSrc = `${row.hyperframe_url}${sep}authoring=0`;
          const iframe = h("iframe", {
            class: "shot-studio-hf-iframe",
            sandbox: "allow-scripts allow-same-origin",
            allow: "autoplay",
            allowtransparency: "true",
            title: `HyperFrame preview for Shot ${row.index + 1}`,
          });
          const playBtn = h("button", {
            type: "button",
            class: "btn btn-small btn-primary shot-studio-hf-play",
            onclick: () => {
              if (!studioHfPreview) return;
              if (studioHfPreview.playing) stopStudioHfPreview();
              else startStudioHfPreview(studioHfPreview);
            },
          }, "Play");
          const scrubber = h("input", {
            type: "range",
            class: "shot-studio-hf-scrubber",
            min: "0",
            max: String(previewDur),
            step: "0.02",
            value: "0",
            "aria-label": "Preview HyperFrame timeline",
            oninput: (e) => {
              if (!studioHfPreview) return;
              if (studioHfPreview.playing) stopStudioHfPreview();
              seekStudioHfPreview(studioHfPreview, Number(e.target.value), false);
            },
          });
          const readout = h("span", {class: "muted small num shot-studio-hf-clock"}, `0.00s / ${previewDur.toFixed(2)}s`);
          const preview = {
            rafId: 0,
            playing: false,
            time: 0,
            duration: previewDur,
            lastTick: 0,
            iframe,
            playBtn,
            scrubber,
            readout,
          };
          studioHfPreview = preview;
          iframe.onload = () => {
            if (studioHfPreview !== preview) return;
            seekStudioHfPreview(preview, 0, false);
            if (!prefersReducedMotion()) startStudioHfPreview(preview);
          };
          iframe.src = hfSrc;
          controlsHost.replaceChildren(
            h("span", {class: "muted small num studio-shot-counter"},
              `Shot ${row.index + 1} / ${rows.length}`,
              video.timing_pending ? " · Preview" : ` · ${clock(row.start)}–${clock(row.end)}`),
            playBtn,
            scrubber,
            readout);
          const baseLayer = row.mode === "hybrid"
            ? (row.image
                ? h("img", {src: row.image, alt: row.beat || `Shot ${row.index + 1}`})
                : h("div", {class: "shot-studio-empty"}, h("strong", {}, "Not drawn yet"), h("span", {class: "small"}, row.beat)))
            : null;
          stageHost.replaceChildren(h("div", {class: `shot-studio-frame${portrait ? " is-portrait" : ""}`},
            baseLayer,
            iframe));
        } else {
          controlsHost.replaceChildren(h("span", {class: "muted small num studio-shot-counter"},
            `Shot ${row.index + 1} / ${rows.length}`,
            video.timing_pending ? "" : ` · ${clock(row.start)}–${clock(row.end)}`));
          stageHost.replaceChildren(h("div", {class: `shot-studio-frame${portrait ? " is-portrait" : ""}`},
            row.mode === "motion"
              ? h("div", {class: "shot-studio-motion-placeholder"},
                  h("span", {class: "shot-hf-badge"}, "HYPERFRAME"),
                  h("strong", {}, row.hyperframe?.template_id || "Motion composition"),
                  h("span", {class: "muted small"}, row.hyperframe?.brief || row.beat))
              : (row.image
                  ? h("img", {src: row.image, alt: row.beat || `Shot ${row.index + 1}`})
                  : h("div", {class: "shot-studio-empty"}, h("strong", {}, "Not drawn yet"), h("span", {class: "small"}, row.beat)))));
        }
      } else {
        if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => sync?.());
        else sync?.();
      }
      updateStudioPlayButton();
    } else {
      stopStudioHfPreview();
      studioHfPreview = null;
      mountStageVideo(null);
      box.replaceChildren(
        headEl,
        tabsBar,
        h("div", {class: "shot-inspector-body"}, ...allTabPanels),
        footEl);
    }
    const nextBody = box.querySelector?.(".shot-inspector-body");
    if (nextBody && prevBodyScroll > 0) nextBody.scrollTop = prevBodyScroll;
  }

  function pickStyle(name) {
    const style = state.boot.video.styles[name];
    // By text, so a project on a preset's earlier wording moves to the current one.
    if (style && style !== state.project.video.style) {
      state.project.video.style = style;
      state.project.video.preset = name;
      renderSettings({patch: true});
      saveVideo({video_style: style});
    }
  }

  const engineLabel = (video) => state.boot.video.engines.find((engine) => engine.id === video.engine)?.label || "this model";

  /** A preset's preview with this image model, or a placeholder (with Draw preview in the picker). */
  function styleThumb(video, name, {draw = false, busy = false} = {}) {
    const url = video.previews?.[name];
    if (url) return h("span", {class: "style-thumb"}, h("img", {src: url, alt: "", loading: "lazy"}));
    const text = state.boot.video.styles[name] ? "No preview yet" : "Your own art direction";
    return h("span", {class: "style-thumb style-thumb-empty"}, h("span", {}, text),
      draw ? h("button", {type: "button", class: "btn btn-small", disabled: busy || !canDraw(),
                          title: `Draw this preset's sample scene with ${engineLabel(video)}`,
                          onclick: (event) => { event.stopPropagation(); drawPreviews([name]); }}, "Draw preview") : null);
  }

  const minimum = (limit) => `at least ${plural(limit, "shot")}`;
  const FRAMES = {landscape: "Landscape 16:9", portrait: "Portrait 9:16"};

  /** Update the open How it's drawn dialog in-place for lightweight setting changes (style, frame,
   *  export resolution, continuity) without tearing down the 16+ style cards and preview images. */
  function updateDrawingInPlace() {
    const dialog = $("style-dialog");
    const boot = state.boot.video;
    const video = state.project?.video;
    if (!dialog?.open || !video) return false;
    const cards = dialog.querySelectorAll(".style-card[data-preset]");
    if (!cards.length) return false;
    for (const card of cards) {
      const selected = card.dataset.preset === video.preset;
      if (selected) card.setAttribute("aria-current", "true");
      else card.removeAttribute("aria-current");
      const pick = card.querySelector(".style-pick");
      if (pick) pick.setAttribute("aria-pressed", String(selected));
      const label = card.querySelector(".style-name");
      if (label) {
        const chip = label.querySelector(".chip");
        if (selected && !chip) label.append(h("span", {class: "chip"}, "Current"));
        else if (!selected && chip) chip.remove();
      }
    }
    for (const button of dialog.querySelectorAll("[data-orientation]")) {
      button.setAttribute("aria-pressed", String(button.dataset.orientation === video.orientation));
    }
    for (const button of dialog.querySelectorAll("[data-export-resolution]")) {
      button.setAttribute("aria-pressed", String(button.dataset.exportResolution === (video.export_resolution || "720p")));
    }
    const continuity = dialog.querySelector("[data-continuity]");
    if (continuity) continuity.checked = Boolean(video.continuity);
    const m3dEngine = dialog.querySelector("[data-model3d-engine]");
    if (m3dEngine && document.activeElement !== m3dEngine) {
      m3dEngine.value = video.model3d_engine || "";
      const defaultOpt = m3dEngine.querySelector('option[value=""]');
      if (defaultOpt) defaultOpt.textContent = `Same as draw shots (${engineLabel(video)})`;
    }
    const artDetails = dialog.querySelector(".art-direction-more");
    if (artDetails) {
      const custom = video.preset === boot.custom_style;
      const summary = artDetails.querySelector("summary");
      if (summary) summary.textContent = custom ? "Art direction · Custom" : "Art direction";
      if (custom) artDetails.open = true;
      const textarea = artDetails.querySelector("textarea");
      if (textarea && document.activeElement !== textarea && textarea.value !== video.style) {
        textarea.value = video.style;
      }
    }
    return true;
  }

  /** How it's drawn, at the start of the bottom bar on Illustrate so it's always at hand: the style
   *  with its preview and the other settings in a line. It opens the window with every control. */
  function renderSettings({patch = false} = {}) {
    const chip = $("drawn-chip");
    const boot = state.boot.video;
    const video = state.project.video;
    if ($("style-dialog").open) {
      if (!patch || !updateDrawingInPlace()) renderDrawing();
    }
    chip.onclick = openDrawing;
    chip.title = `${boot.style_uses[video.preset] || "Your own art direction"}. Characters ${video.continuity ? "kept consistent" : "drawn freely"}. `
      + "Change the style, frame, image model or shots.";
    chip.replaceChildren(styleThumb(video, video.preset),
      h("span", {class: "drawn-chip-text"},
        h("span", {class: "label"}, "How it's drawn"),
        h("strong", {}, video.preset),
        h("span", {class: "muted small"}, `${FRAMES[video.orientation]} · ${minimum(video.limit)} · ${engineLabel(video)}`)),
      h("span", {class: "drawn-chip-edit"}, "Edit"));
    const badges = $("illustrate-mode-badges");
    if (badges) {
      const rows = rowsOf();
      const drawn = rows.filter((r) => r.status === "drawn").length;
      const missing = needsDrawing(rows);
      const vSlots = enabledVideoCount(rows);
      badges.replaceChildren(...[
        h("span", {class: "overview-badge", "data-state": rows.length && missing === 0 ? "ready" : "needs"},
          rows.length ? `Drawn ${drawn}/${rows.length}` : "No shots"),
        missing > 0 ? h("span", {class: "overview-badge", "data-state": "needs"}, `${missing} to draw`) : null,
        vSlots > 0 ? h("span", {class: "overview-badge"}, `${vSlots} video slot${vSlots === 1 ? "" : "s"}`) : null,
      ].filter(Boolean));
    }
  }

  function transientAction(idleLabel, pendingLabel, doneLabel, action, disabledWhen = () => false) {
    let phase = "idle";
    let timer = null;
    const label = () => phase === "pending" ? pendingLabel : phase === "done" ? doneLabel : idleLabel;
    return (dialog, className) => h("button", {
      type: "button",
      class: `btn btn-small ${className}`,
      disabled: disabledWhen() || phase === "pending",
      onclick: async (event) => {
        const button = event.currentTarget;
        phase = "pending";
        button.disabled = true;
        button.textContent = pendingLabel;
        const ok = await action();
        clearTimeout(timer);
        phase = ok ? "done" : "idle";
        const live = dialog.querySelector(`.${className}`) || button;
        live.disabled = disabledWhen();
        live.textContent = label();
        if (ok) {
          timer = setTimeout(() => {
            phase = "idle";
            const current = dialog.querySelector(`.${className}`);
            if (current) current.textContent = idleLabel;
          }, 2000);
        }
      },
    }, label());
  }

  const copyPromptButton = transientAction(
    "Copy full planner prompt", "Copying…", "Copied ✓", copyPlannerPrompt,
  );
  const applyPlanButton = transientAction(
    "Apply pasted plan", "Applying…", "Applied ✓", applyPlannerReply, () => videoRunning(),
  );

  function openDrawing() {
    renderDrawing(true);
    $("style-dialog").showModal();
  }

  /** The How it's drawn window: the image model, shots and consistency, every style by use with its
   *  preview for the model, the art direction, and planning (here or with another chat model).
   *  Picking a style keeps the window open; presets without a preview can be drawn here. */
  function renderDrawing(force = false) {
    const dialog = $("style-dialog");
    const boot = state.boot.video;
    const video = state.project?.video;
    if (!video) return;
    // Typing or adjusting a control: redraw when it's left instead of losing the interaction.
    if (!force && dialog.contains(document.activeElement) && document.activeElement.matches("textarea, input[type=text], input[type=range], select")) return;
    const busy = videoRunning();
    const drawing = videoRunning("preview");
    const dialogRunning = drawing;
    const previews = video.previews || {};
    const missing = Object.keys(boot.styles).filter((name) => !previews[name]).length;
    const rows = rowsOf();
    const status = dialogRunning ? state.videoRun.status : busy ? "Wait for the current planning, drawing or saving to finish." :
      "Style and frame apply when drawing, to the same shot plan; Minimum shots applies when planning.";
    const later = () => setTimeout(() => renderDrawing(), 0);
    const limitCount = h("span", {class: "num small"}, video.limit);
    const body = dialog.querySelector(".style-body");
    const scroll = body?.scrollTop || 0;
    const planDetailsOpen = Boolean(dialog.querySelector(".plan-more")?.open);
    dialog.replaceChildren(
      h("div", {class: "library-head"},
        h("div", {class: "style-head-text"}, h("h2", {id: "style-title"}, "How it's drawn"),
          h("span", {class: "muted small"}, status)),
        dialogRunning ? h("button", {type: "button", class: "btn btn-small", onclick: interruptVideo}, "Interrupt") : null,
        h("button", {type: "button", class: "btn btn-icon", "aria-label": "Close", onclick: () => dialog.close()}, "×")),
      h("div", {class: "style-body"},
        h("section", {class: "drawn-basics", "aria-label": "Model and shots"},
          videoField("Image model", h("select", {disabled: busy, onchange: (event) => saveVideo({video_engine: event.target.value})},
            boot.engines.map((engine) => h("option", {value: engine.id, selected: engine.id === video.engine}, engine.label))),
            "Draws with the Image tab's settings for that model."),
          videoField("3D object image model", h("select", {
            disabled: busy,
            "data-model3d-engine": "true",
            value: video.model3d_engine || "",
            onchange: (event) => {
              state.project.video.model3d_engine = event.target.value;
              saveVideo({video_model3d_engine: event.target.value});
            },
          },
            h("option", {value: "", selected: !video.model3d_engine}, `Same as draw shots (${engineLabel(video)})`),
            boot.engines.map((engine) => h("option", {value: engine.id, selected: engine.id === video.model3d_engine}, engine.label))),
            "Image model used to generate the clean-background reference image before 3D conversion. Defaults to Image model above."),
          h("div", {class: "field"}, h("span", {class: "label"}, "Frame"),
            h("div", {class: "seg", role: "group", "aria-label": "Frame"}, Object.entries(FRAMES).map(([id, label]) => h("button", {
              type: "button", "data-orientation": id, "aria-pressed": String(video.orientation === id), disabled: busy,
              onclick: () => {
                if (state.project.video.orientation === id) return;
                state.project.video.orientation = id;
                renderSettings({patch: true});
                saveVideo({video_orientation: id});
              }}, label))),
            h("span", {class: "muted small"}, "Wide for screens and slides, tall for phones. Drawn shots redraw in the new frame.")),
          h("div", {class: "field"}, h("span", {class: "label"}, "Export resolution"),
            h("div", {class: "seg", role: "group", "aria-label": "Export resolution"}, [["720p", "720p (fast)"], ["1080p", "1080p (HD)"]].map(([id, label]) => h("button", {
              type: "button", "data-export-resolution": id, "aria-pressed": String((video.export_resolution || "720p") === id), disabled: busy,
              onclick: () => {
                if ((state.project.video.export_resolution || "720p") === id) return;
                state.project.video.export_resolution = id;
                renderSettings({patch: true});
                saveVideo({video_export_resolution: id});
              }}, label))),
            h("span", {class: "muted small"}, "Resolution used when clicking Save to Media.")),
          videoField("Minimum shots", h("span", {class: "range-row"},
            h("input", {type: "range", min: boot.limits[0], max: boot.limits[1], step: 1, value: video.limit, disabled: busy,
                        oninput: (event) => { limitCount.textContent = event.target.value; },
                        onchange: (event) => saveVideo({video_limit: Number(event.target.value)})}), limitCount),
            "A floor: the planner adds images where the story needs them, up to one per 2 seconds."),
          h("div", {class: "field"}, h("span", {class: "label"}, "Characters"),
            h("label", {class: "check"}, h("input", {type: "checkbox", "data-continuity": "true", checked: video.continuity, disabled: busy,
              onchange: (event) => {
                state.project.video.continuity = event.target.checked;
                renderSettings({patch: true});
                saveVideo({video_continuity: event.target.checked});
              }}), "Keep characters consistent"),
            h("span", {class: "muted small"}, "Draws each character's portrait first and matches every shot to it."))),
        (boot.story_profiles?.length ? h("section", {class: "story-profile-section", "aria-label": "Storytelling mix and HyperFrames"},
          h("div", {class: "style-section-head"},
            h("div", {class: "style-head-text"},
              h("h3", {}, "Storytelling mix & HyperFrames"),
              h("span", {class: "muted small"}, "Choose how the shot planner mixes Image + VFX, HyperFrame motion graphics, Hybrid overlays, and planned video slots."))),
          h("div", {class: "profile-grid"},
            boot.story_profiles.map((prof) => h("button", {
              type: "button",
              class: "profile-card",
              "data-story-profile": prof.id,
              "aria-pressed": String((video.story_profile || "story") === prof.id),
              disabled: busy,
              onclick: () => {
                state.project.video.story_profile = prof.id;
                saveVideo({video_story_profile: prof.id});
                renderDrawing(true);
              },
            },
              h("strong", {}, prof.label),
              h("span", {class: "profile-mix small"}, prof.mix),
              h("span", {class: "muted small"}, prof.summary)))),
          boot.planned_video_policies?.length ? videoField(
            "Planned video policy",
            h("select", {
              disabled: busy,
              value: video.planned_video_policy || "placeholders",
              onchange: (e) => {
                state.project.video.planned_video_policy = e.target.value;
                saveVideo({video_planned_policy: e.target.value});
              },
            }, boot.planned_video_policies.map((pol) => h("option", {
              value: pol.id, selected: pol.id === (video.planned_video_policy || "placeholders"),
            }, pol.label))),
            "Unfilled video placeholders always hide cleanly in runtime playback and video export.",
          ) : null,
          h("div", {class: "field"},
            h("span", {class: "label"}, "Video clip generation"),
            (() => {
              const hb = video.h3_backend;
              const choices = hb?.choices || boot.h3_backend_choices || [
                {label: "Auto", value: "auto"},
                {label: "Tela", value: "tela"},
                {label: "ComfyUI", value: "comfyui"},
              ];
              const curMode = hb?.mode || "auto";
              const caps = hb?.capabilities || boot.tela_capabilities;
              const pillText = hb?.blocked
                ? "⚠ Tela blocked"
                : hb?.active_backend === "tela"
                  ? "⚡ Tela C++ sidecar"
                  : "🧩 ComfyUI";
              return h("div", {class: "ss-h3-backend-box"},
                h("div", {class: "ss-h3-backend-head"},
                  h("span", {class: "small muted"}, "MiniMax H3 backend"),
                  h("div", {class: "seg", role: "group", "aria-label": "MiniMax H3 execution backend"},
                    choices.map((opt) => h("button", {
                      type: "button",
                      disabled: busy,
                      "aria-pressed": String(curMode === opt.value),
                      onclick: () => { if (curMode !== opt.value) setH3Backend(opt.value); },
                    }, opt.label)))),
                hb ? h("div", {class: "ss-h3-backend-status small"},
                  h("span", {class: `shot-pill ${hb.blocked ? "is-warn" : hb.active_backend === "tela" ? "is-video-ready" : ""}`}, pillText),
                  h("span", {class: "muted"}, hb.reason || hb.headline || "")) : null,
                caps ? h("details", {class: "more ss-h3-backend-caps"},
                  h("summary", {class: "small"}, "What Tela supports vs ComfyUI"),
                  h("div", {class: "more-body small muted"},
                    caps.supported ? h("div", {},
                      h("strong", {}, "⚡ Supported on Tela (~2.5×–2.8× faster on RTX PRO 6000)"),
                      h("ul", {}, caps.supported.map((line) => h("li", {}, line)))) : null,
                    caps.comfyui_only ? h("div", {},
                      h("strong", {}, "🧩 Runs on ComfyUI (auto fallback)"),
                      h("ul", {}, caps.comfyui_only.map((line) => h("li", {}, line)))) : null)) : null);
            })(),
            h("label", {class: "check"},
              h("input", {
                type: "checkbox",
                "data-enhance-video-prompt": "true",
                checked: video.enhance_video_prompt !== false,
                disabled: busy,
                onchange: (event) => {
                  state.project.video.enhance_video_prompt = event.target.checked;
                  saveVideo({video_enhance_prompt: event.target.checked});
                },
              }),
              "Enhance video prompts before generating"),
            h("span", {class: "muted small"}, "Uses MiniMax H3's current settings at each slot's target resolution. Optional prompt enhancement expands each slot brief with the MiniMax H3 prompt writer first.")),
          boot.hyperframe_templates?.length ? h("details", {class: "more"},
            h("summary", {}, `HyperFrame templates (${boot.hyperframe_templates.length})`),
            h("div", {class: "hf-template-grid"},
              boot.hyperframe_templates.map((tpl) => h("div", {class: "hf-template-card"},
                h("div", {class: "hf-tpl-top"},
                  h("span", {class: "hf-tpl-dot", style: {background: tpl.accent}}),
                  h("strong", {}, tpl.name),
                  h("span", {class: `shot-pill is-mode-${tpl.default_mode}`}, tpl.alpha ? "Hybrid · Alpha" : "HyperFrame")),
                h("p", {class: "muted small"}, tpl.description),
                rows.length ? h("button", {
                  type: "button", class: "btn btn-small", disabled: busy,
                  onclick: async () => {
                    const targetIdx = Math.min(rows.length - 1, Math.max(0, state.shotPick || 0));
                    await editShot({
                      index: targetIdx,
                      mode: tpl.default_mode,
                      hyperframe: {template_id: tpl.id, custom: false, content_hash: "", alpha: tpl.alpha, params: {...tpl.default_params}},
                    });
                    toast(`Applied ${tpl.name} to Shot ${targetIdx + 1}.`);
                    dialog.close();
                  },
                }, `Apply to Shot ${(state.shotPick || 0) + 1}`) : null)))) : null) : null),
        h("section", {class: "style-section", "aria-labelledby": "style-section-title"},
          h("div", {class: "style-section-head"},
            h("div", {class: "style-head-text"}, h("h3", {id: "style-section-title"}, "Style"),
              h("span", {class: "muted small"}, `${Object.keys(previews).length} of ${Object.keys(boot.styles).length} previewed with ${engineLabel(video)}. Previews are kept per image model for every project.`)),
            missing ? h("button", {type: "button", class: "btn btn-small", disabled: busy || !canDraw(),
                                   title: `Draw each preset without a preview with ${engineLabel(video)}, in one run`,
                                   onclick: () => drawPreviews("missing")}, `Draw ${plural(missing, "missing preview")}`) : null),
          ...boot.style_groups.map((group) => h("section", {class: "style-group"},
            h("h4", {}, group.name),
            h("div", {class: "style-grid"}, group.presets.map((name) => h("div", {class: "style-card", "data-preset": name, "aria-current": name === video.preset ? "true" : null},
              h("button", {type: "button", class: "style-pick", disabled: busy, "aria-pressed": String(name === video.preset),
                           onclick: () => pickStyle(name)},
                h("span", {class: "style-name"}, name, name === video.preset ? h("span", {class: "chip"}, "Current") : null),
                h("span", {class: "muted small"}, boot.style_uses[name])),
              styleThumb(video, name, {draw: true, busy})))))),
          h("details", {class: "more art-direction-more", open: video.preset === boot.custom_style || null},
            h("summary", {}, video.preset === boot.custom_style ? "Art direction · Custom" : "Art direction"),
            h("div", {class: "more-body"},
              h("textarea", {rows: 4, value: video.style, "aria-label": "Art direction", disabled: busy, onblur: later,
                             oninput: (event) => saveVideo({video_style: event.target.value}, {later: true})}),
              h("span", {class: "muted small"}, "The medium and rendering across all shots. A style fills it in; editing it makes the style Custom.")))),
        h("details", {class: "more plan-more", open: planDetailsOpen || null},
          h("summary", {}, "Plan with another chat model"),
          h("div", {class: "more-body"},
            h("p", {class: "muted small"}, "Copy the full planner prompt into any chat model, then paste its JSON reply. It is checked like the built-in planner's."),
            copyPromptButton(dialog, "copy-prompt-btn"),
            h("label", {class: "field"}, h("span", {class: "label"}, "Pasted planner reply"),
              h("textarea", {rows: 4, id: "plan-reply", value: state.planReply || "", onblur: later,
                             oninput: (event) => { state.planReply = event.target.value; },
                             placeholder: '{"characters": {...}, "shots": [...]}'})),
            applyPlanButton(dialog, "apply-plan-btn")))),
      h("div", {class: "drawn-foot"},
        h("span", {class: "muted small"}, rows.length ? `The current plan has ${plural(rows.length, "shot")}.` : "No shot plan for these settings yet."),
        h("span", {class: "spacer"}),
        h("button", {type: "button", class: "btn", onclick: () => dialog.close()}, "Done"),
        h("button", {type: "button", class: rows.length ? "btn" : "btn btn-primary", disabled: busy,
                     title: "Plan the shots with the writer set on Script",
                     onclick: () => { dialog.close(); planShots(); }}, rows.length ? "Plan again" : "Plan shots")));
    dialog.querySelector(".style-body").scrollTop = scroll;
  }

  let lastIllustrateView = null;
  let lastShotFilter = null;
  function renderIllustrate({patch = false} = {}) {
    const screen = $("screen-illustrate");
    const video = state.project.video;
    if (state.screen !== "illustrate" || !video) return;
    // Leave the step alone while one of its fields or selects is being interacted with.
    if (screen.contains(document.activeElement) && document.activeElement.matches("input[type=text], input[type=range], textarea, select")) return;
    const main = $("illustrate-main");
    const plan = video.plan;
    const rows = plan.rows;
    const warnings = plan.subjects.filter((item) => item.conflicts?.length).length;
    const looks = state.illustrateView === "looks";
    const nextView = looks ? "looks" : "shots";
    const nextFilter = state.shotFilter || "all";
    const prevScroller = looks ? main.querySelector?.(".looks") : $("shot-list");
    const shouldPreserveScroll = nextView === lastIllustrateView && (looks || nextFilter === lastShotFilter);
    const prevScrollTop = shouldPreserveScroll && prevScroller ? prevScroller.scrollTop : 0;
    lastIllustrateView = nextView;
    lastShotFilter = nextFilter;
    const views = h("div", {class: "seg", role: "group", "aria-label": "Illustrate view"},
      h("button", {type: "button", "aria-pressed": String(!looks), onclick: () => { state.illustrateView = "shots"; renderIllustrate(); }},
        rows.length ? `Shot plan · ${rows.length}` : "Shot plan"),
      h("button", {type: "button", "aria-pressed": String(looks), onclick: () => { state.illustrateView = "looks"; renderIllustrate(); }},
        "Characters & places", warnings ? h("span", {class: "count-badge", title: "Looks that disagree with a Cast voice"}, warnings) : null));
    const [filter, body] = looks ? [null, renderLooks()] : renderShotList(rows);
    main.setAttribute("aria-label", looks ? "Characters and places" : "Shot plan");
    main.replaceChildren(h("div", {class: "card-head"}, views, filter, h("span", {class: "spacer"}),
      !looks && video.effect_enhancement?.shots.length ? h("button", {type: "button", class: "btn btn-small",
        "aria-haspopup": "dialog", "aria-controls": "effect-pass-dialog",
        onclick: () => effectPass.open()}, "Enhance VFX") : null,
      looks ? h("span", {class: "muted small"}, "Drawn once as references; shots that mention one match it.")
        : (rows.length ? h("details", {class: "menu shot-batch-menu"},
            h("summary", {class: "btn btn-small"}, "Batch redraw ▾"),
            h("div", {class: "menu-items"},
              enabledVideoCount(rows) ? h("button", {
                type: "button",
                disabled: videoRunning() || !state.boot?.gpu,
                title: state.boot?.gpu
                  ? "Generate every enabled shot video slot from scratch with MiniMax H3"
                  : "Video generation needs Studio GPU",
                onclick: () => generateVideos("all"),
              }, "Generate every video again") : null,
              plannedModel3dCount(rows) ? h("button", {
                type: "button",
                disabled: videoRunning() || !state.boot?.gpu,
                title: state.boot?.gpu
                  ? "Generate clean-background images and 3D GLBs for planned 3D object slots"
                  : "3D generation needs Studio GPU",
                onclick: () => generateModels3d("missing"),
              }, `Generate ${plural(plannedModel3dCount(rows), "missing 3D object")}`) : null,
              enabledModel3dCount(rows) ? h("button", {
                type: "button",
                disabled: videoRunning() || !state.boot?.gpu,
                title: state.boot?.gpu
                  ? "Regenerate every enabled 3D object slot from its text prompt via Kandinsky3D"
                  : "3D generation needs Studio GPU",
                onclick: () => generateModels3d("all"),
              }, "Generate every 3D object again") : null,
              h("button", {type: "button", disabled: videoRunning() || !canDraw() || (!state.project.result && !isApiEngine(video.engine)),
                title: "Draw every shot from scratch, with new portraits", onclick: () => drawImages("all")}, "Draw every shot again"))) : null)), body);
    const nextScroller = looks ? main.querySelector?.(".looks") : $("shot-list");
    if (nextScroller && prevScrollTop > 0) nextScroller.scrollTop = prevScrollTop;
    renderInspector(rows);
    renderSettings({patch});
  }

  /** The action bar on the Illustrate step: plan, draw what needs drawing, or interrupt. */
  function renderIllustrateActions(NO_GPU) {
    const video = state.project.video;
    const title = $("action-title"), detail = $("action-detail");
    const planButton = $("plan-shots"), drawButton = $("draw-shots"), stop = $("video-interrupt");
    const autoVidButton = $("auto-generate-videos");
    detail.classList.remove("error");
    planButton.hidden = drawButton.hidden = stop.hidden = true;
    if (autoVidButton) autoVidButton.hidden = true;
    $("drawn-chip").hidden = !video;
    if (!video) { title.textContent = "Illustrated video isn't available here"; detail.textContent = ""; return; }
    const rows = rowsOf();
    const needs = needsDrawing(rows);
    const plannedVids = plannedVideoCount(rows);
    const run = state.run?.active ? {kind: state.run.stage, status: state.run.status} : state.videoRun;
    const busy = videoRunning();
    planButton.hidden = false;
    planButton.disabled = busy;
    planButton.textContent = videoRunning("plan") ? "Planning…" : rows.length ? "Plan again" : "Plan shots";
    planButton.className = rows.length ? "btn" : "btn btn-primary";
    if (autoVidButton) {
      const hb = video.h3_backend;
      const backendBlocked = Boolean(hb?.blocked);
      const engineTag = hb?.active_backend === "tela" ? "⚡ Tela" : "🧩 ComfyUI";
      autoVidButton.hidden = !rows.length || !plannedVids;
      autoVidButton.disabled = busy || !state.boot?.gpu || backendBlocked;
      autoVidButton.textContent = `Generate ${plural(plannedVids, "video")}`;
      autoVidButton.title = !state.boot?.gpu
        ? NO_GPU
        : backendBlocked
          ? `Tela-only mode blocked: ${hb.reason}`
          : `Generate ${plural(plannedVids, "missing video slot")} on ${engineTag} (${hb?.reason || "MiniMax H3 current settings"})`;
      autoVidButton.onclick = () => generateVideos("missing");
    }
    drawButton.hidden = !rows.length || !needs || (!state.project.result && !isApiEngine(video.engine));
    drawButton.disabled = busy || !canDraw();
    drawButton.title = canDraw() ? "Draw the shots not drawn from their current prompt; the others keep their images" : NO_GPU;
    drawButton.textContent = `Draw ${plural(needs, "shot")}`;
    stop.hidden = !["draw", "preview", "depth", "normal", "background", "generate_vfx", "segment_effects", "enhance_effects", "refine_effect_mask", "video_slot", "model3d_slot"].some(videoRunning);
    if (busy) {
      title.textContent = {
        plan: "Planning shots…",
        draw: "Drawing…",
        video_slot: "Generating video clips…",
        model3d_slot: "Generating 3D objects…",
        preview: "Drawing style previews…",
        depth: "Estimating depth…",
        normal: "Estimating surface normals…",
        generate_vfx: "Generating maps and masks…",
        segment_effects: "Segmenting shots…",
        enhance_effects: "Enhancing visual effects…",
        refine_effect_mask: "Updating segment mask…",
        save: "Saving to Media…",
      }[run.kind] || "Working…";
      detail.textContent = run.status || "";
    } else if (run?.error) {
      title.textContent = {
        plan: "Planning stopped",
        save: "Saving stopped",
        video_slot: "Video generation stopped",
        model3d_slot: "3D generation stopped",
        preview: "Style previews stopped",
        depth: "Depth estimation stopped",
        normal: "Normal estimation stopped",
        generate_vfx: "Map and mask generation stopped",
        segment_effects: "Segmentation stopped",
        enhance_effects: "Effects enhancement stopped",
        refine_effect_mask: "Mask update stopped",
      }[run.kind] || "Drawing stopped";
      detail.textContent = run.error;
      detail.classList.add("error");
    } else if (!rows.length) {
      title.textContent = video.plan.stale ? "The saved plan was made for other settings" : "No shot plan yet";
      detail.textContent = video.plan.error || "Plan shots uses the writer set on Script. Untimed plans adapt when speech is generated.";
    } else if (needs) {
      const counts = video.plan.counts;
      title.textContent = `${plural(needs, "shot")} need${needs === 1 ? "s" : ""} drawing`;
      detail.textContent = video.timing_pending ? `Timing adapts after speech. ${engineLabel(video)} can draw the saved shot plan now.` : [counts.changed ? `${counts.changed} changed since drawn (prompt, style, frame or portraits)` : null,
                            counts.todo ? `${counts.todo} not drawn` : null].filter(Boolean).join(", ")
        + (counts.drawn ? `. The other ${counts.drawn} are ready.` : ".");
    } else {
      title.textContent = `Every shot is ready (${rows.length})`;
      detail.textContent = plannedVids
        ? `${plural(plannedVids, "planned video slot")} will stay hidden in playback & export until generated or attached from Media.`
        : "Watch them in the timeline player, or Save to Media to render the video.";
    }
  }

  function illustrateSummary() {
    const video = state.project.video;
    if (!video) return {text: "", state: null};
    const rows = rowsOf();
    if (!rows.length) return {text: "No shot plan yet", state: null};
    const needs = needsDrawing(rows);
    return needs ? {text: `${plural(rows.length, "shot")} · ${needs} to draw`, state: "needs"}
                 : {text: `${plural(rows.length, "shot")} drawn`, state: "done"};
  }

  function renderVideo({patch = false} = {}) {
    if (!state.project) return;
    warmStageWebGPU();
    renderPointer();
    renderIllustrate({patch});
    if (!patch) {
      if (state.project.video && $("video-file")?.replaceWith) $("video-file").replaceWith(videoFileButton());
      effectPass.render();
      motionStudio.syncFromState();
    }
  }

  return {videoRunning, visualSource, videoFileButton, paintStills, videoField, renderVideo, renderIllustrate,
          renderIllustrateActions, illustrateSummary, shotLanes, pickShot, scrollShotIntoView, stageInteraction,
          openDrawing, openEffectsPass: () => effectPass.open(), generateSegments: effectPass.generateSegments,
          generateAllVfx: effectPass.generateAllVfx, generateVideos, generateModels3d};
}
