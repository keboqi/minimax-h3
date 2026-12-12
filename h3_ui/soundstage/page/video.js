import {effectsEnabled, effectTrack, lastAtOrBefore, preloadEffectDepths, preloadEffectMasks, preloadEffectNormals, preloadRegionMasks, warmUpcomingShot} from "./effects.js";
import {openEffectsPicker} from "./effects_picker.js";
import {createEffectsPass, layerRegionIds, maskCssUrl} from "./effects_pass.js";
import {readPref, writePref} from "./layout.js";
import {paintStage, showStageStills, stageFrame, stageTimeline} from "./stage.js";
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
export function createVideo({state, $, h, mixAudio, mixVideo, clock, saveVideo, seek, renderPlayer, sync, saveVideoToMedia, planShots, drawImages, drawPreviews, generateDepth, generateNormal, interruptVideo, copyPlannerPrompt, applyPlannerReply, effectCall, copyEffectsPrompt, writerService, editShot, editSubject, show, toneColor, speakerTone, getPlayer, setPlayer}) {
  const isApiEngine = (id) => Boolean(state.boot.video?.engines?.some((e) => e.id === id && e.api) || id === "gpt_image");
  const canDraw = () => Boolean(state.boot.gpu || isApiEngine(state.project?.video?.engine));
  const STATUS = {drawn: ["Drawn", "status-drawn"], changed: ["Changed", "status-changed"], todo: ["Not drawn", "status-todo"]};
  const KINDS = [["characters", "Characters"], ["locations", "Places"], ["props", "Props"]];

  function videoRunning(kind) {
    const run = state.videoRun;
    return Boolean((!kind && state.run?.active) || (run?.active && (!kind || run.kind === kind)));
  }

  const launchQuickPicker = (row, enhancement = null) => {
    if (!row) return;
    const video = state.project?.video || {};
    const presets = state.boot.video?.effect_presets || {};
    const stillShot = (video.stills?.shots || []).find((item) => item.index === row.index || item.shot_id === row.shot_id);
    openEffectsPicker({
      h, dialog: $("effects-dialog"), row, orientation: video.orientation, presets,
      depthUrl: stillShot?.depth_url ?? null,
      depthMeta: stillShot?.depth_meta ?? null,
      normalUrl: stillShot?.normal_url ?? null,
      regions: stillShot?.regions ?? null,
      openEnhanceEditor: enhancement ? () => effectPass.open(enhancement) : null,
      save: (effects) => editShot({index: row.index, effects}),
      restoreFocus: () => $("shot-effects")?.focus(),
    });
  };
  const effectPass = createEffectsPass({state, $, h, call: effectCall, copy: copyEffectsPrompt,
    writer: writerService, interrupt: interruptVideo, busy: videoRunning,
    openQuickPicker: launchQuickPicker});

  /** What Video shows: the drawn stills, an older mix's rendered video, or nothing yet. */
  function visualSource() {
    const video = state.project.video;
    if (video?.stills?.shots?.length) return "stills";
    return video?.latest ? "file" : null;
  }

  /** Audio or Video in the player. The stills slide along the mix's own audio; a rendered video carries it. */
  function setMediaMode(mode) {
    const source = visualSource();
    mode = mode === "video" && source ? "video" : "audio";
    const player = mode === "video" && source === "file" ? mixVideo : mixAudio;
    if (mode === state.mediaMode && player === getPlayer()) return;
    const time = getPlayer().currentTime || 0;
    const wasPlaying = !getPlayer().paused;
    state.mediaMode = mode;
    if (player !== getPlayer()) {
      getPlayer().pause();
      setPlayer(player);
      try { getPlayer().currentTime = time; } catch { /* Not loaded yet; it starts from the top. */ }
      if (wasPlaying) getPlayer().play().catch(() => {});
    }
    renderPlayer();
    sync();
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
    return h("button", {type: "button", class: "btn btn-small", id: "video-file", disabled: saving || videoRunning("draw") || videoRunning("depth") || videoRunning("normal"),
                        title: `Render a ${resLabel} video with the mix from these images, with the selected visual effects and subtitles, and add it to Media`,
                        onclick: () => saveVideoToMedia(includeEffects)}, saving ? "Saving to Media…" : "Save to Media");
  }

  const rowsOf = () => state.project.video?.plan?.rows || EMPTY;
  const needsDrawing = (rows) => rows.filter((row) => row.status !== "drawn").length;
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  /** Pick a shot: it opens in the panel, and the player jumps to it so its image shows there. */
  function pickShot(index, {jump = true} = {}) {
    const row = rowsOf()[index];
    if (!row) return;
    state.shotPick = index;
    if (jump && state.project.result) seek(row.start);
    if (state.screen === "illustrate") {
      renderIllustrate();
      // Bring the picked row into the list's view without moving the page.
      const list = $("shot-list");
      const item = list?.querySelector(`.shot-row[data-shot="${index}"]`);
      if (item && (item.offsetTop < list.scrollTop || item.offsetTop + item.offsetHeight > list.scrollTop + list.clientHeight)) {
        list.scrollTo({top: item.offsetTop - list.offsetTop - 8, behavior: "smooth"});
      }
    }
    for (const clip of document.querySelectorAll("#lanes [data-shot]")) {
      clip.setAttribute("aria-pressed", String(Number(clip.dataset.shot) === index));
    }
  }

  // The stills on the mix's clock: the shot under the playhead, dissolving over the one before it.
  const preloaded = new Set();
  const warmedShots = new WeakSet();
  let timeline = null;
  let lastMaskShot = null, lastMaskBackground = null;
  let activeShot = -1, lanes = null, list = null;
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
    initialFocus: readPref("depth-focus", "true") !== "false",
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

  function updateShotHighlights(current) {
    const nextLanes = $("lanes"), nextList = $("shot-list");
    if (current === activeShot && nextLanes === lanes && nextList === list) return;
    activeShot = current;
    lanes = nextLanes;
    list = nextList;
    for (const clip of lanes?.querySelectorAll("[data-shot]") || EMPTY) {
      clip.classList.toggle("active", Number(clip.dataset.shot) === current);
    }
    for (const item of list?.querySelectorAll(".shot-row") || EMPTY) {
      item.classList.toggle("playing", Number(item.dataset.shot) === current);
    }
  }

  function playbackShots(stills, sounds) {
    if (timeline?.stills === stills && timeline.sounds === sounds) return timeline.shots;
    const shots = stageTimeline(stills, sounds);
    timeline = {stills, sounds, shots};
    return shots;
  }

  function paintStills(time) {
    const rows = rowsOf();
    const row = rows[lastAtOrBefore(rows, time + 0.01, startOf)];
    updateShotHighlights(row?.index ?? -1);
    const back = $("still-back"), front = $("still-front"), overlay = $("still-effects");
    if (observedOverlay !== overlay) {
      stageResize?.disconnect();
      if (overlay) stageResize?.observe(overlay);
      observedOverlay = overlay;
    }
    const video = state.project.video, stills = video?.stills?.shots;
    if (!back || !front || !stills?.length) return;
    const shots = playbackShots(stills, state.project.result?.sounds);
    const enabled = effectsEnabled(video, reducedMotion?.matches);
    const engine = $("effects-engine");
    const layers = {back, front, overlay};
    const frame = stageFrame(shots, time);
    currentFrame = frame;
    const stillsEl = back.parentElement;
    if (stillsEl !== boundStillsEl) {
      boundStillsEl = stillsEl;
      stageInteractor.bind(stillsEl);
      updateStageInteractUi();
    }
    if (frame.shot !== lastMaskShot || frame.background !== lastMaskBackground) {
      lastMaskShot = frame.shot;
      lastMaskBackground = frame.background;
      const relevant = [frame.background, ...shots.slice(frame.index, frame.index + 2)];
      const assetLoads = [];
      if (relevant.some((shot) => shot.effect_layers?.some((layer) => layer.mask_url || layer.mask_urls?.length))) {
        assetLoads.push(preloadEffectMasks(relevant));
      }
      if (relevant.some((shot) => shot.regions?.length)) {
        assetLoads.push(preloadRegionMasks(relevant.flatMap((shot) => shot.regions || [])));
      }
      if (relevant.some((shot) => shot.depth_url)) {
        assetLoads.push(preloadEffectDepths(relevant));
      }
      if (relevant.some((shot) => shot.normal_url)) {
        assetLoads.push(preloadEffectNormals(relevant));
      }
      if (assetLoads.length) {
        Promise.all(assetLoads).then(sync, sync);
      }
      updateStageInteractUi();
    }
    showStageStills(layers, frame);
    paintStage(layers, frame, enabled, (backend, hasEffects) => {
      if (!engine) return;
      const inactive = video.effects_enabled === false ? "Off" : !enabled ? "Paused"
        : hasEffects ? "Camera only" : "Idle";
      const label = `Effects engine · ${backend ?? inactive}`;
      if (engine.textContent !== label) engine.textContent = label;
    }, enabled ? stageInteractor.getState(frame.shot) : null);
    // Fetch the next images before they are due, so a cut never waits on the network.
    for (let i = frame.index + 1; i < Math.min(shots.length, frame.index + 3); i++) {
      const {url} = shots[i];
      if (!preloaded.has(url)) { preloaded.add(url); new Image().src = url; }
    }
    const nextShot = shots[frame.index + 1];
    if (enabled && overlay?.ownerDocument && nextShot?.effect_layers?.length && !warmedShots.has(nextShot) && nextShot.start - time <= 1.5) {
      if (warmUpcomingShot(overlay.ownerDocument, nextShot)) warmedShots.add(nextShot);
    }
  }

  /** The player's shot images and their visual effects share the shot plan's timing. */
  function shotLanes(place) {
    const rows = rowsOf();
    const lanes = [];
    if (rows.length && (state.screen === "illustrate" || state.mediaMode === "video")) {
      const lane = h("div", {class: "lane shot-lane"}, rows.map((row) => h("button", {
        type: "button", class: `shot-clip shot-${row.status}`, "data-shot": row.index,
        "aria-pressed": String(row.index === state.shotPick),
        "aria-label": `Shot ${row.index + 1}, ${clock(row.start)}: ${row.beat} (${STATUS[row.status][0]})`,
        title: `Shot ${row.index + 1} · ${row.beat}`,
        style: {...place(row.start, row.end), ...(row.image ? {backgroundImage: `url("${row.image}")`} : {})},
        onclick: (event) => { event.stopPropagation(); pickShot(row.index); },
      }, h("span", {"aria-hidden": "true"}, row.index + 1))));
      lanes.push({name: h("span", {class: "lane-name shot-lane-name"}, "Images"), lane});
    }
    const applied = new Map((state.project.video?.effect_enhancement?.shots || [])
      .filter((shot) => shot.effects !== null).map((shot) => [shot.index, shot.effects.map((layer) => layer.preset)]));
    const effectRows = applied.size ? rows.map((row) => applied.has(row.index) ?
      {...row, effects: applied.get(row.index)} : row) : rows;
    const effects = effectTrack(h, {shots: effectRows, presets: state.boot.video?.effect_presets, place,
      picked: state.shotPick, pick: (shot) => pickShot(shot.index)});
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

  function thumb(row) {
    return h("span", {class: "shot-thumb"},
      row.image ? h("img", {src: row.image, alt: "", loading: "lazy"}) : h("span", {class: "shot-empty"}, "Not drawn"),
      h("span", {class: "shot-number"}, row.index + 1));
  }

  // -- The Mix & review pointer ----------------------------------------------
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
        h("span", {class: "muted small"}, !rows.length ? "Plan shots and draw them in the Illustrate step; they play in this player's Video view."
          : needs ? `${plural(rows.length, "shot")} planned, ${needs} still to draw. Video shows the drawn ones here.`
          : `${plural(rows.length, "shot")} drawn. Switch the player to Video to watch, or Save to Media.`)),
      h("button", {type: "button", class: "btn btn-small", onclick: () => show("illustrate")}, "Open Illustrate"));
  }

  // -- The Illustrate step ---------------------------------------------------
  function renderShotList(rows) {
    const video = state.project.video;
    const needs = needsDrawing(rows);
    if (state.shotFilter === "needs" && !needs) state.shotFilter = "all";
    const shown = state.shotFilter === "needs" ? rows.filter((row) => row.status !== "drawn") : rows;
    const head = h("div", {class: "seg", role: "group", "aria-label": "Show shots"},
      [["all", `All ${rows.length}`], ["needs", `Needs drawing ${needs}`]].map(([id, label]) => h("button", {
        type: "button", "aria-pressed": String(state.shotFilter === id), disabled: id === "needs" && !needs,
        onclick: () => { state.shotFilter = id; renderIllustrate(); }}, label)));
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
    const list = h("ol", {class: "shot-list", id: "shot-list"}, shown.map((row) => h("li", {},
      h("button", {type: "button", class: "shot-row", "data-shot": row.index, "aria-pressed": String(row.index === state.shotPick),
                   onclick: () => pickShot(row.index)},
        thumb(row),
        h("span", {class: "shot-body"},
          h("span", {class: "shot-meta"},
            h("span", {class: "num shot-time"}, video.timing_pending ? "Timing after speech" : `${clock(row.start)}–${clock(row.end)}`),
            h("span", {class: `kind ${row.transition === "Cut" ? "kind-shot" : "kind-loop"}`}, row.transition),
            statusChip(row.status)),
          h("span", {class: "shot-beat"}, row.beat),
          h("span", {class: "shot-prompt muted"}, row.prompt))))));
    return [head, list];
  }

  function renderLooks() {
    const plan = state.project.video.plan;
    if (!plan.subjects.length) {
      return h("div", {class: "illustrate-empty"}, h("strong", {}, plan.rows.length ? "No recurring characters, props or places" : "No shot plan yet"),
        h("p", {class: "muted"}, plan.rows.length ? "The planner found nothing that recurs across shots." : "Plan shots first: the planner writes how each character, prop and place looks."));
    }
    const busy = videoRunning();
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
          return h("article", {
            class: `look-card${item.conflicts?.length ? " look-warn" : ""}${state.focusSubject === item.key ? " look-highlight" : ""}`,
            "data-subject": item.key,
          },
            art,
            h("div", {class: "look-body"},
              h("div", {class: "look-head"},
                h("strong", {style: kind === "characters" && item.speaker ? {color: toneColor(speakerTone(item.speaker))} : {}}, item.key),
                h("span", {class: "muted small"}, `In ${plural(item.uses, "shot")}`),
                item.portrait && item.portrait_current === false ? h("span", {class: "status status-changed"}, "Looks changed") : null),
              voice,
              h("label", {class: "field"}, h("span", {class: "label"}, "Looks in every shot"),
                h("textarea", {rows: 3, value: item.anchor, disabled: busy,
                               onchange: (event) => editSubject({kind, key: item.key, anchor: event.target.value})}))));
        })));
    }));
  }

  function renderInspector(rows) {
    const video = state.project.video;
    const box = $("shot-inspector");
    box.hidden = !rows.length;
    if (box.hidden) return;
    if (!rows[state.shotPick]) state.shotPick = 0;
    const row = rows[state.shotPick];
    const busy = videoRunning();
    const presets = state.boot.video.effect_presets || {};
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
    box.replaceChildren(
      h("div", {class: "inspector-head shot-inspector-head"},
        h("h2", {}, `Shot ${row.index + 1}`),
        h("span", {class: "num"}, video.timing_pending ? "Timing after speech" : `${clock(row.start)}–${clock(row.end)}`),
        statusChip(row.status),
        h("span", {class: "spacer"}),
        h("button", {type: "button", class: "btn btn-icon", "aria-label": "Previous shot", disabled: row.index === 0, onclick: () => step(-1)}, "‹"),
        h("button", {type: "button", class: "btn btn-icon", "aria-label": "Next shot", disabled: row.index === rows.length - 1, onclick: () => step(1)}, "›")),
      h("div", {class: "shot-inspector-body"},
        h("p", {class: "muted small"}, row.image ? "The player shows this shot while the playhead is on it." : "Not drawn yet: the player holds the image before it."),
        h("div", {class: "field"}, h("span", {class: "label"}, "Story beat"), h("span", {class: "shot-inspector-beat"}, row.beat)),
        h("label", {class: "field"}, h("span", {class: "label"}, "Image prompt"),
          h("textarea", {rows: 6, value: row.prompt, disabled: busy, onchange: (event) => editShot({index: row.index, prompt: event.target.value})}),
          h("span", {class: "muted small"}, "@name brings in a character, prop or place as Characters & places describes it.")),
        row.subjects.length ? h("div", {class: "field"}, h("span", {class: "label"}, "Shows"),
          h("div", {class: "shot-subjects"}, row.subjects.map((key) => h("button", {
            type: "button", class: "chip chip-quiet", onclick: () => {
              state.focusSubject = key;
              state.illustrateView = "looks";
              renderIllustrate();
              const card = $("illustrate-main")?.querySelector?.(`[data-subject="${CSS?.escape ? CSS.escape(key) : key}"]`);
              card?.scrollIntoView?.({behavior: "smooth", block: "center"});
            },
            title: subjects.get(key)?.anchor || ""}, key)))) : null,
        h("div", {class: "field"}, h("span", {class: "label"}, "Comes in with"),
          h("div", {class: "seg", role: "group", "aria-label": "Transition"}, (
            state.boot.video?.transitions?.map((t) => t.label)
            || ["Cut", "Dissolve", "Depth dissolve", "Rack dissolve", "Whip pan"]
          ).map((name) => h("button", {
            type: "button", "aria-pressed": String(row.transition === name), disabled: busy || (row.index === 0 && name !== "Cut"),
            onclick: () => row.transition !== name && editShot({index: row.index, transition: name})}, name)))),
        h("button", {type: "button", id: "shot-effects", class: "effect-summary", "aria-haspopup": "dialog",
          "aria-controls": enhancement?.segmented || enhancement?.proposal ? "effect-pass-dialog" : "effects-dialog", disabled: busy,
          onclick: () => {
            if (enhancement?.segmented || enhancement?.proposal) { effectPass.open(enhancement); return; }
            const stillShot = (video.stills?.shots || []).find((item) => item.index === row.index || item.shot_id === row.shot_id);
            openEffectsPicker({h, dialog: $("effects-dialog"), row, orientation: video.orientation, presets,
              depthUrl: stillShot?.depth_url ?? null,
              depthMeta: stillShot?.depth_meta ?? null,
              normalUrl: stillShot?.normal_url ?? null,
              regions: stillShot?.regions ?? null,
              openEnhanceEditor: enhancement ? () => effectPass.open(enhancement) : null,
              save: (effects) => editShot({index: row.index, effects}),
              restoreFocus: () => $("shot-effects")?.focus()});
          }},
          h("span", {class: "effect-summary-head"},
            h("strong", {}, "Visual effects", effectChips.length > 1 ? h("span", {class: "muted small"}, ` · ${effectChips.length} layers`) : null,
              enhancement?.proposal ? h("span", {class: "chip"}, "Suggestion") : null),
            h("span", {class: "drawn-chip-edit"}, "Edit")),
          h("span", {class: "effect-summary-chips"}, effectChips.length
            ? effectChips.map((label) => h("span", {class: "chip"}, label))
            : h("span", {class: "muted small"}, "No effects selected")))),
      h("div", {class: "shot-inspector-foot"},
        h("button", {type: "button", class: "btn btn-primary", disabled: busy || !canDraw() || (video.timing_pending && !state.project.result && !isApiEngine(video.engine)),
                     onclick: () => drawImages([row.index])}, draw)));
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
    const estimatingDepth = videoRunning("depth");
    const estimatingNormal = videoRunning("normal");
    const dialogRunning = drawing || estimatingDepth || estimatingNormal;
    const previews = video.previews || {};
    const missing = Object.keys(boot.styles).filter((name) => !previews[name]).length;
    const depthMissing = Number(video.depth_missing || 0);
    const normalMissing = Number(video.normal_missing || 0);
    const normalModel = video.normal_model || boot.default_normal_model || "moge3-vitg";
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
          boot.depth_models?.length ? h("div", {class: "field"},
            h("label", {class: "label", for: "video-depth-model"}, "Depth model"),
            h("div", {class: "depth-row"},
              h("select", {id: "video-depth-model", disabled: busy, onchange: (event) => saveVideo({video_depth_model: event.target.value})},
                boot.depth_models.map((item) => h("option", {value: item.id, selected: item.id === (video.depth_model || boot.default_depth_model)}, item.label))),
              depthMissing || estimatingDepth ? h("button", {
                type: "button",
                class: "btn btn-small",
                disabled: busy || !state.boot.gpu,
                title: state.boot.gpu
                  ? `Estimate depth for ${plural(depthMissing, "drawn shot")} missing depth for this model`
                  : "Open Soundstage in Studio to estimate depth.",
                onclick: () => generateDepth(),
              }, estimatingDepth ? "Estimating depth…" : `Generate missing depth (${depthMissing})`) : null),
            h("span", {class: "muted small"},
              depthMissing
                ? `${plural(depthMissing, "drawn shot")} missing depth for this model. Switching models lets you regenerate depth without redrawing.`
                : (video.depth_model || boot.default_depth_model) === "moge3-vitg"
                  ? (normalModel === "moge3-vitg"
                    ? "MoGe-3 Giant estimates both depth and surface normals in a single pass."
                    : "MoGe-3 Giant runs automatically after drawing to enhance focus, parallax, atmosphere, and lighting.")
                  : "Depth Pro 2 runs automatically after drawing to enhance focus, parallax, atmosphere, and lighting.")) : null,
          boot.normal_models?.length ? h("div", {class: "field"},
            h("label", {class: "label", for: "video-normal-model"}, "Normal model"),
            h("div", {class: "depth-row"},
              h("select", {id: "video-normal-model", disabled: busy, onchange: (event) => saveVideo({video_normal_model: event.target.value})},
                boot.normal_models.map((item) => h("option", {value: item.id, selected: item.id === normalModel}, item.label))),
              normalModel !== "off" && (normalMissing || estimatingNormal) ? h("button", {
                type: "button",
                class: "btn btn-small",
                disabled: busy || !state.boot.gpu,
                title: state.boot.gpu
                  ? `Estimate surface normals for ${plural(normalMissing, "drawn shot")} missing normals for this model`
                  : "Open Soundstage in Studio to estimate surface normals.",
                onclick: () => generateNormal?.(),
              }, estimatingNormal ? "Estimating normals…" : `Generate missing normals (${normalMissing})`) : null),
            h("span", {class: "muted small"},
              normalModel === "off"
                ? "Optional: when off, WebGPU derives surface normals from the depth map."
                : normalMissing
                  ? `${plural(normalMissing, "drawn shot")} missing surface normals. Generate once per shot without redrawing.`
                  : (video.depth_model || boot.default_depth_model) === "moge3-vitg"
                    ? "Shared with MoGe-3 Giant depth — both depth and surface normals are generated in one pass."
                    : "MoGe-3 surface normals sharpen 3D relighting, reflections, rain wetness, and cast shadows.")) : null,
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
        onclick: () => effectPass.open()}, "Enhance visual effects") : null,
      looks ? h("span", {class: "muted small"}, "Drawn once as references; shots that mention one match it.")
        : rows.length ? h("button", {type: "button", class: "btn btn-small", disabled: videoRunning() || !canDraw() || (!state.project.result && !isApiEngine(video.engine)),
                                     title: "Draw every shot from scratch, with new portraits", onclick: () => drawImages("all")}, "Draw every shot again") : null), body);
    renderInspector(rows);
    renderSettings({patch});
  }

  /** The action bar on the Illustrate step: plan, draw what needs drawing, or interrupt. */
  function renderIllustrateActions(NO_GPU) {
    const video = state.project.video;
    const title = $("action-title"), detail = $("action-detail");
    const planButton = $("plan-shots"), drawButton = $("draw-shots"), stop = $("video-interrupt");
    detail.classList.remove("error");
    planButton.hidden = drawButton.hidden = stop.hidden = true;
    $("drawn-chip").hidden = !video;
    if (!video) { title.textContent = "Illustrated video isn't available here"; detail.textContent = ""; return; }
    const rows = rowsOf();
    const needs = needsDrawing(rows);
    const run = state.run?.active ? {kind: state.run.stage, status: state.run.status} : state.videoRun;
    const busy = videoRunning();
    planButton.hidden = false;
    planButton.disabled = busy;
    planButton.textContent = videoRunning("plan") ? "Planning…" : rows.length ? "Plan again" : "Plan shots";
    planButton.className = rows.length ? "btn" : "btn btn-primary";
    drawButton.hidden = !rows.length || !needs || (!state.project.result && !isApiEngine(video.engine));
    drawButton.disabled = busy || !canDraw();
    drawButton.title = canDraw() ? "Draw the shots not drawn from their current prompt; the others keep their images" : NO_GPU;
    drawButton.textContent = `Draw ${plural(needs, "shot")}`;
    stop.hidden = !["draw", "preview", "depth", "normal", "segment_effects", "enhance_effects", "refine_effect_mask"].some(videoRunning);
    if (busy) {
      title.textContent = {
        plan: "Planning shots…",
        draw: "Drawing…",
        preview: "Drawing style previews…",
        depth: "Estimating depth…",
        normal: "Estimating surface normals…",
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
        preview: "Style previews stopped",
        depth: "Depth estimation stopped",
        normal: "Normal estimation stopped",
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
        + (counts.drawn ? `. The other ${counts.drawn} keep their images.` : ".");
    } else {
      title.textContent = `Every shot is drawn (${rows.length})`;
      detail.textContent = "Watch them in the player's Video view, or Save to Media to render the video.";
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
    renderPointer();
    renderIllustrate({patch});
    if (!patch) effectPass.render();
  }

  return {videoRunning, visualSource, setMediaMode, videoFileButton, paintStills, videoField, renderVideo, renderIllustrate,
          renderIllustrateActions, illustrateSummary, shotLanes, pickShot, stageInteraction};
}
