import {
  cameraFrame,
  cueElapsed,
  effectCues,
  lastAtOrBefore,
  lightningCueElapsed,
  paintEffects,
  resolveShotFocusDepthMeta,
} from "./effects.js";
import {createHyperframeLayers, syncStageHyperframe} from "./hyperframe_host.js";
import {parseStillTransform} from "./export_gpu.js";

const EMPTY = Object.freeze([]);
const SHOT_BOUNDARY_EPS = 0.005;
const startOf = (shot) => shot.start;

/** Match a plan row to its corresponding still shot without equating missing shot_ids. */
export function findStillShot(stills, row) {
  if (!row || !Array.isArray(stills) || !stills.length) return null;
  return stills.find((item) =>
    (Boolean(row.shot_id) && item.shot_id === row.shot_id) || item.index === row.index
  ) || null;
}

/** Return the exact drawn start time for a shot row, falling back to its planned start. */
export function shotStartTime(stills, row) {
  if (!row) return 0;
  const match = findStillShot(stills, row);
  return Number.isFinite(match?.start) ? match.start : row.start;
}

export function stageLayers(onload) {
  const back = document.createElement("img"), front = document.createElement("img");
  back.id = "still-back";
  front.id = "still-front";
  for (const image of [back, front]) {
    image.className = "still";
    image.alt = "";
    if (onload) image.addEventListener("load", onload);
  }
  const overlay = document.createElement("canvas");
  overlay.id = overlay.className = "still-effects";
  overlay.setAttribute("aria-hidden", "true");
  const {hyperframe, videoWrap, model3dWrap} = createHyperframeLayers();
  return {back, front, overlay, hyperframe, videoWrap, model3dWrap};
}

export function stageTimeline(shots, sounds) {
  const cues = effectCues(shots, sounds);
  return shots.map((shot, index) => ({...shot, cues: cues[index]}));
}

function paintCamera(image, shot, effects, time, suppressCssBlur = false) {
  const elapsed = Math.max(0, Math.min(time, shot.end) - shot.start);
  const progress = elapsed / Math.max(0.001, shot.end - shot.start);
  const frame = cameraFrame(effects, progress, elapsed, cueElapsed(shot.cues.shake, time));
  if (image.style.transform !== frame.css) image.style.transform = frame.css;
  const cssFilter = suppressCssBlur ? "none" : frame.filter;
  if (image.style.filter !== cssFilter && (image.style.filter || cssFilter !== "none")) image.style.filter = cssFilter;
  return frame;
}

function withoutFocus(depthMeta) {
  if (depthMeta.focus_z == null && !depthMeta.explicit_focus_pull) return depthMeta;
  const {focus_z: _focusZ, explicit_focus_pull: _pull, ...rest} = depthMeta;
  return rest;
}

function showStill(image, url) {
  if (!url) {
    if (image.dataset.src) {
      delete image.dataset.src;
      image.removeAttribute("src");
    }
    return false;
  }
  if (image.dataset.src === url) return false;
  image.dataset.src = url;
  image.src = url;
  return true;
}

export function stageFrame(shots, time, {playing = true} = {}) {
  const index = Math.max(0, lastAtOrBefore(shots, time + SHOT_BOUNDARY_EPS, startOf));
  const shot = shots[index];
  const frameTime = (time < shot.start && time >= shot.start - SHOT_BOUNDARY_EPS) ? shot.start : time;
  const prev = index > 0 ? shots[index - 1] : null;
  const canFade = Boolean(prev && shot.mode !== "motion" && prev.mode !== "motion" && shot.url && prev.url);
  const atShotStart = !playing && frameTime <= shot.start + SHOT_BOUNDARY_EPS;
  const fading = canFade && !atShotStart && shot.fade > 0 && frameTime < shot.start + shot.fade;
  const background = fading ? prev : shot;
  return {index, shot, background, fading, time: frameTime};
}

export function showStageStills({back, front}, {shot, background, fading}) {
  const changed = [];
  if (showStill(back, background.url)) changed.push(back);
  if (fading && showStill(front, shot.url)) changed.push(front);
  return changed;
}

export function paintStage({back, front, overlay, hyperframe, videoWrap, model3dWrap, exportSize, stageSize}, {shot, background, fading, time}, enabled, showBackend, interaction = null) {
  if ((hyperframe || videoWrap || model3dWrap) && !interaction?.skipHyperframeSync) {
    syncStageHyperframe(
      {back, front, overlay, hyperframe, videoWrap, model3dWrap},
      {shot, background, fading, time},
      {playing: Boolean(interaction?.playing), exact: false},
    );
  }
  if (shot.mode === "motion") {
    if (front && front.style.opacity !== "0") front.style.opacity = "0";
    if (overlay) {
      paintEffects(overlay, EMPTY, 0, (backend) => showBackend?.(backend, false), {
        exportSize, shotIndex: shot.index, cam: {css: "none", filter: "none", scale: 1},
        stillBack: back, stillFront: front, fading: false, fadeMix: 1, transition: "cut",
      });
    }
    return;
  }
  const elapsed = time - shot.start;
  // Playback's Focus toggle: off drops authored focus pulls, rack focus and optical depth-of-field blur.
  const focusOn = interaction?.focus !== false;
  const fadeMix = fading ? Math.max(0, Math.min(1, elapsed / shot.fade)) : 1;
  const transition = fading ? (shot.transition || "dissolve") : "cut";
  const opacity = fading ? String(fadeMix) : "0";
  if (front.style.opacity !== opacity) front.style.opacity = opacity;
  const effects = enabled && elapsed >= 0 ? shot.effects : EMPTY;
  const backEffects = enabled && fading ? background.effects : EMPTY;
  const gpuPresenting = Boolean(overlay && overlay.style?.visibility === "hidden");
  let backCam = paintCamera(back, background, fading ? backEffects : effects, time, gpuPresenting || !focusOn);
  let cam = fading ? paintCamera(front, shot, effects, time, gpuPresenting || !focusOn) : backCam;
  if (!focusOn) {
    if (backCam.blur) backCam = {...backCam, blur: 0};
    if (cam.blur) cam = {...cam, blur: 0};
  }
  if (enabled && fading && transition === "rack_dissolve") {
    const outBlur = Math.max(backCam.blur || 0, Math.round(Math.pow(fadeMix, 1.35) * 920000) / 1000000);
    const inBlur = Math.max(cam.blur || 0, Math.round(Math.pow(1 - fadeMix, 1.35) * 920000) / 1000000);
    backCam = {...backCam, blur: outBlur};
    cam = {...cam, blur: inBlur};
    if (!gpuPresenting) {
      back.style.filter = outBlur > 0 ? `blur(${Math.round(outBlur * 4500) / 1000}px)` : "none";
      front.style.filter = inBlur > 0 ? `blur(${Math.round(inBlur * 4500) / 1000}px)` : "none";
    }
  } else if (enabled && fading && transition === "whip_pan" && !gpuPresenting) {
    const dir = (shot.index & 1) ? 1 : -1;
    const s = fadeMix * fadeMix * fadeMix * (fadeMix * (fadeMix * 6 - 15) + 10);
    const vel = Math.sin(fadeMix * Math.PI);
    back.style.transform = `translateX(${Math.round(dir * s * 72 * 100) / 100}%) scale(${backCam.scale || 1})`;
    front.style.transform = `translateX(${Math.round(-dir * (1 - s) * 72 * 100) / 100}%) scale(${cam.scale || 1})`;
    const whipFilter = vel > 0.05 ? `blur(${Math.round(vel * 10 * 100) / 100}px)` : "none";
    back.style.filter = whipFilter;
    front.style.filter = whipFilter;
  }
  if (overlay) {
    const progress = Math.max(0, Math.min(1, elapsed / Math.max(0.001, shot.end - shot.start)));
    const backElapsed = fading ? time - background.start : 0;
    const backProgress = fading ? Math.max(0, Math.min(1, backElapsed / Math.max(0.001, background.end - background.start))) : 0;
    const runFx = Boolean(enabled || interaction?.layerDiagnostic);
    let depthMeta = runFx && shot.depth_meta
      ? (focusOn
        ? resolveShotFocusDepthMeta(
          shot.depth_meta,
          enabled && elapsed >= 0 ? shot.effect_layers : null,
          enabled && elapsed >= 0 ? shot.focus_cues : null,
          progress,
          elapsed,
          effects,
        )
        : withoutFocus(shot.depth_meta))
      : null;
    const explicit3dMove = (list) => Boolean(list?.includes?.("look_3d") || list?.includes?.("dolly_focus"));
    if (depthMeta && interaction?.parallax === false && !explicit3dMove(effects)) {
      depthMeta = {...depthMeta, parallax_scale: 0};
    }
    let backDepthMeta = runFx && fading && background.depth_meta
      ? (focusOn
        ? resolveShotFocusDepthMeta(
          background.depth_meta,
          enabled ? background.effect_layers : null,
          enabled ? background.focus_cues : null,
          backProgress,
          backElapsed,
          backEffects,
        )
        : withoutFocus(background.depth_meta))
      : null;
    if (backDepthMeta && interaction?.parallax === false && !explicit3dMove(backEffects)) {
      backDepthMeta = {...backDepthMeta, parallax_scale: 0};
    }
    const pointer = enabled ? (interaction?.pointer ?? null) : null;
    const effectiveTransition = runFx ? transition : (fading ? "dissolve" : "cut");
    const isOpticalTrans = runFx && fading && transition !== "cut" && transition !== "dissolve";
    paintEffects(overlay, effects, elapsed, (backend) => {
      showBackend?.(backend, Boolean(
        effects.length || backEffects.length || depthMeta?.focus_z || backDepthMeta?.focus_z || pointer || isOpticalTrans
      ));
    }, {
      exportSize, stageSize, shotIndex: shot.index, cam, stillBack: back, stillFront: front, fading, fadeMix, transition: effectiveTransition,
      progress, backProgress,
      cueElapsed: cueElapsed(shot.cues.flash, time),
      lightningCueElapsed: lightningCueElapsed(shot.cues.lightning, time),
      backEffects, backElapsed,
      backCueElapsed: cueElapsed(background.cues.flash, time),
      backLightningCueElapsed: fading ? lightningCueElapsed(background.cues.lightning, time) : -1,
      backShotIndex: background.index, backCam,
      layers: enabled && elapsed >= 0 ? shot.effect_layers : null,
      backLayers: enabled && fading ? background.effect_layers : null,
      regions: shot.regions || null,
      backRegions: fading ? (background.regions || null) : null,
      depthUrl: shot.depth_url || null,
      depthMeta,
      backDepthUrl: fading ? (background.depth_url || null) : null,
      backDepthMeta,
      normalUrl: shot.normal_url || null,
      depthLayers: shot.depth_layers || null,
      backDepthLayers: fading ? (background.depth_layers || null) : null,
      backNormalUrl: fading ? (background.normal_url || null) : null,
      pointer,
      focusOff: !focusOn,
      layerDiagnostic: interaction?.layerDiagnostic,
      onLayerDiagnostic: interaction?.onLayerDiagnostic,
    });
  }
}

// Captions, dialogue boxes and transcript rows replace their children on edit.
// Revisit word classes only on a seek, a rebuild, or a highlight boundary.
const wordWindows = new WeakMap();

export function highlightWords(row, time) {
  const cached = wordWindows.get(row);
  if (cached && cached.first === row.firstChild && time >= cached.from && time < cached.until) return;
  let until = Infinity;
  for (const word of row.querySelectorAll(".word")) {
    const start = Number(word.dataset.start), end = Number(word.dataset.end) + 0.08;
    word.classList.toggle("spoken", start <= time);
    word.classList.toggle("current", start <= time && time < end);
    if (start > time) until = Math.min(until, start);
    if (end > time) until = Math.min(until, end);
  }
  wordWindows.set(row, {first: row.firstChild, from: time, until});
}

// A result replaces its lines array on edit. Between boundaries the same
// speech selection drives both the live stage and every exported frame.
const speechIndexes = new WeakMap();

function speechIndex(lines) {
  let index = speechIndexes.get(lines);
  if (!index) {
    const entries = lines.map(({start, end}, i) => ({start, end, i})).sort((a, b) => a.start - b.start);
    // Prefix maxima let a seek skip finished lines without missing a long overlap.
    let through = -Infinity, last = -1;
    for (const entry of entries) {
      entry.through = through = Math.max(through, entry.end);
      entry.last = last = Math.max(last, entry.i);
    }
    index = {entries};
    speechIndexes.set(lines, index);
  }
  return index;
}

export function recentSpeech(lines, time, seconds) {
  const {entries} = speechIndex(lines);
  const first = Math.max(0, time - seconds);
  const recent = [];
  for (let j = lastAtOrBefore(entries, time + 0.05, startOf); j >= 0 && entries[j].through >= first; j--) {
    if (entries[j].end >= first) recent.push(entries[j].i);
  }
  return recent.sort((a, b) => a - b);
}

export function activeSpeech(lines, time) {
  const index = speechIndex(lines);
  const {entries, previous} = index;
  if (previous && time >= previous.from && time + 0.05 < previous.start && time < previous.end) {
    return previous.selection;
  }
  const pos = lastAtOrBefore(entries, time + 0.05, startOf);
  const start = entries[pos + 1]?.start ?? Infinity;
  let end = Infinity;
  const speaking = [];
  for (let j = pos; j >= 0 && entries[j].through > time; j--) {
    const entry = entries[j];
    if (entry.end > time) {
      speaking.push(entry.i);
      end = Math.min(end, entry.end);
    }
  }
  // Preserve script order even when an edit moves a take ahead of another.
  speaking.sort((a, b) => a - b);
  if (!speaking.length && pos >= 0) speaking.push(entries[pos].last);
  const selection = {lit: new Set(speaking), active: speaking.at(-1) ?? -1};
  index.previous = {from: time, start, end, selection};
  return selection;
}

// Use the browser's actual object-fit and CSS transform geometry at output resolution.
function compositeStill(ctx, image, width, height, opacity) {
  const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight);
  const w = image.naturalWidth * scale, h = image.naturalHeight * scale;
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.translate(width / 2, height / 2);
  if (image.style.transform && image.style.transform !== "none") {
    const m = parseStillTransform(image.style.transform, width, height) ?? new DOMMatrix(getComputedStyle(image).transform);
    ctx.transform(m.a, m.b, m.c, m.d, m.e, m.f);
  }
  ctx.filter = image.style.filter || "none";
  ctx.drawImage(image, -w / 2, -h / 2, w, h);
  ctx.restore();
}

// Flatten the preview layers for server JPEG export. Browser MP4 reads the GPU surface directly.
export function compositeStage(ctx, layers, frame, enabled, interaction = null) {
  const {width, height} = ctx.canvas;
  const {fading} = frame;
  let backend;
  paintStage(layers, frame, enabled, value => { backend = value; }, enabled ? interaction : null);
  if (backend === "Unavailable") throw new Error("Cannot render the selected effects.");
  // WebGPU may present either a complete scene or a transparent effects pass.
  // Composite in the same task, before the swap chain presents the texture.
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, width, height);
  // When WebGPU's unified HDR layer compositor rendered the full scene, layers.overlay is hidden
  // and .still-effects-gpu already contains the composited back/front stills with camera + effects.
  const gpuFullScene = backend === "WebGPU" && layers.overlay?.style?.visibility === "hidden";
  if (!gpuFullScene) {
    compositeStill(ctx, layers.back, width, height, 1);
    if (fading) compositeStill(ctx, layers.front, width, height, Number(layers.front.style.opacity));
  }
  if (backend) {
    const surface = backend === "WebGPU" ? layers.overlay.parentElement.querySelector(".still-effects-gpu") : layers.overlay;
    ctx.drawImage(surface, 0, 0, width, height);
  }
}
