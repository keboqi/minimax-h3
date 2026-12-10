// Interactive Depth Pro 2 + SAM 3.1 stage controller:
// - Pixel-accurate SAM region hit-testing & metric depth sampling
// - Spring-damped 2.5D pointer look-around parallax
// - Click-to-focus optical rack-focus pull (with smooth follow-focus easing)
// - Real-time 3D cursor light probe with cast depth shadows

import {getCachedDepthImage, getCachedMaskImage, preloadRegionMasks} from "./effects.js";

const SAMPLE_W = 128;
const SAMPLE_H = 72;
const MAX_BITMAP_CACHE = 24;
const depthBitmapCache = new Map();
const maskBitmapCache = new Map();
const scratchContexts = new WeakMap();

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const round2 = (v) => Math.round(v * 100) / 100;

function getScratchContext(doc) {
  if (!doc?.createElement) return null;
  let ctx = scratchContexts.get(doc);
  if (ctx !== undefined) return ctx;
  const canvas = doc.createElement("canvas");
  if (!canvas) {
    scratchContexts.set(doc, null);
    return null;
  }
  canvas.width = SAMPLE_W;
  canvas.height = SAMPLE_H;
  ctx = canvas.getContext?.("2d", {willReadFrequently: true}) || null;
  scratchContexts.set(doc, ctx);
  return ctx;
}

function readBitmap(cache, url, img) {
  if (!url || !img?.naturalWidth || !img?.naturalHeight) return null;
  let cached = cache.get(url);
  if (cached) {
    cache.delete(url);
    cache.set(url, cached);
    return cached;
  }
  const ctx = getScratchContext(img.ownerDocument || globalThis.document);
  if (!ctx) return null;
  ctx.clearRect(0, 0, SAMPLE_W, SAMPLE_H);
  ctx.drawImage(img, 0, 0, SAMPLE_W, SAMPLE_H);
  try {
    const data = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data;
    cached = {w: SAMPLE_W, h: SAMPLE_H, data};
  } catch {
    return null;
  }
  cache.set(url, cached);
  while (cache.size > MAX_BITMAP_CACHE) cache.delete(cache.keys().next().value);
  return cached;
}

/** Map client coordinates to normalized image UV accounting for object-fit: contain letterboxing. */
export function clientPointToImageUv(clientX, clientY, stageEl, stillImg) {
  const rect = stageEl?.getBoundingClientRect?.();
  if (!rect || rect.width <= 0 || rect.height <= 0) {
    return {u: 0.5, v: 0.5, stageU: 0.5, stageV: 0.5, inside: false};
  }
  const stageU = (clientX - rect.left) / rect.width;
  const stageV = (clientY - rect.top) / rect.height;
  let u = stageU;
  let v = stageV;
  const natW = stillImg?.naturalWidth || 0;
  const natH = stillImg?.naturalHeight || 0;
  if (natW > 0 && natH > 0) {
    const stageAspect = rect.width / rect.height;
    const imgAspect = natW / natH;
    let scaleX = 1;
    let scaleY = 1;
    if (imgAspect > stageAspect) scaleY = stageAspect / imgAspect;
    else scaleX = imgAspect / stageAspect;
    u = (stageU - 0.5) / scaleX + 0.5;
    v = (stageV - 0.5) / scaleY + 0.5;
  }
  const inside = u >= 0 && u <= 1 && v >= 0 && v <= 1;
  const stageInside = stageU >= 0 && stageU <= 1 && stageV >= 0 && stageV <= 1;
  const overU = Math.max(0, -u, u - 1);
  const overV = Math.max(0, -v, v - 1);
  const marginDist = Math.hypot(overU, overV);
  return {u: clamp01(u), v: clamp01(v), stageU: clamp01(stageU), stageV: clamp01(stageV), inside, stageInside, marginDist};
}

/** Decode metric depth (meters) and sky flag at normalized image UV from a cached RG8 Depth Pro 2 PNG. */
export function sampleDepthAt(depthUrl, depthMeta, u, v) {
  if (!depthUrl || !depthMeta) return null;
  const invMin = Number(depthMeta.inv_min ?? 0);
  const invMax = Number(depthMeta.inv_max ?? 0);
  if (!(invMax > invMin)) return null;
  const img = getCachedDepthImage(depthUrl);
  const bmp = readBitmap(depthBitmapCache, depthUrl, img);
  if (!bmp) return null;
  const px = Math.min(bmp.w - 1, Math.max(0, Math.floor(clamp01(u) * bmp.w)));
  const py = Math.min(bmp.h - 1, Math.max(0, Math.floor(clamp01(v) * bmp.h)));
  const idx = (py * bmp.w + px) * 4;
  const q = (bmp.data[idx] << 8) | bmp.data[idx + 1];
  const skyByte = bmp.data[idx + 2];
  const invZ = invMin + (q / 65535) * (invMax - invMin);
  const z = Math.min(150, Math.max(0.1, 1 / Math.max(invZ, 1e-4)));
  const sky = skyByte >= 200 && invZ < 1e-3;
  return {z: round2(z), sky};
}

function maskHitAt(region, u, v) {
  const img = getCachedMaskImage(region.url);
  const bmp = readBitmap(maskBitmapCache, region.url, img);
  if (!bmp) return null;
  const px = Math.min(bmp.w - 1, Math.max(0, Math.floor(clamp01(u) * bmp.w)));
  const py = Math.min(bmp.h - 1, Math.max(0, Math.floor(clamp01(v) * bmp.h)));
  return bmp.data[(py * bmp.w + px) * 4 + 3] >= 96;
}

/** Hit-test SAM 3.1 regions at normalized image UV, preferring pixel-accurate mask alpha and nearest depth. */
export function hitTestRegionsAt(regions, u, v) {
  if (!Array.isArray(regions) || !regions.length) return null;
  const pad = 0.004;
  let first = null;
  let candidates = null;
  for (let i = 0; i < regions.length; i++) {
    const region = regions[i];
    const box = region?.box;
    let area = 1;
    if (Array.isArray(box) && box.length === 4) {
      if (u < box[0] - pad || u > box[2] + pad || v < box[1] - pad || v > box[3] + pad) continue;
      area = Math.max(1e-4, (box[2] - box[0]) * (box[3] - box[1]));
    }
    const cand = {region, index: i, depth: region.depth_m ?? 999, area};
    if (!first) {
      first = cand;
    } else {
      if (!candidates) candidates = [first];
      candidates.push(cand);
    }
  }
  if (!first) return null;
  if (!candidates) {
    const hit = maskHitAt(first.region, u, v);
    if (hit === false) return null;
    return {...first.region, index: first.index};
  }
  candidates.sort((a, b) => (a.depth - b.depth) || (a.area - b.area));

  let anyBitmap = false;
  for (const cand of candidates) {
    const hit = maskHitAt(cand.region, u, v);
    if (hit === null) continue;
    anyBitmap = true;
    if (hit) return {...cand.region, index: cand.index};
  }
  if (anyBitmap) return null;
  // Fallback before masks finish decoding: smallest containing box among candidates.
  candidates.sort((a, b) => (a.area - b.area) || (a.depth - b.depth));
  return {...candidates[0].region, index: candidates[0].index};
}

export function formatDepthLabel(z, region = null) {
  const parts = [];
  if (region?.label) parts.push(region.label);
  if (Number.isFinite(z)) parts.push(z >= 100 ? "sky" : `${z.toFixed(1)} m`);
  if (region?.depth_band) parts.push(region.depth_band);
  return parts.join(" · ");
}

export const INTERACT_MODES = {
  off: 0,
  parallax: 0,
  light: 1,
  focus: 2,
};

/**
 * Interactive pointer controller for a Sound Stage playback or preview stage.
 * Drives toggleable 2.5D pointer look-around parallax, 3D cursor relighting,
 * optical click-to-focus, and pixel-accurate SAM object inspection without touching headless exports.
 */
export function createStageInteractor({
  getShot,
  getStill,
  isEnabled = () => true,
  onUpdate = () => {},
  onHoverRegion = null,
  onFocusChange = null,
  initialMode = "off",
  initialParallax = false,
} = {}) {
  let mode = initialMode;
  let parallaxEnabled = Boolean(initialParallax);
  let stageEl = null;
  let hovering = false;
  let altHeld = false;
  let targetU = 0.5, targetV = 0.5;
  let curU = 0.5, curV = 0.5;
  let targetPx = 0, targetPy = 0;
  let curPx = 0, curPy = 0;
  let velPx = 0, velPy = 0;
  let targetActive = 0, curActive = 0;
  let ptrDepthZ = 0;
  let hoveredRegion = null;
  let focusTarget = null; // { shotKey, z, uv, label }
  let curFocusZ = 0;
  let velFocusInv = 0;
  let rafId = null;
  let lastTs = 0;
  let lastPreloadedKey = null;

  const shotKeyOf = (shot) => shot ? `${shot.shot_id ?? shot.index ?? ""}:${shot.url ?? ""}` : "";

  function effectiveModeId() {
    if (altHeld && (mode === "off" || mode === "parallax")) return INTERACT_MODES.light;
    return INTERACT_MODES[mode] ?? 0;
  }

  function stepAnimation(now) {
    rafId = null;
    if (!isEnabled()) {
      curPx = curPy = velPx = velPy = curActive = 0;
      return;
    }
    const dt = lastTs ? Math.min(0.05, Math.max(0.004, (now - lastTs) / 1000)) : 0.016;
    lastTs = now;
    // Closed-form critically-damped 2nd-order spring (zeta = 1.0, zero overshoot, C1 smooth velocity start).
    const omega = 19.5;
    const expTerm = Math.exp(-omega * dt);
    const dx = curPx - targetPx;
    const dy = curPy - targetPy;
    const tempX = (velPx + omega * dx) * dt;
    const tempY = (velPy + omega * dy) * dt;
    curPx = targetPx + (dx + tempX) * expTerm;
    curPy = targetPy + (dy + tempY) * expTerm;
    velPx = (velPx - omega * tempX) * expTerm;
    velPy = (velPy - omega * tempY) * expTerm;

    const ease = 1 - Math.exp(-dt * 16.5);
    curU += (targetU - curU) * ease;
    curV += (targetV - curV) * ease;
    curActive += (targetActive - curActive) * ease;

    let moving =
      Math.abs(targetPx - curPx) > 0.0012 ||
      Math.abs(targetPy - curPy) > 0.0012 ||
      Math.abs(velPx) > 0.008 ||
      Math.abs(velPy) > 0.008 ||
      Math.abs(targetActive - curActive) > 0.004 ||
      Math.abs(targetU - curU) > 0.0015 ||
      Math.abs(targetV - curV) > 0.0015;

    if (focusTarget && focusTarget.z > 0) {
      if (curFocusZ <= 0) {
        const shot = getShot?.();
        curFocusZ = Number(shot?.depth_meta?.subject_z) || focusTarget.z;
      }
      // Critically-damped 2nd-order diopter spring for smooth follow-focus pull with zero initial velocity snap or overshoot.
      const invCur = 1 / Math.max(0.2, curFocusZ);
      const invTgt = 1 / Math.max(0.2, focusTarget.z);
      const omegaF = 11.0;
      const expF = Math.exp(-omegaF * dt);
      const dInv = invCur - invTgt;
      const tempF = (velFocusInv + omegaF * dInv) * dt;
      const nextInv = invTgt + (dInv + tempF) * expF;
      velFocusInv = (velFocusInv - omegaF * tempF) * expF;
      curFocusZ = 1 / Math.max(1e-4, nextInv);
      if (Math.abs(invTgt - nextInv) > 0.0008 || Math.abs(velFocusInv) > 0.004) {
        moving = true;
      } else {
        curFocusZ = focusTarget.z;
        velFocusInv = 0;
      }
    }

    if (!moving && !hovering && curActive < 0.005) {
      curPx = 0;
      curPy = 0;
      velPx = 0;
      velPy = 0;
      curActive = 0;
    }
    onUpdate();
    if (moving) {
      rafId = requestAnimationFrame(stepAnimation);
    } else {
      lastTs = 0;
    }
  }

  function wake() {
    if (rafId == null && typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(stepAnimation);
    }
  }

  function inspectPoint(clientX, clientY) {
    const shot = getShot?.();
    const still = getStill?.();
    const pt = clientPointToImageUv(clientX, clientY, stageEl, still);
    if (shot?.regions?.length) {
      const key = shotKeyOf(shot);
      if (key !== lastPreloadedKey) {
        lastPreloadedKey = key;
        preloadRegionMasks(shot.regions);
      }
    }
    const region = pt.inside && shot?.regions?.length ? hitTestRegionsAt(shot.regions, pt.u, pt.v) : null;
    const depthSample = pt.inside && shot?.depth_url && shot?.depth_meta
      ? sampleDepthAt(shot.depth_url, shot.depth_meta, pt.u, pt.v)
      : null;
    const z = depthSample?.z ?? (region?.depth_m ?? 0);
    return {...pt, region, depth: depthSample, z};
  }

  function handlePointerMove(event) {
    if (!isEnabled() || !stageEl) return;
    altHeld = Boolean(event.altKey);
    const info = inspectPoint(event.clientX, event.clientY);
    hovering = info.inside;
    targetU = info.stageU;
    targetV = info.stageV;
    const activeMode = effectiveModeId();
    const parallaxGain = !parallaxEnabled ? 0
      : activeMode === INTERACT_MODES.focus ? 0.25
        : activeMode === INTERACT_MODES.light ? 0.38 : 1;
    // Cushion letterbox/pillarbox crossings smoothly across a 22% margin instead of snapping from +-1 to 0.
    const tMargin = info.stageInside ? Math.min(1, (info.marginDist || 0) / 0.22) : 1;
    const edgeCushion = info.inside ? 1 : (1 - tMargin * tMargin * (3 - 2 * tMargin));
    hovering = Boolean(info.inside || (parallaxEnabled && edgeCushion > 0.01));
    targetPx = parallaxEnabled ? (info.u - 0.5) * 2 * parallaxGain * edgeCushion : 0;
    targetPy = parallaxEnabled ? (info.v - 0.5) * 2 * parallaxGain * edgeCushion : 0;
    targetActive = info.inside ? 1 : (parallaxEnabled ? edgeCushion : 0);
    if (info.z > 0) ptrDepthZ = info.z;
    const prevId = hoveredRegion?.id ?? null;
    hoveredRegion = info.region;
    if ((hoveredRegion?.id ?? null) !== prevId || onHoverRegion) {
      onHoverRegion?.(hoveredRegion, {...info, altKey: Boolean(event.altKey), shiftKey: Boolean(event.shiftKey)});
    }
    wake();
  }

  function handlePointerLeave() {
    hovering = false;
    altHeld = false;
    targetPx = 0;
    targetPy = 0;
    targetActive = 0;
    hoveredRegion = null;
    onHoverRegion?.(null, null);
    wake();
  }

  function pullFocusAt(clientX, clientY) {
    const shot = getShot?.();
    if (!shot) return false;
    const info = inspectPoint(clientX, clientY);
    if (!info.inside) return false;
    const z = info.region?.depth_m ?? info.z;
    if (!(z > 0)) return false;
    const key = shotKeyOf(shot);
    const prevZ = curFocusZ > 0 ? curFocusZ : (Number(shot.depth_meta?.subject_z) || z);
    curFocusZ = prevZ;
    focusTarget = {
      shotKey: key,
      z,
      uv: [info.u, info.v],
      label: formatDepthLabel(z, info.region),
      region: info.region,
    };
    onFocusChange?.(focusTarget);
    wake();
    return true;
  }

  function clearFocus() {
    if (!focusTarget) return;
    focusTarget = null;
    curFocusZ = 0;
    velFocusInv = 0;
    onFocusChange?.(null);
    onUpdate();
  }

  function setMode(nextMode) {
    if (!(nextMode in INTERACT_MODES)) return;
    mode = nextMode;
    if (mode !== "focus" && !hovering) {
      targetActive = 0;
    }
    onUpdate();
  }

  function setParallax(on) {
    const next = Boolean(on);
    if (parallaxEnabled === next) return;
    parallaxEnabled = next;
    if (!next) {
      targetPx = 0;
      targetPy = 0;
      curPx = 0;
      curPy = 0;
      velPx = 0;
      velPy = 0;
    }
    onUpdate();
  }

  function bind(element) {
    unbind();
    stageEl = element;
    if (!stageEl) return;
    stageEl.addEventListener?.("pointermove", handlePointerMove);
    stageEl.addEventListener?.("pointerleave", handlePointerLeave);
  }

  function unbind() {
    if (stageEl) {
      stageEl.removeEventListener?.("pointermove", handlePointerMove);
      stageEl.removeEventListener?.("pointerleave", handlePointerLeave);
      stageEl = null;
    }
    if (rafId != null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function getState(shot) {
    if (!isEnabled()) return null;
    const key = shotKeyOf(shot);
    if (focusTarget && key && focusTarget.shotKey !== key) {
      focusTarget = null;
      curFocusZ = 0;
      velFocusInv = 0;
      onFocusChange?.(null);
    }
    const effMode = effectiveModeId();
    const hasMotion = curActive > 0.005 || Math.abs(curPx) > 0.002 || Math.abs(curPy) > 0.002;
    const pointer = hasMotion
      ? {
        u: curU,
        v: curV,
        active: curActive,
        mode: effMode,
        parallaxX: curPx,
        parallaxY: curPy,
        depthZ: ptrDepthZ,
      }
      : null;
    return {
      mode,
      parallax: parallaxEnabled,
      pointer,
      focusZ: focusTarget ? curFocusZ : 0,
      focusTarget,
      hoveredRegion,
    };
  }

  return {
    bind,
    unbind,
    setMode,
    getMode: () => mode,
    setParallax,
    getParallax: () => parallaxEnabled,
    pullFocusAt,
    clearFocus,
    inspectPoint,
    getState,
  };
}
